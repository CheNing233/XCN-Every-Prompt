import type {
  AssembledOutput,
  AttachmentMeta,
  ChatActor,
  ChatMessage,
  ChatMessageMeta,
  InputBinding,
  ResolvedOutput,
  RunSnapshotItem,
  SnapshotEchoMedia,
  SnapshotReplayedMessage,
} from "./api";

export interface LiveTrialOverlay {
  sessionId: string;
  seed: number;
  replayedMessages: SnapshotReplayedMessage[];
  replayedSeqs: number[];
  createdAt: number;
}

/**
 * Picks the chronologically newest run snapshot (preferring any active `running` snapshot),
 * regardless of `pinned` sort order returned by the backend list API.
 */
export function findLatestRunSnapshot(
  items?: RunSnapshotItem[] | null
): RunSnapshotItem | null {
  if (!Array.isArray(items) || items.length === 0) return null;
  let best: RunSnapshotItem | null = null;
  let bestRunning = -1;
  let bestTs = -1;
  let bestId = -1;
  for (const snap of items) {
    if (!snap || typeof snap !== "object") continue;
    const isRunning = String(snap.status || "").toLowerCase() === "running" ? 1 : 0;
    const ts = Math.max(Number(snap.started_at || 0), Number(snap.created_at || 0));
    const id = Number(snap.id || 0);
    if (
      !best ||
      isRunning > bestRunning ||
      (isRunning === bestRunning && (ts > bestTs || (ts === bestTs && id > bestId)))
    ) {
      best = snap;
      bestRunning = isRunning;
      bestTs = ts;
      bestId = id;
    }
  }
  return best;
}

function getSnapshotFreshTimestamp(snapshot: RunSnapshotItem): number {
  return Math.max(
    Number(snapshot.finished_at || 0),
    Number(snapshot.started_at || 0),
    Number(snapshot.created_at || 0)
  );
}

function isMessageEligibleForReplayOverlay(msg: ChatMessage): boolean {
  if (msg.locked) return false;
  const meta = msg.meta || {};
  if (meta.edited) return false;
  if (meta.replayable === false) return false;
  const origin = String(msg.actor?.origin || "").toLowerCase();
  const proto = String(msg.actor?.protocol || "").toUpperCase();
  if (origin === "echo" || origin === "mcp" || proto === "ECHO" || proto === "MCP") {
    return false;
  }
  return true;
}

function normalizeActor(raw: unknown, kind: "user" | "agent"): ChatActor {
  if (raw && typeof raw === "object") {
    const obj = raw as Record<string, unknown>;
    const name = String(obj.name || "").trim();
    const origin = String(obj.origin || "").trim();
    const protocol = String(obj.protocol || "").trim();
    const id = String(obj.id || "").trim();
    if (name || origin || protocol || id) {
      return {
        id: id || (kind === "user" ? "user" : "agent"),
        name: name || (kind === "user" ? "用户" : "助手"),
        origin: origin || (kind === "user" ? "user" : "local"),
        protocol: protocol || (kind === "user" ? "LOCAL" : "LOCAL"),
      };
    }
  }
  return kind === "user"
    ? { id: "user", name: "用户", origin: "user", protocol: "LOCAL" }
    : { id: "agent", name: "助手", origin: "local", protocol: "LOCAL" };
}

function normalizeAttachments(raw: unknown): AttachmentMeta[] {
  if (!Array.isArray(raw)) return [];
  const out: AttachmentMeta[] = [];
  for (const item of raw) {
    if (!item || typeof item !== "object") continue;
    const obj = item as Record<string, unknown>;
    const filename = String(obj.filename || "").trim();
    const url = String(obj.url || "").trim();
    if (!filename && !url) continue;
    out.push({
      ...(obj as unknown as AttachmentMeta),
      filename: filename || url,
      name: String(obj.name || filename || "attachment"),
      ...(url ? { url } : {}),
    });
  }
  return out;
}

function normalizeSnapshotBaseMessage(
  raw: Record<string, unknown>,
  idx: number,
  snapshot: RunSnapshotItem,
  liveBySeq: Map<number, ChatMessage>
): ChatMessage {
  const seqRaw = Number(raw.seq);
  const seq = Number.isFinite(seqRaw) && seqRaw > 0 ? seqRaw : idx + 1;
  const kind: "user" | "agent" = String(raw.kind || "user") === "user" ? "user" : "agent";
  const matchedLive = liveBySeq.get(seq);
  const rawId = Number(raw.id);
  const snapSeedBase = Math.max(0, Number(snapshot.id) || 0);
  const id =
    Number.isFinite(rawId) && rawId > 0
      ? rawId
      : matchedLive && matchedLive.kind === kind
      ? matchedLive.id
      : 900_000_000 + snapSeedBase * 1000 + idx;

  const rawText = String(raw.raw_text ?? "");
  const renderedText = String(raw.rendered_text ?? raw.text ?? rawText);
  const text = String(raw.text ?? renderedText);
  const metaObj =
    raw.meta && typeof raw.meta === "object"
      ? ({ ...(raw.meta as Record<string, unknown>) } as ChatMessageMeta)
      : {};
  const createdAt = Number(raw.created_at || snapshot.created_at || 0);

  return {
    id,
    session_id: snapshot.session_id,
    seq,
    kind,
    actor: normalizeActor(raw.actor, kind),
    locked: raw.locked !== undefined ? Boolean(raw.locked) : true,
    reply_to: null,
    input_binding:
      raw.input_binding && typeof raw.input_binding === "object"
        ? (raw.input_binding as InputBinding)
        : null,
    raw_text: rawText,
    rendered_text: renderedText,
    text,
    attachments: normalizeAttachments(raw.attachments),
    muted_from_ctx: Boolean(raw.muted_from_ctx),
    starred: Boolean(raw.starred),
    pinned_order:
      raw.pinned_order === null || raw.pinned_order === undefined
        ? null
        : Number(raw.pinned_order),
    meta: metaObj,
    created_at: createdAt,
    updated_at: Number(raw.updated_at || createdAt),
  };
}

function overlayReplayedStep(
  base: ChatMessage,
  rm: SnapshotReplayedMessage,
  seedHint?: number | null
): ChatMessage {
  const nextMeta: ChatMessageMeta = { ...(base.meta || {}) };
  if (rm.meta && typeof rm.meta === "object") {
    Object.assign(nextMeta, rm.meta);
  } else {
    // Older snapshots did not persist per-step replay telemetry; clear stale static telemetry
    // so the bubble does not display a seed/duration from an earlier live turn.
    delete nextMeta.params_summary;
    delete nextMeta.seed;
    delete nextMeta.elapsed_ms;
    delete nextMeta.load_ms;
    delete nextMeta.gen_ms;
    delete nextMeta.cached_in_vram;
    if (base.kind === "user" && seedHint !== undefined && seedHint !== null && Number.isFinite(Number(seedHint))) {
      nextMeta.params_summary = `随机种子 ${seedHint}`;
    }
  }
  nextMeta.snapshot_replayed = true;
  if (rm.fallback_used) {
    nextMeta.fallback_used = true;
    nextMeta.status = "fallback";
  }

  const nextRendered =
    rm.rendered_text !== undefined
      ? String(rm.rendered_text)
      : rm.text !== undefined
      ? String(rm.text)
      : base.rendered_text;
  const nextText =
    rm.text !== undefined
      ? String(rm.text)
      : rm.rendered_text !== undefined
      ? String(rm.rendered_text)
      : base.text;

  return {
    ...base,
    actor: rm.actor ? normalizeActor(rm.actor, base.kind) : base.actor,
    rendered_text: nextRendered,
    text: nextText,
    attachments:
      Array.isArray(rm.attachments) && rm.attachments.length > 0
        ? normalizeAttachments(rm.attachments)
        : base.attachments,
    meta: nextMeta,
  };
}

function buildEchoMessagesFromSnapshot(
  snapshot: RunSnapshotItem,
  existingMessages: ChatMessage[]
): ChatMessage[] {
  const echoMedia = Array.isArray(snapshot.echo_media) ? snapshot.echo_media : [];
  if (echoMedia.length === 0) return [];

  const existingEchoFiles = new Set<string>();
  const snapPid = String(snapshot.prompt_id || "").trim();
  for (const m of existingMessages) {
    const isEcho =
      m.actor?.origin === "echo" ||
      String(m.actor?.protocol || "").toUpperCase() === "ECHO";
    if (!isEcho) continue;
    const msgPid = String(m.meta?.prompt_id || "").trim();
    const msgSnapId = Number(m.meta?.snapshot_id || 0);
    if (
      snapPid &&
      msgPid &&
      msgPid !== snapPid &&
      (!msgSnapId || msgSnapId !== Number(snapshot.id))
    ) {
      continue;
    }
    for (const att of m.attachments || []) {
      const key = String(att.filename || att.url || "").trim();
      if (key) existingEchoFiles.add(key);
    }
  }

  type EchoGroup = {
    roleName: string;
    caption: string;
    nodeId: string;
    createdAt: number;
    items: AttachmentMeta[];
  };
  const groups: EchoGroup[] = [];

  echoMedia.forEach((rawItem: SnapshotEchoMedia, origIdx: number) => {
    if (!rawItem || typeof rawItem !== "object") return;
    const fileKey = String(rawItem.filename || rawItem.url || "").trim();
    if (fileKey && existingEchoFiles.has(fileKey)) return;

    const roleName = String(rawItem.role_name || "工作流回流").trim() || "工作流回流";
    const caption = String(rawItem.caption || "").trim();
    const nodeId = String(rawItem.node_id || "").trim();
    const createdAt = Number(
      rawItem.created_at || snapshot.finished_at || snapshot.created_at || 0
    );
    const att: AttachmentMeta = {
      ...rawItem,
      filename: String(rawItem.filename || rawItem.url || `echo_${origIdx}`),
      name: String(rawItem.name || rawItem.filename || `echo_${origIdx + 1}`),
      snapshot_echo_index: origIdx,
    };

    const prev = groups[groups.length - 1];
    if (
      prev &&
      prev.roleName === roleName &&
      prev.nodeId === nodeId &&
      prev.caption === caption
    ) {
      prev.items.push(att);
    } else {
      groups.push({
        roleName,
        caption,
        nodeId,
        createdAt,
        items: [att],
      });
    }
  });

  if (groups.length === 0) return [];
  let nextSeq = existingMessages.reduce((acc, m) => Math.max(acc, Number(m.seq) || 0), 0);
  const snapIdBase = Math.max(0, Number(snapshot.id) || 0);
  return groups.map((grp, gIdx) => {
    nextSeq += 1;
    return {
      id: 910_000_000 + snapIdBase * 100 + gIdx,
      session_id: snapshot.session_id,
      seq: nextSeq,
      kind: "agent" as const,
      actor: {
        id: `echo:${grp.nodeId || gIdx}`,
        name: grp.roleName,
        origin: "echo",
        protocol: "ECHO",
      },
      locked: true,
      reply_to: null,
      input_binding: null,
      raw_text: grp.caption,
      rendered_text: grp.caption,
      text: grp.caption,
      attachments: grp.items,
      muted_from_ctx: true,
      starred: false,
      pinned_order: null,
      meta: {
        replayable: false,
        source: "snapshot_echo",
        snapshot_id: snapshot.id,
        prompt_id: snapshot.prompt_id || "",
        echo_role: grp.roleName,
      },
      created_at: grp.createdAt,
      updated_at: grp.createdAt,
    };
  });
}

/**
 * Reconstructs the chronological `ChatMessage[]` stream for a RunSnapshot so it can be
 * rendered directly with the standard `assistant-ui` `ChatTimeline` bubbles:
 * 1. Base messages captured at snapshot execution time (`snapshot.snapshot.messages`, with fallback to live messages)
 * 2. Exact dynamic replay outputs (`snapshot.replayed_messages`) overlaid onto their corresponding bubbles
 * 3. Echo outputs (`snapshot.echo_media`) grouped into authentic Echo agent chat bubbles at the end
 */
export function buildSnapshotDisplayMessages(
  snapshot: RunSnapshotItem,
  fallbackMessages: ChatMessage[] = []
): ChatMessage[] {
  const liveBySeq = new Map<number, ChatMessage>();
  for (const m of fallbackMessages) {
    liveBySeq.set(Number(m.seq), m);
  }

  const snapPayload =
    snapshot.snapshot && typeof snapshot.snapshot === "object"
      ? (snapshot.snapshot as Record<string, unknown>)
      : null;
  const rawSnapMsgs = Array.isArray(snapPayload?.messages)
    ? (snapPayload.messages as unknown[]).filter(
        (m): m is Record<string, unknown> => Boolean(m && typeof m === "object")
      )
    : [];

  let baseMessages: ChatMessage[] = [];
  if (rawSnapMsgs.length > 0) {
    baseMessages = rawSnapMsgs.map((raw, idx) =>
      normalizeSnapshotBaseMessage(raw, idx, snapshot, liveBySeq)
    );
  } else if (fallbackMessages.length > 0) {
    baseMessages = fallbackMessages.map((m) => ({
      ...m,
      attachments: Array.isArray(m.attachments) ? m.attachments.map((a) => ({ ...a })) : [],
      meta: { ...(m.meta || {}) },
    }));
  }

  const replayedList = Array.isArray(snapshot.replayed_messages)
    ? snapshot.replayed_messages
    : [];
  const replayedBySeq = new Map<number, SnapshotReplayedMessage>();
  for (const rm of replayedList) {
    if (rm && typeof rm === "object" && Number.isFinite(Number(rm.seq))) {
      replayedBySeq.set(Number(rm.seq), rm);
    }
  }
  const replayedSeqSet = new Set<number>([
    ...(Array.isArray(snapshot.replayed_seqs)
      ? snapshot.replayed_seqs.map((s) => Number(s)).filter((s) => Number.isFinite(s))
      : []),
    ...replayedBySeq.keys(),
  ]);

  const seenSeqs = new Set<number>();
  const mergedMessages: ChatMessage[] = baseMessages.map((msg) => {
    const seq = Number(msg.seq);
    seenSeqs.add(seq);
    const rm = replayedBySeq.get(seq);
    if (rm) {
      return overlayReplayedStep(msg, rm, snapshot.seed);
    }
    if (replayedSeqSet.has(seq)) {
      return {
        ...msg,
        meta: { ...(msg.meta || {}), snapshot_replayed: true },
      };
    }
    return msg;
  });

  // Include any replayed step that was missing from base messages (e.g. truncated/legacy snapshot)
  let extraIdx = 0;
  for (const rm of replayedList) {
    const seq = Number(rm.seq);
    if (!Number.isFinite(seq) || seenSeqs.has(seq)) continue;
    seenSeqs.add(seq);
    const kind: "user" | "agent" = String(rm.kind || "agent") === "user" ? "user" : "agent";
    const matchedLive = liveBySeq.get(seq);
    const id =
      Number.isFinite(Number(rm.id)) && Number(rm.id) > 0
        ? Number(rm.id)
        : matchedLive && matchedLive.kind === kind
        ? matchedLive.id
        : 905_000_000 + Math.max(0, Number(snapshot.id) || 0) * 100 + extraIdx;
    extraIdx += 1;
    const text = String(rm.text ?? rm.rendered_text ?? "");
    const rendered = String(rm.rendered_text ?? rm.text ?? "");
    const meta: ChatMessageMeta = {
      ...(rm.meta || {}),
      snapshot_replayed: true,
      ...(rm.fallback_used ? { fallback_used: true, status: "fallback" } : {}),
    };
    mergedMessages.push({
      id,
      session_id: snapshot.session_id,
      seq,
      kind,
      actor: normalizeActor(rm.actor, kind),
      locked: false,
      reply_to: null,
      input_binding: null,
      raw_text: matchedLive?.raw_text || rendered,
      rendered_text: rendered,
      text,
      attachments: normalizeAttachments(rm.attachments),
      muted_from_ctx: false,
      starred: false,
      pinned_order: null,
      meta,
      created_at: Number(snapshot.started_at || snapshot.created_at || 0),
      updated_at: Number(snapshot.finished_at || snapshot.created_at || 0),
    });
  }

  mergedMessages.sort((a, b) => a.seq - b.seq);

  // Append snapshot echo outputs as authentic Echo agent chat bubbles
  const echoMsgs = buildEchoMessagesFromSnapshot(snapshot, mergedMessages);
  if (echoMsgs.length > 0) {
    mergedMessages.push(...echoMsgs);
  }

  return mergedMessages;
}

/**
 * Builds the editable live-session message stream reflecting the latest run snapshot
 * (or an even newer local trial computation):
 * 1. Always preserves every real live DB message (including new sends, edits, and deletions)
 * 2. Overlays replayed outputs onto matching unlocked & unmodified bubbles
 * 3. Appends the latest run snapshot's Echo outputs as authentic Echo chat bubbles at the bottom
 */
export function buildLiveSessionDisplayMessages(
  liveMessages: ChatMessage[],
  latestSnapshot: RunSnapshotItem | null,
  trialOverlay?: LiveTrialOverlay | null
): ChatMessage[] {
  if (latestSnapshot && (latestSnapshot.status === "error" || latestSnapshot.status === "interrupted" ||
      liveMessages.some((m) => m.session_id && m.session_id !== latestSnapshot?.session_id))) {
    latestSnapshot = null;
  }
  const activeTrial =
    trialOverlay && Array.isArray(trialOverlay.replayedMessages) && trialOverlay.replayedMessages.length > 0
      ? trialOverlay
      : null;

  const snapReplayedList =
    !activeTrial &&
    latestSnapshot &&
    Array.isArray(latestSnapshot.replayed_messages) &&
    latestSnapshot.replayed_messages.length > 0
      ? latestSnapshot.replayed_messages
      : [];

  const replayedList = activeTrial ? activeTrial.replayedMessages : snapReplayedList;
  const snapTs = latestSnapshot ? getSnapshotFreshTimestamp(latestSnapshot) : 0;

  let resultMessages = liveMessages;
  if (replayedList.length > 0 && liveMessages.length > 0) {
    const rmById = new Map<number, SnapshotReplayedMessage>();
    const rmBySeq = new Map<number, SnapshotReplayedMessage>();
    for (const rm of replayedList) {
      if (!rm || typeof rm !== "object") continue;
      if (rm.id !== undefined && rm.id !== null && Number.isFinite(Number(rm.id))) {
        rmById.set(Number(rm.id), rm);
      }
      if (rm.seq !== undefined && rm.seq !== null && Number.isFinite(Number(rm.seq))) {
        rmBySeq.set(Number(rm.seq), rm);
      }
    }

    resultMessages = liveMessages.map((msg) => {
      if (!isMessageEligibleForReplayOverlay(msg)) return msg;
      if (!activeTrial && snapTs > 0 && Number(msg.updated_at || 0) > snapTs + 0.001) {
        return msg;
      }
      let rm = rmById.get(Number(msg.id));
      if (!rm) {
        const cand = rmBySeq.get(Number(msg.seq));
        if (cand && (!cand.kind || cand.kind === msg.kind)) {
          rm = cand;
        }
      }
      if (!rm) return msg;
      const overlaid = overlayReplayedStep(
        msg,
        rm,
        activeTrial ? activeTrial.seed : latestSnapshot?.seed
      );
      return {
        ...overlaid,
        meta: {
          ...(overlaid.meta || {}),
          snapshot_replayed: true,
          live_overlay_source: activeTrial ? "trial" : "snapshot",
          ...(activeTrial ? {} : latestSnapshot ? { live_snapshot_id: latestSnapshot.id } : {}),
        },
      };
    });
  }

  if (latestSnapshot) {
    const echoMsgs = buildEchoMessagesFromSnapshot(latestSnapshot, resultMessages);
    if (echoMsgs.length > 0) {
      return [...resultMessages, ...echoMsgs];
    }
  }

  return resultMessages;
}

/**
 * Resolves live OutputPatchbay previews so a freshly arrived latest snapshot updates outputs
 * immediately (0ms) even before the background `/assemble` round-trip finishes, while always
 * letting an explicit Trial result or newer user edits win.
 */
export function resolveLiveOutputsWithSnapshot(
  assembled: AssembledOutput | null | undefined,
  latestSnapshot: RunSnapshotItem | null,
  sessionUpdatedAt: number,
  opts?: { trialActive?: boolean }
): ResolvedOutput[] | undefined {
  const baseOutputs = assembled?.outputs;
  if (opts?.trialActive || assembled?.trial_cached) return baseOutputs;
  if (
    !latestSnapshot ||
    latestSnapshot.status === "error" || latestSnapshot.status === "interrupted" ||
    (assembled?.session?.id && assembled.session.id !== latestSnapshot.session_id) ||
    !Array.isArray(latestSnapshot.outputs) ||
    latestSnapshot.outputs.length === 0
  ) {
    return baseOutputs;
  }
  if (
    latestSnapshot.status === "running" &&
    latestSnapshot.cached_from_prev &&
    (!Array.isArray(latestSnapshot.replayed_messages) ||
      latestSnapshot.replayed_messages.length === 0)
  ) {
    return baseOutputs;
  }
  if (assembled?.latest_snapshot_id === latestSnapshot.id) {
    return baseOutputs;
  }
  const snapTs = getSnapshotFreshTimestamp(latestSnapshot);
  if (snapTs > 0 && Number(sessionUpdatedAt || 0) > snapTs + 0.001) {
    return baseOutputs;
  }

  const snapRawList = latestSnapshot.outputs.filter(
    (o): o is Record<string, unknown> => Boolean(o && typeof o === "object")
  );
  if (snapRawList.length === 0) return baseOutputs;

  if (!baseOutputs || baseOutputs.length === 0) {
    return snapRawList.map((o, idx) => {
      const kind = String(o.kind || "string").toLowerCase();
      if (kind === "image") {
        const isMissing = Boolean(o.missing);
        const name = String(o.name || `image_${idx + 1}`);
        return {
          id: String(o.id || `out_img_${idx}`),
          name,
          kind: "image" as const,
          source: (String(o.source || "unbound") as "attachment" | "wired" | "unbound"),
          filename: String(o.filename || ""),
          image_name: String(o.image_name || ""),
          url: String(o.url || ""),
          exists: !isMissing,
          missing: isMissing,
          label: String(o.label || o.image_name || name),
          width: typeof o.width === "number" ? o.width : null,
          height: typeof o.height === "number" ? o.height : null,
        };
      }
      const val = String(o.value || "");
      const name = String(o.name || (idx === 0 ? "prompt" : `text_${idx + 1}`));
      return {
        id: String(o.id || `out_${idx}`),
        name,
        kind: "string" as const,
        items: [],
        value: val,
        raw_value: String(o.raw_value ?? val),
        char_count: val.length,
        mode: String(o.mode || "snapshot"),
        label: String(o.label || name),
      };
    });
  }

  const snapById = new Map<string, Record<string, unknown>>();
  for (const so of snapRawList) {
    const id = String(so.id || "").trim();
    if (id) snapById.set(id, so);
  }

  return baseOutputs.map((bo, idx) => {
    if (bo.kind !== "string") return bo;
    const match =
      snapById.get(bo.id) ||
      (snapRawList[idx] && String(snapRawList[idx].kind || "string").toLowerCase() === "string"
        ? snapRawList[idx]
        : undefined);
    if (!match || String(match.kind || "string").toLowerCase() !== "string") {
      return bo;
    }
    const val = String(match.value ?? bo.value ?? "");
    const rawVal = String(match.raw_value ?? val);
    return {
      ...bo,
      value: val,
      raw_value: rawVal,
      char_count: val.length,
    };
  });
}
