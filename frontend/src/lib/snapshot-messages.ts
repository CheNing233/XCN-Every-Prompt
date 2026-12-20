import type {
  AttachmentMeta,
  ChatActor,
  ChatMessage,
  ChatMessageMeta,
  InputBinding,
  RunSnapshotItem,
  SnapshotEchoMedia,
  SnapshotReplayedMessage,
} from "./api";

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
  snapshot: RunSnapshotItem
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
    if (base.kind === "user" && Number.isFinite(Number(snapshot.seed))) {
      nextMeta.params_summary = `随机种子 ${snapshot.seed}`;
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
      return overlayReplayedStep(msg, rm, snapshot);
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
  const echoMedia = Array.isArray(snapshot.echo_media) ? snapshot.echo_media : [];
  if (echoMedia.length > 0) {
    const existingEchoFiles = new Set<string>();
    const snapPid = String(snapshot.prompt_id || "").trim();
    for (const m of mergedMessages) {
      const isEcho =
        m.actor?.origin === "echo" ||
        String(m.actor?.protocol || "").toUpperCase() === "ECHO";
      if (!isEcho) continue;
      const msgPid = String(m.meta?.prompt_id || "").trim();
      if (snapPid && msgPid && msgPid !== snapPid) continue;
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

    let nextSeq = mergedMessages.reduce((acc, m) => Math.max(acc, Number(m.seq) || 0), 0);
    const snapIdBase = Math.max(0, Number(snapshot.id) || 0);
    groups.forEach((grp, gIdx) => {
      nextSeq += 1;
      mergedMessages.push({
        id: 910_000_000 + snapIdBase * 100 + gIdx,
        session_id: snapshot.session_id,
        seq: nextSeq,
        kind: "agent",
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
      });
    });
  }

  return mergedMessages;
}
