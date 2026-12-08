/**
 * Output Assembly items, capsule manipulation helpers, and deterministic
 * client-side concatenation preview matching SPEC §6.1 & §6.2.
 */

import type {
  AssemblyItem,
  AssemblyMessageItem,
  AssemblySeparatorItem,
  AssemblySeparatorKind,
  AssemblyTextItem,
  AttachmentMeta,
  ChatMessage,
  ChatSession,
  ChatTurn,
  ImageOutputSpec,
  OutputSpec,
  PortDeterminism,
  StringOutputSpec,
} from "./api";

export type {
  AssemblyItem,
  AssemblyMessageItem,
  AssemblySeparatorItem,
  AssemblySeparatorKind,
  AssemblyTextItem,
  ImageOutputSpec,
  OutputSpec,
  PortDeterminism,
  StringOutputSpec,
};

export type AssemblyTextCapsule = AssemblyTextItem;

function uidSuffix(): string {
  return `${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
}

export function createSeparatorItem(sepKind: AssemblySeparatorKind = "newline"): AssemblySeparatorItem {
  return {
    id: `sep_${uidSuffix()}`,
    type: "separator",
    sep_kind: sepKind === "comma" ? "comma" : "newline",
  };
}

export function createTextAssemblyItem(
  label: string,
  content: string,
  existingId?: string,
  provenance?: {
    source_turn_id?: number;
    source_message_id?: number;
    source_seq?: number;
    source_role?: "request" | "response";
  }
): AssemblyTextCapsule {
  const trimmedContent = content.trim();
  const finalLabel =
    label.trim() ||
    trimmedContent.split("\n")[0]?.slice(0, 14) ||
    "固定文本";
  return {
    id: existingId || `txt_${uidSuffix()}`,
    type: "text",
    label: finalLabel,
    content: trimmedContent,
    ...(provenance?.source_turn_id !== undefined ? { source_turn_id: provenance.source_turn_id } : {}),
    ...(provenance?.source_message_id !== undefined
      ? { source_message_id: provenance.source_message_id }
      : {}),
    ...(provenance?.source_seq !== undefined ? { source_seq: provenance.source_seq } : {}),
    ...(provenance?.source_role ? { source_role: provenance.source_role } : {}),
  };
}

export function createSnippetAssemblyItem(
  content: string,
  opts?: {
    sourceTurnId?: number;
    sourceMessageId?: number;
    sourceSeq?: number;
    sourceRole?: "request" | "response";
    label?: string;
  }
): AssemblyTextCapsule {
  const trimmed = content.trim();
  const singleLine = trimmed.replace(/\s+/g, " ");
  const shortText = singleLine.length > 14 ? `${singleLine.slice(0, 14)}…` : singleLine;
  const label = opts?.label?.trim() || shortText || "划词片段";
  return createTextAssemblyItem(label, trimmed, undefined, {
    source_turn_id: opts?.sourceTurnId ?? opts?.sourceMessageId,
    source_message_id: opts?.sourceMessageId ?? opts?.sourceTurnId,
    source_seq: opts?.sourceSeq,
    source_role: opts?.sourceRole,
  });
}

export function uniqueOutputName(
  rawName: string,
  existingOutputs: OutputSpec[],
  excludeId?: string
): string {
  const base = rawName.replace(/[\r\n\t]+/g, " ").trim().slice(0, 40) || "output";
  const used = new Set(
    existingOutputs
      .filter((o) => !excludeId || o.id !== excludeId)
      .map((o) => o.name.toLowerCase())
  );
  let cand = base;
  let idx = 2;
  while (used.has(cand.toLowerCase())) {
    cand = `${base}_${idx}`;
    idx += 1;
  }
  return cand;
}

export function createStringOutput(
  name: string,
  existingOutputs: OutputSpec[],
  items: AssemblyItem[] = []
): StringOutputSpec {
  return {
    id: `out_${uidSuffix()}`,
    name: uniqueOutputName(name || "text", existingOutputs),
    kind: "string",
    items,
  };
}

export function createImageOutput(
  name: string,
  existingOutputs: OutputSpec[],
  init: Partial<ImageOutputSpec> = {}
): ImageOutputSpec {
  const filename = init.filename || "";
  const source: ImageOutputSpec["source"] =
    init.source || (filename ? "attachment" : "unbound");
  return {
    id: `out_img_${uidSuffix()}`,
    name: uniqueOutputName(name || "image", existingOutputs),
    kind: "image",
    source,
    filename: source === "attachment" ? filename : "",
    image_name: source === "attachment" ? init.image_name || filename : "",
    ...(init.turn_seq !== undefined ? { turn_seq: init.turn_seq } : {}),
    ...(init.turn_role !== undefined ? { turn_role: init.turn_role } : {}),
  };
}

export function resolveSessionOutputs(
  session: Partial<ChatSession> | null | undefined,
  turns: ChatTurn[] = [],
  messages: ChatMessage[] = []
): OutputSpec[] {
  const validIds = new Set<number>([
    ...turns.map((t) => Number(t.id)),
    ...messages.map((m) => Number(m.id)),
  ]);
  const rawOutputs = Array.isArray(session?.outputs) ? session.outputs : [];
  if (rawOutputs.length > 0) {
    return rawOutputs.map((o) => {
      if (o.kind === "image") {
        return { ...o };
      }
      const items = (o.items || []).filter((it) => {
        if (it.type === "turn") return validIds.size === 0 || validIds.has(Number(it.turn_id));
        if (it.type === "message") return validIds.size === 0 || validIds.has(Number(it.message_id));
        return true;
      });
      return { ...o, items };
    });
  }
  return [
    {
      id: "out_prompt",
      name: "prompt",
      kind: "string",
      items: resolveAssemblyItems(session, turns, messages),
    },
  ];
}

export function resolveTargetStringOutput(
  outputs: OutputSpec[],
  activeOutputId: string
): StringOutputSpec | null {
  const active = outputs.find((o) => o.id === activeOutputId);
  if (active && active.kind === "string") return active;
  return (outputs.find((o) => o.kind === "string") as StringOutputSpec | undefined) || null;
}

export function toggleTurnInStringOutput(
  outputs: OutputSpec[],
  targetOutputId: string,
  turnId: number
): OutputSpec[] {
  const tid = Number(turnId);
  return outputs.map((o) => {
    if (o.id !== targetOutputId || o.kind !== "string") return o;
    const exists = (o.items || []).some(
      (it) =>
        (it.type === "turn" && Number(it.turn_id) === tid) ||
        (it.type === "message" && Number(it.message_id) === tid)
    );
    const nextItems: AssemblyItem[] = exists
      ? (o.items || []).filter(
          (it) =>
            !(
              (it.type === "turn" && Number(it.turn_id) === tid) ||
              (it.type === "message" && Number(it.message_id) === tid)
            )
        )
      : [...(o.items || []), { id: `turn_${tid}`, type: "turn", turn_id: tid }];
    return { ...o, items: nextItems };
  });
}

export function toggleMessageInStringOutput(
  outputs: OutputSpec[],
  targetOutputId: string,
  messageId: number
): OutputSpec[] {
  return toggleTurnInStringOutput(outputs, targetOutputId, messageId);
}

export function createOutputFromTurn(
  outputs: OutputSpec[],
  turn: Pick<ChatTurn, "id" | "seq">
): { nextOutputs: OutputSpec[]; created: StringOutputSpec } {
  const created = createStringOutput(`turn_${turn.seq}`, outputs, [
    { id: `turn_${turn.id}`, type: "turn", turn_id: Number(turn.id) },
  ]);
  return { nextOutputs: [...outputs, created], created };
}

export function createOutputFromMessage(
  outputs: OutputSpec[],
  message: Pick<ChatMessage, "id" | "seq">
): { nextOutputs: OutputSpec[]; created: StringOutputSpec } {
  const created = createStringOutput(`msg_${message.seq}`, outputs, [
    { id: `turn_${message.id}`, type: "turn", turn_id: Number(message.id) },
  ]);
  return { nextOutputs: [...outputs, created], created };
}

export function applyHighlightSnippetToOutputs(
  outputs: OutputSpec[],
  activeOutputId: string,
  snippet: AssemblyTextItem,
  createNewPort: boolean
): { nextOutputs: OutputSpec[]; focusOutputId: string; targetName: string } {
  const target = !createNewPort ? resolveTargetStringOutput(outputs, activeOutputId) : null;
  if (target) {
    const nextOutputs = outputs.map((o) =>
      o.id === target.id && o.kind === "string"
        ? { ...o, items: [...(o.items || []), snippet] }
        : o
    );
    return { nextOutputs, focusOutputId: target.id, targetName: target.name };
  }
  const baseName = snippet.source_seq ? `clip_${snippet.source_seq}` : "snippet";
  const created = createStringOutput(baseName, outputs, [snippet]);
  return {
    nextOutputs: [...outputs, created],
    focusOutputId: created.id,
    targetName: created.name,
  };
}

export function exportImageToOutputs(
  outputs: OutputSpec[],
  activeOutputId: string,
  att: AttachmentMeta,
  meta: { turnSeq?: number; role?: "request" | "response" | "upload" } = {}
): { nextOutputs: OutputSpec[]; focusOutputId: string; targetName: string; reusedExisting: boolean } {
  const active = outputs.find((o) => o.id === activeOutputId);
  if (active && active.kind === "image" && active.source === "unbound") {
    const nextOutputs = outputs.map((o) =>
      o.id === active.id && o.kind === "image"
        ? {
            ...o,
            source: "attachment" as const,
            filename: att.filename,
            image_name: att.name || att.filename,
            turn_seq: meta.turnSeq ?? att.turn_seq ?? null,
            turn_role: meta.role || att.source_role || "upload",
          }
        : o
    );
    return {
      nextOutputs,
      focusOutputId: active.id,
      targetName: active.name,
      reusedExisting: true,
    };
  }
  const stem = (att.name || att.filename || "image")
    .replace(/\.[^.]+$/, "")
    .replace(/[^a-zA-Z0-9_\u4e00-\u9fff-]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 24);
  const created = createImageOutput(stem || "image", outputs, {
    source: "attachment",
    filename: att.filename,
    image_name: att.name || att.filename,
    turn_seq: meta.turnSeq ?? att.turn_seq ?? null,
    turn_role: meta.role || att.source_role || "upload",
  });
  return {
    nextOutputs: [...outputs, created],
    focusOutputId: created.id,
    targetName: created.name,
    reusedExisting: false,
  };
}

export function shortKindLabel(turn: Pick<ChatTurn, "engine"> | null | undefined): string {
  const eng = String(turn?.engine || "");
  if (eng.startsWith("tagger")) return "反推";
  if (eng.startsWith("llm")) return "模型";
  if (eng.startsWith("fn:")) return "工具";
  if (eng === "mcp" || eng.startsWith("mcp:")) return "外部";
  if (eng === "template" || eng === "direct" || eng.startsWith("random")) return "直出";
  if (eng === "external") return "连线";
  return "文本";
}

export function shortKindLabelFromMessage(msg: ChatMessage | null | undefined): string {
  if (!msg) return "文本";
  if (msg.kind === "user") return "用户";
  const name = String(msg.actor?.name || "").trim();
  if (name) return name.slice(0, 12);
  const eng = String(msg.meta?.engine || msg.actor?.id || "");
  return shortKindLabel({ engine: eng });
}

export function assemblyItemKindKey(
  item: AssemblyItem,
  turn?: Pick<ChatTurn, "engine"> | null,
  message?: ChatMessage | null
): "text" | "external" | "latest" | "separator" | "tagger" | "llm" | "direct" {
  if (item.type === "text") return "text";
  if (item.type === "external") return "external";
  if (item.type === "latest") return "latest";
  if (item.type === "separator") return "separator";
  const eng = String(message?.meta?.engine || message?.actor?.id || turn?.engine || "");
  if (eng.startsWith("tagger")) return "tagger";
  if (eng.startsWith("llm") || message?.kind === "agent") return "llm";
  return "direct";
}

/**
 * Derive the canonical list of assembly items from `session.assembly_items` or legacy pinned turns.
 */
export function resolveAssemblyItems(
  session: Partial<ChatSession> | null | undefined,
  turns: ChatTurn[] = [],
  messages: ChatMessage[] = []
): AssemblyItem[] {
  const validIds = new Set<number>([
    ...turns.map((t) => Number(t.id)),
    ...messages.map((m) => Number(m.id)),
  ]);
  const explicit = Array.isArray(session?.assembly_items) ? session.assembly_items : [];
  if (explicit.length > 0) {
    return explicit.filter((item) => {
      if (item.type === "turn") return validIds.size === 0 || validIds.has(Number(item.turn_id));
      if (item.type === "message") return validIds.size === 0 || validIds.has(Number(item.message_id));
      return true;
    });
  }
  const pinned = turns
    .filter((t) => t.pinned_order !== null && t.pinned_order !== undefined && String(t.response_text || "").trim())
    .sort((a, b) => Number(a.pinned_order) - Number(b.pinned_order) || Number(a.id) - Number(b.id));
  if (!pinned.length) return [];
  const items: AssemblyItem[] = pinned.map((t) => ({
    id: `turn_${t.id}`,
    type: "turn",
    turn_id: Number(t.id),
  }));
  if (session?.append_latest) {
    items.push({ id: "latest", type: "latest" });
  }
  return items;
}

export function insertSeparatorItem(
  items: AssemblyItem[],
  sepKind: AssemblySeparatorKind,
  index?: number
): AssemblyItem[] {
  const sep = createSeparatorItem(sepKind);
  const next = items.map((x) => ({ ...x }));
  if (typeof index === "number" && index >= 0 && index <= next.length) {
    next.splice(index, 0, sep);
  } else {
    next.push(sep);
  }
  return next;
}

export function reorderAssemblyItems(
  items: AssemblyItem[],
  sourceId: string,
  targetId: string
): AssemblyItem[] {
  if (!sourceId || !targetId || sourceId === targetId) return items;
  const next = items.map((x) => ({ ...x }));
  const fromIdx = next.findIndex((x) => x.id === sourceId);
  const toIdx = next.findIndex((x) => x.id === targetId);
  if (fromIdx === -1 || toIdx === -1 || fromIdx === toIdx) return items;
  const [moved] = next.splice(fromIdx, 1);
  next.splice(toIdx, 0, moved);
  return next;
}

export function toggleSeparatorKind(items: AssemblyItem[], itemId: string): AssemblyItem[] {
  return items.map((x) => {
    if (x.id === itemId && x.type === "separator") {
      return {
        ...x,
        sep_kind: x.sep_kind === "comma" ? "newline" : "comma",
      };
    }
    return x;
  });
}

export function removeAssemblyItem(items: AssemblyItem[], itemId: string): AssemblyItem[] {
  return items.filter((x) => x.id !== itemId);
}

export function upsertTextAssemblyItem(
  items: AssemblyItem[],
  textItem: AssemblyTextCapsule
): AssemblyItem[] {
  const exists = items.some((x) => x.id === textItem.id);
  if (exists) {
    return items.map((x) => (x.id === textItem.id ? textItem : x));
  }
  return [...items, textItem];
}

type Segment =
  | { kind: "content"; text: string }
  | { kind: "sep"; value: string; afterSkipped: boolean };

/**
 * Deterministic client-side preview concatenation matching SPEC §6.2.
 * Useful for instant UI feedback while server `/assemble` persists and resolves Jinja2/rules.
 */
export function previewAssembledOutput(
  items: AssemblyItem[],
  {
    turns = [],
    messages = [],
    externalText = "",
    joinMode = "newline",
    draftPrompt = "",
    allowFallback = true,
  }: {
    turns?: ChatTurn[];
    messages?: ChatMessage[];
    externalText?: string;
    joinMode?: "newline" | "comma";
    draftPrompt?: string;
    allowFallback?: boolean;
  } = {}
): string {
  const turnsById = new Map(turns.map((t) => [Number(t.id), t]));
  const msgsById = new Map(messages.map((m) => [Number(m.id), m]));
  const nonEmptyTurns = turns.filter((t) => String(t.response_text || "").trim());
  const nonEmptyMsgs = messages.filter(
    (m) => m.meta?.status !== "error" && String(m.text || m.rendered_text || "").trim()
  );
  const latestTurn = nonEmptyTurns.length ? nonEmptyTurns[nonEmptyTurns.length - 1] : null;
  const latestMsg = nonEmptyMsgs.length ? nonEmptyMsgs[nonEmptyMsgs.length - 1] : null;
  const explicitIds = new Set<number>(
    items
      .filter(
        (i): i is Extract<AssemblyItem, { type: "turn" | "message" }> =>
          i.type === "turn" || i.type === "message"
      )
      .map((i) => Number(i.type === "turn" ? i.turn_id : i.message_id))
  );

  const hasContentItems = items.some((i) => i.type !== "separator");

  // 1. Separator-only guard: fall back through auto_latest -> draft_prompt -> empty (primary slot only)
  if (!items.length || !hasContentItems) {
    if (!allowFallback) return "";
    if (latestTurn) return String(latestTurn.response_text || "").trim();
    if (latestMsg) return String(latestMsg.text || latestMsg.rendered_text || "").trim();
    if (draftPrompt.trim()) return draftPrompt.trim();
    return "";
  }

  // 2. Resolve each item into segments
  const rawSegments: Segment[] = [];
  let skippedEmpty = false;

  for (const item of items) {
    if (item.type === "separator") {
      rawSegments.push({
        kind: "sep",
        value: item.sep_kind === "comma" ? ", " : "\n",
        afterSkipped: skippedEmpty,
      });
      skippedEmpty = false;
      continue;
    }

    let resolved = "";
    if (item.type === "turn") {
      const t = turnsById.get(Number(item.turn_id));
      const m = msgsById.get(Number(item.turn_id));
      resolved = String(t?.response_text || m?.text || m?.rendered_text || "").trim();
    } else if (item.type === "message") {
      const m = msgsById.get(Number(item.message_id));
      resolved = String(m?.text || m?.rendered_text || "").trim();
    } else if (item.type === "latest") {
      if (latestTurn && !explicitIds.has(Number(latestTurn.id))) {
        resolved = String(latestTurn.response_text || "").trim();
      } else if (!latestTurn && latestMsg && !explicitIds.has(Number(latestMsg.id))) {
        resolved = String(latestMsg.text || latestMsg.rendered_text || "").trim();
      }
    } else if (item.type === "external") {
      resolved = String(externalText || "").trim();
    } else if (item.type === "text") {
      resolved = String(item.content || "").trim();
    }

    if (resolved) {
      rawSegments.push({ kind: "content", text: resolved });
      skippedEmpty = false;
    } else {
      skippedEmpty = true;
    }
  }

  // 3. Clean edge & empty-slot separators deterministically
  const cleaned: Segment[] = [];
  for (const seg of rawSegments) {
    if (seg.kind === "sep") {
      // Drop leading separator
      if (cleaned.length === 0) continue;
      // When empty content slot was skipped between two separators [sepA, empty, sepB], keep sepA and drop sepB
      if (seg.afterSkipped && cleaned[cleaned.length - 1].kind === "sep") continue;
    }
    cleaned.push(seg);
  }
  while (cleaned.length > 0 && cleaned[cleaned.length - 1].kind === "sep") {
    cleaned.pop();
  }

  if (cleaned.length === 0) {
    return "";
  }

  // 4. Concatenate left-to-right
  const hasExplicitSep = cleaned.some((seg) => seg.kind === "sep");
  const fallbackJoiner = !hasExplicitSep && joinMode === "comma" ? ", " : "\n";

  let out = "";
  let pendingSeps: string[] = [];
  for (const seg of cleaned) {
    if (seg.kind === "sep") {
      pendingSeps.push(seg.value);
    } else {
      if (!out) {
        out = seg.text;
      } else {
        const seps = pendingSeps.length > 0 ? pendingSeps : [fallbackJoiner];
        if (seps[0] === ", ") {
          out = out.replace(/[ ,]*,[ ,]*$/, "");
        }
        out = out ? out + seps.join("") + seg.text : seg.text;
      }
      pendingSeps = [];
    }
  }

  return out.trim();
}

const MSG_REF_RE = /\bmsg\s*\(\s*(\d+)\s*\)/g;
const TURN_REF_RE = /\bturn\s*\(\s*(\d+)\s*\)/g;
const LATEST_REF_RE = /\blatest\b/;
const EXTERNAL_REF_RE = /\{\{[\s\S]*?\bexternal\b[\s\S]*?\}\}|\{%[\s\S]*?\bexternal\b[\s\S]*?%\}/;
const DYNAMIC_TPL_RE =
  /\{\{[\s\S]*?\b(?:seed|wc|wildcard|pick|random_lib|lib|preset|tpl|template)\b[\s\S]*?\}\}|\{%[\s\S]*?%\}/;

export function collectExcerptReferencedMessageIds(outputs: OutputSpec[]): Set<number> {
  const ids = new Set<number>();
  for (const o of outputs || []) {
    if (o.kind !== "string") continue;
    for (const item of o.items || []) {
      if (item.type === "text") {
        if (item.source_message_id !== undefined) ids.add(Number(item.source_message_id));
        if (item.source_turn_id !== undefined) ids.add(Number(item.source_turn_id));
      }
    }
  }
  return ids;
}

/**
 * Client-side per-port determinism badge computation matching backend `compute_port_determinism`.
 */
export function computePortDeterminism(
  outputs: OutputSpec[],
  messages: ChatMessage[],
  turns: ChatTurn[] = []
): PortDeterminism[] {
  const msgsById = new Map(messages.map((m) => [Number(m.id), m]));
  const msgsBySeq = new Map(messages.map((m) => [Number(m.seq), m]));
  const turnsBySeq = new Map(turns.map((t) => [Number(t.seq), t]));

  const isUnlockedReplayable = (m: ChatMessage | undefined | null): boolean => {
    if (!m) return false;
    const meta = m.meta || {};
    if (meta.replayable === false || meta.edited) return false;
    const actor = m.actor || ({} as ChatMessage["actor"]);
    if (actor.origin === "mcp" || actor.protocol === "MCP") return false;
    return !m.locked;
  };

  const nonEmptyMsgs = messages.filter(
    (m) => m.meta?.status !== "error" && String(m.text || m.rendered_text || "").trim()
  );
  const latestMsg = nonEmptyMsgs.length ? nonEmptyMsgs[nonEmptyMsgs.length - 1] : null;
  const primaryStringIdx = (outputs || []).findIndex((o) => o?.kind === "string");

  return (outputs || []).map((outSpec, idx) => {
    if (outSpec.kind === "image") {
      const src = String(outSpec.source || "unbound").toLowerCase();
      if (src === "wired") {
        return {
          id: outSpec.id,
          name: outSpec.name,
          status: "wired",
          affected_seqs: [],
          uses_wired: true,
          label: "随连线变",
        };
      }
      return {
        id: outSpec.id,
        name: outSpec.name,
        status: "fixed",
        affected_seqs: [],
        uses_wired: false,
        label: "固定输出",
      };
    }

    const items = outSpec.items || [];
    const hasContent = items.some((i) => i.type !== "separator");
    const affectedSeqs: number[] = [];
    let usesWired = false;
    let hasDynamicTemplate = false;

    const checkMsgUnlocked = (m: ChatMessage | undefined | null) => {
      if (m && isUnlockedReplayable(m)) {
        const s = Number(m.seq);
        if (!affectedSeqs.includes(s)) affectedSeqs.push(s);
      }
    };

    if (items.length > 0 && hasContent) {
      for (const item of items) {
        if (item.type === "external") {
          usesWired = true;
        } else if (item.type === "turn") {
          const m = msgsById.get(Number(item.turn_id));
          checkMsgUnlocked(m);
        } else if (item.type === "message") {
          const m = msgsById.get(Number(item.message_id));
          checkMsgUnlocked(m);
        } else if (item.type === "latest") {
          checkMsgUnlocked(latestMsg);
        } else if (
          item.type === "text" &&
          item.source_turn_id === undefined &&
          item.source_message_id === undefined
        ) {
          const tpl = String(item.content || "");
          if (EXTERNAL_REF_RE.test(tpl)) usesWired = true;
          if (DYNAMIC_TPL_RE.test(tpl)) hasDynamicTemplate = true;
          for (const mm of tpl.matchAll(MSG_REF_RE)) {
            checkMsgUnlocked(msgsBySeq.get(Number(mm[1])));
          }
          for (const tm of tpl.matchAll(TURN_REF_RE)) {
            const t = turnsBySeq.get(Number(tm[1]));
            if (t) checkMsgUnlocked(msgsById.get(Number(t.id)));
          }
          if (LATEST_REF_RE.test(tpl) && (tpl.includes("{{") || tpl.includes("{%"))) {
            checkMsgUnlocked(latestMsg);
          }
        }
      }
    } else if (idx === primaryStringIdx) {
      checkMsgUnlocked(latestMsg);
    }

    affectedSeqs.sort((a, b) => a - b);
    if (affectedSeqs.length > 0) {
      return {
        id: outSpec.id,
        name: outSpec.name,
        status: "replay",
        affected_seqs: affectedSeqs,
        uses_wired: usesWired,
        label: "每次重算",
      };
    }
    if (hasDynamicTemplate) {
      return {
        id: outSpec.id,
        name: outSpec.name,
        status: "replay",
        affected_seqs: [],
        uses_wired: usesWired,
        label: "每次重算",
      };
    }
    if (usesWired) {
      return {
        id: outSpec.id,
        name: outSpec.name,
        status: "wired",
        affected_seqs: [],
        uses_wired: true,
        label: "随连线变",
      };
    }
    return {
      id: outSpec.id,
      name: outSpec.name,
      status: "fixed",
      affected_seqs: [],
      uses_wired: false,
      label: "固定输出",
    };
  });
}
