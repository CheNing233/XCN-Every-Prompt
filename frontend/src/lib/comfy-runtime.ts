/**
 * Loosely-coupled ComfyUI HTTP + WebSocket runtime adapter for the standalone WebUI.
 * Talks only to standard ComfyUI endpoints (`/queue`, `/history`, `/prompt`, `/interrupt`, `/ws`, `/view`)
 * and degrades gracefully when ComfyUI is offline or unavailable.
 */

export type ComfyApiPrompt = Record<
  string,
  {
    class_type: string;
    inputs: Record<string, unknown>;
    _meta?: { title?: string; [key: string]: unknown };
  }
>;

export interface ComfyHistoryMediaItem {
  filename: string;
  subfolder: string;
  type: string;
  url: string;
  media_type: "image" | "video";
  nodeId: string;
  format?: string;
}

export interface ComfyHistoryEntry {
  promptId: string;
  number: number;
  statusStr: "success" | "error" | "unknown";
  completed: boolean;
  timestampMs?: number;
  apiPrompt: ComfyApiPrompt | null;
  nodeCount: number;
  xcnNodeIds: string[];
  echoNodeIds: string[];
  mediaItems: ComfyHistoryMediaItem[];
  errorMessage?: string;
}

export interface ComfyQueueItem {
  number: number;
  promptId: string;
  nodeCount: number;
  hasXcn: boolean;
  hasEcho: boolean;
}

export interface ComfyQueueSnapshot {
  running: ComfyQueueItem[];
  pending: ComfyQueueItem[];
}

export interface ComfyLoadedWorkflow {
  source: "file" | "history";
  label: string;
  prompt: ComfyApiPrompt;
  nodeCount: number;
  xcnNodeIds: string[];
  echoNodeIds: string[];
  loadedAt: number;
  historyPromptId?: string;
}

export interface ComfyLiveProgress {
  promptId?: string;
  nodeId?: string | null;
  nodeLabel?: string;
  value?: number;
  max?: number;
}

const VIDEO_EXT_RE = /\.(mp4|webm|mov|mkv|avi|m4v)$/i;

export function isVideoFilename(filename: string, format?: string): boolean {
  if (format && format.toLowerCase().startsWith("video/")) return true;
  return VIDEO_EXT_RE.test(String(filename || ""));
}

export function buildComfyViewUrl(filename: string, type = "output", subfolder = ""): string {
  const qs = new URLSearchParams({ filename, type });
  if (subfolder) qs.set("subfolder", subfolder);
  return `/view?${qs.toString()}`;
}

export function inspectApiPrompt(raw: unknown): {
  valid: boolean;
  isCanvasGraph?: boolean;
  prompt?: ComfyApiPrompt;
  nodeCount: number;
  xcnNodeIds: string[];
  echoNodeIds: string[];
  error?: string;
} {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    return { valid: false, nodeCount: 0, xcnNodeIds: [], echoNodeIds: [], error: "JSON 根节点必须是对象" };
  }
  const obj = raw as Record<string, unknown>;
  // Detect standard ComfyUI Canvas Graph JSON (not directly executable by POST /prompt)
  if (Array.isArray(obj.nodes) && (Array.isArray(obj.links) || typeof obj.version === "number")) {
    return {
      valid: false,
      isCanvasGraph: true,
      nodeCount: obj.nodes.length,
      xcnNodeIds: [],
      echoNodeIds: [],
      error:
        "检测到 ComfyUI 画布工作流格式（Graph JSON）。请在 ComfyUI 中使用「导出 (API)」，或直接从下方运行历史记录中选用已跑过的工作流。",
    };
  }

  // Also accept wrapper objects like { prompt: { "1": { class_type: ... } } }
  const candidate =
    obj.prompt && typeof obj.prompt === "object" && !Array.isArray(obj.prompt)
      ? (obj.prompt as Record<string, unknown>)
      : obj;

  const entries = Object.entries(candidate);
  const validNodes: ComfyApiPrompt = {};
  const xcnNodeIds: string[] = [];
  const echoNodeIds: string[] = [];

  for (const [nid, spec] of entries) {
    if (!spec || typeof spec !== "object" || Array.isArray(spec)) continue;
    const s = spec as Record<string, unknown>;
    if (typeof s.class_type !== "string" || !s.class_type.trim()) continue;
    const inputs =
      s.inputs && typeof s.inputs === "object" && !Array.isArray(s.inputs)
        ? (s.inputs as Record<string, unknown>)
        : {};
    validNodes[nid] = {
      class_type: s.class_type,
      inputs,
      ...(s._meta && typeof s._meta === "object" ? { _meta: s._meta as { title?: string } } : {}),
    };
    if (s.class_type === "XCN_EveryPrompt") xcnNodeIds.push(nid);
    if (s.class_type === "XCN_Echo") echoNodeIds.push(nid);
  }

  const nodeCount = Object.keys(validNodes).length;
  if (nodeCount === 0) {
    return {
      valid: false,
      nodeCount: 0,
      xcnNodeIds: [],
      echoNodeIds: [],
      error: "未识别到有效的 ComfyUI API 节点（需要包含 class_type 与 inputs）",
    };
  }
  return { valid: true, prompt: validNodes, nodeCount, xcnNodeIds, echoNodeIds };
}

function parseQueueRow(row: unknown): ComfyQueueItem | null {
  if (!Array.isArray(row) || row.length < 3) return null;
  const num = Number(row[0] ?? 0);
  const promptId = String(row[1] ?? "");
  const graph = row[2];
  const info = inspectApiPrompt(graph);
  return {
    number: Number.isFinite(num) ? num : 0,
    promptId,
    nodeCount: info.nodeCount,
    hasXcn: info.xcnNodeIds.length > 0,
    hasEcho: info.echoNodeIds.length > 0,
  };
}

export async function fetchComfyQueue(): Promise<ComfyQueueSnapshot> {
  const res = await fetch("/queue", { cache: "no-store" });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const data = (await res.json()) as {
    queue_running?: unknown[];
    queue_pending?: unknown[];
  };
  const running = (Array.isArray(data.queue_running) ? data.queue_running : [])
    .map(parseQueueRow)
    .filter((x): x is ComfyQueueItem => x !== null);
  const pending = (Array.isArray(data.queue_pending) ? data.queue_pending : [])
    .map(parseQueueRow)
    .filter((x): x is ComfyQueueItem => x !== null);
  return { running, pending };
}

function extractOutputsMedia(outputs: unknown): ComfyHistoryMediaItem[] {
  if (!outputs || typeof outputs !== "object") return [];
  const items: ComfyHistoryMediaItem[] = [];
  const seen = new Set<string>();

  for (const [nodeId, nodeOut] of Object.entries(outputs as Record<string, unknown>)) {
    if (!nodeOut || typeof nodeOut !== "object") continue;
    const outObj = nodeOut as Record<string, unknown>;
    for (const bucketKey of ["videos", "gifs", "images"] as const) {
      const list = outObj[bucketKey];
      if (!Array.isArray(list)) continue;
      for (const rawItem of list) {
        if (!rawItem || typeof rawItem !== "object") continue;
        const it = rawItem as Record<string, unknown>;
        const filename = String(it.filename || "").trim();
        if (!filename) continue;
        const subfolder = String(it.subfolder || "").trim();
        const type = String(it.type || "output").trim() || "output";
        const format = typeof it.format === "string" ? it.format : undefined;
        const dedupKey = `${type}:${subfolder}:${filename}`;
        if (seen.has(dedupKey)) continue;
        seen.add(dedupKey);
        const media_type: "image" | "video" =
          bucketKey === "videos" || isVideoFilename(filename, format) ? "video" : "image";
        items.push({
          filename,
          subfolder,
          type,
          url: buildComfyViewUrl(filename, type, subfolder),
          media_type,
          nodeId,
          format,
        });
      }
    }
  }
  return items;
}

function extractHistoryTimestamp(statusObj: unknown): number | undefined {
  if (!statusObj || typeof statusObj !== "object") return undefined;
  const msgs = (statusObj as Record<string, unknown>).messages;
  if (!Array.isArray(msgs)) return undefined;
  let latest: number | undefined;
  for (const m of msgs) {
    if (!Array.isArray(m) || m.length < 2) continue;
    const payload = m[1];
    if (payload && typeof payload === "object") {
      const ts = Number((payload as Record<string, unknown>).timestamp);
      if (Number.isFinite(ts) && ts > 0) {
        latest = latest === undefined ? ts : Math.max(latest, ts);
      }
    }
  }
  return latest;
}

export async function fetchComfyHistory(maxItems = 40): Promise<ComfyHistoryEntry[]> {
  const res = await fetch(`/history?max_items=${encodeURIComponent(String(maxItems))}`, {
    cache: "no-store",
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const raw = (await res.json()) as Record<string, unknown>;
  if (!raw || typeof raw !== "object") return [];

  const entries: ComfyHistoryEntry[] = [];
  for (const [promptId, value] of Object.entries(raw)) {
    if (!value || typeof value !== "object") continue;
    const rec = value as Record<string, unknown>;
    const promptTuple = Array.isArray(rec.prompt) ? rec.prompt : [];
    const num = Number(promptTuple[0] ?? 0);
    const inspected = inspectApiPrompt(promptTuple[2]);
    const statusObj = (rec.status && typeof rec.status === "object"
      ? rec.status
      : {}) as Record<string, unknown>;
    const rawStatus = String(statusObj.status_str || "").toLowerCase();
    const statusStr: "success" | "error" | "unknown" =
      rawStatus === "success" ? "success" : rawStatus === "error" ? "error" : "unknown";
    let errorMessage: string | undefined;
    if (statusStr === "error" && Array.isArray(statusObj.messages)) {
      const errEntry = statusObj.messages.find(
        (m) => Array.isArray(m) && m[0] === "execution_error"
      );
      if (Array.isArray(errEntry) && errEntry[1] && typeof errEntry[1] === "object") {
        errorMessage = String((errEntry[1] as Record<string, unknown>).exception_message || "");
      }
    }

    entries.push({
      promptId,
      number: Number.isFinite(num) ? num : 0,
      statusStr,
      completed: Boolean(statusObj.completed),
      timestampMs: extractHistoryTimestamp(statusObj),
      apiPrompt: inspected.valid ? inspected.prompt ?? null : null,
      nodeCount: inspected.nodeCount,
      xcnNodeIds: inspected.xcnNodeIds,
      echoNodeIds: inspected.echoNodeIds,
      mediaItems: extractOutputsMedia(rec.outputs),
      errorMessage,
    });
  }

  entries.sort((a, b) => {
    if (b.number !== a.number) return b.number - a.number;
    return (b.timestampMs ?? 0) - (a.timestampMs ?? 0);
  });
  return entries;
}

export type SeedControlMode = "fixed" | "increment" | "decrement" | "randomize";

export const MAX_SEED = 2147483647;

export function generateRandomSeed(): number {
  return Math.floor(Math.random() * (MAX_SEED - 1)) + 1;
}

export function normalizeSeedControlMode(raw: unknown): SeedControlMode {
  const s = String(raw || "").trim().toLowerCase();
  if (s === "fixed" || s === "increment" || s === "decrement" || s === "randomize") {
    return s;
  }
  return "randomize";
}

export function computeNextSeedAfterRun(currentSeed: number, mode: SeedControlMode): number {
  const cur = Number.isFinite(currentSeed) ? Math.max(0, Math.floor(currentSeed)) : 0;
  if (mode === "fixed") return cur;
  if (mode === "increment") return cur >= MAX_SEED ? 0 : cur + 1;
  if (mode === "decrement") return cur <= 0 ? MAX_SEED : cur - 1;
  return generateRandomSeed();
}

export interface SnapshotFixRunOptions {
  snapshotId: number;
  unlockSeed: boolean;
  lockedSeed?: number;
}

export async function submitComfyPrompt(
  apiPrompt: ComfyApiPrompt,
  opts: {
    clientId: string;
    sessionId?: string;
    bindSession?: boolean;
    seed?: number;
    syncUnwiredSeeds?: boolean;
    snapshotFix?: SnapshotFixRunOptions | null;
    extraWorkflow?: Record<string, unknown>;
  }
): Promise<{ prompt_id: string; number?: number; node_errors?: Record<string, unknown> }> {
  const cloned = JSON.parse(JSON.stringify(apiPrompt)) as ComfyApiPrompt;
  const fix = opts.snapshotFix || null;
  const hasExplicitSeed = typeof opts.seed === "number" && Number.isFinite(opts.seed);
  const runSeed = hasExplicitSeed ? Math.max(0, Math.floor(opts.seed as number)) : generateRandomSeed();
  const shouldSyncDownstreamSeeds = fix
    ? Boolean(fix.unlockSeed)
    : Boolean(opts.syncUnwiredSeeds ?? hasExplicitSeed);

  for (const spec of Object.values(cloned)) {
    if (!spec || typeof spec !== "object" || !spec.inputs) continue;
    if (opts.bindSession && opts.sessionId && spec.class_type === "XCN_EveryPrompt") {
      let cstate: Record<string, unknown> = {};
      if (typeof spec.inputs.composer_state === "string" && spec.inputs.composer_state.trim()) {
        try {
          const parsed = JSON.parse(spec.inputs.composer_state);
          if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
            cstate = parsed as Record<string, unknown>;
          }
        } catch {
          cstate = {};
        }
      }
      cstate.session_id = opts.sessionId;
      if (fix) {
        cstate.active_snapshot_id = fix.snapshotId;
        cstate.active_snapshot_override = fix.snapshotId;
        cstate.snapshot_unlock_seed = Boolean(fix.unlockSeed);
      } else {
        delete cstate.active_snapshot_id;
        cstate.active_snapshot_override = null;
        delete cstate.snapshot_unlock_seed;
      }
      spec.inputs.composer_state = JSON.stringify(cstate);
      if (fix && !fix.unlockSeed && typeof fix.lockedSeed === "number" && Number.isFinite(fix.lockedSeed)) {
        if (typeof spec.inputs.seed === "number") {
          spec.inputs.seed = fix.lockedSeed;
        }
      } else if (typeof spec.inputs.seed === "number") {
        spec.inputs.seed = runSeed;
      }
    }
    if (opts.bindSession && opts.sessionId && spec.class_type === "XCN_Echo") {
      const rawSid = spec.inputs.session_id;
      if (!Array.isArray(rawSid) && !String(rawSid ?? "").trim()) {
        spec.inputs.session_id = opts.sessionId;
      }
    }
    if (shouldSyncDownstreamSeeds) {
      for (const seedKey of ["seed", "noise_seed"] as const) {
        if (typeof spec.inputs[seedKey] === "number") {
          spec.inputs[seedKey] = runSeed;
        }
      }
    }
  }

  const body: Record<string, unknown> = {
    prompt: cloned,
    client_id: opts.clientId,
  };
  const extraPngInfo: Record<string, unknown> = {};
  if (opts.extraWorkflow && typeof opts.extraWorkflow === "object") {
    extraPngInfo.workflow = opts.extraWorkflow;
  }
  if (opts.bindSession && opts.sessionId) {
    extraPngInfo.xcn_session_id = opts.sessionId;
  }
  if (Object.keys(extraPngInfo).length > 0) {
    body.extra_data = {
      extra_pnginfo: extraPngInfo,
    };
  }

  const res = await fetch("/prompt", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = (await res.json().catch(() => ({}))) as {
    prompt_id?: string;
    number?: number;
    error?: { message?: string } | string;
    node_errors?: Record<string, unknown>;
  };
  if (!res.ok || !data.prompt_id) {
    const errMsg =
      typeof data.error === "string"
        ? data.error
        : data.error?.message || `提交工作流失败 (HTTP ${res.status})`;
    throw new Error(errMsg);
  }
  return {
    prompt_id: data.prompt_id,
    number: data.number,
    node_errors: data.node_errors,
  };
}

export async function interruptComfyExecution(): Promise<void> {
  const res = await fetch("/interrupt", { method: "POST" });
  if (!res.ok) throw new Error(`中断失败 (HTTP ${res.status})`);
}

export async function cancelComfyQueueItems(promptIds: string[]): Promise<void> {
  if (!promptIds.length) return;
  const res = await fetch("/queue", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ delete: promptIds }),
  });
  if (!res.ok) throw new Error(`移除队列项失败 (HTTP ${res.status})`);
}

export async function clearComfyPendingQueue(): Promise<void> {
  const res = await fetch("/queue", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ clear: true }),
  });
  if (!res.ok) throw new Error(`清空队列失败 (HTTP ${res.status})`);
}

export async function deleteComfyHistoryItems(promptIds?: string[]): Promise<void> {
  const payload = promptIds && promptIds.length > 0 ? { delete: promptIds } : { clear: true };
  const res = await fetch("/history", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`清理历史失败 (HTTP ${res.status})`);
}

export interface ComfyWsHandlers {
  clientId: string;
  onConnectionChange?: (connected: boolean) => void;
  onQueueRemaining?: (remaining: number) => void;
  onExecuting?: (data: { node: string | null; prompt_id?: string }) => void;
  onProgress?: (data: { value: number; max: number; prompt_id?: string; node?: string }) => void;
  onExecuted?: (data: { node?: string; prompt_id?: string; output?: Record<string, unknown> }) => void;
  onExecutionError?: (data: { prompt_id?: string; node_id?: string; exception_message?: string }) => void;
  onExecutionSuccess?: (data: { prompt_id?: string }) => void;
  onXcnSessionUpdated?: (data: Record<string, unknown>) => void;
  onXcnProjectsUpdated?: (data: Record<string, unknown>) => void;
  onXcnSnapshotUpdated?: (data: Record<string, unknown>) => void;
}

export function connectComfyWebSocket(handlers: ComfyWsHandlers): () => void {
  if (typeof window === "undefined" || typeof WebSocket === "undefined") {
    return () => {};
  }
  let closed = false;
  let ws: WebSocket | null = null;
  let retryTimer: number | null = null;
  let retryDelay = 1200;

  const scheduleReconnect = () => {
    if (closed) return;
    if (retryTimer !== null) window.clearTimeout(retryTimer);
    retryTimer = window.setTimeout(() => {
      retryTimer = null;
      connect();
    }, retryDelay);
    retryDelay = Math.min(retryDelay * 1.6, 10000);
  };

  const connect = () => {
    if (closed) return;
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${proto}//${window.location.host}/ws?clientId=${encodeURIComponent(handlers.clientId)}`;
    try {
      ws = new WebSocket(url);
    } catch {
      handlers.onConnectionChange?.(false);
      scheduleReconnect();
      return;
    }

    ws.onopen = () => {
      retryDelay = 1200;
      handlers.onConnectionChange?.(true);
    };

    ws.onclose = () => {
      handlers.onConnectionChange?.(false);
      scheduleReconnect();
    };

    ws.onerror = () => {
      // onclose will handle reconnect
    };

    ws.onmessage = (ev) => {
      if (typeof ev.data !== "string") return;
      try {
        const msg = JSON.parse(ev.data) as { type?: string; data?: Record<string, unknown> };
        const type = String(msg.type || "");
        const data = msg.data && typeof msg.data === "object" ? msg.data : {};
        if (type === "status") {
          const execInfo = (data.status as Record<string, unknown> | undefined)?.exec_info as
            | Record<string, unknown>
            | undefined;
          const rem = Number(execInfo?.queue_remaining ?? 0);
          if (Number.isFinite(rem)) handlers.onQueueRemaining?.(rem);
        } else if (type === "executing") {
          handlers.onExecuting?.({
            node: data.node == null ? null : String(data.node),
            prompt_id: data.prompt_id ? String(data.prompt_id) : undefined,
          });
        } else if (type === "progress") {
          handlers.onProgress?.({
            value: Number(data.value ?? 0),
            max: Number(data.max ?? 0),
            prompt_id: data.prompt_id ? String(data.prompt_id) : undefined,
            node: data.node ? String(data.node) : undefined,
          });
        } else if (type === "executed") {
          handlers.onExecuted?.({
            node: data.node ? String(data.node) : undefined,
            prompt_id: data.prompt_id ? String(data.prompt_id) : undefined,
            output:
              data.output && typeof data.output === "object"
                ? (data.output as Record<string, unknown>)
                : undefined,
          });
        } else if (type === "execution_error") {
          handlers.onExecutionError?.({
            prompt_id: data.prompt_id ? String(data.prompt_id) : undefined,
            node_id: data.node_id ? String(data.node_id) : undefined,
            exception_message: data.exception_message ? String(data.exception_message) : undefined,
          });
        } else if (type === "execution_success") {
          handlers.onExecutionSuccess?.({
            prompt_id: data.prompt_id ? String(data.prompt_id) : undefined,
          });
        } else if (type === "xcn.session_updated") {
          handlers.onXcnSessionUpdated?.(data);
        } else if (type === "xcn.projects_updated") {
          handlers.onXcnProjectsUpdated?.(data);
        } else if (type === "xcn.snapshot_updated") {
          handlers.onXcnSnapshotUpdated?.(data);
        }
      } catch {
        // ignore non-JSON frames
      }
    };
  };

  connect();

  return () => {
    closed = true;
    if (retryTimer !== null) window.clearTimeout(retryTimer);
    try {
      ws?.close();
    } catch {
      // ignore
    }
  };
}
