/**
 * Loosely-coupled ComfyUI HTTP + WebSocket runtime adapter for the standalone WebUI.
 * Talks only to standard ComfyUI endpoints (`/queue`, `/history`, `/prompt`, `/interrupt`, `/ws`, `/view`)
 * and degrades gracefully when ComfyUI is offline or unavailable.
 */

import type { ChatSession, WorkflowProject } from "./api";
import type { CanvasTabInfo } from "./canvas-bridge";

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
  sessionIds: string[];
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
    sessionIds: info.xcnNodeIds.map((id) =>
      String(readNodeState(info.prompt?.[id]?.inputs.composer_state)?.session_id || "")
    ).filter(Boolean),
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

export function normalizedWorkflowKey(value: unknown): string {
  return String(value || "").trim().replace(/\\/g, "/").replace(/^\/+/, "")
    .replace(/^workflows\//i, "").replace(/\.json$/i, "").toLowerCase();
}

export function matchesProjectCanvas(
  tab: Pick<CanvasTabInfo, "workflowKey" | "tabKey">,
  project: WorkflowProject
): boolean {
  if (project.disconnected) return false;
  if (project.is_temporary) return Boolean(project.tab_key && tab.tabKey === project.tab_key && !tab.workflowKey);
  const key = normalizedWorkflowKey(project.workflow_key);
  return Boolean(key && normalizedWorkflowKey(tab.workflowKey) === key);
}

export function selectCanvasTab(
  tabs: CanvasTabInfo[], project: WorkflowProject | null, selectedId: string | null, sourceId?: string
): CanvasTabInfo | null {
  const eligible = project ? tabs.filter((tab) => matchesProjectCanvas(tab, project)) : tabs;
  return eligible.find((tab) => tab.tabId === selectedId)
    ?? eligible.find((tab) => tab.tabId === sourceId)
    ?? eligible.find((tab) => tab.xcnNodeIds.length > 0)
    ?? eligible[0] ?? null;
}

function readNodeState(raw: unknown): Record<string, unknown> | null {
  try {
    const value = typeof raw === "string" ? JSON.parse(raw) : raw;
    return value && typeof value === "object" && !Array.isArray(value) ? value : null;
  } catch {
    return null;
  }
}

export function promptMatchesProject(prompt: ComfyApiPrompt, project: WorkflowProject): boolean {
  if (project.disconnected) return false;
  const nodes = Object.values(prompt).filter((node) => node.class_type === "XCN_EveryPrompt");
  return nodes.length > 0 && nodes.every((node) => {
    const state = readNodeState(node.inputs?.composer_state);
    const pid = String(state?.project_id || "").trim();
    const key = normalizedWorkflowKey(state?.workflow_key);
    return Boolean((pid || key) && (!pid || pid === project.id) &&
      (!key || key === normalizedWorkflowKey(project.workflow_key)));
  });
}

export interface SessionRunDraft {
  sessionId: string;
  prompt: string;
  engine: string;
  state: Record<string, unknown>;
}

export interface SnapshotFixRunOptions {
  snapshotId: number;
  unlockSeed: boolean;
  lockedSeed?: number;
}

/** Keep the workflow saved into PNG metadata consistent with the API graph.
 * The live LiteGraph object and cached template must remain untouched.
 */
function workflowForRun(
  raw: Record<string, unknown>, prompt: ComfyApiPrompt, privateRun: boolean
): Record<string, unknown> {
  const workflow = JSON.parse(JSON.stringify(raw));
  const sample = Object.values(prompt).find((node) => node.class_type === "XCN_EveryPrompt");
  if (!sample) return workflow;
  const rewrite = (nodes: unknown, root: boolean) => {
    if (!Array.isArray(nodes)) return;
    for (const node of nodes) {
      if (node?.type !== "XCN_EveryPrompt" || !Array.isArray(node.widgets_values)) continue;
      const values = node.widgets_values;
      const target = root ? prompt[String(node.id)] : sample;
      if (target?.class_type !== "XCN_EveryPrompt") continue;
      const inputs = target.inputs;
      for (let i = values.length - 1; i >= 0; i--) {
        const old = readNodeState(values[i]);
        if (!old || !("session_id" in old || "snapshot_mode" in old || "project_id" in old)) continue;
        const state = readNodeState(inputs.composer_state) || {};
        delete state.xcn_run_source;
        delete state.active_snapshot_override;
        delete state.active_snapshot_id;
        delete state.snapshot_unlock_seed;
        values[i] = JSON.stringify(privateRun ? { snapshot_mode: "final_only" } : state);
        values[0] = privateRun ? "" : inputs.prompt;
        if (typeof values[4] === "number" && typeof inputs.seed === "number") values[4] = inputs.seed;
        if (values[3] === "live" || values[3] === "frozen") values[3] = "frozen";
        break;
      }
    }
  };
  rewrite(workflow.nodes, true);
  if (Array.isArray(workflow.definitions?.subgraphs)) {
    for (const subgraph of workflow.definitions.subgraphs) rewrite(subgraph?.nodes, false);
  }
  return workflow;
}

export async function submitComfyPrompt(
  apiPrompt: ComfyApiPrompt,
  opts: {
    clientId: string;
    sessionId?: string;
    bindSession?: boolean;
    session?: ChatSession;
    project?: WorkflowProject | null;
    draft?: SessionRunDraft | null;
    source?: "canvas" | "cache" | "template";
    seed?: number;
    syncUnwiredSeeds?: boolean;
    snapshotFix?: SnapshotFixRunOptions | null;
    extraWorkflow?: Record<string, unknown>;
  }
): Promise<{ prompt_id: string; number?: number; node_errors?: Record<string, unknown> }> {
  const project = opts.project;
  const sid = opts.sessionId;
  const fix = opts.snapshotFix;
  if (project && (!sid || opts.session?.id !== sid || opts.session.project_id !== project.id ||
      !promptMatchesProject(apiPrompt, project))) {
    throw new Error("工作流或会话归属不匹配，请重新打开对应工作流并同步。");
  }
  const bind = Boolean(project || fix || opts.bindSession) && Boolean(sid);
  const draft = opts.draft?.sessionId === sid ? opts.draft : null;
  const cloned = JSON.parse(JSON.stringify(apiPrompt)) as ComfyApiPrompt;
  const hasExplicitSeed = typeof opts.seed === "number" && Number.isFinite(opts.seed);
  const runSeed = fix && !fix.unlockSeed && typeof fix.lockedSeed === "number"
    ? fix.lockedSeed
    : hasExplicitSeed ? Math.max(0, Math.floor(opts.seed as number)) : generateRandomSeed();
  const privateRun = (opts.session?.replay_config?.privacy_mode ?? opts.session?.privacy_mode) === "final_only";

  // Comfy exports expanded subgraphs with composite IDs such as "12:34".
  // Preserve graph links and dynamic outputs. Session-specific state is rebuilt
  // from the selected session, never inherited from a previous cached run.
  for (const spec of Object.values(cloned)) {
    if (bind && spec.class_type === "XCN_EveryPrompt") {
      const old = readNodeState(spec.inputs.composer_state);
      const current = draft?.state ?? (old && old.session_id === sid ? old : {});
      const state: Record<string, unknown> = {
        session_id: sid,
        project_id: project?.id ?? "",
        workflow_key: project?.workflow_key ?? "",
        snapshot_mode: privateRun ? "final_only" : "session",
        active_snapshot_override: fix?.snapshotId ?? null,
        xcn_run_source: opts.source || "template",
      };
      for (const key of ["rules_enabled", "use_context", "custom_system_prompt", "use_wired_image", "llm_use_wired_image",
        "prefix_preset_id", "prefix_override", "artist_preset_id", "artist_override",
        "negative_preset_id", "negative_override"]) {
        if (current[key] !== undefined) state[key] = current[key];
      }
      if (fix) {
        state.active_snapshot_id = fix.snapshotId;
        state.snapshot_unlock_seed = fix.unlockSeed;
      }
      spec.inputs.composer_state = JSON.stringify(state);
      spec.inputs.queue_mode = "frozen";
      if (!Array.isArray(spec.inputs.prompt)) spec.inputs.prompt = draft?.prompt ?? "";
      if (draft?.engine && !Array.isArray(spec.inputs.engine)) spec.inputs.engine = draft.engine;
      if (!Array.isArray(spec.inputs.seed)) spec.inputs.seed = runSeed;
    }
    if (bind && spec.class_type === "XCN_Echo") {
      const wire = spec.inputs.session_id;
      const boundWire = Array.isArray(wire) && wire[1] === 1 &&
        cloned[String(wire[0])]?.class_type === "XCN_EveryPrompt";
      if (!boundWire) spec.inputs.session_id = sid;
    }
    if (opts.syncUnwiredSeeds ?? hasExplicitSeed) {
      for (const seedKey of ["seed", "noise_seed"] as const) {
        if (typeof spec.inputs[seedKey] === "number") spec.inputs[seedKey] = runSeed;
      }
    }
  }

  const body: Record<string, unknown> = {
    prompt: cloned,
    client_id: opts.clientId,
  };
  const extraPngInfo: Record<string, unknown> = {};
  if (opts.extraWorkflow && typeof opts.extraWorkflow === "object") {
    extraPngInfo.workflow = bind
      ? workflowForRun(opts.extraWorkflow, cloned, privateRun)
      : opts.extraWorkflow;
  }
  if (bind && !privateRun) {
    extraPngInfo.xcn_session_id = sid;
    if (project) extraPngInfo.xcn_project_id = project.id;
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

export async function interruptComfyExecution(promptId: string): Promise<void> {
  if (!promptId) throw new Error("未找到当前会话正在执行的任务。");
  const res = await fetch("/interrupt", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt_id: promptId }),
  });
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
