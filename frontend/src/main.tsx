// @ts-expect-error External ComfyUI runtime module preserved by Vite rollupOptions.external
import { app } from "../../scripts/app.js";
import "./styles/globals.css";
import { createRoot, type Root } from "react-dom/client";
import {
  NodeWorkbench,
  type CanvasWorkflowMeta,
  type NodeBridge,
  type NodeExecutedPayload,
  type NodeWorkbenchActions,
} from "@/components/node/NodeWorkbench";
import {
  openStudio,
  type CanvasPortInfo,
  type ComposerStateData,
  type NodeBinding,
  type NodeStateSnapshot,
  type SyncOutputPortsOptions,
} from "@/components/studio/StudioDialog";
import {
  XCN_TAB_ID,
  showToast,
  xcnApi,
  type FinalOutputSnapshotEntry,
  type OutputSpec,
  type SessionSnapshotPayload,
} from "@/lib/api";
import {
  startCanvasBridgeHost,
  type CanvasExportResult,
  type CanvasTabInfo,
} from "@/lib/canvas-bridge";
import {
  computeNextSeedAfterRun,
  generateRandomSeed,
  inspectApiPrompt,
  normalizedWorkflowKey,
  normalizeSeedControlMode,
} from "@/lib/comfy-runtime";

const EXTENSION_NAME = "xcn.every_prompt.ui";

interface ComfyApiLike {
  addEventListener?: (type: string, listener: (evt: { detail?: unknown }) => void) => void;
  removeEventListener?: (type: string, listener: (evt: { detail?: unknown }) => void) => void;
  queuePrompt?: (...args: unknown[]) => Promise<unknown>;
}

interface LiteGraphWidget {
  name: string;
  type?: string;
  origType?: string;
  value: unknown;
  serialize?: boolean;
  serializeValue?: (...args: unknown[]) => unknown;
  computeSize?: (width?: number) => [number, number];
  origComputeSize?: (width?: number) => [number, number];
  draw?: () => void;
  element?: HTMLElement;
  inputEl?: HTMLElement;
  computeLayoutSize?: () => { minHeight: number; minWidth: number };
  callback?: (...args: unknown[]) => unknown;
  afterQueued?: (...args: unknown[]) => unknown;
  _xcnHidden?: boolean;
  _xcnSeedHooked?: boolean;
}

interface LiteGraphInput {
  name: string;
  type?: string;
  link: number | null;
  color_on?: string;
  color_off?: string;
}

interface LiteGraphOutput {
  name: string;
  type: string;
  links?: number[] | null;
  slot_index?: number;
  color_on?: string;
  color_off?: string;
}

interface LiteGraphNode {
  id?: number | string;
  title?: string;
  size: [number, number];
  widgets?: LiteGraphWidget[];
  inputs?: LiteGraphInput[];
  outputs?: LiteGraphOutput[];
  _xcnBinding?: NodeBinding;
  _xcnReloadAndSync?: (sessionId?: string | null) => Promise<void>;
  _xcnReportFocus?: (includeSnapshotMode?: boolean) => void;
  _xcnSyncedPortIds?: string[];
  _xcnSyncedSessionId?: string;
  addOutput?: (name: string, type: string, extra?: Record<string, unknown>) => LiteGraphOutput;
  removeOutput?: (slot: number) => void;
  disconnectOutput?: (slot: number) => boolean;
  addDOMWidget: (
    name: string,
    type: string,
    element: HTMLElement,
    options?: Record<string, unknown>
  ) => LiteGraphWidget;
  setDirtyCanvas?: (fg?: boolean, bg?: boolean) => void;
  onRemoved?: () => unknown;
  onSelected?: () => unknown;
  onConfigure?: (info: { widgets_values?: unknown[] }) => unknown;
  onSerialize?: (o: { widgets_values?: unknown[] }) => unknown;
  onExecuted?: (output: NodeExecutedPayload) => unknown;
  onConnectionsChange?: (...args: unknown[]) => unknown;
}

interface LiteGraphNodeType {
  prototype: LiteGraphNode & {
    onNodeCreated?: () => unknown;
    getExtraMenuOptions?: (
      canvas: unknown,
      options: Array<{ content: string; callback: () => void } | null>
    ) => unknown;
  };
}

interface ComfyApp {
  api?: ComfyApiLike;
  canvas?: {
    default_connection_color_byType?: Record<string, string>;
  };
  queuePrompt?: (number?: number, batchCount?: number) => Promise<unknown>;
  graphToPrompt?: () => Promise<{
    output?: Record<string, unknown>;
    workflow?: Record<string, unknown>;
  }>;
  extensionManager?: {
    workflow?: {
      activeWorkflow?: {
        filename?: string;
        path?: string;
        key?: string;
        isPersisted?: boolean;
        isTemporary?: boolean;
        id?: string;
      };
    };
  };
  graph?: {
    id?: string;
    _nodes?: Array<{ id?: number | string; type?: string; mode?: number }>;
    links?: Record<
      number,
      { origin_id: number; target_id?: number; target_slot?: number }
    >;
    getNodeById?: (id: number) => LiteGraphNode | null;
  };
  registerExtension: (ext: {
    name: string;
    setup?: () => Promise<void> | void;
    afterConfigureGraph?: () => Promise<void> | void;
    beforeRegisterNodeDef?: (
      nodeType: LiteGraphNodeType,
      nodeData: { name: string }
    ) => Promise<void> | void;
  }) => void;
}

const comfyApp = app as ComfyApp;

const activeXcnNodes = new Set<LiteGraphNode>();
const seenSyncEventKeys: string[] = [];
const seenSyncEventSet = new Set<string>();

function rememberSyncEvent(key: string): boolean {
  if (!key) return true;
  if (seenSyncEventSet.has(key)) return false;
  seenSyncEventSet.add(key);
  seenSyncEventKeys.push(key);
  if (seenSyncEventKeys.length > 250) {
    const oldest = seenSyncEventKeys.shift();
    if (oldest) seenSyncEventSet.delete(oldest);
  }
  return true;
}

function findMatchingNodes(sessionId?: string, nodeId?: string | number): LiteGraphNode[] {
  const nodes = activeCanvasNodes().filter((node) => {
    const key = node._xcnBinding?.getState().composer_state.workflow_key;
    return !key || normalizedWorkflowKey(key) === normalizedWorkflowKey(getActiveWorkflowMeta().workflowKey);
  });
  const sid = typeof sessionId === "string" ? sessionId.trim() : "";
  const hasNodeId = nodeId !== undefined && nodeId !== null && String(nodeId).trim() !== "";
  const targetId = hasNodeId ? String(nodeId).trim() : "";

  if (sid) {
    const bySid = nodes.filter((n) => {
      const st = n._xcnBinding?.getState().composer_state;
      return String(st?.session_id || "").trim() === sid;
    });
    if (hasNodeId) {
      return bySid.filter((n) => String(n.id ?? "") === targetId);
    }
    return bySid;
  }

  if (hasNodeId) {
    return nodes.filter((n) => String(n.id ?? "") === targetId);
  }
  return [];
}

async function handleSessionUpdatedEvent(rawPayload: unknown): Promise<void> {
  const data = (rawPayload && typeof rawPayload === "object" ? rawPayload : {}) as Record<
    string,
    unknown
  >;
  const eventKey = data.event_id
    ? `upd:${String(data.event_id)}`
    : data.ts
    ? `upd:${String(data.session_id || "")}:${String(data.ts)}`
    : "";
  if (eventKey && !rememberSyncEvent(eventKey)) return;

  const sid = typeof data.session_id === "string" ? data.session_id.trim() : "";
  const reason = typeof data.reason === "string" ? data.reason : "";
  const nextSessionHint =
    typeof data.next_session_id === "string" ? data.next_session_id.trim() : "";
  if (!sid) return;

  if (reason === "delete_session") {
    // NodeWorkbench resolves a fallback inside its own project. Do not write a
    // global "most recent" session into the widget before that check runs.
    if (typeof window !== "undefined") {
      window.dispatchEvent(
        new CustomEvent("xcn:sessions-changed", {
          detail: { deletedSessionId: sid, nextSessionId: nextSessionHint },
        })
      );
    }
    return;
  }

  const targets = findMatchingNodes(sid);
  for (const node of targets) {
    const st = node._xcnBinding?.getState().composer_state;
    if (st?.session_id !== sid || (data.project_id && st.project_id !== data.project_id)) continue;
    if (st?.snapshot_mode === "final_only" && !String(st?.session_id || "").trim()) {
      continue;
    }
    try {
      await node._xcnReloadAndSync?.(sid);
    } catch {
      // ignore individual node reload error
    }
  }
}

let remoteRunChain: Promise<void> = Promise.resolve();

async function executeRemoteRun(
  data: Record<string, unknown>,
  runId: string,
  sid: string,
  nodeId: string | number | undefined
): Promise<void> {
  const targets = findMatchingNodes(sid || undefined, nodeId);

  if (targets.length === 0) {
    return;
  }

  const targetNode = targets[0];
  const targetWorkflow = getActiveWorkflowMeta();
  const stillTargeted = () => getActiveWorkflowMeta().tabKey === targetWorkflow.tabKey &&
    findMatchingNodes(sid || undefined, nodeId).includes(targetNode);
  try {
    await targetNode._xcnReloadAndSync?.(sid || undefined);
  } catch (err) {
    await xcnApi
      .completeRemoteRun({
        run_id: runId,
        ok: false,
        session_id: sid,
        error: `节点会话同步失败: ${err instanceof Error ? err.message : String(err)}`,
      })
      .catch(() => {});
    return;
  }

  if (typeof comfyApp.queuePrompt !== "function") {
    await xcnApi
      .completeRemoteRun({
        run_id: runId,
        ok: false,
        session_id: sid,
        error: "当前 ComfyUI 环境不支持远程触发出图",
      })
      .catch(() => {});
    return;
  }

  const api = comfyApp.api;
  const outputImages: Array<Record<string, unknown>> = [];
  let settled = false;
  let finalizing = false;
  let started = false;
  let queueCompleted = false;
  let expectedPromptId: string | null = null;
  let timeoutId: number | undefined;
  let resolveDone!: () => void;
  const donePromise = new Promise<void>((resolve) => {
    resolveDone = resolve;
  });

  const isMismatchedPrompt = (det: Record<string, unknown>): boolean => {
    const pid = det.prompt_id != null ? String(det.prompt_id).trim() : "";
    if (expectedPromptId && pid && pid !== expectedPromptId) {
      return true;
    }
    return false;
  };

  const fetchLastDiagnostic = async (): Promise<Record<string, unknown> | null> => {
    if (!sid) return null;
    try {
      const sessRes = await xcnApi.getSession(sid);
      if (sessRes.last_diagnostic && typeof sessRes.last_diagnostic === "object") {
        return sessRes.last_diagnostic;
      }
    } catch {
      // ignore fallback diagnostic fetch failure
    }
    return null;
  };

  const finish = async (payload: {
    ok: boolean;
    error?: string;
    diagnostic?: Record<string, unknown> | null;
  }) => {
    if (settled) return;
    settled = true;
    finalizing = true;
    if (timeoutId !== undefined) window.clearTimeout(timeoutId);
    api?.removeEventListener?.("executed", onExecuted);
    api?.removeEventListener?.("execution_error", onExecutionError);
    api?.removeEventListener?.("execution_success", onExecutionSuccess);
    api?.removeEventListener?.("executing", onExecuting);
    try {
      await xcnApi
        .completeRemoteRun({
          run_id: runId,
          ok: payload.ok,
          session_id: sid,
          output_images: outputImages,
          error: payload.error,
          diagnostic: payload.diagnostic,
        })
        .catch(() => {});
    } finally {
      resolveDone();
    }
  };

  const onExecuted = (evt: { detail?: unknown }) => {
    if (!started || settled || finalizing) return;
    const det = (evt?.detail && typeof evt.detail === "object" ? evt.detail : {}) as Record<
      string,
      unknown
    >;
    if (isMismatchedPrompt(det)) return;
    if (!queueCompleted && (!expectedPromptId || !det.prompt_id)) return;
    const out = (det.output && typeof det.output === "object" ? det.output : {}) as Record<
      string,
      unknown
    >;
    const imgs = Array.isArray(out.images) ? out.images : [];
    for (const img of imgs) {
      if (img && typeof img === "object") {
        outputImages.push(img as Record<string, unknown>);
      }
    }
  };

  const onExecutionError = (evt: { detail?: unknown }) => {
    if (!started || settled || finalizing) return;
    const det = (evt?.detail && typeof evt.detail === "object" ? evt.detail : {}) as Record<
      string,
      unknown
    >;
    if (isMismatchedPrompt(det)) return;
    if (!queueCompleted && (!expectedPromptId || !det.prompt_id)) return;
    finalizing = true;
    const errMsg = String(det.exception_message || det.error || "ComfyUI 工作流执行失败");
    let diag: Record<string, unknown> | null = null;
    if (det.diagnostic && typeof det.diagnostic === "object") {
      diag = det.diagnostic as Record<string, unknown>;
    }
    void (async () => {
      if (!diag) {
        diag = await fetchLastDiagnostic();
      }
      await finish({ ok: false, error: errMsg, diagnostic: diag });
    })();
  };

  const onExecutionSuccess = (evt: { detail?: unknown }) => {
    if (!started || settled || finalizing) return;
    const det = (evt?.detail && typeof evt.detail === "object" ? evt.detail : {}) as Record<
      string,
      unknown
    >;
    if (isMismatchedPrompt(det)) return;
    const pid = det.prompt_id != null ? String(det.prompt_id).trim() : "";
    if (!queueCompleted && (!expectedPromptId || pid !== expectedPromptId)) return;
    void finish({ ok: true });
  };

  const onExecuting = (evt: { detail?: unknown }) => {
    if (!started || !queueCompleted || settled || finalizing || expectedPromptId) return;
    const raw = evt?.detail;
    const det = (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;
    if (isMismatchedPrompt(det)) return;
    if (raw === null || (raw && typeof raw === "object" && det.node === null)) {
      void finish({ ok: true });
    }
  };

  const timeoutMs = Math.max(180000, (Number(data.timeout_sec) || 120) * 1000 + 30000);
  api?.addEventListener?.("executed", onExecuted);
  api?.addEventListener?.("execution_error", onExecutionError);
  api?.addEventListener?.("execution_success", onExecutionSuccess);
  api?.addEventListener?.("executing", onExecuting);
  timeoutId = window.setTimeout(() => {
    void finish({ ok: false, error: "等待 ComfyUI 执行完成超时" });
  }, timeoutMs);

  const origApiQueuePrompt = api?.queuePrompt;
  if (api && typeof origApiQueuePrompt === "function") {
    api.queuePrompt = async function (this: unknown, ...args: unknown[]) {
      api.queuePrompt = origApiQueuePrompt;
      if (!stillTargeted()) throw new Error("工作流或会话已切换，已取消远程运行。");
      const res = await origApiQueuePrompt.apply(this ?? api, args);
      if (res && typeof res === "object") {
        const r = res as Record<string, unknown>;
        if (r.prompt_id != null && String(r.prompt_id).trim()) {
          expectedPromptId = String(r.prompt_id).trim();
        }
      }
      return res;
    };
  }

  try {
    if (!stillTargeted()) throw new Error("工作流或会话已切换，已取消远程运行。");
    started = true;
    const qRes = await comfyApp.queuePrompt(0);
    if (qRes && typeof qRes === "object") {
      const qr = qRes as Record<string, unknown>;
      if (qr.prompt_id != null && String(qr.prompt_id).trim()) {
        expectedPromptId = String(qr.prompt_id).trim();
      }
      if (
        qr.node_errors &&
        typeof qr.node_errors === "object" &&
        Object.keys(qr.node_errors as object).length > 0
      ) {
        const diag = (await fetchLastDiagnostic()) ?? { node_errors: qr.node_errors };
        await finish({
          ok: false,
          error: "ComfyUI 节点校验错误",
          diagnostic: diag,
        });
        return;
      }
    } else if (qRes === false) {
      const diag = await fetchLastDiagnostic();
      await finish({
        ok: false,
        error: "ComfyUI 拒绝加入执行队列",
        diagnostic: diag,
      });
      return;
    }
    queueCompleted = true;
    if (!api?.addEventListener) {
      await finish({ ok: true });
    }
  } catch (err) {
    const diag = await fetchLastDiagnostic();
    await finish({
      ok: false,
      error: err instanceof Error ? err.message : String(err),
      diagnostic: diag,
    });
  } finally {
    if (api && typeof origApiQueuePrompt === "function") {
      api.queuePrompt = origApiQueuePrompt;
    }
  }

  await donePromise;
}

const CLAIM_STORAGE_PREFIX = "xcn_claimed_run_";

function readActiveClaimOwner(claimKey: string): string | null {
  try {
    if (typeof localStorage === "undefined") return null;
    const now = Date.now();
    for (let i = localStorage.length - 1; i >= 0; i -= 1) {
      const k = localStorage.key(i);
      if (!k || !k.startsWith(CLAIM_STORAGE_PREFIX)) continue;
      try {
        const parsed = JSON.parse(localStorage.getItem(k) || "{}") as { ts?: number };
        if (now - Number(parsed.ts || 0) > 60000) {
          localStorage.removeItem(k);
        }
      } catch {
        localStorage.removeItem(k);
      }
    }
    const raw = localStorage.getItem(claimKey);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as { tabId?: string; ts?: number };
    if (parsed.tabId && now - Number(parsed.ts || 0) <= 60000) {
      return String(parsed.tabId);
    }
  } catch {
    // ignore restricted localStorage environments
  }
  return null;
}

function writeClaimOwner(claimKey: string): void {
  try {
    if (typeof localStorage === "undefined") return;
    localStorage.setItem(claimKey, JSON.stringify({ tabId: XCN_TAB_ID, ts: Date.now() }));
  } catch {
    // ignore restricted localStorage environments
  }
}

async function claimRemoteRunAcrossTabs(runId: string): Promise<boolean> {
  const claimKey = `${CLAIM_STORAGE_PREFIX}${runId}`;
  const existingOwner = readActiveClaimOwner(claimKey);
  if (existingOwner && existingOwner !== XCN_TAB_ID) {
    return false;
  }
  if (typeof BroadcastChannel === "undefined") {
    writeClaimOwner(claimKey);
    return true;
  }
  const isVisible =
    typeof document !== "undefined" && document.visibilityState === "visible" ? 1 : 0;
  const candidates = new Map<string, number>([[XCN_TAB_ID, isVisible]]);
  let bc: BroadcastChannel | null = null;
  try {
    bc = new BroadcastChannel("xcn_remote_run_claim");
    bc.onmessage = (ev: MessageEvent) => {
      const msg = (ev?.data && typeof ev.data === "object" ? ev.data : {}) as Record<
        string,
        unknown
      >;
      if (String(msg.run_id || "") !== runId) return;
      const peerId = String(msg.tab_id || "").trim();
      if (!peerId || peerId === XCN_TAB_ID) return;
      candidates.set(peerId, Number(msg.visible) || 0);
      if (msg.kind === "probe") {
        bc?.postMessage({
          kind: "ack",
          run_id: runId,
          tab_id: XCN_TAB_ID,
          visible: isVisible,
        });
      }
    };
    bc.postMessage({
      kind: "probe",
      run_id: runId,
      tab_id: XCN_TAB_ID,
      visible: isVisible,
    });
    await new Promise<void>((resolve) => window.setTimeout(resolve, 25));
  } catch {
    const ownerAfterErr = readActiveClaimOwner(claimKey);
    if (ownerAfterErr && ownerAfterErr !== XCN_TAB_ID) return false;
    writeClaimOwner(claimKey);
    return true;
  } finally {
    bc?.close();
  }
  const ownerAfterWait = readActiveClaimOwner(claimKey);
  if (ownerAfterWait && ownerAfterWait !== XCN_TAB_ID) {
    return false;
  }
  const ranked = Array.from(candidates.entries()).sort((a, b) => {
    if (b[1] !== a[1]) return b[1] - a[1];
    return a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0;
  });
  const won = ranked[0]?.[0] === XCN_TAB_ID;
  if (won) {
    writeClaimOwner(claimKey);
  }
  return won;
}

async function handleRemoteRunEvent(rawPayload: unknown): Promise<void> {
  const data = (rawPayload && typeof rawPayload === "object" ? rawPayload : {}) as Record<
    string,
    unknown
  >;
  const runId = String(data.run_id || "").trim();
  if (!runId) return;

  const targetTabId = String(data.target_tab_id || "").trim();
  if (targetTabId && targetTabId !== XCN_TAB_ID) {
    return;
  }

  if (!rememberSyncEvent(`run:${runId}`)) return;

  const sid = String(data.session_id || "").trim();
  const nodeId = data.node_id as string | number | undefined;
  if (findMatchingNodes(sid || undefined, nodeId).length === 0) {
    return;
  }

  if (!targetTabId) {
    const claimed = await claimRemoteRunAcrossTabs(runId);
    if (!claimed) return;
  }

  const runTask = remoteRunChain
    .catch(() => {})
    .then(() => executeRemoteRun(data, runId, sid, nodeId));
  remoteRunChain = runTask;
  await runTask;
}

function setupRealtimeSyncChannels(): void {
  if (typeof window === "undefined") return;
  const api = comfyApp.api;
  if (api?.addEventListener) {
    api.addEventListener("xcn.session_updated", (evt) => {
      void handleSessionUpdatedEvent(evt?.detail);
    });
    api.addEventListener("xcn.projects_updated", (evt) => {
      if (typeof window !== "undefined") {
        window.dispatchEvent(new CustomEvent("xcn:projects-changed", { detail: evt?.detail || {} }));
      }
    });
    api.addEventListener("xcn.snapshot_updated", (evt) => {
      if (typeof window !== "undefined") {
        window.dispatchEvent(new CustomEvent("xcn:snapshot-updated", { detail: evt?.detail || {} }));
      }
    });
    api.addEventListener("xcn.remote_run", (evt) => {
      void handleRemoteRunEvent(evt?.detail);
    });
  }

  if (typeof EventSource !== "undefined") {
    try {
      const es = new EventSource(xcnApi.getEventsStreamUrl());
      const parseEventData = (raw: string): unknown => {
        try {
          return JSON.parse(raw);
        } catch {
          return {};
        }
      };
      es.addEventListener("xcn.session_updated", (ev) => {
        void handleSessionUpdatedEvent(parseEventData((ev as MessageEvent).data));
      });
      es.addEventListener("session_updated", (ev) => {
        void handleSessionUpdatedEvent(parseEventData((ev as MessageEvent).data));
      });
      es.addEventListener("xcn.projects_updated", (ev) => {
        window.dispatchEvent(
          new CustomEvent("xcn:projects-changed", {
            detail: parseEventData((ev as MessageEvent).data),
          })
        );
      });
      es.addEventListener("xcn.snapshot_updated", (ev) => {
        window.dispatchEvent(
          new CustomEvent("xcn:snapshot-updated", {
            detail: parseEventData((ev as MessageEvent).data),
          })
        );
      });
      es.addEventListener("xcn.remote_run", (ev) => {
        void handleRemoteRunEvent(parseEventData((ev as MessageEvent).data));
      });
      es.addEventListener("remote_run", (ev) => {
        void handleRemoteRunEvent(parseEventData((ev as MessageEvent).data));
      });
      es.onmessage = (ev) => {
        const parsed = parseEventData(ev.data) as Record<string, unknown>;
        if (parsed?.type === "xcn.session_updated" || parsed?.event === "xcn.session_updated") {
          void handleSessionUpdatedEvent(parsed.data ?? parsed);
        } else if (parsed?.type === "xcn.projects_updated" || parsed?.event === "xcn.projects_updated") {
          window.dispatchEvent(
            new CustomEvent("xcn:projects-changed", { detail: parsed.data ?? parsed })
          );
        } else if (parsed?.type === "xcn.snapshot_updated" || parsed?.event === "xcn.snapshot_updated") {
          window.dispatchEvent(
            new CustomEvent("xcn:snapshot-updated", { detail: parsed.data ?? parsed })
          );
        } else if (parsed?.type === "xcn.remote_run" || parsed?.event === "xcn.remote_run") {
          void handleRemoteRunEvent(parsed.data ?? parsed);
        }
      };
    } catch {
      // Ignore if SSE unavailable
    }
  }
}

function loadStylesheet(): void {
  if (typeof document === "undefined") return;
  if (document.getElementById("xcn-every-prompt-css")) return;
  const link = document.createElement("link");
  link.id = "xcn-every-prompt-css";
  link.rel = "stylesheet";
  link.href = new URL("./css/studio.css", import.meta.url).href;
  document.head.appendChild(link);
}

/**
 * Safely hides a backing LiteGraph widget while preserving workflow JSON serialization
 * AND purging any ComfyUI DOM overlay (`widget.element` / `widget.inputEl`) so it can
 * never create an invisible hit-box below the node blocking canvas drags.
 */
function hideLiteGraphWidget(widget: LiteGraphWidget | undefined): void {
  if (!widget || widget._xcnHidden) return;
  widget._xcnHidden = true;
  widget.origType = widget.type;
  widget.origComputeSize = widget.computeSize;
  widget.type = "converted-widget";
  widget.computeSize = () => [0, -4];
  widget.draw = () => {};
  widget.serialize = true;

  for (const el of [widget.element, widget.inputEl]) {
    if (el && el.style) {
      el.style.display = "none";
      el.style.pointerEvents = "none";
      el.hidden = true;
      el.remove?.();
    }
  }
}

const STRING_SLOT_DEFAULT_GREEN = "#7F7";

function resolveStringSlotColors(): { colorOn: string; colorOff: string } {
  const byType = comfyApp.canvas?.default_connection_color_byType;
  const byTypeOff = (
    comfyApp.canvas as unknown as {
      default_connection_color_byTypeOff?: Record<string, string>;
    }
  )?.default_connection_color_byTypeOff;
  const paletteOn = typeof byType?.STRING === "string" ? byType.STRING.trim() : "";
  const paletteOff = typeof byTypeOff?.STRING === "string" ? byTypeOff.STRING.trim() : "";
  const colorOn = paletteOn || STRING_SLOT_DEFAULT_GREEN;
  const colorOff = paletteOff || paletteOn || STRING_SLOT_DEFAULT_GREEN;
  return { colorOn, colorOff };
}

function applySlotAppearance(
  slot: { type?: string; color_on?: string; color_off?: string; _xcnManagedSlotColor?: boolean } | undefined
): void {
  if (!slot) return;
  const slotType = String(slot.type || "").toUpperCase();
  if (slotType === "STRING") {
    const { colorOn, colorOff } = resolveStringSlotColors();
    slot.color_on = colorOn;
    slot.color_off = colorOff;
    slot._xcnManagedSlotColor = true;
  } else if (slot._xcnManagedSlotColor) {
    slot.color_on = undefined;
    slot.color_off = undefined;
    slot._xcnManagedSlotColor = false;
  }
}

const FIXED_META_SLOT_COUNT = 2; // slot 1 = session_id (STRING), slot 2 = seed (INT)
const FIXED_SESSION_SLOT = 1;
const FIXED_SEED_SLOT = 2;

function dynamicIndexToCanvasSlot(dynIdx: number): number {
  return dynIdx <= 0 ? 0 : dynIdx + FIXED_META_SLOT_COUNT;
}

function canvasSlotToDynamicIndex(slotIdx: number): number {
  if (slotIdx === 0) return 0;
  if (slotIdx >= 1 + FIXED_META_SLOT_COUNT) return slotIdx - FIXED_META_SLOT_COUNT;
  return -1;
}

function syncNodeSlotAppearances(node: LiteGraphNode): void {
  if (Array.isArray(node.inputs)) {
    for (const inp of node.inputs) {
      if ((inp.name === "external_text" || inp.name === "session_id") && (!inp.type || inp.type === "*")) {
        inp.type = "STRING";
      }
      applySlotAppearance(inp);
    }
  }
  if (Array.isArray(node.outputs)) {
    for (const out of node.outputs) {
      applySlotAppearance(out);
    }
  }
}

function reconcileOutputLinkSlots(node: LiteGraphNode): void {
  if (!Array.isArray(node.outputs)) return;
  for (let slotIdx = 0; slotIdx < node.outputs.length; slotIdx += 1) {
    const out = node.outputs[slotIdx];
    if (!out) continue;
    out.slot_index = slotIdx;
    const links = Array.isArray(out.links) ? out.links : [];
    for (const linkId of links) {
      const link = comfyApp.graph?.links?.[linkId] as { origin_slot?: number } | undefined;
      if (link && typeof link.origin_slot === "number" && link.origin_slot !== slotIdx) {
        link.origin_slot = slotIdx;
      }
    }
  }
}

function ensureFixedMetaOutputSlots(node: LiteGraphNode): void {
  if (!Array.isArray(node.outputs)) {
    node.outputs = [];
  }
  if (node.outputs.length === 0) {
    node.addOutput?.("prompt", "STRING");
  }

  const slot1 = node.outputs[FIXED_SESSION_SLOT];
  const slot2 = node.outputs[FIXED_SEED_SLOT];
  const alreadyHasFixed =
    Boolean(slot1 && slot1.name === "session_id" && String(slot1.type || "").toUpperCase() === "STRING") &&
    Boolean(slot2 && slot2.name === "seed" && String(slot2.type || "").toUpperCase() === "INT");

  if (!alreadyHasFixed) {
    if (node.outputs.length === 1) {
      node.addOutput?.("session_id", "STRING");
      node.addOutput?.("seed", "INT");
    } else if (
      node.outputs.length === 2 &&
      slot1?.name === "session_id" &&
      String(slot1?.type || "").toUpperCase() === "STRING"
    ) {
      node.addOutput?.("seed", "INT");
    } else {
      // Migrate legacy multi-output workflows where dynamic slots started at index 1
      const sessionSlot: LiteGraphOutput = { name: "session_id", type: "STRING", links: null };
      const seedSlot: LiteGraphOutput = { name: "seed", type: "INT", links: null };
      node.outputs.splice(FIXED_SESSION_SLOT, 0, sessionSlot, seedSlot);
    }
  }

  if (node.outputs[FIXED_SESSION_SLOT]) {
    node.outputs[FIXED_SESSION_SLOT].name = "session_id";
    node.outputs[FIXED_SESSION_SLOT].type = "STRING";
  }
  if (node.outputs[FIXED_SEED_SLOT]) {
    node.outputs[FIXED_SEED_SLOT].name = "seed";
    node.outputs[FIXED_SEED_SLOT].type = "INT";
  }
  reconcileOutputLinkSlots(node);
  syncNodeSlotAppearances(node);
}

function canUpgradeWildcardSlotType(slot: LiteGraphOutput, targetType: string): boolean {
  if (String(slot.type || "") !== "*") return false;
  const links = Array.isArray(slot.links) ? slot.links : [];
  if (links.length === 0) return true;
  const want = targetType.toUpperCase();
  for (const linkId of links) {
    const link = comfyApp.graph?.links?.[linkId];
    if (!link || link.target_id == null || link.target_slot == null) return false;
    const targetNode = comfyApp.graph?.getNodeById?.(link.target_id);
    const targetInput = targetNode?.inputs?.[link.target_slot];
    if (!targetInput) return false;
    const accepted = String(targetInput.type || "*")
      .split(",")
      .map((t) => t.trim().toUpperCase())
      .filter(Boolean);
    if (!accepted.includes("*") && !accepted.includes(want)) {
      return false;
    }
  }
  return true;
}

function parseJsonSafe(str: unknown): ComposerStateData {
  if (!str || typeof str !== "string") return {};
  try {
    const parsed = JSON.parse(str) as unknown;
    return parsed && typeof parsed === "object" && !Array.isArray(parsed)
      ? (parsed as ComposerStateData)
      : {};
  } catch {
    return {};
  }
}

function getWiredLoadImageFilename(node: LiteGraphNode): string | null {
  try {
    const imgInput = node.inputs?.find((inp) => inp.name === "image");
    if (!imgInput || imgInput.link == null) return null;
    const link = comfyApp.graph?.links?.[imgInput.link];
    if (!link) return null;
    const originNode = comfyApp.graph?.getNodeById?.(link.origin_id);
    if (!originNode) return null;
    const wImg = originNode.widgets?.find((w) => w.name === "image");
    return wImg && typeof wImg.value === "string" ? wImg.value : null;
  } catch {
    return null;
  }
}

function generateSessionId(): string {
  const rand = Math.random().toString(36).slice(2, 8);
  const ts = Date.now().toString(36).slice(-4);
  return `sess_${rand}${ts}`;
}

function isPureFinalSnapshot(st: ComposerStateData | null | undefined): boolean {
  return Boolean(
    st &&
      st.snapshot_mode === "final_only" &&
      !String(st.session_id || "").trim() &&
      st.final_snapshot &&
      typeof st.final_snapshot === "object"
  );
}

function attachChatTimelineUI(node: LiteGraphNode): void {
  const wPrompt = node.widgets?.find((w) => w.name === "prompt");
  const wEngine = node.widgets?.find((w) => w.name === "engine");
  const wLlmTask = node.widgets?.find((w) => w.name === "llm_task");
  const wQueueMode = node.widgets?.find((w) => w.name === "queue_mode");
  const wSeed = node.widgets?.find((w) => w.name === "seed");
  const wAutoArchive = node.widgets?.find((w) => w.name === "auto_archive");
  const wState = node.widgets?.find((w) => w.name === "composer_state");

  if (!wPrompt || !wEngine || !wState) return;

  // Hide ALL backing LiteGraph widgets cleanly (seed & control_after_generate are managed in Studio/WebUI;
  // keeping them serialized preserves 100% backward compatibility with saved workflows & native Queue afterQueued)
  hideLiteGraphWidget(wPrompt);
  hideLiteGraphWidget(wEngine);
  hideLiteGraphWidget(wLlmTask);
  hideLiteGraphWidget(wQueueMode);
  hideLiteGraphWidget(wSeed);
  hideLiteGraphWidget(wAutoArchive);
  hideLiteGraphWidget(wState);

  // Ensure fixed outputs (prompt, session_id, seed) and deterministic STRING green slot styling
  ensureFixedMetaOutputSlots(node);

  let configuredFromWorkflow = false;

  // Assign a unique session_id & initial random seed for freshly created nodes (overwritten synchronously by onConfigure on workflow load)
  const initialParsed = parseJsonSafe(wState.value);
  if (!isPureFinalSnapshot(initialParsed) && !String(initialParsed.session_id || "").trim()) {
    wState.value = JSON.stringify({
      ...initialParsed,
      session_id: generateSessionId(),
      snapshot_mode: initialParsed.snapshot_mode === "final_only" ? "final_only" : "session",
      use_context: initialParsed.use_context !== false,
    });
  }
  if (wSeed && Number(wSeed.value || 0) === 0) {
    wSeed.value = generateRandomSeed();
  }

  let cachedSessionSnapshot: SessionSnapshotPayload | null = null;

  const getComposerState = (): ComposerStateData => {
    const st = parseJsonSafe(wState.value);
    if (isPureFinalSnapshot(st)) {
      return st;
    }
    if (!st.session_id && !st.project_id) st.session_id = "default";
    if (st.snapshot_mode !== "final_only") st.snapshot_mode = "session";
    if (st.use_context === undefined) st.use_context = true;
    return st;
  };

  // graphToPrompt reads widget values independently from onSerialize. Never allow
  // a copied/stale A binding to be queued from B while resolveCanvasProject is pending.
  const serializeState = wState.serializeValue;
  wState.serializeValue = async function (...args) {
    const meta = getActiveWorkflowMeta();
    const raw = serializeState ? await serializeState.apply(this, args) : wState.value;
    const state = parseJsonSafe(raw);
    if (isPureFinalSnapshot(state)) return raw;
    const after = getActiveWorkflowMeta();
    if (meta.tabKey !== after.tabKey || meta.workflowKey !== after.workflowKey ||
        (state.workflow_key && normalizedWorkflowKey(state.workflow_key) !== normalizedWorkflowKey(meta.workflowKey)) ||
        (state.project_id && !state.session_id)) {
      throw new Error("XCN 节点尚未绑定当前工作流，请待画布加载完成后选择会话。");
    }
    return meta.workflowKey ? JSON.stringify({ ...state, workflow_key: meta.workflowKey }) : raw;
  };

  const setComposerState = (nextObj: ComposerStateData): void => {
    const prevSid = String(parseJsonSafe(wState.value).session_id || "").trim();
    const nextSid = String(nextObj?.session_id || "").trim();
    if (
      prevSid !== nextSid &&
      cachedSessionSnapshot &&
      cachedSessionSnapshot.session?.id !== nextSid
    ) {
      cachedSessionSnapshot = null;
    }
    wState.value = JSON.stringify(nextObj || { session_id: "default", snapshot_mode: "session" });
    node.setDirtyCanvas?.(true, true);
  };

  const getControlAfterGenerateWidget = (): LiteGraphWidget | undefined =>
    node.widgets?.find((w) => w.name === "control_after_generate");

  const hookSeedWidgets = () => {
    hideLiteGraphWidget(wSeed);
    hideLiteGraphWidget(wAutoArchive);
    if (wSeed && !wSeed._xcnSeedHooked) {
      wSeed._xcnSeedHooked = true;
      const origCb = wSeed.callback;
      wSeed.callback = function (...args: unknown[]) {
        const res = origCb?.apply(this, args);
        notifyListeners();
        return res;
      };
      // Deterministic single-roll afterQueued even while hidden (ComfyUI's built-in handler skips converted-widget)
      wSeed.afterQueued = function () {
        const isSeedWired = Boolean(
          node.inputs?.some((inp) => inp.name === "seed" && inp.link != null)
        );
        if (isSeedWired) return;
        const mode = normalizeSeedControlMode(
          getControlAfterGenerateWidget()?.value ?? "randomize"
        );
        const cur = Number(wSeed.value || 0);
        const next = computeNextSeedAfterRun(cur, mode);
        if (next !== cur) {
          wSeed.value = next;
          node.setDirtyCanvas?.(true, true);
          notifyListeners();
        }
      };
    }
    const wCtrl = getControlAfterGenerateWidget();
    if (wCtrl) {
      hideLiteGraphWidget(wCtrl);
      if (!wCtrl._xcnSeedHooked) {
        wCtrl._xcnSeedHooked = true;
        if (!configuredFromWorkflow) {
          wCtrl.value = "randomize";
        }
        const origCb = wCtrl.callback;
        wCtrl.callback = function (...args: unknown[]) {
          const res = origCb?.apply(this, args);
          notifyListeners();
          return res;
        };
        // Prevent double-roll: wSeed.afterQueued owns the single control_after_generate step
        wCtrl.afterQueued = () => {};
      }
    }
    node.setDirtyCanvas?.(true, true);
  };

  const getSnapshot = (): NodeStateSnapshot => ({
    prompt: String(wPrompt.value ?? ""),
    engine: String(wEngine.value || "direct"),
    llm_task: String(wLlmTask?.value || "auto"),
    queue_mode: wQueueMode?.value === "live" ? "live" : "frozen",
    seed: Number(wSeed?.value || 0),
    control_after_generate: normalizeSeedControlMode(
      getControlAfterGenerateWidget()?.value ?? "randomize"
    ),
    auto_archive: wAutoArchive ? Boolean(wAutoArchive.value) : true,
    composer_state: getComposerState(),
    wired_image_name: getWiredLoadImageFilename(node),
  });

  const listeners = new Set<() => void>();
  let mountedActions: NodeWorkbenchActions | null = null;
  let pendingExecuted: NodeExecutedPayload | null = null;
  let activeRestorePromise: Promise<void> | null = null;

  const notifyListeners = () => {
    for (const fn of listeners) {
      fn();
    }
  };

  hookSeedWidgets();
  window.setTimeout(hookSeedWidgets, 0);
  window.setTimeout(hookSeedWidgets, 80);

  const setSnapshot = (patch: Partial<NodeStateSnapshot>): void => {
    if ("prompt" in patch) wPrompt.value = String(patch.prompt ?? "");
    if ("engine" in patch) wEngine.value = String(patch.engine ?? "direct");
    if ("llm_task" in patch && wLlmTask) wLlmTask.value = String(patch.llm_task ?? "auto");
    if ("queue_mode" in patch && wQueueMode) {
      wQueueMode.value = patch.queue_mode === "live" ? "live" : "frozen";
    }
    if ("seed" in patch && wSeed) wSeed.value = Number(patch.seed ?? 0);
    if ("control_after_generate" in patch) {
      const wCtrl = getControlAfterGenerateWidget();
      if (wCtrl) wCtrl.value = normalizeSeedControlMode(patch.control_after_generate);
    }
    if ("auto_archive" in patch && wAutoArchive) {
      wAutoArchive.value = Boolean(patch.auto_archive);
    }
    if ("composer_state" in patch && patch.composer_state) {
      setComposerState(patch.composer_state);
    }
    node.setDirtyCanvas?.(true, true);
    notifyListeners();
  };

  const getCanvasPorts = (): CanvasPortInfo[] => {
    const outs = Array.isArray(node.outputs) ? node.outputs : [];
    const result: CanvasPortInfo[] = [];
    for (let lgIdx = 0; lgIdx < outs.length; lgIdx += 1) {
      const dynIdx = canvasSlotToDynamicIndex(lgIdx);
      if (dynIdx < 0) continue;
      const o = outs[lgIdx];
      result.push({
        slotIndex: dynIdx,
        name: String(o?.name || `output_${dynIdx + 1}`),
        type: String(o?.type || "STRING"),
        wired: Boolean(Array.isArray(o?.links) && o.links.length > 0),
        linkCount: Array.isArray(o?.links) ? o.links.length : 0,
      });
    }
    return result;
  };

  const syncOutputPorts = (
    outputs: OutputSpec[],
    opts: SyncOutputPortsOptions = {}
  ): CanvasPortInfo[] => {
    ensureFixedMetaOutputSlots(node);
    const desired = Array.isArray(outputs) && outputs.length > 0 ? outputs : [];
    const current = Array.isArray(node.outputs) ? node.outputs : [];
    const preserveWired = opts.preserveWiredExtras !== false;
    const curSid = String(opts.sessionId || getComposerState().session_id || "").trim();

    // Explicit deletion of a specific dynamic output index (>= 1); slots 0/1/2 are never deleted
    if (typeof opts.removedIndex === "number" && opts.removedIndex >= 1) {
      const hasSyncedIds =
        node._xcnSyncedSessionId === curSid && Array.isArray(node._xcnSyncedPortIds);
      if (opts.removedPortId && hasSyncedIds) {
        const liveDynIdx = node._xcnSyncedPortIds!.indexOf(opts.removedPortId);
        const liveLgIdx = dynamicIndexToCanvasSlot(liveDynIdx);
        if (liveDynIdx >= 1 && liveLgIdx < current.length) {
          node.removeOutput?.(liveLgIdx);
        }
      } else {
        const lgIdx = dynamicIndexToCanvasSlot(opts.removedIndex);
        if (lgIdx < current.length) {
          node.removeOutput?.(lgIdx);
        }
      }
    } else if (
      opts.removedIndex === undefined &&
      node._xcnSyncedSessionId === curSid &&
      Array.isArray(node._xcnSyncedPortIds) &&
      node._xcnSyncedPortIds.length > 0 &&
      desired.length > 0
    ) {
      // Multi-view / MCP port deletion diff: remove deleted dynamic slot indices (>= 1) cleanly
      const prevIds = node._xcnSyncedPortIds;
      const nextIds = desired.map((o) => String(o.id || ""));
      const nextSet = new Set(nextIds);
      const hasOverlap = nextIds.some((id) => id && prevIds.includes(id));
      if (hasOverlap) {
        for (let dynIdx = prevIds.length - 1; dynIdx >= 1; dynIdx -= 1) {
          const prevId = prevIds[dynIdx];
          const lgIdx = dynamicIndexToCanvasSlot(dynIdx);
          if (prevId && !nextSet.has(prevId) && lgIdx < (node.outputs?.length ?? 0)) {
            node.removeOutput?.(lgIdx);
          }
        }
      }
    }

    ensureFixedMetaOutputSlots(node);

    // Reconcile dynamic outputs 0..desired.length-1 onto LiteGraph slots (0, 3, 4, ...)
    const appliedPortIds: string[] = [];
    for (let i = 0; i < desired.length; i += 1) {
      const spec = desired[i];
      const targetType = spec.kind === "image" ? "IMAGE" : "STRING";
      const targetName = String(spec.name || (i === 0 ? "prompt" : `output_${i + 1}`));
      const lgIdx = dynamicIndexToCanvasSlot(i);
      const existing = node.outputs?.[lgIdx];
      if (existing) {
        const isWired = Boolean(Array.isArray(existing.links) && existing.links.length > 0);
        if (existing.type !== targetType) {
          const canUpgrade = canUpgradeWildcardSlotType(existing, targetType);
          if (isWired && preserveWired && !canUpgrade) {
            applySlotAppearance(existing);
            appliedPortIds.push(String(node._xcnSyncedPortIds?.[i] || ""));
            continue;
          }
          if (isWired && !canUpgrade) {
            node.disconnectOutput?.(lgIdx);
          } else if (isWired && canUpgrade && Array.isArray(existing.links)) {
            for (const linkId of existing.links) {
              const link = comfyApp.graph?.links?.[linkId];
              if (link) {
                (link as { type?: string }).type = targetType;
              }
            }
          }
          existing.type = targetType;
        }
        existing.name = targetName;
        applySlotAppearance(existing);
        appliedPortIds.push(String(spec.id || ""));
      } else {
        const created = node.addOutput?.(targetName, targetType);
        applySlotAppearance(created ?? node.outputs?.[lgIdx]);
        appliedPortIds.push(String(spec.id || ""));
      }
    }

    // Trim extra trailing unwired dynamic slots beyond (desired.length + FIXED_META_SLOT_COUNT), never touching slots 0..2
    const minSlotCount = Math.max(1 + FIXED_META_SLOT_COUNT, desired.length + FIXED_META_SLOT_COUNT);
    if (Array.isArray(node.outputs) && node.outputs.length > minSlotCount) {
      for (let lgIdx = node.outputs.length - 1; lgIdx >= minSlotCount; lgIdx -= 1) {
        const slot = node.outputs[lgIdx];
        const isWired = Boolean(Array.isArray(slot?.links) && slot.links.length > 0);
        if (preserveWired && isWired) {
          break;
        }
        if (!isWired || !preserveWired) {
          node.removeOutput?.(lgIdx);
        }
      }
    }

    node._xcnSyncedPortIds = appliedPortIds;
    node._xcnSyncedSessionId = curSid;
    ensureFixedMetaOutputSlots(node);
    node.setDirtyCanvas?.(true, true);
    notifyListeners();
    return getCanvasPorts();
  };

  const binding: NodeBinding = {
    nodeId: node.id,
    nodeTitle: node.title || "",
    getState: getSnapshot,
    setState: setSnapshot,
    getCanvasPorts,
    syncOutputPorts,
    syncUI: async () => {
      mountedActions?.syncFromWidgets();
      await mountedActions?.refreshAssembly();
    },
    reloadSession: async (sessionId = null) => {
      const cur = getComposerState();
      const targetSid = sessionId || cur.session_id || "default";
      if (sessionId && sessionId !== cur.session_id) {
        const detail = await xcnApi.getSession(sessionId, { create: false });
        const now = getComposerState();
        if (now.session_id !== cur.session_id || (detail.session.project_id || "") !== (now.project_id || "")) return;
        const nextCur: ComposerStateData = {
          ...cur,
          session_id: sessionId,
          cached_output_snapshot: null,
        };
        delete nextCur.final_snapshot;
        delete nextCur.session_snapshot;
        setComposerState(nextCur);
        notifyListeners();
      }
      await mountedActions?.reloadSession(targetSid);
    },
    waitForRestore: () => activeRestorePromise || Promise.resolve(),
    subscribeState: (listener) => {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
  };

  const bridge: NodeBridge = {
    getSnapshot,
    setSnapshot,
    getCanvasPorts,
    syncOutputPorts,
    setCachedSessionSnapshot: (snap: SessionSnapshotPayload | null) => {
      cachedSessionSnapshot = snap;
    },
    trackRestorePromise: (promise: Promise<void>) => {
      activeRestorePromise = promise;
      void promise.finally(() => {
        if (activeRestorePromise === promise) {
          activeRestorePromise = null;
        }
      });
    },
    getWiredImageFilename: () => getWiredLoadImageFilename(node),
    getWorkflowMeta: () => getActiveWorkflowMeta(),
    getBinding: () => binding,
    subscribeState: (listener) => {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    registerActions: (actions) => {
      mountedActions = actions;
      if (pendingExecuted) {
        const queued = pendingExecuted;
        pendingExecuted = null;
        actions.handleExecuted(queued);
      }
      return () => {
        if (mountedActions === actions) mountedActions = null;
      };
    },
  };

  const reportNodeFocus = (includeSnapshotMode = false) => {
    const st = getComposerState();
    const sid = String(st.session_id || "").trim();
    if (!sid || isPureFinalSnapshot(st)) return;
    binding.nodeId = node.id;
    binding.nodeTitle = node.title || "";
    void xcnApi
      .reportSessionFocus(sid, {
        node_id: node.id != null ? String(node.id) : "",
        node_title: node.title || "",
        ...(includeSnapshotMode
          ? { snapshot_mode: st.snapshot_mode === "final_only" ? "final_only" : "session" }
          : {}),
      })
      .catch(() => {});
  };

  node._xcnReloadAndSync = async (sessionId = null) => {
    await binding.reloadSession?.(sessionId);
  };
  node._xcnReportFocus = reportNodeFocus;
  activeXcnNodes.add(node);

  // Mount isolated React DOMWidget inside LiteGraph node
  const root = document.createElement("div");
  root.className = "xcn-composer-root xcn-scope";
  root.style.overflowX = "hidden";
  root.style.overflowY = "auto";
  root.style.width = "100%";
  root.style.height = "100%";

  for (const evt of ["keydown", "keyup", "keypress"] as const) {
    root.addEventListener(evt, (e) => e.stopPropagation());
  }
  root.addEventListener("pointerdown", () => {
    reportNodeFocus(true);
  });

  let reactRoot: Root | null = createRoot(root);
  reactRoot.render(<NodeWorkbench bridge={bridge} />);

  const domWidget = node.addDOMWidget("xcn_chat_workbench", "div", root, {
    serialize: false,
    hideOnZoom: false,
    getMinHeight: () => 360,
  });
  domWidget.computeLayoutSize = () => ({ minHeight: 360, minWidth: 460 });

  const origRemoved = node.onRemoved;
  node.onRemoved = function (...args) {
    activeXcnNodes.delete(this);
    if (reactRoot) {
      reactRoot.unmount();
      reactRoot = null;
    }
    return origRemoved?.apply(this, args);
  };

  const origSelected = node.onSelected;
  node.onSelected = function (...args) {
    const r = origSelected?.apply(this, args);
    reportNodeFocus(true);
    return r;
  };

  const origConfigure = node.onConfigure;
  node.onConfigure = function (info) {
    const values = info?.widgets_values;
    if (
      wQueueMode &&
      Array.isArray(values) &&
      values.length === 7 &&
      typeof values[3] === "number"
    ) {
      values.splice(3, 0, "frozen");
      for (let i = 3; i < values.length; i += 1) {
        if (this.widgets?.[i]) {
          this.widgets[i].value = values[i];
        }
      }
    }
    configuredFromWorkflow = true;
    const r = origConfigure?.apply(this, [info]);
    if (wQueueMode && wQueueMode.value !== "frozen" && wQueueMode.value !== "live") {
      wQueueMode.value = "frozen";
    }
    ensureFixedMetaOutputSlots(this);
    hookSeedWidgets();
    binding.nodeId = this.id;
    binding.nodeTitle = this.title || "";
    notifyListeners();
    reportNodeFocus(false);
    const st = getComposerState();
    if (isPureFinalSnapshot(st) && getActiveWorkflowMeta().isPersisted) {
      cachedSessionSnapshot = null;
      const fsOuts = st.final_snapshot?.outputs;
      if (Array.isArray(fsOuts) && fsOuts.length > 0) {
        const specs: OutputSpec[] = fsOuts.map((e, idx) =>
          e.kind === "image"
            ? {
                id: e.id || `out_img_${idx}`,
                name: e.name || `image_${idx + 1}`,
                kind: "image",
                source: "unbound",
                filename: "",
                image_name: "",
              }
            : {
                id: e.id || `out_${idx}`,
                name: e.name || (idx === 0 ? "prompt" : `text_${idx + 1}`),
                kind: "string",
                items: [],
              }
        );
        syncOutputPorts(specs, { preserveWiredExtras: true });
      }
      mountedActions?.syncFromWidgets();
    } else {
      void mountedActions?.resolveCanvasWorkspace?.();
    }
    return r;
  };

  const origSerialize = node.onSerialize;
  node.onSerialize = function (o) {
    const r = origSerialize?.apply(this, [o]);
    const values = o?.widgets_values;
    if (!Array.isArray(values) || !Array.isArray(this.widgets)) {
      return r;
    }

    // Match LiteGraph 1.43.x original widget-index mapping (`widgets_values[index]`)
    const promptIdx = wPrompt && wPrompt.serialize !== false ? this.widgets.indexOf(wPrompt) : -1;
    const stateIdx = wState && wState.serialize !== false ? this.widgets.indexOf(wState) : -1;
    if (stateIdx < 0 || stateIdx >= values.length) return r;

    const st = getComposerState();
    const mode = st.snapshot_mode === "final_only" ? "final_only" : "session";

    if (mode === "final_only") {
      // Tier-1 Pure Final Result O: strip prompt draft, session_id, timeline, assembly & attachments completely
      const curSidForSnap = String(st.session_id || "").trim();
      const matchedCachedOut =
        st.cached_output_snapshot &&
        (!curSidForSnap ||
          !st.cached_output_snapshot.session_id ||
          st.cached_output_snapshot.session_id === curSidForSnap)
          ? st.cached_output_snapshot
          : null;
      const matchedSessionSnapOut =
        cachedSessionSnapshot &&
        (!curSidForSnap || cachedSessionSnapshot.session?.id === curSidForSnap)
          ? cachedSessionSnapshot.output
          : null;
      const srcOut =
        st.final_snapshot ||
        matchedCachedOut ||
        matchedSessionSnapOut ||
        null;
      const rawSnapOutputs = Array.isArray((srcOut as { outputs?: unknown[] } | null)?.outputs)
        ? ((srcOut as { outputs: Array<Record<string, unknown>> }).outputs)
        : null;
      const pureOutputs: FinalOutputSnapshotEntry[] | undefined = rawSnapOutputs
        ? rawSnapOutputs.map((entry, idx) =>
            entry?.kind === "image"
              ? {
                  id: String(entry.id || `out_img_${idx}`),
                  name: String(entry.name || `image_${idx + 1}`),
                  kind: "image" as const,
                  unbound_final_only: true,
                }
              : {
                  id: String(entry?.id || `out_${idx}`),
                  name: String(entry?.name || (idx === 0 ? "prompt" : `text_${idx + 1}`)),
                  kind: "string" as const,
                  value: String(entry?.value ?? ""),
                }
          )
        : undefined;
      const purePayload: ComposerStateData = {
        snapshot_mode: "final_only",
        final_snapshot: {
          prompt: String(srcOut?.prompt || ""),
          negative: String(srcOut?.negative || ""),
          raw_prompt:
            srcOut && srcOut.raw_prompt !== undefined && srcOut.raw_prompt !== null
              ? String(srcOut.raw_prompt)
              : String(srcOut?.prompt || ""),
          ...(pureOutputs ? { outputs: pureOutputs } : {}),
          captured_at: Date.now() / 1000,
        },
      };
      if (promptIdx >= 0 && promptIdx < values.length) {
        values[promptIdx] = "";
      }
      values[stateIdx] = JSON.stringify(purePayload);
    } else {
      // Lightweight workflow JSON binding: only store project_id/workflow_key/session_id + cached output preview.
      // Full recovery snapshots are embedded exclusively into generated PNG metadata by nodes.py during execution.
      const wfMeta = getActiveWorkflowMeta();
      const nextState: ComposerStateData = {
        ...st,
        snapshot_mode: "session",
        // Never stamp the newly active tab's key onto a background node.
        ...(!st.workflow_key && !st.project_id && activeCanvasNodes().includes(this) && wfMeta.isPersisted
          ? { workflow_key: wfMeta.workflowKey } : {}),
      };
      delete nextState.final_snapshot;
      delete nextState.session_snapshot;
      values[stateIdx] = JSON.stringify(nextState);
      if (wfMeta.isPersisted && wfMeta.workflowKey && String(st.project_id || "").startsWith("tmp_proj_")) {
        void checkAndPromoteTempProjects();
      }
    }
    return r;
  };

  const origExecuted = node.onExecuted;
  node.onExecuted = function (output) {
    const r = origExecuted?.apply(this, [output]);
    if (mountedActions) {
      mountedActions.handleExecuted(output);
    } else {
      pendingExecuted = output;
    }
    return r;
  };

  const origConnectionsChange = node.onConnectionsChange;
  node.onConnectionsChange = function (...args) {
    const r = origConnectionsChange?.apply(this, args);
    notifyListeners();
    return r;
  };

  if (node.size[0] < 500) node.size[0] = 520;
  if (node.size[1] < 540) node.size[1] = 560;
  node._xcnBinding = binding;
}

function getActiveWorkflowMeta(): CanvasWorkflowMeta {
  try {
    const wf = comfyApp.extensionManager?.workflow?.activeWorkflow;
    const rawKey = String(wf?.path || wf?.key || wf?.filename || "").trim();
    const cleanKey = rawKey
      .replace(/\\/g, "/")
      .replace(/^\/+/, "")
      .replace(/^workflows\//i, "");
    const isTemporary =
      typeof wf?.isTemporary === "boolean"
        ? wf.isTemporary
        : typeof wf?.isPersisted === "boolean"
        ? !wf.isPersisted
        : !cleanKey;
    const isPersisted =
      typeof wf?.isPersisted === "boolean"
        ? wf.isPersisted && !isTemporary
        : !isTemporary && Boolean(cleanKey);
    const rawName = String(wf?.filename || wf?.key || cleanKey || "").trim();
    const workflowName = rawName
      ? rawName.replace(/^workflows\//i, "").replace(/\.json$/i, "")
      : getActiveWorkflowNameFallback();
    const graphId = String(comfyApp.graph?.id || "").trim();
    const tabKey = `${XCN_TAB_ID}:${String(wf?.id || wf?.key || wf?.path || wf?.filename || graphId || workflowName)}`;
    return {
      isPersisted,
      isTemporary: !isPersisted,
      workflowKey: isPersisted ? cleanKey : "",
      workflowName: workflowName || "当前画布工作流",
      tabKey,
    };
  } catch {
    const fallbackName = getActiveWorkflowNameFallback();
    return {
      isPersisted: false,
      isTemporary: true,
      workflowKey: "",
      workflowName: fallbackName,
      tabKey: `${XCN_TAB_ID}:${fallbackName}`,
    };
  }
}

function getActiveWorkflowNameFallback(): string {
  if (typeof document !== "undefined") {
    const title = String(document.title || "").trim();
    if (title && title.toLowerCase() !== "comfyui") {
      return title.replace(/\s*[-|·]\s*ComfyUI$/i, "").trim() || "当前画布工作流";
    }
  }
  return "当前画布工作流";
}

function activeCanvasNodes(): LiteGraphNode[] {
  // Different tabs reuse node IDs. Match the node object, including nested graphs.
  const graph = comfyApp.graph;
  return Array.from(activeXcnNodes).filter((node) => {
    if (graph?._nodes?.includes(node)) return true;
    const owner = (node as { graph?: { rootGraph?: unknown } }).graph;
    return Boolean(graph && owner?.rootGraph === graph);
  });
}

const promotingTempProjectIds = new Set<string>();

async function checkAndPromoteTempProjects(): Promise<void> {
  const wfMeta = getActiveWorkflowMeta();
  if (!wfMeta.isPersisted || !wfMeta.workflowKey) return;

  const tempNodesByProj = new Map<string, LiteGraphNode[]>();
  for (const node of activeCanvasNodes()) {
    const st = node._xcnBinding?.getState().composer_state;
    const pid = String(st?.project_id || "").trim();
    if (pid.startsWith("tmp_proj_")) {
      const list = tempNodesByProj.get(pid) || [];
      list.push(node);
      tempNodesByProj.set(pid, list);
    }
  }
  if (tempNodesByProj.size === 0) return;

  for (const [tmpPid, nodes] of tempNodesByProj.entries()) {
    if (promotingTempProjectIds.has(tmpPid)) continue;
    promotingTempProjectIds.add(tmpPid);
    try {
      const res = await xcnApi.promoteTempProject(tmpPid, {
        is_persisted: true,
        workflow_key: wfMeta.workflowKey,
        name: wfMeta.workflowName,
      });
      const newProj = res.project;
      const sidMap = res.session_id_map || {};
      for (const node of nodes) {
        const cur = node._xcnBinding?.getState().composer_state || {};
        if (getActiveWorkflowMeta().workflowKey !== wfMeta.workflowKey ||
            !activeCanvasNodes().includes(node) || cur.project_id !== tmpPid) continue;
        const oldSid = String(cur.session_id || "").trim();
        const mappedSid = oldSid ? sidMap[oldSid] : res.sessions?.[0]?.id;
        if (oldSid && !mappedSid) continue;
        const nextCur: ComposerStateData = {
          ...cur,
          project_id: newProj.id,
          workflow_key: newProj.workflow_key,
          ...(mappedSid ? { session_id: mappedSid } : {}),
        };
        delete nextCur.session_snapshot;
        delete nextCur.final_snapshot;
        node._xcnBinding?.setState({ composer_state: nextCur });
        if (mappedSid) {
          await node._xcnReloadAndSync?.(mappedSid);
        }
      }
      showToast(`工作流已保存，临时工作流已转为「${newProj.name}」`);
      if (typeof window !== "undefined") {
        window.dispatchEvent(
          new CustomEvent("xcn:projects-changed", {
            detail: { project_id: newProj.id, old_project_id: tmpPid, reason: "promote_temp_project" },
          })
        );
      }
    } catch {
      // Backend strict persistence verification rejected (e.g. file not yet flushed to disk); retry on next tick
    } finally {
      promotingTempProjectIds.delete(tmpPid);
    }
  }
}

function collectCanvasTabInfo(): CanvasTabInfo {
  const rawNodes = Array.isArray(comfyApp.graph?._nodes) ? comfyApp.graph._nodes : [];
  const activeNodes = rawNodes.filter((n) => n && n.mode !== 2);
  const xcnNodeIds: string[] = [];
  const echoNodeIds: string[] = [];
  for (const n of activeNodes) {
    const idStr = n.id != null ? String(n.id) : "";
    if (!idStr) continue;
    if (n.type === "XCN_EveryPrompt") xcnNodeIds.push(idStr);
    if (n.type === "XCN_Echo") echoNodeIds.push(idStr);
  }
  const firstActiveXcn = activeCanvasNodes()[0];
  const meta = getActiveWorkflowMeta();
  const focusedNodeId = firstActiveXcn?.id != null ? String(firstActiveXcn.id) : xcnNodeIds[0];
  const focusedSessionId = String(
    firstActiveXcn?._xcnBinding?.getState().composer_state?.session_id || ""
  ).trim() || undefined;
  return {
    tabId: XCN_TAB_ID,
    workflowName: meta.workflowName,
    workflowKey: meta.workflowKey,
    tabKey: meta.tabKey,
    nodeCount: activeNodes.length,
    xcnNodeIds,
    echoNodeIds,
    focusedNodeId,
    focusedSessionId,
    visible: typeof document !== "undefined" ? document.visibilityState === "visible" : true,
    lastActiveAt: Date.now(),
  };
}

let canvasBridgeHost: { publishStatus: () => void; dispose: () => void } | null = null;

function setupCanvasBridge(): void {
  if (typeof window === "undefined" || canvasBridgeHost) return;
  let lastSig = "";

  const publishIfChanged = (force = false) => {
    const info = collectCanvasTabInfo();
    const sig = `${info.tabKey}|${info.workflowKey}|${info.workflowName}|${info.nodeCount}|${info.xcnNodeIds.join(",")}|${info.echoNodeIds.join(",")}|${info.focusedSessionId || ""}|${info.visible}`;
    if (!force && sig === lastSig) return;
    lastSig = sig;
    canvasBridgeHost?.publishStatus();
  };

  canvasBridgeHost = startCanvasBridgeHost({
    tabId: XCN_TAB_ID,
    getTabInfo: collectCanvasTabInfo,
    exportPrompt: async (): Promise<CanvasExportResult> => {
      if (typeof comfyApp.graphToPrompt !== "function") {
        return { ok: false, error: "当前 ComfyUI 前端未提供 graphToPrompt 接口" };
      }
      const meta = getActiveWorkflowMeta();
      const graph = comfyApp.graph;
      const graphId = graph?.id;
      const converted = await comfyApp.graphToPrompt();
      const after = getActiveWorkflowMeta();
      if (meta.tabKey !== after.tabKey || meta.workflowKey !== after.workflowKey ||
          graph !== comfyApp.graph || graphId !== comfyApp.graph?.id) {
        return { ok: false, error: "导出期间画布已切换，已取消本次导出。" };
      }
      const inspected = inspectApiPrompt(converted?.output);
      if (!inspected.valid || !inspected.prompt) {
        return {
          ok: false,
          error: inspected.error || "当前激活的 ComfyUI 画布中没有可执行的节点",
        };
      }
      return {
        ok: true,
        tabId: XCN_TAB_ID,
        workflowName: meta.workflowName,
        workflowKey: meta.workflowKey,
        tabKey: meta.tabKey,
        apiPrompt: inspected.prompt,
        workflow:
          converted?.workflow && typeof converted.workflow === "object"
            ? converted.workflow
            : undefined,
        nodeCount: inspected.nodeCount,
        xcnNodeIds: inspected.xcnNodeIds,
        echoNodeIds: inspected.echoNodeIds,
      };
    },
  });

  window.addEventListener("focus", () => publishIfChanged(true));
  document.addEventListener("visibilitychange", () => publishIfChanged(true));
  window.setInterval(() => {
    if (document.visibilityState === "visible") {
      publishIfChanged(false);
      void checkAndPromoteTempProjects();
    }
  }, 2000);
}

comfyApp.registerExtension({
  name: EXTENSION_NAME,
  async setup() {
    loadStylesheet();
    setupRealtimeSyncChannels();
    setupCanvasBridge();
  },
  async afterConfigureGraph() {
    for (const n of activeXcnNodes) {
      reconcileOutputLinkSlots(n);
      syncNodeSlotAppearances(n);
    }
    void checkAndPromoteTempProjects();
    canvasBridgeHost?.publishStatus();
  },
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name === "XCN_Echo") {
      const origEchoCreated = nodeType.prototype.onNodeCreated;
      nodeType.prototype.onNodeCreated = function () {
        const r = origEchoCreated?.apply(this);
        syncNodeSlotAppearances(this);
        return r;
      };
      const origEchoConfigure = nodeType.prototype.onConfigure;
      nodeType.prototype.onConfigure = function (info) {
        const r = origEchoConfigure?.apply(this, [info]);
        syncNodeSlotAppearances(this);
        return r;
      };
      return;
    }
    if (nodeData.name !== "XCN_EveryPrompt") return;

    const origCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = origCreated?.apply(this);
      attachChatTimelineUI(this);
      return r;
    };

    const origMenu = nodeType.prototype.getExtraMenuOptions;
    nodeType.prototype.getExtraMenuOptions = function (canvas, options) {
      origMenu?.apply(this, [canvas, options]);
      options.unshift({
        content: "🎛️ 打开 XCN Every Prompt 工作台",
        callback: () => {
          openStudio(this._xcnBinding || null, "compose");
        },
      });
    };
  },
});
