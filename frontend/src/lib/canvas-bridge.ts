/**
 * Same-origin BroadcastChannel bridge between open ComfyUI canvas tabs (`main.tsx`)
 * and standalone Web APP tabs (`/xcn`, `StudioWorkspace.tsx`).
 *
 * Lets the Web APP automatically discover & bind to the active ComfyUI workflow tab
 * (especially the originating tab opened via the node's "Web APP" button) and export
 * live executable API prompts via `app.graphToPrompt()` with zero manual JSON import.
 */

import type { ComfyApiPrompt } from "./comfy-runtime";

const CHANNEL_NAME = "xcn_every_prompt_canvas_bridge";

export interface CanvasTabInfo {
  tabId: string;
  workflowName: string;
  workflowKey: string;
  tabKey: string;
  nodeCount: number;
  xcnNodeIds: string[];
  echoNodeIds: string[];
  focusedNodeId?: string;
  focusedSessionId?: string;
  visible: boolean;
  lastActiveAt: number;
}

export type CanvasExportResult =
  | {
      ok: true;
      tabId: string;
      workflowName: string;
      workflowKey: string;
      tabKey: string;
      apiPrompt: ComfyApiPrompt;
      workflow?: Record<string, unknown>;
      nodeCount: number;
      xcnNodeIds: string[];
      echoNodeIds: string[];
    }
  | {
      ok: false;
      error: string;
    };

type BridgeMessage =
  | { type: "canvas_ping"; fromTabId?: string }
  | { type: "canvas_status"; info: CanvasTabInfo }
  | { type: "canvas_bye"; tabId: string }
  | { type: "canvas_export_prompt"; reqId: string; targetTabId?: string }
  | {
      type: "canvas_export_prompt_reply";
      reqId: string;
      result: CanvasExportResult;
    };

export interface CanvasBridgeHostOptions {
  tabId: string;
  getTabInfo: () => CanvasTabInfo;
  exportPrompt: () => Promise<CanvasExportResult>;
}

export function startCanvasBridgeHost(opts: CanvasBridgeHostOptions): {
  publishStatus: () => void;
  dispose: () => void;
} {
  if (typeof window === "undefined" || typeof BroadcastChannel === "undefined") {
    return { publishStatus: () => {}, dispose: () => {} };
  }

  let bc: BroadcastChannel | null = null;
  try {
    bc = new BroadcastChannel(CHANNEL_NAME);
  } catch {
    return { publishStatus: () => {}, dispose: () => {} };
  }

  const publishStatus = () => {
    try {
      const msg: BridgeMessage = { type: "canvas_status", info: opts.getTabInfo() };
      bc?.postMessage(msg);
    } catch {
      // ignore closed channel
    }
  };

  bc.onmessage = (ev: MessageEvent) => {
    const data = ev.data as Partial<BridgeMessage> | null;
    if (!data || typeof data !== "object") return;
    if (data.type === "canvas_ping") {
      publishStatus();
      return;
    }
    if (data.type === "canvas_export_prompt") {
      const reqId = String(data.reqId || "").trim();
      const targetTabId = String(data.targetTabId || "").trim();
      if (!reqId) return;
      if (targetTabId && targetTabId !== opts.tabId) return;
      void (async () => {
        let result: CanvasExportResult;
        try {
          result = await opts.exportPrompt();
        } catch (err) {
          result = {
            ok: false,
            error: err instanceof Error ? err.message : String(err),
          };
        }
        try {
          const reply: BridgeMessage = {
            type: "canvas_export_prompt_reply",
            reqId,
            result,
          };
          bc?.postMessage(reply);
        } catch {
          // ignore
        }
      })();
    }
  };

  const onPageHide = () => {
    try {
      const bye: BridgeMessage = { type: "canvas_bye", tabId: opts.tabId };
      bc?.postMessage(bye);
    } catch {
      // ignore
    }
  };
  window.addEventListener("pagehide", onPageHide);
  window.addEventListener("beforeunload", onPageHide);

  publishStatus();

  return {
    publishStatus,
    dispose: () => {
      window.removeEventListener("pagehide", onPageHide);
      window.removeEventListener("beforeunload", onPageHide);
      onPageHide();
      try {
        bc?.close();
      } catch {
        // ignore
      }
      bc = null;
    },
  };
}

export interface CanvasBridgeClient {
  ping: () => void;
  exportPromptFromTab: (targetTabId: string, timeoutMs?: number) => Promise<CanvasExportResult>;
  dispose: () => void;
}

export function createCanvasBridgeClient(opts: {
  onTabsChange: (tabs: CanvasTabInfo[]) => void;
}): CanvasBridgeClient {
  if (typeof window === "undefined" || typeof BroadcastChannel === "undefined") {
    return {
      ping: () => {},
      exportPromptFromTab: async () => ({
        ok: false,
        error: "当前浏览器不支持跨标签页通信（BroadcastChannel）",
      }),
      dispose: () => {},
    };
  }

  let bc: BroadcastChannel | null = null;
  try {
    bc = new BroadcastChannel(CHANNEL_NAME);
  } catch {
    return {
      ping: () => {},
      exportPromptFromTab: async () => ({
        ok: false,
        error: "无法初始化跨标签页通信通道",
      }),
      dispose: () => {},
    };
  }

  const tabsMap = new Map<string, CanvasTabInfo>();
  const pendingExports = new Map<
    string,
    { resolve: (res: CanvasExportResult) => void; timer: number; targetTabId: string }
  >();

  const emitSortedTabs = () => {
    const now = Date.now();
    for (const [id, info] of tabsMap.entries()) {
      // Drop dead tabs that haven't responded in 60s
      if (now - info.lastActiveAt > 60000) {
        tabsMap.delete(id);
      }
    }
    const list = Array.from(tabsMap.values()).sort((a, b) => {
      if (a.visible !== b.visible) return a.visible ? -1 : 1;
      return b.lastActiveAt - a.lastActiveAt;
    });
    opts.onTabsChange(list);
  };

  bc.onmessage = (ev: MessageEvent) => {
    const data = ev.data as Partial<BridgeMessage> | null;
    if (!data || typeof data !== "object") return;
    if (data.type === "canvas_status" && data.info && data.info.tabId) {
      tabsMap.set(data.info.tabId, {
        ...data.info,
        lastActiveAt: Date.now(),
      });
      emitSortedTabs();
    } else if (data.type === "canvas_bye" && data.tabId) {
      if (tabsMap.delete(data.tabId)) {
        emitSortedTabs();
      }
    } else if (data.type === "canvas_export_prompt_reply" && data.reqId && data.result) {
      const pending = pendingExports.get(data.reqId);
      if (pending && (!data.result.ok || data.result.tabId === pending.targetTabId)) {
        window.clearTimeout(pending.timer);
        pendingExports.delete(data.reqId);
        pending.resolve(data.result);
      }
    }
  };

  const ping = () => {
    try {
      const msg: BridgeMessage = { type: "canvas_ping" };
      bc?.postMessage(msg);
    } catch {
      // ignore
    }
  };

  const exportPromptFromTab = (targetTabId: string, timeoutMs = 4000): Promise<CanvasExportResult> => {
    if (!bc) {
      return Promise.resolve({ ok: false, error: "画布通信通道未连接" });
    }
    const reqId = `exp_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
    return new Promise<CanvasExportResult>((resolve) => {
      const timer = window.setTimeout(() => {
        pendingExports.delete(reqId);
        resolve({
          ok: false,
          error: "关联的 ComfyUI 标签页未响应，请确认原画布标签页仍处于打开状态",
        });
      }, timeoutMs);
      pendingExports.set(reqId, { resolve, timer, targetTabId });
      try {
        const req: BridgeMessage = {
          type: "canvas_export_prompt",
          reqId,
          targetTabId,
        };
        bc?.postMessage(req);
      } catch (err) {
        window.clearTimeout(timer);
        pendingExports.delete(reqId);
        resolve({ ok: false, error: err instanceof Error ? err.message : String(err) });
      }
    });
  };

  const onFocus = () => ping();
  const onVis = () => {
    if (document.visibilityState === "visible") ping();
  };
  window.addEventListener("focus", onFocus);
  document.addEventListener("visibilitychange", onVis);

  ping();
  const heartbeat = window.setInterval(() => {
    emitSortedTabs();
    ping();
  }, 15000);

  return {
    ping,
    exportPromptFromTab,
    dispose: () => {
      window.clearInterval(heartbeat);
      window.removeEventListener("focus", onFocus);
      document.removeEventListener("visibilitychange", onVis);
      for (const [, p] of pendingExports.entries()) {
        window.clearTimeout(p.timer);
        p.resolve({ ok: false, error: "页面已关闭" });
      }
      pendingExports.clear();
      try {
        bc?.close();
      } catch {
        // ignore
      }
      bc = null;
    },
  };
}
