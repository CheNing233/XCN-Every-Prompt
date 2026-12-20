import * as React from "react";
import {
  Activity,
  BookOpen,
  Cpu,
  Eraser,
  ExternalLink,
  History,
  Link2,
  Loader2,
  MessageSquare,
  PanelLeft,
  PanelRight,
  Play,
  Puzzle,
  RotateCw,
  Square,
  X,
} from "lucide-react";
import {
  XCN_TAB_ID,
  showToast,
  xcnApi,
  type ChatSession,
  type LifecycleStatus,
  type LlmModelInfo,
  type ProcessorSpecInfo,
  type RunSnapshotItem,
  type SkillItem,
  type StatusResponse,
  type TaggerModelInfo,
  type WorkflowProject,
  type XcnConfig,
} from "@/lib/api";
import {
  createCanvasBridgeClient,
  type CanvasBridgeClient,
  type CanvasTabInfo,
} from "@/lib/canvas-bridge";
import {
  cancelComfyQueueItems,
  computeNextSeedAfterRun,
  connectComfyWebSocket,
  deleteComfyHistoryItems,
  fetchComfyHistory,
  fetchComfyQueue,
  generateRandomSeed,
  inspectApiPrompt,
  interruptComfyExecution,
  matchesProjectCanvas,
  normalizeSeedControlMode,
  promptMatchesProject,
  selectCanvasTab,
  type SessionRunDraft,
  submitComfyPrompt,
  type ComfyApiPrompt,
  type ComfyHistoryEntry,
  type ComfyHistoryMediaItem,
  type ComfyLiveProgress,
  type ComfyLoadedWorkflow,
  type ComfyQueueSnapshot,
  type SeedControlMode,
} from "@/lib/comfy-runtime";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  ResizableHandle,
  ResizablePanel,
  ResizablePanelGroup,
  useDefaultLayout,
} from "@/components/ui/resizable";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import type { StudioTabId } from "@/components/composer/PromptComposer";
import { cn } from "@/lib/utils";
import { AssetsTab, type AssetsTabProps } from "./AssetsTab";
import { ComfyRuntimeTab } from "./ComfyRuntimeTab";
import { ComposeTab, type PendingComposerInsert } from "./ComposeTab";
import { ExtensionsTab, type ExtensionsTabProps } from "./ExtensionsTab";
import { HistoryTab } from "./HistoryTab";
import { ProjectSidebar, type SessionSnapshotsBucket } from "./ProjectSidebar";
import { RolesSettingsTab } from "./RolesSettingsTab";
import type { NodeBinding } from "./StudioDialog";
import { findLatestRunSnapshot } from "@/lib/snapshot-messages";

const COMFY_CLIENT_ID =
  typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
    ? `xcn_ui_${crypto.randomUUID().slice(0, 12)}`
    : `xcn_ui_${Date.now().toString(36)}`;

function readBoolPref(key: string, fallback: boolean): boolean {
  try {
    const raw = window.localStorage.getItem(key);
    if (raw === "true") return true;
    if (raw === "false") return false;
  } catch {
    // ignore
  }
  return fallback;
}

function writeBoolPref(key: string, val: boolean): void {
  try {
    window.localStorage.setItem(key, val ? "true" : "false");
  } catch {
    // ignore
  }
}

export function formatVramLabel(lifecycle: LifecycleStatus | null): {
  text: string;
  title: string;
  tone: "idle" | "warm" | "hot" | "running";
} {
  if (!lifecycle) return { text: "显存检测中", title: "正在检测显存状态", tone: "idle" };
  const state = String(lifecycle.state || "idle");
  const tier = String(
    lifecycle.tier || (state === "running" ? "running" : state === "cached" ? "vram_hot" : "unloaded")
  );
  const vram = lifecycle.vram || {};
  const ram = lifecycle.ram || {};
  const warmList = Array.isArray(lifecycle.ram_warm_models) ? lifecycle.ram_warm_models : [];
  const idleRem = typeof lifecycle.idle_remaining_sec === "number" ? lifecycle.idle_remaining_sec : null;

  const vramPart =
    vram.cuda_available && typeof vram.free_mb === "number" && typeof vram.total_mb === "number"
      ? `显存 ${(vram.free_mb / 1024).toFixed(1)}/${(vram.total_mb / 1024).toFixed(1)} GB`
      : "CPU 模式";
  const ramPart =
    typeof ram.available_mb === "number" && typeof ram.total_mb === "number" && ram.total_mb > 0
      ? ` · 可用运存 ${(ram.available_mb / 1024).toFixed(1)}/${(ram.total_mb / 1024).toFixed(1)} GB`
      : "";
  const warmPart =
    warmList.length > 0 ? ` · 运存已预热 ${warmList.map((m) => m.name).join(", ")}` : "";

  if (tier === "running") {
    return {
      text: `${vramPart} · 推理中`,
      title: `正在运行：${lifecycle.active_model || "本地模型"}${ramPart}${warmPart}`,
      tone: "running",
    };
  }
  if (tier === "vram_hot") {
    const ttl = idleRem !== null ? ` (${idleRem}s)` : "";
    return {
      text: `显存已加载${ttl} · ${vramPart}`,
      title: `模型已常驻显存：${lifecycle.active_model || "本地模型"}（连续对话免重载，出图或空闲超时自动释放）${ramPart}${warmPart}`,
      tone: "hot",
    };
  }
  if (tier === "ram_warm") {
    return {
      text: `内存已预载 · ${vramPart}`,
      title: `模型已预载到内存（不占用显存）${warmPart}${ramPart}`,
      tone: "warm",
    };
  }
  return {
    text: vramPart,
    title: `当前空闲，无显存占用${ramPart}`,
    tone: "idle",
  };
}

export type StudioRoute =
  | { primary: "compose" | "runtime" | "history" | "roles" }
  | { primary: "assets"; assetSub: NonNullable<AssetsTabProps["subTab"]> }
  | { primary: "extensions"; extSub: NonNullable<ExtensionsTabProps["subTab"]> };

const STUDIO_ROUTES = {
  compose: { primary: "compose" },
  runtime: { primary: "runtime" },
  assets: { primary: "assets", assetSub: "presets" },
  library: { primary: "assets", assetSub: "presets" },
  wildcards: { primary: "assets", assetSub: "wildcards" },
  random: { primary: "assets", assetSub: "wildcards" },
  tags: { primary: "assets", assetSub: "tags" },
  history: { primary: "history" },
  extensions: { primary: "extensions", extSub: "rules" },
  rules: { primary: "extensions", extSub: "rules" },
  skills: { primary: "extensions", extSub: "skills" },
  fn: { primary: "extensions", extSub: "fn" },
  roles: { primary: "roles" },
  models: { primary: "roles" },
} satisfies Record<StudioTabId, StudioRoute>;

export function resolveStudioRoute(tab: StudioTabId): StudioRoute {
  return STUDIO_ROUTES[tab] ?? STUDIO_ROUTES.compose;
}

const TAB_TRIGGER_CLASS = "h-6.5 shrink-0 scroll-mx-2 gap-1 px-2 text-[11.5px]";
const SCROLL_PANEL_CLASS =
  "mt-0 min-h-0 flex-1 overflow-y-auto overflow-x-hidden p-3 [scrollbar-gutter:stable]";

export interface StudioWorkspaceProps {
  mode: "dialog" | "standalone";
  isOpen: boolean;
  openSeq: number;
  binding: NodeBinding | null;
  initialTab?: StudioTabId;
  initialSessionId?: string;
  sourceTabId?: string;
  portalContainer: HTMLElement | null;
  onRequestClose?: () => void;
}

export const StudioWorkspace: React.FC<StudioWorkspaceProps> = ({
  mode,
  isOpen,
  openSeq,
  binding,
  initialTab = "compose",
  initialSessionId,
  sourceTabId,
  portalContainer,
  onRequestClose,
}) => {
  const tabListRef = React.useRef<HTMLDivElement | null>(null);
  const [route, setRoute] = React.useState(() => resolveStudioRoute(initialTab));
  const activeTab = route.primary;

  const [statusData, setStatusData] = React.useState<StatusResponse | null>(null);
  const [lifecycle, setLifecycle] = React.useState<LifecycleStatus | null>(null);
  const [config, setConfig] = React.useState<XcnConfig | null>(null);
  const [skills, setSkills] = React.useState<SkillItem[]>([]);
  const [llmModels, setLlmModels] = React.useState<LlmModelInfo[]>([]);
  const [taggerModels, setTaggerModels] = React.useState<TaggerModelInfo[]>([]);
  const [processors, setProcessors] = React.useState<ProcessorSpecInfo[]>([]);
  const [unloading, setUnloading] = React.useState(false);
  const [restartNotice, setRestartNotice] = React.useState<string>("");
  const [pendingInsert, setPendingInsert] = React.useState<PendingComposerInsert | null>(null);

  const [activeSessionId, setActiveSessionId] = React.useState<string>(() => {
    const boundSid = binding?.getState().composer_state?.session_id;
    return String(boundSid ?? initialSessionId ?? "");
  });
  const activeSessionIdRef = React.useRef(activeSessionId);
  activeSessionIdRef.current = activeSessionId;

  const runDraftRef = React.useRef<SessionRunDraft | null>(null);
  const selectionSeq = React.useRef(0);
  const projectsSeq = React.useRef(0);
  const [projects, setProjects] = React.useState<WorkflowProject[]>([]);
  const [allSessions, setAllSessions] = React.useState<ChatSession[]>([]);
  const allSessionsRef = React.useRef<ChatSession[]>(allSessions);
  allSessionsRef.current = allSessions;
  const [projectsLoading, setProjectsLoading] = React.useState(false);
  const [activeProjectId, setActiveProjectId] = React.useState<string>(() =>
    String(binding?.getState().composer_state?.project_id || "")
  );
  const [sidebarOpen, setSidebarOpen] = React.useState<boolean>(() =>
    readBoolPref("xcn_project_sidebar_open", true)
  );
  const [outputPaneOpen, setOutputPaneOpen] = React.useState<boolean>(() =>
    readBoolPref("xcn_output_pane_open", true)
  );
  const [snapshotRefreshTick, setSnapshotRefreshTick] = React.useState(0);
  const [snapshotsBySession, setSnapshotsBySession] = React.useState<
    Record<string, SessionSnapshotsBucket>
  >({});
  const snapshotsOpenRef = React.useRef(snapshotsBySession);
  snapshotsOpenRef.current = snapshotsBySession;
  const inFlightSnapshotsRef = React.useRef<Set<string>>(new Set());
  const snapshotLoadSeqRef = React.useRef<Record<string, number>>({});
  const [snapshotActionBusy, setSnapshotActionBusy] = React.useState(false);

  const loadSessionSnapshots = React.useCallback(async (sid: string, force = false) => {
    const clean = String(sid || "").trim();
    if (!clean) return;
    if (!force && inFlightSnapshotsRef.current.has(clean)) return;
    const reqSeq = (snapshotLoadSeqRef.current[clean] || 0) + 1;
    snapshotLoadSeqRef.current[clean] = reqSeq;
    inFlightSnapshotsRef.current.add(clean);
    setSnapshotsBySession((prev) => {
      const existing = prev[clean];
      // Avoid flashing spinner during silent background refreshes once already loaded
      if (existing?.loaded) return prev;
      return {
        ...prev,
        [clean]: {
          items: existing?.items ?? [],
          loaded: false,
          loading: true,
        },
      };
    });
    try {
      const res = await xcnApi.listSessionRunSnapshots(clean, 40);
      if (snapshotLoadSeqRef.current[clean] !== reqSeq) return;
      setSnapshotsBySession((prev) => ({
        ...prev,
        [clean]: {
          items: (res.items || []).filter((snap) => snap.session_id === clean),
          loaded: true,
          loading: false,
        },
      }));
    } catch {
      if (snapshotLoadSeqRef.current[clean] !== reqSeq) return;
      setSnapshotsBySession((prev) => ({
        ...prev,
        [clean]: {
          items: prev[clean]?.items ?? [],
          loaded: prev[clean]?.loaded ?? false,
          loading: false,
        },
      }));
    } finally {
      if (snapshotLoadSeqRef.current[clean] === reqSeq) {
        inFlightSnapshotsRef.current.delete(clean);
      }
    }
  }, []);

  // Align activeSessionId, activeProjectId & seed widgets with bound node whenever Studio dialog reopens or updates
  React.useEffect(() => {
    if (mode !== "dialog" || !isOpen || !binding) return;
    const st = binding.getState();
    const boundSid = String(st.composer_state?.session_id || "").trim();
    if (boundSid && boundSid !== activeSessionIdRef.current) {
      setActiveSessionId(boundSid);
    }
    const boundPid = String(st.composer_state?.project_id || "").trim();
    if (boundPid) {
      setActiveProjectId(boundPid);
    }
    if (typeof st.seed === "number" && Number.isFinite(st.seed)) {
      setSeed(Math.max(0, Math.floor(st.seed)));
    }
    if (st.control_after_generate) {
      setSeedControl(normalizeSeedControlMode(st.control_after_generate));
    }
    const unsub = binding.subscribeState?.(() => {
      const next = binding.getState();
      if (next.composer_state.session_id !== activeSessionIdRef.current) return;
      if (typeof next.seed === "number" && Number.isFinite(next.seed)) {
        setSeed((prev) => {
          const clean = Math.max(0, Math.floor(next.seed));
          return prev === clean ? prev : clean;
        });
      }
      if (next.control_after_generate) {
        const cleanCtrl = normalizeSeedControlMode(next.control_after_generate);
        setSeedControl((prev) => (prev === cleanCtrl ? prev : cleanCtrl));
      }
    });
    return () => unsub?.();
  }, [mode, isOpen, openSeq, binding]);

  React.useEffect(() => {
    if (!isOpen || !activeSessionId) return;
    void loadSessionSnapshots(activeSessionId);
    const timer = window.setInterval(() => {
      if (document.visibilityState === "visible") void loadSessionSnapshots(activeSessionId);
    }, 8000);
    return () => window.clearInterval(timer);
  }, [isOpen, activeSessionId, snapshotRefreshTick, loadSessionSnapshots]);

  // Local UI state for inspecting a run snapshot (does NOT hijack live runs or top-right "运行")
  const [viewingSnapshotId, setViewingSnapshotId] = React.useState<number | null>(null);
  const [viewingSnapshotUnlockSeed, setViewingSnapshotUnlockSeed] = React.useState<boolean>(false);

  const selectedSnapshotObject = React.useMemo<RunSnapshotItem | null>(() => {
    if (!activeSessionId || viewingSnapshotId === null) return null;
    const bucket = snapshotsBySession[activeSessionId];
    if (!bucket) return null;
    return bucket.items.find((s) => s.id === viewingSnapshotId) || null;
  }, [activeSessionId, viewingSnapshotId, snapshotsBySession]);

  const latestSessionSnapshot = React.useMemo<RunSnapshotItem | null>(() => {
    if (!activeSessionId) return null;
    const bucket = snapshotsBySession[activeSessionId];
    if (!bucket) return null;
    return findLatestRunSnapshot(bucket.items);
  }, [activeSessionId, snapshotsBySession]);

  const shellLayout = useDefaultLayout({
    id: "xcn-workspace-shell-v1",
    storage: typeof window !== "undefined" ? window.localStorage : undefined,
  });

  const refreshProjectsAndSessions = React.useCallback(async () => {
    const seq = ++projectsSeq.current;
    setProjectsLoading(true);
    try {
      const [projRes, sessRes] = await Promise.all([
        xcnApi.listProjects({ include_temporary: true, include_archived: true }),
        xcnApi.listSessions({ include_temporary: true, include_archived: true, limit: 300 }),
      ]);
      const pItems = projRes.items || [];
      const sItems = sessRes.items || [];
      const curSid = activeSessionIdRef.current;
      if (curSid && !sItems.some((s) => s.id === curSid)) {
        const detail = await xcnApi.getSession(curSid, { create: false }).catch(() => null);
        if (detail?.session) sItems.push(detail.session);
      }
      if (seq !== projectsSeq.current) return;
      setProjects(pItems);
      setAllSessions(sItems);
      if (curSid) {
        const matchedSess = sItems.find((s) => s.id === curSid);
        if (matchedSess?.project_id) {
          setActiveProjectId(matchedSess.project_id);
        }
      } else if (sItems.length > 0 && !activeSessionIdRef.current && selectionSeq.current === 0) {
        const first = sItems[0];
        setActiveSessionId(first.id);
        if (first.project_id) setActiveProjectId(first.project_id);
      }
    } catch {
      // ignore offline
    } finally {
      if (seq === projectsSeq.current) setProjectsLoading(false);
    }
  }, []);

  const activeProject = React.useMemo<WorkflowProject | null>(() => {
    const curSess = allSessions.find((s) => s.id === activeSessionId);
    const pid = curSess ? curSess.project_id : activeProjectId;
    if (!pid) return null;
    return projects.find((p) => p.id === pid) || null;
  }, [allSessions, activeSessionId, activeProjectId, projects]);

  const [externalSessionEvent, setExternalSessionEvent] = React.useState<{
    tick: number;
    sessionId?: string;
    reason?: string;
    nextSessionId?: string;
  } | null>(null);

  const handleActiveSessionChange = React.useCallback(
    (nextSid: string) => {
      const clean = String(nextSid || "").trim();
      if (clean !== activeSessionIdRef.current) {
        setViewingSnapshotId(null);
        setViewingSnapshotUnlockSeed(false);
      }
      selectionSeq.current += 1;
      activeSessionIdRef.current = clean;
      setActiveSessionId(clean);
      const matched = allSessionsRef.current.find((s) => s.id === clean);
      if (matched) setActiveProjectId(matched.project_id || "");
      else if (clean) void refreshProjectsAndSessions();
      if (mode === "standalone" && typeof window !== "undefined") {
        try {
          const url = new URL(window.location.href);
          if (clean && clean !== "default") {
            url.searchParams.set("session", clean);
          } else {
            url.searchParams.delete("session");
          }
          window.history.replaceState(null, "", url.toString());
        } catch {
          // ignore history errors
        }
      }
    },
    [mode, refreshProjectsAndSessions]
  );

  const handleToggleSidebar = React.useCallback(() => {
    setSidebarOpen((prev) => {
      const next = !prev;
      writeBoolPref("xcn_project_sidebar_open", next);
      return next;
    });
  }, []);

  const handleToggleOutputPane = React.useCallback(() => {
    setOutputPaneOpen((prev) => {
      const next = !prev;
      writeBoolPref("xcn_output_pane_open", next);
      return next;
    });
  }, []);

  // ComfyUI loosely-coupled runtime state
  const [wsConnected, setWsConnected] = React.useState(false);
  const [runtimeAvailable, setRuntimeAvailable] = React.useState(true);
  const [globalQueue, setComfyQueue] = React.useState<ComfyQueueSnapshot>({ running: [], pending: [] });
  const [globalProgress, setComfyProgress] = React.useState<ComfyLiveProgress | null>(null);
  const [comfyHistory, setComfyHistory] = React.useState<ComfyHistoryEntry[]>([]);
  const [comfyLoading, setComfyLoading] = React.useState(false);
  const [comfySubmitting, setComfySubmitting] = React.useState(false);
  const [canvasTabs, setCanvasTabs] = React.useState<CanvasTabInfo[]>([]);
  const [selectedCanvasTabId, setSelectedCanvasTabId] = React.useState<string | null>(null);
  const [wantsTemplate, setUseOverrideTemplate] = React.useState(false);
  const [loadedWorkflow, setLoadedWorkflow] = React.useState<ComfyLoadedWorkflow | null>(null);
  const userClearedWorkflowRef = React.useRef(false);
  const canvasBridgeRef = React.useRef<CanvasBridgeClient | null>(null);
  const [bindSession, setBindSession] = React.useState(() => readBoolPref("xcn_bind_session", true));
  const [seed, setSeed] = React.useState<number>(() => {
    const boundSeed = binding?.getState().seed;
    if (typeof boundSeed === "number" && Number.isFinite(boundSeed)) {
      return Math.max(0, Math.floor(boundSeed));
    }
    try {
      const saved = window.localStorage.getItem("xcn_seed");
      if (saved !== null) {
        const parsed = Number(saved);
        if (Number.isFinite(parsed) && parsed >= 0) return Math.floor(parsed);
      }
    } catch {
      // ignore
    }
    return generateRandomSeed();
  });
  const seedRef = React.useRef<number>(seed);
  seedRef.current = seed;

  const [seedControl, setSeedControl] = React.useState<SeedControlMode>(() => {
    const boundCtrl = binding?.getState().control_after_generate;
    if (boundCtrl) return normalizeSeedControlMode(boundCtrl);
    try {
      const saved = window.localStorage.getItem("xcn_seed_control");
      if (saved) return normalizeSeedControlMode(saved);
    } catch {
      // ignore
    }
    return "randomize";
  });
  const seedControlRef = React.useRef<SeedControlMode>(seedControl);
  seedControlRef.current = seedControl;

  // Reset manual tab/template override whenever user switches to a session belonging to another workflow
  const lastActiveProjectIdRef = React.useRef<string>(activeProject?.id || "");
  React.useEffect(() => {
    const nextPid = activeProject?.id || "";
    if (nextPid !== lastActiveProjectIdRef.current) {
      lastActiveProjectIdRef.current = nextPid;
      setSelectedCanvasTabId(null);
      setUseOverrideTemplate(false);
    }
  }, [activeProject?.id]);

  const submittedSessions = React.useRef(new Map<string, string>());
  const belongsToSession = (item: ComfyQueueSnapshot["running"][number]) =>
    item.sessionIds.includes(activeSessionId) || submittedSessions.current.get(item.promptId) === activeSessionId;
  const comfyQueue: ComfyQueueSnapshot = {
    running: globalQueue.running.filter(belongsToSession),
    pending: globalQueue.pending.filter(belongsToSession),
  };
  const queueRemaining = comfyQueue.running.length + comfyQueue.pending.length;
  const comfyProgress = globalProgress?.promptId && (
    submittedSessions.current.get(globalProgress.promptId) === activeSessionId ||
    comfyQueue.running.some((row) => row.promptId === globalProgress.promptId)
  ) ? globalProgress : null;
  const selectedSession = allSessions.find((s) => s.id === activeSessionId);
  const ownershipReady = Boolean(selectedSession && (!selectedSession.project_id || activeProject));
  const useOverrideTemplate = Boolean(wantsTemplate && loadedWorkflow &&
    (!activeProject || promptMatchesProject(loadedWorkflow.prompt, activeProject)));
  const activeCanvasTab = ownershipReady
    ? selectCanvasTab(canvasTabs, activeProject, selectedCanvasTabId, sourceTabId)
    : null;
  const canWriteHost = React.useCallback(() => {
    const host = binding?.getState().composer_state;
    return Boolean(host && host.session_id === activeSessionIdRef.current &&
      (host.project_id || "") === (activeProject?.id || ""));
  }, [binding, activeProject?.id]);

  const usingLiveCanvas = Boolean(activeCanvasTab && !useOverrideTemplate);
  const usingCachedProjectWorkflow = Boolean(
    !useOverrideTemplate &&
      !usingLiveCanvas &&
      activeProject &&
      !activeProject.disconnected &&
      activeProject.has_cached_api_prompt
  );

  React.useEffect(() => {
    if (!isOpen) return;
    const client = createCanvasBridgeClient({
      onTabsChange: (tabs) => setCanvasTabs(tabs),
    });
    canvasBridgeRef.current = client;
    return () => {
      client.dispose();
      if (canvasBridgeRef.current === client) {
        canvasBridgeRef.current = null;
      }
    };
  }, [isOpen]);

  const insertSeqRef = React.useRef(1);
  const refreshVersion = React.useRef(0);
  const comfyRefreshTimerRef = React.useRef<number | null>(null);

  const switchTab = React.useCallback((tab: StudioTabId) => {
    setRoute(resolveStudioRoute(tab));
  }, []);

  React.useEffect(() => {
    if (!activeSessionId || viewingSnapshotId === null) return;
    const bucket = snapshotsBySession[activeSessionId];
    if (!bucket || !bucket.loaded || bucket.loading) return;
    const exists = bucket.items.some((s) => s.id === viewingSnapshotId);
    if (!exists) {
      setViewingSnapshotId(null);
      setViewingSnapshotUnlockSeed(false);
    }
  }, [activeSessionId, viewingSnapshotId, snapshotsBySession]);

  const handleToggleSnapshotPin = React.useCallback(
    async (snap: RunSnapshotItem) => {
      setSnapshotActionBusy(true);
      try {
        await xcnApi.setRunSnapshotPinned(snap.id, !snap.pinned);
        await loadSessionSnapshots(snap.session_id);
        void refreshProjectsAndSessions();
        showToast(snap.pinned ? `已取消固定快照 #${snap.id}` : `已固定快照 #${snap.id}`);
      } catch (err) {
        showToast(err instanceof Error ? err.message : "操作失败", true);
      } finally {
        setSnapshotActionBusy(false);
      }
    },
    [loadSessionSnapshots, refreshProjectsAndSessions]
  );

  const handleDeleteSnapshot = React.useCallback(
    async (snap: RunSnapshotItem) => {
      setSnapshotActionBusy(true);
      try {
        await xcnApi.deleteRunSnapshot(snap.id);
        if (snap.session_id === activeSessionId && viewingSnapshotId === snap.id) {
          setViewingSnapshotId(null);
          setViewingSnapshotUnlockSeed(false);
        }
        await loadSessionSnapshots(snap.session_id);
        void refreshProjectsAndSessions();
        showToast(`已删除快照 #${snap.id}`);
      } catch (err) {
        showToast(err instanceof Error ? err.message : "删除快照失败", true);
      } finally {
        setSnapshotActionBusy(false);
      }
    },
    [activeSessionId, viewingSnapshotId, loadSessionSnapshots, refreshProjectsAndSessions]
  );

  const handlePruneUnpinnedSnapshots = React.useCallback(
    async (sid: string) => {
      setSnapshotActionBusy(true);
      try {
        const res = await xcnApi.pruneUnpinnedRunSnapshots(sid, 0);
        await loadSessionSnapshots(sid);
        void refreshProjectsAndSessions();
        showToast(`已清理 ${res.deleted_count} 条未固定快照`);
      } catch (err) {
        showToast(err instanceof Error ? err.message : "清理失败", true);
      } finally {
        setSnapshotActionBusy(false);
      }
    },
    [loadSessionSnapshots, refreshProjectsAndSessions]
  );

  const handleApplySnapshotToSession = React.useCallback(
    async (snap: RunSnapshotItem) => {
      setSnapshotActionBusy(true);
      try {
        const res = await xcnApi.applyRunSnapshotToSession(snap.id);
        showToast(
          res.updated_seqs.length > 0
            ? `已将快照 #${snap.id} 应用到当前会话（更新 ${res.updated_seqs.length} 步）`
            : `已将快照 #${snap.id} 应用到当前会话`
        );
        setViewingSnapshotId(null);
        setViewingSnapshotUnlockSeed(false);
        setExternalSessionEvent((prev) => ({
          tick: (prev?.tick || 0) + 1,
          sessionId: snap.session_id,
          reason: "apply_snapshot",
        }));
        void refreshProjectsAndSessions();
      } catch (err) {
        showToast(err instanceof Error ? err.message : "写回会话失败", true);
      } finally {
        setSnapshotActionBusy(false);
      }
    },
    [refreshProjectsAndSessions]
  );

  const handleForkFromSnapshot = React.useCallback(
    async (snap: RunSnapshotItem) => {
      setSnapshotActionBusy(true);
      try {
        const res = await xcnApi.forkSession(snap.session_id, { from_snapshot_id: snap.id });
        showToast(`已分叉新会话「${res.session.title}」`);
        await refreshProjectsAndSessions();
        if (res.session.project_id) setActiveProjectId(res.session.project_id);
        handleActiveSessionChange(res.session.id);
      } catch (err) {
        showToast(err instanceof Error ? err.message : "分叉会话失败", true);
      } finally {
        setSnapshotActionBusy(false);
      }
    },
    [refreshProjectsAndSessions, handleActiveSessionChange]
  );

  const handlePinSnapshotEcho = React.useCallback(
    async (snap: RunSnapshotItem, mediaIdx: number) => {
      setSnapshotActionBusy(true);
      try {
        await xcnApi.pinSnapshotEchoToSession(snap.id, mediaIdx);
        showToast("已保存到当前会话");
        setExternalSessionEvent((prev) => ({
          tick: (prev?.tick || 0) + 1,
          sessionId: snap.session_id,
          reason: "pin_echo",
        }));
      } catch (err) {
        showToast(err instanceof Error ? err.message : "固定回流失败", true);
      } finally {
        setSnapshotActionBusy(false);
      }
    },
    []
  );

  React.useEffect(() => {
    if (openSeq > 0) {
      switchTab(initialTab);
    }
  }, [openSeq, initialTab, switchTab]);

  const refreshMeta = React.useCallback(async () => {
    const version = ++refreshVersion.current;
    const [statusResult, configResult] = await Promise.allSettled([
      xcnApi.status(),
      xcnApi.getConfig(),
    ]);
    if (version !== refreshVersion.current) return;

    if (statusResult.status === "fulfilled") {
      setStatusData(statusResult.value);
      setLifecycle(statusResult.value.lifecycle || null);
    }
    if (configResult.status === "fulfilled") {
      const cfgRes = configResult.value;
      setConfig(cfgRes.config || null);
      setLlmModels(cfgRes.llm_models || []);
      setTaggerModels(cfgRes.tagger_models || []);
      setProcessors(cfgRes.processors || []);
      if (Array.isArray(cfgRes.skills)) {
        setSkills(cfgRes.skills);
      } else {
        const sk = await xcnApi.listSkills().catch(() => ({ ok: true, items: [] as SkillItem[] }));
        if (version === refreshVersion.current) setSkills(sk.items || []);
      }
    }
    const failure = configResult.status === "rejected" ? configResult : statusResult;
    if (failure.status === "rejected" && version === refreshVersion.current) {
      const error: unknown = failure.reason;
      showToast(
        `加载工作台状态失败 · ${error instanceof Error ? error.message : String(error)}`,
        true
      );
    }
  }, []);

  const refreshComfyRuntime = React.useCallback(async (silent = false) => {
    if (!silent) setComfyLoading(true);
    try {
      const [qRes, hRes] = await Promise.allSettled([fetchComfyQueue(), fetchComfyHistory(40)]);
      let okAny = false;
      if (qRes.status === "fulfilled") {
        okAny = true;
        setComfyQueue(qRes.value);
      }
      if (hRes.status === "fulfilled") {
        okAny = true;
        const items = hRes.value;
        setComfyHistory(items);
        // Auto-select latest executable workflow (prefer XCN-aware workflow) if none loaded yet
        setLoadedWorkflow((prev) => {
          if (prev || userClearedWorkflowRef.current) return prev;
          const preferred =
            items.find((e) => e.apiPrompt && (e.xcnNodeIds.length > 0 || e.echoNodeIds.length > 0)) ||
            items.find((e) => e.apiPrompt);
          if (!preferred || !preferred.apiPrompt) return null;
          return {
            source: "history",
            label: `历史 #${preferred.number || preferred.promptId.slice(0, 8)}`,
            prompt: preferred.apiPrompt,
            nodeCount: preferred.nodeCount,
            xcnNodeIds: preferred.xcnNodeIds,
            echoNodeIds: preferred.echoNodeIds,
            loadedAt: Date.now(),
            historyPromptId: preferred.promptId,
          };
        });
      }
      setRuntimeAvailable(okAny);
    } finally {
      if (!silent) setComfyLoading(false);
    }
  }, []);

  const scheduleComfyRefresh = React.useCallback(
    (delayMs = 250) => {
      if (comfyRefreshTimerRef.current !== null) {
        window.clearTimeout(comfyRefreshTimerRef.current);
      }
      comfyRefreshTimerRef.current = window.setTimeout(() => {
        comfyRefreshTimerRef.current = null;
        void refreshComfyRuntime(true);
      }, delayMs);
    },
    [refreshComfyRuntime]
  );

  React.useEffect(() => {
    if (!isOpen) return;
    void refreshMeta();
    void refreshComfyRuntime(false);
    void refreshProjectsAndSessions();
  }, [isOpen, openSeq, refreshMeta, refreshComfyRuntime, refreshProjectsAndSessions]);

  const realtimeEventTimestampsRef = React.useRef<Map<string, number>>(new Map());
  const isDuplicateRealtimeEvent = React.useCallback((key: string, windowMs = 200) => {
    const now = Date.now();
    const map = realtimeEventTimestampsRef.current;
    const prevTs = map.get(key) ?? 0;
    if (prevTs > 0 && now - prevTs < windowMs) {
      return true;
    }
    map.set(key, now);
    if (map.size > 64) {
      for (const [k, ts] of map.entries()) {
        if (now - ts > 5000) map.delete(k);
      }
    }
    return false;
  }, []);

  // Live SSE listener for Echo / MCP / external session updates
  React.useEffect(() => {
    if (!isOpen || typeof EventSource === "undefined") return;
    let es: EventSource | null = null;
    try {
      es = new EventSource(xcnApi.getEventsStreamUrl());
      const onSessionUpdated = (raw: string) => {
        try {
          const data = JSON.parse(raw) as Record<string, unknown>;
          const sid = String(data.session_id || "").trim();
          const reason = String(data.reason || "").trim();
          const nextSessionId = String(data.next_session_id || "").trim() || undefined;
          if (isDuplicateRealtimeEvent(`session|${sid}|${reason}`)) return;
          if (reason === "delete_session" || !sid || sid === activeSessionIdRef.current) {
            setExternalSessionEvent((prev) => ({
              tick: (prev?.tick || 0) + 1,
              sessionId: sid || undefined,
              reason: reason || undefined,
              nextSessionId,
            }));
          }
          if (reason === "echo" && sid === activeSessionIdRef.current) {
            const actorName = String(
              (data.actor as Record<string, unknown> | undefined)?.name || "工作流回流"
            );
            const cnt = Number(data.media_count || 0);
            showToast(`「${actorName}」已回流${cnt > 0 ? ` ${cnt} 项产物` : "结果"}到会话`);
          }
        } catch {
          // ignore
        }
      };
      es.addEventListener("xcn.session_updated", (ev) =>
        onSessionUpdated((ev as MessageEvent).data)
      );
      es.addEventListener("session_updated", (ev) => onSessionUpdated((ev as MessageEvent).data));
      es.addEventListener("xcn.projects_updated", () => {
        if (isDuplicateRealtimeEvent("projects")) return;
        void refreshProjectsAndSessions();
      });
      es.addEventListener("xcn.snapshot_updated", (ev) => {
        let evSid = "";
        try {
          const parsed = JSON.parse((ev as MessageEvent).data || "{}") as Record<string, unknown>;
          evSid = String(parsed.session_id || "").trim();
        } catch {
          // ignore
        }
        if (evSid && evSid !== activeSessionIdRef.current && !snapshotsOpenRef.current[evSid]?.loaded) return;
        if (evSid) {
          void loadSessionSnapshots(evSid, true);
        } else {
          setSnapshotRefreshTick((t) => t + 1);
        }
        void refreshProjectsAndSessions();
      });
    } catch {
      // ignore if SSE unavailable
    }
    return () => {
      try {
        es?.close();
      } catch {
        // ignore
      }
    };
  }, [isOpen, refreshProjectsAndSessions, loadSessionSnapshots, isDuplicateRealtimeEvent]);

  // Live ComfyUI WebSocket for queue / node progress / completion
  React.useEffect(() => {
    if (!isOpen) return;
    const disconnect = connectComfyWebSocket({
      clientId: COMFY_CLIENT_ID,
      onConnectionChange: (connected) => {
        setWsConnected(connected);
        if (connected) {
          setRuntimeAvailable(true);
          scheduleComfyRefresh(150);
        }
      },
      onQueueRemaining: (remaining) => {
        if (remaining === 0) setComfyProgress(null);
        scheduleComfyRefresh(200);
      },
      onExecuting: ({ node, prompt_id }) => {
        if (node === null) {
          setComfyProgress(null);
          scheduleComfyRefresh(250);
        } else {
          setComfyProgress((prev) => ({
            promptId: prompt_id || prev?.promptId,
            nodeId: node,
            value: prev?.nodeId === node ? prev.value : undefined,
            max: prev?.nodeId === node ? prev.max : undefined,
          }));
        }
      },
      onProgress: ({ value, max, prompt_id, node }) => {
        setComfyProgress((prev) => ({
          promptId: prompt_id || prev?.promptId,
          nodeId: node || prev?.nodeId,
          value,
          max,
        }));
      },
      onExecuted: () => {
        scheduleComfyRefresh(300);
      },
      onExecutionError: ({ exception_message, prompt_id }) => {
        setComfyProgress(null);
        if (!prompt_id || submittedSessions.current.get(prompt_id) !== activeSessionIdRef.current) {
          scheduleComfyRefresh(250);
          return;
        }
        showToast(
          `工作流执行失败${exception_message ? `：${exception_message}` : ""}`,
          true
        );
        scheduleComfyRefresh(250);
      },
      onExecutionSuccess: () => {
        setComfyProgress(null);
        scheduleComfyRefresh(250);
      },
      onXcnSessionUpdated: (data) => {
        const sid = String(data.session_id || "").trim();
        const reason = String(data.reason || "").trim();
        const nextSessionId = String(data.next_session_id || "").trim() || undefined;
        if (isDuplicateRealtimeEvent(`session|${sid}|${reason}`)) return;
        if (reason === "delete_session" || !sid || sid === activeSessionIdRef.current) {
          setExternalSessionEvent((prev) => ({
            tick: (prev?.tick || 0) + 1,
            sessionId: sid || undefined,
            reason: reason || undefined,
            nextSessionId,
          }));
        }
        void refreshProjectsAndSessions();
      },
      onXcnProjectsUpdated: () => {
        if (isDuplicateRealtimeEvent("projects")) return;
        void refreshProjectsAndSessions();
      },
      onXcnSnapshotUpdated: (data) => {
        const evSid = String(data?.session_id || "").trim();
        if (evSid && evSid !== activeSessionIdRef.current && !snapshotsOpenRef.current[evSid]?.loaded) return;
        if (evSid) {
          void loadSessionSnapshots(evSid, true);
        } else {
          setSnapshotRefreshTick((t) => t + 1);
        }
        void refreshProjectsAndSessions();
      },
    });
    return () => {
      disconnect();
      if (comfyRefreshTimerRef.current !== null) {
        window.clearTimeout(comfyRefreshTimerRef.current);
        comfyRefreshTimerRef.current = null;
      }
    };
  }, [isOpen, scheduleComfyRefresh, refreshProjectsAndSessions, loadSessionSnapshots, isDuplicateRealtimeEvent]);

  React.useEffect(() => {
    if (!isOpen) return;
    tabListRef.current
      ?.querySelector<HTMLElement>('[aria-selected="true"]')
      ?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [activeTab, isOpen]);

  const handleUnloadVram = React.useCallback(async () => {
    if (unloading) return;
    setUnloading(true);
    try {
      const res = await xcnApi.unloadVram(true);
      if (res.lifecycle) setLifecycle(res.lifecycle);
      showToast("已释放本地模型与 ComfyUI 显存");
    } catch (err) {
      showToast(err instanceof Error ? err.message : String(err), true);
    } finally {
      setUnloading(false);
    }
  }, [unloading]);

  const handleInsertToComposer = React.useCallback(
    (text: string, insertMode: "append" | "replace" = "append") => {
      const seq = insertSeqRef.current++;
      setPendingInsert({ seq, text, mode: insertMode });
      switchTab("compose");
      showToast("已插入到输入框");
    },
    [switchTab]
  );

  const handleConsumePendingInsert = React.useCallback((seq: number) => {
    setPendingInsert((prev) => (prev && prev.seq === seq ? null : prev));
  }, []);

  const handleBindSessionChange = React.useCallback((v: boolean) => {
    setBindSession(v);
    writeBoolPref("xcn_bind_session", v);
  }, []);

  const handleSeedChange = React.useCallback(
    (nextSeed: number) => {
      const clean = Number.isFinite(nextSeed) ? Math.max(0, Math.floor(nextSeed)) : 0;
      setSeed(clean);
      seedRef.current = clean;
      try {
        window.localStorage.setItem("xcn_seed", String(clean));
      } catch {
        // ignore
      }
      if (binding?.setState && canWriteHost()) {
        binding.setState({ seed: clean });
      }
    },
    [binding, canWriteHost]
  );

  const handleSeedControlChange = React.useCallback(
    (nextMode: SeedControlMode) => {
      const clean = normalizeSeedControlMode(nextMode);
      setSeedControl(clean);
      seedControlRef.current = clean;
      try {
        window.localStorage.setItem("xcn_seed_control", clean);
      } catch {
        // ignore
      }
      if (binding?.setState && canWriteHost()) {
        binding.setState({ control_after_generate: clean });
      }
    },
    [binding, canWriteHost]
  );

  const handleImportWorkflowFile = React.useCallback(async (file: File) => {
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as unknown;
      const inspected = inspectApiPrompt(parsed);
      if (!inspected.valid || !inspected.prompt) {
        showToast(inspected.error || "无效的工作流 JSON 文件", true);
        return;
      }
      if (activeProject && !promptMatchesProject(inspected.prompt, activeProject)) {
        showToast("导入的模板不属于当前工作流，已取消加载。", true);
        return;
      }
      userClearedWorkflowRef.current = false;
      setUseOverrideTemplate(true);
      setLoadedWorkflow({
        source: "file",
        label: file.name,
        prompt: inspected.prompt,
        nodeCount: inspected.nodeCount,
        xcnNodeIds: inspected.xcnNodeIds,
        echoNodeIds: inspected.echoNodeIds,
        loadedAt: Date.now(),
      });
      showToast(`已加载 API 工作流：${file.name}（${inspected.nodeCount} 节点）`);
    } catch (err) {
      showToast(`解析工作流失败：${err instanceof Error ? err.message : String(err)}`, true);
    }
  }, [activeProject]);

  const handleClearLoadedWorkflow = React.useCallback(() => {
    userClearedWorkflowRef.current = true;
    setUseOverrideTemplate(false);
    setLoadedWorkflow(null);
  }, []);

  const handleSelectCanvasTab = React.useCallback((tabId: string) => {
    setSelectedCanvasTabId(tabId);
    setUseOverrideTemplate(false);
  }, []);

  const handleUseLiveCanvas = React.useCallback(() => {
    setUseOverrideTemplate(false);
    canvasBridgeRef.current?.ping();
  }, []);

  const handlePingCanvasTabs = React.useCallback(() => {
    canvasBridgeRef.current?.ping();
  }, []);

  const handleSelectHistoryAsWorkflow = React.useCallback((entry: ComfyHistoryEntry) => {
    if (!entry.apiPrompt) {
      showToast("该历史记录不含可执行 API 图数据", true);
      return;
    }
    if (activeProject && !promptMatchesProject(entry.apiPrompt, activeProject)) {
      showToast("该历史模板不属于当前会话的工作流。", true);
      return;
    }
    userClearedWorkflowRef.current = false;
    setUseOverrideTemplate(true);
    setLoadedWorkflow({
      source: "history",
      label: `历史 #${entry.number || entry.promptId.slice(0, 8)}`,
      prompt: entry.apiPrompt,
      nodeCount: entry.nodeCount,
      xcnNodeIds: entry.xcnNodeIds,
      echoNodeIds: entry.echoNodeIds,
      loadedAt: Date.now(),
      historyPromptId: entry.promptId,
    });
    showToast(`已设为运行模板：历史 #${entry.number || entry.promptId.slice(0, 8)}`);
  }, [activeProject]);

  const handleRunWorkflow = React.useCallback(
    async (
      promptOverride?: ComfyApiPrompt,
      labelOverride?: string,
      runOpts?: { snapshotFix?: { snapshotId: number; unlockSeed: boolean; lockedSeed?: number } | null }
    ) => {
      if (comfySubmitting) return;
      const sid = activeSessionId;
      const seq = selectionSeq.current;
      const unchanged = () => seq === selectionSeq.current && sid === activeSessionIdRef.current;
      const runSeed = seedRef.current;
      const draft = runDraftRef.current;
      const snapshotFix = runOpts?.snapshotFix ?? null;
      if (!ownershipReady || !sid || !unchanged()) {
        showToast("请先选中并加载要运行的会话。", true);
        return;
      }
      setComfySubmitting(true);
      try {
        const session = (await xcnApi.getSession(sid, { create: false })).session;
        if (session.id !== sid || (session.project_id || "") !== (activeProject?.id || "")) {
          void refreshProjectsAndSessions();
          throw new Error("会话归属已变化，请重新选择会话。");
        }
        if (snapshotFix && (selectedSnapshotObject?.session_id !== sid ||
            selectedSnapshotObject.id !== snapshotFix.snapshotId || selectedSnapshotObject.status !== "completed")) {
          throw new Error("只能复现当前会话已完成的快照。");
        }
        const project = activeProject
          ? (await xcnApi.getProject(activeProject.id, { include_api_prompt: true })).project
          : null;
        if (project?.disconnected || project?.id !== activeProject?.id ||
            project?.workflow_key !== activeProject?.workflow_key) {
          void refreshProjectsAndSessions();
          throw new Error("工作流已失联或重新绑定，请在左侧栏确认归属后再运行。");
        }

        let targetPrompt = promptOverride ?? (useOverrideTemplate ? loadedWorkflow?.prompt : undefined);
        let runLabel = labelOverride ?? (targetPrompt ? loadedWorkflow?.label : undefined);
        let source: "canvas" | "cache" | "template" = "template";
        let extraWorkflow: Record<string, unknown> | undefined;
        if (targetPrompt && project && !promptMatchesProject(targetPrompt, project)) {
          throw new Error("模板与当前会话的工作流不一致，已阻止提交。");
        }
        if (!targetPrompt && activeCanvasTab) {
          const bridge = canvasBridgeRef.current;
          const exported = await bridge?.exportPromptFromTab(activeCanvasTab.tabId);
          if (exported?.ok && exported.tabId === activeCanvasTab.tabId &&
              (!project || (matchesProjectCanvas(exported, project) && promptMatchesProject(exported.apiPrompt, project)))) {
            targetPrompt = exported.apiPrompt;
            extraWorkflow = exported.workflow;
            runLabel = exported.workflowName;
            source = "canvas";
          } else {
            bridge?.ping();
            if (!project) throw new Error(exported && !exported.ok ? exported.error : "画布已切换，请重试。");
          }
        }
        if (!targetPrompt && project) {
          const inspected = inspectApiPrompt(project.cached_api_prompt);
          if (inspected.valid && inspected.prompt && promptMatchesProject(inspected.prompt, project)) {
            targetPrompt = inspected.prompt;
            runLabel = project.name + " · 缓存";
            source = "cache";
          }
        }
        if (!project && !targetPrompt) {
          targetPrompt = loadedWorkflow?.prompt;
          runLabel = loadedWorkflow?.label;
        }
        if (!targetPrompt) {
          switchTab("runtime");
          throw new Error(project
            ? "没有可验证的「" + (project.workflow_key || project.name) + "」执行图。请切回该画布并保持打开，或在 ComfyUI 成功运行一次后重试。"
            : "请打开目标画布或选择工作流模板。");
        }
        if (!unchanged()) throw new Error("提交期间已切换会话，本次运行已取消。");
        if (!snapshotFix && viewingSnapshotId !== null) {
          // Top-right "运行" always executes the live session; return to live view so user sees the replay & output directly.
          setViewingSnapshotId(null);
          setViewingSnapshotUnlockSeed(false);
        }
        const res = await submitComfyPrompt(targetPrompt, {
          clientId: COMFY_CLIENT_ID,
          sessionId: sid,
          project,
          session,
          draft,
          source,
          bindSession,
          seed: runSeed,
          syncUnwiredSeeds: true,
          snapshotFix,
          extraWorkflow,
        });
        const submitted = submittedSessions.current;
        submitted.set(res.prompt_id, sid);
        if (submitted.size > 256) submitted.delete(submitted.keys().next().value!);
        // Mirror ComfyUI native control_after_generate: execute ONCE on submit after using the displayed seed
        if (unchanged() && seedRef.current === runSeed && !(snapshotFix && !snapshotFix.unlockSeed)) {
          const nextSeed = computeNextSeedAfterRun(runSeed, seedControlRef.current);
          if (nextSeed !== runSeed) {
            handleSeedChange(nextSeed);
          }
        }
        const fixHint = snapshotFix
          ? snapshotFix.unlockSeed
            ? ` · 按快照 #${snapshotFix.snapshotId}（新种子 ${runSeed}）`
            : ` · 按快照 #${snapshotFix.snapshotId}`
          : ` · seed ${runSeed}`;
        showToast(
          `已提交运行${runLabel ? `（${runLabel}）` : ""}${fixHint} · #${res.number ?? res.prompt_id.slice(0, 8)}`
        );
        scheduleComfyRefresh(200);
      } catch (err) {
        showToast(err instanceof Error ? err.message : String(err), true);
      } finally {
        setComfySubmitting(false);
      }
    },
    [
      ownershipReady,
      activeSessionId,
      selectedSnapshotObject,
      refreshProjectsAndSessions,
      activeCanvasTab,
      useOverrideTemplate,
      activeProject,
      loadedWorkflow,
      comfySubmitting,
      bindSession,
      handleSeedChange,
      viewingSnapshotId,
      switchTab,
      scheduleComfyRefresh,
    ]
  );

  const canRunCurrentWorkflow = ownershipReady && (activeProject
    ? !activeProject.disconnected &&
      (Boolean(useOverrideTemplate && loadedWorkflow) ||
        usingLiveCanvas ||
        Boolean(activeProject.has_cached_api_prompt))
    : usingLiveCanvas || Boolean(loadedWorkflow));

  const runningPromptId = comfyQueue.running[0]?.promptId || comfyProgress?.promptId || "";
  const handleInterrupt = React.useCallback(async () => {
    try {
      await interruptComfyExecution(runningPromptId);
      showToast("已发送中断信号给 ComfyUI");
      scheduleComfyRefresh(250);
    } catch (err) {
      showToast(err instanceof Error ? err.message : String(err), true);
    }
  }, [runningPromptId, scheduleComfyRefresh]);

  const handleCancelPending = React.useCallback(
    async (promptId: string) => {
      try {
        await cancelComfyQueueItems([promptId]);
        showToast("已取消排队任务");
        scheduleComfyRefresh(150);
      } catch (err) {
        showToast(err instanceof Error ? err.message : String(err), true);
      }
    },
    [scheduleComfyRefresh]
  );

  const handleClearPending = React.useCallback(async () => {
    try {
      await cancelComfyQueueItems(comfyQueue.pending.map((item) => item.promptId));
      showToast("已清空当前会话的待执行任务");
      scheduleComfyRefresh(150);
    } catch (err) {
      showToast(err instanceof Error ? err.message : String(err), true);
    }
  }, [comfyQueue.pending, scheduleComfyRefresh]);

  const handleDeleteHistoryItem = React.useCallback(
    async (promptId: string) => {
      try {
        await deleteComfyHistoryItems([promptId]);
        setComfyHistory((prev) => prev.filter((item) => item.promptId !== promptId));
        showToast("已删除该历史记录");
      } catch (err) {
        showToast(err instanceof Error ? err.message : String(err), true);
      }
    },
    []
  );

  const handleEchoHistoryToSession = React.useCallback(
    async (entry: ComfyHistoryEntry, singleItem?: ComfyHistoryMediaItem) => {
      const items = singleItem ? [singleItem] : entry.mediaItems;
      if (!items.length) {
        showToast("该历史记录没有可回流的图片或视频", true);
        return;
      }
      const targetSid = activeSessionIdRef.current;
      if (!targetSid) {
        showToast("请先选择回流会话。", true);
        return;
      }
      try {
        await xcnApi.echoToSession(targetSid, {
          role_name: `历史回流 #${entry.number || entry.promptId.slice(0, 6)}`,
          prompt_id: entry.promptId,
          attachments: items.map((it) => ({
            filename: it.filename,
            subfolder: it.subfolder,
            type: it.type,
            name: it.filename,
            media_type: it.media_type,
            url: it.url,
          })),
        });
        setExternalSessionEvent((prev) => ({
          tick: (prev?.tick || 0) + 1,
          sessionId: targetSid,
          reason: "echo",
        }));
        showToast(`已将 ${items.length} 项产物作为 ECHO 角色回流到当前会话`);
        switchTab("compose");
      } catch (err) {
        showToast(err instanceof Error ? err.message : String(err), true);
      }
    },
    [switchTab]
  );

  const vramMeta = formatVramLabel(lifecycle);
  const promptsCount = Number(statusData?.db?.prompts ?? 0);
  const historyCount = Number(statusData?.db?.history ?? 0);
  const totalTags = Number(statusData?.tags?.total_tags ?? 0);
  const tagsBadge = totalTags > 1000 ? `${Math.round(totalTags / 1000)}k` : String(totalTags);
  const wildcardsCount = Number(statusData?.wildcards_count ?? 0);
  const assetsCount = promptsCount + wildcardsCount + totalTags;
  const assetsBadge =
    assetsCount >= 10000 ? `${Math.round(assetsCount / 1000)}k` : assetsCount.toLocaleString();

  const isComfyRunning =
    comfyQueue.running.length > 0 || queueRemaining > 0 || Boolean(comfyProgress?.nodeId);
  const progressPct =
    comfyProgress && comfyProgress.max && comfyProgress.max > 0
      ? Math.min(100, Math.max(0, Math.round(((comfyProgress.value || 0) / comfyProgress.max) * 100)))
      : null;

  return (
    <Tabs
      value={activeTab}
      onValueChange={(value) => switchTab(value as StudioRoute["primary"])}
      activationMode="manual"
      className="flex min-h-0 flex-1 flex-col overflow-hidden bg-background text-foreground"
    >
      {/* Unified Single-Row Compact Header (Brand + Tabs + Runtime/VRAM Controls) */}
      <header className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-border bg-card px-3 py-1.5">
        <div className="flex min-w-0 flex-1 items-center gap-2 overflow-hidden">
          <div className="flex shrink-0 items-center gap-1.5">
            <h1
              id="xcn-studio-title"
              className="text-xs font-semibold tracking-tight text-foreground"
              title="XCN Every Prompt · 工作流 · 会话编排 · 运行快照"
            >
              提示词工作台
            </h1>
            {binding ? (
              <Badge variant="secondary" className="h-5 gap-1 px-1.5 text-[10px]">
                <Link2 className="h-2.5 w-2.5" />
                {binding.nodeId !== undefined ? `#${binding.nodeId}` : "已绑定"}
              </Badge>
            ) : mode === "standalone" ? (
              <span
                title={wsConnected ? "独立 Web APP · ComfyUI 实时通道已连接" : "独立 Web APP · ComfyUI 离线"}
                className="inline-flex h-5 items-center gap-1 rounded-md border border-border bg-background px-1.5 text-[10px] text-muted-foreground"
              >
                <span
                  className={cn(
                    "h-1.5 w-1.5 rounded-full",
                    wsConnected ? "bg-success" : "bg-muted-foreground/60"
                  )}
                />
                Web APP
              </span>
            ) : (
              <Badge variant="secondary" className="h-5 px-1.5 text-[10px]">
                独立
              </Badge>
            )}
          </div>

          <span className="h-4 w-px shrink-0 bg-border" aria-hidden="true" />

          <div className="min-w-0 flex-1 overflow-x-auto xcn-no-scrollbar">
            <TabsList ref={tabListRef} aria-label="提示词工作台" className="h-7.5 w-max p-0.5">
              <TabsTrigger value="compose" className={TAB_TRIGGER_CLASS}>
                <MessageSquare className="size-3" aria-hidden="true" />
                会话编排
              </TabsTrigger>
              <TabsTrigger value="runtime" className={TAB_TRIGGER_CLASS}>
                <Activity className="size-3" aria-hidden="true" />
                运行历史
                {(isComfyRunning || comfyHistory.length > 0) && (
                  <Badge
                    variant={isComfyRunning ? "default" : "pill"}
                    className="px-1 py-0 text-[9.5px] tabular-nums"
                  >
                    {isComfyRunning ? `运行 ${Math.max(1, queueRemaining)}` : comfyHistory.length}
                  </Badge>
                )}
              </TabsTrigger>
              <TabsTrigger value="assets" className={TAB_TRIGGER_CLASS}>
                <BookOpen className="size-3" aria-hidden="true" />
                词库词典
                <Badge variant="pill" className="px-1 py-0 text-[9.5px]">
                  {assetsBadge}
                </Badge>
              </TabsTrigger>
              <TabsTrigger value="history" className={TAB_TRIGGER_CLASS}>
                <History className="size-3" aria-hidden="true" />
                历史存档
                <Badge variant="pill" className="px-1 py-0 text-[9.5px]">
                  {historyCount.toLocaleString()}
                </Badge>
              </TabsTrigger>
              <TabsTrigger value="extensions" className={TAB_TRIGGER_CLASS}>
                <Puzzle className="size-3" aria-hidden="true" />
                规则工具
              </TabsTrigger>
              <TabsTrigger value="roles" className={TAB_TRIGGER_CLASS}>
                <Cpu className="size-3" aria-hidden="true" />
                角色设置
              </TabsTrigger>
            </TabsList>
          </div>
        </div>

        <div className="flex shrink-0 flex-wrap items-center gap-1.5">
          {restartNotice && (
            <Badge
              variant="warning"
              title={restartNotice}
              className="h-6 gap-1 px-2 text-[10.5px]"
            >
              <RotateCw className="h-3 w-3" />
              请重启 ComfyUI
            </Badge>
          )}
          {/* Compact ComfyUI Run / Progress / Interrupt Controls */}
          {runtimeAvailable &&
            (mode === "standalone" ||
              isComfyRunning ||
              usingLiveCanvas ||
              loadedWorkflow ||
              Boolean(activeProject)) && (
            <div className="flex h-7 items-center gap-1 rounded-md border border-border bg-background px-1.5">
              {isComfyRunning ? (
                <span className="inline-flex items-center gap-1 text-[10.5px] font-medium text-primary tabular-nums">
                  <Loader2 className="h-3 w-3 motion-safe:animate-spin" />
                  <span>
                    {progressPct !== null
                      ? `${comfyProgress?.value}/${comfyProgress?.max}`
                      : comfyProgress?.nodeId
                      ? `#${comfyProgress.nodeId}`
                      : `队列 ${Math.max(1, queueRemaining)}`}
                  </span>
                </span>
              ) : useOverrideTemplate && loadedWorkflow ? (
                <button
                  type="button"
                  onClick={() => switchTab("runtime")}
                  title={`当前使用手动模板：${loadedWorkflow.label}`}
                  className="max-w-[130px] truncate px-0.5 text-[10.5px] text-muted-foreground hover:text-foreground"
                >
                  {loadedWorkflow.label}
                </button>
              ) : usingLiveCanvas && activeCanvasTab ? (
                <button
                  type="button"
                  onClick={() => switchTab("runtime")}
                  title={`已实时关联 ComfyUI 画布：${activeCanvasTab.workflowName}（${activeCanvasTab.nodeCount} 节点）`}
                  className="inline-flex max-w-[130px] items-center gap-1 truncate px-0.5 text-[10.5px] text-foreground/90 hover:text-primary"
                >
                  <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-success" aria-hidden="true" />
                  <span className="truncate">{activeCanvasTab.workflowName}</span>
                </button>
              ) : usingCachedProjectWorkflow && activeProject ? (
                <button
                  type="button"
                  onClick={() => switchTab("runtime")}
                  title={`画布当前未打开「${activeProject.name}」，点击运行将执行已缓存的「${activeProject.name}」工作流`}
                  className="inline-flex max-w-[130px] items-center gap-1 truncate px-0.5 text-[10.5px] text-foreground/85 hover:text-primary"
                >
                  <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-info" aria-hidden="true" />
                  <span className="truncate">{activeProject.name}</span>
                </button>
              ) : activeProject ? (
                <button
                  type="button"
                  onClick={() => switchTab("runtime")}
                  title={
                    activeProject.disconnected
                      ? `工作流「${activeProject.name}」文件已失联，请先重绑`
                      : `工作流「${activeProject.name}」尚未同步，请先在 ComfyUI 中打开一次「${activeProject.workflow_key || activeProject.name}」`
                  }
                  className="inline-flex max-w-[130px] items-center gap-1 truncate px-0.5 text-[10.5px] text-muted-foreground hover:text-foreground"
                >
                  <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-warning" aria-hidden="true" />
                  <span className="truncate">{activeProject.name}</span>
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => switchTab("runtime")}
                  title={loadedWorkflow ? `当前运行模板：${loadedWorkflow.label}` : "检测 ComfyUI 激活标签页或选择历史模板"}
                  className="max-w-[110px] truncate px-0.5 text-[10.5px] text-muted-foreground hover:text-foreground"
                >
                  {loadedWorkflow ? loadedWorkflow.label : "选择工作流"}
                </button>
              )}

              <Button
                size="xs"
                variant="default"
                disabled={comfySubmitting || !canRunCurrentWorkflow}
                onClick={() => void handleRunWorkflow()}
                title={
                  activeProject?.disconnected
                    ? `工作流「${activeProject.name}」文件已失联，请先重绑`
                    : useOverrideTemplate && loadedWorkflow
                    ? `按当前会话重放并运行模板：${loadedWorkflow.label}（seed ${seed}）`
                    : usingLiveCanvas && activeCanvasTab
                    ? `按当前会话重放并运行：${activeCanvasTab.workflowName}（seed ${seed}）`
                    : usingCachedProjectWorkflow && activeProject
                    ? `按当前会话重放并运行已缓存的工作流：${activeProject.name}（seed ${seed}）`
                    : activeProject
                    ? `请在 ComfyUI 中打开「${activeProject.workflow_key || activeProject.name}」并保持打开或成功运行一次`
                    : loadedWorkflow
                    ? `按当前会话重放并运行：${loadedWorkflow.label}（seed ${seed}）`
                    : "请保持 ComfyUI 画布打开，或在「运行历史」中选择模板"
                }
                className="h-5.5 px-1.5 text-[10.5px]"
              >
                {comfySubmitting ? (
                  <Loader2 className="h-2.5 w-2.5 motion-safe:animate-spin" />
                ) : (
                  <Play className="h-2.5 w-2.5" />
                )}
                运行
              </Button>

              {runningPromptId && (
                <Button
                  size="xs"
                  variant="destructive"
                  onClick={() => void handleInterrupt()}
                  title="中断当前 ComfyUI 执行"
                  className="h-5.5 px-1.5 text-[10.5px]"
                >
                  <Square className="h-2.5 w-2.5" />
                  中断
                </Button>
              )}
            </div>
          )}

          <div
            data-state={lifecycle?.state || "idle"}
            title={vramMeta.title}
            className="inline-flex items-center gap-1 px-1 text-[11px] text-muted-foreground tabular-nums"
          >
            <span
              className={cn(
                "h-1.5 w-1.5 shrink-0 rounded-full",
                vramMeta.tone === "running"
                  ? "bg-warning"
                  : vramMeta.tone === "hot"
                  ? "bg-info"
                  : vramMeta.tone === "warm"
                  ? "bg-primary"
                  : "bg-success"
              )}
              aria-hidden="true"
            />
            <span>{vramMeta.text}</span>
          </div>

          <Button
            size="xs"
            variant="outline"
            disabled={unloading}
            onClick={() => void handleUnloadVram()}
            title="释放本插件与 ComfyUI 占用的显存"
            className="h-7 px-2 text-[11px]"
          >
            <Eraser className="h-3 w-3 text-muted-foreground" />
            {unloading ? "释放中..." : "释放显存"}
          </Button>

          {mode === "dialog" && (
            <Button
              size="xs"
              variant="outline"
              asChild
              title="在新标签页打开独立 Web APP 面板 (/xcn)"
              className="h-7 px-2 text-[11px]"
            >
              <a
                href={(() => {
                  const qs = new URLSearchParams();
                  if (activeSessionId && activeSessionId !== "default") {
                    qs.set("session", activeSessionId);
                  }
                  if (XCN_TAB_ID) qs.set("sourceTab", XCN_TAB_ID);
                  if (binding?.nodeId !== undefined && binding?.nodeId !== null) {
                    qs.set("node", String(binding.nodeId));
                  }
                  const query = qs.toString();
                  return query ? `/xcn?${query}` : "/xcn";
                })()}
                target="_blank"
                rel="noopener noreferrer"
              >
                <ExternalLink className="h-3 w-3 text-muted-foreground" />
                Web APP
              </a>
            </Button>
          )}

          <div
            role="group"
            aria-label="左右栏展开与收起"
            className="inline-flex h-7 items-center gap-0.5 rounded-md border border-border bg-background/70 p-0.5"
          >
            <button
              type="button"
              onClick={handleToggleSidebar}
              aria-pressed={sidebarOpen}
              title={sidebarOpen ? "收起左侧工作流栏" : "展开左侧工作流栏"}
              aria-label={sidebarOpen ? "收起左侧工作流栏" : "展开左侧工作流栏"}
              className={cn(
                "flex h-5.5 w-6 items-center justify-center rounded-[4px] transition-colors",
                sidebarOpen
                  ? "bg-accent text-foreground"
                  : "text-muted-foreground hover:bg-accent/50 hover:text-foreground"
              )}
            >
              <PanelLeft className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => {
                if (activeTab !== "compose") {
                  switchTab("compose");
                  if (!outputPaneOpen) handleToggleOutputPane();
                  return;
                }
                handleToggleOutputPane();
              }}
              aria-pressed={outputPaneOpen}
              title={outputPaneOpen ? "收起右侧输出栏" : "展开右侧输出栏"}
              aria-label={outputPaneOpen ? "收起右侧输出栏" : "展开右侧输出栏"}
              className={cn(
                "flex h-5.5 w-6 items-center justify-center rounded-[4px] transition-colors",
                outputPaneOpen
                  ? "bg-accent text-foreground"
                  : "text-muted-foreground hover:bg-accent/50 hover:text-foreground"
              )}
            >
              <PanelRight className="h-3.5 w-3.5" />
            </button>
          </div>

          {mode === "dialog" && onRequestClose && (
            <Button
              size="icon"
              variant="ghost"
              onClick={onRequestClose}
              aria-label="关闭工作台"
              title="关闭工作台"
              className="h-7 w-7"
            >
              <X className="h-3.5 w-3.5" />
            </Button>
          )}
        </div>
      </header>

      <div className="flex min-h-0 flex-1 overflow-hidden">
        <ResizablePanelGroup
          id="xcn-workspace-shell-v1"
          orientation="horizontal"
          defaultLayout={shellLayout.defaultLayout}
          onLayoutChanged={shellLayout.onLayoutChanged}
          className="min-h-0 flex-1"
        >
          {sidebarOpen && (
            <>
              <ResizablePanel
                id="workspace-sidebar"
                defaultSize="22%"
                minSize="200px"
                maxSize="40%"
                className="min-h-0 min-w-0 overflow-hidden"
              >
                <ProjectSidebar
                  projects={projects}
                  sessions={allSessions}
                  activeProjectId={activeProject?.id || activeProjectId}
                  activeSessionId={activeSessionId}
                  activeSnapshotRef={viewingSnapshotId}
                  activeSnapshotUnlockSeed={viewingSnapshotUnlockSeed}
                  snapshotsBySession={snapshotsBySession}
                  liveCanvasTabs={canvasTabs}
                  portalContainer={portalContainer}
                  loading={projectsLoading}
                  onSelectSession={(sess, proj) => {
                    if (proj) setActiveProjectId(proj.id);
                    else if (sess.project_id) setActiveProjectId(sess.project_id);
                    handleActiveSessionChange(sess.id);
                    setViewingSnapshotId(null);
                    setViewingSnapshotUnlockSeed(false);
                    switchTab("compose");
                  }}
                  onSelectSnapshot={(sess, snapRef, proj) => {
                    if (proj) setActiveProjectId(proj.id);
                    else if (sess.project_id) setActiveProjectId(sess.project_id);
                    const sameSession = sess.id === activeSessionId;
                    handleActiveSessionChange(sess.id);
                    setViewingSnapshotId(snapRef);
                    if (snapRef === null || !sameSession || snapRef !== viewingSnapshotId) {
                      setViewingSnapshotUnlockSeed(false);
                    }
                    if (snapRef !== null) {
                      void loadSessionSnapshots(sess.id);
                    }
                    switchTab("compose");
                  }}
                  onLoadSessionSnapshots={loadSessionSnapshots}
                  onToggleSnapshotPin={handleToggleSnapshotPin}
                  onDeleteSnapshot={handleDeleteSnapshot}
                  onPruneUnpinnedSnapshots={handlePruneUnpinnedSnapshots}
                  onSelectProject={(proj) => {
                    setActiveProjectId(proj.id);
                    const projSessions = allSessions.filter((s) => s.project_id === proj.id && !s.archived);
                    if (projSessions.length > 0 && !projSessions.some((s) => s.id === activeSessionId)) {
                      handleActiveSessionChange(projSessions[0].id);
                    } else if (projSessions.length === 0) {
                      handleActiveSessionChange("");
                    }
                  }}
                  onRefreshAll={refreshProjectsAndSessions}
                  onSessionCreated={(sess, proj) => {
                    setActiveProjectId(proj.id);
                    handleActiveSessionChange(sess.id);
                    switchTab("compose");
                  }}
                  onSessionDeleted={(deletedSid, nextSid) => {
                    if (deletedSid === activeSessionId) {
                      handleActiveSessionChange(nextSid);
                    }
                  }}
                />
              </ResizablePanel>
              <ResizableHandle />
            </>
          )}

          <ResizablePanel
            id="workspace-main"
            defaultSize={sidebarOpen ? "78%" : "100%"}
            minSize="50%"
            className="flex min-h-0 min-w-0 flex-col overflow-hidden"
          >
            <TabsContent
              value="compose"
              forceMount
              hidden={activeTab !== "compose"}
              className={cn(
                "mt-0 min-h-0 flex-1 flex-col overflow-hidden p-3",
                activeTab === "compose" && "flex"
              )}
            >
              <ComposeTab
                active={isOpen && activeTab === "compose"}
                portalContainer={portalContainer}
                binding={binding}
                runDraftRef={runDraftRef}
                openTick={openSeq}
                config={config}
                skills={skills}
                llmModels={llmModels}
                taggerModels={taggerModels}
                processors={processors}
                tagCount={totalTags}
                pendingInsert={pendingInsert}
                onConsumePendingInsert={handleConsumePendingInsert}
                onSwitchTab={switchTab}
                onLifecycleUpdate={setLifecycle}
                onMetaChanged={() => void refreshMeta()}
                externalSessionEvent={externalSessionEvent}
                initialSessionId={initialSessionId}
                selectedSessionId={activeSessionId}
                activeProject={activeProject}
                selectedSnapshot={selectedSnapshotObject}
                latestSnapshot={latestSessionSnapshot}
                snapshotUnlockSeed={viewingSnapshotUnlockSeed}
                snapshotActionBusy={snapshotActionBusy}
                canRunSelectedSnapshot={canRunCurrentWorkflow && selectedSnapshotObject?.status === "completed"}
                runSnapshotBusy={comfySubmitting}
                seed={seed}
                seedControl={seedControl}
                outputPaneOpen={outputPaneOpen}
                onSeedChange={handleSeedChange}
                onSeedControlChange={handleSeedControlChange}
                onRunSelectedSnapshot={
                  selectedSnapshotObject
                    ? () =>
                        handleRunWorkflow(undefined, undefined, {
                          snapshotFix: {
                            snapshotId: selectedSnapshotObject.id,
                            unlockSeed: viewingSnapshotUnlockSeed,
                            lockedSeed: selectedSnapshotObject.seed,
                          },
                        })
                    : undefined
                }
                onToggleSnapshotUnlockSeed={(nextUnlock) => {
                  setViewingSnapshotUnlockSeed(Boolean(nextUnlock));
                }}
                onExitSnapshotFix={() => {
                  setViewingSnapshotId(null);
                  setViewingSnapshotUnlockSeed(false);
                }}
                onToggleSelectedSnapshotPin={
                  selectedSnapshotObject
                    ? () => handleToggleSnapshotPin(selectedSnapshotObject)
                    : undefined
                }
                onApplySelectedSnapshot={
                  selectedSnapshotObject?.status === "completed"
                    ? () => handleApplySnapshotToSession(selectedSnapshotObject)
                    : undefined
                }
                onForkSelectedSnapshot={
                  selectedSnapshotObject
                    ? () => handleForkFromSnapshot(selectedSnapshotObject)
                    : undefined
                }
                onDeleteSelectedSnapshot={
                  selectedSnapshotObject
                    ? () => handleDeleteSnapshot(selectedSnapshotObject)
                    : undefined
                }
                onPinSelectedSnapshotEcho={
                  selectedSnapshotObject
                    ? (mediaIdx) => handlePinSnapshotEcho(selectedSnapshotObject, mediaIdx)
                    : undefined
                }
                onPinLatestSnapshotEcho={
                  latestSessionSnapshot
                    ? (mediaIdx) => handlePinSnapshotEcho(latestSessionSnapshot, mediaIdx)
                    : undefined
                }
                onActiveSessionChange={handleActiveSessionChange}
                onSessionsChanged={() => void refreshProjectsAndSessions()}
                onSelectExternalSession={(sess) => {
                  if (sess.project_id) setActiveProjectId(sess.project_id);
                  handleActiveSessionChange(sess.id);
                }}
              />
            </TabsContent>

        <TabsContent value="runtime" forceMount hidden={activeTab !== "runtime"} className={SCROLL_PANEL_CLASS}>
          <ComfyRuntimeTab
            active={isOpen && activeTab === "runtime"}
            portalContainer={portalContainer}
            activeSessionId={activeSessionId}
            activeProject={activeProject}
            wsConnected={wsConnected}
            runtimeAvailable={runtimeAvailable}
            queue={comfyQueue}
            queueRemaining={queueRemaining}
            progress={comfyProgress}
            canvasTabs={canvasTabs}
            activeCanvasTab={activeCanvasTab}
            sourceTabId={sourceTabId}
            usingLiveCanvas={usingLiveCanvas}
            usingCachedProjectWorkflow={usingCachedProjectWorkflow}
            useOverrideTemplate={useOverrideTemplate}
            canRunWorkflow={canRunCurrentWorkflow}
            loadedWorkflow={loadedWorkflow}
            history={comfyHistory}
            loading={comfyLoading}
            submitting={comfySubmitting}
            bindSession={Boolean(activeProject) || bindSession}
            seed={seed}
            seedControl={seedControl}
            onBindSessionChange={handleBindSessionChange}
            onSeedChange={handleSeedChange}
            onSeedControlChange={handleSeedControlChange}
            onSelectCanvasTab={handleSelectCanvasTab}
            onUseLiveCanvas={handleUseLiveCanvas}
            onPingCanvasTabs={handlePingCanvasTabs}
            onImportWorkflowFile={handleImportWorkflowFile}
            onClearLoadedWorkflow={handleClearLoadedWorkflow}
            onRunWorkflow={handleRunWorkflow}
            onInterrupt={handleInterrupt}
            onCancelPending={handleCancelPending}
            onClearPending={handleClearPending}
            onRefreshAll={() => refreshComfyRuntime(false)}
            onSelectHistoryAsWorkflow={handleSelectHistoryAsWorkflow}
            onEchoHistoryToSession={handleEchoHistoryToSession}
            onDeleteHistoryItem={handleDeleteHistoryItem}
          />
        </TabsContent>

        <TabsContent value="assets" forceMount hidden={activeTab !== "assets"} className={SCROLL_PANEL_CLASS}>
          <AssetsTab
            active={isOpen && activeTab === "assets"}
            subTab={route.primary === "assets" ? route.assetSub : "presets"}
            onSubTabChange={(assetSub) => setRoute({ primary: "assets", assetSub })}
            portalContainer={portalContainer}
            config={config}
            counts={{ prompts: promptsCount, wildcards: wildcardsCount, tagsLabel: tagsBadge }}
            onConfigSaved={refreshMeta}
            onInsertToComposer={handleInsertToComposer}
            onImportComplete={() => void refreshMeta()}
          />
        </TabsContent>

        <TabsContent value="history" forceMount hidden={activeTab !== "history"} className={SCROLL_PANEL_CLASS}>
          <HistoryTab
            active={isOpen && activeTab === "history"}
            portalContainer={portalContainer}
            onInsertToComposer={handleInsertToComposer}
          />
        </TabsContent>

        <TabsContent
          value="extensions"
          forceMount
          hidden={activeTab !== "extensions"}
          className={SCROLL_PANEL_CLASS}
        >
          <ExtensionsTab
            active={isOpen && activeTab === "extensions"}
            subTab={route.primary === "extensions" ? route.extSub : "rules"}
            onSubTabChange={(extSub) => setRoute({ primary: "extensions", extSub })}
            portalContainer={portalContainer}
            config={config}
            onConfigSaved={refreshMeta}
          />
        </TabsContent>

        <TabsContent
          value="roles"
          forceMount
          hidden={activeTab !== "roles"}
          className={cn(
            "mt-0 min-h-0 flex-1 flex-col overflow-hidden",
            activeTab === "roles" && "flex"
          )}
        >
          <RolesSettingsTab
            active={isOpen && activeTab === "roles"}
            portalContainer={portalContainer}
            config={config}
            onConfigSaved={refreshMeta}
            onLifecycleUpdate={setLifecycle}
            onPluginRestartRequired={({ message, afterCommit }) => {
              setRestartNotice(
                message || `插件已更新至 ${afterCommit || "最新版本"}，请重启 ComfyUI 启动新版本插件。`
              );
            }}
            hideSkillsSubTab={true}
          />
        </TabsContent>
          </ResizablePanel>
        </ResizablePanelGroup>
      </div>
    </Tabs>
  );
};
