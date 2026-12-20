import * as React from "react";
import {
  Clock,
  Copy,
  Dices,
  Download,
  ExternalLink,
  History,
  Loader2,
  Lock,
  Pin,
  Plus,
  SlidersHorizontal,
  Trash2,
  Unlock,
  Upload,
} from "lucide-react";
import {
  XCN_TAB_ID,
  showToast,
  xcnApi,
  type AssembledOutput,
  type AttachmentMeta,
  type ChatMessage,
  type ChatSession,
  type ChatTurn,
  type FinalOutputSnapshotEntry,
  type InputBinding,
  type LlmModelInfo,
  type OutputSpec,
  type ProcessorSpecInfo,
  type ResolvedOutput,
  type RunSnapshotItem,
  type SessionSnapshotPayload,
  type SkillItem,
  type SnapshotMode,
  type TaggerModelInfo,
  type WorkflowProject,
  type XcnConfig,
} from "@/lib/api";
import {
  applyHighlightSnippetToOutputs,
  collectExcerptReferencedMessageIds,
  createImageOutput,
  createOutputFromMessage,
  createSnippetAssemblyItem,
  createStringOutput,
  exportImageToOutputs,
  resolveSessionOutputs,
  resolveTargetStringOutput,
  toggleMessageInStringOutput,
} from "@/lib/assembly";
import { buildMsgToken } from "@/lib/jinja-tokens";
import { resolveProcessorMeta, type ProcessorItem } from "@/lib/processor-catalog";
import {
  applyStreamEventToMessages,
  createStreamStopController,
  formatStreamCompletionStatus,
  type StreamStopController,
} from "@/lib/stream-chat";
import { cn, getSharedPortalRoot } from "@/lib/utils";
import {
  buildLiveSessionDisplayMessages,
  buildSnapshotDisplayMessages,
  findLatestRunSnapshot,
  resolveLiveOutputsWithSnapshot,
  type LiveTrialOverlay,
} from "@/lib/snapshot-messages";
import { AssistantRuntimeProvider, useXcnAssistantRuntime } from "@/runtime/useXcnAssistantRuntime";
import { ChatTimeline, type HighlightSnippetPayload, type RetryMessageOptions } from "@/components/composer/ChatTimeline";
import { PromptComposer, type StudioTabId } from "@/components/composer/PromptComposer";
import { OutputPatchbay } from "@/components/assembly/OutputPatchbay";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Switch } from "@/components/ui/switch";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  openStudio,
  type CanvasPortInfo,
  type ComposerStateData,
  type NodeBinding,
  type NodeStateSnapshot,
  type SyncOutputPortsOptions,
} from "@/components/studio/StudioDialog";
import { XCN_CONFIG_SAVED_EVENT, type ConfigSavedEvent } from "@/components/studio/SkillsSubTab";

export interface NodeExecutedPayload {
  assembled?: AssembledOutput[];
  xcn_session_id?: string[];
  turn_added?: ChatTurn[];
  replayed_seqs?: number[][];
  fallback_seqs?: number[][];
  model_used?: string[];
  [key: string]: unknown;
}

export interface CanvasWorkflowMeta {
  isPersisted: boolean;
  isTemporary: boolean;
  workflowKey: string;
  workflowName: string;
  tabKey: string;
}

export interface NodeWorkbenchActions {
  syncFromWidgets: () => void;
  refreshAssembly: () => Promise<void>;
  reloadSession: (sessionId?: string | null) => Promise<void>;
  restoreEmbeddedSnapshot: (snapshot: SessionSnapshotPayload) => Promise<void>;
  resolveCanvasWorkspace?: () => Promise<void>;
  handleExecuted: (output: NodeExecutedPayload) => void;
}

export interface NodeBridge {
  nodeId?: number | string;
  nodeTitle?: string;
  getSnapshot: () => NodeStateSnapshot;
  setSnapshot: (patch: Partial<NodeStateSnapshot>) => void;
  getCanvasPorts?: () => CanvasPortInfo[];
  syncOutputPorts?: (outputs: OutputSpec[], opts?: SyncOutputPortsOptions) => CanvasPortInfo[];
  setCachedSessionSnapshot?: (snap: SessionSnapshotPayload | null) => void;
  trackRestorePromise?: (promise: Promise<void>) => void;
  getWiredImageFilename: () => string | null;
  getWorkflowMeta?: () => CanvasWorkflowMeta;
  getBinding: () => NodeBinding;
  subscribeState: (listener: () => void) => () => void;
  registerActions: (actions: NodeWorkbenchActions) => () => void;
}

export interface NodeWorkbenchProps {
  bridge: NodeBridge;
}

function readAssembledPrompt(a?: AssembledOutput | null): string {
  if (!a) return "";
  if (typeof a.prompt === "string") return a.prompt;
  if (typeof a.final_prompt === "string") return a.final_prompt;
  return "";
}

function readAssembledNegative(a?: AssembledOutput | null): string {
  if (!a) return "";
  if (typeof a.negative === "string") return a.negative;
  if (typeof a.negative_prompt === "string") return a.negative_prompt;
  return "";
}

function readAssembledRaw(a?: AssembledOutput | null): string {
  if (!a) return "";
  if (typeof a.raw_prompt === "string") return a.raw_prompt;
  if (typeof a.core_text === "string") return a.core_text;
  return "";
}

function buildCachedOutputEntries(a?: AssembledOutput | null): FinalOutputSnapshotEntry[] | undefined {
  if (!a || !Array.isArray(a.outputs) || a.outputs.length === 0) return undefined;
  return a.outputs.map((o) =>
    o.kind === "image"
      ? { id: o.id, name: o.name, kind: "image" as const, unbound_final_only: true }
      : { id: o.id, name: o.name, kind: "string" as const, value: String(o.value || "") }
  );
}

const DEFAULT_SESSION: ChatSession = {
  id: "default",
  title: "默认会话",
  join_mode: "newline",
  append_latest: false,
  assembly_items: [],
  outputs: [{ id: "out_prompt", name: "prompt", kind: "string", items: [] }],
  created_at: 0,
  updated_at: 0,
};

export const NodeWorkbench: React.FC<NodeWorkbenchProps> = ({ bridge }) => {
  const [snap, setSnap] = React.useState<NodeStateSnapshot>(() => bridge.getSnapshot());
  const [wiredImageName, setWiredImageName] = React.useState<string | null>(() =>
    bridge.getWiredImageFilename()
  );
  const [canvasPorts, setCanvasPorts] = React.useState<CanvasPortInfo[]>(() =>
    bridge.getCanvasPorts?.() || []
  );
  const [portalContainer, setPortalContainer] = React.useState<HTMLElement | undefined>(() =>
    getSharedPortalRoot()
  );

  const [cachedConfig, setCachedConfig] = React.useState<XcnConfig | null>(null);
  const [skills, setSkills] = React.useState<SkillItem[]>([]);
  const [llmModels, setLlmModels] = React.useState<LlmModelInfo[]>([]);
  const [taggerModels, setTaggerModels] = React.useState<TaggerModelInfo[]>([]);
  const [processors, setProcessors] = React.useState<ProcessorSpecInfo[]>([]);
  const profiles = cachedConfig?.llm?.profiles;
  const taggerRoles = cachedConfig?.tagger?.roles;
  const allowUnmanagedLocalModels = cachedConfig?.roles?.allow_unmanaged_local_models;
  const disabledFnIds = cachedConfig?.roles?.disabled_fn_ids;
  const catalogSources = React.useMemo(
    () => ({ profiles, llmModels, taggerModels, taggerRoles, processors, allowUnmanagedLocalModels, disabledFnIds }),
    [profiles, llmModels, taggerModels, taggerRoles, processors, allowUnmanagedLocalModels, disabledFnIds]
  );

  const [activeProject, setActiveProject] = React.useState<WorkflowProject | null>(null);
  const activeProjectIdRef = React.useRef<string>("");
  const [sessionsList, setSessionsList] = React.useState<ChatSession[]>([]);
  const [activeSession, setActiveSession] = React.useState<ChatSession>(DEFAULT_SESSION);
  const [activeMessages, setActiveMessages] = React.useState<ChatMessage[]>([]);
  const [activeTurns, setActiveTurns] = React.useState<ChatTurn[]>([]);
  const [sessionImages, setSessionImages] = React.useState<AttachmentMeta[]>([]);
  const [assembled, setAssembled] = React.useState<AssembledOutput | null>(null);
  const [activeOutputId, setActiveOutputId] = React.useState<string>("out_prompt");
  const [highlightedMessageId, setHighlightedMessageId] = React.useState<number | null>(null);
  const [secondaryEngines, setSecondaryEngines] = React.useState<string[]>([]);
  const [primaryDismissed, setPrimaryDismissed] = React.useState<boolean>(false);
  const [outputUndoStack, setOutputUndoStack] = React.useState<OutputSpec[][]>([]);

  const [isRunning, setIsRunning] = React.useState(false);
  const [statusMsg, setStatusMsg] = React.useState("已锁定 · 直接输出当前结果");
  const [statusTone, setStatusTone] = React.useState<"" | "ok" | "error">("");
  const handoffImportInputRef = React.useRef<HTMLInputElement | null>(null);
  const restoredHashRef = React.useRef<string>("");
  const snapshotReqSeqRef = React.useRef<number>(0);
  const sessionReqSeqRef = React.useRef<number>(0);
  const sessionGenRef = React.useRef<number>(0);
  const sendingLockRef = React.useRef<boolean>(false);
  const undoingOutputsRef = React.useRef<boolean>(false);
  const activeStreamStopRef = React.useRef<StreamStopController | null>(null);
  const nextTempIdRef = React.useRef<number>(0);
  const deletingPortCountRef = React.useRef<number>(0);
  const deferredReloadRef = React.useRef<string | null>(null);
  const deletedSessionIdsRef = React.useRef<Set<string>>(new Set());
  const deletingSessionRef = React.useRef<boolean>(false);
  const [deleteSessionOpen, setDeleteSessionOpen] = React.useState(false);
  const [deletingSession, setDeletingSession] = React.useState(false);
  const [nodeRunSnapshots, setNodeRunSnapshots] = React.useState<RunSnapshotItem[]>([]);
  const [liveTrialOverlay, setLiveTrialOverlay] = React.useState<LiveTrialOverlay | null>(null);
  const displayMessagesRef = React.useRef<ChatMessage[]>([]);
  const nodeSnapshotLoadSeqRef = React.useRef<number>(0);
  const [snapshotPickerOpen, setSnapshotPickerOpen] = React.useState(false);
  const [snapshotFixBusy, setSnapshotFixBusy] = React.useState(false);

  React.useEffect(() => {
    return () => {
      activeStreamStopRef.current?.stop();
      activeStreamStopRef.current?.cleanup();
    };
  }, []);

  const handleStopGeneration = React.useCallback(() => {
    activeStreamStopRef.current?.stop();
    setStatus("正在停止生成...");
  }, []);

  const activeSessionIdRef = React.useRef<string>(
    String(snap.composer_state?.session_id ?? "default")
  );
  activeSessionIdRef.current = String(
    snap.composer_state?.session_id ?? activeSession.id ?? "default"
  );

  const snapRef = React.useRef(snap);
  snapRef.current = snap;

  const refreshCachedSessionSnapshot = React.useCallback(
    async (sid: string) => {
      if (!sid) return;
      const reqSeq = ++snapshotReqSeqRef.current;
      try {
        const res = await xcnApi.getSessionSnapshot(sid);
        if (
          reqSeq === snapshotReqSeqRef.current &&
          res.snapshot &&
          activeSessionIdRef.current === sid
        ) {
          bridge.setCachedSessionSnapshot?.(res.snapshot);
        }
      } catch {
        // ignore offline errors
      }
    },
    [bridge]
  );

  React.useEffect(() => {
    setPortalContainer(getSharedPortalRoot());
  }, []);

  const setStatus = React.useCallback((text: string, tone: "" | "ok" | "error" = "") => {
    setStatusMsg(text);
    setStatusTone(tone);
  }, []);

  const persistSnapshot = React.useCallback(
    (nextAssembled: AssembledOutput | null | undefined, sessionId?: string) => {
      if (!nextAssembled) return;
      const cur = bridge.getSnapshot().composer_state || {};
      // Never inject session_id into a pure final_only snapshot node
      if (
        cur.snapshot_mode === "final_only" &&
        !String(cur.session_id || "").trim() &&
        cur.final_snapshot
      ) {
        return;
      }
      const liveSid = String(cur.session_id || activeSessionIdRef.current || "default");
      if (sessionId && sessionId !== liveSid) return;
      const sid = sessionId || liveSid;
      const outEntries = buildCachedOutputEntries(nextAssembled);
      const hasNonEmptyOutput =
        nextAssembled.mode !== "empty" ||
        Boolean(outEntries && outEntries.length > 1) ||
        Boolean(outEntries?.some((o) => o.kind === "string" && o.value));
      const nextSnap = !hasNonEmptyOutput
        ? null
        : {
            session_id: sid,
            prompt: readAssembledPrompt(nextAssembled),
            negative: readAssembledNegative(nextAssembled),
            raw_prompt: readAssembledRaw(nextAssembled),
            ...(outEntries ? { outputs: outEntries } : {}),
          };
      const prevSnap = cur.cached_output_snapshot || null;
      if (JSON.stringify(prevSnap) !== JSON.stringify(nextSnap)) {
        bridge.setSnapshot({
          composer_state: {
            ...cur,
            session_id: sid,
            cached_output_snapshot: nextSnap,
          },
        });
      }
    },
    [bridge]
  );

  const syncCanvasOutputPorts = React.useCallback(
    (outputs: OutputSpec[], opts: SyncOutputPortsOptions = { preserveWiredExtras: true }) => {
      if (!outputs.length) return;
      const nextPorts = bridge.syncOutputPorts?.(outputs, opts);
      if (nextPorts) setCanvasPorts(nextPorts);
    },
    [bridge]
  );

  const updateOutputPreview = React.useCallback(
    (nextAssembled: AssembledOutput | null | undefined, sessionId?: string) => {
      if (!nextAssembled) return;
      const current = bridge.getSnapshot().composer_state;
      const originSid = nextAssembled.session?.id || sessionId;
      if (originSid && originSid !== current.session_id) return;
      if (nextAssembled.session?.project_id && nextAssembled.session.project_id !== current.project_id) return;
      setAssembled(nextAssembled);
      if (nextAssembled.session) {
        setActiveSession(nextAssembled.session);
        const effOutputs = resolveSessionOutputs(nextAssembled.session, activeTurns, activeMessages);
        syncCanvasOutputPorts(effOutputs, { preserveWiredExtras: true });
      }
      persistSnapshot(nextAssembled, sessionId);
    },
    [bridge, activeTurns, activeMessages, persistSnapshot, syncCanvasOutputPorts]
  );

  const reportFocus = React.useCallback(
    (sid: string, snapMode?: SnapshotMode) => {
      if (!sid) return;
      const binding = bridge.getBinding();
      void xcnApi
        .reportSessionFocus(sid, {
          node_id: binding.nodeId != null ? String(binding.nodeId) : "",
          node_title: binding.nodeTitle || "",
          ...(snapMode ? { snapshot_mode: snapMode } : {}),
        })
        .catch(() => {});
    },
    [bridge]
  );

  const refreshAssemblyOnly = React.useCallback(
    async (sidOverride?: string) => {
      const cur = bridge.getSnapshot();
      const sid =
        sidOverride || String(cur.composer_state?.session_id || activeSessionIdRef.current || "default");
      const reqSeq = ++sessionReqSeqRef.current;
      try {
        const res = await xcnApi.assembleSession(sid, {
          composer_state: cur.composer_state,
          draft_prompt: cur.prompt || "",
          seed: Number(cur.seed || 0),
        });
        if (reqSeq !== sessionReqSeqRef.current || activeSessionIdRef.current !== sid) return;
        if (res.assembled) {
          updateOutputPreview(res.assembled, sid);
        }
      } catch {
        // ignore offline errors
      }
    },
    [bridge, updateOutputPreview]
  );

  const loadSessionData = React.useCallback(
    async (sessionId: string, opts?: { allowCreate?: boolean; projectId?: string }) => {
      const targetSid = String(sessionId || "").trim();
      if (!targetSid || deletedSessionIdsRef.current.has(targetSid)) return;
      const reqSeq = ++sessionReqSeqRef.current;
      const pidFilter = opts?.projectId ?? activeProjectIdRef.current;
      try {
        const listRes = await xcnApi.listSessions(
          pidFilter ? { project_id: pidFilter, include_temporary: true } : undefined
        );
        const list = (listRes.items || []).filter((s) => !deletedSessionIdsRef.current.has(s.id));
        let sessRes;
        try {
          sessRes = await xcnApi.getSession(targetSid, { create: opts?.allowCreate === true });
        } catch {
          if (reqSeq === sessionReqSeqRef.current) {
            setSessionsList(list);
            setActiveMessages([]);
            setActiveTurns([]);
            setSessionImages([]);
          }
          return;
        }
        if (reqSeq !== sessionReqSeqRef.current || activeSessionIdRef.current !== targetSid) return;
        if (pidFilter && (sessRes.session?.project_id !== pidFilter || activeProjectIdRef.current !== pidFilter)) return;
        setSessionsList(
          sessRes.session && !list.some((s) => s.id === sessRes.session.id)
            ? [sessRes.session, ...list]
            : list
        );
        if (sessRes.session) {
          setActiveSession(sessRes.session);
          const srvPrivacy =
            sessRes.session.replay_config?.privacy_mode || sessRes.session.privacy_mode;
          if (srvPrivacy === "final_only") {
            const curSnapState = bridge.getSnapshot().composer_state || {};
            if (curSnapState.snapshot_mode !== "final_only") {
              bridge.setSnapshot({
                composer_state: { ...curSnapState, snapshot_mode: "final_only" },
              });
            }
          }
        }
        setActiveMessages(sessRes.messages || []);
        setActiveTurns(sessRes.turns || []);
        setSessionImages(sessRes.images || []);
        setWiredImageName(bridge.getWiredImageFilename());
        await refreshAssemblyOnly(targetSid);
        void refreshCachedSessionSnapshot(targetSid);
      } catch (err) {
        setStatus(`会话加载失败: ${err instanceof Error ? err.message : String(err)}`, "error");
      }
    },
    [bridge, refreshAssemblyOnly, refreshCachedSessionSnapshot, setStatus]
  );

  const resolveSeq = React.useRef(0);
  const resolveCanvasWorkspace = React.useCallback(async () => {
    const seq = ++resolveSeq.current;
    const wfMeta = bridge.getWorkflowMeta?.() || {
      isPersisted: false,
      isTemporary: true,
      workflowKey: "",
      workflowName: "当前画布工作流",
      tabKey: XCN_TAB_ID,
    };
    const cur = bridge.getSnapshot().composer_state || {};
    const task = (async () => {
      try {
        const res = await xcnApi.resolveCanvasProject({
          is_persisted: wfMeta.isPersisted,
          is_temporary: wfMeta.isTemporary,
          workflow_key: wfMeta.workflowKey,
          workflow_name: wfMeta.workflowName,
          tab_key: wfMeta.tabKey,
          session_id: String(cur.session_id || "").trim() || undefined,
          embedded_snapshot:
            cur.session_snapshot && typeof cur.session_snapshot === "object"
              ? cur.session_snapshot
              : null,
          final_snapshot:
            cur.final_snapshot && typeof cur.final_snapshot === "object"
              ? cur.final_snapshot
              : null,
        });
        const now = bridge.getWorkflowMeta?.();
        if (seq !== resolveSeq.current || (now && (now.tabKey !== wfMeta.tabKey || now.workflowKey !== wfMeta.workflowKey)) ||
            bridge.getSnapshot().composer_state.session_id !== cur.session_id) return;
        const proj = res.project;
        setActiveProject(proj);
        activeProjectIdRef.current = proj.id;
        setSessionsList(res.sessions || []);

        const chosenSid = res.session?.id || "";
        activeSessionIdRef.current = chosenSid;
        const nextState: ComposerStateData = {
          ...cur,
          project_id: proj.id,
          workflow_key: proj.workflow_key || "",
          session_id: chosenSid,
          snapshot_mode: cur.snapshot_mode === "final_only" ? "final_only" : "session",
        };
        if (chosenSid !== cur.session_id) {
          nextState.attachments = [];
          nextState.context_message_ids = [];
          nextState.context_turn_ids = [];
          nextState.cached_output_snapshot = null;
          delete nextState.active_snapshot_id;
          delete nextState.active_snapshot_override;
          delete nextState.snapshot_unlock_seed;
        }
        delete nextState.session_snapshot;
        delete nextState.final_snapshot;
        bridge.setSnapshot({ composer_state: nextState });

        if (chosenSid) {
          await loadSessionData(chosenSid, { allowCreate: false, projectId: proj.id });
          if (res.action === "restored_temp_from_import" || res.action === "restored_temp_final_only") {
            showToast(`已导入至临时工作流「${proj.name}」（在 ComfyUI 保存后自动保留）`);
            setStatus(`临时工作流 · 已还原会话`, "ok");
          }
        } else {
          setActiveSession({ ...DEFAULT_SESSION, id: "", title: "暂无会话", project_id: proj.id });
          setActiveMessages([]);
          setActiveTurns([]);
          setSessionImages([]);
          setAssembled(null);
          setStatus(`工作流「${proj.name}」暂无会话，点击「+ 新会话」创建`, "");
        }
      } catch (err) {
        if (seq === resolveSeq.current) {
          setStatus("工作流绑定失败: " + (err instanceof Error ? err.message : String(err)), "error");
        }
      }
    })();
    bridge.trackRestorePromise?.(task);
    await task;
  }, [bridge, loadSessionData, setStatus]);

  const restoreEmbeddedSnapshot = React.useCallback(
    async (embeddedSnap: SessionSnapshotPayload) => {
      const hash = String(embeddedSnap?.snapshot_hash || "");
      if (hash && restoredHashRef.current === hash) return;
      if (hash) restoredHashRef.current = hash;

      const task = (async () => {
        try {
          const res = await xcnApi.restoreSessionSnapshot(embeddedSnap, false);
          const targetSid = res.session_id;
          // Install canonical snapshot BEFORE clearing embedded session_snapshot from widget
          bridge.setCachedSessionSnapshot?.(res.snapshot || embeddedSnap);
          const cur = bridge.getSnapshot().composer_state || {};
          const cleanedState: ComposerStateData = {
            ...cur,
            session_id: targetSid,
            snapshot_mode: cur.snapshot_mode === "final_only" ? "final_only" : "session",
            ...(res.action !== "matched" ? { context_turn_ids: [] } : {}),
          };
          delete cleanedState.session_snapshot;
          delete cleanedState.final_snapshot;
          bridge.setSnapshot({ composer_state: cleanedState });

          const listRes = await xcnApi.listSessions({
          project_id: activeProjectIdRef.current, include_temporary: true,
        });
          setSessionsList(listRes.items || []);
          if (res.session) setActiveSession(res.session);
          setActiveMessages((res as { messages?: ChatMessage[] }).messages || []);
          setActiveTurns(res.turns || []);
          setSessionImages(res.images || []);
          updateOutputPreview(res.assembled, targetSid);
          if (!res.snapshot) {
            void refreshCachedSessionSnapshot(targetSid);
          }

          if (res.action === "forked_copy") {
            showToast("已从工作流快照还原为独立副本，未覆盖本机原会话");
            setStatus("已从快照新建独立副本会话", "ok");
          } else if (res.action === "restored") {
            showToast(`已从工作流快照还原会话「${res.session?.title || targetSid}」`);
            setStatus("已从工作流快照完整还原会话", "ok");
          }
        } catch (err) {
          setStatus(`快照还原失败: ${err instanceof Error ? err.message : String(err)}`, "error");
        }
      })();
      bridge.trackRestorePromise?.(task);
      await task;
    },
    [bridge, refreshCachedSessionSnapshot, setStatus, updateOutputPreview]
  );

  // Subscribe to external LiteGraph widget updates & register imperative Node actions
  React.useEffect(() => {
    const unsubState = bridge.subscribeState(() => {
      setSnap(bridge.getSnapshot());
      setWiredImageName(bridge.getWiredImageFilename());
      if (bridge.getCanvasPorts) {
        setCanvasPorts(bridge.getCanvasPorts());
      }
    });

    const unsubActions = bridge.registerActions({
      syncFromWidgets: () => {
        setSnap(bridge.getSnapshot());
        setWiredImageName(bridge.getWiredImageFilename());
        if (bridge.getCanvasPorts) {
          setCanvasPorts(bridge.getCanvasPorts());
        }
      },
      refreshAssembly: async () => {
        await refreshAssemblyOnly();
      },
      reloadSession: async (sessionId?: string | null) => {
        const curState = bridge.getSnapshot().composer_state || {};
        const target =
          sessionId || String(curState.session_id || "");
        if (deletingPortCountRef.current > 0) {
          deferredReloadRef.current = target;
          return;
        }
        if (target) {
          activeSessionIdRef.current = target;
          if (curState.project_id) {
            activeProjectIdRef.current = String(curState.project_id);
          }
          await loadSessionData(target);
        }
      },
      restoreEmbeddedSnapshot,
      resolveCanvasWorkspace,
      handleExecuted: (output: NodeExecutedPayload) => {
        const outAsm = output?.assembled?.[0];
        const sid = output.xcn_session_id?.[0] || outAsm?.session?.id;
        if (sid && sid !== bridge.getSnapshot().composer_state.session_id) return;
        if (outAsm) {
          updateOutputPreview(outAsm);
        }
        setLiveTrialOverlay(null);
        const curSid = activeSessionIdRef.current;
        if (curSid) {
          const seq = ++nodeSnapshotLoadSeqRef.current;
          void xcnApi
            .listSessionRunSnapshots(curSid, 20)
            .then((res) => {
              if (nodeSnapshotLoadSeqRef.current === seq && activeSessionIdRef.current === curSid) {
                setNodeRunSnapshots(res.items || []);
              }
            })
            .catch(() => {});
        }
        const replayed = output?.replayed_seqs?.[0];
        const fallbacks = output?.fallback_seqs?.[0];
        const added = output?.turn_added?.[0];
        if (added || (replayed && replayed.length > 0) || (fallbacks && fallbacks.length > 0)) {
          void loadSessionData(activeSessionIdRef.current);
          if (replayed && replayed.length > 0) {
            const fbNote = fallbacks && fallbacks.length > 0 ? ` · ${fallbacks.length} 步回退缓存` : "";
            setStatus(`重算 ${replayed.length} 步 (#${replayed.join(", #")})${fbNote}`, "ok");
          } else if (added) {
            setStatus(`出图已生成 #${added.seq} · 已释放显存`, "ok");
          }
        } else if (output?.model_used?.[0]) {
          setStatus("已锁定 · 复用结果", "ok");
        }
      },
    });

    return () => {
      unsubState();
      unsubActions();
    };
  }, [bridge, loadSessionData, refreshAssemblyOnly, resolveCanvasWorkspace, restoreEmbeddedSnapshot, setStatus, updateOutputPreview]);

  // Bootstrap config, skills, models, and initial session on mount
  React.useEffect(() => {
    let cancelled = false;
    let configVersion = 0;
    const refreshConfig = async (getConfig = xcnApi.getConfig) => {
      const version = ++configVersion;
      const res = await getConfig();
      if (cancelled || version !== configVersion) return;
      setCachedConfig(res.config);
      setLlmModels(res.llm_models || []);
      setTaggerModels(res.tagger_models || []);
      setProcessors(res.processors || []);
      const nextSkills = Array.isArray(res.skills)
        ? res.skills
        : await xcnApi.listSkills().then((result) => result.items).catch(() => []);
      if (!cancelled && version === configVersion) setSkills(nextSkills);
    };
    const handleConfigSaved = (event: Event) => {
      void refreshConfig((event as ConfigSavedEvent).detail).catch(() => undefined);
    };
    const handleSessionsChanged = (event: Event) => {
      const detail = (event as CustomEvent<{ deletedSessionId?: string; nextSessionId?: string }>).detail;
      const deletedSid = detail?.deletedSessionId;
      if (deletedSid) {
        deletedSessionIdsRef.current.add(deletedSid);
      }
      if (deletingSessionRef.current) return;
      const pidFilter = activeProjectIdRef.current;
      void xcnApi
        .listSessions(pidFilter ? { project_id: pidFilter, include_temporary: true } : undefined)
        .then((r) => {
          if (cancelled) return;
          const surviving = (r.items || []).filter((s) => !deletedSessionIdsRef.current.has(s.id));
          setSessionsList(surviving);
          if (deletedSid && activeSessionIdRef.current === deletedSid) {
            const nextSid =
              (detail?.nextSessionId &&
              detail.nextSessionId !== deletedSid &&
              surviving.some((s) => s.id === detail.nextSessionId)
                ? detail.nextSessionId
                : "") ||
              surviving[0]?.id ||
              "";
            activeSessionIdRef.current = nextSid;
            bridge.setCachedSessionSnapshot?.(null);
            const cur = bridge.getSnapshot().composer_state || {};
            const nextState: ComposerStateData = {
              ...cur,
              session_id: nextSid,
              context_turn_ids: [],
              context_message_ids: [],
              cached_output_snapshot: null,
            };
            delete nextState.final_snapshot;
            delete nextState.session_snapshot;
            bridge.setSnapshot({ composer_state: nextState });
            if (nextSid) {
              void loadSessionData(nextSid, { allowCreate: false, projectId: pidFilter });
            } else {
              setActiveMessages([]);
              setActiveTurns([]);
              setSessionImages([]);
              setAssembled(null);
            }
          }
        })
        .catch(() => {});
    };
    const handleProjectsChanged = () => {
      if (cancelled) return;
      const pid = activeProjectIdRef.current;
      if (pid) {
        void xcnApi
          .getProject(pid)
          .then((res) => {
            if (!cancelled && res.project && activeProjectIdRef.current === pid) {
              setActiveProject(res.project);
              setSessionsList(res.sessions || []);
            }
          })
          .catch(() => {
            if (!cancelled && activeProjectIdRef.current === pid) void resolveCanvasWorkspace();
          });
      }
    };
    window.addEventListener("xcn:sessions-changed", handleSessionsChanged);
    window.addEventListener("xcn:projects-changed", handleProjectsChanged);
    window.addEventListener(XCN_CONFIG_SAVED_EVENT, handleConfigSaved);
    void refreshConfig()
      .then(async () => {
        if (!cancelled) {
          const cstate = bridge.getSnapshot().composer_state || {};
          const wfMeta = bridge.getWorkflowMeta?.();
          if (
            wfMeta?.isPersisted &&
            cstate.snapshot_mode === "final_only" &&
            !String(cstate.session_id || "").trim() &&
            cstate.final_snapshot
          ) {
            return;
          }
          await resolveCanvasWorkspace();
        }
      })
      .catch(() => {
        if (!cancelled) {
          setSnap(bridge.getSnapshot());
        }
      });

    return () => {
      cancelled = true;
      window.removeEventListener("xcn:sessions-changed", handleSessionsChanged);
      window.removeEventListener("xcn:projects-changed", handleProjectsChanged);
      window.removeEventListener(XCN_CONFIG_SAVED_EVENT, handleConfigSaved);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const composerState: ComposerStateData = React.useMemo(
    () => ({
      snapshot_mode: "session",
      use_context: true,
      ...(snap.composer_state || {}),
    }),
    [snap.composer_state]
  );

  const isPureFinalMode = Boolean(
    composerState.snapshot_mode === "final_only" &&
      !String(composerState.session_id || "").trim() &&
      composerState.final_snapshot
  );
  const activeSid = String(composerState.session_id ?? activeSession.id ?? "");

  React.useEffect(() => {
    setOutputUndoStack([]);
  }, [activeSid]);

  const lastNodeSeedRef = React.useRef<number>(Number(snap.seed || 0));
  React.useEffect(() => {
    const curSeed = Number(snap.seed || 0);
    if (curSeed === lastNodeSeedRef.current) return;
    lastNodeSeedRef.current = curSeed;
    if (!activeSid || isPureFinalMode) return;
    const timer = window.setTimeout(() => {
      void refreshAssemblyOnly(activeSid);
    }, 120);
    return () => window.clearTimeout(timer);
  }, [snap.seed, activeSid, isPureFinalMode, refreshAssemblyOnly]);

  const handlePromptChange = React.useCallback(
    (nextPrompt: string) => {
      bridge.setSnapshot({ prompt: nextPrompt });
      if (activeMessages.length === 0 && activeTurns.length === 0) {
        const trimmed = nextPrompt.trim();
        setAssembled((prev) => ({
          ...(prev || {
            selected_turn_ids: [],
            selected_seqs: [],
            assembly_items: [],
            core_text: trimmed,
            final_prompt: trimmed,
            negative_prompt: "",
          }),
          mode: trimmed ? "draft" : "empty",
          label: trimmed ? "草稿直出" : "空会话",
          prompt: trimmed,
          raw_prompt: trimmed,
          final_prompt: trimmed,
          negative: "",
        }));
      }
    },
    [bridge, activeMessages.length, activeTurns.length]
  );

  const handleEngineChange = React.useCallback(
    (nextEngine: string, _item: ProcessorItem) => {
      bridge.setSnapshot({ engine: nextEngine });
      setSecondaryEngines((prev) => prev.filter((v) => v !== nextEngine));
    },
    [bridge]
  );

  const handleAttachmentsChange = React.useCallback(
    (nextAtts: AttachmentMeta[]) => {
      const cur = bridge.getSnapshot().composer_state || {};
      bridge.setSnapshot({
        composer_state: {
          ...cur,
          attachments: nextAtts,
        },
      });
    },
    [bridge]
  );

  const handleUploadFiles = React.useCallback(
    async (files: FileList | File[]) => {
      const imgs = Array.from(files || []).filter((f) => f && f.type.startsWith("image/"));
      if (!imgs.length) return;
      setStatus("正在添加图片附件...");
      try {
        const cur = bridge.getSnapshot().composer_state || {};
        const nextAtts = Array.isArray(cur.attachments) ? [...cur.attachments] : [];
        for (const f of imgs) {
          const res = await xcnApi.uploadAttachmentFile(f);
          if (res.attachment) nextAtts.push(res.attachment);
        }
        bridge.setSnapshot({
          composer_state: { ...cur, attachments: nextAtts },
        });
        setStatus(`已附带 ${nextAtts.length} 张图`, "ok");
      } catch (err) {
        setStatus(`上传失败: ${err instanceof Error ? err.message : String(err)}`, "error");
      }
    },
    [bridge, setStatus]
  );

  const handlePullWiredImage = React.useCallback(async () => {
    const fname = bridge.getWiredImageFilename();
    setWiredImageName(fname);
    if (!fname) {
      showToast("未检测到上游图片连线", true);
      return;
    }
    setStatus(`正在读取连线图 ${fname}...`);
    try {
      const res = await xcnApi.importComfyInputImage(fname);
      if (res.attachment) {
        const cur = bridge.getSnapshot().composer_state || {};
        const list = Array.isArray(cur.attachments) ? [...cur.attachments] : [];
        if (!list.some((a) => a.filename === res.attachment.filename)) {
          list.push(res.attachment);
          bridge.setSnapshot({ composer_state: { ...cur, attachments: list } });
          showToast(`已带入图片「${res.attachment.name || fname}」`);
        }
        setStatus(`已带入连线图: ${fname}`, "ok");
      }
    } catch (err) {
      setStatus(err instanceof Error ? err.message : String(err), "error");
    }
  }, [bridge, setStatus]);

  const handleSendTurn = React.useCallback(
    async (overrideText?: string) => {
      if (sendingLockRef.current) return;
      sendingLockRef.current = true;
      const reqSid = activeSid;
      const reqGen = sessionGenRef.current;
      const curSnap = bridge.getSnapshot();
      const cstate = curSnap.composer_state || {};
      const primaryEng = String(curSnap.engine || "direct").trim();
      const primaryCap = resolveProcessorMeta(primaryEng, catalogSources);
      const resolvedPrimaryEng = primaryCap.value;
      const validSecondary = Array.from(
        new Set(
          secondaryEngines
            .map((e) => resolveProcessorMeta(e, catalogSources))
            .filter((cap) => !cap.isSpeakOnly)
            .map((cap) => cap.value)
        )
      );

      let dispatchedEngines: string[];
      if (primaryDismissed && validSecondary.length > 0) {
        dispatchedEngines = [...validSecondary];
      } else if (primaryCap.isSpeakOnly && validSecondary.length > 0) {
        dispatchedEngines = [...validSecondary];
      } else {
        dispatchedEngines = [resolvedPrimaryEng, ...validSecondary];
      }
      dispatchedEngines = Array.from(new Set(dispatchedEngines.filter(Boolean)));
      const dispatchedCaps = dispatchedEngines.map((e) => resolveProcessorMeta(e, catalogSources));
      const anySupportsText = dispatchedCaps.some((c) => c.supportsText);
      const anyNeedsTaggerImg = dispatchedCaps.some((c) => c.kind === "tagger");

      const rawText = overrideText !== undefined ? overrideText : curSnap.prompt || "";
      let atts = Array.isArray(cstate.attachments) ? [...cstate.attachments] : [];

      const roleSummary = dispatchedCaps.map((c) => c.label).join(" + ");
      const stopCtrl = createStreamStopController();
      activeStreamStopRef.current = stopCtrl;
      const tempIdByStream = new Map<string, number>();
      setIsRunning(true);
      setStatus(`执行中（${roleSummary}）...`);

      try {
        if (anyNeedsTaggerImg && atts.length === 0) {
          const wiredName = bridge.getWiredImageFilename();
          if (wiredName) {
            try {
              const imp = await xcnApi.importComfyInputImage(wiredName);
              if (imp.attachment) atts = [imp.attachment];
            } catch {
              // let backend report clear error
            }
          }
        }

        const explicitCtxIds =
          Array.isArray(cstate.context_message_ids) && cstate.context_message_ids.length > 0
            ? cstate.context_message_ids
            : Array.isArray(cstate.context_turn_ids) && cstate.context_turn_ids.length > 0
            ? cstate.context_turn_ids
            : [];

        const res = await xcnApi.sendMessagesStream(
          reqSid,
          {
            engines: dispatchedEngines,
            engine: dispatchedEngines[0] || primaryEng,
            text: anySupportsText ? rawText : "",
            attachments: atts,
            llm_task: curSnap.llm_task || "auto",
            use_context: cstate.use_context !== false,
            ...(explicitCtxIds.length > 0 ? { context_message_ids: explicitCtxIds } : {}),
            seed: Number(curSnap.seed || 0),
            composer_state: cstate,
            stream_token: stopCtrl.token,
          },
          {
            signal: stopCtrl.signal,
            onEvent: (ev) => {
              if (ev.type === "ready") {
                stopCtrl.markReady();
                return;
              }
              if (activeSessionIdRef.current !== reqSid || sessionGenRef.current !== reqGen) return;
              setActiveMessages((prev) =>
                applyStreamEventToMessages(prev, ev, tempIdByStream, nextTempIdRef, reqSid)
              );
              if (ev.type === "agent_stage") {
                const labelMap: Record<string, string> = {
                  waiting_vram: "等待本地模型资源…",
                  freeing_vram: "释放 ComfyUI 显存…",
                  installing_runtime: ev.message || "正在自动准备 llama-server…",
                  starting_worker: "启动 llama-server…",
                  loading_ram: "预热运存…",
                  loading_vram: "载入显存…",
                  prefill: "处理输入…",
                  thinking: "思考中…",
                  generating: "流式生成中…",
                };
                setStatus(`${roleSummary} · ${labelMap[ev.stage] || "执行中…"}`);
              }
            },
          }
        );

        const listRes = await xcnApi.listSessions({
          project_id: activeProjectIdRef.current, include_temporary: true,
        }).catch(() => null);

        if (activeSessionIdRef.current !== reqSid || sessionGenRef.current !== reqGen) {
          return;
        }

        if (listRes?.items) setSessionsList(listRes.items);
        setActiveMessages(res.messages || activeMessages);
        setActiveTurns(res.turns || activeTurns);
        setSessionImages(res.images || sessionImages);
        updateOutputPreview(res.assembled, reqSid);
        void refreshCachedSessionSnapshot(reqSid);

        // Clear temporary secondary `@` role chips & restore primary after sending
        setSecondaryEngines([]);
        setPrimaryDismissed(false);

        const isTemplateInput = rawText.includes("{{") || rawText.includes("{%");
        const onlySpeakOnly = dispatchedCaps.every((c) => c.isSpeakOnly);
        const shouldClearDraft = anySupportsText && !(onlySpeakOnly && isTemplateInput);
        const latestSnap = bridge.getSnapshot();
        const latestCstate = latestSnap.composer_state || {};
        const nextPrompt =
          shouldClearDraft && latestSnap.prompt === rawText ? "" : latestSnap.prompt;

        const outEntries = buildCachedOutputEntries(res.assembled);
        bridge.setSnapshot({
          prompt: nextPrompt,
          composer_state: {
            ...latestCstate,
            session_id: reqSid,
            attachments: [],
            context_turn_ids: [],
            context_message_ids: [],
            cached_output_snapshot: res.assembled
              ? {
                  session_id: reqSid,
                  prompt: readAssembledPrompt(res.assembled),
                  negative: readAssembledNegative(res.assembled),
                  raw_prompt: readAssembledRaw(res.assembled),
                  ...(outEntries ? { outputs: outEntries } : {}),
                }
              : null,
          },
        });

        const completion = formatStreamCompletionStatus(roleSummary, res);
        setLiveTrialOverlay(null);
        setStatus(completion.text, completion.tone);
        if (completion.tone === "error") {
          showToast(completion.text, true);
        } else if (typeof res.notice === "string" && res.notice) {
          showToast(res.notice);
        }
      } catch (err) {
        if (activeSessionIdRef.current !== reqSid || sessionGenRef.current !== reqGen) {
          return;
        }
        if (err instanceof DOMException && err.name === "AbortError") {
          void loadSessionData(reqSid);
          setStatus("已停止生成", "ok");
        } else {
          setActiveMessages((prev) => prev.filter((m) => m.id > 0));
          const msg = err instanceof Error ? err.message : String(err);
          setStatus(msg, "error");
          showToast(msg, true);
        }
      } finally {
        stopCtrl.cleanup();
        if (activeStreamStopRef.current === stopCtrl) {
          activeStreamStopRef.current = null;
          setIsRunning(false);
        }
        sendingLockRef.current = false;
      }
    },
    [
      bridge,
      catalogSources,
      primaryDismissed,
      secondaryEngines,
      activeSid,
      activeMessages,
      activeTurns,
      sessionImages,
      setStatus,
      updateOutputPreview,
      refreshCachedSessionSnapshot,
      loadSessionData,
    ]
  );

  const handleUpdateMessage = React.useCallback(
    async (
      messageId: number,
      patch: {
        text?: string;
        raw_text?: string;
        locked?: boolean;
        pinned?: boolean;
        starred?: boolean;
        muted_from_ctx?: boolean;
        input_binding?: InputBinding | null;
        fallback_policy?: "fail_fast" | "fallback_to_cache";
        max_retries?: number;
      }
    ): Promise<boolean> => {
      const reqSid = activeSid;
      const reqGen = sessionGenRef.current;
      try {
        let extraPatch: Record<string, unknown> = {};
        if (patch.locked === true && patch.text === undefined && patch.raw_text === undefined) {
          const curDisplayed = displayMessagesRef.current.find((m) => m.id === messageId);
          if (curDisplayed?.meta?.live_overlay_source) {
            const commitMeta: Record<string, unknown> = {};
            if (curDisplayed.meta.seed !== undefined) commitMeta.seed = curDisplayed.meta.seed;
            if (curDisplayed.meta.params_summary) commitMeta.params_summary = curDisplayed.meta.params_summary;
            extraPatch = {
              text: curDisplayed.text,
              rendered_text: curDisplayed.rendered_text,
              mark_edited: false,
              ...(Object.keys(commitMeta).length > 0 ? { meta: commitMeta } : {}),
            };
          }
        }
        const res = await xcnApi.updateMessage(messageId, {
          ...patch,
          ...extraPatch,
          composer_state: bridge.getSnapshot().composer_state,
        });
        if (activeSessionIdRef.current !== reqSid || sessionGenRef.current !== reqGen) {
          return true;
        }
        setLiveTrialOverlay(null);
        if (res.messages) setActiveMessages(res.messages);
        if (res.turns) setActiveTurns(res.turns);
        updateOutputPreview(res.assembled, reqSid);
        void refreshCachedSessionSnapshot(reqSid);
        return true;
      } catch (err) {
        showToast(err instanceof Error ? err.message : String(err), true);
        return false;
      }
    },
    [bridge, activeSid, updateOutputPreview, refreshCachedSessionSnapshot]
  );

  const handleStarMessage = React.useCallback(async (messageId: number) => {
    try {
      await xcnApi.starMessage(messageId, { folder: "From Chat" });
      setActiveMessages((prev) =>
        prev.map((m) => (m.id === messageId ? { ...m, starred: true } : m))
      );
      showToast("★ 已收藏进提示词库");
    } catch (err) {
      showToast(err instanceof Error ? err.message : String(err), true);
    }
  }, []);

  const handleDeleteMessage = React.useCallback(
    async (messageId: number) => {
      const reqSid = activeSid;
      const reqGen = sessionGenRef.current;
      const cur = bridge.getSnapshot();
      const nextCstate: ComposerStateData = {
        ...(cur.composer_state || {}),
        cached_output_snapshot: null,
      };
      bridge.setSnapshot({ composer_state: nextCstate });
      try {
        const res = await xcnApi.deleteMessage(messageId, {
          composer_state: nextCstate,
          draft_prompt: cur.prompt || "",
          seed: Number(cur.seed || 0),
        });
        if (activeSessionIdRef.current !== reqSid || sessionGenRef.current !== reqGen) {
          return;
        }
        setLiveTrialOverlay(null);
        if (res.messages) setActiveMessages(res.messages);
        if (res.turns) setActiveTurns(res.turns);
        if (res.images) setSessionImages(res.images);
        updateOutputPreview(res.assembled, reqSid);
        void refreshCachedSessionSnapshot(reqSid);
      } catch (err) {
        showToast(err instanceof Error ? err.message : String(err), true);
      }
    },
    [bridge, activeSid, updateOutputPreview, refreshCachedSessionSnapshot]
  );

  const handleRetryMessage = React.useCallback(
    async (messageId: number, opts?: RetryMessageOptions) => {
      if (sendingLockRef.current) return;
      sendingLockRef.current = true;
      const reqSid = activeSid;
      const reqGen = sessionGenRef.current;
      const cur = bridge.getSnapshot();
      const baseSeed = Number(cur.seed || 0);
      let runSeed = baseSeed;
      if (opts?.freshSeed) {
        do {
          runSeed = Math.floor(Math.random() * 2147483646) + 1;
        } while (runSeed === opts.prevSeed || runSeed === baseSeed);
      }
      const stopCtrl = createStreamStopController();
      activeStreamStopRef.current = stopCtrl;
      const tempIdByStream = new Map<string, number>();
      setIsRunning(true);
      setStatus(
        opts?.kind === "user"
          ? "正在重新抽词展开..."
          : opts?.freshSeed
          ? "正在单步重跑该角色..."
          : "正在重试失败步骤..."
      );
      try {
        const res = await xcnApi.retryMessageStream(
          messageId,
          {
            seed: runSeed,
            composer_state: cur.composer_state,
            stream_token: stopCtrl.token,
          },
          {
            signal: stopCtrl.signal,
            onEvent: (ev) => {
              if (ev.type === "ready") {
                stopCtrl.markReady();
                return;
              }
              if (activeSessionIdRef.current !== reqSid || sessionGenRef.current !== reqGen) return;
              setActiveMessages((prev) =>
                applyStreamEventToMessages(prev, ev, tempIdByStream, nextTempIdRef, reqSid)
              );
            },
          }
        );
        if (activeSessionIdRef.current !== reqSid || sessionGenRef.current !== reqGen) {
          return;
        }
        setLiveTrialOverlay(null);
        if (res.messages) setActiveMessages(res.messages);
        if (res.turns) setActiveTurns(res.turns);
        if (res.images) setSessionImages(res.images);
        updateOutputPreview(res.assembled, reqSid);
        void refreshCachedSessionSnapshot(reqSid);
        setStatus(
          res.cancelled
            ? "已停止单步重跑"
            : opts?.kind === "user"
            ? "已按新种子重新展开该输入"
            : opts?.freshSeed
            ? "已完成单步重跑"
            : "步骤重试成功",
          "ok"
        );
      } catch (err) {
        if (activeSessionIdRef.current !== reqSid || sessionGenRef.current !== reqGen) {
          return;
        }
        if (err instanceof DOMException && err.name === "AbortError") {
          void loadSessionData(reqSid);
          setStatus("已停止单步重跑", "ok");
        } else {
          void loadSessionData(reqSid);
          const msg = err instanceof Error ? err.message : String(err);
          showToast(msg, true);
          setStatus(msg, "error");
        }
      } finally {
        stopCtrl.cleanup();
        if (activeStreamStopRef.current === stopCtrl) {
          activeStreamStopRef.current = null;
          setIsRunning(false);
        }
        sendingLockRef.current = false;
      }
    },
    [bridge, activeSid, updateOutputPreview, refreshCachedSessionSnapshot, loadSessionData, setStatus]
  );

  const handleLockAllMessages = React.useCallback(async () => {
    const reqSid = activeSid;
    const reqGen = sessionGenRef.current;
    try {
      const commitMessages = displayMessagesRef.current
        .filter((m) => !m.locked && Boolean(m.meta?.live_overlay_source))
        .map((m) => {
          const commitMeta: Record<string, unknown> = {};
          if (m.meta?.seed !== undefined) commitMeta.seed = m.meta.seed;
          if (m.meta?.params_summary) commitMeta.params_summary = m.meta.params_summary;
          return {
            id: m.id,
            text: m.text,
            rendered_text: m.rendered_text,
            ...(Object.keys(commitMeta).length > 0 ? { meta: commitMeta } : {}),
          };
        });
      const res = await xcnApi.lockAllMessages(
        reqSid,
        commitMessages.length > 0 ? { commit_messages: commitMessages } : undefined
      );
      if (activeSessionIdRef.current !== reqSid || sessionGenRef.current !== reqGen) {
        return;
      }
      setLiveTrialOverlay(null);
      if (res.messages) setActiveMessages(res.messages);
      if (res.turns) setActiveTurns(res.turns);
      updateOutputPreview(res.assembled, reqSid);
      void refreshCachedSessionSnapshot(reqSid);
      showToast("已锁定当前会话全部气泡");
    } catch (err) {
      showToast(err instanceof Error ? err.message : String(err), true);
    }
  }, [activeSid, updateOutputPreview, refreshCachedSessionSnapshot]);

  const handleQuoteMessage = React.useCallback(
    (msg: ChatMessage) => {
      const curSnap = bridge.getSnapshot();
      const cur = curSnap.composer_state || {};
      const proc = resolveProcessorMeta(curSnap.engine, catalogSources);
      if (proc.contextPolicy === "single_turn" || !proc.supportsContext) {
        const tok = buildMsgToken(msg.seq);
        const existing = curSnap.prompt || "";
        const nextPrompt = existing.trim() ? `${existing.trimEnd()} ${tok}` : tok;
        bridge.setSnapshot({ prompt: nextPrompt });
        showToast(`已插入 ${tok}`);
        return;
      }
      const qids = Array.isArray(cur.context_message_ids)
        ? [...cur.context_message_ids]
        : Array.isArray(cur.context_turn_ids)
        ? [...cur.context_turn_ids]
        : [];
      if (!qids.includes(msg.id)) qids.push(msg.id);
      bridge.setSnapshot({
        composer_state: {
          ...cur,
          context_message_ids: qids,
          context_turn_ids: qids,
          use_context: true,
        },
      });
    },
    [bridge, catalogSources]
  );

  const handleReuseImage = React.useCallback(
    (att: AttachmentMeta) => {
      const cur = bridge.getSnapshot().composer_state || {};
      const list = Array.isArray(cur.attachments) ? [...cur.attachments] : [];
      if (!list.some((a) => a.filename === att.filename)) {
        list.push({ filename: att.filename, name: att.name || att.filename, url: att.url });
        bridge.setSnapshot({ composer_state: { ...cur, attachments: list } });
        showToast(`已将图片「${att.name || att.filename}」带入本次输入`);
      }
    },
    [bridge]
  );

  const sessionOutputs = React.useMemo(
    () => resolveSessionOutputs(assembled?.session || activeSession, activeTurns, activeMessages),
    [assembled?.session, activeSession, activeTurns, activeMessages]
  );

  const targetStringOutput = React.useMemo(
    () => resolveTargetStringOutput(sessionOutputs, activeOutputId),
    [sessionOutputs, activeOutputId]
  );

  const pinnedMessageIdsInTarget = React.useMemo(() => {
    const ids = new Set<number>();
    for (const item of targetStringOutput?.items || []) {
      if (item.type === "turn") ids.add(Number(item.turn_id));
      else if (item.type === "message") ids.add(Number(item.message_id));
    }
    return ids;
  }, [targetStringOutput]);

  const referencedMessageIds = React.useMemo(
    () => collectExcerptReferencedMessageIds(sessionOutputs),
    [sessionOutputs]
  );

  React.useEffect(() => {
    if (!sessionOutputs.some((o) => o.id === activeOutputId)) {
      setActiveOutputId(sessionOutputs[0]?.id || "out_prompt");
    }
  }, [sessionOutputs, activeOutputId]);

  const handleCommitOutputs = React.useCallback(
    async (
      nextOutputs: OutputSpec[],
      meta?: { removedIndex?: number; removedPortId?: string; nextActiveId?: string; isUndo?: boolean }
    ): Promise<boolean> => {
      const targetSid = activeSid;
      const reqSeq = ++sessionReqSeqRef.current;
      const prevOutputsSnapshot: OutputSpec[] = JSON.parse(JSON.stringify(sessionOutputs));
      const isDeletingPort = meta?.removedIndex !== undefined;
      if (isDeletingPort) {
        deletingPortCountRef.current += 1;
      }
      const cur = bridge.getSnapshot();
      const nextCstate: ComposerStateData = {
        ...(cur.composer_state || {}),
        cached_output_snapshot: null,
      };
      try {
        const res = await xcnApi.updateSession(targetSid, {
          outputs: nextOutputs,
          composer_state: nextCstate,
          draft_prompt: cur.prompt || "",
          seed: Number(cur.seed || 0),
        });
        if (reqSeq !== sessionReqSeqRef.current || activeSessionIdRef.current !== targetSid) {
          return false;
        }
        bridge.setSnapshot({ composer_state: nextCstate });
        const finalOutputs = resolveSessionOutputs(
          res.session || { outputs: nextOutputs },
          res.turns || activeTurns,
          res.messages || activeMessages
        );
        syncCanvasOutputPorts(finalOutputs, {
          removedIndex: meta?.removedIndex,
          removedPortId: meta?.removedPortId,
          preserveWiredExtras: true,
        });
        if (meta?.nextActiveId) {
          setActiveOutputId(meta.nextActiveId);
        }
        if (res.session) setActiveSession(res.session);
        if (res.messages) setActiveMessages(res.messages);
        if (res.turns) setActiveTurns(res.turns);
        if (res.images) setSessionImages(res.images);
        if (!meta?.isUndo) {
          const samePortStructure =
            prevOutputsSnapshot.length === nextOutputs.length &&
            prevOutputsSnapshot.every(
              (o, i) => o.id === nextOutputs[i]?.id && o.kind === nextOutputs[i]?.kind
            );
          if (!samePortStructure) {
            // Port add/delete/reorder shifts LiteGraph slots; clear undo stack to prevent miswiring downstream links.
            setOutputUndoStack([]);
          } else if (JSON.stringify(prevOutputsSnapshot) !== JSON.stringify(nextOutputs)) {
            setOutputUndoStack((prev) => [...prev.slice(-19), prevOutputsSnapshot]);
          }
        }
        setLiveTrialOverlay(null);
        updateOutputPreview(res.assembled, targetSid);
        void refreshCachedSessionSnapshot(targetSid);
        return true;
      } catch (err) {
        showToast(err instanceof Error ? err.message : String(err), true);
        return false;
      } finally {
        if (isDeletingPort) {
          deletingPortCountRef.current = Math.max(0, deletingPortCountRef.current - 1);
          if (deletingPortCountRef.current === 0 && deferredReloadRef.current) {
            const deferredSid = deferredReloadRef.current;
            deferredReloadRef.current = null;
            void loadSessionData(deferredSid);
          }
        }
      }
    },
    [
      bridge,
      activeSid,
      sessionOutputs,
      activeTurns,
      activeMessages,
      syncCanvasOutputPorts,
      updateOutputPreview,
      refreshCachedSessionSnapshot,
      loadSessionData,
    ]
  );

  const handleUndoOutputs = React.useCallback(async () => {
    if (undoingOutputsRef.current || outputUndoStack.length === 0) return;
    undoingOutputsRef.current = true;
    try {
      const previous = outputUndoStack[outputUndoStack.length - 1];
      const ok = await handleCommitOutputs(previous, { isUndo: true });
      if (ok) {
        setOutputUndoStack((prev) => prev.slice(0, -1));
        showToast("已撤销，还原上一轮输出");
      }
    } finally {
      undoingOutputsRef.current = false;
    }
  }, [outputUndoStack, handleCommitOutputs]);

  const handleTogglePinToTarget = React.useCallback(
    async (msg: ChatMessage) => {
      if (!targetStringOutput) {
        const { nextOutputs, created } = createOutputFromMessage(sessionOutputs, msg);
        const ok = await handleCommitOutputs(nextOutputs, { nextActiveId: created.id });
        if (ok) showToast(`已新建文本端口「${created.name}」并加入 #${msg.seq}`);
        return;
      }
      const nextOutputs = toggleMessageInStringOutput(
        sessionOutputs,
        targetStringOutput.id,
        Number(msg.id)
      );
      await handleCommitOutputs(nextOutputs);
    },
    [targetStringOutput, sessionOutputs, handleCommitOutputs]
  );

  const handleCreateOutputFromMessage = React.useCallback(
    async (msg: ChatMessage) => {
      const { nextOutputs, created } = createOutputFromMessage(sessionOutputs, msg);
      const ok = await handleCommitOutputs(nextOutputs, { nextActiveId: created.id });
      if (ok) showToast(`已新开文本端口「${created.name}」`);
    },
    [sessionOutputs, handleCommitOutputs]
  );

  const handleSendDraftToAssembly = React.useCallback(
    async (text: string): Promise<boolean> => {
      const trimmed = text.trim();
      if (!trimmed) return false;
      const capsule = createSnippetAssemblyItem(trimmed);
      const { nextOutputs, focusOutputId, targetName } = applyHighlightSnippetToOutputs(
        sessionOutputs,
        activeOutputId,
        capsule,
        false
      );
      const ok = await handleCommitOutputs(nextOutputs, { nextActiveId: focusOutputId });
      if (ok) {
        showToast(`已创建匿名胶囊并拼入「${targetName}」`);
      }
      return ok;
    },
    [sessionOutputs, activeOutputId, handleCommitOutputs]
  );

  const handleAddHighlightSnippet = React.useCallback(
    async (payload: HighlightSnippetPayload) => {
      const sourceId = payload.messageId ?? payload.turnId;
      const sourceSeq = payload.messageSeq ?? payload.turnSeq;
      const snippet = createSnippetAssemblyItem(payload.text, {
        sourceTurnId: sourceId,
        sourceMessageId: sourceId,
        sourceSeq,
        sourceRole: payload.role,
      });
      const { nextOutputs, focusOutputId, targetName } = applyHighlightSnippetToOutputs(
        sessionOutputs,
        activeOutputId,
        snippet,
        payload.createNewPort
      );
      // Auto-lock the source bubble when creating an excerpt capsule
      if (sourceId != null) {
        const srcMsg = activeMessages.find((m) => m.id === sourceId);
        if (srcMsg && !srcMsg.locked) {
          const lockedOk = await handleUpdateMessage(sourceId, { locked: true });
          if (!lockedOk) return;
        }
      }
      const ok = await handleCommitOutputs(nextOutputs, { nextActiveId: focusOutputId });
      if (ok) {
        showToast(
          payload.createNewPort
            ? `已划词新建文本端口「${targetName}」并锁定源气泡`
            : `已将划词片段加入端口「${targetName}」并锁定源气泡`
        );
      }
    },
    [sessionOutputs, activeOutputId, activeMessages, handleUpdateMessage, handleCommitOutputs]
  );

  const handleExportImageOutput = React.useCallback(
    async (att: AttachmentMeta, meta: { turnSeq: number; role: "request" | "response" }) => {
      const { nextOutputs, focusOutputId, targetName, reusedExisting } = exportImageToOutputs(
        sessionOutputs,
        activeOutputId,
        att,
        meta
      );
      const ok = await handleCommitOutputs(nextOutputs, { nextActiveId: focusOutputId });
      if (ok) {
        showToast(
          reusedExisting
            ? `已将图片绑定至端口「${targetName}」`
            : `已新建图片端口「${targetName}」`
        );
      }
    },
    [sessionOutputs, activeOutputId, handleCommitOutputs]
  );

  const handleUploadImageForOutput = React.useCallback(
    async (outputId: string, file: File) => {
      try {
        setStatus("正在上传并绑定图片...");
        const res = await xcnApi.uploadAttachmentFile(file);
        if (!res.attachment) return;
        const att = res.attachment;
        const nextOutputs = sessionOutputs.map((o) =>
          o.id === outputId && o.kind === "image"
            ? {
                ...o,
                source: "attachment" as const,
                filename: att.filename,
                image_name: att.name || att.filename,
                turn_seq: null,
                turn_role: "upload",
              }
            : o
        );
        const ok = await handleCommitOutputs(nextOutputs, { nextActiveId: outputId });
        if (ok) setStatus(`已上传并绑定图片：${att.name || att.filename}`, "ok");
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setStatus(`上传失败: ${msg}`, "error");
        showToast(msg, true);
      }
    },
    [sessionOutputs, handleCommitOutputs, setStatus]
  );

  const handleAdoptExtraCanvasSlot = React.useCallback(
    (slot: CanvasPortInfo) => {
      const next = [...sessionOutputs];
      let adoptedId = "";
      for (let i = next.length; i <= slot.slotIndex; i += 1) {
        const cp = canvasPorts[i] || (i === slot.slotIndex ? slot : null);
        const kind = cp && cp.type.toUpperCase() === "IMAGE" ? "image" : "string";
        const created =
          kind === "image"
            ? createImageOutput(cp?.name || `image_${i + 1}`, next)
            : createStringOutput(cp?.name || `text_${i + 1}`, next, []);
        next.push(created);
        if (i === slot.slotIndex) adoptedId = created.id;
      }
      void handleCommitOutputs(next, { nextActiveId: adoptedId || next[next.length - 1]?.id });
    },
    [sessionOutputs, canvasPorts, handleCommitOutputs]
  );

  const handleRemoveExtraCanvasSlot = React.useCallback(
    (slotIndex: number) => {
      syncCanvasOutputPorts(sessionOutputs, {
        removedIndex: slotIndex,
        preserveWiredExtras: true,
      });
    },
    [sessionOutputs, syncCanvasOutputPorts]
  );

  const handleSwitchSession = React.useCallback(
    async (sid: string) => {
      if (!sid || sid === activeSid) return;
      const owner = activeProjectIdRef.current;
      const target = sessionsList.find((session) => session.id === sid);
      if (!target || (target.project_id || "") !== (owner || "")) {
        setStatus("只能在当前画布切换同工作流的会话", "error");
        return;
      }
      sessionGenRef.current += 1;
      activeSessionIdRef.current = sid;
      bridge.setCachedSessionSnapshot?.(null);
      const cur = bridge.getSnapshot().composer_state || {};
      const nextState: ComposerStateData = {
        ...cur,
        session_id: sid,
        snapshot_mode: target.replay_config?.privacy_mode || target.privacy_mode || "session",
        attachments: [],
        active_snapshot_id: target.replay_config?.active_snapshot_id || null,
        snapshot_unlock_seed: target.replay_config?.snapshot_unlock_seed,
        context_turn_ids: [],
        context_message_ids: [],
        cached_output_snapshot: null,
      };
      delete nextState.final_snapshot;
      delete nextState.session_snapshot;
      delete nextState.active_snapshot_override;
      bridge.setSnapshot({ composer_state: nextState });
      await loadSessionData(sid);
      if (activeSessionIdRef.current === sid) {
        reportFocus(sid, nextState.snapshot_mode === "final_only" ? "final_only" : "session");
      }
    },
    [activeSid, bridge, sessionsList, setStatus, loadSessionData, reportFocus]
  );

  const handleCreateSession = React.useCallback(async () => {
    try {
      const pid = activeProjectIdRef.current || undefined;
      const res = await xcnApi.createSession("", { project_id: pid });
      const sid = res.session.id;
      deletedSessionIdsRef.current.delete(sid);
      sessionGenRef.current += 1;
      activeSessionIdRef.current = sid;
      bridge.setCachedSessionSnapshot?.(null);
      const cur = bridge.getSnapshot().composer_state || {};
      const nextState: ComposerStateData = {
        ...cur,
        ...(pid ? { project_id: pid } : {}),
        session_id: sid,
        snapshot_mode: "session",
        attachments: [],
        context_turn_ids: [],
        context_message_ids: [],
        cached_output_snapshot: null,
      };
      delete nextState.final_snapshot;
      delete nextState.session_snapshot;
      setSecondaryEngines([]);
      setPrimaryDismissed(false);
      bridge.setSnapshot({ engine: "direct", composer_state: nextState });
      await loadSessionData(sid, { allowCreate: false, projectId: pid });
      showToast(`已新建会话: ${res.session.title}`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : String(err), true);
    }
  }, [bridge, loadSessionData]);

  const handleDeleteSession = React.useCallback(async () => {
    if (!activeSid || deletingSession || deletingSessionRef.current) return;
    deletingSessionRef.current = true;
    setDeletingSession(true);
    const targetSid = activeSid;
    const pidFilter = activeProjectIdRef.current;
    deletedSessionIdsRef.current.add(targetSid);
    sessionGenRef.current += 1;
    sessionReqSeqRef.current += 1;
    try {
      const delRes = await xcnApi.deleteSession(targetSid);
      const listRes = await xcnApi
        .listSessions(pidFilter ? { project_id: pidFilter, include_temporary: true } : undefined)
        .catch(() => ({ ok: true, items: [] as ChatSession[] }));
      const surviving = (listRes.items || []).filter(
        (s) => s.id !== targetSid && !deletedSessionIdsRef.current.has(s.id)
      );
      const nextSid =
        (delRes.next_session_id &&
        delRes.next_session_id !== targetSid &&
        surviving.some((s) => s.id === delRes.next_session_id)
          ? delRes.next_session_id
          : "") ||
        surviving[0]?.id ||
        "";
      if (nextSid) deletedSessionIdsRef.current.delete(nextSid);
      sessionGenRef.current += 1;
      activeSessionIdRef.current = nextSid;
      bridge.setCachedSessionSnapshot?.(null);
      const cur = bridge.getSnapshot().composer_state || {};
      const nextState: ComposerStateData = {
        ...cur,
        session_id: nextSid,
        context_turn_ids: [],
        context_message_ids: [],
        cached_output_snapshot: null,
      };
      delete nextState.final_snapshot;
      delete nextState.session_snapshot;
      setSessionsList(surviving);
      setDeleteSessionOpen(false);
      bridge.setSnapshot({ composer_state: nextState });
      if (nextSid) {
        await loadSessionData(nextSid, { allowCreate: false, projectId: pidFilter });
        if (activeSessionIdRef.current === nextSid) {
          reportFocus(nextSid, nextState.snapshot_mode === "final_only" ? "final_only" : "session");
        }
      } else {
        setActiveSession({ ...DEFAULT_SESSION, id: "", title: "暂无会话", project_id: pidFilter });
        setActiveMessages([]);
        setActiveTurns([]);
        setSessionImages([]);
        setAssembled(null);
      }
      if (typeof window !== "undefined") {
        window.dispatchEvent(
          new CustomEvent("xcn:sessions-changed", {
            detail: { deletedSessionId: targetSid, nextSessionId: nextSid },
          })
        );
      }
      showToast("已删除会话");
    } catch (err) {
      deletedSessionIdsRef.current.delete(targetSid);
      showToast(err instanceof Error ? err.message : String(err), true);
    } finally {
      deletingSessionRef.current = false;
      setDeletingSession(false);
    }
  }, [activeSid, deletingSession, bridge, loadSessionData, reportFocus]);

  const handleExportHandoff = React.useCallback(() => {
    if (isPureFinalMode) {
      showToast("当前为仅最终结果快照，无完整会话可导出", true);
      return;
    }
    const url = xcnApi.getSessionExportHandoffUrl(activeSid);
    const a = document.createElement("a");
    a.href = url;
    a.download = "";
    document.body.appendChild(a);
    a.click();
    a.remove();
    showToast("正在导出会话交接包 (.xcn-session.zip)");
  }, [activeSid, isPureFinalMode]);

  const handleImportHandoffFile = React.useCallback(
    async (file: File) => {
      try {
        const res = await xcnApi.importSessionHandoffZip(file);
        const sid = res.session_id;
        const cur = bridge.getSnapshot().composer_state || {};
        if ((res.session?.project_id || "") !== (cur.project_id || "")) {
          showToast("会话已导入，请在工作台中将它移入当前工作流后再选择。");
          return;
        }
        const nextState: ComposerStateData = {
          ...cur,
          session_id: sid,
          snapshot_mode: "session",
          attachments: [],
          context_turn_ids: [],
          cached_output_snapshot: null,
        };
        delete nextState.final_snapshot;
        delete nextState.session_snapshot;
        if (res.snapshot) {
          bridge.setCachedSessionSnapshot?.(res.snapshot);
        }
        bridge.setSnapshot({ engine: "direct", composer_state: nextState });

        const listRes = await xcnApi.listSessions({
          project_id: activeProjectIdRef.current, include_temporary: true,
        });
        setSessionsList(listRes.items || []);
        if (res.session) setActiveSession(res.session);
        setActiveMessages((res as { messages?: ChatMessage[] }).messages || []);
        setActiveTurns(res.turns || []);
        setSessionImages(res.images || []);
        updateOutputPreview(res.assembled, sid);
        if (!res.snapshot) {
          void refreshCachedSessionSnapshot(sid);
        }
        const missNote = res.stats.missing_attachments
          ? `（${res.stats.missing_attachments} 张附件缺失）`
          : "";
        showToast(
          `已导入会话「${res.session?.title || sid}」（${res.stats.turns_imported} 轮 · ${res.stats.attachments_imported} 张图片）${missNote}`
        );
        setStatus(`已导入交接包：${res.session?.title || sid}`, "ok");
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        showToast(msg, true);
        setStatus(msg, "error");
      }
    },
    [bridge, refreshCachedSessionSnapshot, setStatus, updateOutputPreview]
  );

  const handleOpenWebApp = React.useCallback(() => {
    const qs = new URLSearchParams();
    if (!isPureFinalMode && activeSid && activeSid !== "default") {
      qs.set("session", activeSid);
    }
    if (XCN_TAB_ID) {
      qs.set("sourceTab", XCN_TAB_ID);
    }
    if (bridge.nodeId !== undefined && bridge.nodeId !== null) {
      qs.set("node", String(bridge.nodeId));
    }
    const query = qs.toString();
    const url = query ? `/xcn?${query}` : "/xcn";
    window.open(url, "_blank", "noopener,noreferrer");
  }, [isPureFinalMode, activeSid, bridge.nodeId]);

  const handleOpenStudio = React.useCallback(
    (tab: StudioTabId = "compose") => {
      openStudio(bridge.getBinding(), tab);
    },
    [bridge]
  );

  const handleSlashAction = React.useCallback(
    async (command: string) => {
      if (command === "/studio") handleOpenStudio("compose");
      else if (command === "/library") handleOpenStudio("library");
      else if (command === "/history") handleOpenStudio("history");
      else if (command === "/tags") handleOpenStudio("tags");
      else if (command === "/clear") handlePromptChange("");
      else if (command === "/unload") {
        await xcnApi.unloadVram(true);
        setStatus("🧹 已释放全部显存", "ok");
      }
    },
    [handleOpenStudio, handlePromptChange, setStatus]
  );

  const sessionOptions = React.useMemo(() => {
    if (!activeSid) return sessionsList;
    const hasCurrent = sessionsList.some((s) => s.id === activeSid);
    return hasCurrent ? sessionsList : activeSession.id ? [activeSession, ...sessionsList] : sessionsList;
  }, [sessionsList, activeSid, activeSession]);

  const duplicateSessionTitles = React.useMemo(() => {
    const counts = new Map<string, number>();
    for (const s of sessionOptions) {
      const key = s.title || s.id;
      counts.set(key, (counts.get(key) || 0) + 1);
    }
    return counts;
  }, [sessionOptions]);

  const canDeleteCurrentSession = !isPureFinalMode && Boolean(activeSid);

  const loadNodeSnapshots = React.useCallback(async (sidOverride?: string) => {
    const targetSid = String(sidOverride ?? activeSessionIdRef.current ?? "").trim();
    if (!targetSid || isPureFinalMode) {
      setNodeRunSnapshots([]);
      return;
    }
    const seq = ++nodeSnapshotLoadSeqRef.current;
    try {
      const res = await xcnApi.listSessionRunSnapshots(targetSid, 20);
      if (nodeSnapshotLoadSeqRef.current === seq && activeSessionIdRef.current === targetSid) {
        setNodeRunSnapshots(res.items || []);
      }
    } catch {
      // ignore offline
    }
  }, [isPureFinalMode]);

  React.useEffect(() => {
    setLiveTrialOverlay(null);
    if (!activeSid || isPureFinalMode) {
      setNodeRunSnapshots([]);
      return;
    }
    setNodeRunSnapshots([]);
    void loadNodeSnapshots(activeSid);
  }, [activeSid, isPureFinalMode, loadNodeSnapshots]);

  React.useEffect(() => {
    const onSnapEv = (ev: Event) => {
      const detail = (ev as CustomEvent<{ session_id?: string }>).detail || {};
      const evSid = String(detail.session_id || "").trim();
      if (!evSid || evSid === activeSessionIdRef.current) {
        void loadNodeSnapshots(activeSessionIdRef.current);
      }
    };
    window.addEventListener("xcn:snapshot-updated", onSnapEv);
    return () => window.removeEventListener("xcn:snapshot-updated", onSnapEv);
  }, [loadNodeSnapshots]);

  const activeNodeSnapshotRef: number | null = React.useMemo(() => {
    const raw =
      activeSession.replay_config?.active_snapshot_id ??
      composerState.active_snapshot_id;
    if (typeof raw === "number" && raw > 0) return raw;
    return null;
  }, [activeSession.replay_config?.active_snapshot_id, composerState.active_snapshot_id]);

  const nodeSnapshotUnlockSeed = Boolean(
    activeNodeSnapshotRef !== null &&
      (activeSession.replay_config?.snapshot_unlock_seed ?? composerState.snapshot_unlock_seed)
  );

  const selectedNodeSnapshot = React.useMemo<RunSnapshotItem | null>(() => {
    if (activeNodeSnapshotRef === null) return null;
    return nodeRunSnapshots.find((s) => s.id === activeNodeSnapshotRef && s.session_id === activeSid) || null;
  }, [activeNodeSnapshotRef, nodeRunSnapshots, activeSid]);

  const latestNodeSnapshot = React.useMemo<RunSnapshotItem | null>(
    () => findLatestRunSnapshot(nodeRunSnapshots.filter((s) => s.session_id === activeSid)),
    [nodeRunSnapshots, activeSid]
  );

  const nodeSeedNum = Number(snap.seed || 0);
  const latestNodeSnapSyncKey = latestNodeSnapshot
    ? `${latestNodeSnapshot.id}:${latestNodeSnapshot.status}:${latestNodeSnapshot.cached_from_prev ? 1 : 0}:${latestNodeSnapshot.replayed_messages?.length || 0}`
    : "";
  const prevLatestNodeSnapKeyRef = React.useRef<string>("");
  React.useEffect(() => {
    if (latestNodeSnapshot && liveTrialOverlay) {
      const snapStart = Math.max(
        Number(latestNodeSnapshot.started_at || 0),
        Number(latestNodeSnapshot.created_at || 0)
      );
      if (snapStart >= liveTrialOverlay.createdAt - 0.5) {
        setLiveTrialOverlay(null);
      }
    }
    if (!activeSid || isPureFinalMode || selectedNodeSnapshot) return;
    if (latestNodeSnapSyncKey === prevLatestNodeSnapKeyRef.current) return;
    prevLatestNodeSnapKeyRef.current = latestNodeSnapSyncKey;
    if (
      latestNodeSnapshot &&
      latestNodeSnapshot.status === "running" &&
      latestNodeSnapshot.cached_from_prev &&
      (!latestNodeSnapshot.replayed_messages || latestNodeSnapshot.replayed_messages.length === 0)
    ) {
      return;
    }
    void refreshAssemblyOnly(activeSid);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [latestNodeSnapSyncKey, activeSid, isPureFinalMode, selectedNodeSnapshot]);

  const effectiveNodeTrialOverlay = React.useMemo<LiveTrialOverlay | null>(() => {
    if (selectedNodeSnapshot || !activeSid) return null;
    if (
      liveTrialOverlay &&
      liveTrialOverlay.sessionId === activeSid &&
      liveTrialOverlay.seed === nodeSeedNum
    ) {
      return liveTrialOverlay;
    }
    if (
      assembled?.trial_cached &&
      assembled.trial_seed === nodeSeedNum &&
      Array.isArray(assembled.trial_replayed_messages) &&
      assembled.trial_replayed_messages.length > 0
    ) {
      return {
        sessionId: activeSid,
        seed: nodeSeedNum,
        replayedMessages: assembled.trial_replayed_messages,
        replayedSeqs: assembled.trial_replayed_seqs || [],
        createdAt: 0,
      };
    }
    return null;
  }, [selectedNodeSnapshot, activeSid, liveTrialOverlay, nodeSeedNum, assembled]);

  const displayMessages = React.useMemo(
    () =>
      selectedNodeSnapshot
        ? buildSnapshotDisplayMessages(selectedNodeSnapshot, activeMessages)
        : buildLiveSessionDisplayMessages(activeMessages, latestNodeSnapshot, effectiveNodeTrialOverlay),
    [selectedNodeSnapshot, activeMessages, latestNodeSnapshot, effectiveNodeTrialOverlay]
  );
  displayMessagesRef.current = displayMessages;

  const runtime = useXcnAssistantRuntime({
    messages: displayMessages,
    isRunning: selectedNodeSnapshot ? false : isRunning,
    prompt: snap.prompt || "",
    onPromptChange: handlePromptChange,
    onSend: handleSendTurn,
    onDeleteMessage: selectedNodeSnapshot ? undefined : handleDeleteMessage,
    onEditMessage: selectedNodeSnapshot
      ? undefined
      : async (messageId, nextText) => {
          await handleUpdateMessage(messageId, { text: nextText });
        },
  });

  const fixedNodeResolvedOutputs = React.useMemo<ResolvedOutput[] | undefined>(() => {
    if (
      !selectedNodeSnapshot ||
      !Array.isArray(selectedNodeSnapshot.outputs) ||
      selectedNodeSnapshot.outputs.length === 0
    ) {
      return undefined;
    }
    return selectedNodeSnapshot.outputs
      .filter((o): o is Record<string, unknown> => Boolean(o && typeof o === "object"))
      .map((o, idx) => {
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
  }, [selectedNodeSnapshot]);

  const liveNodeResolvedOutputs = React.useMemo<ResolvedOutput[] | undefined>(
    () =>
      selectedNodeSnapshot
        ? undefined
        : resolveLiveOutputsWithSnapshot(assembled, latestNodeSnapshot, activeSession.updated_at, {
            trialActive: Boolean(effectiveNodeTrialOverlay),
          }),
    [selectedNodeSnapshot, assembled, latestNodeSnapshot, activeSession.updated_at, effectiveNodeTrialOverlay]
  );

  const handlePinNodeSnapshotEcho = React.useCallback(
    async (targetSnap: RunSnapshotItem, mediaIdx: number) => {
      try {
        await xcnApi.pinSnapshotEchoToSession(targetSnap.id, mediaIdx);
        showToast("已保存到当前会话");
        await loadSessionData(targetSnap.session_id);
      } catch (err) {
        showToast(err instanceof Error ? err.message : "保存回流失败", true);
      }
    },
    [loadSessionData]
  );

  const handleSetNodeSnapshotFix = React.useCallback(
    async (snapRef: number | null, unlockSeed: boolean) => {
      if (!activeSid || snapshotFixBusy) return;
      const effUnlock = snapRef !== null ? Boolean(unlockSeed) : false;
      setSnapshotFixBusy(true);
      try {
        const cur = bridge.getSnapshot().composer_state || {};
        const nextCstate: ComposerStateData = { ...cur };
        if (snapRef === null) {
          delete nextCstate.active_snapshot_id;
          delete nextCstate.snapshot_unlock_seed;
        } else {
          nextCstate.active_snapshot_id = snapRef;
          nextCstate.snapshot_unlock_seed = effUnlock;
        }
        bridge.setSnapshot({ composer_state: nextCstate });

        const res = await xcnApi.updateSession(activeSid, {
          replay_config: {
            active_snapshot_id: snapRef,
            snapshot_unlock_seed: effUnlock,
          },
        });
        if (res.session) {
          setActiveSession(res.session);
        }
        if (snapRef === null) {
          setStatus("已切回实时会话模式", "ok");
        } else {
          setStatus(
            effUnlock ? `已固定快照 #${snapRef}（单独解锁种子）` : `已固定复现快照 #${snapRef}`,
            "ok"
          );
        }
      } catch (err) {
        showToast(err instanceof Error ? err.message : "切换快照复现状态失败", true);
      } finally {
        setSnapshotFixBusy(false);
      }
    },
    [activeSid, snapshotFixBusy, bridge, setStatus]
  );

  const handleNodeQuickTrial = React.useCallback(async () => {
    if (!activeSid || snapshotFixBusy) return;
    setSnapshotFixBusy(true);
    try {
      const curSnap = bridge.getSnapshot();
      const targetSeed = Number(curSnap.seed || 0);
      const res = await xcnApi.runSessionTrial(activeSid, {
        seed: targetSeed,
        composer_state: curSnap.composer_state,
      });
      if (Array.isArray(res.replayed_messages) && res.replayed_messages.length > 0) {
        setLiveTrialOverlay({
          sessionId: activeSid,
          seed: targetSeed,
          replayedMessages: res.replayed_messages,
          replayedSeqs: res.replayed_seqs || [],
          createdAt: Date.now() / 1000,
        });
      } else {
        setLiveTrialOverlay(null);
      }
      if (res.assembled) {
        updateOutputPreview(res.assembled, activeSid);
      }
      setSnapshotPickerOpen(false);
      setStatus(`试算完成（seed ${targetSeed}）`, "ok");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "试算失败", true);
    } finally {
      setSnapshotFixBusy(false);
    }
  }, [activeSid, snapshotFixBusy, bridge, updateOutputPreview, setStatus]);

  const totalNodeSnapCount = nodeRunSnapshots.length;

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-1.5 text-foreground">
      <input
        ref={handoffImportInputRef}
        type="file"
        accept=".zip,.xcn-session.zip"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void handleImportHandoffFile(f);
          e.target.value = "";
        }}
      />

      {/* Top Bar: Project Badge + Project-scoped Session Selector + New Session + Open Studio */}
      <div className="flex flex-wrap items-center justify-between gap-1.5 rounded-xl border border-border bg-card px-2 py-1.5">
        <div className="flex min-w-0 flex-wrap items-center gap-1">
          {activeProject && (
            <span
              title={
                activeProject.is_temporary
                  ? `临时工作流「${activeProject.name}」：重启 ComfyUI 后消失，保存工作流后自动保留`
                  : `当前工作流：${activeProject.workflow_key}`
              }
              className={cn(
                "inline-flex h-6.5 max-w-[124px] shrink-0 items-center gap-1 overflow-hidden rounded-md border px-2 text-[11px] font-medium",
                activeProject.disconnected
                  ? "border-destructive/40 bg-destructive/12 text-destructive"
                  : activeProject.is_temporary
                  ? "border-warning/35 bg-warning/10 text-warning"
                  : "border-border bg-secondary/70 text-secondary-foreground"
              )}
            >
              {activeProject.is_temporary && <Clock className="h-3 w-3 shrink-0" />}
              <span className="min-w-0 flex-1 truncate">{activeProject.name}</span>
            </span>
          )}
          <Select
            value={isPureFinalMode ? "" : activeSid}
            onValueChange={(v) => void handleSwitchSession(v)}
          >
            <SelectTrigger
              className="h-6.5 w-[144px] px-2 text-[11px]"
              aria-label="切换当前工作流会话"
            >
              <SelectValue placeholder={isPureFinalMode ? "仅存结果" : "暂无会话"} />
            </SelectTrigger>
            <SelectContent container={portalContainer}>
              {sessionOptions.map((s) => {
                const baseTitle = s.alias ? `${s.title} (@${s.alias})` : s.title;
                const dup = (duplicateSessionTitles.get(s.title || s.id) || 0) > 1;
                return (
                  <SelectItem key={s.id} value={s.id}>
                    {baseTitle}
                    {dup ? ` [${s.id.slice(0, 10)}]` : ""} ({s.message_count ?? s.turn_count ?? 0})
                  </SelectItem>
                );
              })}
            </SelectContent>
          </Select>

          {!isPureFinalMode && Boolean(activeSid) && (
            <Popover
              open={snapshotPickerOpen}
              onOpenChange={(open) => {
                setSnapshotPickerOpen(open);
                if (open) void loadNodeSnapshots(activeSid);
              }}
            >
              <PopoverTrigger asChild>
                <Button
                  size="xs"
                  variant={activeNodeSnapshotRef !== null ? "secondary" : "outline"}
                  disabled={snapshotFixBusy}
                  title={
                    activeNodeSnapshotRef !== null
                      ? `当前使用快照 #${activeNodeSnapshotRef}${
                          nodeSnapshotUnlockSeed ? "（新种子）" : ""
                        }，点击切换`
                      : "切换此会话的历史快照（默认：实时会话）"
                  }
                  className={cn(
                    "h-6.5 gap-1 px-1.5 text-[10.5px]",
                    activeNodeSnapshotRef !== null &&
                      (nodeSnapshotUnlockSeed
                        ? "border-warning/50 text-warning"
                        : "border-primary/50 text-primary")
                  )}
                >
                  {snapshotFixBusy ? (
                    <Loader2 className="h-3 w-3 motion-safe:animate-spin" />
                  ) : activeNodeSnapshotRef !== null ? (
                    nodeSnapshotUnlockSeed ? (
                      <Unlock className="h-3 w-3" />
                    ) : (
                      <Lock className="h-3 w-3" />
                    )
                  ) : (
                    <History className="h-3 w-3 text-muted-foreground" />
                  )}
                  <span className="max-w-[78px] truncate font-mono tabular-nums">
                    {activeNodeSnapshotRef === null
                      ? totalNodeSnapCount > 0
                        ? `实时 (${totalNodeSnapCount})`
                        : "实时"
                      : `#${activeNodeSnapshotRef}`}
                  </span>
                </Button>
              </PopoverTrigger>
              <PopoverContent
                container={portalContainer}
                align="start"
                className="w-64 space-y-2 p-2 text-xs"
                onPointerDown={(e) => e.stopPropagation()}
                onWheel={(e) => e.stopPropagation()}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] font-semibold text-foreground">执行来源 / 快照复现</span>
                  <Button
                    size="xs"
                    variant="outline"
                    disabled={snapshotFixBusy}
                    onClick={() => void handleNodeQuickTrial()}
                    title="按当前种子试算输出，运行时直接使用此结果"
                    className="h-6 gap-1 px-1.5 text-[10.5px]"
                  >
                    <Dices className="h-3 w-3 text-warning" />
                    试算
                  </Button>
                </div>

                {activeNodeSnapshotRef !== null && (
                  <label
                    className="flex cursor-pointer items-center justify-between gap-2 rounded-md border border-border bg-secondary/40 px-2 py-1.5 text-[11px] select-none"
                    title="开启后：保持快照提示词不变，仅使用新随机种子（下游 KSampler 连线自本节点 seed 口时生效）"
                  >
                    <span className="font-medium text-foreground">单独解锁种子</span>
                    <Switch
                      checked={nodeSnapshotUnlockSeed}
                      disabled={snapshotFixBusy}
                      aria-label="节点单独解锁种子"
                      onCheckedChange={(checked) =>
                        void handleSetNodeSnapshotFix(activeNodeSnapshotRef, Boolean(checked))
                      }
                    />
                  </label>
                )}

                <div className="max-h-56 space-y-1 overflow-y-auto pr-0.5">
                  <button
                    type="button"
                    onClick={() => {
                      setSnapshotPickerOpen(false);
                      void handleSetNodeSnapshotFix(null, false);
                    }}
                    className={cn(
                      "flex w-full items-center justify-between gap-2 rounded-md px-2 py-1.5 text-left text-[11px] transition-colors",
                      activeNodeSnapshotRef === null
                        ? "bg-primary/15 font-medium text-foreground ring-1 ring-primary/40"
                        : "text-muted-foreground hover:bg-accent hover:text-foreground"
                    )}
                  >
                    <span>实时会话（动态重放）</span>
                    {activeNodeSnapshotRef === null && (
                      <span className="text-[10px] text-primary">当前</span>
                    )}
                  </button>

                  {nodeRunSnapshots.map((sn) => {
                    const isPicked = activeNodeSnapshotRef === sn.id;
                    const firstImg = (sn.echo_media || []).find(
                      (m) => m.media_type !== "video" && !/\.(mp4|webm|mov|mkv)$/i.test(m.filename || "")
                    );
                    return (
                      <button
                        key={sn.id}
                        type="button"
                        disabled={sn.status !== "completed" || sn.session_id !== activeSid}
                        onClick={() => {
                          setSnapshotPickerOpen(false);
                          void handleSetNodeSnapshotFix(
                            sn.id,
                            isPicked ? nodeSnapshotUnlockSeed : false
                          );
                        }}
                        className={cn(
                          "flex w-full items-center justify-between gap-2 rounded-md px-2 py-1.5 text-left text-[11px] transition-colors",
                          isPicked
                            ? "bg-primary/15 font-medium text-foreground ring-1 ring-primary/40"
                            : "text-muted-foreground hover:bg-accent hover:text-foreground"
                        )}
                      >
                        <span className="inline-flex min-w-0 items-center gap-1.5 truncate">
                          <span
                            className={cn(
                              "h-1.5 w-1.5 shrink-0 rounded-full",
                              sn.status === "error"
                                ? "bg-destructive"
                                : sn.status === "running"
                                ? "bg-primary animate-pulse"
                                : "bg-success"
                            )}
                          />
                          <span className="font-mono">#{sn.id}</span>
                          {sn.pinned && <Pin className="h-2.5 w-2.5 text-primary" />}
                          <span className="truncate font-mono text-[10px] opacity-80 tabular-nums">
                            s:{sn.seed}
                          </span>
                        </span>
                        {firstImg && (
                          <img
                            src={firstImg.url}
                            alt=""
                            className="h-4 w-4 shrink-0 rounded-[3px] border border-border object-cover"
                          />
                        )}
                      </button>
                    );
                  })}

                  {nodeRunSnapshots.length === 0 && (
                    <div className="px-2 py-1.5 text-[10.5px] text-muted-foreground">
                      暂无快照，运行工作流后自动记录
                    </div>
                  )}
                </div>
              </PopoverContent>
            </Popover>
          )}

          <Button
            size="xs"
            variant="outline"
            onClick={() => void handleCreateSession()}
            title="新建空白聊天会话（旧会话保留在本地列表中）"
            className="h-6.5 px-1.5 text-[10.5px]"
          >
            <Plus className="h-3 w-3" />
            新会话
          </Button>

          <Popover open={deleteSessionOpen} onOpenChange={(open) => { if (!deletingSession) setDeleteSessionOpen(open); }}>
            <PopoverTrigger asChild>
              <Button
                size="xs"
                variant="ghost"
                disabled={!canDeleteCurrentSession || deletingSession}
                title={canDeleteCurrentSession ? "删除当前会话" : "至少保留 1 个会话"}
                aria-label="删除当前会话"
                className="h-6.5 w-6.5 p-0 text-muted-foreground hover:text-destructive disabled:opacity-40"
              >
                <Trash2 className="h-3 w-3" />
              </Button>
            </PopoverTrigger>
            <PopoverContent
              container={portalContainer}
              align="start"
              className="w-60 space-y-2 p-2.5 text-xs"
              onPointerDown={(e) => e.stopPropagation()}
            >
              <div className="font-semibold text-foreground">删除当前会话？</div>
              <p className="m-0 text-[11px] text-muted-foreground">
                将永久删除「{activeSession.title || activeSid}」及其全部消息与运行快照。
              </p>
              <div className="flex justify-end gap-1.5">
                <Button size="xs" variant="ghost" disabled={deletingSession} onClick={() => setDeleteSessionOpen(false)}>
                  取消
                </Button>
                <Button size="xs" variant="destructive" disabled={deletingSession} onClick={() => void handleDeleteSession()}>
                  {deletingSession ? "删除中…" : "确认删除"}
                </Button>
              </div>
            </PopoverContent>
          </Popover>

          <Button
            size="xs"
            variant="ghost"
            onClick={handleExportHandoff}
            disabled={isPureFinalMode}
            title="导出完整会话包（含全部消息、输出配置与图片）"
            aria-label="导出会话包"
            className="h-6.5 w-6.5 p-0 text-muted-foreground hover:text-foreground"
          >
            <Download className="h-3 w-3" />
          </Button>

          <Button
            size="xs"
            variant="ghost"
            onClick={() => handoffImportInputRef.current?.click()}
            title="导入会话包（还原完整消息、输出配置与图片）"
            aria-label="导入会话包"
            className="h-6.5 w-6.5 p-0 text-muted-foreground hover:text-foreground"
          >
            <Upload className="h-3 w-3" />
          </Button>

          {isPureFinalMode && (
            <Badge
              variant="secondary"
              className="h-5.5 gap-1 px-1.5 text-[10px]"
              title="仅存结果：只保留本次最终输出，不含历史对话与草稿"
            >
              <Lock className="h-2.5 w-2.5" />
              仅存结果
            </Badge>
          )}

          {composerState.rules_enabled && (
            <Button
              size="xs"
              variant="outline"
              onClick={() => handleOpenStudio("rules")}
              className="h-6 gap-1.5 px-2 text-[10.5px]"
              title="已启用整词清洗规则，点击管理"
            >
              <span className="h-1.5 w-1.5 rounded-full bg-success" aria-hidden="true" />
              清洗
            </Button>
          )}
        </div>

        <div className="flex items-center gap-1">
          <Button
            size="xs"
            variant="outline"
            onClick={handleOpenWebApp}
            title="在新标签页打开独立 Web APP 工作台面板"
            className="h-6.5 px-2 text-[11px]"
          >
            <ExternalLink className="h-3 w-3" />
            Web APP
          </Button>
          <Button
            size="xs"
            variant="outline"
            onClick={() => handleOpenStudio("compose")}
            title="打开提示词工作台（提示词库、历史、标签词典、随机词表与角色设置）"
            className="h-6.5 px-2 text-[11px]"
          >
            <SlidersHorizontal className="h-3 w-3" />
            工作台
          </Button>
        </div>
      </div>

      {isPureFinalMode ? (
        <div className="flex min-h-0 flex-1 flex-col gap-2 rounded-xl border border-border bg-card p-3">
          <div className="flex items-center justify-between gap-2">
            <div className="text-xs font-medium text-foreground">
              仅存结果快照
            </div>
            <div className="flex items-center gap-1.5">
              <Button
                size="xs"
                variant="outline"
                onClick={() => {
                  const text = String(composerState.final_snapshot?.prompt || "");
                  if (!text) return;
                  navigator.clipboard?.writeText(text);
                  showToast("已复制最终结果");
                }}
              >
                <Copy className="h-3 w-3" />
                复制
              </Button>
              <Button size="xs" variant="default" onClick={() => void handleCreateSession()}>
                <Plus className="h-3 w-3" />
                新建会话
              </Button>
            </div>
          </div>
          <p className="text-[11px] text-muted-foreground">
            此工作流仅保存本次最终输出，不含历史对话、草稿与拼接过程。直接运行即可复现相同结果。
          </p>
          <div className="min-h-[120px] flex-1 space-y-2 overflow-y-auto">
            {Array.isArray(composerState.final_snapshot?.outputs) &&
            composerState.final_snapshot.outputs.length > 0 ? (
              composerState.final_snapshot.outputs.map((entry, idx) => (
                <div
                  key={`${entry.id}_${idx}`}
                  className="rounded-lg border border-border bg-background p-2"
                >
                  <div className="mb-1 flex items-center justify-between gap-2 text-[10.5px]">
                    <span className="font-semibold text-foreground">
                      #{idx + 1} {entry.name}{" "}
                      <span className="text-muted-foreground">
                        （{entry.kind === "image" ? "图片" : "文本"}）
                      </span>
                    </span>
                    {entry.kind === "string" && entry.value && (
                      <button
                        type="button"
                        onClick={() => {
                          navigator.clipboard?.writeText(String(entry.value || ""));
                          showToast(`已复制「${entry.name}」`);
                        }}
                        className="text-muted-foreground hover:text-foreground"
                      >
                        复制
                      </button>
                    )}
                  </div>
                  <div className="whitespace-pre-wrap break-words font-mono text-[11px] leading-relaxed text-foreground/95 select-text">
                    {entry.kind === "image"
                      ? "（仅存结果不包含原图文件，请重新选图或导入会话包）"
                      : entry.value || "(空)"}
                  </div>
                </div>
              ))
            ) : (
              <div className="min-h-[120px] whitespace-pre-wrap break-words rounded-lg border border-border bg-background p-2.5 font-mono text-[11px] leading-relaxed text-foreground/95 select-text">
                {composerState.final_snapshot?.prompt || "(空)"}
              </div>
            )}
          </div>
        </div>
      ) : (
        <>
          {activeNodeSnapshotRef !== null && (
            <div
              className={cn(
                "flex flex-wrap items-center justify-between gap-1.5 rounded-lg border px-2 py-1 text-[11px]",
                nodeSnapshotUnlockSeed
                  ? "border-warning/45 bg-warning/10"
                  : "border-primary/40 bg-primary/8"
              )}
            >
              <span className="inline-flex min-w-0 items-center gap-1.5 font-medium text-foreground">
                {nodeSnapshotUnlockSeed ? (
                  <Unlock className="h-3 w-3 shrink-0 text-warning" />
                ) : (
                  <Lock className="h-3 w-3 shrink-0 text-primary" />
                )}
                <span className="truncate">复现快照 #{activeNodeSnapshotRef}</span>
                {selectedNodeSnapshot && (
                  <span className="font-mono text-[10px] text-muted-foreground tabular-nums">
                    {nodeSnapshotUnlockSeed ? "· 换新种子" : `· seed ${selectedNodeSnapshot.seed}`}
                  </span>
                )}
              </span>
              <div className="flex shrink-0 items-center gap-2">
                <label className="inline-flex cursor-pointer items-center gap-1 text-[10.5px] text-foreground select-none">
                  <Switch
                    checked={nodeSnapshotUnlockSeed}
                    disabled={snapshotFixBusy}
                    aria-label="单独解锁种子"
                    onCheckedChange={(checked) =>
                      void handleSetNodeSnapshotFix(activeNodeSnapshotRef, Boolean(checked))
                    }
                  />
                  <span>解锁种子</span>
                </label>
                <Button
                  size="xs"
                  variant="ghost"
                  disabled={snapshotFixBusy}
                  onClick={() => void handleSetNodeSnapshotFix(null, false)}
                  className="h-5 px-1.5 text-[10.5px] text-muted-foreground hover:text-foreground"
                >
                  返回实时
                </Button>
              </div>
            </div>
          )}

          {/* Output Patchbay (Compact Port Strip + Replay Overview + Collapsible Inspector) */}
          <OutputPatchbay
            layout="inline"
            outputs={sessionOutputs}
            resolvedOutputs={fixedNodeResolvedOutputs ?? liveNodeResolvedOutputs}
            activeOutputId={activeOutputId}
            onSelectOutput={setActiveOutputId}
            onChangeOutputs={(nextOutputs, meta) => void handleCommitOutputs(nextOutputs, meta)}
            canUndoOutputs={outputUndoStack.length > 0}
            onUndoOutputs={handleUndoOutputs}
            turns={activeTurns}
            messages={displayMessages}
            replaySummary={selectedNodeSnapshot ? null : assembled?.replay_summary || null}
            onLockAllMessages={handleLockAllMessages}
            sessionImages={sessionImages}
            wiredImageName={wiredImageName}
            onUploadImageForOutput={handleUploadImageForOutput}
            canvasPorts={canvasPorts}
            onAdoptExtraCanvasSlot={handleAdoptExtraCanvasSlot}
            onRemoveExtraCanvasSlot={handleRemoveExtraCanvasSlot}
            draftPrompt={snap.prompt || ""}
            joinMode={activeSession.join_mode}
            onFocusTurn={(msgId) => {
              setHighlightedMessageId(msgId);
              window.setTimeout(() => setHighlightedMessageId(null), 1100);
            }}
            portalContainer={portalContainer}
          />

          {/* Chat Timeline + Highlight-to-Capsule + Unified Prompt Composer */}
          <AssistantRuntimeProvider runtime={runtime}>
            <ChatTimeline
              compact
              messages={displayMessages}
              readOnly={Boolean(selectedNodeSnapshot)}
              onPinSnapshotEcho={
                selectedNodeSnapshot
                  ? (mediaIdx) => handlePinNodeSnapshotEcho(selectedNodeSnapshot, mediaIdx)
                  : latestNodeSnapshot
                  ? (mediaIdx) => handlePinNodeSnapshotEcho(latestNodeSnapshot, mediaIdx)
                  : undefined
              }
              emptyHint={
                selectedNodeSnapshot?.status === "running"
                  ? "正在运行，生成结果会自动显示在这里…"
                  : "该快照暂无可展示的对话消息"
              }
              highlightedMessageId={highlightedMessageId}
              dependencyNotices={
                selectedNodeSnapshot ? {} : assembled?.replay_summary?.dependency_notices || {}
              }
              referencedMessageIds={referencedMessageIds}
              onUpdateMessage={async (messageId, patch) => {
                await handleUpdateMessage(messageId, patch);
              }}
              onStarMessage={handleStarMessage}
              onDeleteMessage={handleDeleteMessage}
              onRetryMessage={handleRetryMessage}
              onQuoteMessage={handleQuoteMessage}
              onReuseImage={handleReuseImage}
              onExportImageOutput={handleExportImageOutput}
              targetStringOutputName={targetStringOutput?.name || "prompt"}
              pinnedMessageIdsInTarget={pinnedMessageIdsInTarget}
              onTogglePinToTarget={handleTogglePinToTarget}
              onCreateOutputFromMessage={handleCreateOutputFromMessage}
              onAddHighlightSnippet={selectedNodeSnapshot ? undefined : handleAddHighlightSnippet}
              defaultFallbackPolicy={cachedConfig?.replay?.default_fallback_policy ?? "fallback_to_cache"}
              portalContainer={portalContainer}
              className="min-h-[120px] flex-1"
            />

            {selectedNodeSnapshot ? (
              <div className="shrink-0 rounded-xl border border-border bg-card px-2.5 py-1.5 text-[10.5px] text-muted-foreground">
                已锁定复现快照 #{selectedNodeSnapshot.id}，点击上方「返回实时」可恢复会话编辑。
              </div>
            ) : (
              <PromptComposer
                compact
                prompt={snap.prompt || ""}
                onPromptChange={handlePromptChange}
                engine={String(snap.engine || "direct")}
                onEngineChange={handleEngineChange}
                secondaryEngines={secondaryEngines}
                onSecondaryEnginesChange={setSecondaryEngines}
                primaryDismissed={primaryDismissed}
                onPrimaryDismissedChange={setPrimaryDismissed}
                attachments={composerState.attachments || []}
                onAttachmentsChange={handleAttachmentsChange}
                onUploadFiles={handleUploadFiles}
                sessionImages={sessionImages}
                wiredImageName={wiredImageName}
                onPullWiredImage={handlePullWiredImage}
                useContext={composerState.use_context !== false}
                onUseContextChange={(next) => {
                  const cur = bridge.getSnapshot().composer_state || {};
                  bridge.setSnapshot({ composer_state: { ...cur, use_context: next } });
                }}
                contextMessageIds={
                  composerState.context_message_ids || composerState.context_turn_ids || []
                }
                onContextMessageIdsChange={(nextIds) => {
                  const cur = bridge.getSnapshot().composer_state || {};
                  bridge.setSnapshot({
                    composer_state: {
                      ...cur,
                      context_message_ids: nextIds,
                      context_turn_ids: nextIds,
                    },
                  });
                }}
                messages={activeMessages}
                skills={skills}
                {...catalogSources}
                autocompleteSettings={cachedConfig?.autocomplete}
                isRunning={isRunning}
                onSend={handleSendTurn}
                onStop={handleStopGeneration}
                onSendToAssembly={handleSendDraftToAssembly}
                activeOutputName={targetStringOutput?.name || "prompt"}
                onSlashAction={handleSlashAction}
                onOpenStudioTab={handleOpenStudio}
                portalContainer={portalContainer}
              />
            )}
          </AssistantRuntimeProvider>
        </>
      )}

      {/* Compact Bottom Status Line */}
      <div
        className={cn(
          "truncate px-1 text-[10.5px]",
          statusTone === "error"
            ? "text-destructive"
            : statusTone === "ok"
            ? "text-success"
            : "text-muted-foreground"
        )}
      >
        {statusMsg}
      </div>
    </div>
  );
};
