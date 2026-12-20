import type { SessionRunDraft } from "@/lib/comfy-runtime";
import * as React from "react";
import {
  Check,
  Clock,
  Dices,
  Download,
  Loader2,
  Lock,
  Pencil,
  Play,
  Plus,
  Save,
  Trash2,
  Unlock,
  Upload,
  X,
} from "lucide-react";
import {
  showToast,
  xcnApi,
  type AssembledOutput,
  type AttachmentMeta,
  type ChatMessage,
  type ChatSession,
  type ChatTurn,
  type FinalOutputSnapshotEntry,
  type InputBinding,
  type LifecycleStatus,
  type LlmModelInfo,
  type OutputSpec,
  type ProcessorSpecInfo,
  type ResolvedOutput,
  type RunSnapshotItem,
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
import { AssistantRuntimeProvider, useXcnAssistantRuntime } from "@/runtime/useXcnAssistantRuntime";
import { ChatTimeline, type HighlightSnippetPayload, type RetryMessageOptions } from "@/components/composer/ChatTimeline";
import { PromptComposer, type StudioTabId } from "@/components/composer/PromptComposer";
import { OutputPatchbay } from "@/components/assembly/OutputPatchbay";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import {
  ResizableHandle,
  ResizablePanel,
  ResizablePanelGroup,
  useDefaultLayout,
} from "@/components/ui/resizable";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { SnapshotControlBar } from "./SnapshotInspectView";
import {
  buildLiveSessionDisplayMessages,
  buildSnapshotDisplayMessages,
  resolveLiveOutputsWithSnapshot,
  type LiveTrialOverlay,
} from "@/lib/snapshot-messages";
import type { CanvasPortInfo, ComposerStateData, NodeBinding } from "./StudioDialog";
import {
  MAX_SEED,
  generateRandomSeed,
  normalizeSeedControlMode,
  type SeedControlMode,
} from "@/lib/comfy-runtime";

export interface PendingComposerInsert {
  seq: number;
  text: string;
  mode: "append" | "replace";
}

export interface ComposeTabProps {
  active: boolean;
  portalContainer?: HTMLElement | null;
  binding: NodeBinding | null;
  runDraftRef: React.RefObject<SessionRunDraft | null>;
  openTick: number;
  config: XcnConfig | null;
  skills: SkillItem[];
  llmModels: LlmModelInfo[];
  taggerModels: TaggerModelInfo[];
  processors?: ProcessorSpecInfo[];
  tagCount?: number;
  pendingInsert: PendingComposerInsert | null;
  onConsumePendingInsert: (seq: number) => void;
  onSwitchTab: (tab: StudioTabId) => void;
  onLifecycleUpdate?: (lifecycle: LifecycleStatus) => void;
  onMetaChanged?: () => void;
  externalSessionEvent?: {
    tick: number;
    sessionId?: string;
    reason?: string;
    nextSessionId?: string;
  } | null;
  initialSessionId?: string;
  selectedSessionId?: string;
  activeProject?: WorkflowProject | null;
  selectedSnapshot?: RunSnapshotItem | null;
  latestSnapshot?: RunSnapshotItem | null;
  snapshotUnlockSeed?: boolean;
  snapshotActionBusy?: boolean;
  canRunSelectedSnapshot?: boolean;
  runSnapshotBusy?: boolean;
  seed: number;
  seedControl: SeedControlMode;
  outputPaneOpen?: boolean;
  onSeedChange: (nextSeed: number) => void;
  onSeedControlChange: (nextMode: SeedControlMode) => void;
  onRunSelectedSnapshot?: () => Promise<void> | void;
  onToggleSnapshotUnlockSeed?: (nextUnlock: boolean) => void;
  onExitSnapshotFix?: () => void;
  onToggleSelectedSnapshotPin?: () => Promise<void> | void;
  onApplySelectedSnapshot?: () => Promise<void> | void;
  onForkSelectedSnapshot?: () => Promise<void> | void;
  onDeleteSelectedSnapshot?: () => Promise<void> | void;
  onPinSelectedSnapshotEcho?: (mediaIdx: number) => Promise<void> | void;
  onPinLatestSnapshotEcho?: (mediaIdx: number) => Promise<void> | void;
  onActiveSessionChange?: (sessionId: string) => void;
  onSessionsChanged?: () => void;
  onSelectExternalSession?: (session: ChatSession) => void;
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

export const ComposeTab: React.FC<ComposeTabProps> = ({
  active,
  portalContainer,
  binding: hostBinding,
  runDraftRef,
  openTick,
  config,
  skills,
  llmModels,
  taggerModels,
  processors,
  tagCount,
  pendingInsert,
  onConsumePendingInsert,
  onSwitchTab,
  onLifecycleUpdate,
  onMetaChanged,
  externalSessionEvent,
  initialSessionId,
  selectedSessionId,
  activeProject,
  selectedSnapshot = null,
  latestSnapshot = null,
  snapshotUnlockSeed = false,
  snapshotActionBusy = false,
  canRunSelectedSnapshot = true,
  runSnapshotBusy = false,
  seed,
  seedControl,
  outputPaneOpen = true,
  onSeedChange,
  onSeedControlChange,
  onRunSelectedSnapshot,
  onToggleSnapshotUnlockSeed,
  onExitSnapshotFix,
  onToggleSelectedSnapshotPin,
  onApplySelectedSnapshot,
  onForkSelectedSnapshot,
  onDeleteSelectedSnapshot,
  onPinSelectedSnapshotEcho,
  onPinLatestSnapshotEcho,
  onActiveSessionChange,
  onSessionsChanged,
}) => {
  const profiles = config?.llm?.profiles;
  const taggerRoles = config?.tagger?.roles;
  const allowUnmanagedLocalModels = config?.roles?.allow_unmanaged_local_models;
  const disabledFnIds = config?.roles?.disabled_fn_ids;
  const catalogSources = React.useMemo(
    () => ({ profiles, llmModels, taggerModels, taggerRoles, processors, allowUnmanagedLocalModels, disabledFnIds }),
    [profiles, llmModels, taggerModels, taggerRoles, processors, allowUnmanagedLocalModels, disabledFnIds]
  );

  const hostState = hostBinding?.getState().composer_state;
  // Detach every node-only operation, including reads of the wired image,
  // while browsing another project. A missing owner is not a wildcard.
  const binding = hostBinding && (
    activeProject ? hostState?.project_id === activeProject.id :
      (!selectedSessionId || hostState?.session_id === selectedSessionId)
  ) ? hostBinding : null;
  const bindingRef = React.useRef(binding);
  bindingRef.current = binding;
  const initial = binding?.getState();
  const [prompt, setPrompt] = React.useState<string>(initial?.prompt || "");
  const [engine, setEngine] = React.useState<string>(String(initial?.engine || "direct"));
  const [composerState, setComposerState] = React.useState<ComposerStateData>(() => {
    const raw = initial?.composer_state || {};
    const pureFinal = Boolean(
      raw.snapshot_mode === "final_only" && !String(raw.session_id || "").trim() && raw.final_snapshot
    );
    const defaultSid = (initialSessionId || "").trim() || "default";
    return pureFinal ? raw : { session_id: defaultSid, snapshot_mode: "session", use_context: true, ...raw };
  });

  const [sessionsList, setSessionsList] = React.useState<ChatSession[]>([]);
  const [activeSession, setActiveSession] = React.useState<ChatSession>(DEFAULT_SESSION);
  const [activeMessages, setActiveMessages] = React.useState<ChatMessage[]>([]);
  const [activeTurns, setActiveTurns] = React.useState<ChatTurn[]>([]);
  const [sessionImages, setSessionImages] = React.useState<AttachmentMeta[]>([]);
  const [assembled, setAssembled] = React.useState<AssembledOutput | null>(initial?.assembled || null);
  const [activeOutputId, setActiveOutputId] = React.useState<string>("out_prompt");
  const [canvasPorts, setCanvasPorts] = React.useState<CanvasPortInfo[]>(() =>
    binding?.getCanvasPorts?.() || []
  );
  const [highlightedMessageId, setHighlightedMessageId] = React.useState<number | null>(null);
  const [secondaryEngines, setSecondaryEngines] = React.useState<string[]>([]);
  const [primaryDismissed, setPrimaryDismissed] = React.useState<boolean>(false);
  const [outputUndoStack, setOutputUndoStack] = React.useState<OutputSpec[][]>([]);
  const [isRunning, setIsRunning] = React.useState(false);
  const [trialBusy, setTrialBusy] = React.useState(false);
  const [liveTrialOverlay, setLiveTrialOverlay] = React.useState<LiveTrialOverlay | null>(null);
  const displayMessagesRef = React.useRef<ChatMessage[]>([]);
  const [seedDraft, setSeedDraft] = React.useState<string>(() => String(seed));
  const seedRef = React.useRef<number>(seed);
  seedRef.current = seed;
  const lastAssembledSeedRef = React.useRef<number>(seed);

  React.useEffect(() => {
    setSeedDraft(String(seed));
  }, [seed]);

  // Rename, Delete-Session & Save-to-Library overlays
  const [renameOpen, setRenameOpen] = React.useState(false);
  const [renameTitle, setRenameTitle] = React.useState("");
  const [deleteSessionOpen, setDeleteSessionOpen] = React.useState(false);
  const [deletingSession, setDeletingSession] = React.useState(false);
  const [saveLibOpen, setSaveLibOpen] = React.useState(false);
  const [saveLibTitle, setSaveLibTitle] = React.useState("");

  const composeLayout = useDefaultLayout({
    id: "xcn-compose-split-v1",
    storage: typeof window !== "undefined" ? window.localStorage : undefined,
  });

  const handoffImportRef = React.useRef<HTMLInputElement | null>(null);
  const isPureFinalMode = Boolean(
    composerState.snapshot_mode === "final_only" &&
      !String(composerState.session_id || "").trim() &&
      composerState.final_snapshot
  );
  const snapshotMode: SnapshotMode = composerState.snapshot_mode === "final_only" ? "final_only" : "session";
  const activeSid = isPureFinalMode ? "" : String(composerState.session_id ?? activeSession.id ?? "");

  React.useLayoutEffect(() => {
    runDraftRef.current = { sessionId: activeSid, prompt, engine, state: composerState };
    return () => { runDraftRef.current = null; };
  }, [activeSid, prompt, engine, composerState, runDraftRef]);

  const activeSidRef = React.useRef<string>(activeSid);
  activeSidRef.current = activeSid;
  const promptRef = React.useRef<string>(prompt);
  promptRef.current = prompt;
  const composerStateRef = React.useRef<ComposerStateData>(composerState);
  composerStateRef.current = composerState;
  const sessionGenRef = React.useRef<number>(0);
  const sendingLockRef = React.useRef<boolean>(false);
  const undoingOutputsRef = React.useRef<boolean>(false);
  const activeStreamStopRef = React.useRef<StreamStopController | null>(null);
  const nextTempIdRef = React.useRef<number>(0);
  const loadReqSeqRef = React.useRef<number>(0);
  const deletingPortCountRef = React.useRef<number>(0);
  const deferredReloadRef = React.useRef<string | null>(null);
  const deletingSessionRef = React.useRef<boolean>(false);
  const switchingSessionRef = React.useRef<boolean>(false);
  const deletedSessionIdsRef = React.useRef<Set<string>>(new Set());
  const onActiveSessionChangeRef = React.useRef(onActiveSessionChange);
  onActiveSessionChangeRef.current = onActiveSessionChange;
  const lastReportedSidRef = React.useRef<string>(activeSid);

  const lastLoadedExternalTickRef = React.useRef<number>(0);

  React.useEffect(() => {
    setOutputUndoStack([]);
    setLiveTrialOverlay(null);
    if (activeSid && activeSid !== lastReportedSidRef.current) {
      lastReportedSidRef.current = activeSid;
      onActiveSessionChangeRef.current?.(activeSid);
    }
  }, [activeSid]);

  React.useEffect(() => {
    const ev = externalSessionEvent;
    if (!ev || !ev.tick || ev.tick === lastLoadedExternalTickRef.current) return;
    lastLoadedExternalTickRef.current = ev.tick;

    if (ev.reason === "delete_session") {
      const deletedSid = String(ev.sessionId || "").trim();
      if (deletedSid) {
        deletedSessionIdsRef.current.add(deletedSid);
      }
      if (deletingSessionRef.current) return;
      if (deletedSid && deletedSid === activeSidRef.current) {
        const owner = activeProject?.id || "";
        void xcnApi
          .listSessions({ project_id: owner, include_temporary: true })
          .then(async (listRes) => {
            if (activeSidRef.current !== deletedSid) return;
            const remaining = (listRes.items || []).filter(
              (s) => s.id !== deletedSid && (s.project_id || "") === owner && !deletedSessionIdsRef.current.has(s.id)
            );
            const fallbackSid =
              remaining.find((s) => s.id === ev.nextSessionId)?.id || remaining[0]?.id || "";
            setSessionsList(remaining);
            sessionGenRef.current += 1;
            activeSidRef.current = fallbackSid;
            const nextCstate: ComposerStateData = {
              ...composerStateRef.current,
              session_id: fallbackSid,
              context_turn_ids: [],
              context_message_ids: [],
              cached_output_snapshot: null,
            };
            delete nextCstate.final_snapshot;
            delete nextCstate.session_snapshot;
            setComposerState(nextCstate);
            onActiveSessionChange?.(fallbackSid);
            if (!fallbackSid) {
              setActiveMessages([]);
              setActiveTurns([]);
              setSessionImages([]);
              setAssembled(null);
              setActiveSession({ ...DEFAULT_SESSION, id: "", project_id: owner });
              return;
            }
            const nextAsm = await loadSession(fallbackSid, nextCstate, promptRef.current, {
              allowCreate: fallbackSid === "default",
            });
            if (activeSidRef.current === fallbackSid && nextAsm !== null) {
              await syncToNode({ composer_state: nextCstate, assembled: nextAsm }, false);
            }
          })
          .catch(() => {});
      }
      return;
    }

    if (!active || !activeSid || isPureFinalMode || (ev.sessionId && ev.sessionId !== activeSid)) return;
    if (sendingLockRef.current || deletingSessionRef.current) return;
    if (deletedSessionIdsRef.current.has(activeSid)) return;
    void loadSession(activeSid);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [externalSessionEvent, active, activeSid]);

  React.useEffect(() => {
    return () => {
      activeStreamStopRef.current?.stop();
      activeStreamStopRef.current?.cleanup();
    };
  }, []);

  const handleStopGeneration = React.useCallback(() => {
    activeStreamStopRef.current?.stop();
  }, []);

  const isBindingSameProject = React.useCallback(
    (targetProjectId?: string | null): boolean => {
      if (!binding || binding !== bindingRef.current) return false;
      const boundPid = String(binding.getState().composer_state?.project_id || "").trim();
      const effPid = String(targetProjectId ?? activeProject?.id ?? "").trim();
      return boundPid === effPid;
    },
    [binding, activeProject?.id]
  );

  const syncToNode = React.useCallback(
    async (
      next: {
        prompt?: string;
        engine?: string;
        queue_mode?: "frozen" | "live";
        composer_state?: ComposerStateData;
        assembled?: AssembledOutput | null;
      },
      reloadNodeSess = false
    ) => {
      if (!binding?.setState) return;
      const nextRawCstate = next.composer_state ?? composerState;
      const targetProjId = String(
        next.assembled?.session?.project_id ??
          next.composer_state?.project_id ??
          activeProject?.id ??
          ""
      ).trim();
      if (!isBindingSameProject(targetProjId)) {
        // Viewing/editing a session from another workflow inside Studio Dialog:
        // never overwrite the bound canvas node's workflow/session binding.
        return;
      }
      const targetIsPureFinal = Boolean(
        nextRawCstate.snapshot_mode === "final_only" &&
          !String(nextRawCstate.session_id || "").trim() &&
          nextRawCstate.final_snapshot
      );
      if (targetIsPureFinal) {
        // Pure final_only snapshot stays read-only until user explicitly creates/switches to an editable session
        return;
      }

      const sid = String(next.composer_state?.session_id ?? activeSid);
      if (sid !== activeSidRef.current || (next.assembled?.session && next.assembled.session.id !== sid)) return;
      const hasExplicitCachedSnap =
        next.assembled === undefined &&
        next.composer_state !== undefined &&
        "cached_output_snapshot" in next.composer_state;
      const asm = next.assembled !== undefined ? next.assembled : assembled;
      const outEntries = buildCachedOutputEntries(asm);
      const hasNonEmptyOutput = Boolean(
        asm &&
          (asm.mode !== "empty" ||
            (outEntries && outEntries.length > 1) ||
            outEntries?.some((o) => o.kind === "string" && o.value))
      );
      const snap = hasExplicitCachedSnap
        ? next.composer_state?.cached_output_snapshot ?? null
        : !hasNonEmptyOutput || !asm
          ? null
          : {
              session_id: sid,
              prompt: readAssembledPrompt(asm),
              negative: readAssembledNegative(asm),
              raw_prompt: readAssembledRaw(asm),
              ...(outEntries ? { outputs: outEntries } : {}),
            };
      const nextCstate: ComposerStateData = {
        ...nextRawCstate,
        session_id: sid,
        cached_output_snapshot: snap,
      };
      delete nextCstate.final_snapshot;
      delete nextCstate.session_snapshot;
      binding.setState({
        ...(next.prompt !== undefined ? { prompt: next.prompt } : {}),
        ...(next.engine !== undefined ? { engine: next.engine } : {}),
        ...(next.queue_mode !== undefined ? { queue_mode: next.queue_mode } : {}),
        composer_state: nextCstate,
      });
      await binding.syncUI?.();
      if (reloadNodeSess && activeSidRef.current === sid && isBindingSameProject(targetProjId)) {
        await binding.reloadSession?.(sid);
      }
    },
    [binding, activeSid, activeProject?.id, assembled, composerState, isBindingSameProject]
  );

  const loadSession = React.useCallback(
    async (
      sid: string,
      overrideState?: ComposerStateData,
      overridePrompt?: string,
      opts?: { allowCreate?: boolean }
    ): Promise<AssembledOutput | null> => {
      if (deletedSessionIdsRef.current.has(sid)) {
        return null;
      }
      if (deletingPortCountRef.current > 0) {
        deferredReloadRef.current = sid;
        return null;
      }
      const reqSeq = ++loadReqSeqRef.current;
      try {
        const listRes = await xcnApi.listSessions(
          activeProject?.id ? { project_id: activeProject.id, include_temporary: true } : undefined
        );
        const list = (listRes.items || []).filter((s) => !deletedSessionIdsRef.current.has(s.id));
        let sessRes;
        try {
          sessRes = await xcnApi.getSession(sid, { create: opts?.allowCreate === true });
        } catch {
          // Network errors and stale session IDs must not select or write a different session.
          if (reqSeq === loadReqSeqRef.current) {
            setSessionsList(list);
            setActiveSession({ ...DEFAULT_SESSION, id: "", title: "暂无会话" });
            setActiveMessages([]);
            setActiveTurns([]);
            setSessionImages([]);
            setAssembled(null);
          }
          return null;
        }
        if (reqSeq !== loadReqSeqRef.current || activeSidRef.current !== sid) return null;
        const sess = sessRes.session || { ...DEFAULT_SESSION, id: sid };
        if (sess.id !== sid || (activeProject && sess.project_id !== activeProject.id)) return null;
        const msgs = sessRes.messages || [];
        const turns = sessRes.turns || [];
        const images = sessRes.images || [];
        setSessionsList(list.some((s) => s.id === sess.id) ? list : [sess, ...list]);
        setActiveSession(sess);
        setActiveMessages(msgs);
        setActiveTurns(turns);
        setSessionImages(images);

        const baseCstate = overrideState ?? composerStateRef.current;
        const cstate: ComposerStateData = {
          ...baseCstate,
          session_id: sid,
          project_id: sess.project_id || "",
          workflow_key: sess.workflow_key || activeProject?.workflow_key || "",
          snapshot_mode: sess.replay_config?.privacy_mode || sess.privacy_mode || "session",
        };
        setComposerState(cstate);
        const asmRes = await xcnApi.assembleSession(sid, {
          composer_state: { ...cstate, session_id: sid },
          draft_prompt: overridePrompt ?? promptRef.current,
          seed: seedRef.current,
        });
        lastAssembledSeedRef.current = seedRef.current;
        if (reqSeq !== loadReqSeqRef.current || activeSidRef.current !== sid) return null;
        const nextAsm = asmRes.assembled || sessRes.assembled || null;
        setAssembled(nextAsm);
        const effOutputs = resolveSessionOutputs(nextAsm?.session || sess, turns, msgs);
        const sameProjectBinding = isBindingSameProject(
          nextAsm?.session?.project_id || sess.project_id || activeProject?.id
        );
        if (sameProjectBinding && binding && binding.getState().composer_state.session_id !== sid) {
          binding.setState({ composer_state: cstate, prompt: overridePrompt ?? "" });
        }
        const nextPorts = sameProjectBinding
          ? binding?.syncOutputPorts?.(effOutputs, {
              sessionId: sid,
              preserveWiredExtras: true,
            })
          : undefined;
        if (nextPorts) setCanvasPorts(nextPorts);
        if (sameProjectBinding && binding?.nodeId !== undefined && !deletedSessionIdsRef.current.has(sid)) {
          void xcnApi
            .reportSessionFocus(sid, {
              node_id: String(binding.nodeId),
              node_title: binding.nodeTitle || "",
            })
            .catch(() => {});
        }
        return nextAsm;
      } catch (err) {
        showToast(err instanceof Error ? err.message : String(err), true);
        return null;
      }
    },
    [binding, activeProject, isBindingSameProject]
  );

  // Sync from bound node whenever Studio opens, binding changes, or an async snapshot restore forks session_id
  React.useEffect(() => {
    let cancelled = false;
    const syncFromBinding = async () => {
      const gen = sessionGenRef.current;
      await hostBinding?.waitForRestore?.();
      if (cancelled || gen !== sessionGenRef.current || (hostBinding && hostBinding !== bindingRef.current)) return;
      if (!hostBinding && selectedSessionId && selectedSessionId !== initialSessionId) return;
      const st = hostBinding?.getState();
      const nextPrompt = st?.prompt ?? "";
      const nextEngine = String(st?.engine || "direct");
      const rawCstate = st?.composer_state || {};
      const pureFinal = Boolean(
        rawCstate.snapshot_mode === "final_only" &&
          !String(rawCstate.session_id || "").trim() &&
          rawCstate.final_snapshot
      );
      const defaultSid = (initialSessionId || "").trim() || "default";
      const nextCstate: ComposerStateData = pureFinal
        ? rawCstate
        : {
            session_id: defaultSid,
            snapshot_mode: "session",
            use_context: true,
            ...rawCstate,
          };
      setPrompt(nextPrompt);
      setEngine(nextEngine);
      setComposerState(nextCstate);
      if (pureFinal && rawCstate.final_snapshot) {
        const fp = String(rawCstate.final_snapshot.prompt || "");
        const fr =
          rawCstate.final_snapshot.raw_prompt !== undefined &&
          rawCstate.final_snapshot.raw_prompt !== null
            ? String(rawCstate.final_snapshot.raw_prompt)
            : fp;
        setActiveMessages([]);
        setActiveTurns([]);
        setSessionImages([]);
        setAssembled({
          mode: "final_snapshot",
          label: "纯净快照",
          selected_turn_ids: [],
          selected_seqs: [],
          assembly_items: [],
          core_text: fp,
          final_prompt: fp,
          negative_prompt: String(rawCstate.final_snapshot.negative || ""),
          prompt: fp,
          negative: String(rawCstate.final_snapshot.negative || ""),
          raw_prompt: fr,
        });
        void xcnApi.listSessions().then((r) => {
          if (!cancelled) setSessionsList(r.items || []);
        }).catch(() => {});
      } else {
        const sid = String(nextCstate.session_id ?? "");
        if (!sid) return;
        activeSidRef.current = sid;
        lastReportedSidRef.current = sid;
        void loadSession(sid, nextCstate, nextPrompt);
      }
    };

    void syncFromBinding();

    const unsub = hostBinding?.subscribeState?.(() => {
      if (cancelled || hostBinding !== bindingRef.current || switchingSessionRef.current) return;
      const st = hostBinding.getState();
      if ((st.composer_state.project_id || "") !== (composerStateRef.current.project_id || "")) return;
      if (hostBinding.getCanvasPorts) setCanvasPorts(hostBinding.getCanvasPorts());
      const nodeSid = String(st?.composer_state?.session_id || "");
      if (nodeSid && nodeSid !== activeSidRef.current) {
        if (deletingPortCountRef.current > 0) {
          deferredReloadRef.current = nodeSid;
          return;
        }
        void syncFromBinding();
      }
    });

    return () => {
      cancelled = true;
      unsub?.();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hostBinding, openTick]);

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

  const assemblyItems = React.useMemo(
    () => (targetStringOutput ? targetStringOutput.items || [] : []),
    [targetStringOutput]
  );

  const syncEmptyDraftPreview = React.useCallback(
    (nextPrompt: string) => {
      const hasContentItems = assemblyItems.some((i) => i.type !== "separator");
      if (activeMessages.length === 0 && activeTurns.length === 0 && !hasContentItems) {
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
    [activeMessages.length, activeTurns.length, assemblyItems]
  );

  // Apply pending insertions forwarded from Library / History / Tags / Random tabs
  React.useEffect(() => {
    if (!pendingInsert) return;
    const nextPrompt =
      pendingInsert.mode === "replace"
        ? pendingInsert.text
        : prompt.trim()
        ? `${prompt.trim().replace(/,\s*$/, "")}, ${pendingInsert.text}`
        : pendingInsert.text;
    setPrompt(nextPrompt);
    syncEmptyDraftPreview(nextPrompt);
    onConsumePendingInsert(pendingInsert.seq);
    void syncToNode({ prompt: nextPrompt }, false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pendingInsert]);

  const handlePromptChange = React.useCallback(
    (nextPrompt: string) => {
      setPrompt(nextPrompt);
      syncEmptyDraftPreview(nextPrompt);
      if (binding?.setState && isBindingSameProject()) {
        binding.setState({ prompt: nextPrompt });
        void binding.syncUI?.();
      }
    },
    [binding, syncEmptyDraftPreview, isBindingSameProject]
  );

  const handleEngineChange = React.useCallback(
    (nextEngine: string, _item: ProcessorItem) => {
      setEngine(nextEngine);
      setSecondaryEngines((prev) => prev.filter((v) => v !== nextEngine));
      void syncToNode({ engine: nextEngine }, false);
    },
    [syncToNode]
  );

  const handleAttachmentsChange = React.useCallback(
    (nextAtts: AttachmentMeta[]) => {
      const nextCstate = { ...composerState, attachments: nextAtts };
      setComposerState(nextCstate);
      void syncToNode({ composer_state: nextCstate }, false);
    },
    [composerState, syncToNode]
  );

  const handleUploadFiles = React.useCallback(
    async (files: FileList | File[]) => {
      const imgs = Array.from(files || []).filter((f) => f && f.type.startsWith("image/"));
      if (!imgs.length) return;
      try {
        const nextAtts = [...(composerState.attachments || [])];
        for (const f of imgs) {
          const res = await xcnApi.uploadAttachmentFile(f, activeSid || undefined);
          if (res.attachment) nextAtts.push(res.attachment);
        }
        handleAttachmentsChange(nextAtts);
        showToast(`已附带 ${nextAtts.length} 张参考图`);
      } catch (err) {
        showToast(err instanceof Error ? err.message : String(err), true);
      }
    },
    [composerState.attachments, handleAttachmentsChange]
  );

  const handlePullWiredImage = React.useCallback(async () => {
    const fname = binding?.getState().wired_image_name;
    if (!fname) {
      showToast("未检测到上游图片连线", true);
      return;
    }
    try {
      const res = await xcnApi.importComfyInputImage(fname, activeSid || undefined);
      if (res.attachment) {
        const cur = composerState.attachments || [];
        if (!cur.some((a) => a.filename === res.attachment.filename)) {
          handleAttachmentsChange([...cur, res.attachment]);
        }
        showToast(`已带入连线图: ${fname}`);
      }
    } catch (err) {
      showToast(err instanceof Error ? err.message : String(err), true);
    }
  }, [binding, composerState.attachments, handleAttachmentsChange]);

  const handleSendTurn = React.useCallback(
    async (overrideText?: string) => {
      if (sendingLockRef.current) return;
      if (!activeSid || activeSid !== selectedSessionId || switchingSessionRef.current) {
        showToast("请先选中并加载要发送的会话。", true);
        return;
      }
      sendingLockRef.current = true;
      const reqSid = activeSid;
      const reqGen = sessionGenRef.current;
      const st = binding?.getState();
      const primaryCap = resolveProcessorMeta(engine, catalogSources);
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

      const textToSend = overrideText !== undefined ? overrideText : prompt;

      let atts = [...(composerState.attachments || [])];
      const stopCtrl = createStreamStopController();
      activeStreamStopRef.current = stopCtrl;
      const tempIdByStream = new Map<string, number>();
      setIsRunning(true);
      try {
        if (anyNeedsTaggerImg && atts.length === 0 && st?.wired_image_name) {
          try {
            const imp = await xcnApi.importComfyInputImage(st.wired_image_name, activeSid || undefined);
            if (imp.attachment) atts = [imp.attachment];
          } catch {
            // let backend report error if missing
          }
        }

        const explicitCtxIds =
          Array.isArray(composerState.context_message_ids) &&
          composerState.context_message_ids.length > 0
            ? composerState.context_message_ids
            : Array.isArray(composerState.context_turn_ids) &&
              composerState.context_turn_ids.length > 0
            ? composerState.context_turn_ids
            : [];

        const res = await xcnApi.sendMessagesStream(
          reqSid,
          {
            engines: dispatchedEngines,
            engine: dispatchedEngines[0] || engine,
            text: anySupportsText ? textToSend : "",
            attachments: atts,
            llm_task: st?.llm_task || "auto",
            use_context: composerState.use_context !== false,
            ...(explicitCtxIds.length > 0 ? { context_message_ids: explicitCtxIds } : {}),
            seed: seedRef.current,
            composer_state: composerState,
            stream_token: stopCtrl.token,
          },
          {
            signal: stopCtrl.signal,
            onEvent: (ev) => {
              if (ev.type === "ready") {
                stopCtrl.markReady();
                return;
              }
              if (activeSidRef.current !== reqSid || sessionGenRef.current !== reqGen) return;
              setActiveMessages((prev) =>
                applyStreamEventToMessages(prev, ev, tempIdByStream, nextTempIdRef, reqSid)
              );
            },
          }
        );

        const listRes = await xcnApi.listSessions({
          project_id: composerState.project_id, include_temporary: true,
        }).catch(() => null);
        if (activeSidRef.current !== reqSid || sessionGenRef.current !== reqGen) return;
        if (listRes?.items) setSessionsList(listRes.items);
        if (res.lifecycle) onLifecycleUpdate?.(res.lifecycle);

        if (activeSidRef.current !== reqSid || sessionGenRef.current !== reqGen) {
          return;
        }

        const nextMsgs = res.messages || activeMessages;
        const nextTurns = res.turns || activeTurns;
        const nextImages = res.images || sessionImages;
        const nextAsm = res.assembled || assembled;
        setActiveMessages(nextMsgs);
        setActiveTurns(nextTurns);
        setSessionImages(nextImages);
        setAssembled(nextAsm);
        setLiveTrialOverlay(null);
        if (nextAsm?.session) setActiveSession(nextAsm.session);

        setSecondaryEngines([]);
        setPrimaryDismissed(false);

        const isTemplate = textToSend.includes("{{") || textToSend.includes("{%");
        const onlySpeakOnly = dispatchedCaps.every((c) => c.isSpeakOnly);
        const shouldClearDraft = anySupportsText && !(onlySpeakOnly && isTemplate);
        const nextPrompt =
          shouldClearDraft && promptRef.current === textToSend ? "" : promptRef.current;
        const nextCstate: ComposerStateData = {
          ...composerStateRef.current,
          session_id: reqSid,
          attachments: [],
          context_turn_ids: [],
          context_message_ids: [],
        };
        setPrompt(nextPrompt);
        setComposerState(nextCstate);

        await syncToNode(
          {
            prompt: nextPrompt,
            composer_state: nextCstate,
            assembled: nextAsm,
          },
          true
        );
        onMetaChanged?.();

        const roleSummary = dispatchedCaps.map((c) => c.label).join(" + ");
        const completion = formatStreamCompletionStatus(roleSummary, res);
        showToast(completion.text, completion.tone === "error");
      } catch (err) {
        if (activeSidRef.current === reqSid && sessionGenRef.current === reqGen) {
          if (err instanceof DOMException && err.name === "AbortError") {
            void loadSession(reqSid);
            showToast("已停止生成");
          } else {
            setActiveMessages((prev) => prev.filter((m) => m.id > 0));
            showToast(err instanceof Error ? err.message : String(err), true);
          }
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
      binding,
      selectedSessionId,
      engine,
      secondaryEngines,
      primaryDismissed,
      catalogSources,
      prompt,
      composerState,
      activeSid,
      activeMessages,
      activeTurns,
      sessionImages,
      assembled,
      onLifecycleUpdate,
      syncToNode,
      onMetaChanged,
      loadSession,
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
    ) => {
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
          composer_state: composerState,
        });
        if (activeSidRef.current !== reqSid || sessionGenRef.current !== reqGen) return;
        setLiveTrialOverlay(null);
        if (res.messages) setActiveMessages(res.messages);
        if (res.turns) setActiveTurns(res.turns);
        setAssembled(res.assembled || assembled);
        await syncToNode({ assembled: res.assembled }, true);
      } catch (err) {
        showToast(err instanceof Error ? err.message : String(err), true);
      }
    },
    [activeSid, composerState, assembled, syncToNode]
  );

  const handleStarMessage = React.useCallback(
    async (messageId: number) => {
      try {
        await xcnApi.starMessage(messageId, { folder: "From Chat" });
        setActiveMessages((prev) =>
          prev.map((m) => (m.id === messageId ? { ...m, starred: true } : m))
        );
        onMetaChanged?.();
        showToast("★ 已收藏进提示词库");
      } catch (err) {
        showToast(err instanceof Error ? err.message : String(err), true);
      }
    },
    [onMetaChanged]
  );

  const handleDeleteMessage = React.useCallback(
    async (messageId: number) => {
      const reqSid = activeSid;
      const reqGen = sessionGenRef.current;
      const nextCstate: ComposerStateData = {
        ...composerState,
        cached_output_snapshot: null,
      };
      setComposerState(nextCstate);
      try {
        const res = await xcnApi.deleteMessage(messageId, {
          composer_state: nextCstate,
          draft_prompt: prompt,
          seed: seedRef.current,
        });
        const listRes = await xcnApi.listSessions({
          project_id: composerState.project_id, include_temporary: true,
        }).catch(() => null);
        if (activeSidRef.current !== reqSid || sessionGenRef.current !== reqGen) return;
        if (listRes?.items) setSessionsList(listRes.items);
        setLiveTrialOverlay(null);
        if (res.messages) setActiveMessages(res.messages);
        if (res.turns) setActiveTurns(res.turns);
        if (res.images) setSessionImages(res.images);
        setAssembled(res.assembled || null);
        await syncToNode({ composer_state: nextCstate, assembled: res.assembled }, true);
      } catch (err) {
        showToast(err instanceof Error ? err.message : String(err), true);
      }
    },
    [activeSid, composerState, prompt, binding, syncToNode]
  );

  const handleRetryMessage = React.useCallback(
    async (messageId: number, opts?: RetryMessageOptions) => {
      if (sendingLockRef.current) return;
      sendingLockRef.current = true;
      const reqSid = activeSid;
      const reqGen = sessionGenRef.current;
      const stopCtrl = createStreamStopController();
      activeStreamStopRef.current = stopCtrl;
      const tempIdByStream = new Map<string, number>();
      setIsRunning(true);
      try {
        const baseSeed = seedRef.current;
        let runSeed = baseSeed;
        if (opts?.freshSeed) {
          do {
            runSeed = Math.floor(Math.random() * 2147483646) + 1;
          } while (runSeed === opts.prevSeed || runSeed === baseSeed);
        }
        const res = await xcnApi.retryMessageStream(
          messageId,
          {
            seed: runSeed,
            composer_state: composerState,
            stream_token: stopCtrl.token,
          },
          {
            signal: stopCtrl.signal,
            onEvent: (ev) => {
              if (ev.type === "ready") {
                stopCtrl.markReady();
                return;
              }
              if (activeSidRef.current !== reqSid || sessionGenRef.current !== reqGen) return;
              setActiveMessages((prev) =>
                applyStreamEventToMessages(prev, ev, tempIdByStream, nextTempIdRef, reqSid)
              );
            },
          }
        );
        if (res.lifecycle) onLifecycleUpdate?.(res.lifecycle);
        if (activeSidRef.current !== reqSid || sessionGenRef.current !== reqGen) return;
        setLiveTrialOverlay(null);
        if (res.messages) setActiveMessages(res.messages);
        if (res.turns) setActiveTurns(res.turns);
        if (res.images) setSessionImages(res.images);
        setAssembled(res.assembled || null);
        await syncToNode({ assembled: res.assembled }, true);
        showToast(res.cancelled ? "已停止单步重跑" : opts?.freshSeed ? "已重新计算该步骤" : "步骤重试成功");
      } catch (err) {
        if (activeSidRef.current === reqSid && sessionGenRef.current === reqGen) {
          void loadSession(reqSid);
          if (err instanceof DOMException && err.name === "AbortError") {
            showToast("已停止单步重跑");
          } else {
            showToast(err instanceof Error ? err.message : String(err), true);
          }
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
    [activeSid, binding, composerState, onLifecycleUpdate, syncToNode, loadSession]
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
      if (activeSidRef.current !== reqSid || sessionGenRef.current !== reqGen) return;
      setLiveTrialOverlay(null);
      if (res.messages) setActiveMessages(res.messages);
      if (res.turns) setActiveTurns(res.turns);
      setAssembled(res.assembled || null);
      await syncToNode({ assembled: res.assembled }, true);
      showToast("已锁定全部步骤");
    } catch (err) {
      showToast(err instanceof Error ? err.message : String(err), true);
    }
  }, [activeSid, syncToNode]);

  const handleQuoteMessage = React.useCallback(
    (msg: ChatMessage) => {
      const proc = resolveProcessorMeta(engine, catalogSources);
      if (proc.contextPolicy === "single_turn" || !proc.supportsContext) {
        const tok = buildMsgToken(msg.seq);
        const nextPrompt = prompt.trim() ? `${prompt.trimEnd()} ${tok}` : tok;
        handlePromptChange(nextPrompt);
        showToast(`已插入 ${tok}`);
        return;
      }
      const qids = [
        ...(composerState.context_message_ids || composerState.context_turn_ids || []),
      ];
      if (!qids.includes(msg.id)) qids.push(msg.id);
      const nextCstate: ComposerStateData = {
        ...composerState,
        context_message_ids: qids,
        context_turn_ids: qids,
        use_context: true,
      };
      setComposerState(nextCstate);
      void syncToNode({ composer_state: nextCstate }, false);
    },
    [
      engine,
      catalogSources,
      prompt,
      handlePromptChange,
      composerState,
      syncToNode,
    ]
  );

  const handleReuseImage = React.useCallback(
    (att: AttachmentMeta) => {
      const cur = composerState.attachments || [];
      if (!cur.some((a) => a.filename === att.filename)) {
        handleAttachmentsChange([
          ...cur,
          { filename: att.filename, name: att.name || att.filename, url: att.url },
        ]);
        showToast(`已带入图片: ${att.name || att.filename}`);
      }
    },
    [composerState.attachments, handleAttachmentsChange]
  );

  const handleCommitOutputs = React.useCallback(
    async (
      nextOutputs: OutputSpec[],
      meta?: { removedIndex?: number; removedPortId?: string; nextActiveId?: string; isUndo?: boolean }
    ): Promise<boolean> => {
      const targetSid = activeSid;
      const reqSeq = ++loadReqSeqRef.current;
      const prevOutputsSnapshot: OutputSpec[] = JSON.parse(JSON.stringify(sessionOutputs));
      const isDeleting = meta?.removedIndex !== undefined;
      if (isDeleting) {
        deletingPortCountRef.current += 1;
      }
      try {
        const nextCstate: ComposerStateData = {
          ...composerState,
          cached_output_snapshot: null,
        };
        const res = await xcnApi.updateSession(targetSid, {
          outputs: nextOutputs,
          composer_state: nextCstate,
          draft_prompt: prompt,
          seed: seedRef.current,
        });
        if (reqSeq !== loadReqSeqRef.current || activeSidRef.current !== targetSid) {
          return false;
        }
        setComposerState(nextCstate);
        const finalOutputs = resolveSessionOutputs(
          res.session || { outputs: nextOutputs },
          res.turns || activeTurns,
          res.messages || activeMessages
        );
        const syncedPorts = binding === bindingRef.current && binding?.syncOutputPorts?.(finalOutputs, {
          removedIndex: meta?.removedIndex,
          removedPortId: meta?.removedPortId,
          preserveWiredExtras: true,
        });
        if (syncedPorts) setCanvasPorts(syncedPorts);
        if (meta?.nextActiveId) setActiveOutputId(meta.nextActiveId);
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
            setOutputUndoStack([]);
          } else if (JSON.stringify(prevOutputsSnapshot) !== JSON.stringify(nextOutputs)) {
            setOutputUndoStack((prev) => [...prev.slice(-19), prevOutputsSnapshot]);
          }
        }
        setAssembled(res.assembled || null);
        setLiveTrialOverlay(null);
        await syncToNode({ composer_state: nextCstate, assembled: res.assembled }, !isDeleting);
        return true;
      } catch (err) {
        showToast(err instanceof Error ? err.message : String(err), true);
        return false;
      } finally {
        if (isDeleting) {
          deletingPortCountRef.current = Math.max(0, deletingPortCountRef.current - 1);
          if (deletingPortCountRef.current === 0 && deferredReloadRef.current) {
            const deferredSid = deferredReloadRef.current;
            deferredReloadRef.current = null;
            void loadSession(deferredSid);
          }
        }
      }
    },
    [composerState, activeSid, sessionOutputs, activeTurns, activeMessages, prompt, binding, syncToNode, loadSession]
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
      if (sourceId != null) {
        const srcMsg = activeMessages.find((m) => m.id === sourceId);
        if (srcMsg && !srcMsg.locked) {
          await handleUpdateMessage(sourceId, { locked: true });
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
        const res = await xcnApi.uploadAttachmentFile(file, activeSid || undefined);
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
        if (ok) showToast(`已上传并绑定图片：${att.name || att.filename}`);
      } catch (err) {
        showToast(err instanceof Error ? err.message : String(err), true);
      }
    },
    [sessionOutputs, handleCommitOutputs]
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
      const nextPorts = binding?.syncOutputPorts?.(sessionOutputs, {
        removedIndex: slotIndex,
        preserveWiredExtras: true,
      });
      if (nextPorts) setCanvasPorts(nextPorts);
    },
    [binding, sessionOutputs]
  );

  // Re-assemble live output preview whenever the displayed seed changes (WYSIWYG wildcards & trial cache match)
  React.useEffect(() => {
    if (!active || !activeSid || isPureFinalMode || selectedSnapshot) return;
    if (seed === lastAssembledSeedRef.current) return;
    const timer = window.setTimeout(() => {
      if (activeSidRef.current !== activeSid) return;
      lastAssembledSeedRef.current = seed;
      void xcnApi
        .assembleSession(activeSid, {
          composer_state: { ...composerStateRef.current, session_id: activeSid },
          draft_prompt: promptRef.current,
          seed,
        })
        .then((res) => {
          if (activeSidRef.current === activeSid && res.assembled) {
            setAssembled(res.assembled);
          }
        })
        .catch(() => {});
    }, 120);
    return () => window.clearTimeout(timer);
  }, [active, activeSid, isPureFinalMode, selectedSnapshot, seed]);

  const handleRunTrial = React.useCallback(
    async (seedOverride?: number) => {
      const sid = activeSidRef.current;
      if (!sid || trialBusy || isPureFinalMode) return;
      const targetSeed =
        typeof seedOverride === "number" && Number.isFinite(seedOverride)
          ? Math.max(0, Math.floor(seedOverride))
          : seedRef.current;
      setTrialBusy(true);
      try {
        const res = await xcnApi.runSessionTrial(sid, {
          seed: targetSeed,
          composer_state: { ...composerStateRef.current, session_id: sid },
        });
        if (activeSidRef.current !== sid) return;
        lastAssembledSeedRef.current = targetSeed;
        if (Array.isArray(res.replayed_messages) && res.replayed_messages.length > 0) {
          setLiveTrialOverlay({
            sessionId: sid,
            seed: targetSeed,
            replayedMessages: res.replayed_messages,
            replayedSeqs: res.replayed_seqs || [],
            createdAt: Date.now() / 1000,
          });
        } else {
          setLiveTrialOverlay(null);
        }
        if (res.assembled) {
          setAssembled(res.assembled);
          await syncToNode({ assembled: res.assembled }, false);
        }
        showToast(
          res.replayed_seqs.length > 0
            ? `试算完成（seed ${targetSeed}，重算 ${res.replayed_seqs.length} 步）`
            : `试算完成（seed ${targetSeed}）`
        );
      } catch (err) {
        showToast(err instanceof Error ? err.message : "试算失败", true);
      } finally {
        setTrialBusy(false);
      }
    },
    [trialBusy, isPureFinalMode, syncToNode]
  );

  const handleRollSeedAndTrial = React.useCallback(() => {
    const freshSeed = generateRandomSeed();
    onSeedChange(freshSeed);
    void handleRunTrial(freshSeed);
  }, [onSeedChange, handleRunTrial]);

  const commitSeedDraft = React.useCallback(() => {
    const trimmed = seedDraft.trim();
    if (!trimmed) {
      setSeedDraft(String(seed));
      return;
    }
    const parsed = Number(trimmed);
    if (!Number.isFinite(parsed)) {
      setSeedDraft(String(seed));
      return;
    }
    const clamped = Math.max(0, Math.min(MAX_SEED, Math.floor(parsed)));
    setSeedDraft(String(clamped));
    if (clamped !== seed) {
      onSeedChange(clamped);
    }
  }, [seedDraft, seed, onSeedChange]);

  const handleRulesEnabledChange = React.useCallback(
    async (enabled: boolean) => {
      const nextCstate: ComposerStateData = {
        ...composerState,
        session_id: activeSid,
        rules_enabled: enabled,
      };
      setComposerState(nextCstate);
      try {
        const res = await xcnApi.assembleSession(activeSid, {
          composer_state: nextCstate,
          draft_prompt: prompt,
          seed: seedRef.current,
        });
        lastAssembledSeedRef.current = seedRef.current;
        setAssembled(res.assembled || null);
        await syncToNode({ composer_state: nextCstate, assembled: res.assembled }, false);
      } catch (err) {
        showToast(err instanceof Error ? err.message : String(err), true);
      }
    },
    [composerState, activeSid, prompt, binding, syncToNode]
  );

  const handleSwitchSession = React.useCallback(
    async (nextSid: string, opts?: { fromParent?: boolean }) => {
      if (!nextSid || nextSid === activeSidRef.current) return;
      switchingSessionRef.current = true;
      sessionGenRef.current += 1;
      activeSidRef.current = nextSid;
      lastReportedSidRef.current = nextSid;
      const reqGen = sessionGenRef.current;
      const targetProjId = String(
        sessionsList.find((s) => s.id === nextSid)?.project_id ?? activeProject?.id ?? ""
      ).trim();
      activeStreamStopRef.current?.stop();
      setCanvasPorts([]);
      setActiveMessages([]);
      setActiveTurns([]);
      setSessionImages([]);
      setActiveSession({ ...DEFAULT_SESSION, id: nextSid, project_id: targetProjId });
      setAssembled(null);
      setPrompt("");
      setSecondaryEngines([]);
      setPrimaryDismissed(false);
      const nextCstate: ComposerStateData = {
        session_id: nextSid,
        project_id: targetProjId,
        workflow_key: activeProject?.workflow_key || "",
        snapshot_mode: "session",
        use_context: true,
        context_turn_ids: [],
        context_message_ids: [],
        cached_output_snapshot: null,
      };
      setComposerState(nextCstate);
      if (!opts?.fromParent) {
        onActiveSessionChangeRef.current?.(nextSid);
      }
      try {
        const nextAsm = await loadSession(nextSid, nextCstate, "");
        if (activeSidRef.current !== nextSid || sessionGenRef.current !== reqGen || nextAsm === null) {
          return;
        }
        const srvSnapRef = nextAsm.session?.replay_config?.active_snapshot_id;
        const srvUnlock = Boolean(nextAsm.session?.replay_config?.snapshot_unlock_seed);
        const syncedCstate: ComposerStateData = {
          ...nextCstate,
          project_id: nextAsm.session?.project_id || "",
          workflow_key: nextAsm.session?.workflow_key || activeProject?.workflow_key || "",
          snapshot_mode: nextAsm.session?.replay_config?.privacy_mode || nextAsm.session?.privacy_mode || "session",
          ...(typeof srvSnapRef === "number" && srvSnapRef > 0
            ? { active_snapshot_id: srvSnapRef, snapshot_unlock_seed: srvUnlock }
            : {}),
        };
        await syncToNode({ composer_state: syncedCstate, assembled: nextAsm }, true);
      } finally {
        if (sessionGenRef.current === reqGen) {
          switchingSessionRef.current = false;
        }
      }
    },
    [loadSession, syncToNode, sessionsList, activeProject]
  );

  React.useEffect(() => {
    const extSid = String(selectedSessionId ?? "").trim();
    if (!extSid) {
      if (selectedSessionId === "" && activeSidRef.current) {
        activeSidRef.current = "";
        lastReportedSidRef.current = "";
        setComposerState((prev) => ({ ...prev, session_id: "" }));
        setActiveSession({ ...DEFAULT_SESSION, id: "", title: "暂无会话" });
        setActiveMessages([]);
        setActiveTurns([]);
        setSessionImages([]);
        setAssembled(null);
      }
      return;
    }
    if (extSid !== activeSidRef.current) {
      lastReportedSidRef.current = extSid;
      void handleSwitchSession(extSid, { fromParent: true });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedSessionId]);

  const handleCreateSession = React.useCallback(async () => {
    try {
      const pid = activeProject?.id || activeSession.project_id || undefined;
      if (activeProject?.disconnected) {
        showToast("当前工作流文件已失联，请先在左侧栏重绑工作流", true);
        return;
      }
      switchingSessionRef.current = true;
      const res = await xcnApi.createSession("", { project_id: pid });
      const sid = res.session.id;
      deletedSessionIdsRef.current.delete(sid);
      sessionGenRef.current += 1;
      activeSidRef.current = sid;
      lastReportedSidRef.current = sid;
      const reqGen = sessionGenRef.current;
      const nextCstate: ComposerStateData = {
        project_id: pid || "",
        workflow_key: activeProject?.workflow_key || "",
        session_id: sid,
        snapshot_mode: "session",
        attachments: [],
        context_turn_ids: [],
        context_message_ids: [],
        cached_output_snapshot: null,
      };
      delete nextCstate.final_snapshot;
      delete nextCstate.session_snapshot;
      setSecondaryEngines([]);
      setPrimaryDismissed(false);
      setEngine("direct");
      setComposerState(nextCstate);
      onActiveSessionChangeRef.current?.(sid);
      if (binding?.setState && isBindingSameProject(res.session.project_id || activeProject?.id)) {
        binding.setState({ engine: "direct", composer_state: nextCstate });
      }
      const nextAsm = await loadSession(sid, nextCstate, promptRef.current);
      if (activeSidRef.current === sid && sessionGenRef.current === reqGen && nextAsm !== null) {
        await syncToNode({ engine: "direct", composer_state: nextCstate, assembled: nextAsm }, true);
      }
      onSessionsChanged?.();
      showToast(`已新建会话: ${res.session.title}`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : String(err), true);
    } finally {
      switchingSessionRef.current = false;
    }
  }, [activeProject, activeSession.project_id, binding, isBindingSameProject, loadSession, onSessionsChanged, syncToNode]);

  const handleDeleteSession = React.useCallback(async () => {
    if (!activeSid || deletingSession || deletingSessionRef.current) return;
    deletingSessionRef.current = true;
    switchingSessionRef.current = true;
    setDeletingSession(true);
    const targetSid = activeSid;
    deletedSessionIdsRef.current.add(targetSid);
    sessionGenRef.current += 1;
    loadReqSeqRef.current += 1;
    try {
      const delRes = await xcnApi.deleteSession(targetSid);
      const pidFilter = activeProject?.id || activeSession.project_id || undefined;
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
      activeSidRef.current = nextSid;
      lastReportedSidRef.current = nextSid;
      const reqGen = sessionGenRef.current;
      const nextCstate: ComposerStateData = {
        project_id: pidFilter || "",
        workflow_key: activeProject?.workflow_key || "",
        session_id: nextSid,
        context_turn_ids: [],
        context_message_ids: [],
        cached_output_snapshot: null,
      };
      delete nextCstate.final_snapshot;
      delete nextCstate.session_snapshot;
      setSessionsList(surviving);
      setComposerState(nextCstate);
      onActiveSessionChangeRef.current?.(nextSid);
      if (binding?.setState && isBindingSameProject(pidFilter)) {
        binding.setState({ composer_state: nextCstate });
      }
      setDeleteSessionOpen(false);
      if (nextSid) {
        const nextAsm = await loadSession(nextSid, nextCstate, promptRef.current, { allowCreate: false });
        if (activeSidRef.current === nextSid && sessionGenRef.current === reqGen && nextAsm !== null) {
          await syncToNode({ composer_state: nextCstate, assembled: nextAsm }, true);
        }
      } else {
        setActiveSession({ ...DEFAULT_SESSION, id: "", title: "暂无会话" });
        setActiveMessages([]);
        setActiveTurns([]);
        setSessionImages([]);
        setAssembled(null);
      }
      onSessionsChanged?.();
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
      switchingSessionRef.current = false;
      setDeletingSession(false);
    }
  }, [activeProject, activeSession.project_id, activeSid, binding, deletingSession, loadSession, onSessionsChanged, syncToNode]);

  const handleSnapshotModeChange = React.useCallback(
    async (nextMode: SnapshotMode) => {
      const prevCstate = composerState;
      const nextCstate: ComposerStateData = {
        ...composerState,
        snapshot_mode: nextMode,
      };
      setComposerState(nextCstate);
      if (activeSid) {
        try {
          const res = await xcnApi.updateSession(activeSid, {
            snapshot_mode: nextMode,
            privacy_mode: nextMode,
          });
          if (res.session) setActiveSession(res.session);
          await xcnApi
            .reportSessionFocus(activeSid, {
              node_id: binding?.nodeId != null ? String(binding.nodeId) : "",
              node_title: binding?.nodeTitle || "",
              snapshot_mode: nextMode,
            })
            .catch(() => {});
        } catch (err) {
          setComposerState(prevCstate);
          showToast(
            `切换快照模式失败: ${err instanceof Error ? err.message : String(err)}`,
            true
          );
          return;
        }
      }
      await syncToNode({ composer_state: nextCstate }, false);
      showToast(
        nextMode === "final_only"
          ? "已切换为「仅存结果」：导出时只保留最终输出"
          : "已切换为「完整会话」：导出时保留完整对话与输出配置"
      );
    },
    [composerState, activeSid, binding, syncToNode]
  );

  const handleExportHandoff = React.useCallback(() => {
    if (isPureFinalMode || !activeSid) {
      showToast("当前为「仅存结果」，无完整会话可导出", true);
      return;
    }
    const url = xcnApi.getSessionExportHandoffUrl(activeSid);
    const a = document.createElement("a");
    a.href = url;
    a.download = "";
    document.body.appendChild(a);
    a.click();
    a.remove();
    showToast("正在导出会话包");
  }, [activeSid]);

  const handleImportHandoffFile = React.useCallback(
    async (file: File) => {
      try {
        const res = await xcnApi.importSessionHandoffZip(file);
        const sid = res.session_id;
        const nextCstate: ComposerStateData = {
          project_id: res.session?.project_id || "",
          workflow_key: res.session?.workflow_key || "",
          session_id: sid,
          snapshot_mode: "session",
          attachments: [],
          context_turn_ids: [],
          cached_output_snapshot: null,
        };
        delete nextCstate.final_snapshot;
        delete nextCstate.session_snapshot;
        setComposerState(nextCstate);
        const listRes = await xcnApi.listSessions();
        setSessionsList(listRes.items || []);
        if (res.session) setActiveSession(res.session);
        setActiveMessages((res as { messages?: ChatMessage[] }).messages || []);
        setActiveTurns(res.turns || []);
        setSessionImages(res.images || []);
        setAssembled(res.assembled || null);
        await syncToNode({ composer_state: nextCstate, assembled: res.assembled }, true);
        const missNote = res.stats.missing_attachments
          ? `（${res.stats.missing_attachments} 张附件缺失）`
          : "";
        showToast(
          `已导入会话「${res.session?.title || sid}」（${res.stats.turns_imported} 轮 · ${res.stats.attachments_imported} 张图片）${missNote}`
        );
      } catch (err) {
        showToast(err instanceof Error ? err.message : String(err), true);
      }
    },
    [composerState, syncToNode]
  );

  const handleSlashAction = React.useCallback(
    async (command: string) => {
      if (command === "/studio") onSwitchTab("compose");
      else if (command === "/library") onSwitchTab("library");
      else if (command === "/history") onSwitchTab("history");
      else if (command === "/tags") onSwitchTab("tags");
      else if (command === "/clear") handlePromptChange("");
      else if (command === "/unload") {
        const res = await xcnApi.unloadVram(true);
        if (res.lifecycle) onLifecycleUpdate?.(res.lifecycle);
        showToast("已释放全部显存");
      }
    },
    [onSwitchTab, handlePromptChange, onLifecycleUpdate]
  );

  // Keep live assembled preview synced whenever a new latest run snapshot executes or completes
  const latestSnapSyncKey = latestSnapshot
    ? `${latestSnapshot.id}:${latestSnapshot.status}:${latestSnapshot.cached_from_prev ? 1 : 0}:${latestSnapshot.replayed_messages?.length || 0}`
    : "";
  const prevLatestSnapKeyRef = React.useRef<string>("");
  React.useEffect(() => {
    if (latestSnapshot && liveTrialOverlay) {
      const snapStart = Math.max(
        Number(latestSnapshot.started_at || 0),
        Number(latestSnapshot.created_at || 0)
      );
      if (snapStart >= liveTrialOverlay.createdAt - 0.5) {
        setLiveTrialOverlay(null);
      }
    }
    if (!active || !activeSid || isPureFinalMode || selectedSnapshot ||
        (latestSnapshot && latestSnapshot.session_id !== activeSid)) return;
    if (latestSnapSyncKey === prevLatestSnapKeyRef.current) return;
    prevLatestSnapKeyRef.current = latestSnapSyncKey;
    if (
      latestSnapshot &&
      latestSnapshot.status === "running" &&
      latestSnapshot.cached_from_prev &&
      (!latestSnapshot.replayed_messages || latestSnapshot.replayed_messages.length === 0)
    ) {
      return;
    }
    if (latestSnapshot?.status === "completed" && assembled?.latest_snapshot_id === latestSnapshot.id && !latestSnapshot.replayed_messages?.length) {
      return;
    }
    void xcnApi
      .assembleSession(activeSid, {
        composer_state: { ...composerStateRef.current, session_id: activeSid },
        draft_prompt: promptRef.current,
        seed: seedRef.current,
      })
      .then((res) => {
        if (activeSidRef.current === activeSid && prevLatestSnapKeyRef.current === latestSnapSyncKey && res.assembled) {
          setAssembled(res.assembled);
        }
      })
      .catch(() => {});
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [latestSnapSyncKey, active, activeSid, isPureFinalMode, selectedSnapshot]);

  const effectiveTrialOverlay = React.useMemo<LiveTrialOverlay | null>(() => {
    if (selectedSnapshot || !activeSid) return null;
    if (
      liveTrialOverlay &&
      liveTrialOverlay.sessionId === activeSid &&
      liveTrialOverlay.seed === seed
    ) {
      return liveTrialOverlay;
    }
    if (
      assembled?.trial_cached &&
      assembled.trial_seed === seed &&
      Array.isArray(assembled.trial_replayed_messages) &&
      assembled.trial_replayed_messages.length > 0
    ) {
      return {
        sessionId: activeSid,
        seed,
        replayedMessages: assembled.trial_replayed_messages,
        replayedSeqs: assembled.trial_replayed_seqs || [],
        createdAt: 0,
      };
    }
    return null;
  }, [selectedSnapshot, activeSid, liveTrialOverlay, seed, assembled]);

  const displayMessages = React.useMemo(
    () =>
      selectedSnapshot
        ? buildSnapshotDisplayMessages(selectedSnapshot, activeMessages)
        : buildLiveSessionDisplayMessages(activeMessages, latestSnapshot, effectiveTrialOverlay),
    [selectedSnapshot, activeMessages, latestSnapshot, effectiveTrialOverlay]
  );
  displayMessagesRef.current = displayMessages;

  const runtime = useXcnAssistantRuntime({
    messages: displayMessages,
    isRunning: selectedSnapshot ? false : isRunning,
    prompt,
    onPromptChange: handlePromptChange,
    onSend: handleSendTurn,
    onDeleteMessage: selectedSnapshot ? undefined : handleDeleteMessage,
    onEditMessage: selectedSnapshot
      ? undefined
      : (messageId, nextText) => handleUpdateMessage(messageId, { text: nextText }),
  });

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

  const canDeleteCurrentSession = Boolean(activeSid);
  const fixedResolvedOutputs = React.useMemo<ResolvedOutput[] | undefined>(() => {
    if (!selectedSnapshot || !Array.isArray(selectedSnapshot.outputs) || selectedSnapshot.outputs.length === 0) {
      return undefined;
    }
    return selectedSnapshot.outputs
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
  }, [selectedSnapshot]);

  const liveResolvedOutputs = React.useMemo<ResolvedOutput[] | undefined>(
    () =>
      selectedSnapshot
        ? undefined
        : resolveLiveOutputsWithSnapshot(assembled, latestSnapshot, activeSession.updated_at, {
            trialActive: Boolean(effectiveTrialOverlay),
          }),
    [selectedSnapshot, assembled, latestSnapshot, activeSession.updated_at, effectiveTrialOverlay]
  );

  const effectiveResolvedOutputs = fixedResolvedOutputs ?? liveResolvedOutputs;

  const finalAssembledText = React.useMemo(() => {
    const resolvedTarget = effectiveResolvedOutputs?.find(
      (o) => o.id === targetStringOutput?.id && o.kind === "string"
    );
    if (resolvedTarget && resolvedTarget.kind === "string") {
      return resolvedTarget.value || "";
    }
    return readAssembledPrompt(assembled);
  }, [effectiveResolvedOutputs, assembled, targetStringOutput?.id]);

  if (!active) return null;

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
      <input
        ref={handoffImportRef}
        type="file"
        accept=".zip,.xcn-session.zip"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void handleImportHandoffFile(f);
          e.target.value = "";
        }}
      />

      <ResizablePanelGroup
        id="xcn-compose-split-v1"
        orientation="horizontal"
        defaultLayout={composeLayout.defaultLayout}
        onLayoutChanged={composeLayout.onLayoutChanged}
        className="min-h-0 flex-1"
      >
        {/* Left Resizable Pane: Session Header + Timeline + Composer */}
        <ResizablePanel
          id="compose-chat"
          defaultSize={outputPaneOpen ? "64%" : "100%"}
          minSize="38%"
          className={cn(
            "flex min-h-0 min-w-0 flex-col gap-2 overflow-hidden",
            outputPaneOpen ? "pr-1" : "pr-0"
          )}
        >
          <div className="flex flex-wrap items-center gap-1.5 rounded-xl border border-border bg-card px-2.5 py-2">
            {activeProject && (
              <span
                className={cn(
                  "inline-flex h-7.5 max-w-[148px] shrink-0 items-center gap-1.5 overflow-hidden rounded-md border px-2.5 text-xs font-medium",
                  activeProject.disconnected
                    ? "border-destructive/40 bg-destructive/12 text-destructive"
                    : activeProject.is_temporary
                    ? "border-warning/35 bg-warning/10 text-warning"
                    : "border-border bg-secondary/70 text-secondary-foreground"
                )}
                title={
                  activeProject.is_temporary
                    ? `临时工作流「${activeProject.name}」（在 ComfyUI 保存后自动保留）`
                    : `当前工作流：${activeProject.workflow_key}`
                }
              >
                {activeProject.is_temporary && <Clock className="h-3.5 w-3.5 shrink-0" />}
                <span className="min-w-0 flex-1 truncate">{activeProject.name}</span>
              </span>
            )}
            <Select value={activeSid} onValueChange={(v) => void handleSwitchSession(v)}>
              <SelectTrigger className="h-7.5 min-w-[120px] flex-1 max-w-[220px] text-xs" aria-label="切换会话">
                <SelectValue placeholder="暂无会话" />
              </SelectTrigger>
              <SelectContent container={portalContainer}>
                {sessionOptions.map((s) => {
                  const baseTitle = s.alias ? `${s.title} (@${s.alias})` : s.title;
                  const dup = (duplicateSessionTitles.get(s.title || s.id) || 0) > 1;
                  return (
                    <SelectItem key={s.id} value={s.id}>
                      {baseTitle}
                      {dup ? ` [${s.id.slice(0, 10)}]` : ""} ({s.message_count ?? s.turn_count ?? 0}条)
                    </SelectItem>
                  );
                })}
              </SelectContent>
            </Select>

            <Button size="sm" variant="outline" className="shrink-0" onClick={() => void handleCreateSession()}>
              <Plus className="h-3.5 w-3.5" />
              新会话
            </Button>

            <Popover
              open={renameOpen}
              onOpenChange={(open) => {
                setRenameOpen(open);
                if (open) setRenameTitle(activeSession.title || "");
              }}
            >
              <PopoverTrigger asChild>
                <Button size="icon" variant="ghost" className="shrink-0" title="重命名当前会话" aria-label="重命名当前会话">
                  <Pencil className="h-3.5 w-3.5" />
                </Button>
              </PopoverTrigger>
              <PopoverContent container={portalContainer} className="w-64 space-y-2 p-2.5">
                <div className="text-xs font-semibold">重命名会话</div>
                <Input
                  value={renameTitle}
                  onChange={(e) => setRenameTitle(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && renameTitle.trim()) {
                      e.preventDefault();
                      void xcnApi
                        .updateSession(activeSid, { title: renameTitle.trim() })
                        .then(() => loadSession(activeSid))
                        .then(() => syncToNode({}, true))
                        .then(() => setRenameOpen(false));
                    }
                  }}
                  placeholder="输入会话名称..."
                  className="h-7 text-xs"
                />
                <div className="flex justify-end gap-1">
                  <Button size="xs" variant="ghost" onClick={() => setRenameOpen(false)}>
                    <X className="h-3 w-3" /> 取消
                  </Button>
                  <Button
                    size="xs"
                    variant="default"
                    disabled={!renameTitle.trim()}
                    onClick={() => {
                      void xcnApi
                        .updateSession(activeSid, { title: renameTitle.trim() })
                        .then(() => loadSession(activeSid))
                        .then(() => syncToNode({}, true))
                        .then(() => setRenameOpen(false));
                    }}
                  >
                    <Check className="h-3 w-3" /> 保存
                  </Button>
                </div>
              </PopoverContent>
            </Popover>

            <Button
              size="icon"
              variant="ghost"
              disabled={!canDeleteCurrentSession || deletingSession}
              onClick={() => setDeleteSessionOpen(true)}
              title={canDeleteCurrentSession ? "删除当前会话" : "至少保留 1 个会话"}
              aria-label="删除当前会话"
              className="shrink-0 text-muted-foreground hover:text-destructive disabled:opacity-40"
            >
              <Trash2 className="h-3.5 w-3.5" />
            </Button>

          <div className="ml-auto flex shrink-0 items-center gap-1">
            <Button
              size="icon"
              variant="outline"
              onClick={handleExportHandoff}
              title="导出会话包（含全部消息、输出配置与图片）"
              aria-label="导出会话包"
              className="h-7.5 w-7.5 shrink-0"
            >
              <Download className="h-3.5 w-3.5 text-muted-foreground" />
            </Button>
            <Button
              size="icon"
              variant="outline"
              onClick={() => handoffImportRef.current?.click()}
              title="导入会话包（还原完整消息、输出配置与图片）"
              aria-label="导入会话包"
              className="h-7.5 w-7.5 shrink-0"
            >
              <Upload className="h-3.5 w-3.5 text-muted-foreground" />
            </Button>
          </div>
        </div>

        {selectedSnapshot && (
          <SnapshotControlBar
            snapshot={selectedSnapshot}
            unlockSeed={snapshotUnlockSeed}
            busy={snapshotActionBusy}
            runBusy={runSnapshotBusy}
            canRunSnapshot={canRunSelectedSnapshot}
            onRunSnapshot={onRunSelectedSnapshot}
            onToggleUnlockSeed={(nextUnlock) => onToggleSnapshotUnlockSeed?.(nextUnlock)}
            onExitToLive={() => onExitSnapshotFix?.()}
            onTogglePin={onToggleSelectedSnapshotPin}
            onApplyToSession={() => onApplySelectedSnapshot?.()}
            onForkSession={() => onForkSelectedSnapshot?.()}
            onDeleteOrClear={() => onDeleteSelectedSnapshot?.()}
          />
        )}

        <AssistantRuntimeProvider runtime={runtime}>
          <ChatTimeline
            messages={displayMessages}
            readOnly={Boolean(selectedSnapshot)}
            emptyHint={
              selectedSnapshot?.status === "running"
                ? "正在运行，生成结果会自动显示在这里…"
                : "该快照暂无可展示的对话消息"
            }
            onPinSnapshotEcho={
              selectedSnapshot
                ? onPinSelectedSnapshotEcho
                : latestSnapshot
                ? onPinLatestSnapshotEcho
                : undefined
            }
            highlightedMessageId={highlightedMessageId}
            dependencyNotices={
              selectedSnapshot ? {} : assembled?.replay_summary?.dependency_notices || {}
            }
            referencedMessageIds={referencedMessageIds}
            onUpdateMessage={handleUpdateMessage}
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
            onAddHighlightSnippet={selectedSnapshot ? undefined : handleAddHighlightSnippet}
            defaultFallbackPolicy={config?.replay?.default_fallback_policy ?? "fallback_to_cache"}
            portalContainer={portalContainer}
            className="min-h-[140px]"
          />

          {selectedSnapshot ? (
            <div className="flex shrink-0 items-center justify-between gap-2 rounded-xl border border-border bg-card px-3 py-2 text-[11px] text-muted-foreground">
              <span>
                {selectedSnapshot.status === "running"
                  ? "正在运行，生成结果会自动显示在上方。"
                  : "当前为历史快照；右上角「运行」仍按实时会话执行，如需复现请点上方「按快照运行」。"}
              </span>
            </div>
          ) : (
            <>
              {latestSnapshot &&
                (latestSnapshot.status === "running" || latestSnapshot.status === "error" || latestSnapshot.status === "interrupted") && (
                  <div
                    className={cn(
                      "flex shrink-0 items-center justify-between gap-2 rounded-xl border px-3 py-1.5 text-[11px]",
                      latestSnapshot.status !== "running"
                        ? "border-destructive/35 bg-destructive/10 text-destructive"
                        : "border-primary/35 bg-primary/8 text-foreground"
                    )}
                  >
                    <span className="inline-flex min-w-0 items-center gap-1.5 truncate">
                      {latestSnapshot.status === "running" && (
                        <Loader2 className="h-3 w-3 shrink-0 text-primary motion-safe:animate-spin" />
                      )}
                      <span className="truncate">
                        {latestSnapshot.status === "running"
                          ? `快照 #${latestSnapshot.id} 运行中 · 完成后结果会自动显示在上方`
                          : latestSnapshot.status === "interrupted"
                          ? "运行已中断，未应用本次结果"
                          : `快照 #${latestSnapshot.id} 执行失败${
                              latestSnapshot.error_message ? `：${latestSnapshot.error_message}` : ""
                            }`}
                      </span>
                    </span>
                    <span className="shrink-0 font-mono text-[10px] text-muted-foreground tabular-nums">
                      seed {latestSnapshot.seed}
                    </span>
                  </div>
                )}
              <PromptComposer
              prompt={prompt}
              onPromptChange={handlePromptChange}
              engine={engine}
              onEngineChange={handleEngineChange}
              secondaryEngines={secondaryEngines}
              onSecondaryEnginesChange={setSecondaryEngines}
              primaryDismissed={primaryDismissed}
              onPrimaryDismissedChange={setPrimaryDismissed}
              attachments={composerState.attachments || []}
              onAttachmentsChange={handleAttachmentsChange}
              onUploadFiles={handleUploadFiles}
              sessionImages={sessionImages}
              wiredImageName={binding?.getState().wired_image_name ?? null}
              onPullWiredImage={handlePullWiredImage}
              useContext={composerState.use_context !== false}
              onUseContextChange={(next) => {
                const nextCstate = { ...composerState, use_context: next };
                setComposerState(nextCstate);
                void syncToNode({ composer_state: nextCstate }, false);
              }}
              contextMessageIds={
                composerState.context_message_ids || composerState.context_turn_ids || []
              }
              onContextMessageIdsChange={(nextIds) => {
                const nextCstate = {
                  ...composerState,
                  context_message_ids: nextIds,
                  context_turn_ids: nextIds,
                };
                setComposerState(nextCstate);
                void syncToNode({ composer_state: nextCstate }, false);
              }}
              messages={activeMessages}
              skills={skills}
              {...catalogSources}
              autocompleteSettings={config?.autocomplete}
              isRunning={isRunning}
              onSend={handleSendTurn}
              onStop={handleStopGeneration}
              onSendToAssembly={handleSendDraftToAssembly}
              activeOutputName={targetStringOutput?.name || "prompt"}
              onSlashAction={handleSlashAction}
              onOpenStudioTab={onSwitchTab}
              tagCount={tagCount}
              portalContainer={portalContainer}
            />
            </>
          )}
        </AssistantRuntimeProvider>
        </ResizablePanel>

        {outputPaneOpen && (
          <>
            <ResizableHandle withHandle />

            {/* Right Resizable Pane: WYSIWYG Seed & Trial Strip + Output Patchbay */}
            <ResizablePanel id="compose-right" defaultSize="36%" minSize="260px" className="flex min-h-0 min-w-0 flex-col gap-2 overflow-hidden pl-1.5">
          {selectedSnapshot ? (
            <div className="flex shrink-0 items-center justify-between gap-2 rounded-xl border border-primary/35 bg-primary/8 px-2.5 py-1.5 text-[11px]">
              <span className="inline-flex min-w-0 items-center gap-1.5 truncate font-medium text-foreground">
                {snapshotUnlockSeed ? (
                  <Unlock className="h-3 w-3 shrink-0 text-warning" />
                ) : (
                  <Lock className="h-3 w-3 shrink-0 text-primary" />
                )}
                <span className="truncate">快照 #{selectedSnapshot.id} 输出</span>
              </span>
              <span className="shrink-0 font-mono text-[10px] text-muted-foreground tabular-nums">
                {snapshotUnlockSeed ? `新种子 ${seed}` : `seed ${selectedSnapshot.seed}`}
              </span>
            </div>
          ) : !isPureFinalMode && (
            <div className="flex shrink-0 flex-col gap-1.5 rounded-xl border border-border bg-card px-2.5 py-2">
              <div className="flex flex-wrap items-center gap-1.5">
                <Button
                  size="icon"
                  variant="ghost"
                  disabled={trialBusy || !activeSid}
                  onClick={handleRollSeedAndTrial}
                  title="随机换新种子并试算"
                  aria-label="随机换种并试算"
                  className="h-7.5 w-7.5 shrink-0 text-warning hover:bg-accent hover:text-warning"
                >
                  <Dices className="h-3.5 w-3.5" />
                </Button>
                <Input
                  type="text"
                  inputMode="numeric"
                  aria-label="当前运行种子"
                  title="当前运行种子（运行时先用此种子，提交后按生成后控制更新）"
                  value={seedDraft}
                  onChange={(e) => setSeedDraft(e.target.value.replace(/[^\d]/g, ""))}
                  onBlur={commitSeedDraft}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      e.preventDefault();
                      commitSeedDraft();
                    }
                  }}
                  className="h-7.5 min-w-[96px] flex-1 bg-background/60 px-2 font-mono text-xs tabular-nums"
                />
                <Select
                  value={seedControl}
                  onValueChange={(v) => onSeedControlChange(normalizeSeedControlMode(v))}
                >
                  <SelectTrigger
                    aria-label="生成后控制"
                    title="生成后控制（每次提交运行后更新一次）"
                    className="h-7.5 w-[72px] shrink-0 px-2 text-xs"
                  >
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent container={portalContainer}>
                    <SelectItem value="randomize">随机</SelectItem>
                    <SelectItem value="fixed">固定</SelectItem>
                    <SelectItem value="increment">递增</SelectItem>
                    <SelectItem value="decrement">递减</SelectItem>
                  </SelectContent>
                </Select>
                <Button
                  size="sm"
                  variant="secondary"
                  disabled={trialBusy || !activeSid}
                  onClick={() => void handleRunTrial()}
                  title="按当前种子试算输出，本次运行将直接使用此结果"
                  className="h-7.5 shrink-0 gap-1 px-2.5 text-xs"
                >
                  {trialBusy ? (
                    <Loader2 className="h-3.5 w-3.5 motion-safe:animate-spin" />
                  ) : (
                    <Play className="h-3.5 w-3.5 text-primary" />
                  )}
                  试算
                </Button>
              </div>
            </div>
          )}

          <OutputPatchbay
          layout="panel"
          outputs={sessionOutputs}
          resolvedOutputs={effectiveResolvedOutputs}
          activeOutputId={activeOutputId}
          onSelectOutput={setActiveOutputId}
          onChangeOutputs={(nextOutputs, meta) => void handleCommitOutputs(nextOutputs, meta)}
          canUndoOutputs={outputUndoStack.length > 0}
          onUndoOutputs={handleUndoOutputs}
          turns={activeTurns}
          messages={displayMessages}
          replaySummary={selectedSnapshot ? null : assembled?.replay_summary || null}
          onLockAllMessages={handleLockAllMessages}
          sessionImages={sessionImages}
          wiredImageName={binding?.getState().wired_image_name ?? null}
          onUploadImageForOutput={handleUploadImageForOutput}
          canvasPorts={canvasPorts}
          onAdoptExtraCanvasSlot={handleAdoptExtraCanvasSlot}
          onRemoveExtraCanvasSlot={handleRemoveExtraCanvasSlot}
          draftPrompt={prompt}
          joinMode={activeSession.join_mode}
          onFocusTurn={(msgId) => {
            setHighlightedMessageId(msgId);
            window.setTimeout(() => setHighlightedMessageId(null), 1100);
          }}
          rulesEnabled={Boolean(composerState.rules_enabled)}
          onRulesEnabledChange={(enabled) => void handleRulesEnabledChange(enabled)}
          portalContainer={portalContainer}
          className="min-h-0 flex-1"
        />

        <div className="flex shrink-0 flex-col gap-2 rounded-xl border border-border bg-card px-2.5 py-2">
          <div className="flex items-center justify-between gap-2">
            <span
              className="text-[11px] text-muted-foreground"
              title="设置保存工作流时携带的信息范围"
            >
              保存方式
            </span>
            <div
              role="group"
              aria-label="选择工作流保存方式"
              className="inline-flex items-center rounded-md bg-muted p-0.5 text-[11px]"
            >
              <button
                type="button"
                onClick={() => handleSnapshotModeChange("session")}
                aria-pressed={snapshotMode === "session"}
                title="保留完整对话记录、输出配置与最终结果"
                className={
                  snapshotMode === "session"
                    ? "rounded bg-background px-2 py-0.5 font-medium text-foreground ring-1 ring-border transition-colors duration-150"
                    : "rounded px-2 py-0.5 text-muted-foreground hover:text-foreground transition-colors duration-150"
                }
              >
                完整会话
              </button>
              <button
                type="button"
                onClick={() => handleSnapshotModeChange("final_only")}
                aria-pressed={snapshotMode === "final_only"}
                title="仅保留本次最终结果，不包含历史对话与草稿"
                className={
                  snapshotMode === "final_only"
                    ? "rounded bg-background px-2 py-0.5 font-medium text-foreground ring-1 ring-border transition-colors duration-150"
                    : "rounded px-2 py-0.5 text-muted-foreground hover:text-foreground transition-colors duration-150"
                }
              >
                仅存结果
              </button>
            </div>
          </div>

          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] text-muted-foreground">
              {binding ? "已同步至节点" : "独立模式"}
            </span>

            <Popover
              open={saveLibOpen}
              onOpenChange={(open) => {
                setSaveLibOpen(open);
                if (open) {
                  const firstSeg = finalAssembledText.split(/[,\n]/)[0]?.trim() || "Assembled Prompt";
                  setSaveLibTitle(firstSeg.slice(0, 32));
                }
              }}
            >
              <PopoverTrigger asChild>
                <Button size="sm" variant="outline" disabled={!finalAssembledText}>
                  <Save className="h-3.5 w-3.5 text-muted-foreground" />
                  存入词库
                </Button>
              </PopoverTrigger>
            <PopoverContent container={portalContainer} align="end" className="w-72 space-y-2 p-2.5">
              <div className="text-xs font-semibold">存入提示词库</div>
              <Input
                value={saveLibTitle}
                onChange={(e) => setSaveLibTitle(e.target.value)}
                placeholder="条目标题..."
                className="h-7 text-xs"
              />
              <div className="flex justify-end gap-1">
                <Button size="xs" variant="ghost" onClick={() => setSaveLibOpen(false)}>
                  取消
                </Button>
                <Button
                  size="xs"
                  variant="default"
                  onClick={() => {
                    if (!finalAssembledText) return;
                    void xcnApi
                      .createPrompt({
                        title: saveLibTitle.trim() || "Assembled Prompt",
                        content: finalAssembledText,
                        kind: "full",
                        folder: "Assembled",
                      })
                      .then(() => {
                        setSaveLibOpen(false);
                        onMetaChanged?.();
                        showToast("已存入提示词库");
                      })
                      .catch((err) => showToast(err instanceof Error ? err.message : String(err), true));
                  }}
                >
                  确认存入
                </Button>
              </div>
            </PopoverContent>
            </Popover>
          </div>
        </div>
            </ResizablePanel>
          </>
        )}
      </ResizablePanelGroup>

      <Dialog
        open={deleteSessionOpen}
        onOpenChange={(open) => {
          if (!open && !deletingSession) setDeleteSessionOpen(false);
        }}
      >
        <DialogContent container={portalContainer} className="w-[min(28rem,88vw)]" hideClose>
          <DialogHeader>
            <DialogTitle>删除会话</DialogTitle>
            <DialogDescription>
              确认永久删除会话「{activeSession.title || activeSid}」？其全部对话消息与运行快照将一并清除且无法恢复。
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button
              type="button"
              variant="ghost"
              disabled={deletingSession}
              onClick={() => setDeleteSessionOpen(false)}
            >
              取消
            </Button>
            <Button
              type="button"
              variant="destructive"
              disabled={deletingSession}
              onClick={() => void handleDeleteSession()}
            >
              {deletingSession ? "删除中…" : "确认删除"}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  );
};
