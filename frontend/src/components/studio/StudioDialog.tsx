import * as React from "react";
import { createRoot, type Root } from "react-dom/client";
import {
  BookOpen,
  Cpu,
  Eraser,
  History,
  Link2,
  MessageSquare,
  Puzzle,
  X,
} from "lucide-react";
import {
  showToast,
  xcnApi,
  type AssembledOutput,
  type AttachmentMeta,
  type FinalOutputSnapshot,
  type FinalOutputSnapshotEntry,
  type LifecycleStatus,
  type LlmModelInfo,
  type OutputSpec,
  type ProcessorSpecInfo,
  type SessionSnapshotPayload,
  type SkillItem,
  type SnapshotMode,
  type StatusResponse,
  type TaggerModelInfo,
  type XcnConfig,
} from "@/lib/api";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import type { StudioTabId } from "@/components/composer/PromptComposer";
import { cn } from "@/lib/utils";
import { AssetsTab, type AssetsTabProps } from "./AssetsTab";
import { ComposeTab, type PendingComposerInsert } from "./ComposeTab";
import { ExtensionsTab, type ExtensionsTabProps } from "./ExtensionsTab";
import { HistoryTab } from "./HistoryTab";
import { RolesSettingsTab } from "./RolesSettingsTab";

export interface ComposerStateData {
  session_id?: string;
  snapshot_mode?: SnapshotMode;
  final_snapshot?: FinalOutputSnapshot | null;
  session_snapshot?: SessionSnapshotPayload | null;
  use_context?: boolean;
  custom_system_prompt?: string;
  context_turn_ids?: number[];
  context_message_ids?: number[];
  attachments?: AttachmentMeta[];
  rules_enabled?: boolean;
  use_wired_image?: boolean;
  llm_use_wired_image?: boolean;
  cached_output_snapshot?: {
    session_id: string;
    prompt: string;
    negative: string;
    raw_prompt: string;
    outputs?: FinalOutputSnapshotEntry[];
  } | null;
  [key: string]: unknown;
}

export interface CanvasPortInfo {
  slotIndex: number;
  name: string;
  type: string;
  wired: boolean;
  linkCount: number;
}

export interface SyncOutputPortsOptions {
  sessionId?: string;
  removedIndex?: number;
  removedPortId?: string;
  preserveWiredExtras?: boolean;
}

export interface NodeStateSnapshot {
  prompt: string;
  engine: string;
  llm_task: string;
  queue_mode: "frozen" | "live";
  seed: number;
  auto_archive: boolean;
  composer_state: ComposerStateData;
  assembled?: AssembledOutput;
  wired_image_name?: string | null;
}

export interface NodeBinding {
  nodeId?: number | string;
  nodeTitle?: string;
  getState: () => NodeStateSnapshot;
  setState: (patch: Partial<NodeStateSnapshot>) => void;
  getCanvasPorts?: () => CanvasPortInfo[];
  syncOutputPorts?: (outputs: OutputSpec[], opts?: SyncOutputPortsOptions) => CanvasPortInfo[];
  syncUI?: () => Promise<void> | void;
  reloadSession?: (sessionId?: string | null) => Promise<void> | void;
  waitForRestore?: () => Promise<void>;
  subscribeState?: (listener: () => void) => () => void;
}

// --- Top-layer exit animation detection (modern-web-guidance: animate-to-from-top-layer) ---
let _supportsDisplayTransition: boolean | undefined;

function canTransitionDisplay(): boolean {
  if (_supportsDisplayTransition !== undefined) return _supportsDisplayTransition;
  if (
    typeof window === "undefined" ||
    !window.CSS?.supports?.("transition-behavior", "allow-discrete") ||
    !document.body
  ) {
    return false;
  }
  const probe = document.createElement("div");
  probe.style.cssText = "transition: display 1s allow-discrete; display: block;";
  document.body.appendChild(probe);
  getComputedStyle(probe).display;
  probe.style.display = "none";
  _supportsDisplayTransition = getComputedStyle(probe).display === "block";
  probe.remove();
  return _supportsDisplayTransition;
}

function supportsTopLayerExit(): boolean {
  if (typeof window === "undefined") return false;
  return Boolean(window.CSS?.supports?.("overlay", "auto") && canTransitionDisplay());
}

async function closeTopLayer(dialogEl: HTMLDialogElement | null): Promise<void> {
  if (!dialogEl || !dialogEl.open) return;
  if (!supportsTopLayerExit()) {
    dialogEl.setAttribute("data-closing", "");
    const animations = dialogEl.getAnimations({ subtree: true });
    if (animations.length > 0) {
      await Promise.race([
        Promise.allSettled(animations.map((a) => a.finished)),
        new Promise<void>((resolve) => window.setTimeout(resolve, 400)),
      ]);
    }
    if (!dialogEl.hasAttribute("data-closing")) return;
    dialogEl.removeAttribute("data-closing");
  }
  dialogEl.close();
}

function formatVramLabel(lifecycle: LifecycleStatus | null): {
  text: string;
  title: string;
  tone: "idle" | "warm" | "hot" | "running";
} {
  if (!lifecycle) return { text: "显存检测中", title: "正在检测显存状态", tone: "idle" };
  const state = String(lifecycle.state || "idle");
  const tier = String(lifecycle.tier || (state === "running" ? "running" : state === "cached" ? "vram_hot" : "unloaded"));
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
  const warmPart = warmList.length > 0 ? ` · 运存已预热 ${warmList.map((m) => m.name).join(", ")}` : "";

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
      text: `显存热驻留${ttl} · ${vramPart}`,
      title: `L2 显存热驻留：${lifecycle.active_model || "本地模型"}（连聊 0ms 免重载，出图或超时自动归还显存）${ramPart}${warmPart}`,
      tone: "hot",
    };
  }
  if (tier === "ram_warm") {
    return {
      text: `运存已预热 · ${vramPart}`,
      title: `L1 运存已预热（0 MB 显存占用）${warmPart}${ramPart}`,
      tone: "warm",
    };
  }
  return {
    text: vramPart,
    title: `当前空闲，无显存占用${ramPart}`,
    tone: "idle",
  };
}

interface StudioOpenState {
  openSeq: number;
  binding: NodeBinding | null;
  tab: StudioTabId;
}

interface StudioDialogProps {
  openState: StudioOpenState;
  onCloseComplete?: () => void;
}

type StudioRoute =
  | { primary: "compose" | "history" | "roles" }
  | { primary: "assets"; assetSub: NonNullable<AssetsTabProps["subTab"]> }
  | { primary: "extensions"; extSub: NonNullable<ExtensionsTabProps["subTab"]> };

const STUDIO_ROUTES = {
  compose: { primary: "compose" },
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

const TAB_TRIGGER_CLASS = "shrink-0 scroll-mx-3 gap-1.5";
const SCROLL_PANEL_CLASS = "mt-0 min-h-0 flex-1 overflow-y-auto overflow-x-hidden p-4 [scrollbar-gutter:stable]";

export const StudioDialog: React.FC<StudioDialogProps> = ({ openState, onCloseComplete }) => {
  const [dialogEl, setDialogEl] = React.useState<HTMLDialogElement | null>(null);
  const dialogRef = React.useRef<HTMLDialogElement | null>(null);
  const tabListRef = React.useRef<HTMLDivElement | null>(null);
  const [route, setRoute] = React.useState(() => resolveStudioRoute(openState.tab));
  const activeTab = route.primary;
  const [binding, setBinding] = React.useState<NodeBinding | null>(openState.binding);
  const [isOpen, setIsOpen] = React.useState(false);

  const [statusData, setStatusData] = React.useState<StatusResponse | null>(null);
  const [lifecycle, setLifecycle] = React.useState<LifecycleStatus | null>(null);
  const [config, setConfig] = React.useState<XcnConfig | null>(null);
  const [skills, setSkills] = React.useState<SkillItem[]>([]);
  const [llmModels, setLlmModels] = React.useState<LlmModelInfo[]>([]);
  const [taggerModels, setTaggerModels] = React.useState<TaggerModelInfo[]>([]);
  const [processors, setProcessors] = React.useState<ProcessorSpecInfo[]>([]);
  const [unloading, setUnloading] = React.useState(false);
  const [pendingInsert, setPendingInsert] = React.useState<PendingComposerInsert | null>(null);

  const insertSeqRef = React.useRef(1);
  const refreshVersion = React.useRef(0);
  const pressedOutsideRef = React.useRef(false);
  const lastInnerOverlayEscRef = React.useRef(0);

  const setDialogRef = React.useCallback((el: HTMLDialogElement | null) => {
    dialogRef.current = el;
    setDialogEl(el);
  }, []);

  const switchTab = React.useCallback((tab: StudioTabId) => {
    setRoute(resolveStudioRoute(tab));
  }, []);

  const refreshMeta = React.useCallback(async () => {
    const version = ++refreshVersion.current;
    const [statusResult, configResult] = await Promise.allSettled([xcnApi.status(), xcnApi.getConfig()]);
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
      showToast(`加载工作台状态失败 · ${error instanceof Error ? error.message : String(error)}`, true);
    }
  }, []);

  // Open dialog whenever `openState.openSeq` increments
  React.useEffect(() => {
    if (openState.openSeq === 0) return;
    const el = dialogRef.current;
    if (!el) return;

    if (openState.binding !== undefined) {
      setBinding(openState.binding);
    }
    switchTab(openState.tab);
    if (!el.open) {
      el.removeAttribute("data-closing");
      el.showModal();
    }
    setIsOpen(true);
    void refreshMeta();
  }, [openState, refreshMeta, switchTab]);

  React.useEffect(() => {
    if (!isOpen) return;
    tabListRef.current?.querySelector<HTMLElement>('[aria-selected="true"]')
      ?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [activeTab, isOpen]);

  // Light-dismiss fallback for browsers without native `closedBy`
  React.useEffect(() => {
    const el = dialogEl;
    if (!el || "closedBy" in HTMLDialogElement.prototype) return;

    const isOutside = (e: PointerEvent) => {
      const r = el.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };

    const onDown = (e: PointerEvent) => {
      pressedOutsideRef.current = isOutside(e);
    };
    const onUp = (e: PointerEvent) => {
      if (pressedOutsideRef.current && isOutside(e)) {
        pressedOutsideRef.current = false;
        void closeTopLayer(el);
      }
    };

    el.addEventListener("pointerdown", onDown);
    el.addEventListener("pointerup", onUp);
    return () => {
      el.removeEventListener("pointerdown", onDown);
      el.removeEventListener("pointerup", onUp);
    };
  }, [dialogEl]);

  const handleClose = React.useCallback(() => {
    void closeTopLayer(dialogRef.current);
  }, []);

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
    (text: string, mode: "append" | "replace" = "append") => {
      const seq = insertSeqRef.current++;
      setPendingInsert({ seq, text, mode });
      switchTab("compose");
      showToast("已插入到输入框");
    },
    [switchTab]
  );

  const handleConsumePendingInsert = React.useCallback((seq: number) => {
    setPendingInsert((prev) => (prev && prev.seq === seq ? null : prev));
  }, []);

  const vramMeta = formatVramLabel(lifecycle);
  const promptsCount = Number(statusData?.db?.prompts ?? 0);
  const historyCount = Number(statusData?.db?.history ?? 0);
  const totalTags = Number(statusData?.tags?.total_tags ?? 0);
  const tagsBadge =
    totalTags > 1000 ? `${Math.round(totalTags / 1000)}k` : String(totalTags);
  const wildcardsCount = Number(statusData?.wildcards_count ?? 0);
  const assetsCount = promptsCount + wildcardsCount + totalTags;
  const assetsBadge =
    assetsCount >= 10000 ? `${Math.round(assetsCount / 1000)}k` : assetsCount.toLocaleString();

  return (
    <dialog
      ref={setDialogRef}
      className="xcn-studio-dialog xcn-scope"
      aria-labelledby="xcn-studio-title"
      {...({ closedby: "any" } as Record<string, unknown>)}
      onKeyDownCapture={(e) => {
        if (e.key === "Escape") {
          const el = dialogRef.current;
          const hasInnerOverlay = Boolean(
            el?.querySelector(
              '[data-state="open"][role="dialog"], [data-radix-popper-content-wrapper]'
            )
          );
          lastInnerOverlayEscRef.current = hasInnerOverlay ? performance.now() : 0;
        }
      }}
      onCancel={(e) => {
        e.preventDefault();
        const el = dialogRef.current;
        const hasInnerOverlay = Boolean(
          el?.querySelector(
            '[data-state="open"][role="dialog"], [data-radix-popper-content-wrapper]'
          )
        );
        const dismissedInnerJustNow =
          lastInnerOverlayEscRef.current > 0 &&
          performance.now() - lastInnerOverlayEscRef.current < 150;
        if (hasInnerOverlay || dismissedInnerJustNow) {
          return;
        }
        void closeTopLayer(el);
      }}
      onClose={() => {
        if (dialogRef.current) {
          dialogRef.current.returnValue = "";
        }
        setIsOpen(false);
        onCloseComplete?.();
      }}
      onKeyDown={(e) => e.stopPropagation()}
      onKeyUp={(e) => e.stopPropagation()}
      onKeyPress={(e) => e.stopPropagation()}
      onWheel={(e) => e.stopPropagation()}
    >
      {/* Studio Header */}
      <header className="flex shrink-0 flex-wrap items-center justify-between gap-3 border-b border-border bg-card px-4 py-3">
        <div className="flex min-w-0 flex-wrap items-center gap-2.5">
          <div className="flex flex-col">
            <div className="flex items-center gap-2">
              <h1
                id="xcn-studio-title"
                className="text-sm font-semibold tracking-tight text-foreground"
              >
                提示词工作台
              </h1>
              {binding ? (
                <Badge variant="secondary" className="gap-1 text-[10.5px]">
                  <Link2 className="h-3 w-3" />
                  {binding.nodeId !== undefined ? `节点 #${binding.nodeId}` : "已绑定"}
                </Badge>
              ) : (
                <Badge variant="secondary" className="text-[10.5px]">
                  独立模式
                </Badge>
              )}
            </div>
            <span className="text-[11px] text-muted-foreground">
              XCN Every Prompt · 三级运存/显存智能调度 · 流式响应
            </span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div
            data-state={lifecycle?.state || "idle"}
            title={vramMeta.title}
            className="inline-flex items-center gap-1.5 px-1.5 text-xs text-muted-foreground tabular-nums"
          >
            <span
              className={cn(
                "h-1.5 w-1.5 rounded-full",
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
            size="sm"
            variant="outline"
            disabled={unloading}
            onClick={() => void handleUnloadVram()}
            title="释放本插件与 ComfyUI 占用的显存"
          >
            <Eraser className="h-3.5 w-3.5 text-muted-foreground" />
            {unloading ? "释放中..." : "释放显存"}
          </Button>

          <Button
            size="sm"
            variant="ghost"
            onClick={handleClose}
            aria-label="关闭工作台"
          >
            <X className="h-3.5 w-3.5" />
            关闭
          </Button>
        </div>
      </header>

      <Tabs
        value={activeTab}
        onValueChange={(value) => switchTab(value as StudioRoute["primary"])}
        activationMode="manual"
        className="flex min-h-0 flex-1 flex-col overflow-hidden"
      >
        <div className="shrink-0 overflow-x-auto border-b border-border bg-background px-4 py-2">
          <TabsList ref={tabListRef} aria-label="提示词工作台" className="w-max">
            <TabsTrigger value="compose" className={TAB_TRIGGER_CLASS}>
              <MessageSquare className="size-3.5" aria-hidden="true" />
              会话编排
            </TabsTrigger>
            <TabsTrigger value="assets" className={TAB_TRIGGER_CLASS}>
              <BookOpen className="size-3.5" aria-hidden="true" />
              词库词典
              <Badge variant="pill" className="px-1.5 py-0 text-[10px]">
                {assetsBadge}
              </Badge>
            </TabsTrigger>
            <TabsTrigger value="history" className={TAB_TRIGGER_CLASS}>
              <History className="size-3.5" aria-hidden="true" />
              历史存档
              <Badge variant="pill" className="px-1.5 py-0 text-[10px]">
                {historyCount.toLocaleString()}
              </Badge>
            </TabsTrigger>
            <TabsTrigger value="extensions" className={TAB_TRIGGER_CLASS}>
              <Puzzle className="size-3.5" aria-hidden="true" />
              规则工具
            </TabsTrigger>
            <TabsTrigger value="roles" className={TAB_TRIGGER_CLASS}>
              <Cpu className="size-3.5" aria-hidden="true" />
              角色设置
            </TabsTrigger>
          </TabsList>
        </div>

        <TabsContent
          value="compose"
          forceMount
          hidden={activeTab !== "compose"}
          className={cn(
            "mt-0 min-h-0 flex-1 flex-col overflow-hidden p-4",
            activeTab === "compose" && "flex"
          )}
        >
          <ComposeTab
            active={isOpen && activeTab === "compose"}
            portalContainer={dialogEl}
            binding={binding}
            openTick={openState.openSeq}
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
          />
        </TabsContent>

        <TabsContent value="assets" forceMount hidden={activeTab !== "assets"} className={SCROLL_PANEL_CLASS}>
          <AssetsTab
            active={isOpen && activeTab === "assets"}
            subTab={route.primary === "assets" ? route.assetSub : "presets"}
            onSubTabChange={(assetSub) => setRoute({ primary: "assets", assetSub })}
            portalContainer={dialogEl}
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
            portalContainer={dialogEl}
            onInsertToComposer={handleInsertToComposer}
          />
        </TabsContent>

        <TabsContent value="extensions" forceMount hidden={activeTab !== "extensions"} className={SCROLL_PANEL_CLASS}>
          <ExtensionsTab
            active={isOpen && activeTab === "extensions"}
            subTab={route.primary === "extensions" ? route.extSub : "rules"}
            onSubTabChange={(extSub) => setRoute({ primary: "extensions", extSub })}
            portalContainer={dialogEl}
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
            portalContainer={dialogEl}
            config={config}
            onConfigSaved={refreshMeta}
            onLifecycleUpdate={setLifecycle}
            hideSkillsSubTab={true}
          />
        </TabsContent>
      </Tabs>
    </dialog>
  );
};

// =========================================================================
// Singleton Controller for ComfyUI Canvas & NodeWorkbench
// =========================================================================

const STUDIO_HOST_ID = "xcn-every-prompt-studio-host";
let studioRoot: Root | null = null;
let studioHostEl: HTMLElement | null = null;
let currentOpenSeq = 0;
let lastState: StudioOpenState = {
  openSeq: 0,
  binding: null,
  tab: "compose",
};

function ensureStudioHost(): Root {
  if (!studioHostEl || !document.body.contains(studioHostEl)) {
    studioHostEl = document.getElementById(STUDIO_HOST_ID);
    if (!studioHostEl) {
      studioHostEl = document.createElement("div");
      studioHostEl.id = STUDIO_HOST_ID;
      document.body.appendChild(studioHostEl);
    }
    studioRoot = createRoot(studioHostEl);
  } else if (!studioRoot) {
    studioRoot = createRoot(studioHostEl);
  }
  return studioRoot;
}

export function openStudio(
  binding: NodeBinding | null = null,
  tab: StudioTabId = "compose"
): void {
  if (typeof document === "undefined") return;
  const root = ensureStudioHost();
  currentOpenSeq += 1;
  lastState = {
    openSeq: currentOpenSeq,
    binding: binding ?? lastState.binding,
    tab,
  };
  root.render(<StudioDialog openState={lastState} />);
}

export function closeStudio(): void {
  if (typeof document === "undefined") return;
  const dialog = studioHostEl?.querySelector("dialog.xcn-studio-dialog");
  if (dialog instanceof HTMLDialogElement) {
    void closeTopLayer(dialog);
  }
}
