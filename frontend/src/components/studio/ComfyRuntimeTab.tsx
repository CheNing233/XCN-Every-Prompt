import { matchesProjectCanvas, promptMatchesProject } from "@/lib/comfy-runtime";
import * as React from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Clock,
  Copy,
  Dices,
  ExternalLink,
  FileCode2,
  Film,
  HelpCircle,
  Layers,
  Link2,
  Loader2,
  Play,
  RefreshCw,
  Reply,
  Square,
  Trash2,
  Upload,
  Wifi,
  WifiOff,
  ZoomIn,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { openImagePreview, type ImagePreviewItem } from "@/components/ui/ImagePreviewModal";
import { Input } from "@/components/ui/input";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { copyPluginImage } from "@/lib/image-copy";
import { cn } from "@/lib/utils";
import type { WorkflowProject } from "@/lib/api";
import type { CanvasTabInfo } from "@/lib/canvas-bridge";
import {
  MAX_SEED,
  generateRandomSeed,
  normalizeSeedControlMode,
  type ComfyApiPrompt,
  type ComfyHistoryEntry,
  type ComfyHistoryMediaItem,
  type ComfyLiveProgress,
  type ComfyLoadedWorkflow,
  type ComfyQueueSnapshot,
  type SeedControlMode,
} from "@/lib/comfy-runtime";

export interface ComfyRuntimeTabProps {
  active: boolean;
  portalContainer?: HTMLElement | null;
  activeSessionId: string;
  activeProject?: WorkflowProject | null;
  wsConnected: boolean;
  runtimeAvailable: boolean;
  queue: ComfyQueueSnapshot;
  queueRemaining: number;
  progress: ComfyLiveProgress | null;
  canvasTabs: CanvasTabInfo[];
  activeCanvasTab: CanvasTabInfo | null;
  sourceTabId?: string;
  usingLiveCanvas: boolean;
  usingCachedProjectWorkflow?: boolean;
  useOverrideTemplate?: boolean;
  canRunWorkflow?: boolean;
  loadedWorkflow: ComfyLoadedWorkflow | null;
  history: ComfyHistoryEntry[];
  loading: boolean;
  submitting: boolean;
  bindSession: boolean;
  seed: number;
  seedControl: SeedControlMode;
  onBindSessionChange: (v: boolean) => void;
  onSeedChange: (nextSeed: number) => void;
  onSeedControlChange: (nextMode: SeedControlMode) => void;
  onSelectCanvasTab: (tabId: string) => void;
  onUseLiveCanvas: () => void;
  onPingCanvasTabs: () => void;
  onImportWorkflowFile: (file: File) => Promise<void> | void;
  onClearLoadedWorkflow: () => void;
  onRunWorkflow: (promptOverride?: ComfyApiPrompt, labelOverride?: string) => Promise<void> | void;
  onInterrupt: () => Promise<void> | void;
  onCancelPending: (promptId: string) => Promise<void> | void;
  onClearPending: () => Promise<void> | void;
  onRefreshAll: () => Promise<void> | void;
  onSelectHistoryAsWorkflow: (entry: ComfyHistoryEntry) => void;
  onEchoHistoryToSession: (
    entry: ComfyHistoryEntry,
    singleItem?: ComfyHistoryMediaItem
  ) => Promise<void> | void;
  onDeleteHistoryItem: (promptId: string) => Promise<void> | void;
}

function formatTimeMs(ms?: number): string {
  if (!ms) return "";
  const d = new Date(ms);
  if (Number.isNaN(d.getTime())) return "";
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

export const ComfyRuntimeTab: React.FC<ComfyRuntimeTabProps> = ({
  active,
  portalContainer,
  activeSessionId,
  activeProject = null,
  wsConnected,
  runtimeAvailable,
  queue,
  queueRemaining,
  progress,
  canvasTabs,
  activeCanvasTab,
  sourceTabId,
  usingLiveCanvas,
  usingCachedProjectWorkflow = false,
  useOverrideTemplate = false,
  canRunWorkflow,
  loadedWorkflow,
  history,
  loading,
  submitting,
  bindSession,
  seed,
  seedControl,
  onBindSessionChange,
  onSeedChange,
  onSeedControlChange,
  onSelectCanvasTab,
  onUseLiveCanvas,
  onPingCanvasTabs,
  onImportWorkflowFile,
  onClearLoadedWorkflow,
  onRunWorkflow,
  onInterrupt,
  onCancelPending,
  onClearPending,
  onRefreshAll,
  onSelectHistoryAsWorkflow,
  onEchoHistoryToSession,
  onDeleteHistoryItem,
}) => {
  const fileInputRef = React.useRef<HTMLInputElement | null>(null);
  const [echoBusyKey, setEchoBusyKey] = React.useState<string | null>(null);
  const [copyBusyKey, setCopyBusyKey] = React.useState<string | null>(null);
  const [copiedKey, setCopiedKey] = React.useState<string | null>(null);
  const copiedTimerRef = React.useRef<number | null>(null);
  const [onlyWithMedia, setOnlyWithMedia] = React.useState(false);

  React.useEffect(() => {
    return () => {
      if (copiedTimerRef.current != null) window.clearTimeout(copiedTimerRef.current);
    };
  }, []);

  const handleCopyMediaImage = async (
    item: ComfyHistoryMediaItem,
    actionKey: string,
    includeMetadata: boolean
  ) => {
    if (copyBusyKey) return;
    setCopyBusyKey(actionKey);
    try {
      const res = await copyPluginImage(
        {
          source: "comfy",
          filename: item.filename,
          subfolder: item.subfolder || "",
          type: item.type || "output",
        },
        { includeMetadata }
      );
      if (res.ok) {
        setCopiedKey(actionKey);
        if (copiedTimerRef.current != null) window.clearTimeout(copiedTimerRef.current);
        copiedTimerRef.current = window.setTimeout(() => setCopiedKey(null), 1600);
      }
    } finally {
      setCopyBusyKey(null);
    }
  };

  const isRunning = queue.running.length > 0 || queueRemaining > 0 || Boolean(progress?.nodeId);
  const pct =
    progress && progress.max && progress.max > 0
      ? Math.min(100, Math.max(0, Math.round(((progress.value || 0) / progress.max) * 100)))
      : null;

  const filteredHistory = React.useMemo(() => {
    if (!onlyWithMedia) return history;
    return history.filter((h) => h.mediaItems.length > 0);
  }, [history, onlyWithMedia]);

  if (!active) return null;

  const handleEcho = async (entry: ComfyHistoryEntry, item?: ComfyHistoryMediaItem) => {
    const key = item ? `${entry.promptId}:${item.filename}` : entry.promptId;
    if (echoBusyKey) return;
    setEchoBusyKey(key);
    try {
      await onEchoHistoryToSession(entry, item);
    } finally {
      setEchoBusyKey(null);
    }
  };

  return (
    <div className="mx-auto flex w-full max-w-6xl flex-col gap-4">
      <input
        ref={fileInputRef}
        type="file"
        accept=".json,application/json"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void onImportWorkflowFile(f);
          e.target.value = "";
        }}
      />

      {!runtimeAvailable && (
        <div className="flex items-center justify-between gap-3 rounded-xl border border-warning/40 bg-card px-4 py-3 text-xs text-muted-foreground">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 shrink-0 text-warning" />
            <span>未检测到同源 ComfyUI 运行时接口（/queue、/history）。当前仍可正常使用提示词对话与本地模型。</span>
          </div>
          <Button size="sm" variant="outline" onClick={() => void onRefreshAll()}>
            <RefreshCw className="h-3.5 w-3.5" />
            重试检测
          </Button>
        </div>
      )}

      {/* Top Strip: Workflow Runner + Live Queue */}
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
        {/* Active Workflow Control Card */}
        <section className="flex flex-col gap-3 rounded-xl border border-border bg-card p-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Layers className="h-4 w-4 text-primary" />
              <h2 className="text-xs font-semibold text-foreground">工作流运行控制</h2>
              {usingLiveCanvas && activeCanvasTab ? (
                <Badge variant="secondary" className="gap-1 text-[10.5px] text-success">
                  <Link2 className="h-3 w-3" />
                  实时关联画布
                </Badge>
              ) : usingCachedProjectWorkflow && activeProject ? (
                <Badge variant="secondary" className="gap-1 text-[10.5px] text-info">
                  已缓存工作流
                </Badge>
              ) : useOverrideTemplate && loadedWorkflow ? (
                <Badge variant="secondary" className="text-[10.5px]">
                  {loadedWorkflow.source === "file" ? "API 文件" : "历史模板"}
                </Badge>
              ) : !activeProject && loadedWorkflow ? (
                <Badge variant="secondary" className="text-[10.5px]">
                  {loadedWorkflow.source === "file" ? "API 文件" : "历史模板"}
                </Badge>
              ) : null}
            </div>
            <div className="flex items-center gap-1.5">
              <Button
                size="xs"
                variant="outline"
                onClick={onPingCanvasTabs}
                title="重新探测浏览器中打开的 ComfyUI 激活标签页"
              >
                <RefreshCw className="h-3 w-3" />
                检测画布
              </Button>
              {!usingLiveCanvas && activeCanvasTab && (
                <Button
                  size="xs"
                  variant="secondary"
                  onClick={onUseLiveCanvas}
                  title="切回自动跟随 ComfyUI 当前激活标签页"
                >
                  切回激活画布
                </Button>
              )}
              <Button
                size="xs"
                variant="ghost"
                onClick={() => fileInputRef.current?.click()}
                title="离线兜底：手动导入 ComfyUI「导出 (API)」格式的 JSON 工作流"
              >
                <Upload className="h-3 w-3" />
                导入 JSON
              </Button>
              {!usingLiveCanvas && loadedWorkflow && (
                <Button
                  size="xs"
                  variant="ghost"
                  onClick={onClearLoadedWorkflow}
                  title="清除当前工作流模板"
                >
                  清除
                </Button>
              )}
            </div>
          </div>

          {usingLiveCanvas && activeCanvasTab ? (
            <div className="space-y-2 rounded-lg border border-success/40 bg-background px-3 py-2.5 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex min-w-0 items-center gap-1.5">
                  <span className="h-2 w-2 shrink-0 rounded-full bg-success" aria-hidden="true" />
                  <span className="truncate font-medium text-foreground" title={activeCanvasTab.workflowName}>
                    {activeCanvasTab.workflowName}
                  </span>
                  {sourceTabId && activeCanvasTab.tabId === sourceTabId && (
                    <Badge variant="secondary" className="px-1.5 py-0 text-[10px]">
                      来源标签页
                    </Badge>
                  )}
                </div>
                <div className="flex flex-wrap items-center gap-1">
                  <Badge variant="pill" className="text-[10px]">
                    {activeCanvasTab.nodeCount} 节点
                  </Badge>
                  {activeCanvasTab.xcnNodeIds.length > 0 && (
                    <Badge variant="secondary" className="text-[10px] text-primary">
                      XCN ×{activeCanvasTab.xcnNodeIds.length}
                    </Badge>
                  )}
                  {activeCanvasTab.echoNodeIds.length > 0 ? (
                    <Badge variant="secondary" className="text-[10px] text-success">
                      Echo ×{activeCanvasTab.echoNodeIds.length}
                    </Badge>
                  ) : (
                    <Badge variant="outline" className="text-[10px] text-muted-foreground">
                      未含 Echo（可从历史手动回流）
                    </Badge>
                  )}
                </div>
              </div>
              {canvasTabs.length > 1 && (
                <div className="flex flex-wrap items-center gap-1.5 border-t border-border/60 pt-2">
                  <span className="text-[10.5px] text-muted-foreground">切换关联标签页：</span>
                  {canvasTabs.map((t, idx) => {
                    const selected = t.tabId === activeCanvasTab.tabId;
                    return (
                      <button
                        key={t.tabId}
                        type="button"
                        disabled={Boolean(activeProject && !matchesProjectCanvas(t, activeProject))}
                        title={t.workflowKey || t.workflowName}
                        onClick={() => onSelectCanvasTab(t.tabId)}
                        className={cn(
                          "inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-[10.5px] transition-colors",
                          selected
                            ? "border-primary/60 bg-primary/15 text-foreground"
                            : "border-border bg-card text-muted-foreground hover:text-foreground"
                        )}
                      >
                        <span>
                          {t.workflowName || `画布 #${idx + 1}`}
                          {sourceTabId && t.tabId === sourceTabId ? " (来源)" : ""}
                        </span>
                      </button>
                    );
                  })}
                </div>
              )}
              <div className="text-[11px] text-muted-foreground">
                运行时会自动从该 ComfyUI 激活标签页实时提取当前画布工作流，无需导出/导入 JSON。
              </div>
            </div>
          ) : usingCachedProjectWorkflow && activeProject ? (
            <div className="space-y-1.5 rounded-lg border border-info/40 bg-background px-3 py-2.5 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex min-w-0 items-center gap-1.5">
                  <span className="h-2 w-2 shrink-0 rounded-full bg-info" aria-hidden="true" />
                  <span className="truncate font-medium text-foreground" title={activeProject.workflow_key || activeProject.name}>
                    {activeProject.name}
                  </span>
                </div>
                <Badge variant="secondary" className="text-[10px] text-info">
                  按会话所属工作流运行
                </Badge>
              </div>
              <div className="text-[11px] text-muted-foreground">
                {canvasTabs.length > 0
                  ? `当前 ComfyUI 画布打开的是「${canvasTabs[0].workflowName}」，为避免误跑其它工作流，点击运行将执行已缓存的「${activeProject.name}」。`
                  : `当前未打开「${activeProject.name}」画布，点击运行将直接使用最近一次同步缓存的可执行图。`}
              </div>
            </div>
          ) : (useOverrideTemplate || !activeProject) && loadedWorkflow ? (
            <div className="rounded-lg border border-border/80 bg-background px-3 py-2.5 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-medium text-foreground truncate" title={loadedWorkflow.label}>
                  {loadedWorkflow.label}
                </span>
                <div className="flex flex-wrap items-center gap-1">
                  <Badge variant="pill" className="text-[10px]">
                    {loadedWorkflow.nodeCount} 节点
                  </Badge>
                  {loadedWorkflow.xcnNodeIds.length > 0 && (
                    <Badge variant="secondary" className="text-[10px] text-primary">
                      XCN ×{loadedWorkflow.xcnNodeIds.length}
                    </Badge>
                  )}
                  {loadedWorkflow.echoNodeIds.length > 0 ? (
                    <Badge variant="secondary" className="text-[10px] text-success">
                      Echo ×{loadedWorkflow.echoNodeIds.length}
                    </Badge>
                  ) : (
                    <Badge variant="outline" className="text-[10px] text-muted-foreground">
                      未含 Echo 节点（可从历史手动回流）
                    </Badge>
                  )}
                </div>
              </div>
            </div>
          ) : activeProject ? (
            <div className="rounded-lg border border-dashed border-warning/40 bg-background/60 px-3 py-3 text-xs text-muted-foreground">
              {canvasTabs.length > 0
                ? `当前会话属于工作流「${activeProject.name}」，但画布打开的是「${canvasTabs[0].workflowName}」且「${activeProject.name}」尚未缓存可执行图。请在 ComfyUI 切回并保持打开，或成功运行一次「${activeProject.workflow_key || activeProject.name}」。`
                : `当前会话属于工作流「${activeProject.name}」，请在 ComfyUI 中打开「${activeProject.workflow_key || activeProject.name}」并保持打开，或成功运行一次以缓存执行图。`}
            </div>
          ) : (
            <div className="rounded-lg border border-dashed border-border bg-background/60 px-3 py-3 text-xs text-muted-foreground">
              未检测到同浏览器中打开的 ComfyUI 画布标签页。推荐从 ComfyUI 节点上的 <strong className="text-foreground">Web APP</strong> 按钮打开本页以自动关联，或从下方运行历史中选一条模板。
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-border/70 pt-2.5 text-xs">
            <div className="flex flex-wrap items-center gap-4">
              <label className="inline-flex cursor-pointer items-center gap-2 text-[11.5px] text-muted-foreground">
                <Switch disabled={Boolean(activeProject)} checked={bindSession} onCheckedChange={onBindSessionChange} />
                <span>
                  绑定当前会话
                  <span className="ml-1 font-mono text-[10.5px] text-foreground/80">
                    ({activeSessionId || "default"})
                  </span>
                </span>
              </label>
              <div className="inline-flex flex-wrap items-center gap-1.5">
                <span className="text-[11.5px] text-muted-foreground">种子</span>
                <Button
                  size="icon"
                  variant="ghost"
                  onClick={() => onSeedChange(generateRandomSeed())}
                  title="随机生成一个新种子"
                  aria-label="随机生成新种子"
                  className="h-6.5 w-6.5 text-warning hover:bg-accent"
                >
                  <Dices className="h-3.5 w-3.5" />
                </Button>
                <Input
                  type="text"
                  inputMode="numeric"
                  aria-label="运行种子"
                  value={String(seed)}
                  onChange={(e) => {
                    const digits = e.target.value.replace(/[^\d]/g, "");
                    if (!digits) {
                      onSeedChange(0);
                      return;
                    }
                    const parsed = Number(digits);
                    if (Number.isFinite(parsed)) {
                      onSeedChange(Math.max(0, Math.min(MAX_SEED, Math.floor(parsed))));
                    }
                  }}
                  className="h-6.5 w-32 bg-background/60 px-2 font-mono text-[11px] tabular-nums"
                />
                <Select
                  value={seedControl}
                  onValueChange={(v) => onSeedControlChange(normalizeSeedControlMode(v))}
                >
                  <SelectTrigger
                    aria-label="生成后控制"
                    title="生成后控制"
                    className="h-6.5 w-[116px] px-2 text-[11px]"
                  >
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent container={portalContainer}>
                    <SelectItem value="randomize">生成后随机</SelectItem>
                    <SelectItem value="fixed">生成后固定</SelectItem>
                    <SelectItem value="increment">生成后递增</SelectItem>
                    <SelectItem value="decrement">生成后递减</SelectItem>
                  </SelectContent>
                </Select>
                <Popover>
                  <PopoverTrigger asChild>
                    <button
                      type="button"
                      aria-label="种子与生成后控制说明"
                      title="种子与生成后控制说明"
                      className="inline-flex h-4 w-4 items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-accent hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                    >
                      <HelpCircle className="h-3.5 w-3.5" />
                    </button>
                  </PopoverTrigger>
                  <PopoverContent
                    container={portalContainer}
                    align="start"
                    side="top"
                    className="w-[min(23rem,88vw)] space-y-2 p-3 text-xs leading-relaxed"
                  >
                    <div className="font-semibold text-foreground">种子与生成后控制</div>
                    <ul className="m-0 list-disc space-y-1 pl-4 text-[11.5px] text-muted-foreground">
                      <li>
                        <strong className="text-foreground">先用再换</strong>：点击运行时使用当前显示的种子（若已试算则直接使用试算结果）；提交后再按「生成后控制」更新一次，与 ComfyUI 原生行为一致。
                      </li>
                      <li>
                        <strong className="text-foreground">固定复现</strong>：将生成后控制设为「固定」即可在多次运行间保持同一数值种子。
                      </li>
                      <li>
                        <strong className="text-foreground">下游节点同步</strong>：提交时同步写入工作流中未连线的数值{" "}
                        <code className="font-mono text-foreground/90">seed</code> /{" "}
                        <code className="font-mono text-foreground/90">noise_seed</code>；若下游连自{" "}
                        <code className="font-mono text-foreground/90">XCN Every Prompt</code> 的{" "}
                        <code className="font-mono text-foreground/90">seed</code> 输出口，则自动跟随上游连线。
                      </li>
                    </ul>
                  </PopoverContent>
                </Popover>
              </div>
            </div>

            <div className="flex items-center gap-1.5">
              <Button
                size="sm"
                variant="default"
                disabled={
                  !(canRunWorkflow ?? (usingLiveCanvas || usingCachedProjectWorkflow || Boolean(loadedWorkflow))) ||
                  submitting ||
                  !runtimeAvailable
                }
                onClick={() => void onRunWorkflow()}
              >
                {submitting ? (
                  <Loader2 className="h-3.5 w-3.5 motion-safe:animate-spin" />
                ) : (
                  <Play className="h-3.5 w-3.5" />
                )}
                启动运行
              </Button>
              <Button
                size="sm"
                variant={isRunning ? "destructive" : "outline"}
                disabled={!runtimeAvailable || (!queue.running.length && !progress?.promptId)}
                onClick={() => void onInterrupt()}
                title="中断当前会话的执行"
              >
                <Square className="h-3 w-3" />
                中断
              </Button>
            </div>
          </div>

          {/* Live Execution Progress Bar */}
          {isRunning && (
            <div className="space-y-1.5 rounded-lg border border-primary/35 bg-primary/8 px-3 py-2 text-xs">
              <div className="flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 font-medium text-foreground">
                  <Loader2 className="h-3.5 w-3.5 text-primary motion-safe:animate-spin" />
                  {progress?.nodeId ? `正在执行节点 #${progress.nodeId}` : "工作流执行中…"}
                </span>
                {pct !== null && (
                  <span className="font-mono text-[11px] text-muted-foreground tabular-nums">
                    {progress?.value}/{progress?.max} ({pct}%)
                  </span>
                )}
              </div>
              {pct !== null && (
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-secondary">
                  <div
                    className="h-full rounded-full bg-primary transition-[width] duration-150"
                    style={{ width: `${pct}%` }}
                  />
                </div>
              )}
            </div>
          )}
        </section>

        {/* Live Queue Status Card */}
        <section className="flex flex-col gap-3 rounded-xl border border-border bg-card p-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              {wsConnected ? (
                <Wifi className="h-4 w-4 text-success" />
              ) : (
                <WifiOff className="h-4 w-4 text-muted-foreground" />
              )}
              <h2 className="text-xs font-semibold text-foreground">当前会话的 ComfyUI 队列</h2>
              <Badge variant="pill" className="text-[10.5px] tabular-nums">
                运行中 {queue.running.length} · 等待 {queue.pending.length}
              </Badge>
            </div>
            <div className="flex items-center gap-1.5">
              {queue.pending.length > 0 && (
                <Button size="xs" variant="outline" onClick={() => void onClearPending()}>
                  清空等待
                </Button>
              )}
              <Button
                size="xs"
                variant="outline"
                disabled={loading}
                onClick={() => void onRefreshAll()}
              >
                <RefreshCw className={cn("h-3 w-3", loading && "motion-safe:animate-spin")} />
                刷新
              </Button>
            </div>
          </div>

          <div className="flex min-h-[104px] flex-1 flex-col gap-1.5 overflow-y-auto rounded-lg border border-border/70 bg-background p-2 text-xs">
            {queue.running.length === 0 && queue.pending.length === 0 ? (
              <div className="flex flex-1 items-center justify-center text-[11.5px] text-muted-foreground">
                当前队列空闲
              </div>
            ) : (
              <>
                {queue.running.map((item) => (
                  <div
                    key={`run_${item.promptId}`}
                    className="flex items-center justify-between gap-2 rounded-md border border-primary/35 bg-primary/8 px-2.5 py-1.5"
                  >
                    <div className="flex min-w-0 items-center gap-2">
                      <Loader2 className="h-3.5 w-3.5 shrink-0 text-primary motion-safe:animate-spin" />
                      <span className="font-mono text-[11px] font-medium text-foreground">
                        #{item.number}
                      </span>
                      <span className="truncate font-mono text-[11px] text-muted-foreground">
                        {item.promptId.slice(0, 12)}
                      </span>
                      <span className="text-[10.5px] text-muted-foreground">
                        {item.nodeCount} 节点
                      </span>
                    </div>
                    <Badge variant="secondary" className="shrink-0 text-[10px] text-primary">
                      执行中
                    </Badge>
                  </div>
                ))}
                {queue.pending.map((item) => (
                  <div
                    key={`pend_${item.promptId}`}
                    className="flex items-center justify-between gap-2 rounded-md border border-border bg-card/70 px-2.5 py-1.5"
                  >
                    <div className="flex min-w-0 items-center gap-2">
                      <Clock className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
                      <span className="font-mono text-[11px] font-medium text-foreground">
                        #{item.number}
                      </span>
                      <span className="truncate font-mono text-[11px] text-muted-foreground">
                        {item.promptId.slice(0, 12)}
                      </span>
                      <span className="text-[10.5px] text-muted-foreground">
                        {item.nodeCount} 节点
                      </span>
                    </div>
                    <Button
                      size="xs"
                      variant="ghost"
                      className="h-6 px-1.5 text-[10.5px] text-muted-foreground hover:text-destructive"
                      onClick={() => void onCancelPending(item.promptId)}
                    >
                      取消
                    </Button>
                  </div>
                ))}
              </>
            )}
          </div>
        </section>
      </div>

      {/* ComfyUI Execution History */}
      <section className="flex flex-col gap-3 rounded-xl border border-border bg-card p-3.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <h2 className="text-xs font-semibold text-foreground">ComfyUI 运行历史</h2>
            <Badge variant="pill" className="text-[10.5px] tabular-nums">
              {filteredHistory.length} 条
            </Badge>
          </div>
          <div className="flex items-center gap-3">
            <label className="inline-flex cursor-pointer items-center gap-1.5 text-[11.5px] text-muted-foreground">
              <Switch checked={onlyWithMedia} onCheckedChange={setOnlyWithMedia} />
              <span>仅看含图/视频产物</span>
            </label>
            <Button
              size="xs"
              variant="outline"
              disabled={loading}
              onClick={() => void onRefreshAll()}
            >
              <RefreshCw className={cn("h-3 w-3", loading && "motion-safe:animate-spin")} />
              刷新历史
            </Button>
          </div>
        </div>

        {filteredHistory.length === 0 ? (
          <div className="rounded-lg border border-dashed border-border bg-background/50 py-10 text-center text-xs text-muted-foreground">
            {loading ? "正在加载 ComfyUI 历史记录..." : "暂无 ComfyUI 运行历史记录"}
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            {filteredHistory.map((entry) => {
              const isSelected = loadedWorkflow?.historyPromptId === entry.promptId;
              const isBusyAll = echoBusyKey === entry.promptId;
              return (
                <article
                  key={entry.promptId}
                  className={cn(
                    "xcn-list-deferred flex flex-col gap-2.5 rounded-xl border bg-background p-3 transition-colors",
                    isSelected ? "border-primary/60" : "border-border"
                  )}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex min-w-0 items-center gap-1.5 text-xs">
                      {entry.statusStr === "error" ? (
                        <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-destructive" />
                      ) : (
                        <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-success" />
                      )}
                      <span className="font-mono font-medium text-foreground">
                        #{entry.number || "-"}
                      </span>
                      <span className="truncate font-mono text-[11px] text-muted-foreground">
                        {entry.promptId.slice(0, 10)}
                      </span>
                      {entry.xcnNodeIds.length > 0 && (
                        <Badge variant="secondary" className="px-1.5 py-0 text-[10px] text-primary">
                          XCN
                        </Badge>
                      )}
                      {entry.echoNodeIds.length > 0 && (
                        <Badge variant="secondary" className="px-1.5 py-0 text-[10px] text-success">
                          Echo
                        </Badge>
                      )}
                    </div>
                    <div className="flex items-center gap-1.5 text-[10.5px] text-muted-foreground tabular-nums">
                      {entry.timestampMs ? <span>{formatTimeMs(entry.timestampMs)}</span> : null}
                      <span>{entry.nodeCount} 节点</span>
                    </div>
                  </div>

                  {entry.errorMessage && (
                    <div className="rounded-md border border-destructive/35 bg-card px-2.5 py-1.5 text-[11px] text-destructive">
                      {entry.errorMessage}
                    </div>
                  )}

                  {entry.mediaItems.length > 0 && (() => {
                    const visibleMedia = entry.mediaItems.slice(0, 6);
                    const imageMediaEntries = visibleMedia
                      .map((m, i) => ({ item: m, origIdx: i }))
                      .filter(({ item: m }) => m.media_type !== "video");
                    const historyPreviewItems: ImagePreviewItem[] = imageMediaEntries.map(
                      ({ item: m }) => ({
                        url: m.url,
                        title: m.filename,
                        copyTarget: {
                          source: "comfy",
                          filename: m.filename,
                          subfolder: m.subfolder || "",
                          type: m.type || "output",
                        },
                      })
                    );
                    return (
                    <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
                      {visibleMedia.map((item, idx) => {
                        const itemKey = `${entry.promptId}:${item.filename}`;
                        const busyItem = echoBusyKey === itemKey;
                        const cleanCopyKey = `copy_clean:${itemKey}:${idx}`;
                        const fullCopyKey = `copy_full:${itemKey}:${idx}`;
                        const isCleanCopied = copiedKey === cleanCopyKey;
                        const isFullCopied = copiedKey === fullCopyKey;
                        return (
                          <div
                            key={`${itemKey}_${idx}`}
                            className="group relative overflow-hidden rounded-lg border border-border bg-card"
                          >
                            {item.media_type === "video" ? (
                              <video
                                src={item.url}
                                muted
                                playsInline
                                preload="metadata"
                                className="h-28 w-full bg-black object-cover"
                              />
                            ) : (
                              <button
                                type="button"
                                onClick={() => {
                                  const previewIdx = Math.max(
                                    0,
                                    imageMediaEntries.findIndex((e) => e.origIdx === idx)
                                  );
                                  openImagePreview({
                                    items: historyPreviewItems,
                                    initialIndex: previewIdx,
                                  });
                                }}
                                title="点击预览大图（预览窗内可缩放、拖拽，Ctrl+C 复制）"
                                className="relative block h-28 w-full cursor-zoom-in overflow-hidden bg-black/25 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring"
                              >
                                <img
                                  src={item.url}
                                  alt={item.filename}
                                  loading="lazy"
                                  className="h-full w-full object-cover transition-transform duration-150 group-hover:scale-[1.02]"
                                />
                                <span className="pointer-events-none absolute right-1.5 top-1.5 inline-flex items-center gap-1 rounded-md bg-black/70 px-1.5 py-0.5 text-[10px] font-medium text-white opacity-0 shadow-sm transition-opacity group-hover:opacity-100">
                                  <ZoomIn className="h-2.5 w-2.5" />
                                  预览
                                </span>
                              </button>
                            )}
                            <div className="flex items-center justify-between gap-1 border-t border-border/70 px-1.5 py-1 text-[10px]">
                              <span
                                className="inline-flex min-w-0 items-center gap-1 truncate text-muted-foreground"
                                title={item.filename}
                              >
                                {item.media_type === "video" && (
                                  <Film className="h-2.5 w-2.5 shrink-0 text-primary" />
                                )}
                                <span className="truncate">{item.filename}</span>
                              </span>
                              <div className="flex shrink-0 items-center gap-0.5">
                                {item.media_type !== "video" && (
                                  <>
                                    <button
                                      type="button"
                                      disabled={Boolean(copyBusyKey)}
                                      aria-label="复制图片"
                                      title="复制图片（不含多余生成信息，含 XCN 插件标识）"
                                      onClick={() => void handleCopyMediaImage(item, cleanCopyKey, false)}
                                      className={cn(
                                        "inline-flex h-5 w-5 items-center justify-center rounded transition-colors",
                                        isCleanCopied
                                          ? "bg-success/20 text-success"
                                          : "bg-secondary text-foreground hover:bg-primary hover:text-primary-foreground"
                                      )}
                                    >
                                      {copyBusyKey === cleanCopyKey ? (
                                        <Loader2 className="h-2.5 w-2.5 motion-safe:animate-spin" />
                                      ) : isCleanCopied ? (
                                        <Check className="h-2.5 w-2.5" />
                                      ) : (
                                        <Copy className="h-2.5 w-2.5" />
                                      )}
                                    </button>
                                    <button
                                      type="button"
                                      disabled={Boolean(copyBusyKey)}
                                      aria-label="复制并携带生成信息"
                                      title="复制并携带生成信息（含 ComfyUI 元数据与 XCN 插件标识）"
                                      onClick={() => void handleCopyMediaImage(item, fullCopyKey, true)}
                                      className={cn(
                                        "inline-flex h-5 w-5 items-center justify-center rounded transition-colors",
                                        isFullCopied
                                          ? "bg-success/20 text-success"
                                          : "bg-secondary text-foreground hover:bg-primary hover:text-primary-foreground"
                                      )}
                                    >
                                      {copyBusyKey === fullCopyKey ? (
                                        <Loader2 className="h-2.5 w-2.5 motion-safe:animate-spin" />
                                      ) : isFullCopied ? (
                                        <Check className="h-2.5 w-2.5" />
                                      ) : (
                                        <FileCode2 className="h-2.5 w-2.5" />
                                      )}
                                    </button>
                                  </>
                                )}
                                <a
                                  href={item.url}
                                  target="_blank"
                                  rel="noreferrer"
                                  aria-label="新标签页打开"
                                  title="新标签页打开"
                                  className="inline-flex h-5 w-5 items-center justify-center rounded bg-secondary text-foreground transition-colors hover:bg-accent"
                                >
                                  <ExternalLink className="h-2.5 w-2.5" />
                                </a>
                                <button
                                  type="button"
                                  disabled={Boolean(echoBusyKey)}
                                  aria-label="回流到当前会话"
                                  title="回流到当前会话（ECHO 角色）"
                                  onClick={() => void handleEcho(entry, item)}
                                  className="inline-flex h-5 w-5 items-center justify-center rounded bg-secondary text-foreground transition-colors hover:bg-primary hover:text-primary-foreground"
                                >
                                  {busyItem ? (
                                    <Loader2 className="h-2.5 w-2.5 motion-safe:animate-spin" />
                                  ) : (
                                    <Reply className="h-2.5 w-2.5" />
                                  )}
                                </button>
                              </div>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                    );
                  })()}

                  <div className="mt-auto flex flex-wrap items-center justify-between gap-1.5 border-t border-border/60 pt-2">
                    <div className="flex flex-wrap items-center gap-1.5">
                      {entry.apiPrompt && (
                        <>
                          <Button
                            size="xs"
                            variant={isSelected ? "secondary" : "outline"}
                            disabled={Boolean(activeProject && !promptMatchesProject(entry.apiPrompt, activeProject))}
                            title={activeProject ? "只能使用当前会话所属工作流的模板" : undefined}
                            onClick={() => onSelectHistoryAsWorkflow(entry)}
                          >
                            {isSelected ? "当前模板" : "设为模板"}
                          </Button>
                          <Button
                            size="xs"
                            variant="outline"
                            disabled={submitting || !runtimeAvailable || Boolean(activeProject &&
                              !promptMatchesProject(entry.apiPrompt, activeProject))}
                            title={activeProject ? "只能重新运行当前会话所属工作流的历史记录" : undefined}
                            onClick={() =>
                              void onRunWorkflow(entry.apiPrompt!, `历史 #${entry.number || entry.promptId.slice(0, 8)}`)
                            }
                          >
                            <Play className="h-3 w-3" />
                            再跑一次
                          </Button>
                        </>
                      )}
                      {entry.mediaItems.length > 0 && (
                        <Button
                          size="xs"
                          variant="outline"
                          disabled={Boolean(echoBusyKey)}
                          onClick={() => void handleEcho(entry)}
                          title="将本条历史的所有图/视频产物作为 ECHO 角色回流到当前会话"
                        >
                          {isBusyAll ? (
                            <Loader2 className="h-3 w-3 motion-safe:animate-spin" />
                          ) : (
                            <Reply className="h-3 w-3" />
                          )}
                          全部回流会话
                        </Button>
                      )}
                    </div>
                    <Button
                      size="xs"
                      variant="ghost"
                      className="h-6 w-6 p-0 text-muted-foreground hover:text-destructive"
                      title="删除此条 ComfyUI 历史记录"
                      onClick={() => void onDeleteHistoryItem(entry.promptId)}
                    >
                      <Trash2 className="h-3 w-3" />
                    </Button>
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
};
