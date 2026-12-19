import * as React from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  ExternalLink,
  Film,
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
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import { cn } from "@/lib/utils";
import type { CanvasTabInfo } from "@/lib/canvas-bridge";
import type {
  ComfyApiPrompt,
  ComfyHistoryEntry,
  ComfyHistoryMediaItem,
  ComfyLiveProgress,
  ComfyLoadedWorkflow,
  ComfyQueueSnapshot,
} from "@/lib/comfy-runtime";

export interface ComfyRuntimeTabProps {
  active: boolean;
  activeSessionId: string;
  wsConnected: boolean;
  runtimeAvailable: boolean;
  queue: ComfyQueueSnapshot;
  queueRemaining: number;
  progress: ComfyLiveProgress | null;
  canvasTabs: CanvasTabInfo[];
  activeCanvasTab: CanvasTabInfo | null;
  sourceTabId?: string;
  usingLiveCanvas: boolean;
  loadedWorkflow: ComfyLoadedWorkflow | null;
  history: ComfyHistoryEntry[];
  loading: boolean;
  submitting: boolean;
  bindSession: boolean;
  randomizeSeed: boolean;
  onBindSessionChange: (v: boolean) => void;
  onRandomizeSeedChange: (v: boolean) => void;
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
  activeSessionId,
  wsConnected,
  runtimeAvailable,
  queue,
  queueRemaining,
  progress,
  canvasTabs,
  activeCanvasTab,
  sourceTabId,
  usingLiveCanvas,
  loadedWorkflow,
  history,
  loading,
  submitting,
  bindSession,
  randomizeSeed,
  onBindSessionChange,
  onRandomizeSeedChange,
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
  const [onlyWithMedia, setOnlyWithMedia] = React.useState(false);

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
                  自动关联画布
                </Badge>
              ) : loadedWorkflow ? (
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
          ) : loadedWorkflow ? (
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
          ) : (
            <div className="rounded-lg border border-dashed border-border bg-background/60 px-3 py-3 text-xs text-muted-foreground">
              未检测到同浏览器中打开的 ComfyUI 画布标签页。推荐从 ComfyUI 节点上的 <strong className="text-foreground">Web APP</strong> 按钮打开本页以自动关联，或从下方运行历史中选一条模板。
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-border/70 pt-2.5 text-xs">
            <div className="flex flex-wrap items-center gap-4">
              <label className="inline-flex cursor-pointer items-center gap-2 text-[11.5px] text-muted-foreground">
                <Switch checked={bindSession} onCheckedChange={onBindSessionChange} />
                <span>
                  绑定当前会话
                  <span className="ml-1 font-mono text-[10.5px] text-foreground/80">
                    ({activeSessionId || "default"})
                  </span>
                </span>
              </label>
              <label className="inline-flex cursor-pointer items-center gap-2 text-[11.5px] text-muted-foreground">
                <Switch checked={randomizeSeed} onCheckedChange={onRandomizeSeedChange} />
                <span>随机化种子</span>
              </label>
            </div>

            <div className="flex items-center gap-1.5">
              <Button
                size="sm"
                variant="default"
                disabled={(!usingLiveCanvas && !loadedWorkflow) || submitting || !runtimeAvailable}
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
                disabled={!runtimeAvailable}
                onClick={() => void onInterrupt()}
                title="中断当前 ComfyUI 执行"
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
              <h2 className="text-xs font-semibold text-foreground">ComfyUI 队列状态</h2>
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

                  {entry.mediaItems.length > 0 && (
                    <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
                      {entry.mediaItems.slice(0, 6).map((item, idx) => {
                        const itemKey = `${entry.promptId}:${item.filename}`;
                        const busyItem = echoBusyKey === itemKey;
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
                              <a href={item.url} target="_blank" rel="noreferrer" className="block">
                                <img
                                  src={item.url}
                                  alt={item.filename}
                                  loading="lazy"
                                  className="h-28 w-full object-cover"
                                />
                              </a>
                            )}
                            <div className="flex items-center justify-between gap-1 border-t border-border/70 px-1.5 py-1 text-[10px]">
                              <span className="inline-flex min-w-0 items-center gap-1 truncate text-muted-foreground">
                                {item.media_type === "video" && (
                                  <Film className="h-2.5 w-2.5 shrink-0 text-primary" />
                                )}
                                <span className="truncate">{item.filename}</span>
                              </span>
                              <div className="flex shrink-0 items-center gap-0.5">
                                <button
                                  type="button"
                                  disabled={Boolean(echoBusyKey)}
                                  title="以此项作为 ECHO 角色回流到当前会话"
                                  onClick={() => void handleEcho(entry, item)}
                                  className="inline-flex h-5 items-center gap-0.5 rounded bg-secondary px-1.5 text-[10px] text-foreground hover:bg-primary hover:text-primary-foreground"
                                >
                                  {busyItem ? (
                                    <Loader2 className="h-2.5 w-2.5 motion-safe:animate-spin" />
                                  ) : (
                                    <Reply className="h-2.5 w-2.5" />
                                  )}
                                  回流
                                </button>
                                <a
                                  href={item.url}
                                  target="_blank"
                                  rel="noreferrer"
                                  title="新标签打开"
                                  className="inline-flex h-5 w-5 items-center justify-center rounded bg-secondary text-foreground hover:bg-accent"
                                >
                                  <ExternalLink className="h-2.5 w-2.5" />
                                </a>
                              </div>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}

                  <div className="mt-auto flex flex-wrap items-center justify-between gap-1.5 border-t border-border/60 pt-2">
                    <div className="flex flex-wrap items-center gap-1.5">
                      {entry.apiPrompt && (
                        <>
                          <Button
                            size="xs"
                            variant={isSelected ? "secondary" : "outline"}
                            onClick={() => onSelectHistoryAsWorkflow(entry)}
                          >
                            {isSelected ? "当前模板" : "设为模板"}
                          </Button>
                          <Button
                            size="xs"
                            variant="outline"
                            disabled={submitting || !runtimeAvailable}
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
