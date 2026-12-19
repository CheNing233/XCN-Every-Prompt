import * as React from "react";
import {
  AlertCircle,
  BookmarkPlus,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Copy,
  Dices,
  ExternalLink,
  GitFork,
  History,
  Info,
  Loader2,
  Pin,
  PinOff,
  RefreshCw,
  RotateCcw,
  Trash2,
  X,
  XCircle,
} from "lucide-react";
import {
  showToast,
  xcnApi,
  type ChatSession,
  type RunSnapshotItem,
  type SnapshotEchoMedia,
} from "@/lib/api";
import { buildAttachmentCopyTarget, copyPluginImage } from "@/lib/image-copy";
import { openImagePreview, type ImagePreviewItem } from "@/components/ui/ImagePreviewModal";
import { cn } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";

export interface SnapshotsPanelProps {
  sessionId: string;
  previewSnapshot?: RunSnapshotItem | null;
  snapshots: RunSnapshotItem[];
  loading?: boolean;
  portalContainer?: HTMLElement | null;
  onRefresh: () => Promise<void> | void;
  onPreviewSnapshotChange?: (snap: RunSnapshotItem | null) => void;
  onSessionUpdated?: () => Promise<void> | void;
  onForkedSession?: (session: ChatSession) => void;
  onPreviewImage?: (item: SnapshotEchoMedia) => void;
}

const TIME_FMT = new Intl.DateTimeFormat("zh-CN", {
  month: "2-digit",
  day: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
  hour12: false,
});

function formatTs(ts?: number): string {
  if (!ts) return "";
  return TIME_FMT.format(new Date(ts * 1000));
}

function extractPrimaryPrompt(item: RunSnapshotItem): string {
  for (const out of item.outputs || []) {
    if (out && typeof out === "object" && out.kind !== "image") {
      const val = String(out.value ?? "").trim();
      if (val) return val;
    }
  }
  const snapOut = (item.snapshot as { output?: { prompt?: string } } | undefined)?.output;
  return String(snapOut?.prompt || "").trim();
}

function statusMeta(status?: string) {
  switch (status) {
    case "running":
      return {
        label: "运行中",
        badgeClass: "border-primary/40 bg-primary/15 text-primary",
        icon: <Loader2 className="h-3 w-3 animate-spin text-primary" />,
      };
    case "error":
      return {
        label: "失败",
        badgeClass: "border-destructive/40 bg-destructive/15 text-destructive",
        icon: <AlertCircle className="h-3 w-3 text-destructive" />,
      };
    case "interrupted":
      return {
        label: "已中断",
        badgeClass: "border-border bg-muted text-muted-foreground",
        icon: <XCircle className="h-3 w-3 text-muted-foreground" />,
      };
    default:
      return {
        label: "已完成",
        badgeClass: "border-success/35 bg-success/12 text-success",
        icon: <CheckCircle2 className="h-3 w-3 text-success" />,
      };
  }
}

export function SnapshotsPanel({
  sessionId,
  previewSnapshot = null,
  snapshots,
  loading = false,
  portalContainer,
  onRefresh,
  onPreviewSnapshotChange,
  onSessionUpdated,
  onForkedSession,
  onPreviewImage,
}: SnapshotsPanelProps) {
  const [expandedIds, setExpandedIds] = React.useState<Record<number, boolean>>({});
  const [busyId, setBusyId] = React.useState<number | null>(null);
  const [previewRunning, setPreviewRunning] = React.useState(false);
  const [previewExpanded, setPreviewExpanded] = React.useState(false);
  const [pruneOpen, setPruneOpen] = React.useState(false);

  const handlePreviewReplay = async () => {
    if (!sessionId || previewRunning) return;
    setPreviewRunning(true);
    try {
      const nextSeed = Math.floor(Math.random() * 2_000_000_000) + 1;
      const res = await xcnApi.replaySessionPreview(sessionId, { seed: nextSeed });
      onPreviewSnapshotChange?.(res.preview_snapshot || null);
      showToast(
        res.replayed_seqs.length > 0
          ? `试抽完成（重放 ${res.replayed_seqs.length} 步 · seed ${res.seed}）`
          : `试抽完成（seed ${res.seed}）`
      );
    } catch (err) {
      showToast(err instanceof Error ? err.message : "试抽重放失败", true);
    } finally {
      setPreviewRunning(false);
    }
  };

  const handleClearPreview = async () => {
    if (!sessionId) return;
    setBusyId(-1);
    try {
      await xcnApi.clearPreviewSnapshot(sessionId);
      onPreviewSnapshotChange?.(null);
    } catch (err) {
      showToast(err instanceof Error ? err.message : "清除失败", true);
    } finally {
      setBusyId(null);
    }
  };

  const handleApplyPreview = async () => {
    if (!sessionId) return;
    setBusyId(-1);
    try {
      const res = await xcnApi.applyPreviewSnapshotToSession(sessionId);
      showToast(
        res.updated_seqs.length > 0
          ? `已将试抽的 ${res.updated_seqs.length} 步结果应用回静态会话`
          : "本次试抽无动态重放差异可写回"
      );
      await onSessionUpdated?.();
    } catch (err) {
      showToast(err instanceof Error ? err.message : "应用失败", true);
    } finally {
      setBusyId(null);
    }
  };

  const handleForkFromPreview = async () => {
    if (!sessionId) return;
    setBusyId(-1);
    try {
      const res = await xcnApi.forkSession(sessionId, { from_preview_snapshot: true });
      showToast(`已从临时试抽分叉新会话「${res.session.title}」`);
      onForkedSession?.(res.session);
    } catch (err) {
      showToast(err instanceof Error ? err.message : "分叉失败", true);
    } finally {
      setBusyId(null);
    }
  };

  const pinnedCount = React.useMemo(
    () => snapshots.filter((s) => Boolean(s.pinned)).length,
    [snapshots]
  );
  const unpinnedFinishedCount = React.useMemo(
    () => snapshots.filter((s) => !s.pinned && s.status !== "running").length,
    [snapshots]
  );

  const handleTogglePin = async (item: RunSnapshotItem) => {
    setBusyId(item.id);
    try {
      await xcnApi.setRunSnapshotPinned(item.id, !item.pinned);
      await onRefresh();
    } catch (err) {
      showToast(err instanceof Error ? err.message : "操作失败", true);
    } finally {
      setBusyId(null);
    }
  };

  const handleDelete = async (item: RunSnapshotItem) => {
    setBusyId(item.id);
    try {
      await xcnApi.deleteRunSnapshot(item.id);
      await onRefresh();
    } catch (err) {
      showToast(err instanceof Error ? err.message : "删除失败", true);
    } finally {
      setBusyId(null);
    }
  };

  const handlePrune = async () => {
    if (!sessionId) return;
    try {
      const res = await xcnApi.pruneUnpinnedRunSnapshots(sessionId, 0);
      setPruneOpen(false);
      showToast(`已清理 ${res.deleted_count} 条未固定快照`);
      await onRefresh();
    } catch (err) {
      showToast(err instanceof Error ? err.message : "清理失败", true);
    }
  };

  const handleApplyToSession = async (item: RunSnapshotItem) => {
    setBusyId(item.id);
    try {
      const res = await xcnApi.applyRunSnapshotToSession(item.id);
      showToast(
        res.updated_seqs.length > 0
          ? `已将 #${item.id} 的 ${res.updated_seqs.length} 步动态输出应用回会话`
          : "该快照无动态重放差异可应用"
      );
      await onSessionUpdated?.();
    } catch (err) {
      showToast(err instanceof Error ? err.message : "应用失败", true);
    } finally {
      setBusyId(null);
    }
  };

  const handleForkFromSnapshot = async (item: RunSnapshotItem) => {
    setBusyId(item.id);
    try {
      const res = await xcnApi.forkSession(item.session_id, { from_snapshot_id: item.id });
      showToast(`已从快照 #${item.id} 分叉新会话「${res.session.title}」`);
      onForkedSession?.(res.session);
    } catch (err) {
      showToast(err instanceof Error ? err.message : "分叉失败", true);
    } finally {
      setBusyId(null);
    }
  };

  const handlePinEcho = async (item: RunSnapshotItem, mediaIdx?: number) => {
    setBusyId(item.id);
    try {
      await xcnApi.pinSnapshotEchoToSession(item.id, mediaIdx);
      showToast("已固定回流产物到静态会话");
      await onSessionUpdated?.();
    } catch (err) {
      showToast(err instanceof Error ? err.message : "固定回流失败", true);
    } finally {
      setBusyId(null);
    }
  };

  const handleCopyMedia = async (
    media: SnapshotEchoMedia,
    includeGenerationMetadata: boolean
  ) => {
    const target = buildAttachmentCopyTarget(media);
    if (!target) {
      showToast("无法定位该图片文件", true);
      return;
    }
    await copyPluginImage(target, { includeMetadata: includeGenerationMetadata });
  };

  const handleCopyText = async (text: string) => {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      showToast("已复制快照提示词");
    } catch {
      showToast("复制失败", true);
    }
  };

  return (
    <div className="flex h-full min-h-0 flex-col gap-2">
      {/* Header summary & actions */}
      <div className="flex shrink-0 items-center justify-between gap-2 rounded-xl border border-border bg-card px-2.5 py-2">
        <div className="flex min-w-0 items-center gap-1.5 text-xs text-muted-foreground">
          <History className="h-3.5 w-3.5 shrink-0 text-primary" />
          <span className="truncate font-medium text-foreground">
            运行快照 ({snapshots.length})
          </span>
          {pinnedCount > 0 && (
            <Badge variant="outline" className="px-1.5 py-0 text-[10px]">
              固定 {pinnedCount}
            </Badge>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-1">
          <Button
            size="xs"
            variant="secondary"
            disabled={!sessionId || previewRunning}
            onClick={() => void handlePreviewReplay()}
            title="脱离 ComfyUI 运行队列直接试抽重放（生成唯一临时快照，再次试抽将覆盖，不改写静态会话）"
          >
            {previewRunning ? (
              <Loader2 className="h-3 w-3 animate-spin" />
            ) : (
              <Dices className="h-3 w-3" />
            )}
            试抽重放
          </Button>
          <Popover open={pruneOpen} onOpenChange={setPruneOpen}>
            <PopoverTrigger asChild>
              <Button
                size="xs"
                variant="ghost"
                disabled={unpinnedFinishedCount === 0}
                title="清理全部未固定的历史运行快照"
              >
                清理未固定
              </Button>
            </PopoverTrigger>
            <PopoverContent container={portalContainer} align="end" className="w-56 space-y-2 p-2.5">
              <div className="text-xs font-medium text-foreground">清理未固定快照</div>
              <p className="m-0 text-[11px] text-muted-foreground">
                将删除本会话的 {unpinnedFinishedCount} 条未固定快照，已固定与运行中快照不受影响。
              </p>
              <div className="flex justify-end gap-1.5">
                <Button size="xs" variant="ghost" onClick={() => setPruneOpen(false)}>
                  取消
                </Button>
                <Button size="xs" variant="destructive" onClick={() => void handlePrune()}>
                  确认清理
                </Button>
              </div>
            </PopoverContent>
          </Popover>
          <Button
            size="icon"
            variant="ghost"
            title="刷新运行快照"
            disabled={loading}
            onClick={() => void onRefresh()}
          >
            <RefreshCw className={cn("h-3.5 w-3.5", loading && "animate-spin")} />
          </Button>
        </div>
      </div>

      {/* Snapshot list */}
      <div className="min-h-0 flex-1 space-y-2 overflow-y-auto pr-0.5">
        {/* Single-slot overwriteable ephemeral preview snapshot (out-of-ComfyRun Studio replay) */}
        {previewSnapshot && (() => {
          const previewPrompt = extractPrimaryPrompt(previewSnapshot);
          const previewDeltas = previewSnapshot.replayed_messages || [];
          const isPreviewBusy = busyId === -1 || previewRunning;
          return (
            <div className="rounded-xl border border-dashed border-warning/60 bg-warning/5 p-2.5 text-xs">
              <div className="flex items-center justify-between gap-2">
                <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                  <span className="inline-flex items-center gap-1 rounded-full border border-warning/45 bg-warning/15 px-1.5 py-0.5 text-[10px] font-medium text-warning">
                    <Dices className="h-3 w-3" />
                    临时试抽
                  </span>
                  <span className="font-mono text-[10px] text-muted-foreground">
                    seed {previewSnapshot.seed}
                  </span>
                  {previewSnapshot.replayed_seqs && previewSnapshot.replayed_seqs.length > 0 && (
                    <Badge variant="secondary" className="px-1 py-0 text-[10px]">
                      重放 {previewSnapshot.replayed_seqs.length} 步
                    </Badge>
                  )}
                  <span className="text-[10px] text-muted-foreground">
                    唯一槽位 · 再抽覆盖
                  </span>
                </div>
                <div className="flex shrink-0 items-center gap-0.5">
                  <span className="mr-1 text-[10px] text-muted-foreground">
                    {formatTs(previewSnapshot.created_at)}
                  </span>
                  <Button
                    size="icon"
                    variant="ghost"
                    disabled={isPreviewBusy}
                    title="清除临时试抽快照"
                    onClick={() => void handleClearPreview()}
                    className="h-6 w-6 text-muted-foreground hover:text-destructive"
                  >
                    <X className="h-3.5 w-3.5" />
                  </Button>
                </div>
              </div>

              {previewPrompt && (
                <div className="mt-2 rounded-lg border border-border/70 bg-background/80 p-2">
                  <div className="flex items-start justify-between gap-1.5">
                    <p
                      className={cn(
                        "m-0 min-w-0 flex-1 whitespace-pre-wrap break-words font-mono text-[11px] leading-relaxed text-foreground/90",
                        !previewExpanded && "line-clamp-4"
                      )}
                    >
                      {previewPrompt}
                    </p>
                    <Button
                      size="icon"
                      variant="ghost"
                      title="复制试抽提示词"
                      onClick={() => void handleCopyText(previewPrompt)}
                      className="h-6 w-6 shrink-0"
                    >
                      <Copy className="h-3 w-3" />
                    </Button>
                  </div>
                </div>
              )}

              {previewDeltas.length > 0 && (
                <div className="mt-1.5">
                  <button
                    type="button"
                    onClick={() => setPreviewExpanded((v) => !v)}
                    className="flex items-center gap-1 text-[11px] text-muted-foreground hover:text-foreground"
                  >
                    {previewExpanded ? (
                      <ChevronDown className="h-3 w-3" />
                    ) : (
                      <ChevronRight className="h-3 w-3" />
                    )}
                    查看试抽重放步骤 ({previewDeltas.length})
                  </button>
                  {previewExpanded && (
                    <div className="mt-1 space-y-1 rounded-lg border border-border/60 bg-background/70 p-2">
                      {previewDeltas.map((rm) => (
                        <div key={`prev_${rm.id}_${rm.seq}`} className="text-[11px]">
                          <div className="font-medium text-foreground">
                            #{rm.seq} {rm.actor?.name || rm.kind}
                            {rm.fallback_used ? "（缓存回退）" : ""}
                          </div>
                          <div className="mt-0.5 whitespace-pre-wrap break-words font-mono text-[10px] text-muted-foreground">
                            {rm.text || rm.rendered_text || "(空)"}
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              <div className="mt-2 flex flex-wrap items-center gap-1.5 border-t border-border/60 pt-2">
                <Button
                  size="xs"
                  variant="secondary"
                  disabled={isPreviewBusy}
                  onClick={() => void handlePreviewReplay()}
                >
                  <Dices className="h-3 w-3" />
                  再试抽
                </Button>
                {previewDeltas.length > 0 && (
                  <Button
                    size="xs"
                    variant="outline"
                    disabled={isPreviewBusy}
                    onClick={() => void handleApplyPreview()}
                  >
                    <RotateCcw className="h-3 w-3" />
                    应用回会话
                  </Button>
                )}
                <Button
                  size="xs"
                  variant="outline"
                  disabled={isPreviewBusy}
                  onClick={() => void handleForkFromPreview()}
                >
                  <GitFork className="h-3 w-3" />
                  分叉会话
                </Button>
              </div>
            </div>
          );
        })()}

        {snapshots.length === 0 && !previewSnapshot ? (
          <div className="rounded-xl border border-dashed border-border px-3 py-8 text-center text-xs text-muted-foreground">
            <p className="m-0 font-medium text-foreground/80">暂无运行快照</p>
            <p className="mt-1 mb-0 text-[11px]">
              每次运行 ComfyUI 工作流时，重放产出的提示词与 Echo 回流结果会自动归档到这里（默认滚动保留最近 20 条未固定快照）。
            </p>
          </div>
        ) : (
          snapshots.map((item) => {
            const st = statusMeta(item.status);
            const promptText = extractPrimaryPrompt(item);
            const echoMedia = item.echo_media || [];
            const replayedMsgs = item.replayed_messages || [];
            const expanded = Boolean(expandedIds[item.id]);
            const isBusy = busyId === item.id;

            return (
              <div
                key={item.id}
                className={cn(
                  "rounded-xl border bg-card p-2.5 text-xs transition-colors",
                  item.status === "running"
                    ? "border-primary/45"
                    : item.pinned
                    ? "border-primary/25"
                    : "border-border"
                )}
              >
                {/* Row 1: status + metadata + pin/delete */}
                <div className="flex items-center justify-between gap-2">
                  <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                    <span
                      className={cn(
                        "inline-flex items-center gap-1 rounded-full border px-1.5 py-0.5 text-[10px] font-medium",
                        st.badgeClass
                      )}
                    >
                      {st.icon}
                      {st.label}
                    </span>
                    <span className="font-mono text-[11px] text-foreground">#{item.id}</span>
                    <span className="font-mono text-[10px] text-muted-foreground">
                      seed {item.seed}
                    </span>
                    {item.cached_from_prev && (
                      <Badge variant="outline" className="px-1 py-0 text-[10px]">
                        缓存命中
                      </Badge>
                    )}
                    {item.replayed_seqs && item.replayed_seqs.length > 0 && (
                      <Badge variant="secondary" className="px-1 py-0 text-[10px]">
                        重放 {item.replayed_seqs.length} 步
                      </Badge>
                    )}
                  </div>

                  <div className="flex shrink-0 items-center gap-0.5">
                    <span className="mr-1 text-[10px] text-muted-foreground">
                      {formatTs(item.started_at || item.created_at)}
                    </span>
                    <Button
                      size="icon"
                      variant="ghost"
                      disabled={isBusy}
                      title={item.pinned ? "取消固定（允许自动淘汰）" : "固定保留（不随滚动淘汰）"}
                      onClick={() => void handleTogglePin(item)}
                      className={cn("h-6 w-6", item.pinned && "text-primary")}
                    >
                      {item.pinned ? <Pin className="h-3.5 w-3.5" /> : <PinOff className="h-3.5 w-3.5" />}
                    </Button>
                    <Button
                      size="icon"
                      variant="ghost"
                      disabled={isBusy}
                      title="删除此快照"
                      onClick={() => void handleDelete(item)}
                      className="h-6 w-6 text-muted-foreground hover:text-destructive"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </Button>
                  </div>
                </div>

                {/* Error banner */}
                {item.status === "error" && item.error_message && (
                  <div className="mt-2 rounded-lg border border-destructive/30 bg-destructive/10 px-2 py-1.5 text-[11px] text-destructive">
                    {item.error_node_id ? `节点 #${item.error_node_id}：` : ""}
                    {item.error_message}
                  </div>
                )}

                {/* Echo media grid (Click = 90vw×90vh image preview; Ctrl+C inside copies without metadata) */}
                {echoMedia.length > 0 && (() => {
                  const snapshotImageEntries = echoMedia
                    .map((m, i) => ({ media: m, origIdx: i }))
                    .filter(
                      ({ media: m }) =>
                        !(m.media_type === "video" || /\.(mp4|webm|mov|mkv)$/i.test(m.filename || ""))
                    );
                  const snapshotPreviewItems: ImagePreviewItem[] = snapshotImageEntries.map(
                    ({ media: m }) => ({
                      url: m.url,
                      title: m.name || m.filename,
                      width: m.width,
                      height: m.height,
                      copyTarget: buildAttachmentCopyTarget(m),
                    })
                  );
                  return (
                  <div className="mt-2 grid grid-cols-2 gap-1.5">
                    {echoMedia.map((media, idx) => {
                      const isVid =
                        media.media_type === "video" ||
                        /\.(mp4|webm|mov|mkv)$/i.test(media.filename || "");
                      return (
                        <div
                          key={`${media.filename}_${idx}`}
                          className="group relative overflow-hidden rounded-lg border border-border bg-muted/40"
                        >
                          {isVid ? (
                            <video
                              src={media.url}
                              controls
                              muted
                              className="h-28 w-full object-cover"
                            />
                          ) : (
                            <img
                              src={media.url}
                              alt={media.name || media.filename}
                              title="点击预览大图（预览窗内可缩放、拖拽，Ctrl+C 复制）"
                              onClick={() => {
                                if (onPreviewImage) {
                                  onPreviewImage(media);
                                  return;
                                }
                                const previewIdx = Math.max(
                                  0,
                                  snapshotImageEntries.findIndex((e) => e.origIdx === idx)
                                );
                                openImagePreview({
                                  items: snapshotPreviewItems,
                                  initialIndex: previewIdx,
                                });
                              }}
                              className="h-28 w-full cursor-zoom-in object-cover transition-transform duration-150 group-hover:scale-[1.02]"
                            />
                          )}
                          <div className="absolute top-1 right-1 flex items-center gap-0.5 rounded-md bg-background/85 p-0.5 opacity-0 backdrop-blur-xs transition-opacity group-hover:opacity-100">
                            {!isVid && (
                              <>
                                <button
                                  type="button"
                                  title="复制图片（不含多余生成信息，含 XCN 插件标识）"
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    void handleCopyMedia(media, false);
                                  }}
                                  className="flex h-5 w-5 items-center justify-center rounded text-foreground hover:bg-accent"
                                >
                                  <Copy className="h-3 w-3" />
                                </button>
                                <button
                                  type="button"
                                  title="复制并携带 ComfyUI 生成信息"
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    void handleCopyMedia(media, true);
                                  }}
                                  className="flex h-5 w-5 items-center justify-center rounded text-foreground hover:bg-accent"
                                >
                                  <Info className="h-3 w-3" />
                                </button>
                              </>
                            )}
                            <button
                              type="button"
                              title="固定此图进静态会话"
                              onClick={(e) => {
                                e.stopPropagation();
                                void handlePinEcho(item, idx);
                              }}
                              className="flex h-5 w-5 items-center justify-center rounded text-foreground hover:bg-accent"
                            >
                              <BookmarkPlus className="h-3 w-3" />
                            </button>
                            <a
                              href={media.url}
                              target="_blank"
                              rel="noreferrer"
                              title="新标签页打开"
                              onClick={(e) => e.stopPropagation()}
                              className="flex h-5 w-5 items-center justify-center rounded text-foreground hover:bg-accent"
                            >
                              <ExternalLink className="h-3 w-3" />
                            </a>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                  );
                })()}

                {/* Prompt preview */}
                {promptText && (
                  <div className="mt-2 rounded-lg border border-border/70 bg-background/60 p-2">
                    <div className="flex items-start justify-between gap-1.5">
                      <p
                        className={cn(
                          "m-0 min-w-0 flex-1 whitespace-pre-wrap break-words font-mono text-[11px] leading-relaxed text-foreground/90",
                          !expanded && "line-clamp-3"
                        )}
                      >
                        {promptText}
                      </p>
                      <Button
                        size="icon"
                        variant="ghost"
                        title="复制提示词"
                        onClick={() => void handleCopyText(promptText)}
                        className="h-6 w-6 shrink-0"
                      >
                        <Copy className="h-3 w-3" />
                      </Button>
                    </div>
                  </div>
                )}

                {/* Dynamic replayed step deltas (collapsible) */}
                {replayedMsgs.length > 0 && (
                  <div className="mt-1.5">
                    <button
                      type="button"
                      onClick={() =>
                        setExpandedIds((prev) => ({ ...prev, [item.id]: !expanded }))
                      }
                      className="flex items-center gap-1 text-[11px] text-muted-foreground hover:text-foreground"
                    >
                      {expanded ? (
                        <ChevronDown className="h-3 w-3" />
                      ) : (
                        <ChevronRight className="h-3 w-3" />
                      )}
                      查看本次重放动态步骤 ({replayedMsgs.length})
                    </button>
                    {expanded && (
                      <div className="mt-1 space-y-1 rounded-lg border border-border/60 bg-muted/30 p-2">
                        {replayedMsgs.map((rm) => (
                          <div key={`${rm.id}_${rm.seq}`} className="text-[11px]">
                            <div className="font-medium text-foreground">
                              #{rm.seq} {rm.actor?.name || rm.kind}
                              {rm.fallback_used ? "（缓存回退）" : ""}
                            </div>
                            <div className="mt-0.5 whitespace-pre-wrap break-words font-mono text-[10px] text-muted-foreground">
                              {rm.text || rm.rendered_text || "(空)"}
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                {/* Action bar */}
                <div className="mt-2 flex flex-wrap items-center gap-1.5 border-t border-border/60 pt-2">
                  {replayedMsgs.length > 0 && (
                    <Button
                      size="xs"
                      variant="outline"
                      disabled={isBusy}
                      title="将本次重放的动态输出写回静态会话"
                      onClick={() => void handleApplyToSession(item)}
                    >
                      <RotateCcw className="h-3 w-3" />
                      应用回会话
                    </Button>
                  )}
                  <Button
                    size="xs"
                    variant="outline"
                    disabled={isBusy}
                    title="基于此快照状态在当前项目下分叉出新会话"
                    onClick={() => void handleForkFromSnapshot(item)}
                  >
                    <GitFork className="h-3 w-3" />
                    分叉会话
                  </Button>
                  {echoMedia.length > 0 && (
                    <Button
                      size="xs"
                      variant="ghost"
                      disabled={isBusy}
                      title="将此快照的全部回流产物固定为静态会话消息"
                      onClick={() => void handlePinEcho(item)}
                    >
                      <BookmarkPlus className="h-3 w-3" />
                      固定回流
                    </Button>
                  )}
                </div>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}
