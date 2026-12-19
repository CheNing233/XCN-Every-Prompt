import * as React from "react";
import {
  AlertCircle,
  ArrowLeft,
  BookmarkPlus,
  Check,
  CheckCircle2,
  Copy,
  Dices,
  ExternalLink,
  FileCode2,
  GitFork,
  Loader2,
  Lock,
  Pin,
  PinOff,
  RotateCcw,
  Trash2,
  Unlock,
  XCircle,
  ZoomIn,
} from "lucide-react";
import {
  showToast,
  type RunSnapshotItem,
  type SnapshotEchoMedia,
} from "@/lib/api";
import { buildAttachmentCopyTarget, copyPluginImage } from "@/lib/image-copy";
import { openImagePreview, type ImagePreviewItem } from "@/components/ui/ImagePreviewModal";
import { cn } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";

export interface SnapshotInspectViewProps {
  snapshot: RunSnapshotItem;
  unlockSeed: boolean;
  busy?: boolean;
  onToggleUnlockSeed: (nextUnlock: boolean) => Promise<void> | void;
  onExitToLive: () => Promise<void> | void;
  onTogglePin?: () => Promise<void> | void;
  onApplyToSession: () => Promise<void> | void;
  onForkSession: () => Promise<void> | void;
  onDeleteOrClear: () => Promise<void> | void;
  onPinEchoMedia?: (mediaIdx: number) => Promise<void> | void;
  onRerunPreview?: () => Promise<void> | void;
}

function formatTs(ts?: number): string {
  if (!ts || !Number.isFinite(ts)) return "";
  try {
    const d = new Date(ts * 1000);
    const pad = (n: number) => String(n).padStart(2, "0");
    return `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  } catch {
    return "";
  }
}

function extractStringOutputs(snap: RunSnapshotItem): Array<{ name: string; value: string }> {
  const out: Array<{ name: string; value: string }> = [];
  for (const item of snap.outputs || []) {
    if (!item || typeof item !== "object") continue;
    const kind = String(item.kind || "string").toLowerCase();
    if (kind !== "string") continue;
    out.push({
      name: String(item.name || "prompt"),
      value: String(item.value || ""),
    });
  }
  return out;
}

function renderStatusPill(snap: RunSnapshotItem) {
  if (snap.is_preview || snap.status === "preview") {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-warning/45 bg-warning/15 px-2 py-0.5 text-[10.5px] font-medium text-warning">
        <Dices className="h-3 w-3" />
        临时试抽
      </span>
    );
  }
  const st = String(snap.status || "completed").toLowerCase();
  if (st === "running") {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-primary/40 bg-primary/15 px-2 py-0.5 text-[10.5px] font-medium text-primary">
        <Loader2 className="h-3 w-3 motion-safe:animate-spin" />
        运行中
      </span>
    );
  }
  if (st === "error") {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-destructive/40 bg-destructive/15 px-2 py-0.5 text-[10.5px] font-medium text-destructive">
        <XCircle className="h-3 w-3" />
        失败
      </span>
    );
  }
  if (st === "interrupted") {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-warning/40 bg-warning/15 px-2 py-0.5 text-[10.5px] font-medium text-warning">
        <AlertCircle className="h-3 w-3" />
        已中断
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 rounded-full border border-success/35 bg-success/12 px-2 py-0.5 text-[10.5px] font-medium text-success">
      <CheckCircle2 className="h-3 w-3" />
      已完成
    </span>
  );
}

export const SnapshotInspectView: React.FC<SnapshotInspectViewProps> = ({
  snapshot,
  unlockSeed,
  busy = false,
  onToggleUnlockSeed,
  onExitToLive,
  onTogglePin,
  onApplyToSession,
  onForkSession,
  onDeleteOrClear,
  onPinEchoMedia,
  onRerunPreview,
}) => {
  const isPreview = Boolean(snapshot.is_preview || snapshot.status === "preview");
  const stringOutputs = React.useMemo(() => extractStringOutputs(snapshot), [snapshot]);
  const replayedMsgs = snapshot.replayed_messages || [];
  const echoMedia = snapshot.echo_media || [];

  const [copyBusyKey, setCopyBusyKey] = React.useState<string | null>(null);
  const [copiedKey, setCopiedKey] = React.useState<string | null>(null);
  const copyTimerRef = React.useRef<number | null>(null);

  React.useEffect(() => {
    return () => {
      if (copyTimerRef.current != null) window.clearTimeout(copyTimerRef.current);
    };
  }, []);

  const handleCopyMedia = async (
    media: SnapshotEchoMedia,
    key: string,
    includeMetadata: boolean
  ) => {
    const target = buildAttachmentCopyTarget(media);
    if (!target || copyBusyKey) return;
    setCopyBusyKey(key);
    try {
      const res = await copyPluginImage(target, { includeMetadata });
      if (res.ok) {
        setCopiedKey(key);
        if (copyTimerRef.current != null) window.clearTimeout(copyTimerRef.current);
        copyTimerRef.current = window.setTimeout(() => setCopiedKey(null), 1500);
      }
    } finally {
      setCopyBusyKey(null);
    }
  };

  const handleCopyText = async (text: string, key: string) => {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      if (copyTimerRef.current != null) window.clearTimeout(copyTimerRef.current);
      copyTimerRef.current = window.setTimeout(() => setCopiedKey(null), 1500);
      showToast("已复制提示词");
    } catch {
      showToast("复制失败", true);
    }
  };

  const imageMediaEntries = React.useMemo(
    () =>
      echoMedia
        .map((m, i) => ({ media: m, origIdx: i }))
        .filter(
          ({ media: m }) =>
            !(m.media_type === "video" || /\.(mp4|webm|mov|mkv)$/i.test(m.filename || ""))
        ),
    [echoMedia]
  );

  const previewItems = React.useMemo<ImagePreviewItem[]>(
    () =>
      imageMediaEntries.map(({ media: m }) => ({
        url: m.url,
        title: m.name || m.filename,
        width: m.width,
        height: m.height,
        copyTarget: buildAttachmentCopyTarget(m),
      })),
    [imageMediaEntries]
  );

  const snapLabel = isPreview ? "临时试抽" : `快照 #${snapshot.id}`;
  const sourceLabel =
    snapshot.source_snapshot_id === "preview"
      ? "复现自 临时试抽"
      : snapshot.source_snapshot_id
      ? `复现自 #${snapshot.source_snapshot_id}`
      : "";

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-2 overflow-hidden">
      {/* Top Snapshot Fix Control Bar */}
      <div
        className={cn(
          "flex shrink-0 flex-col gap-2 rounded-xl border px-3 py-2.5",
          isPreview
            ? "border-warning/50 bg-warning/8"
            : "border-primary/40 bg-primary/6"
        )}
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex min-w-0 flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-foreground">
              {unlockSeed ? (
                <Unlock className="h-3.5 w-3.5 text-warning" />
              ) : (
                <Lock className="h-3.5 w-3.5 text-primary" />
              )}
              <span>{snapLabel} · 复现模式</span>
            </span>
            {renderStatusPill(snapshot)}
            <span className="rounded bg-background/80 px-1.5 py-0.5 font-mono text-[10.5px] text-muted-foreground tabular-nums">
              seed {snapshot.seed}
            </span>
            {sourceLabel && (
              <Badge variant="outline" className="px-1.5 py-0 text-[10px]">
                {sourceLabel}
                {snapshot.seed_unlocked ? " · 换种" : ""}
              </Badge>
            )}
            <span className="font-mono text-[10.5px] text-muted-foreground tabular-nums">
              {formatTs(snapshot.finished_at || snapshot.created_at)}
            </span>
          </div>

          <Button
            size="xs"
            variant="secondary"
            disabled={busy}
            onClick={() => void onExitToLive()}
            title="退出快照复现，回到静态会话编辑态"
            className="h-7 gap-1 px-2.5 text-[11px]"
          >
            <ArrowLeft className="h-3 w-3" />
            返回实时会话
          </Button>
        </div>

        {/* High-frequency Seed Unlock Control + Secondary Actions */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border/60 pt-2">
          <label
            className="inline-flex cursor-pointer items-center gap-2 select-none"
            title="开启后：提示词与输出端口保持冻结不变（0ms 跳过重放），仅释放种子使用新随机值；下游 KSampler 连线自本节点 seed 口或在 WebUI 运行时自动联动"
          >
            <Switch
              checked={unlockSeed}
              disabled={busy}
              aria-label="单独解锁种子"
              onCheckedChange={(checked) => void onToggleUnlockSeed(Boolean(checked))}
            />
            <span className="text-xs font-medium text-foreground">单独解锁种子</span>
            <span className="hidden text-[11px] text-muted-foreground sm:inline">
              {unlockSeed
                ? "当前：原词固定，换新种子抽图"
                : "当前：原词与原种子完全复现"}
            </span>
          </label>

          <div className="flex flex-wrap items-center gap-1">
            {isPreview && onRerunPreview && (
              <Button
                size="xs"
                variant="outline"
                disabled={busy}
                onClick={() => void onRerunPreview()}
                title="重新试抽一次（覆盖当前临时试抽）"
                className="h-6.5 gap-1 px-2 text-[11px]"
              >
                <Dices className="h-3 w-3" />
                再试抽
              </Button>
            )}
            {!isPreview && onTogglePin && (
              <Button
                size="xs"
                variant={snapshot.pinned ? "secondary" : "outline"}
                disabled={busy}
                onClick={() => void onTogglePin()}
                title={snapshot.pinned ? "取消固定（恢复自动淘汰计数）" : "固定留存（不计入 20 条上限）"}
                className="h-6.5 gap-1 px-2 text-[11px]"
              >
                {snapshot.pinned ? (
                  <PinOff className="h-3 w-3 text-primary" />
                ) : (
                  <Pin className="h-3 w-3" />
                )}
                {snapshot.pinned ? "已固定" : "固定"}
              </Button>
            )}
            <Button
              size="xs"
              variant="outline"
              disabled={busy}
              onClick={() => void onApplyToSession()}
              title="将本次快照的重放结果正式写回静态会话"
              className="h-6.5 gap-1 px-2 text-[11px]"
            >
              <RotateCcw className="h-3 w-3" />
              写回会话
            </Button>
            <Button
              size="xs"
              variant="outline"
              disabled={busy}
              onClick={() => void onForkSession()}
              title="以此快照为基础分叉一条全新会话"
              className="h-6.5 gap-1 px-2 text-[11px]"
            >
              <GitFork className="h-3 w-3" />
              分叉会话
            </Button>
            <Button
              size="icon"
              variant="ghost"
              disabled={busy}
              aria-label={isPreview ? "清除临时试抽" : "删除快照"}
              title={isPreview ? "清除临时试抽并回到实时会话" : "删除此快照"}
              onClick={() => void onDeleteOrClear()}
              className="h-6.5 w-6.5 text-muted-foreground hover:text-destructive"
            >
              <Trash2 className="h-3.5 w-3.5" />
            </Button>
          </div>
        </div>
      </div>

      {/* Main Scrollable Snapshot Details */}
      <div className="min-h-0 flex-1 space-y-2.5 overflow-y-auto rounded-xl border border-border bg-background p-3">
        {snapshot.status === "error" && snapshot.error_message && (
          <div className="rounded-lg border border-destructive/35 bg-destructive/10 px-3 py-2 text-xs text-destructive">
            {snapshot.error_node_id ? `节点 #${snapshot.error_node_id} 执行失败：` : "执行失败："}
            {snapshot.error_message}
          </div>
        )}

        {/* Echo Output Media */}
        {echoMedia.length > 0 && (
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-[11px] font-medium text-muted-foreground">
              <span>本次回流产物（{echoMedia.length}）</span>
              <span className="text-[10.5px]">点击图片预览大图，预览内 Ctrl+C 复制</span>
            </div>
            <div
              className={cn(
                "grid gap-2",
                echoMedia.length === 1
                  ? "grid-cols-1 max-w-[360px]"
                  : echoMedia.length === 2
                  ? "grid-cols-2 max-w-[520px]"
                  : "grid-cols-2 sm:grid-cols-3"
              )}
            >
              {echoMedia.map((media, idx) => {
                const isVid =
                  media.media_type === "video" ||
                  /\.(mp4|webm|mov|mkv)$/i.test(media.filename || "");
                const cleanKey = `snap_clean_${idx}`;
                const fullKey = `snap_full_${idx}`;
                return (
                  <div
                    key={`${media.filename}_${idx}`}
                    className="group relative overflow-hidden rounded-lg border border-border bg-card"
                  >
                    {isVid ? (
                      <video
                        src={media.url}
                        controls
                        playsInline
                        preload="metadata"
                        className="max-h-72 w-full bg-black object-contain"
                      />
                    ) : (
                      <button
                        type="button"
                        onClick={() => {
                          const pIdx = Math.max(
                            0,
                            imageMediaEntries.findIndex((e) => e.origIdx === idx)
                          );
                          openImagePreview({ items: previewItems, initialIndex: pIdx });
                        }}
                        title="点击预览大图（预览窗内可缩放、拖拽，Ctrl+C 复制）"
                        className={cn(
                          "relative flex w-full cursor-zoom-in items-center justify-center overflow-hidden bg-black/25",
                          echoMedia.length === 1 ? "max-h-80" : "h-44"
                        )}
                      >
                        <img
                          src={media.url}
                          alt={media.name || media.filename}
                          className={cn(
                            "transition-transform duration-150 group-hover:scale-[1.01]",
                            echoMedia.length === 1
                              ? "block h-auto max-h-80 w-auto max-w-full object-contain"
                              : "h-full w-full object-cover"
                          )}
                        />
                        <span className="pointer-events-none absolute right-2 top-2 inline-flex items-center gap-1 rounded-md bg-black/70 px-1.5 py-0.5 text-[10px] font-medium text-white opacity-0 transition-opacity group-hover:opacity-100">
                          <ZoomIn className="h-2.5 w-2.5" />
                          预览
                        </span>
                      </button>
                    )}

                    <div className="flex items-center justify-between gap-1 border-t border-border/70 px-2 py-1 text-[10.5px]">
                      <span
                        className="min-w-0 truncate text-muted-foreground"
                        title={media.name || media.filename}
                      >
                        {media.width && media.height
                          ? `${media.width}×${media.height}`
                          : media.name || media.filename}
                      </span>
                      <div className="flex shrink-0 items-center gap-0.5">
                        {!isVid && (
                          <>
                            <button
                              type="button"
                              disabled={Boolean(copyBusyKey)}
                              aria-label="复制图片"
                              title="复制图片（已去除生成信息，含 XCN 插件标识）"
                              onClick={() => void handleCopyMedia(media, cleanKey, false)}
                              className={cn(
                                "inline-flex h-5 w-5 items-center justify-center rounded transition-colors",
                                copiedKey === cleanKey
                                  ? "bg-success/20 text-success"
                                  : "bg-secondary text-foreground hover:bg-primary hover:text-primary-foreground"
                              )}
                            >
                              {copiedKey === cleanKey ? (
                                <Check className="h-2.5 w-2.5" />
                              ) : (
                                <Copy className="h-2.5 w-2.5" />
                              )}
                            </button>
                            <button
                              type="button"
                              disabled={Boolean(copyBusyKey)}
                              aria-label="复制并携带生成信息"
                              title="复制并携带 ComfyUI 生成信息"
                              onClick={() => void handleCopyMedia(media, fullKey, true)}
                              className={cn(
                                "inline-flex h-5 w-5 items-center justify-center rounded transition-colors",
                                copiedKey === fullKey
                                  ? "bg-success/20 text-success"
                                  : "bg-secondary text-foreground hover:bg-primary hover:text-primary-foreground"
                              )}
                            >
                              {copiedKey === fullKey ? (
                                <Check className="h-2.5 w-2.5" />
                              ) : (
                                <FileCode2 className="h-2.5 w-2.5" />
                              )}
                            </button>
                          </>
                        )}
                        {onPinEchoMedia && (
                          <button
                            type="button"
                            disabled={busy}
                            aria-label="固定进静态会话"
                            title="将此回流图固定写入静态会话"
                            onClick={() => void onPinEchoMedia(idx)}
                            className="inline-flex h-5 w-5 items-center justify-center rounded bg-secondary text-foreground transition-colors hover:bg-primary hover:text-primary-foreground"
                          >
                            <BookmarkPlus className="h-2.5 w-2.5" />
                          </button>
                        )}
                        <a
                          href={media.url}
                          target="_blank"
                          rel="noreferrer"
                          aria-label="新标签页打开"
                          title="新标签页打开原图"
                          className="inline-flex h-5 w-5 items-center justify-center rounded bg-secondary text-foreground transition-colors hover:bg-accent"
                        >
                          <ExternalLink className="h-2.5 w-2.5" />
                        </a>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* Frozen Output Prompts */}
        {stringOutputs.length > 0 && (
          <div className="space-y-1.5">
            <div className="text-[11px] font-medium text-muted-foreground">
              已冻结的输出内容（再次运行时直接复用）
            </div>
            <div className="space-y-2">
              {stringOutputs.map((out, idx) => {
                const textKey = `out_text_${idx}`;
                return (
                  <div
                    key={`${out.name}_${idx}`}
                    className="rounded-lg border border-border bg-card p-2.5"
                  >
                    <div className="mb-1.5 flex items-center justify-between gap-2">
                      <span className="font-mono text-[11px] font-medium text-foreground">
                        {out.name}
                      </span>
                      <div className="flex items-center gap-1.5">
                        <span className="font-mono text-[10px] text-muted-foreground tabular-nums">
                          {out.value.length} 字
                        </span>
                        <Button
                          size="xs"
                          variant="ghost"
                          onClick={() => void handleCopyText(out.value, textKey)}
                          className="h-5.5 gap-1 px-1.5 text-[10.5px]"
                        >
                          {copiedKey === textKey ? (
                            <Check className="h-2.5 w-2.5 text-success" />
                          ) : (
                            <Copy className="h-2.5 w-2.5" />
                          )}
                          {copiedKey === textKey ? "已复制" : "复制"}
                        </Button>
                      </div>
                    </div>
                    <div className="max-h-52 overflow-y-auto whitespace-pre-wrap break-words rounded-md border border-border/60 bg-background px-2.5 py-2 font-mono text-[11.5px] leading-relaxed text-foreground/95 select-text">
                      {out.value || "(空)"}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* Dynamic Replayed Steps Detail */}
        {replayedMsgs.length > 0 && (
          <div className="space-y-1.5">
            <div className="text-[11px] font-medium text-muted-foreground">
              本次动态重放步骤（{replayedMsgs.length} 步）
            </div>
            <div className="space-y-1.5">
              {replayedMsgs.map((rm, idx) => (
                <div
                  key={`${rm.seq}_${idx}`}
                  className="rounded-lg border border-border/80 bg-card/70 px-2.5 py-2"
                >
                  <div className="mb-1 flex items-center gap-1.5 text-[10.5px]">
                    <span className="font-mono font-medium text-primary">#{rm.seq}</span>
                    <span className="text-foreground/90">
                      {rm.actor?.name || (rm.kind === "user" ? "用户动态变量" : "角色输出")}
                    </span>
                  </div>
                  <div className="whitespace-pre-wrap break-words font-mono text-[11px] leading-relaxed text-muted-foreground select-text">
                    {rm.text || rm.rendered_text || "(空)"}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {echoMedia.length === 0 && stringOutputs.length === 0 && replayedMsgs.length === 0 && (
          <div className="flex h-32 items-center justify-center text-xs text-muted-foreground">
            {snapshot.status === "running"
              ? "ComfyUI 正在执行，产物将自动回流到此快照…"
              : "该快照暂无可预览的输出内容"}
          </div>
        )}
      </div>

      {/* Concise Status Footer */}
      <div className="flex shrink-0 items-center justify-between gap-2 rounded-xl border border-border bg-card px-3 py-2 text-[11px] text-muted-foreground">
        <span>
          已固定使用此快照输出，点击运行或 ComfyUI Queue 不会覆盖原快照（新结果将沉淀为新快照）。
        </span>
      </div>
    </div>
  );
};
