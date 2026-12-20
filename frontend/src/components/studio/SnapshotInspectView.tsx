import * as React from "react";
import {
  AlertCircle,
  ArrowLeft,
  CheckCircle2,
  GitFork,
  History,
  Loader2,
  Pin,
  PinOff,
  Play,
  RotateCcw,
  Trash2,
  XCircle,
} from "lucide-react";
import type { RunSnapshotItem } from "@/lib/api";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";

export interface SnapshotControlBarProps {
  snapshot: RunSnapshotItem;
  unlockSeed: boolean;
  busy?: boolean;
  runBusy?: boolean;
  canRunSnapshot?: boolean;
  onRunSnapshot?: () => Promise<void> | void;
  onToggleUnlockSeed: (nextUnlock: boolean) => Promise<void> | void;
  onExitToLive: () => Promise<void> | void;
  onTogglePin?: () => Promise<void> | void;
  onApplyToSession: () => Promise<void> | void;
  onForkSession: () => Promise<void> | void;
  onDeleteOrClear: () => Promise<void> | void;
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

function renderStatusPill(snap: RunSnapshotItem) {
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

/**
 * Compact header control strip shown above the standard `assistant-ui` `ChatTimeline`
 * when inspecting / fixing a run snapshot.
 */
export const SnapshotControlBar: React.FC<SnapshotControlBarProps> = ({
  snapshot,
  unlockSeed,
  busy = false,
  runBusy = false,
  canRunSnapshot = true,
  onRunSnapshot,
  onToggleUnlockSeed,
  onExitToLive,
  onTogglePin,
  onApplyToSession,
  onForkSession,
  onDeleteOrClear,
}) => {
  const snapLabel = `快照 #${snapshot.id}`;
  const sourceLabel = snapshot.source_snapshot_id ? `复现自 #${snapshot.source_snapshot_id}` : "";

  return (
    <div className="flex shrink-0 flex-col gap-2">
      <div className="flex flex-col gap-2 rounded-xl border border-primary/40 bg-primary/6 px-3 py-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex min-w-0 flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-foreground">
              <History className="h-3.5 w-3.5 text-primary" />
              <span>{snapLabel}</span>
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

          <div className="flex shrink-0 items-center gap-1.5">
            {onRunSnapshot && (
              <Button
                size="xs"
                variant="default"
                disabled={busy || runBusy || !canRunSnapshot}
                onClick={() => void onRunSnapshot()}
                title={
                  !canRunSnapshot
                    ? "请先关联可用的 ComfyUI 画布或选择运行模板"
                    : unlockSeed
                    ? `按快照 #${snapshot.id} 的冻结提示词并换用新种子运行`
                    : `按快照 #${snapshot.id} 的冻结提示词与原种子 (${snapshot.seed}) 复现运行`
                }
                className="h-7 gap-1 px-2.5 text-[11px]"
              >
                {runBusy ? (
                  <Loader2 className="h-3 w-3 motion-safe:animate-spin" />
                ) : (
                  <Play className="h-3 w-3" />
                )}
                按快照运行
              </Button>
            )}
            <Button
              size="xs"
              variant="secondary"
              disabled={busy}
              onClick={() => void onExitToLive()}
              title="退出快照查看，回到实时会话"
              className="h-7 gap-1 px-2.5 text-[11px]"
            >
              <ArrowLeft className="h-3 w-3" />
              返回实时会话
            </Button>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border/60 pt-2">
          <label
            className="inline-flex cursor-pointer items-center gap-2 select-none"
            title="开启后：保持此快照的提示词不变，仅使用新的随机种子出图"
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
                ? "固定提示词，换新种子"
                : "固定提示词与原种子"}
            </span>
          </label>

          <div className="flex flex-wrap items-center gap-1">
            {onTogglePin && (
              <Button
                size="xs"
                variant={snapshot.pinned ? "secondary" : "outline"}
                disabled={busy}
                onClick={() => void onTogglePin()}
                title={snapshot.pinned ? "取消固定" : "固定快照，避免被自动清理"}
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
              title="将此快照的重放结果应用到当前会话"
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
              aria-label="删除快照"
              title="删除此快照"
              onClick={() => void onDeleteOrClear()}
              className="h-6.5 w-6.5 text-muted-foreground hover:text-destructive"
            >
              <Trash2 className="h-3.5 w-3.5" />
            </Button>
          </div>
        </div>
      </div>

      {snapshot.status === "error" && snapshot.error_message && (
        <div className="rounded-lg border border-destructive/35 bg-destructive/10 px-3 py-2 text-xs text-destructive">
          {snapshot.error_node_id ? `节点 #${snapshot.error_node_id} 执行失败：` : "执行失败："}
          {snapshot.error_message}
        </div>
      )}
    </div>
  );
};
