import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { ArrowUpLeft, BookPlus, Star, Trash2 } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectGroup, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { showToast, xcnApi, type HistoryItem } from "@/lib/api";
import { cn } from "@/lib/utils";

export interface HistoryTabProps {
  active: boolean;
  portalContainer?: HTMLElement | null;
  onInsertToComposer: (text: string, mode?: "append" | "replace") => void;
}

const PROMPT_KINDS = [
  ["full", "完整"],
  ["prefix", "前缀/样式"],
  ["artist", "画师串"],
  ["negative", "负面词"],
  ["snippet", "片段"],
] as const;

const TIME_FORMAT = new Intl.DateTimeFormat("sv-SE", { dateStyle: "short", timeStyle: "short" });
const FIELD_CLASS = "grid min-w-0 gap-1.5 text-xs text-muted-foreground";

type HistoryDialog =
  | { type: "clear" }
  | { type: "promote"; id: number; title: string; kind: string; folder: string };

function formatTime(timestamp: number) {
  return timestamp ? TIME_FORMAT.format(timestamp * 1000) : "";
}

export function HistoryTab(props: HistoryTabProps) {
  return (
    <div className="min-w-0 text-foreground">
      <div className="sticky -top-4 z-10 -mx-4 -mt-4 mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-border bg-background/95 px-4 pt-3 pb-2.5 backdrop-blur-xs">
        <div className="text-xs font-semibold text-foreground">出图提示词历史</div>
        <span className="text-[11px] text-muted-foreground">
          运行实例快照与 Echo 回流已收口至对应会话内的「运行快照」面板管理
        </span>
      </div>
      <GenerationHistory {...props} />
    </div>
  );
}

function GenerationHistory({ active, portalContainer, onInsertToComposer }: HistoryTabProps) {
  const [query, setQuery] = useState("");
  const [search, setSearch] = useState("");
  const [favorite, setFavorite] = useState(false);
  const [revision, setRevision] = useState(0);
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [listError, setListError] = useState("");
  const [actionError, setActionError] = useState("");
  const [busy, setBusy] = useState(false);
  const [dialog, setDialog] = useState<HistoryDialog | null>(null);
  const dialogTrigger = useRef<HTMLButtonElement>(null);
  const kindId = useId();

  useEffect(() => {
    const timer = window.setTimeout(() => setSearch(query.trim()), 150);
    return () => window.clearTimeout(timer);
  }, [query]);

  useEffect(() => {
    if (!active) return;
    let ignore = false;
    setLoading(true);
    setListError("");
    void xcnApi.listHistory({ q: search, favorite, limit: 150 })
      .then(({ items }) => {
        if (!ignore) setItems(items ?? []);
      })
      .catch((error: unknown) => {
        if (!ignore) setListError(error instanceof Error ? error.message : String(error));
      })
      .finally(() => {
        if (!ignore) setLoading(false);
      });
    return () => { ignore = true; };
  }, [active, search, favorite, revision]);

  function reloadHistory() {
    setRevision((current) => current + 1);
  }

  function openDialog(nextDialog: HistoryDialog, trigger: HTMLButtonElement) {
    dialogTrigger.current = trigger;
    setActionError("");
    setDialog(nextDialog);
  }

  function closeDialog() {
    if (busy) return;
    setDialog(null);
    setActionError("");
  }

  async function runAction(perform: () => Promise<void>) {
    if (busy) return;
    setBusy(true);
    setActionError("");
    try {
      await perform();
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      setActionError(message);
      showToast(message, true);
    } finally {
      setBusy(false);
    }
  }

  function submitDialog(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!dialog) return;
    void runAction(async () => {
      if (dialog.type === "clear") {
        const { removed } = await xcnApi.clearHistory();
        showToast("已清理 " + removed + " 条未收藏记录");
        reloadHistory();
      } else {
        await xcnApi.promoteHistory(dialog.id, {
          title: dialog.title.trim(),
          kind: dialog.kind,
          folder: dialog.folder.trim() || "From History",
        });
        showToast("已保存到提示词库");
      }
      setDialog(null);
    });
  }

  const clearing = dialog?.type === "clear";

  return (
    <div className="flex min-w-0 flex-col gap-3 text-foreground">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <Input type="search" className="sm:w-64" aria-label="搜索历史提示词" placeholder="搜索历史提示词…"
            value={query} onChange={(event) => setQuery(event.target.value)} />
          <Button size="sm" variant={favorite ? "secondary" : "outline"}
            aria-pressed={favorite} onClick={() => setFavorite((current) => !current)}>
            <Star aria-hidden="true" className={cn("size-3.5", favorite ? "fill-warning text-warning" : "text-muted-foreground")} />
            仅看收藏
          </Button>
        </div>
        <Button size="sm" variant="destructive" disabled={busy} onClick={(event) => openDialog({ type: "clear" }, event.currentTarget)}>
          <Trash2 aria-hidden="true" className="size-3.5" /> 清理未收藏
        </Button>
      </div>

      <div className="flex flex-col gap-2" aria-busy={loading}>
        {listError && <p role="alert" className="text-xs text-destructive">{listError}</p>}
        {actionError && !dialog && <p role="alert" className="text-xs text-destructive">{actionError}</p>}
        {items.length === 0 && !listError && (
          <p role="status" className="rounded-lg border border-border bg-card p-4 text-sm text-muted-foreground">
            {loading ? "正在加载历史记录…" : "暂无匹配的历史记录。运行生图节点时会自动归档。"}
          </p>
        )}
        {items.map((item, idx) => (
          <article key={item.id} className={cn("grid gap-2.5 rounded-lg border border-border bg-card p-3", idx >= 12 && "xcn-list-deferred")}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <Badge>{SOURCE_MODE_LABELS[item.source_mode || "direct"] ?? (item.source_mode || "直出")}</Badge>
                <p className="text-xs text-muted-foreground">
                  Seed {item.seed} · 用过 {item.use_count} 次
                  {item.last_used_at ? " · " + formatTime(item.last_used_at) : ""}
                </p>
              </div>
              <div className="flex flex-wrap gap-1.5">
                <Button size="sm" variant={item.favorite ? "secondary" : "ghost"} aria-pressed={item.favorite} disabled={busy}
                  onClick={() => void runAction(async () => {
                    await xcnApi.setHistoryFavorite(item.id, !item.favorite);
                    reloadHistory();
                  })}>
                  <Star aria-hidden="true" className={cn("size-3.5", item.favorite && "fill-warning text-warning")} /> {item.favorite ? "已收藏" : "收藏"}
                </Button>
                <Button size="sm" variant="outline" onClick={() => onInsertToComposer(item.final_prompt || item.raw_prompt, "replace")}>
                  <ArrowUpLeft aria-hidden="true" className="size-3.5" /> 填入
                </Button>
                <Button size="sm" variant="outline" disabled={busy} onClick={(event) => openDialog({
                  type: "promote",
                  id: item.id,
                  title: (item.raw_prompt || item.final_prompt).slice(0, 32),
                  kind: "full",
                  folder: "From History",
                }, event.currentTarget)}>
                  <BookPlus aria-hidden="true" className="size-3.5" /> 入库
                </Button>
                <Button size="sm" variant="destructive" disabled={busy} onClick={() => void runAction(async () => {
                  await xcnApi.deleteHistory(item.id);
                  reloadHistory();
                })}>
                  <Trash2 aria-hidden="true" className="size-3.5" /> 删除
                </Button>
              </div>
            </div>
            <p className="max-h-48 overflow-y-auto overflow-x-hidden rounded-md border border-border/70 bg-background p-2.5 font-mono text-xs wrap-anywhere whitespace-pre-wrap [scrollbar-gutter:stable]">
              {item.final_prompt}
            </p>
          </article>
        ))}
      </div>

      <Dialog open={active && dialog !== null} onOpenChange={(open) => { if (!open) closeDialog(); }}>
        <DialogContent container={portalContainer} hideClose className="w-[calc(100%_-_2rem)]" onCloseAutoFocus={(event) => {
          event.preventDefault();
          dialogTrigger.current?.focus();
        }}>
          <form onSubmit={submitDialog} className="grid gap-4">
            <DialogHeader>
              <DialogTitle>{clearing ? "清理未收藏记录" : "保存到提示词库"}</DialogTitle>
              <DialogDescription>
                {clearing ? "确认删除所有未收藏的历史记录？" : "为这条历史记录设置标题、分类和文件夹。"}
              </DialogDescription>
            </DialogHeader>
            {dialog?.type === "promote" && (
              <fieldset disabled={busy} className="grid min-w-0 gap-3">
                <label className={FIELD_CLASS}>
                  标题
                  <Input value={dialog.title} onChange={(event) => setDialog({ ...dialog, title: event.target.value })} />
                </label>
                <div className="grid gap-3 sm:grid-cols-2">
                  <div className={FIELD_CLASS}>
                    <label htmlFor={kindId}>分类</label>
                    <Select value={dialog.kind} disabled={busy} onValueChange={(value) => setDialog({ ...dialog, kind: value })}>
                      <SelectTrigger id={kindId}><SelectValue /></SelectTrigger>
                      <SelectContent container={portalContainer}>
                        <SelectGroup>
                          {PROMPT_KINDS.map(([value, label]) => <SelectItem key={value} value={value}>{label}</SelectItem>)}
                        </SelectGroup>
                      </SelectContent>
                    </Select>
                  </div>
                  <label className={FIELD_CLASS}>
                    文件夹
                    <Input value={dialog.folder} onChange={(event) => setDialog({ ...dialog, folder: event.target.value })} />
                  </label>
                </div>
              </fieldset>
            )}
            {actionError && <p role="alert" className="text-xs text-destructive">{actionError}</p>}
            <DialogFooter>
              <Button disabled={busy} onClick={closeDialog}>取消</Button>
              <Button variant={clearing ? "destructive" : "default"} type="submit" disabled={busy}>
                {busy ? "正在处理…" : clearing ? "确认清理" : "入库"}
              </Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>
    </div>
  );
}

const SOURCE_MODE_LABELS: Record<string, string> = {
  direct: "直出",
  template: "直出",
  llm: "语言模型",
  tagger: "图片反推",
  fn: "文本工具",
  mcp: "外部助手",
};
