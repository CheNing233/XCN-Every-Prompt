import { useEffect, useId, useMemo, useRef, useState, type FormEvent } from "react";
import { ArrowUpLeft, BookPlus, Copy, RefreshCw, Star, Trash2 } from "lucide-react";

import { Badge, type BadgeProps } from "@/components/ui/badge";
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
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { showToast, xcnApi, type HistoryItem, type RunSnapshotItem } from "@/lib/api";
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
  const [view, setView] = useState("history");

  return (
    <Tabs value={view} onValueChange={setView} activationMode="manual" className="min-w-0 text-foreground">
      <div className="sticky -top-4 z-10 -mx-4 -mt-4 mb-3 border-b border-border bg-background/95 px-4 pt-3 pb-2.5 backdrop-blur-xs">
        <TabsList aria-label="历史存档" className="w-fit max-w-full flex-wrap">
          <TabsTrigger value="history">出图历史</TabsTrigger>
          <TabsTrigger value="snapshots">重放快照</TabsTrigger>
        </TabsList>
      </div>
      <TabsContent value="history" forceMount className={cn("mt-0 min-w-0", view !== "history" && "hidden")}>
        <GenerationHistory {...props} active={props.active && view === "history"} />
      </TabsContent>
      <TabsContent value="snapshots" forceMount className={cn("mt-0 min-w-0", view !== "snapshots" && "hidden")}>
        <RunSnapshots {...props} active={props.active && view === "snapshots"} />
      </TabsContent>
    </Tabs>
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

const TRIGGER_LABELS: Record<string, string> = {
  comfy_queue: "工作流运行",
  mcp: "MCP 调用",
  manual: "手动执行",
};

const TRIGGER_BADGES: Record<string, BadgeProps["variant"]> = {
  comfy_queue: "info",
  mcp: "secondary",
  manual: "outline",
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function textValue(value: unknown) {
  return typeof value === "string" ? value : "";
}

function snapshotTitle(item: RunSnapshotItem) {
  const session = item.snapshot?.session;
  return item.session_title?.trim() || (isRecord(session) ? textValue(session.title) : "");
}

function imageBindingSummary(output: Record<string, unknown>) {
  const source = textValue(output.source);
  if (source === "wired") return "画布连线图";
  if (source === "unbound") return "未绑定图片";

  const name = textValue(output.image_name) || textValue(output.filename);
  const label = textValue(output.label);
  const size = typeof output.width === "number" && typeof output.height === "number"
    ? `${output.width} × ${output.height}` : "";
  const binding = source === "attachment" ? "附件绑定" : source;
  return Array.from(new Set([binding, label, name, size].filter(Boolean))).join(" · ") || "未绑定图片";
}

function snapshotOutputs(item: RunSnapshotItem) {
  const stored = item.snapshot?.output;
  const final = isRecord(stored) ? stored : undefined;
  const outputs = (item.outputs ?? []).filter(isRecord);
  if (outputs.length) return outputs;
  const storedOutputs = Array.isArray(final?.outputs) ? final.outputs.filter(isRecord) : [];
  if (storedOutputs.length) return storedOutputs;

  const prompt = textValue(final?.prompt);
  const negative = textValue(final?.negative);
  if (!prompt && !negative) return [];
  return [
    { name: "prompt", kind: "string", value: prompt },
    ...(negative ? [{ name: "negative", kind: "string", value: negative }] : []),
  ];
}

async function copyOutput(text: string) {
  try {
    if (!navigator.clipboard) throw new Error("当前浏览器无法访问剪贴板");
    await navigator.clipboard.writeText(text);
    showToast("已复制主输出");
  } catch (error) {
    showToast(error instanceof Error ? error.message : String(error), true);
  }
}

function SnapshotCard({ item, onInsert }: { item: RunSnapshotItem; onInsert: (text: string) => void }) {
  const outputs = snapshotOutputs(item).map((output, index) => {
    const kind = textValue(output.kind).toLowerCase() === "image" ? "IMAGE" : "STRING";
    return {
      key: textValue(output.id) || index,
      name: textValue(output.name) || `输出 ${index + 1}`,
      kind,
      preview: kind === "IMAGE" ? imageBindingSummary(output) : textValue(output.value),
    };
  });
  const mainOutput = outputs.find((output) => output.kind === "STRING")?.preview ?? "";
  const replayed = item.replayed_seqs ?? [];
  const title = snapshotTitle(item) || "未命名会话";

  return (
    <article className="grid min-w-0 gap-3 rounded-lg border border-border bg-card p-3">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="grid min-w-0 gap-1.5">
          <div className="flex min-w-0 flex-wrap items-center gap-2">
            <h3 className="m-0 min-w-0 text-sm font-semibold wrap-anywhere">{title}</h3>
            <Badge variant={TRIGGER_BADGES[item.trigger_source] ?? "outline"}>{TRIGGER_LABELS[item.trigger_source] ?? (item.trigger_source || "未知来源")}</Badge>
          </div>
          <p className="m-0 min-w-0 font-mono text-xs break-all text-muted-foreground">{item.session_id}</p>
        </div>
        <div className="flex flex-wrap gap-1.5">
          <Button size="sm" disabled={!mainOutput} onClick={() => void copyOutput(mainOutput)}>
            <Copy aria-hidden="true" className="size-3.5" /> 复制
          </Button>
          <Button size="sm" variant="outline" disabled={!mainOutput} onClick={() => onInsert(mainOutput)}>
            <ArrowUpLeft aria-hidden="true" className="size-3.5" /> 填入
          </Button>
        </div>
      </div>

      <div className="flex min-w-0 flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground tabular-nums">
        <span>Seed <span className="text-foreground">{item.seed}</span></span>
        <span>{formatTime(item.created_at)}</span>
        <span className="min-w-0 wrap-anywhere">
          {replayed.length ? `重算步骤 ${replayed.map((seq) => `#${seq}`).join(", ")}` : "全部固定"}
        </span>
      </div>

      {outputs.length === 0 ? <p className="m-0 text-xs text-muted-foreground">此快照无输出。</p> : (
        <ul role="list" aria-label="快照输出" className="m-0 grid min-w-0 list-none gap-2 p-0">
          {outputs.map((output) => (
            <li key={output.key} className="grid min-w-0 gap-1.5 rounded-lg border border-border bg-background p-2.5">
              <div className="flex min-w-0 flex-wrap items-center gap-2">
                <Badge variant="secondary" className="px-1.5 py-0 text-[10px]">{output.kind === "IMAGE" ? "图片" : "文本"}</Badge>
                <span className="min-w-0 font-mono text-xs font-medium text-foreground wrap-anywhere">{output.name}</span>
              </div>
              <p className={cn(
                "m-0 max-h-40 overflow-y-auto overflow-x-hidden text-xs text-foreground/90 whitespace-pre-wrap wrap-anywhere [scrollbar-gutter:stable]",
                output.kind === "STRING" && "font-mono",
              )}>{output.preview || "（空）"}</p>
            </li>
          ))}
        </ul>
      )}
    </article>
  );
}

function RunSnapshots({ active, portalContainer, onInsertToComposer }: HistoryTabProps) {
  const [sessionId, setSessionId] = useState("");
  const [sessionNames, setSessionNames] = useState(() => new Map<string, string>());
  const [sessionsError, setSessionsError] = useState("");
  const [items, setItems] = useState<RunSnapshotItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [revision, setRevision] = useState(0);

  useEffect(() => {
    if (!active) return;
    let ignore = false;
    setSessionsError("");
    void xcnApi.listSessions()
      .then(({ items }) => {
        if (ignore) return;
        setSessionNames((current) => {
          const next = new Map(current);
          for (const session of items) next.set(session.id, session.title || next.get(session.id) || "");
          return next;
        });
      })
      .catch((error: unknown) => {
        if (!ignore) setSessionsError(error instanceof Error ? error.message : String(error));
      });
    return () => { ignore = true; };
  }, [active, revision]);

  useEffect(() => {
    if (!active) return;
    let ignore = false;
    setLoading(true);
    setError("");
    const params = sessionId ? { session_id: sessionId, limit: 50 } : { limit: 50 };
    void xcnApi.listRunSnapshots(params)
      .then(({ items }) => {
        if (ignore) return;
        setItems(items);
        setSessionNames((current) => {
          const next = new Map(current);
          for (const item of items) next.set(item.session_id, next.get(item.session_id) || snapshotTitle(item));
          return next;
        });
      })
      .catch((error: unknown) => {
        if (!ignore) setError(error instanceof Error ? error.message : String(error));
      })
      .finally(() => {
        if (!ignore) setLoading(false);
      });
    return () => { ignore = true; };
  }, [active, sessionId, revision]);

  const sessions = useMemo(() => Array.from(sessionNames).sort(([leftId, left], [rightId, right]) =>
    (left || leftId).localeCompare(right || rightId, "zh-CN"),
  ), [sessionNames]);

  return (
    <div className="grid min-w-0 gap-3">
      <div className="flex min-w-0 flex-wrap items-center gap-2">
        <Select value={sessionId ? `session:${sessionId}` : "all"} onValueChange={(value) => {
          setItems([]);
          setLoading(true);
          setSessionId(value === "all" ? "" : value.slice("session:".length));
        }}>
          <SelectTrigger aria-label="按会话筛选重放快照" className="min-w-0 flex-1 sm:w-72 sm:flex-none">
            <SelectValue />
          </SelectTrigger>
          <SelectContent container={portalContainer}>
            <SelectGroup>
              <SelectItem value="all">全部会话</SelectItem>
              {sessions.map(([id, title]) => (
                <SelectItem key={id} value={`session:${id}`}>
                  <span className="block max-w-64 truncate" title={title ? `${title} · ${id}` : id}>{title ? `${title} · ${id}` : id}</span>
                </SelectItem>
              ))}
            </SelectGroup>
          </SelectContent>
        </Select>
        <Button size="sm" onClick={() => setRevision((current) => current + 1)} disabled={loading}>
          <RefreshCw aria-hidden="true" className="size-3.5" /> 刷新
        </Button>
      </div>
      {sessionsError && <p role="status" className="text-xs text-muted-foreground">会话列表加载失败，仍可筛选已加载的快照会话。</p>}
      {error && <p role="alert" className="text-xs text-destructive">{error}</p>}
      <div aria-busy={loading} className="grid min-w-0 gap-2">
        {items.length === 0 && !error && (
          <p role="status" className="rounded-lg border border-border bg-card p-4 text-sm text-muted-foreground">
            {loading ? "正在读取重放快照…" : "暂无重放快照。"}
          </p>
        )}
        {items.map((item) => <SnapshotCard key={item.id} item={item} onInsert={onInsertToComposer} />)}
      </div>
    </div>
  );
}
