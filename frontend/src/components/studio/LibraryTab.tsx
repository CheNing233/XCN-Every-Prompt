import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { Copy, Download, FileUp, Pencil, Save, Star, Trash2, Upload } from "lucide-react";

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
import { Textarea } from "@/components/ui/textarea";
import { showToast, xcnApi, type PromptLibraryItem } from "@/lib/api";
import { buildPresetToken } from "@/lib/jinja-tokens";
import { cn } from "@/lib/utils";

export interface LibraryTabProps {
  active: boolean;
  portalContainer?: HTMLElement | null;
  onInsertToComposer: (text: string, mode?: "append" | "replace") => void;
  onImportComplete?: () => void;
}

const PROMPT_KINDS = [
  ["full", "完整"],
  ["prefix", "前缀/样式"],
  ["artist", "画师串"],
  ["negative", "负面词"],
  ["snippet", "片段"],
] as const;

const EMPTY_FORM = { title: "", kind: "full", folder: "Default", tags: "", notes: "", content: "" };
const FIELD_CLASS = "grid min-w-0 gap-1.5 text-xs text-muted-foreground";
const TIME_FORMAT = new Intl.DateTimeFormat("sv-SE", { dateStyle: "short", timeStyle: "short" });

type LibraryDialog =
  | { type: "delete"; item: PromptLibraryItem }
  | {
      type: "workflow";
      filename: string;
      sourceName: string;
      workflow: Record<string, unknown>;
      items: Partial<PromptLibraryItem>[];
    };

function kindLabel(kind: string) {
  return PROMPT_KINDS.find(([value]) => value === kind)?.[1] ?? kind;
}

async function readJsonObject(file: File): Promise<Record<string, unknown>> {
  const data: unknown = JSON.parse(await file.text());
  if (!data || typeof data !== "object" || Array.isArray(data)) {
    throw new Error("请选择包含 JSON 对象的文件");
  }
  return data as Record<string, unknown>;
}

export function LibraryTab({ active, portalContainer, onInsertToComposer, onImportComplete }: LibraryTabProps) {
  const [form, setForm] = useState(EMPTY_FORM);
  const [editingId, setEditingId] = useState<number | null>(null);
  const [kind, setKind] = useState("");
  const [favorite, setFavorite] = useState(false);
  const [query, setQuery] = useState("");
  const [search, setSearch] = useState("");
  const [revision, setRevision] = useState(0);
  const [items, setItems] = useState<PromptLibraryItem[]>([]);
  const [promptsDir, setPromptsDir] = useState("resources/prompts/");
  const [loading, setLoading] = useState(true);
  const [listError, setListError] = useState("");
  const [actionError, setActionError] = useState("");
  const [pending, setPending] = useState<string | null>(null);
  const [dialog, setDialog] = useState<LibraryDialog | null>(null);
  const formRef = useRef<HTMLFormElement>(null);
  const titleRef = useRef<HTMLInputElement>(null);
  const workflowInput = useRef<HTMLInputElement>(null);
  const backupInput = useRef<HTMLInputElement>(null);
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
    void xcnApi.listLibrary({ q: search, kind, favorite, limit: 300 })
      .then(({ items, prompts_dir }) => {
        if (!ignore) {
          setItems(items ?? []);
          if (prompts_dir) setPromptsDir(prompts_dir);
        }
      })
      .catch((error: unknown) => {
        if (!ignore) setListError(error instanceof Error ? error.message : String(error));
      })
      .finally(() => {
        if (!ignore) setLoading(false);
      });
    return () => { ignore = true; };
  }, [active, search, kind, favorite, revision]);

  function reloadList() {
    setRevision((current) => current + 1);
  }

  async function runAction(action: string, perform: () => Promise<void>) {
    if (pending) return;
    setPending(action);
    setActionError("");
    try {
      await perform();
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      setActionError(message);
      showToast(message, true);
    } finally {
      setPending(null);
    }
  }

  function resetForm() {
    setEditingId(null);
    setForm(EMPTY_FORM);
    setActionError("");
  }

  function editPrompt(item: PromptLibraryItem) {
    setEditingId(item.id);
    setActionError("");
    setForm({
      title: item.title,
      kind: item.kind || "full",
      folder: item.folder,
      tags: (item.tags ?? []).join(", "),
      notes: item.notes ?? "",
      content: item.content,
    });
    formRef.current?.scrollIntoView({ block: "start" });
    titleRef.current?.focus({ preventScroll: true });
  }

  function savePrompt(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void runAction("save", async () => {
      const content = form.content.trim();
      if (!content) throw new Error("请输入提示词内容");
      const payload = {
        title: form.title.trim() || content.slice(0, 32),
        kind: form.kind,
        folder: form.folder.trim() || "Default",
        tags: form.tags.split(/[,，]/).map((tag) => tag.trim()).filter(Boolean),
        notes: form.notes.trim(),
        content,
      };
      if (editingId === null) {
        await xcnApi.createPrompt(payload);
        showToast("已保存到提示词库");
      } else {
        await xcnApi.updatePrompt(editingId, payload);
        showToast("已更新条目");
      }
      resetForm();
      reloadList();
    });
  }

  function previewWorkflow(file: File) {
    void runAction("preview", async () => {
      const workflow = await readJsonObject(file);
      const sourceName = file.name.replace(/\.json$/i, "");
      const { items } = await xcnApi.importWorkflow(workflow, sourceName, false);
      if (!items?.length) throw new Error("该工作流中未检测到文本提示词节点");
      setDialog({ type: "workflow", filename: file.name, sourceName, workflow, items });
    });
  }

  function importBackup(file: File) {
    void runAction("import", async () => {
      const backup = await readJsonObject(file);
      const result = await xcnApi.importLibrary(backup);
      showToast("导入完成，新增 " + result.imported_prompts + " 条提示词、" + result.imported_rules + " 套规则");
      reloadList();
      onImportComplete?.();
    });
  }

  function exportBackup() {
    void runAction("export", async () => {
      const { data } = await xcnApi.exportLibrary();
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "xcn_every_prompt_backup.json";
      link.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
  }

  function confirmDialog() {
    if (!dialog) return;
    void runAction("confirm", async () => {
      if (dialog.type === "workflow") {
        const result = await xcnApi.importWorkflow(dialog.workflow, dialog.sourceName, true);
        showToast("导入完成，新增 " + (result.imported_prompts ?? 0) + " 条，跳过 " + (result.skipped_prompts ?? 0) + " 条重复记录");
      } else {
        await xcnApi.deletePrompt(dialog.item.id);
        if (editingId === dialog.item.id) resetForm();
        showToast("已删除条目");
      }
      setDialog(null);
      reloadList();
      onImportComplete?.();
    });
  }

  async function copyPrompt(content: string) {
    setActionError("");
    try {
      if (!navigator.clipboard) throw new Error("当前浏览器无法访问剪贴板");
      await navigator.clipboard?.writeText(content);
      showToast("已复制");
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      setActionError(message);
      showToast(message, true);
    }
  }

  const busy = pending !== null;
  const deleting = dialog?.type === "delete";

  return (
    <div className="flex min-w-0 flex-col gap-4 text-foreground">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-border bg-card px-3 py-2 text-xs text-muted-foreground">
        <p className="m-0 min-w-0">
          本地提示词目录 <code className="break-all font-mono text-foreground">{promptsDir}</code>
        </p>
        <span>按文件夹自动同步为 <code>.md</code> 预设文件（SQLite FTS5 提供全文检索）</span>
      </div>
      <form ref={formRef} onSubmit={savePrompt} className="grid gap-4 rounded-xl border border-border bg-card p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-sm font-semibold">{editingId === null ? "新建提示词条目" : "编辑条目 #" + editingId}</h2>
          <div className="flex flex-wrap gap-2">
            <input
              ref={workflowInput}
              type="file"
              accept=".json,application/json"
              hidden
              onChange={(event) => {
                const file = event.currentTarget.files?.[0];
                event.currentTarget.value = "";
                if (file) previewWorkflow(file);
              }}
            />
            <input
              ref={backupInput}
              type="file"
              accept=".json,application/json"
              hidden
              onChange={(event) => {
                const file = event.currentTarget.files?.[0];
                event.currentTarget.value = "";
                if (file) importBackup(file);
              }}
            />
            <Button size="sm" disabled={busy} onClick={(event) => {
              dialogTrigger.current = event.currentTarget;
              workflowInput.current?.click();
            }}>
              <FileUp aria-hidden="true" className="size-3.5" /> 导入工作流
            </Button>
            <Button size="sm" disabled={busy} onClick={() => backupInput.current?.click()}>
              <Upload aria-hidden="true" className="size-3.5" /> 导入备份
            </Button>
            <Button size="sm" disabled={busy} onClick={exportBackup}>
              <Download aria-hidden="true" className="size-3.5" /> 导出备份
            </Button>
          </div>
        </div>
        <fieldset disabled={pending === "save"} className="grid min-w-0 gap-3">
          <div className="grid gap-3 sm:grid-cols-3">
            <label className={FIELD_CLASS}>
              标题
              <Input ref={titleRef} value={form.title} onChange={(event) => setForm({ ...form, title: event.target.value })} />
            </label>
            <div className={FIELD_CLASS}>
              <label htmlFor={kindId}>分类</label>
              <Select value={form.kind} disabled={pending === "save"} onValueChange={(value) => setForm({ ...form, kind: value })}>
                <SelectTrigger id={kindId}><SelectValue /></SelectTrigger>
                <SelectContent container={portalContainer}>
                  <SelectGroup>
                    {PROMPT_KINDS.map(([value, label]) => <SelectItem key={value} value={value}>{label}</SelectItem>)}
                    {form.kind && !PROMPT_KINDS.some(([value]) => value === form.kind) && (
                      <SelectItem value={form.kind}>{form.kind}</SelectItem>
                    )}
                  </SelectGroup>
                </SelectContent>
              </Select>
            </div>
            <label className={FIELD_CLASS}>
              文件夹
              <Input value={form.folder} onChange={(event) => setForm({ ...form, folder: event.target.value })} />
            </label>
          </div>
          <div className="grid gap-3 sm:grid-cols-2">
            <label className={FIELD_CLASS}>
              关键词（逗号分隔）
              <Input value={form.tags} onChange={(event) => setForm({ ...form, tags: event.target.value })} />
            </label>
            <label className={FIELD_CLASS}>
              备注说明
              <Input value={form.notes} onChange={(event) => setForm({ ...form, notes: event.target.value })} />
            </label>
          </div>
          <label className={FIELD_CLASS}>
            提示词内容
            <Textarea
              className="min-h-28 resize-y font-mono"
              required
              value={form.content}
              onChange={(event) => setForm({ ...form, content: event.target.value })}
            />
          </label>
        </fieldset>
        {actionError && !dialog && <p role="alert" className="text-xs text-destructive">{actionError}</p>}
        <div className="flex justify-end gap-2">
          <Button size="sm" disabled={busy} onClick={resetForm}>重置</Button>
          <Button size="sm" variant="default" type="submit" disabled={busy}>
            <Save aria-hidden="true" className="size-3.5" /> {pending === "save" ? "正在保存…" : "保存条目"}
          </Button>
        </div>
      </form>

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <div role="group" aria-label="筛选提示词分类" className="inline-flex flex-wrap items-center gap-0.5 rounded-lg bg-muted p-0.5">
            {[["", "全部"], ...PROMPT_KINDS].map(([value, label]) => (
              <button
                key={value}
                type="button"
                aria-pressed={kind === value}
                onClick={() => setKind(value)}
                className={cn(
                  "rounded-md px-2.5 py-1 text-xs font-medium transition-colors duration-150",
                  kind === value
                    ? "bg-background text-foreground shadow-xs ring-1 ring-border"
                    : "text-muted-foreground hover:text-foreground",
                )}
              >
                {label}
              </button>
            ))}
          </div>
          <Button size="sm" variant={favorite ? "secondary" : "outline"}
            aria-pressed={favorite} onClick={() => setFavorite((current) => !current)}>
            <Star aria-hidden="true" className={cn("size-3.5", favorite ? "fill-warning text-warning" : "text-muted-foreground")} />
            仅看收藏
          </Button>
        </div>
        <Input type="search" className="sm:max-w-xs" aria-label="搜索提示词库" placeholder="搜索标题、提示词、备注或标签…"
          value={query} onChange={(event) => setQuery(event.target.value)} />
      </div>

      <div className="flex flex-col gap-2" aria-busy={loading}>
        {listError && <p role="alert" className="text-xs text-destructive">{listError}</p>}
        {items.length === 0 && !listError && (
          <p role="status" className="rounded-lg border border-border bg-card p-4 text-sm text-muted-foreground">
            {loading ? "正在加载提示词…" : "暂无匹配条目。可新建提示词或导入工作流。"}
          </p>
        )}
        {items.map((item, idx) => (
          <article key={item.id} className={cn("grid gap-2.5 rounded-lg border border-border bg-card p-3", idx >= 12 && "xcn-list-deferred")}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex min-w-0 flex-wrap items-center gap-2">
                <Badge>{kindLabel(item.kind)}</Badge>
                <h3 className="min-w-0 text-sm font-medium break-words">{item.title || "未命名条目"}</h3>
                <span className="text-xs text-muted-foreground">[{item.folder}]</span>
              </div>
              <div className="flex flex-wrap gap-1.5">
                <Button size="sm" variant={item.favorite ? "secondary" : "ghost"} aria-pressed={item.favorite} disabled={busy}
                  onClick={() => void runAction("favorite", async () => {
                    await xcnApi.updatePrompt(item.id, { favorite: !item.favorite });
                    reloadList();
                  })}>
                  <Star aria-hidden="true" className={cn("size-3.5", item.favorite && "fill-warning text-warning")} />
                  {item.favorite ? "已收藏" : "收藏"}
                </Button>
                <Button size="sm" variant="ghost" disabled={busy} onClick={() => editPrompt(item)}>
                  <Pencil aria-hidden="true" className="size-3.5" /> 编辑
                </Button>
                <Button size="sm" variant="destructive" disabled={busy} onClick={(event) => {
                  dialogTrigger.current = event.currentTarget;
                  setActionError("");
                  setDialog({ type: "delete", item });
                }}>
                  <Trash2 aria-hidden="true" className="size-3.5" /> 删除
                </Button>
              </div>
            </div>
            <p className="max-h-40 overflow-auto rounded-md border border-border/70 bg-background p-2.5 font-mono text-xs break-words whitespace-pre-wrap">
              {item.content}
            </p>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="min-w-0 text-xs break-words text-muted-foreground">
                {item.notes && item.notes + " · "}使用 {item.use_count ?? 0} 次
                {item.updated_at ? " · " + TIME_FORMAT.format(item.updated_at * 1000) : ""}
              </p>
              <div className="flex flex-wrap gap-1.5">
                <Button size="sm" variant="outline" onClick={() => onInsertToComposer(item.content, "replace")}>填入</Button>
                <Button size="sm" variant="outline" onClick={() => onInsertToComposer(item.content, "append")}>追加</Button>
                <Button size="sm" variant="outline" title="插入动态引用，修改预设后自动同步" onClick={() => onInsertToComposer(buildPresetToken(item.title || item.id, !item.title), "append")}>
                  插入引用
                </Button>
                <Button size="sm" variant="ghost" onClick={() => void copyPrompt(item.content)}>
                  <Copy aria-hidden="true" className="size-3.5" /> 复制
                </Button>
              </div>
            </div>
          </article>
        ))}
      </div>

      <Dialog open={active && dialog !== null} onOpenChange={(open) => {
        if (!open && !busy) {
          setDialog(null);
          setActionError("");
        }
      }}>
        <DialogContent container={portalContainer} hideClose className="w-[calc(100%_-_2rem)]" onCloseAutoFocus={(event) => {
          event.preventDefault();
          dialogTrigger.current?.focus();
        }}>
          <DialogHeader>
            <DialogTitle>{deleting ? "删除提示词条目" : "导入工作流提示词"}</DialogTitle>
            <DialogDescription>
              {dialog?.type === "delete"
                ? "确认删除「" + (dialog.item.title || "未命名条目") + "」？"
                : dialog?.type === "workflow"
                  ? "从 " + dialog.filename + " 中识别到 " + dialog.items.length + " 条提示词。"
                  : null}
            </DialogDescription>
          </DialogHeader>
          {dialog?.type === "workflow" && (
            <ul className="grid max-h-64 gap-2 overflow-auto rounded-lg border border-border bg-secondary p-2">
              {dialog.items.map((item, idx) => (
                <li key={idx} className={cn("grid gap-1 rounded-md bg-card p-2", idx >= 12 && "xcn-list-deferred")}>
                  <div className="flex items-center gap-2">
                    <Badge>{kindLabel(item.kind || "full")}</Badge>
                    <span className="text-xs font-medium break-words">{item.title}</span>
                  </div>
                  <p className="line-clamp-2 font-mono text-xs break-words text-muted-foreground">{item.content}</p>
                </li>
              ))}
            </ul>
          )}
          {actionError && <p role="alert" className="text-xs text-destructive">{actionError}</p>}
          <DialogFooter>
            <Button disabled={busy} onClick={() => { setDialog(null); setActionError(""); }}>取消</Button>
            <Button variant={deleting ? "destructive" : "default"} disabled={busy} onClick={confirmDialog}>
              {busy ? "正在处理…" : deleting ? "确认删除" : "确认导入"}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  );
}
