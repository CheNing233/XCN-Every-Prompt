import { useCallback, useDeferredValue, useEffect, useId, useMemo, useRef, useState, type FormEvent } from "react";
import { Copy, Dices, Plus, RefreshCw } from "lucide-react";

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
import { Textarea } from "@/components/ui/textarea";
import { showToast, xcnApi, type WildcardContentResponse, type WildcardItem, type XcnConfig } from "@/lib/api";
import { buildWildcardToken } from "@/lib/jinja-tokens";
import { cn } from "@/lib/utils";

import { notifyConfigSaved } from "./SkillsSubTab";

export interface WildcardsSubTabProps {
  active: boolean;
  portalContainer?: HTMLElement | null;
  config?: XcnConfig | null;
  onConfigSaved?: () => Promise<void> | void;
  onInsertToComposer: (text: string) => void;
}

type AssetDirectoryKey = "extra_wildcard_dirs" | "extra_tag_csv_dirs";

export function useAssetDirectories(active: boolean, config: XcnConfig | null | undefined, key: AssetDirectoryKey) {
  const configured = config?.paths?.[key]?.join("\n");
  const [stored, setStored] = useState<{ baseline?: string; text: string }>();
  const [draft, setDraft] = useState<string>();
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const hasStored = stored !== undefined;

  useEffect(() => {
    if (!active || configured !== undefined || hasStored) return;
    let ignore = false;
    setError("");
    void xcnApi.getConfig()
      .then(({ config: loaded }) => {
        if (!ignore) setStored({ text: (loaded.paths?.[key] ?? []).join("\n") });
      })
      .catch((error: unknown) => {
        if (!ignore) setError(error instanceof Error ? error.message : String(error));
      });
    return () => { ignore = true; };
  }, [active, configured, hasStored, key, attempt]);

  const value = draft ?? (stored?.baseline === configured ? stored?.text : undefined) ?? configured;

  async function save() {
    if (value === undefined) return;
    const directories = Array.from(new Set(value.split(/[;；\r\n]+/).map((dir) => dir.trim()).filter(Boolean)));
    const { config: saved } = await xcnApi.saveConfig({ paths: { [key]: directories } });
    setStored({ baseline: configured, text: (saved?.paths?.[key] ?? directories).join("\n") });
    setDraft(undefined);
  }

  return { value, setDraft, error, save, retry: () => setAttempt((current) => current + 1) };
}

const FILTERS = [["all", "全部"], ["local", "本地可写"], ["external", "外部只读"]] as const;
type SourceFilter = (typeof FILTERS)[number][0];
type WildcardAction = "directories" | "scan" | "save" | "clone" | "delete";
type WildcardDetail = { name: string; item?: WildcardContentResponse; error?: string };
const FIELD_CLASS = "grid min-w-0 gap-1.5 text-xs text-muted-foreground";
const SCROLL_CLASS = "overflow-y-auto overflow-x-hidden [scrollbar-gutter:stable]";

function wildcardToken(item: WildcardItem) {
  return item.token || `__${item.name}__`;
}

function SourceBadge({ writable }: { writable?: boolean }) {
  return <Badge variant={writable ? "success" : "secondary"}>{writable ? "本地可写" : "外部只读"}</Badge>;
}

function wildcardMatches(item: WildcardItem, search: string) {
  return item.name.toLowerCase().includes(search) || wildcardToken(item).toLowerCase().includes(search);
}

export function WildcardsSubTab({ active, portalContainer, config, onConfigSaved, onInsertToComposer }: WildcardsSubTabProps) {
  const directories = useAssetDirectories(active, config, "extra_wildcard_dirs");
  const [catalog, setCatalog] = useState<{ items: WildcardItem[]; localDir?: string; loading: boolean; error: string }>({
    items: [], loading: true, error: "",
  });
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<SourceFilter>("all");
  const [selection, setSelection] = useState<string | null>(null);
  const [detail, setDetail] = useState<WildcardDetail | null>(null);
  const [detailRevision, setDetailRevision] = useState(0);
  const [newName, setNewName] = useState("");
  const [draftContent, setDraftContent] = useState<string>();
  const [pending, setPending] = useState<WildcardAction | null>(null);
  const [actionError, setActionError] = useState("");
  const [deleteTarget, setDeleteTarget] = useState<string | null>(null);
  const [rollingToken, setRollingToken] = useState<string | null>(null);
  const [roll, setRoll] = useState<{ token: string; value?: string; error?: string } | null>(null);
  const [showAll, setShowAll] = useState(false);
  const catalogRequest = useRef(0);
  const editorRef = useRef<HTMLElement>(null);
  const newButtonRef = useRef<HTMLButtonElement>(null);
  const deleteButtonRef = useRef<HTMLButtonElement>(null);
  const editorId = useId();

  const loadCatalog = useCallback(async (refresh = false) => {
    const request = ++catalogRequest.current;
    setCatalog((current) => ({ ...current, loading: true, error: "" }));
    try {
      const result = await xcnApi.listWildcards({ limit: 2000, refresh });
      const writableDir = "writable_dir" in result && typeof result.writable_dir === "string" ? result.writable_dir : undefined;
      if (request === catalogRequest.current) {
        setCatalog({ items: result.items, localDir: result.local_dir || writableDir, loading: false, error: "" });
      }
      return true;
    } catch (error) {
      if (request === catalogRequest.current) {
        const message = error instanceof Error ? error.message : String(error);
        setCatalog((current) => ({ ...current, loading: false, error: message }));
      }
      return false;
    }
  }, []);

  useEffect(() => {
    if (!active) return;
    void loadCatalog();
    return () => { ++catalogRequest.current; };
  }, [active, loadCatalog]);

  useEffect(() => {
    if (!active || !selection) return;
    let ignore = false;
    setDetail(null);
    void xcnApi.getWildcardContent(selection)
      .then((item) => {
        if (!ignore) setDetail({ name: selection, item });
      })
      .catch((error: unknown) => {
        if (!ignore) setDetail({ name: selection, error: error instanceof Error ? error.message : String(error) });
      });
    return () => { ignore = true; };
  }, [active, selection, detailRevision]);

  const search = useDeferredValue(query.trim().toLowerCase());
  const items = useMemo(() => catalog.items.filter((item) =>
    (filter === "all" || (filter === "local" ? item.writable === true : item.writable !== true)) && wildcardMatches(item, search),
  ), [catalog.items, filter, search]);
  const visibleItems = showAll ? items : items.slice(0, 150);
  const current = detail?.name === selection ? detail : null;
  const file = current?.item;
  const isNew = selection === "";
  const editable = isNew || (file?.editable === true && file.writable && !file.truncated);
  const busy = pending !== null;
  const localDir = catalog.localDir || "resources/wildcards/";

  function openEditor(name: string | null, reveal = false) {
    setSelection(name);
    setDetail(null);
    setDetailRevision((revision) => revision + 1);
    setNewName("");
    setDraftContent(undefined);
    setActionError("");
    if (reveal) editorRef.current?.scrollIntoView({ block: "nearest" });
  }

  async function runAction(action: WildcardAction, perform: () => Promise<void>) {
    if (busy) return;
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

  async function rescan() {
    const scanned = await loadCatalog(true);
    if (scanned) setDetailRevision((revision) => revision + 1);
    return scanned;
  }

  function saveDirectories(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (directories.value === undefined) return;
    void runAction("directories", async () => {
      await directories.save();
      const scanned = await rescan();
      await notifyConfigSaved(onConfigSaved ?? (() => {}));
      if (scanned) showToast("目录已保存，词表已重新扫描");
    });
  }

  async function openSavedItem(name: string) {
    openEditor(name);
    setFilter((previous) => previous === "external" ? "local" : previous);
    setQuery((previous) => wildcardMatches({ name }, previous.trim().toLowerCase()) ? previous : "");
    await loadCatalog();
  }

  function saveWildcard(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!editable) return;
    const name = isNew ? newName.trim() : file?.name;
    if (!name) return;
    void runAction("save", async () => {
      const saved = await xcnApi.saveLocalWildcard({ name, content: draftContent ?? file?.content ?? "", overwrite: !isNew });
      showToast("词表已保存");
      await openSavedItem(saved.item?.name ?? saved.name ?? name);
    });
  }

  function cloneWildcard(name: string) {
    void runAction("clone", async () => {
      const cloned = await xcnApi.cloneWildcardToLocal({ source_name: name });
      const localName = cloned.item?.name ?? cloned.name;
      if (!localName) throw new Error("未取得本地词表名称");
      showToast("已复制为本地词表");
      await openSavedItem(localName);
    });
  }

  function deleteWildcard() {
    if (!deleteTarget) return;
    void runAction("delete", async () => {
      const { deleted } = await xcnApi.deleteLocalWildcard(deleteTarget);
      setDeleteTarget(null);
      openEditor(null);
      showToast(deleted ? "本地词表已删除" : "本地词表已不存在");
      await loadCatalog();
    });
  }

  async function rollWildcard(token: string) {
    setRollingToken(token);
    try {
      const { result } = await xcnApi.rollWildcard(token);
      setRoll({ token, value: result });
    } catch (error) {
      setRoll({ token, error: error instanceof Error ? error.message : String(error) });
    } finally {
      setRollingToken(null);
    }
  }

  async function copyRoll(value: string) {
    try {
      if (!navigator.clipboard) throw new Error("当前浏览器无法访问剪贴板");
      await navigator.clipboard.writeText(value);
      showToast("已复制试抽结果");
    } catch (error) {
      showToast(error instanceof Error ? error.message : String(error), true);
    }
  }

  return (
    <div className="grid min-w-0 gap-3 text-foreground">
      <section className="grid min-w-0 gap-3 rounded-xl border border-border bg-card p-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="m-0 min-w-0 text-xs text-muted-foreground">
            本地可写目录 <code className="break-all text-foreground">{localDir}</code>
          </p>
          <div className="flex flex-wrap gap-2">
            <Button size="sm" disabled={busy || catalog.loading} onClick={() => void runAction("scan", async () => {
              if (await rescan()) showToast("词表已重新扫描");
            })}>
              <RefreshCw aria-hidden="true" className="size-3.5" /> {pending === "scan" ? "正在扫描…" : "重新扫描"}
            </Button>
            <Button ref={newButtonRef} size="sm" variant="default" disabled={busy} aria-controls={editorId}
              onClick={() => openEditor("", true)}>
              <Plus aria-hidden="true" className="size-3.5" /> 新建词表
            </Button>
          </div>
        </div>
        <details className="rounded-lg border border-border bg-secondary/40 px-3">
          <summary className="cursor-pointer rounded-md py-2 text-xs font-medium focus-visible:ring-2 focus-visible:ring-ring">
            来源目录
          </summary>
          <form onSubmit={saveDirectories} className="grid min-w-0 gap-2 pb-3">
            <label className={FIELD_CLASS}>
              额外 Wildcard 目录（分号或换行分隔）
              <Textarea className={SCROLL_CLASS} value={directories.value ?? ""} disabled={busy || directories.value === undefined}
                placeholder={directories.value === undefined ? "正在读取目录…" : "每行一个目录"}
                onChange={(event) => directories.setDraft(event.target.value)} />
            </label>
            {directories.error && <p role="alert" className="m-0 text-xs text-destructive">{directories.error}</p>}
            <div className="flex flex-wrap justify-end gap-2">
              {directories.error && <Button size="sm" onClick={directories.retry}>重试读取</Button>}
              <Button type="submit" size="sm" disabled={busy || directories.value === undefined}>
                {pending === "directories" ? "保存中…" : "保存并扫描"}
              </Button>
            </div>
          </form>
        </details>
        {actionError && !deleteTarget && <p role="alert" className="m-0 text-xs text-destructive">{actionError}</p>}
      </section>

      <div className="grid min-w-0 items-start gap-3 md:grid-cols-[minmax(0,1fr)_minmax(290px,42%)] lg:grid-cols-[minmax(0,1fr)_minmax(340px,42%)]">
        <div className="grid min-w-0 gap-3">
          <section className="grid min-w-0 gap-3 rounded-xl border border-border bg-card p-3">
            <Input type="search" aria-label="搜索随机词表" placeholder="搜索词表名称…"
              value={query} onChange={(event) => setQuery(event.target.value)} />
            <div role="group" aria-label="筛选词表来源" className="inline-flex w-fit flex-wrap items-center gap-0.5 rounded-lg bg-muted p-0.5">
              {FILTERS.map(([value, label]) => (
                <button
                  key={value}
                  type="button"
                  aria-pressed={filter === value}
                  onClick={() => setFilter(value)}
                  className={cn(
                    "rounded-md px-2.5 py-1 text-xs font-medium transition-colors duration-150",
                    filter === value
                      ? "bg-background text-foreground shadow-xs ring-1 ring-border"
                      : "text-muted-foreground hover:text-foreground",
                  )}
                >
                  {label}
                </button>
              ))}
            </div>
            {catalog.error && <p role="alert" className="m-0 text-xs text-destructive">{catalog.error}</p>}
            {items.length === 0 && !catalog.error && (
              <p role="status" className="m-0 py-2 text-xs text-muted-foreground">
                {catalog.loading ? "正在加载词表…" : "暂无匹配词表。"}
              </p>
            )}
            <ul role="list" aria-label="随机词表" aria-busy={catalog.loading}
              className={cn("m-0 flex max-h-96 list-none flex-col gap-1.5 p-0", SCROLL_CLASS)}>
              {visibleItems.map((item) => {
                const token = wildcardToken(item);
                const selected = selection === item.name;
                return (
                  <li key={item.name} className={cn(
                    "flex shrink-0 flex-wrap items-center gap-1.5 rounded-lg border border-border bg-background/60 p-1.5 transition-colors hover:bg-accent/60",
                    selected && "border-input bg-accent",
                  )}>
                    <Button variant="ghost" className="h-auto min-h-8 min-w-0 flex-1 flex-wrap justify-start text-left hover:bg-transparent"
                      aria-pressed={selected} aria-controls={editorId} disabled={busy}
                      onClick={() => { if (!selected) openEditor(item.name, true); }}>
                      <span className="min-w-0 font-mono whitespace-normal break-all text-foreground">{token}</span>
                      <SourceBadge writable={item.writable} />
                      {item.size_kb !== undefined && (
                        <span className="text-[11px] text-muted-foreground tabular-nums">{item.size_kb.toLocaleString()} KB</span>
                      )}
                    </Button>
                    <div className="flex shrink-0 flex-wrap items-center gap-1.5">
                      <Button size="sm" variant="outline" disabled={rollingToken !== null} onClick={() => void rollWildcard(token)}>
                        <Dices aria-hidden="true" className="size-3.5 text-muted-foreground" /> {rollingToken === token ? "试抽中…" : "试抽"}
                      </Button>
                      <Button size="sm" variant="outline" onClick={() => onInsertToComposer(buildWildcardToken(item.name))}>插入</Button>
                    </div>
                  </li>
                );
              })}
            </ul>
            {items.length > visibleItems.length && (
              <div className="flex items-center justify-between gap-2 pt-1 text-xs text-muted-foreground">
                <span className="tabular-nums">已显示前 {visibleItems.length} 条，共 {items.length} 条（可输入关键词精确筛选）</span>
                <Button size="xs" variant="ghost" onClick={() => setShowAll(true)}>展开全部</Button>
              </div>
            )}
          </section>

          <section className="grid min-w-0 gap-2 rounded-xl border border-border bg-card p-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="m-0 text-sm font-semibold">试抽预览</h3>
              {roll?.value && !roll.error && (
                <div className="flex flex-wrap gap-1.5">
                  <Button size="sm" variant="ghost" onClick={() => void copyRoll(roll.value ?? "")}>
                    <Copy aria-hidden="true" className="size-3.5" /> 复制结果
                  </Button>
                  <Button size="sm" onClick={() => onInsertToComposer(roll.value ?? "")}>插入结果</Button>
                </div>
              )}
            </div>
            <div aria-live="polite" className="grid min-w-0 gap-1.5 rounded-lg border border-border bg-background p-2.5">
              {roll && <code className="text-[11px] break-all text-primary/90">{roll.token}</code>}
              <p className={cn("m-0 font-mono text-xs whitespace-pre-wrap wrap-anywhere", roll?.error ? "text-destructive" : roll ? "text-foreground" : "text-muted-foreground")}>
                {roll?.error ?? (roll ? roll.value || "（空）" : "点击词表的「试抽」查看抽样结果。")}
              </p>
            </div>
          </section>
        </div>

        <section id={editorId} ref={editorRef} className="grid min-w-0 gap-3 rounded-xl border border-border bg-card p-3">
          <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
            <h3 className={cn("m-0 min-w-0 text-sm font-semibold break-all", file && "font-mono")}>
              {isNew ? "新建本地词表" : file ? wildcardToken(file) : "词表详情"}
            </h3>
            {file && <SourceBadge writable={file.writable} />}
          </div>
          {selection === null && <p className="m-0 text-xs text-muted-foreground">选择词表查看详情，或新建本地词表。</p>}
          {selection && !current && <p role="status" className="m-0 text-xs text-muted-foreground">正在读取词表…</p>}
          {current?.error && (
            <div className="grid gap-2">
              <p role="alert" className="m-0 text-xs text-destructive">{current.error}</p>
              <Button size="sm" className="w-fit" onClick={() => setDetailRevision((revision) => revision + 1)}>重试读取</Button>
            </div>
          )}
          {file && (
            <dl className="m-0 grid min-w-0 grid-cols-2 gap-1.5 rounded-lg border border-border bg-background p-2.5 text-xs text-muted-foreground">
              <div className="flex flex-wrap gap-1.5 tabular-nums">
                <dt>行数</dt><dd className="m-0 text-foreground">{file.line_count.toLocaleString()}</dd>
              </div>
              <div className="flex flex-wrap gap-1.5 tabular-nums">
                <dt>大小</dt><dd className="m-0 text-foreground">{file.size_kb.toLocaleString()} KB</dd>
              </div>
              <div className="col-span-2 grid min-w-0 gap-0.5">
                <dt>来源目录</dt><dd className="m-0 break-all text-foreground">{file.source_dir}</dd>
              </div>
              <div className="col-span-2 grid min-w-0 gap-0.5">
                <dt>文件路径</dt><dd className="m-0 break-all text-foreground">{file.path}</dd>
              </div>
            </dl>
          )}
          {editable ? (
            <form onSubmit={saveWildcard} className="grid min-w-0 gap-3">
              {isNew && (
                <label className={FIELD_CLASS}>
                  词表名称
                  <Input required disabled={busy} placeholder="custom/hair" value={newName}
                    onChange={(event) => setNewName(event.target.value)} />
                </label>
              )}
              <label className={FIELD_CLASS}>
                词表内容（每行一条）
                <Textarea className={cn("min-h-48 resize-y font-mono", SCROLL_CLASS)} disabled={busy}
                  value={draftContent ?? file?.content ?? ""} onChange={(event) => setDraftContent(event.target.value)} />
              </label>
              <div className="flex flex-wrap justify-end gap-2">
                {file && (
                  <Button ref={deleteButtonRef} size="sm" variant="destructive" disabled={busy} onClick={() => {
                    setActionError("");
                    setDeleteTarget(file.name);
                  }}>删除词表</Button>
                )}
                <Button type="submit" variant="default" size="sm" disabled={busy || (isNew && newName.trim() === "")}>
                  {pending === "save" ? "保存中…" : "保存词表"}
                </Button>
              </div>
            </form>
          ) : file && (
            <div className="grid min-w-0 gap-2">
              {file.truncated && (
                <p className="m-0 rounded-md border border-border bg-[color-mix(in_oklch,var(--card)_90%,var(--warning))] px-2.5 py-2 text-xs font-medium text-foreground">
                  文件超过 1 MB，为避免卡顿仅展示前 40 行预览。
                </p>
              )}
              <label className={FIELD_CLASS}>
                {file.truncated ? "前 40 行预览" : "词表内容预览"}
                <Textarea readOnly className={cn("min-h-48 resize-y font-mono", SCROLL_CLASS)}
                  value={file.truncated ? file.preview.split(/\r?\n/, 40).join("\n") : file.content} />
              </label>
              {!file.writable && !file.truncated && (
                <Button size="sm" variant="default" className="justify-self-end" disabled={busy}
                  onClick={() => cloneWildcard(file.name)}>
                  {pending === "clone" ? "复制中…" : "复制为可编辑"}
                </Button>
              )}
            </div>
          )}
        </section>
      </div>

      <Dialog open={active && deleteTarget !== null} onOpenChange={(open) => {
        if (!open && !busy) {
          setDeleteTarget(null);
          setActionError("");
        }
      }}>
        <DialogContent container={portalContainer} hideClose className="w-[calc(100%_-_2rem)]" onCloseAutoFocus={(event) => {
          event.preventDefault();
          (deleteButtonRef.current ?? newButtonRef.current)?.focus();
        }}>
          <DialogHeader>
            <DialogTitle className="m-0">删除词表</DialogTitle>
            <DialogDescription className="m-0 wrap-anywhere">确认删除词表「{deleteTarget}」？</DialogDescription>
          </DialogHeader>
          {actionError && <p role="alert" className="m-0 text-xs text-destructive">{actionError}</p>}
          <DialogFooter>
            <Button disabled={busy} onClick={() => { setDeleteTarget(null); setActionError(""); }}>取消</Button>
            <Button variant="destructive" disabled={busy} onClick={deleteWildcard}>
              {pending === "delete" ? "正在删除…" : "确认删除"}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  );
}
