import { useDeferredValue, useEffect, useId, useMemo, useRef, useState, type FormEvent } from "react";
import { BookOpen, Download, ExternalLink, Plus, RefreshCw } from "lucide-react";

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
import { Textarea } from "@/components/ui/textarea";
import {
  buildDanbooruWikiUrl,
  showToast,
  xcnApi,
  type CustomTagItem,
  type TagSearchItem,
  type TagSyncResponse,
  type UpstreamTagRepoStatus,
  type XcnConfig,
} from "@/lib/api";
import { buildTagToken } from "@/lib/jinja-tokens";
import { cn } from "@/lib/utils";

import { notifyConfigSaved } from "./SkillsSubTab";
import { useAssetDirectories } from "./WildcardsSubTab";

export interface TagsTabProps {
  active: boolean;
  portalContainer?: HTMLElement | null;
  onInsertTag: (tagExpr: string) => void;
  config?: XcnConfig | null;
  onConfigSaved?: () => Promise<void> | void;
}

const CATEGORIES = [
  ["all", "全部"],
  ["general", "通用"],
  ["artist", "画师"],
  ["character", "角色"],
  ["copyright", "作品"],
  ["meta", "Meta"],
] as const;

const CATEGORY_DOTS: Record<number, { label: string; dot: string }> = {
  0: { label: "通用", dot: "bg-muted-foreground" },
  1: { label: "画师", dot: "bg-warning" },
  3: { label: "作品", dot: "bg-info" },
  4: { label: "角色", dot: "bg-success" },
  5: { label: "Meta", dot: "bg-muted-foreground/60" },
};

const CATEGORY_BADGES: Record<number, { label: string; variant: BadgeProps["variant"] }> = {
  0: { label: "通用", variant: "secondary" },
  1: { label: "画师", variant: "warning" },
  3: { label: "作品", variant: "info" },
  4: { label: "角色", variant: "success" },
  5: { label: "Meta", variant: "outline" },
};

type TagAction = "sync" | "rebuild" | "directories" | "save" | "delete";
type CustomTagDraft = Pick<CustomTagItem, "name" | "category" | "zh" | "aliases"> & { postCount: string; editing: boolean };
const CUSTOM_CATEGORIES = [0, 1, 3, 4, 5];
const NEW_TAG: CustomTagDraft = { name: "", category: 0, zh: "", aliases: "", postCount: "1000", editing: false };
const FIELD_CLASS = "grid min-w-0 gap-1.5 text-xs text-muted-foreground";

export function TagsTab({ active, portalContainer, onInsertTag, config, onConfigSaved }: TagsTabProps) {
  const directories = useAssetDirectories(active, config, "extra_tag_csv_dirs");
  const [query, setQuery] = useState("");
  const [search, setSearch] = useState("");
  const [category, setCategory] = useState("all");
  const [insertExpression, setInsertExpression] = useState(true);
  const [stats, setStats] = useState<{
    total: number;
    translated: number;
    tagsDir?: string;
    customTagsFile?: string;
  } | null>(null);
  const [tags, setTags] = useState<TagSearchItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [revision, setRevision] = useState(0);
  const [statsError, setStatsError] = useState("");
  const [searchError, setSearchError] = useState("");
  const [actionError, setActionError] = useState("");
  const [pending, setPending] = useState<TagAction | null>(null);
  const [view, setView] = useState("search");
  const [customQuery, setCustomQuery] = useState("");
  const [customTags, setCustomTags] = useState<{ items: CustomTagItem[]; total: number }>();
  const [customLoading, setCustomLoading] = useState(true);
  const [customError, setCustomError] = useState("");
  const [draft, setDraft] = useState<CustomTagDraft | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<string | null>(null);
  const [wikiTag, setWikiTag] = useState<TagSearchItem | null>(null);
  const [repos, setRepos] = useState<UpstreamTagRepoStatus[]>([]);
  const [gitAvailable, setGitAvailable] = useState(true);
  const [syncFeedback, setSyncFeedback] = useState<TagSyncResponse | null>(null);
  const editorRef = useRef<HTMLElement>(null);
  const newButtonRef = useRef<HTMLButtonElement>(null);
  const deleteTrigger = useRef<HTMLButtonElement>(null);
  const categoryId = useId();

  useEffect(() => {
    const timer = window.setTimeout(() => setSearch(query.trim()), 120);
    return () => window.clearTimeout(timer);
  }, [query]);

  useEffect(() => {
    if (!active) return;
    let ignore = false;
    setStatsError("");
    void xcnApi.status()
      .then(({ tags }) => {
        if (!ignore) {
          setStats({
            total: Number(tags?.total_tags ?? 0),
            translated: Number(tags?.translated_tags ?? 0),
            tagsDir: typeof tags?.tags_dir === "string" ? tags.tags_dir : undefined,
            customTagsFile: typeof tags?.custom_tags_file === "string" ? tags.custom_tags_file : undefined,
          });
        }
      })
      .catch((error: unknown) => {
        if (!ignore) setStatsError(error instanceof Error ? error.message : String(error));
      });
    return () => { ignore = true; };
  }, [active, revision]);

  useEffect(() => {
    if (!active) return;
    let ignore = false;
    setLoading(true);
    setSearchError("");
    void xcnApi.searchTags({ q: search, category, limit: 80 })
      .then(({ items }) => {
        if (!ignore) setTags(items ?? []);
      })
      .catch((error: unknown) => {
        if (!ignore) setSearchError(error instanceof Error ? error.message : String(error));
      })
      .finally(() => {
        if (!ignore) setLoading(false);
      });
    return () => { ignore = true; };
  }, [active, search, category, revision]);

  useEffect(() => {
    if (!active) return;
    let ignore = false;
    setCustomLoading(true);
    setCustomError("");
    void xcnApi.listCustomTags({ limit: 1000 })
      .then(({ items, total }) => {
        if (!ignore) setCustomTags({ items, total: total ?? items.length });
      })
      .catch((error: unknown) => {
        if (!ignore) setCustomError(error instanceof Error ? error.message : String(error));
      })
      .finally(() => {
        if (!ignore) setCustomLoading(false);
      });
    return () => { ignore = true; };
  }, [active, revision]);

  useEffect(() => {
    if (!active) return;
    let ignore = false;
    void xcnApi.getTagRepos()
      .then((res) => {
        if (!ignore) {
          setGitAvailable(res.git_available !== false);
          setRepos(res.repos ?? []);
        }
      })
      .catch(() => {});
    return () => { ignore = true; };
  }, [active, revision]);

  const customSearch = useDeferredValue(customQuery.trim().toLowerCase());
  const customResults = useMemo(() => (customTags?.items ?? []).filter((tag) =>
    tag.name.toLowerCase().includes(customSearch) ||
    (tag.name_spaced ?? tag.name.replace(/_/g, " ")).toLowerCase().includes(customSearch) ||
    tag.zh.toLowerCase().includes(customSearch) || tag.aliases.toLowerCase().includes(customSearch),
  ), [customTags, customSearch]);
  const busy = pending !== null;
  const syncing = pending === "sync";
  const rebuilding = pending === "rebuild" || pending === "directories";

  function reloadTags() {
    setRevision((current) => current + 1);
  }

  async function runAction(action: TagAction, perform: () => Promise<void>) {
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

  async function rebuildIndex() {
    const result = await xcnApi.rebuildTags();
    reloadTags();
    const count = typeof result.count === "number" ? "（" + result.count.toLocaleString() + " 条）" : "";
    showToast("词库索引已重建" + count);
  }

  async function syncUpstreamRepos() {
    setSyncFeedback(null);
    const res = await xcnApi.syncTags({ include_dbr: true });
    setSyncFeedback(res);
    if (res.repos) setRepos(res.repos);
    if (!res.ok) {
      const msg = res.rolled_back
        ? `上游词库更新失败，已自动回退：${res.error || "未知错误"}`
        : (res.error || "上游词库更新失败");
      showToast(msg, true);
      return;
    }
    reloadTags();
    const count = typeof res.index?.count === "number" ? `（${res.index.count.toLocaleString()} 条）` : "";
    showToast(res.updated ? `上游词库已更新并重建索引${count}` : `上游词库已是最新${count}`);
  }

  function saveDirectories(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (directories.value === undefined) return;
    void runAction("directories", async () => {
      await directories.save();
      try {
        await rebuildIndex();
      } finally {
        await notifyConfigSaved(onConfigSaved ?? (() => {}));
      }
    });
  }

  function editCustomTag(item?: CustomTagItem) {
    setActionError("");
    setDraft(item ? {
      name: item.name, category: item.category, zh: item.zh, aliases: item.aliases, postCount: String(item.post_count), editing: true,
    } : NEW_TAG);
    editorRef.current?.scrollIntoView({ block: "nearest" });
  }

  function saveCustomTag(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!draft) return;
    void runAction("save", async () => {
      const name = draft.name.trim().replace(/^@\s*/, "").toLowerCase().replace(/ /g, "_");
      const postCount = Number(draft.postCount);
      if (!name) throw new Error("请输入英文标签名");
      if (!draft.editing && customTags?.items.some((item) => item.name === name)) {
        throw new Error("该自定义标签已存在，可从列表打开编辑");
      }
      if (!Number.isSafeInteger(postCount) || postCount < 0) throw new Error("权重须为非负整数");
      const { item } = await xcnApi.saveCustomTag({ name, category: draft.category, zh: draft.zh, aliases: draft.aliases, post_count: postCount });
      setDraft(null);
      reloadTags();
      showToast(`已保存自定义标签「${item.name}」`);
    });
  }

  function closeDeleteDialog() {
    if (!busy) {
      setDeleteTarget(null);
      setActionError("");
    }
  }

  function deleteCustomTag() {
    if (!deleteTarget) return;
    void runAction("delete", async () => {
      const { deleted } = await xcnApi.deleteCustomTag(deleteTarget);
      deleteTrigger.current = null;
      setDraft((current) => current?.editing && current.name === deleteTarget ? null : current);
      setDeleteTarget(null);
      reloadTags();
      showToast(deleted ? "自定义标签已删除" : "自定义标签已不存在");
    });
  }

  return (
    <div className="flex min-w-0 flex-col gap-3 text-foreground">
      <section className="grid gap-3 rounded-xl border border-border bg-card p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="grid min-w-0 gap-1">
            <p role="status" className="m-0 text-xs text-muted-foreground tabular-nums">
              {stats
                ? "索引包含 " + stats.total.toLocaleString() + " 条标签，其中 " + stats.translated.toLocaleString() + " 条有中文翻译"
                : statsError ? "索引统计暂不可用" : "正在加载索引统计…"}
            </p>
            <p className="m-0 min-w-0 text-[11px] text-muted-foreground">
              词典目录 <code className="break-all font-mono text-foreground">{stats?.tagsDir || "resources/tags/"}</code>
              {" · "}
              自定义标签 <code className="break-all font-mono text-foreground">{stats?.customTagsFile || "resources/tags/custom_tags.csv"}</code>
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Button
              size="sm"
              variant="default"
              disabled={busy || !gitAvailable}
              title={gitAvailable ? "从上游 Git 仓库拉取最新词表并重建索引，任一环节失败自动回退" : "未检测到系统 git 命令"}
              onClick={() => void runAction("sync", syncUpstreamRepos)}
            >
              {syncing ? (
                <RefreshCw aria-hidden="true" className="size-3.5 motion-safe:animate-spin" />
              ) : (
                <Download aria-hidden="true" className="size-3.5" />
              )}
              {syncing ? "拉取更新中…" : "拉取上游更新"}
            </Button>
            <Button size="sm" variant="outline" disabled={busy} onClick={() => void runAction("rebuild", rebuildIndex)}>
              <RefreshCw aria-hidden="true" className={cn("size-3.5", rebuilding && "motion-safe:animate-spin")} />
              {rebuilding ? "重建中…" : "重建索引"}
            </Button>
          </div>
        </div>
        {syncFeedback && (
          <div
            role={syncFeedback.ok ? "status" : "alert"}
            className={cn(
              "flex flex-wrap items-center justify-between gap-2 rounded-lg border px-3 py-2 text-xs",
              syncFeedback.ok
                ? "border-border bg-secondary/50 text-foreground"
                : "border-destructive/40 bg-[color-mix(in_oklch,var(--card)_90%,var(--destructive))] text-foreground"
            )}
          >
            <span className="inline-flex min-w-0 items-center gap-2">
              <span
                aria-hidden="true"
                className={cn("size-1.5 shrink-0 rounded-full", syncFeedback.ok ? "bg-success" : "bg-destructive")}
              />
              <span className="break-words">
                {syncFeedback.ok
                  ? syncFeedback.updated
                    ? `上游词库已更新并生效${typeof syncFeedback.index?.count === "number" ? `（共 ${syncFeedback.index.count.toLocaleString()} 条）` : ""}`
                    : `上游词库已是最新版本${typeof syncFeedback.index?.count === "number" ? `（共 ${syncFeedback.index.count.toLocaleString()} 条）` : ""}`
                  : `${syncFeedback.rolled_back ? "同步失败，已自动回退至更新前版本：" : "同步失败："}${syncFeedback.error || "未知错误"}`}
              </span>
            </span>
            {typeof syncFeedback.duration_ms === "number" && (
              <span className="shrink-0 text-[11px] text-muted-foreground tabular-nums">
                {(syncFeedback.duration_ms / 1000).toFixed(1)}s
              </span>
            )}
          </div>
        )}
        {statsError && <p role="alert" className="text-xs text-destructive">{statsError}</p>}
        {actionError && !deleteTarget && <p role="alert" className="text-xs text-destructive">{actionError}</p>}
        <details className="rounded-lg border border-border bg-secondary/40 px-3">
          <summary className="cursor-pointer rounded-md py-2 text-xs font-medium focus-visible:ring-2 focus-visible:ring-ring">
            上游词库与来源目录
          </summary>
          <div className="grid min-w-0 gap-3 pb-3">
            {repos.length > 0 && (
              <div className="grid gap-1.5">
                <div className="text-[11px] font-medium text-muted-foreground">上游 Git 词库（表头自动识别 · 原子更新可回退）</div>
                <div className="grid gap-1">
                  {repos.map((repo) => {
                    const dateStr = repo.committed_at ? repo.committed_at.slice(0, 10) : "";
                    const sizeMb = repo.size_bytes > 0 ? `${(repo.size_bytes / 1024 / 1024).toFixed(1)} MB` : "";
                    return (
                      <div
                        key={repo.id}
                        className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-border bg-background/70 px-2.5 py-1.5 text-xs"
                      >
                        <div className="flex min-w-0 items-center gap-2">
                          <span
                            aria-hidden="true"
                            className={cn(
                              "size-1.5 shrink-0 rounded-full",
                              repo.installed ? "bg-success" : "bg-warning"
                            )}
                          />
                          <span className="truncate font-mono text-[11.5px] font-medium text-foreground">{repo.name}</span>
                          <span className="shrink-0 text-[11px] text-muted-foreground">{repo.role}</span>
                        </div>
                        <div className="flex shrink-0 items-center gap-2 text-[11px] text-muted-foreground tabular-nums">
                          {repo.installed ? (
                            <>
                              {repo.commit && <span className="font-mono text-foreground/80">{repo.commit}</span>}
                              {dateStr && <span>{dateStr}</span>}
                              {sizeMb && <span>{sizeMb}</span>}
                            </>
                          ) : (
                            <span>未拉取</span>
                          )}
                          <a
                            href={repo.url.replace(/\.git$/, "")}
                            target="_blank"
                            rel="noopener noreferrer"
                            title={`打开 ${repo.name} 仓库`}
                            aria-label={`打开 ${repo.name} 仓库`}
                            className="inline-flex items-center rounded p-0.5 text-muted-foreground transition-colors hover:bg-accent hover:text-foreground"
                          >
                            <ExternalLink className="size-3" />
                          </a>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
            <form onSubmit={saveDirectories} className="grid min-w-0 gap-2">
              <label className={FIELD_CLASS}>
                额外 Tag CSV 目录（分号或换行分隔）
                <Textarea className="overflow-y-auto overflow-x-hidden [scrollbar-gutter:stable]"
                  value={directories.value ?? ""} disabled={busy || directories.value === undefined}
                  placeholder={directories.value === undefined ? "正在读取目录…" : "每行一个目录"}
                  onChange={(event) => directories.setDraft(event.target.value)} />
              </label>
              {directories.error && <p role="alert" className="text-xs text-destructive">{directories.error}</p>}
              <div className="flex flex-wrap justify-end gap-2">
                {directories.error && <Button size="sm" onClick={directories.retry}>重试读取</Button>}
                <Button type="submit" size="sm" variant="outline" disabled={busy || directories.value === undefined}>
                  {pending === "directories" ? "保存中…" : "保存并重建"}
                </Button>
              </div>
            </form>
          </div>
        </details>
      </section>

      <Tabs value={view} onValueChange={setView} activationMode="manual" className="min-w-0">
        <TabsList aria-label="标签词典视图" className="w-fit max-w-full flex-wrap">
          <TabsTrigger value="search">检索词典</TabsTrigger>
          <TabsTrigger value="custom" className="gap-1.5">
            自定义词条
            {customTags && <Badge variant="pill" className="px-1.5 py-0 text-[10px]">{customTags.total.toLocaleString()}</Badge>}
          </TabsTrigger>
        </TabsList>
        <TabsContent value="search" className="mt-3 min-w-0 gap-3 data-[state=active]:grid">
          <section className="grid min-w-0 gap-3 rounded-xl border border-border bg-card p-3">
            <Input type="search" aria-label="搜索标签" placeholder="搜索英文前缀、别名、@画师或中文关键词…"
              value={query} onChange={(event) => setQuery(event.target.value)} />
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div role="group" aria-label="筛选标签分类" className="inline-flex flex-wrap items-center gap-0.5 rounded-lg bg-muted p-0.5">
                {CATEGORIES.map(([value, label]) => (
                  <button
                    key={value}
                    type="button"
                    aria-pressed={category === value}
                    onClick={() => setCategory(value)}
                    className={cn(
                      "rounded-md px-2.5 py-1 text-xs font-medium transition-colors duration-150",
                      category === value
                        ? "bg-background text-foreground shadow-xs ring-1 ring-border"
                        : "text-muted-foreground hover:text-foreground",
                    )}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <div role="group" aria-label="标签插入格式" className="inline-flex items-center gap-0.5 rounded-lg bg-muted p-0.5">
                <button
                  type="button"
                  aria-pressed={insertExpression}
                  title="插入动态标签表达式，支持按规则展开"
                  onClick={() => setInsertExpression(true)}
                  className={cn(
                    "rounded-md px-2.5 py-1 text-xs font-medium transition-colors duration-150",
                    insertExpression
                      ? "bg-background text-foreground shadow-xs ring-1 ring-border"
                      : "text-muted-foreground hover:text-foreground",
                  )}
                >
                  动态引用
                </button>
                <button
                  type="button"
                  aria-pressed={!insertExpression}
                  onClick={() => setInsertExpression(false)}
                  className={cn(
                    "rounded-md px-2.5 py-1 text-xs font-medium transition-colors duration-150",
                    !insertExpression
                      ? "bg-background text-foreground shadow-xs ring-1 ring-border"
                      : "text-muted-foreground hover:text-foreground",
                  )}
                >
                  纯 Tag
                </button>
              </div>
            </div>
          </section>
          {searchError && <p role="alert" className="text-xs text-destructive">{searchError}</p>}
          {tags.length === 0 && !searchError && (
            <p role="status" className="rounded-lg border border-border bg-card p-4 text-sm text-muted-foreground">
              {loading ? "正在搜索标签…" : "没有找到匹配标签。可尝试其他关键词或重建词库索引。"}
            </p>
          )}
          <div aria-busy={loading} className="grid grid-cols-[repeat(auto-fill,minmax(min(100%,15rem),1fr))] gap-2">
            {tags.map((tag, idx) => {
              const display = (tag as TagSearchItem & { display?: string }).display || tag.name_spaced || tag.name;
              const isArtist = Boolean(tag.artist_prefix || tag.category === 1);
              const formatted = isArtist ? "@" + display : display;
              const catInfo = CATEGORY_DOTS[tag.category] ?? { label: tag.category_name ?? "其他", dot: "bg-muted-foreground" };
              const wikiUrl = buildDanbooruWikiUrl(tag);
              const hasDetail = Boolean(tag.notes?.trim() || tag.wiki_text?.trim() || tag.aliases?.trim());
              return (
                <div
                  key={tag.name || display}
                  className={cn(
                    "group flex min-w-0 flex-col justify-between gap-2 rounded-lg border border-border bg-card p-2.5 transition-colors duration-150 hover:border-input hover:bg-secondary/60",
                    idx >= 24 && "xcn-list-deferred",
                  )}
                >
                  <button
                    type="button"
                    className="grid min-w-0 content-start gap-1 text-left focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none rounded-sm"
                    onClick={() => onInsertTag(insertExpression ? buildTagToken(tag.name || display, isArtist) : formatted)}
                  >
                    <div className="flex min-w-0 flex-wrap items-baseline justify-between gap-x-2 gap-y-0.5">
                      <span className="min-w-0 font-mono text-xs font-semibold text-foreground break-words">{formatted}</span>
                      {tag.zh && <span className="min-w-0 text-xs font-medium text-foreground/80 break-words">{tag.zh}</span>}
                    </div>
                    {tag.notes && (
                      <p className="m-0 line-clamp-2 text-[11px] leading-snug text-muted-foreground">
                        {tag.notes}
                      </p>
                    )}
                  </button>
                  <div className="flex items-center justify-between gap-2 pt-0.5 border-t border-border/60">
                    <span className="inline-flex items-center gap-1.5 text-[11px] text-muted-foreground tabular-nums">
                      <span className={cn("size-1.5 shrink-0 rounded-full", catInfo.dot)} />
                      <span>{catInfo.label}</span>
                      <span className="opacity-70">{(tag.post_count ?? 0).toLocaleString()}</span>
                    </span>
                    <div className="flex shrink-0 items-center gap-1">
                      {hasDetail && (
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            setWikiTag(tag);
                          }}
                          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] text-muted-foreground transition-colors duration-150 hover:bg-accent hover:text-foreground"
                          title="查看词条释义与 Wiki"
                        >
                          <BookOpen className="size-3" />
                          Wiki
                        </button>
                      )}
                      <a
                        href={wikiUrl}
                        target="_blank"
                        rel="noopener noreferrer"
                        onClick={(e) => e.stopPropagation()}
                        aria-label={`在 Danbooru 打开 ${tag.name}`}
                        title={`在 Danbooru 打开 ${tag.name}`}
                        className="inline-flex items-center rounded p-1 text-muted-foreground transition-colors duration-150 hover:bg-accent hover:text-foreground"
                      >
                        <ExternalLink className="size-3" />
                      </a>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </TabsContent>

        <TabsContent value="custom" className="mt-3 min-w-0 items-start gap-3 data-[state=active]:grid lg:grid-cols-[minmax(0,1fr)_minmax(340px,42%)]">
          <section className="grid min-w-0 gap-3 rounded-xl border border-border bg-card p-3">
            <div className="flex flex-wrap items-center gap-2">
              <Input type="search" className="min-w-36 flex-1" aria-label="搜索自定义标签" placeholder="搜索标签名、翻译或别名…"
                value={customQuery} onChange={(event) => setCustomQuery(event.target.value)} />
              <Button ref={newButtonRef} size="sm" variant="default" disabled={busy} onClick={() => editCustomTag()}>
                <Plus aria-hidden="true" className="size-3.5" /> 新增词条
              </Button>
            </div>
            {customError && (
              <div className="flex flex-wrap items-center gap-2">
                <p role="alert" className="m-0 text-xs text-destructive">{customError}</p>
                <Button size="sm" onClick={reloadTags}>重试读取</Button>
              </div>
            )}
            {customResults.length === 0 && !customError && (
              <p role="status" className="m-0 py-2 text-xs text-muted-foreground">
                {customLoading ? "正在读取自定义标签…" : "暂无匹配的自定义词条。"}
              </p>
            )}
            <ul role="list" aria-label="自定义补充词条" aria-busy={customLoading}
              className="m-0 flex max-h-96 list-none flex-col gap-1.5 overflow-y-auto overflow-x-hidden p-0 [scrollbar-gutter:stable]">
              {customResults.map((item) => {
                const badge = CATEGORY_BADGES[item.category];
                const selected = draft?.editing && draft.name === item.name;
                return (
                  <li key={item.name} className={cn(
                    "flex shrink-0 flex-wrap items-start justify-between gap-2 rounded-lg border border-border bg-background/60 p-2.5 transition-colors hover:bg-accent/60",
                    selected && "border-input bg-accent",
                  )}>
                    <div className="grid min-w-0 flex-1 gap-1.5">
                      <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                        <span className="min-w-0 font-mono text-xs font-medium wrap-anywhere">{item.name}</span>
                        <Badge variant={badge?.variant ?? "outline"}>{badge?.label ?? item.category_name ?? "其他"}</Badge>
                        <span className="text-xs text-muted-foreground tabular-nums">{item.post_count.toLocaleString()}</span>
                      </div>
                      {item.zh && <p className="m-0 text-xs wrap-anywhere text-foreground">{item.zh}</p>}
                      {item.aliases && <p className="m-0 text-xs wrap-anywhere text-muted-foreground">别名 {item.aliases}</p>}
                    </div>
                    <div className="flex gap-1.5">
                      <Button size="sm" variant="ghost" aria-label={`编辑 ${item.name}`} disabled={busy}
                        onClick={() => editCustomTag(item)}>编辑</Button>
                      <Button size="sm" variant="destructive" aria-label={`删除 ${item.name}`} disabled={busy} onClick={(event) => {
                        deleteTrigger.current = event.currentTarget;
                        setActionError("");
                        setDeleteTarget(item.name);
                      }}>删除</Button>
                    </div>
                  </li>
                );
              })}
            </ul>
          </section>

          <section ref={editorRef} className="grid min-w-0 gap-3 rounded-xl border border-border bg-card p-3">
            <h3 className="m-0 text-sm font-semibold">{draft ? (draft.editing ? "编辑自定义词条" : "新增自定义词条") : "词条详情"}</h3>
            {draft ? (
              <form onSubmit={saveCustomTag} className="grid min-w-0 gap-3">
                <fieldset disabled={busy} className="m-0 grid min-w-0 gap-3 p-0">
                  <label className={FIELD_CLASS}>
                    英文标签名
                    <Input required readOnly={draft.editing} placeholder="custom_tag" value={draft.name}
                      onChange={(event) => setDraft({ ...draft, name: event.target.value })} />
                  </label>
                  <div className="grid gap-3 sm:grid-cols-2">
                    <div className={FIELD_CLASS}>
                      <label htmlFor={categoryId}>分类</label>
                      <Select value={String(draft.category)} disabled={busy} onValueChange={(value) => setDraft({ ...draft, category: Number(value) })}>
                        <SelectTrigger id={categoryId}><SelectValue /></SelectTrigger>
                        <SelectContent container={portalContainer}>
                          <SelectGroup>
                            {CUSTOM_CATEGORIES.map((value) => <SelectItem key={value} value={String(value)}>{CATEGORY_BADGES[value].label}</SelectItem>)}
                          </SelectGroup>
                        </SelectContent>
                      </Select>
                    </div>
                    <label className={FIELD_CLASS}>
                      权重 post_count
                      <Input type="number" min={0} step={1} required className="tabular-nums" value={draft.postCount}
                        onChange={(event) => setDraft({ ...draft, postCount: event.target.value })} />
                    </label>
                  </div>
                  <label className={FIELD_CLASS}>
                    中文翻译
                    <Input value={draft.zh} onChange={(event) => setDraft({ ...draft, zh: event.target.value })} />
                  </label>
                  <label className={FIELD_CLASS}>
                    别名
                    <Input value={draft.aliases} onChange={(event) => setDraft({ ...draft, aliases: event.target.value })} />
                  </label>
                </fieldset>
                <div className="flex flex-wrap justify-end gap-2">
                  <Button size="sm" disabled={busy} onClick={() => { setDraft(null); setActionError(""); }}>取消</Button>
                  <Button type="submit" size="sm" variant="default" disabled={busy || (!draft.editing && !customTags)}>
                    {pending === "save" ? "正在保存…" : "保存词条"}
                  </Button>
                </div>
              </form>
            ) : <p className="m-0 text-xs text-muted-foreground">编辑列表中的词条，或新增一条补充词条。</p>}
          </section>
        </TabsContent>
      </Tabs>

      <Dialog open={active && wikiTag !== null} onOpenChange={(open) => { if (!open) setWikiTag(null); }}>
        <DialogContent container={portalContainer} className="w-[min(560px,calc(100%_-_2rem))]">
          {wikiTag && (() => {
            const display = (wikiTag as TagSearchItem & { display?: string }).display || wikiTag.name_spaced || wikiTag.name;
            const isArtist = Boolean(wikiTag.artist_prefix || wikiTag.category === 1);
            const formatted = isArtist ? "@" + display : display;
            const catInfo = CATEGORY_DOTS[wikiTag.category] ?? { label: wikiTag.category_name ?? "其他", dot: "bg-muted-foreground" };
            const wikiUrl = buildDanbooruWikiUrl(wikiTag);
            const aliasList = (wikiTag.aliases || "").split(",").map((s) => s.trim()).filter(Boolean);
            return (
              <>
                <DialogHeader>
                  <DialogTitle className="m-0 flex flex-wrap items-baseline gap-2">
                    <span className="font-mono text-base font-semibold text-foreground">{formatted}</span>
                    {wikiTag.zh && <span className="text-sm font-medium text-muted-foreground">{wikiTag.zh}</span>}
                  </DialogTitle>
                  <DialogDescription className="m-0 flex items-center gap-2 text-xs text-muted-foreground tabular-nums">
                    <span className={cn("size-1.5 rounded-full", catInfo.dot)} />
                    <span>{catInfo.label}</span>
                    <span>·</span>
                    <span>{(wikiTag.post_count ?? 0).toLocaleString()} 张图</span>
                  </DialogDescription>
                </DialogHeader>
                <div className="grid gap-3 py-1">
                  {wikiTag.notes && (
                    <div className="space-y-1">
                      <div className="text-[11px] font-medium text-muted-foreground">中文说明</div>
                      <p className="m-0 rounded-md border border-border bg-background px-3 py-2 text-xs leading-relaxed text-foreground">
                        {wikiTag.notes}
                      </p>
                    </div>
                  )}
                  {aliasList.length > 0 && (
                    <div className="space-y-1">
                      <div className="text-[11px] font-medium text-muted-foreground">常见别名</div>
                      <p className="m-0 text-xs leading-relaxed text-muted-foreground break-words">
                        {aliasList.slice(0, 16).join(" · ")}
                      </p>
                    </div>
                  )}
                  {wikiTag.wiki_text && (
                    <div className="space-y-1">
                      <div className="text-[11px] font-medium text-muted-foreground">Danbooru Wiki</div>
                      <div className="max-h-52 overflow-y-auto rounded-md border border-border bg-background p-3 text-xs leading-relaxed text-muted-foreground">
                        {wikiTag.wiki_text}
                      </div>
                    </div>
                  )}
                </div>
                <DialogFooter className="gap-2">
                  <a
                    href={wikiUrl}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex h-8 items-center justify-center gap-1.5 rounded-md border border-input bg-transparent px-3 text-xs font-medium text-foreground transition-colors duration-150 hover:bg-accent"
                  >
                    在 Danbooru 查看
                    <ExternalLink className="size-3.5" />
                  </a>
                  <Button
                    size="sm"
                    variant="default"
                    onClick={() => {
                      onInsertTag(insertExpression ? buildTagToken(wikiTag.name || display, isArtist) : formatted);
                      setWikiTag(null);
                    }}
                  >
                    填入提示词
                  </Button>
                </DialogFooter>
              </>
            );
          })()}
        </DialogContent>
      </Dialog>

      <Dialog open={active && view === "custom" && deleteTarget !== null} onOpenChange={(open) => { if (!open) closeDeleteDialog(); }}>
        <DialogContent container={portalContainer} hideClose className="w-[calc(100%_-_2rem)]" onCloseAutoFocus={(event) => {
          event.preventDefault();
          (deleteTrigger.current?.isConnected ? deleteTrigger.current : newButtonRef.current)?.focus();
        }}>
          <DialogHeader>
            <DialogTitle className="m-0">删除自定义词条</DialogTitle>
            <DialogDescription className="m-0 wrap-anywhere">确认删除「{deleteTarget}」？</DialogDescription>
          </DialogHeader>
          {actionError && <p role="alert" className="text-xs text-destructive">{actionError}</p>}
          <DialogFooter>
            <Button disabled={busy} onClick={closeDeleteDialog}>取消</Button>
            <Button variant="destructive" disabled={busy} onClick={deleteCustomTag}>
              {pending === "delete" ? "正在删除…" : "确认删除"}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  );
}
