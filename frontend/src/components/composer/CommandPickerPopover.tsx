import * as React from "react";
import {
  ArrowLeft,
  AtSign,
  BookOpen,
  Cpu,
  Dices,
  ExternalLink,
  FunctionSquare,
  Hash,
  Image as ImageIcon,
  MessageSquare,
  Plug,
  Search,
  Sparkles,
  X,
  Zap,
} from "lucide-react";
import {
  buildDanbooruWikiUrl,
  xcnApi,
  type ChatMessage,
  type PromptLibraryItem,
  type SkillItem,
  type TagSearchItem,
  type WildcardItem,
  type XcnConfig,
} from "@/lib/api";
import {
  buildExternalToken,
  buildLatestToken,
  buildMsgToken,
  buildPickToken,
  buildPresetToken,
  buildRandomLibToken,
  buildSkillToken,
  buildWildcardToken,
} from "@/lib/jinja-tokens";
import {
  getActiveProcessorsForMention,
  type CatalogSources,
  type ProcessorItem,
} from "@/lib/processor-catalog";
import { Popover, PopoverAnchor, PopoverContent } from "@/components/ui/popover";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";

/**
 * Strict pipeline boundary:
 * - `slash` / `slash_panel` (`/` & `注入` button): Render layer ONLY
 *     Group 1: 指令与动态生成 (Skills, random_lib, pick, wildcards)
 *     Group 2: 引用已有内容 ({{ msg(seq) }}, {{ latest }}, {{ preset(...) }}, {{ external }})
 * - `at` / `at_panel` (`@` & role-bar `+` button): Process layer ONLY
 *     Lists strictly `invocation === "active"` roles; selecting promotes to a secondary role chip
 *     and strips `@query` from textarea without touching RAW text.
 * - `syntax`: Passive inline typing completion (`{{ ...`, `__...`, Danbooru / e621 EN/ZH tags).
 */
export type CommandPickerMode = "slash" | "slash_panel" | "at" | "at_panel" | "syntax";

export type SyntaxPickerKind =
  | "jinja_fn"
  | "wc_arg"
  | "preset_arg"
  | "skill_arg"
  | "wildcard_legacy"
  | "tag_plain";

export interface CommandPickerSelection {
  kind: "insert" | "role" | "action";
  insertText?: string;
  action?: string;
  roleValue?: string;
  roleItem?: ProcessorItem;
  isPlainTag?: boolean;
}

export interface CommandPickerHandle {
  moveSelection: (delta: number) => void;
  acceptSelection: () => boolean;
  hasItems: () => boolean;
}

export interface CommandPickerPopoverProps extends CatalogSources {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  mode: CommandPickerMode;
  syntaxKind?: SyntaxPickerKind;
  query: string;
  anchorRef: React.RefObject<HTMLElement | null>;
  skills?: SkillItem[];
  messages?: ChatMessage[];
  autocompleteSettings?: Partial<XcnConfig["autocomplete"]>;
  onSelect: (selection: CommandPickerSelection) => void;
  portalContainer?: HTMLElement | null;
}

interface PickerItem {
  id: string;
  group: string;
  category:
    | "skills"
    | "jinja"
    | "wildcards"
    | "messages"
    | "library"
    | "external"
    | "tags"
    | "role";
  label: string;
  description?: string;
  previewExpr?: string;
  meta?: string;
  badgeVariant?: "secondary" | "outline";
  tagInfo?: TagSearchItem & { display?: string };
  selection: CommandPickerSelection;
}

const EMPTY_MESSAGES: ChatMessage[] = [];

export const FALLBACK_SKILLS: SkillItem[] = [
  {
    id: "expand_nl",
    label: "自然语言扩写",
    description: "将标签或草稿扩写为流畅英文画面描述",
    jinja: "{{ skill('expand_nl') }}",
  },
  {
    id: "brainstorm",
    label: "灵感",
    description: "根据简短构想或空输入发散生成 Tag + 场景描述",
    jinja: "{{ skill('brainstorm') }}",
  },
  {
    id: "refine_tags",
    label: "润色",
    description: "优化、去重并丰富标签细节",
    jinja: "{{ skill('refine_tags') }}",
  },
  {
    id: "zh_to_prompt",
    label: "中译英",
    description: "将中文描述精准翻译为英文提示词与画面描述",
    jinja: "{{ skill('zh_to_prompt') }}",
  },
  {
    id: "describe_image",
    label: "看图",
    description: "结合附图与修改指令反推/改写提示词",
    jinja: "{{ skill('describe_image') }}",
  },
  {
    id: "custom",
    label: "自定义",
    description: "应用自定义提示词改写指令",
    jinja: "{{ skill('custom') }}",
  },
];

const JINJA_INJECT_RECIPES: Array<{
  id: string;
  label: string;
  description: string;
  expr: string;
  meta: string;
}> = [
  {
    id: "rlib_all",
    label: "从提示词库随机抽一条",
    description: "按当前种子从提示词库随机抽取一条内容",
    expr: buildRandomLibToken(),
    meta: "随机抽词",
  },
  {
    id: "rlib_fav",
    label: "从收藏词库随机抽一条",
    description: "只从已收藏的完整提示词中按种子随机抽取",
    expr: buildRandomLibToken({ kind: "full", favorite: true }),
    meta: "随机收藏",
  },
  {
    id: "pick_recipe",
    label: "多项随机选一",
    description: "按当前种子从多个候选项里随机选一项",
    expr: buildPickToken(["选项A", "选项B"]),
    meta: "多选一",
  },
];

const JINJA_SYNTAX_RECIPES: Array<{
  id: string;
  label: string;
  description: string;
  expr: string;
  meta: string;
}> = [
  ...JINJA_INJECT_RECIPES,
  {
    id: "wc_recipe",
    label: "从随机词表抽词",
    description: "按当前种子从随机词表文件抽一项",
    expr: buildWildcardToken("hair"),
    meta: "词表",
  },
  {
    id: "preset_recipe",
    label: "引用词库条目",
    description: "按标题或编号引用提示词库里的条目",
    expr: buildPresetToken("名称"),
    meta: "词库",
  },
  {
    id: "msg_recipe",
    label: "引用指定历史消息",
    description: "引入本会话指定序号消息的正文",
    expr: buildMsgToken(1),
    meta: "消息",
  },
  {
    id: "latest_recipe",
    label: "引用最新一条结果",
    description: "引入本会话最新生成的结果",
    expr: buildLatestToken(),
    meta: "最新",
  },
  {
    id: "external_recipe",
    label: "引用上游连线文本",
    description: "引入从画布连线接入的外部文本",
    expr: buildExternalToken(),
    meta: "连线",
  },
];

function formatPostCount(n?: number): string {
  if (!n) return "";
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
  return String(n);
}

function escapeDanbooruBrackets(tag: string): string {
  return tag.replace(/(?<!\\)\(/g, "\\(").replace(/(?<!\\)\)/g, "\\)");
}

function formatPlainTagForInsert(
  tag: TagSearchItem & { display?: string },
  settings?: Partial<XcnConfig["autocomplete"]>
): string {
  const replaceUnderscore = settings?.replace_underscore ?? true;
  const escapeBrackets = settings?.escape_brackets ?? true;
  const appendComma = settings?.append_comma ?? true;
  const display = tag.display || tag.name_spaced || tag.name.replace(/_/g, " ");
  let formatted = replaceUnderscore ? display : tag.name;
  if (escapeBrackets) formatted = escapeDanbooruBrackets(formatted);
  return appendComma ? `${formatted}, ` : formatted;
}

function makePresetTokenForItem(
  item: PromptLibraryItem,
  titleCounts: Map<string, number>
): string {
  const title = (item.title || "").trim();
  const isDup = title ? (titleCounts.get(title.toLowerCase()) || 0) > 1 : true;
  return buildPresetToken(!title || isDup ? item.id : title, !title || isDup);
}

function computeTitleCounts(items: PromptLibraryItem[]): Map<string, number> {
  const counts = new Map<string, number>();
  for (const item of items) {
    const key = (item.title || "").trim().toLowerCase();
    if (key) counts.set(key, (counts.get(key) || 0) + 1);
  }
  return counts;
}

function categoryIcon(category: PickerItem["category"], item?: PickerItem) {
  switch (category) {
    case "skills":
      return <Zap className="h-3.5 w-3.5 text-muted-foreground" />;
    case "jinja":
      return <Sparkles className="h-3.5 w-3.5 text-muted-foreground" />;
    case "wildcards":
      return <Dices className="h-3.5 w-3.5 text-muted-foreground" />;
    case "messages":
      return <MessageSquare className="h-3.5 w-3.5 text-muted-foreground" />;
    case "library":
      return <BookOpen className="h-3.5 w-3.5 text-muted-foreground" />;
    case "external":
      return <Plug className="h-3.5 w-3.5 text-muted-foreground" />;
    case "role": {
      const k = item?.selection.roleItem?.kind;
      if (k === "fn") return <FunctionSquare className="h-3.5 w-3.5 text-muted-foreground" />;
      if (k === "tagger") return <ImageIcon className="h-3.5 w-3.5 text-muted-foreground" />;
      if (k === "template") return <Sparkles className="h-3.5 w-3.5 text-muted-foreground" />;
      return <Cpu className="h-3.5 w-3.5 text-muted-foreground" />;
    }
    default:
      return <Hash className="h-3.5 w-3.5 text-muted-foreground" />;
  }
}

export const CommandPickerPopover = React.forwardRef<CommandPickerHandle, CommandPickerPopoverProps>(
  (
    {
      open,
      onOpenChange,
      mode,
      syntaxKind = "jinja_fn",
      query,
      anchorRef,
      skills,
      messages = EMPTY_MESSAGES,
      profiles,
      llmModels,
      taggerModels,
      taggerRoles,
      processors,
      allowUnmanagedLocalModels,
      disabledFnIds,
      autocompleteSettings,
      onSelect,
      portalContainer,
    },
    ref
  ) => {
    const [panelSearch, setPanelSearch] = React.useState("");
    const [slashTab, setSlashTab] = React.useState<
      "all" | "dynamic" | "references" | "wildcards"
    >("all");
    const [roleFilter, setRoleFilter] = React.useState<"all" | "llm" | "tagger" | "fn">("all");
    const [items, setItems] = React.useState<PickerItem[]>([]);
    const [loading, setLoading] = React.useState(false);
    const [activeIndex, setActiveIndex] = React.useState(0);

    const requestSeqRef = React.useRef(0);
    const panelSearchRef = React.useRef<HTMLInputElement | null>(null);
    const listRef = React.useRef<HTMLDivElement | null>(null);

    const effectiveSkills = React.useMemo(
      () => (skills && skills.length > 0 ? skills : FALLBACK_SKILLS),
      [skills]
    );

    const activeRoles = React.useMemo(
      () =>
        getActiveProcessorsForMention({
          profiles,
          llmModels,
          taggerModels,
          taggerRoles,
          processors,
          allowUnmanagedLocalModels,
          disabledFnIds,
        }),
      [profiles, llmModels, taggerModels, taggerRoles, processors, allowUnmanagedLocalModels, disabledFnIds]
    );

    const isSearchPanel = mode === "slash_panel" || mode === "at_panel";
    const isSlashMode = mode === "slash" || mode === "slash_panel";
    const isAtMode = mode === "at" || mode === "at_panel";
    const effectiveQuery = isSearchPanel ? panelSearch : query;

    React.useEffect(() => {
      if (!open) return;
      if (isSearchPanel) {
        setPanelSearch("");
      }
      if (isSlashMode) {
        setSlashTab("all");
      } else if (isAtMode) {
        setRoleFilter("all");
      }
      if (isSearchPanel) {
        const t = setTimeout(() => panelSearchRef.current?.focus(), 0);
        return () => clearTimeout(t);
      }
      return undefined;
    }, [open, mode, isSearchPanel, isSlashMode, isAtMode]);

    React.useEffect(() => {
      if (!open) {
        setItems([]);
        setActiveIndex(0);
        return;
      }

      const seq = ++requestSeqRef.current;
      const qClean = effectiveQuery.trim();
      const qLow = qClean.toLowerCase();

      const run = async () => {
        // 1. SLASH MODE (`/` & `注入` button) — STRICTLY Render Layer (Group 1: 指令与动态生成, Group 2: 引用已有内容)
        if (isSlashMode) {
          const cleanSlash = qLow.startsWith("/") ? qLow.slice(1).trim() : qLow;
          const wantDynamic = slashTab === "all" || slashTab === "dynamic";
          const wantWildcards = slashTab === "all" || slashTab === "dynamic" || slashTab === "wildcards";
          const wantRefs = slashTab === "all" || slashTab === "references";

          if (wantWildcards || wantRefs) setLoading(true);
          const [wcRes, libRes] = await Promise.all([
            wantWildcards
              ? xcnApi
                  .listWildcards({ q: cleanSlash, limit: mode === "slash_panel" ? 30 : 12 })
                  .catch(() => ({ ok: false, items: [] as WildcardItem[] }))
              : Promise.resolve({ ok: true, items: [] as WildcardItem[] }),
            wantRefs
              ? xcnApi
                  .listLibrary({ q: cleanSlash, limit: mode === "slash_panel" ? 30 : 12 })
                  .catch(() => ({ ok: false, items: [] as PromptLibraryItem[] }))
              : Promise.resolve({ ok: true, items: [] as PromptLibraryItem[] }),
          ]);

          if (seq !== requestSeqRef.current) return;

          const nextItems: PickerItem[] = [];

          // Group 1: 指令与动态生成 (Skills, random_lib, pick, Wildcards)
          if (wantDynamic) {
            for (const sk of effectiveSkills) {
              const hay = `${sk.id} ${sk.label} ${sk.description}`.toLowerCase();
              if (!cleanSlash || hay.includes(cleanSlash)) {
                const token = buildSkillToken(sk.id);
                nextItems.push({
                  id: `skill_${sk.id}`,
                  group: "指令与动态生成",
                  category: "skills",
                  label: sk.label,
                  description: sk.description,
                  previewExpr: token,
                  meta: "指令",
                  badgeVariant: "secondary",
                  selection: { kind: "insert", insertText: `${token} ` },
                });
              }
            }
            for (const rec of JINJA_INJECT_RECIPES) {
              const hay = `${rec.id} ${rec.label} ${rec.description} ${rec.expr}`.toLowerCase();
              if (!cleanSlash || hay.includes(cleanSlash)) {
                nextItems.push({
                  id: `jinja_${rec.id}`,
                  group: "指令与动态生成",
                  category: "jinja",
                  label: rec.label,
                  description: rec.description,
                  previewExpr: rec.expr,
                  meta: rec.meta,
                  badgeVariant: "secondary",
                  selection: { kind: "insert", insertText: rec.expr },
                });
              }
            }
          }

          if (wantWildcards) {
            for (const wc of wcRes.items || []) {
              const cleanName = String(wc.name || wc.token || "").replace(/^__+|__+$/g, "");
              const token = buildWildcardToken(cleanName);
              nextItems.push({
                id: `slash_wc_${cleanName}`,
                group: "指令与动态生成",
                category: "wildcards",
                label: `随机词表：${cleanName}`,
                description: wc.path || "按种子从词表中随机抽一条",
                previewExpr: token,
                meta: "词表",
                badgeVariant: "secondary",
                selection: { kind: "insert", insertText: token },
              });
            }
          }

          // Group 2: 引用已有内容 (History messages {{ msg(seq) }} / {{ latest }}, Library presets, External)
          if (wantRefs) {
            const nonEmptyMsgs = messages.filter(
              (m) => m.meta?.status !== "error" && String(m.text || m.rendered_text || "").trim()
            );
            const latestMsg = nonEmptyMsgs.length ? nonEmptyMsgs[nonEmptyMsgs.length - 1] : null;
            if (!cleanSlash || "latest 最新回复 最新结果 最新".includes(cleanSlash)) {
              const latestTok = buildLatestToken();
              nextItems.push({
                id: "slash_ref_latest",
                group: "引用已有内容",
                category: "messages",
                label: "最新一条结果",
                description: latestMsg
                  ? `当前指向 #${latestMsg.seq}：${String(
                      latestMsg.text || latestMsg.rendered_text || ""
                    ).slice(0, 64)}`
                  : "引入本会话最新一条非空消息",
                previewExpr: latestTok,
                meta: "最新",
                badgeVariant: "secondary",
                selection: { kind: "insert", insertText: latestTok },
              });
            }

            for (const m of [...messages].reverse()) {
              const body = String(m.text || m.rendered_text || "").trim();
              if (!body || m.meta?.status === "error") continue;
              const actorName = m.actor?.name || (m.kind === "user" ? "用户" : "AI");
              const hay = `#${m.seq} ${m.seq} ${actorName} ${body}`.toLowerCase();
              if (!cleanSlash || hay.includes(cleanSlash)) {
                const tok = buildMsgToken(m.seq);
                nextItems.push({
                  id: `slash_ref_msg_${m.id}`,
                  group: "引用已有内容",
                  category: "messages",
                  label: `#${m.seq} ${actorName}`,
                  description: body.slice(0, 72),
                  previewExpr: tok,
                  meta: `#${m.seq}`,
                  badgeVariant: "secondary",
                  selection: { kind: "insert", insertText: tok },
                });
              }
            }

            if (!cleanSlash || "external 外部输入 连线输入 连线文本".includes(cleanSlash)) {
              const extTok = buildExternalToken();
              nextItems.push({
                id: "slash_ref_external",
                group: "引用已有内容",
                category: "external",
                label: "连线文本",
                description: "引入上游节点的连线文本",
                previewExpr: extTok,
                meta: "连线",
                badgeVariant: "secondary",
                selection: { kind: "insert", insertText: extTok },
              });
            }

            const libList = libRes.items || [];
            const titleCounts = computeTitleCounts(libList);
            for (const lib of libList) {
              const token = makePresetTokenForItem(lib, titleCounts);
              nextItems.push({
                id: `slash_ref_lib_${lib.id}`,
                group: "引用已有内容",
                category: "library",
                label: lib.title || `条目 #${lib.id}`,
                description: lib.content.slice(0, 72),
                previewExpr: token,
                meta: lib.folder || "词库",
                badgeVariant: "secondary",
                selection: { kind: "insert", insertText: token },
              });
            }
          }

          if (seq === requestSeqRef.current) {
            setItems(nextItems);
            setActiveIndex(0);
            setLoading(false);
          }
          return;
        }

        // 2. AT MODE (`@` & role bar `+` button) — STRICTLY Process Layer (`invocation === "active"` roles)
        if (isAtMode) {
          const afterAt = qClean.startsWith("@") ? qClean.slice(1).trim() : qClean;
          const afterAtLow = afterAt.toLowerCase();

          const filteredRoles = activeRoles.filter((role) => {
            if (roleFilter === "llm" && role.kind !== "llm") return false;
            if (roleFilter === "tagger" && role.kind !== "tagger") return false;
            if (roleFilter === "fn" && role.kind !== "fn") return false;
            if (!afterAtLow) return true;
            return (
              role.searchText.includes(afterAtLow) ||
              role.label.toLowerCase().includes(afterAtLow) ||
              role.value.toLowerCase().includes(afterAtLow)
            );
          });

          const nextItems: PickerItem[] = filteredRoles.map((role) => ({
            id: `role_${role.value}`,
            group: role.group,
            category: "role",
            label: role.label,
            description:
              role.contextPolicy === "single_turn"
                ? `${role.badgeProtocol} · 单轮模式（仅处理本次输入）`
                : `${role.badgeProtocol} · 支持多轮对话`,
            meta: role.badgeProtocol,
            badgeVariant: "secondary",
            selection: {
              kind: "role",
              roleValue: role.value,
              roleItem: role,
            },
          }));

          if (seq === requestSeqRef.current) {
            setItems(nextItems);
            setActiveIndex(0);
            setLoading(false);
          }
          return;
        }

        // 3. PASSIVE INLINE SYNTAX AUTOCOMPLETE (`syntax` mode)
        if (syntaxKind === "jinja_fn") {
          const nextItems: PickerItem[] = [];
          for (const rec of JINJA_SYNTAX_RECIPES) {
            const hay = `${rec.label} ${rec.description} ${rec.expr}`.toLowerCase();
            if (!qLow || hay.includes(qLow)) {
              nextItems.push({
                id: `syn_jinja_${rec.id}`,
                group: "动态变量补全",
                category: "jinja",
                label: rec.expr,
                description: `${rec.label} · ${rec.description}`,
                meta: rec.meta,
                badgeVariant: "secondary",
                selection: { kind: "insert", insertText: rec.expr },
              });
            }
          }
          for (const sk of effectiveSkills) {
            const token = buildSkillToken(sk.id);
            const hay = `${sk.id} ${sk.label} ${token}`.toLowerCase();
            if (!qLow || hay.includes(qLow)) {
              nextItems.push({
                id: `syn_skill_${sk.id}`,
                group: "快捷指令补全",
                category: "skills",
                label: token,
                description: `${sk.label} · ${sk.description}`,
                meta: "指令",
                badgeVariant: "secondary",
                selection: { kind: "insert", insertText: `${token} ` },
              });
            }
          }
          if (seq === requestSeqRef.current) {
            setItems(nextItems);
            setActiveIndex(0);
          }
          return;
        }

        if (syntaxKind === "skill_arg") {
          const nextItems: PickerItem[] = effectiveSkills
            .filter(
              (sk) =>
                !qLow || sk.id.toLowerCase().includes(qLow) || sk.label.toLowerCase().includes(qLow)
            )
            .map((sk) => {
              const tok = buildSkillToken(sk.id);
              return {
                id: `syn_skarg_${sk.id}`,
                group: "选择快捷指令",
                category: "skills",
                label: tok,
                description: `${sk.label} · ${sk.description}`,
                meta: "指令",
                badgeVariant: "secondary",
                selection: { kind: "insert", insertText: `${tok} ` },
              };
            });
          if (seq === requestSeqRef.current) {
            setItems(nextItems);
            setActiveIndex(0);
          }
          return;
        }

        if (syntaxKind === "wc_arg" || syntaxKind === "wildcard_legacy") {
          setLoading(true);
          try {
            const res = await xcnApi.listWildcards({ q: qClean, limit: 18 });
            if (seq !== requestSeqRef.current) return;
            const nextItems: PickerItem[] = (res.items || []).map((wc) => {
              const cleanName = String(wc.name || wc.token || "").replace(/^__+|__+$/g, "");
              const tok = buildWildcardToken(cleanName);
              return {
                id: `syn_wc_${cleanName}`,
                group: "随机词表补全",
                category: "wildcards",
                label: tok,
                description: wc.path || "随机词表",
                meta: "词表",
                badgeVariant: "secondary",
                selection: { kind: "insert", insertText: tok },
              };
            });
            setItems(nextItems);
            setActiveIndex(0);
          } finally {
            if (seq === requestSeqRef.current) setLoading(false);
          }
          return;
        }

        if (syntaxKind === "preset_arg") {
          setLoading(true);
          try {
            const res = await xcnApi.listLibrary({ q: qClean, limit: 18 });
            if (seq !== requestSeqRef.current) return;
            const libList = res.items || [];
            const titleCounts = computeTitleCounts(libList);
            const nextItems: PickerItem[] = libList.map((lib) => {
              const tok = makePresetTokenForItem(lib, titleCounts);
              return {
                id: `syn_preset_${lib.id}`,
                group: "提示词库补全",
                category: "library",
                label: tok,
                description: `${lib.title || `#${lib.id}`} · ${lib.content.slice(0, 60)}`,
                meta: lib.kind || "预设",
                badgeVariant: "secondary",
                selection: { kind: "insert", insertText: tok },
              };
            });
            setItems(nextItems);
            setActiveIndex(0);
          } finally {
            if (seq === requestSeqRef.current) setLoading(false);
          }
          return;
        }

        if (syntaxKind === "tag_plain") {
          setLoading(true);
          try {
            const res = await xcnApi.searchTags({ q: qClean, category: "all", limit: 15 });
            if (seq !== requestSeqRef.current) return;
            const nextItems: PickerItem[] = (
              (res.items || []) as Array<TagSearchItem & { display?: string }>
            ).map((tag) => {
              const display = tag.display || tag.name_spaced || tag.name.replace(/_/g, " ");
              const insertText = formatPlainTagForInsert(tag, autocompleteSettings);
              return {
                id: `syn_tag_${tag.name}`,
                group: "标签词典补全",
                category: "tags",
                label: display,
                description: tag.zh || "",
                meta: formatPostCount(tag.post_count) || tag.category_name || "",
                badgeVariant: "secondary",
                tagInfo: tag,
                selection: { kind: "insert", insertText, isPlainTag: true },
              };
            });
            setItems(nextItems);
            setActiveIndex(0);
          } finally {
            if (seq === requestSeqRef.current) setLoading(false);
          }
        }
      };

      const delay = isSearchPanel && !qClean ? 0 : syntaxKind === "tag_plain" ? 40 : 80;
      const timer = setTimeout(() => {
        void run();
      }, delay);
      return () => clearTimeout(timer);
    }, [
      open,
      mode,
      isSlashMode,
      isAtMode,
      isSearchPanel,
      syntaxKind,
      effectiveQuery,
      slashTab,
      roleFilter,
      effectiveSkills,
      messages,
      activeRoles,
      autocompleteSettings,
    ]);

    const [wikiExpanded, setWikiExpanded] = React.useState(false);

    React.useEffect(() => {
      setWikiExpanded(false);
    }, [activeIndex, open, syntaxKind]);

    React.useEffect(() => {
      if (!open || !listRef.current) return;
      const el = listRef.current.querySelector(`[data-picker-idx="${activeIndex}"]`);
      if (el instanceof HTMLElement) {
        el.scrollIntoView({ block: "nearest" });
      }
    }, [activeIndex, open]);

    const acceptIndex = React.useCallback(
      (idx: number) => {
        const chosen = items[idx];
        if (!chosen) return false;
        onSelect(chosen.selection);
        return true;
      },
      [items, onSelect]
    );

    React.useImperativeHandle(
      ref,
      () => ({
        moveSelection: (delta: number) => {
          setActiveIndex((prev) => {
            if (items.length === 0) return 0;
            return (prev + delta + items.length) % items.length;
          });
        },
        acceptSelection: () => acceptIndex(activeIndex),
        hasItems: () => items.length > 0,
      }),
      [items.length, activeIndex, acceptIndex]
    );

    const grouped = React.useMemo(() => {
      const sections: Array<{
        group: string;
        entries: Array<{ item: PickerItem; flatIdx: number }>;
      }> = [];
      let curGroup = "";
      items.forEach((item, flatIdx) => {
        if (item.group !== curGroup) {
          curGroup = item.group;
          sections.push({ group: curGroup, entries: [] });
        }
        sections[sections.length - 1].entries.push({ item, flatIdx });
      });
      return sections;
    }, [items]);

    const handlePanelKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
      e.stopPropagation();
      if (e.key === "ArrowDown") {
        e.preventDefault();
        if (items.length > 0) setActiveIndex((prev) => (prev + 1) % items.length);
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        if (items.length > 0) setActiveIndex((prev) => (prev - 1 + items.length) % items.length);
      } else if (e.key === "Enter" || e.key === "Tab") {
        if (items.length > 0) {
          e.preventDefault();
          acceptIndex(activeIndex);
        }
      } else if (e.key === "Escape") {
        e.preventDefault();
        onOpenChange(false);
      }
    };

    const headerTitle = isSlashMode
      ? "/ 快捷指令与内容引用"
      : isAtMode
      ? "@ 选择处理角色"
      : syntaxKind === "wc_arg" || syntaxKind === "wildcard_legacy"
      ? "随机词表补全"
      : syntaxKind === "preset_arg"
      ? "提示词库补全"
      : syntaxKind === "skill_arg"
      ? "快捷指令补全"
      : syntaxKind === "tag_plain"
      ? "标签词典补全"
      : "动态变量补全";

    return (
      <Popover open={open} onOpenChange={onOpenChange}>
        <PopoverAnchor virtualRef={anchorRef} />
        <PopoverContent
          container={portalContainer}
          align="start"
          side="top"
          sideOffset={6}
          onOpenAutoFocus={(e) => {
            if (!isSearchPanel) e.preventDefault();
          }}
          onPointerDown={(e) => e.stopPropagation()}
          onMouseDown={(e) => {
            if (!isSearchPanel) {
              const target = e.target as HTMLElement | null;
              if (!target?.closest("input")) e.preventDefault();
            }
          }}
          onWheel={(e) => e.stopPropagation()}
          className="w-[min(450px,92vw)] p-0 overflow-hidden"
        >
          {/* Header */}
          <div className="flex items-center justify-between gap-2 border-b border-border bg-background px-2.5 py-1.5">
            <span className="flex items-center gap-1.5 text-[11px] font-semibold text-foreground truncate">
              {isAtMode && <AtSign className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />}
              {headerTitle}
            </span>
            <div className="flex items-center gap-1.5">
              {loading && <span className="text-[10px] text-muted-foreground">检索中...</span>}
              <button
                type="button"
                onClick={() => onOpenChange(false)}
                className="rounded p-0.5 text-muted-foreground hover:bg-accent hover:text-foreground"
                aria-label="关闭命令面板"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          {/* Search box for button-opened panels (`slash_panel` or `at_panel`) */}
          {isSearchPanel && (
            <div className="border-b border-border bg-card px-2.5 pt-2 pb-1.5">
              <div className="flex items-center gap-1.5 rounded-md border border-input bg-background px-2">
                <Search className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
                <Input
                  ref={panelSearchRef}
                  value={panelSearch}
                  onChange={(e) => setPanelSearch(e.target.value)}
                  onKeyDown={handlePanelKeyDown}
                  placeholder={
                    mode === "slash_panel"
                      ? "搜索指令、随机词表、历史消息或提示词库..."
                      : "搜索语言模型、图片反推或文本工具..."
                  }
                  className="h-7 border-0 bg-transparent px-1 text-xs shadow-none focus-visible:ring-0"
                />
              </div>
            </div>
          )}

          {/* Category filter segmented bar for `/` Render layer */}
          {isSlashMode && (
            <div className="border-b border-border bg-card px-2.5 py-1.5">
              <div className="inline-flex flex-wrap items-center gap-0.5 rounded-md bg-muted p-0.5">
                {(
                  [
                    ["all", "全部"],
                    ["dynamic", "指令与随机"],
                    ["references", "引用内容"],
                    ["wildcards", "随机词表"],
                  ] as const
                ).map(([key, label]) => (
                  <button
                    key={key}
                    type="button"
                    onClick={() => setSlashTab(key)}
                    className={cn(
                      "rounded px-2 py-0.5 text-[10.5px] font-medium transition-colors duration-150",
                      slashTab === key
                        ? "bg-background text-foreground shadow-xs ring-1 ring-border"
                        : "text-muted-foreground hover:text-foreground"
                    )}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Category filter segmented bar for `@` Process layer */}
          {isAtMode && (
            <div className="border-b border-border bg-card px-2.5 py-1.5">
              <div className="inline-flex flex-wrap items-center gap-0.5 rounded-md bg-muted p-0.5">
                {(
                  [
                    ["all", "全部"],
                    ["llm", "语言模型"],
                    ["tagger", "图片反推"],
                    ["fn", "文本工具"],
                  ] as const
                ).map(([key, label]) => (
                  <button
                    key={key}
                    type="button"
                    onClick={() => setRoleFilter(key)}
                    className={cn(
                      "rounded px-2 py-0.5 text-[10.5px] font-medium transition-colors duration-150",
                      roleFilter === key
                        ? "bg-background text-foreground shadow-xs ring-1 ring-border"
                        : "text-muted-foreground hover:text-foreground"
                    )}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Scrollable Results (fixed height in tag_plain mode + in-place Wiki overlay to prevent jitter) */}
          <div className="relative">
            <div
              ref={listRef}
              onWheel={(e) => e.stopPropagation()}
              className={cn(
                "overflow-y-auto p-1.5 space-y-1",
                syntaxKind === "tag_plain" ? "h-[256px]" : "max-h-[280px]"
              )}
            >
              {grouped.length === 0 ? (
                <div className="flex h-full min-h-[80px] items-center justify-center text-xs text-muted-foreground">
                  {loading ? "正在查询..." : "无匹配项"}
                </div>
              ) : (
                grouped.map((sec) => (
                  <div key={sec.group} className="space-y-0.5">
                    {syntaxKind !== "tag_plain" && (
                      <div className="px-2 pt-1 pb-0.5 text-[11px] font-medium text-muted-foreground">
                        {sec.group}
                      </div>
                    )}
                    {sec.entries.map(({ item, flatIdx }) => {
                      const isFocused = flatIdx === activeIndex;
                      const isTagItem = item.category === "tags" && Boolean(item.tagInfo);
                      return (
                        <button
                          key={item.id}
                          type="button"
                          data-picker-idx={flatIdx}
                          onMouseEnter={() => setActiveIndex(flatIdx)}
                          onClick={() => acceptIndex(flatIdx)}
                          className={cn(
                            "flex w-full items-center justify-between gap-2 rounded-md px-2 py-1.5 text-left transition-colors duration-150",
                            isFocused
                              ? "bg-accent border border-input"
                              : "border border-transparent hover:bg-accent/60"
                          )}
                        >
                          {isTagItem ? (
                            <>
                              <div className="flex min-w-0 flex-1 items-baseline gap-2">
                                <span className="shrink-0 font-mono text-xs font-medium text-foreground">
                                  {item.label}
                                </span>
                                {item.description ? (
                                  <span className="truncate text-xs text-muted-foreground">
                                    {item.description}
                                  </span>
                                ) : item.tagInfo?.aliases ? (
                                  <span className="truncate text-[11px] text-muted-foreground/75">
                                    {item.tagInfo.aliases.split(",").slice(0, 3).join(", ")}
                                  </span>
                                ) : null}
                              </div>
                              {item.meta ? (
                                <span className="shrink-0 text-[10.5px] text-muted-foreground tabular-nums">
                                  {item.meta}
                                </span>
                              ) : null}
                            </>
                          ) : (
                            <>
                              <div className="flex min-w-0 flex-1 items-start gap-2">
                                <span className="mt-0.5 shrink-0">
                                  {categoryIcon(item.category, item)}
                                </span>
                                <div className="min-w-0 flex-1">
                                  <div className="flex items-center gap-1.5">
                                    <span className="truncate text-xs font-medium text-foreground">
                                      {item.label}
                                    </span>
                                  </div>
                                  {item.description ? (
                                    <div className="truncate text-[10.5px] text-muted-foreground">
                                      {item.description}
                                    </div>
                                  ) : null}
                                  {item.previewExpr ? (
                                    <div className="mt-0.5 truncate font-mono text-[10px] text-muted-foreground">
                                      {item.previewExpr}
                                    </div>
                                  ) : null}
                                </div>
                              </div>
                              {item.meta ? (
                                <Badge
                                  variant={item.badgeVariant || "secondary"}
                                  className="shrink-0 px-1.5 py-0 text-[10px]"
                                >
                                  {item.meta}
                                </Badge>
                              ) : null}
                            </>
                          )}
                        </button>
                      );
                    })}
                  </div>
                ))
              )}
            </div>

            {/* In-place Wiki Overlay inside the fixed-height list box (zero outer height shift!) */}
            {syntaxKind === "tag_plain" && wikiExpanded && items[activeIndex]?.tagInfo ? (() => {
              const activeTag = items[activeIndex].tagInfo!;
              const aliasList = (activeTag.aliases || "").split(",").map((s) => s.trim()).filter(Boolean);
              return (
                <div
                  className="absolute inset-0 z-10 flex flex-col bg-card"
                  onMouseDown={(e) => {
                    e.preventDefault();
                    e.stopPropagation();
                  }}
                  onWheel={(e) => e.stopPropagation()}
                >
                  <div className="flex items-center justify-between gap-2 border-b border-border bg-background/80 px-2.5 py-1.5">
                    <div className="flex min-w-0 items-baseline gap-2">
                      <span className="truncate font-mono text-xs font-semibold text-foreground">
                        {activeTag.display || activeTag.name}
                      </span>
                      {activeTag.zh && (
                        <span className="truncate text-xs text-muted-foreground">{activeTag.zh}</span>
                      )}
                    </div>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        setWikiExpanded(false);
                      }}
                      className="inline-flex shrink-0 items-center gap-1 rounded-md border border-input px-1.5 py-0.5 text-[10.5px] text-muted-foreground transition-colors hover:bg-accent hover:text-foreground"
                    >
                      <ArrowLeft className="h-3 w-3" />
                      返回列表
                    </button>
                  </div>
                  <div className="flex-1 space-y-2 overflow-y-auto p-2.5 text-[11px] leading-relaxed">
                    {activeTag.notes && (
                      <p className="m-0 rounded-md border border-border bg-background px-2.5 py-1.5 text-foreground">
                        {activeTag.notes}
                      </p>
                    )}
                    {aliasList.length > 0 && (
                      <p className="m-0 text-[10.5px] text-muted-foreground break-words">
                        别名：{aliasList.slice(0, 12).join(" · ")}
                      </p>
                    )}
                    {activeTag.wiki_text && (
                      <p className="m-0 text-muted-foreground whitespace-pre-wrap break-words">
                        {activeTag.wiki_text}
                      </p>
                    )}
                  </div>
                </div>
              );
            })() : null}
          </div>

          {/* Fixed-height Quick-Inspect Bar (always 40px tall in tag_plain mode — zero vertical jitter!) */}
          {syntaxKind === "tag_plain" ? (() => {
            const activeTag = items[activeIndex]?.tagInfo;
            if (!activeTag) {
              return (
                <div className="flex h-10 items-center border-t border-border bg-card px-2.5 text-[11px] text-muted-foreground">
                  输入英文前缀、别名或中文关键词快速检索
                </div>
              );
            }
            const wikiUrl = buildDanbooruWikiUrl(activeTag);
            const hasDetail = Boolean(activeTag.wiki_text?.trim() || activeTag.notes?.trim());
            const noteText = activeTag.notes?.trim() || "";
            const aliasPreview = !noteText && activeTag.aliases
              ? activeTag.aliases.split(",").filter(Boolean).slice(0, 5).join(" · ")
              : "";
            const summaryText = noteText || (aliasPreview ? `别名：${aliasPreview}` : `${activeTag.name}${activeTag.zh ? ` · ${activeTag.zh}` : ""}`);
            return (
              <div
                className="flex h-10 items-center justify-between gap-2 border-t border-border bg-card px-2.5"
                onMouseDown={(e) => {
                  e.preventDefault();
                  e.stopPropagation();
                }}
              >
                <p
                  title={summaryText}
                  className={cn(
                    "m-0 min-w-0 flex-1 truncate text-[11px]",
                    noteText ? "text-foreground/90" : "text-muted-foreground"
                  )}
                >
                  {summaryText}
                </p>
                <div className="flex shrink-0 items-center gap-1">
                  {hasDetail && (
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        setWikiExpanded((prev) => !prev);
                      }}
                      className={cn(
                        "inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-[10.5px] font-medium transition-colors duration-150",
                        wikiExpanded
                          ? "border-input bg-accent text-foreground"
                          : "border-input bg-transparent text-muted-foreground hover:bg-accent hover:text-foreground"
                      )}
                    >
                      <BookOpen className="h-3 w-3" />
                      Wiki
                    </button>
                  )}
                  <a
                    href={wikiUrl}
                    target="_blank"
                    rel="noopener noreferrer"
                    onClick={(e) => e.stopPropagation()}
                    title={`在 Danbooru 打开 ${activeTag.name} Wiki`}
                    className="inline-flex items-center gap-1 rounded-md border border-input bg-transparent px-1.5 py-0.5 text-[10.5px] font-medium text-muted-foreground transition-colors duration-150 hover:bg-accent hover:text-foreground"
                  >
                    Danbooru
                    <ExternalLink className="h-3 w-3" />
                  </a>
                </div>
              </div>
            );
          })() : null}

          {/* Footer hint */}
          <div className="flex items-center justify-between border-t border-border bg-background px-2.5 py-1 text-[10px] text-muted-foreground">
            <span>
              ↑↓ 选择 · Enter {isAtMode ? "添加角色" : "插入"} · Esc 关闭
              {(isSlashMode || (mode === "syntax" && syntaxKind !== "tag_plain")) && (
                <span className="ml-1.5 opacity-65">（发送时自动展开）</span>
              )}
            </span>
            <span>{items.length} 项</span>
          </div>
        </PopoverContent>
      </Popover>
    );
  }
);
CommandPickerPopover.displayName = "CommandPickerPopover";
