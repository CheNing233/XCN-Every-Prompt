import { useCallback, useEffect, useId, useRef, useState, type FormEvent } from "react";
import { Plus, RefreshCw, Save, Trash2, Zap } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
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
import { Switch } from "@/components/ui/switch";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";
import {
  showToast,
  xcnApi,
  type CustomPythonProcessorInfo,
  type ProcessorSpecInfo,
  type RuleEntry,
  type RuleSetItem,
  type XcnConfig,
} from "@/lib/api";
import { cn } from "@/lib/utils";

import { notifyConfigSaved, SkillsSubTab } from "./SkillsSubTab";

type ExtensionSubTab = "rules" | "skills" | "fn";

export interface ExtensionsTabProps {
  active: boolean;
  subTab?: ExtensionSubTab;
  onSubTabChange?: (sub: ExtensionSubTab) => void;
  portalContainer?: HTMLElement | null;
  config?: XcnConfig | null;
  onConfigSaved: () => Promise<void> | void;
}

const FIELD_CLASS = "grid min-w-0 gap-1.5 text-xs text-muted-foreground";
const PANEL_CLASS = "min-w-0 rounded-xl border border-border bg-card";
const TAB_TRIGGER_CLASS = "shrink-0";

function errorMessage(error: unknown) {
  return error instanceof Error ? error.message : String(error);
}

export function ExtensionsTab({
  active, subTab, onSubTabChange, portalContainer, config, onConfigSaved,
}: ExtensionsTabProps) {
  const [localTab, setLocalTab] = useState<ExtensionSubTab>("rules");
  const currentSub = subTab ?? localTab;

  function changeTab(value: string) {
    if (value === "rules" || value === "skills" || value === "fn") {
      if (subTab === undefined) setLocalTab(value);
      onSubTabChange?.(value);
    }
  }

  return (
    <Tabs value={currentSub} onValueChange={changeTab} activationMode="manual" className="min-w-0 text-foreground">
      <div className="sticky -top-4 z-10 -mx-4 -mt-4 mb-3 border-b border-border bg-background/95 px-4 pt-3 pb-2.5 backdrop-blur-xs">
        <TabsList aria-label="规则与工具" className="w-fit max-w-full flex-wrap">
          <TabsTrigger value="rules" className={TAB_TRIGGER_CLASS}>清洗规则</TabsTrigger>
          <TabsTrigger value="skills" className={TAB_TRIGGER_CLASS}>指令模板</TabsTrigger>
          <TabsTrigger value="fn" className={TAB_TRIGGER_CLASS}>文本工具</TabsTrigger>
        </TabsList>
      </div>
      <TabsContent value="rules" forceMount hidden={currentSub !== "rules"} className="mt-0 min-w-0">
        <RuleSetsEditor active={active && currentSub === "rules"} portalContainer={portalContainer} onConfigSaved={onConfigSaved} />
      </TabsContent>
      <TabsContent value="skills" forceMount hidden={currentSub !== "skills"} className="mt-0 min-w-0">
        <SkillsSubTab active={active && currentSub === "skills"} onConfigSaved={onConfigSaved} />
      </TabsContent>
      <TabsContent value="fn" forceMount hidden={currentSub !== "fn"} className="mt-0 min-w-0">
        <FnProcessorsTab active={active && currentSub === "fn"} config={config} onConfigSaved={onConfigSaved} />
      </TabsContent>
    </Tabs>
  );
}

type RuleSetsEditorProps = Pick<ExtensionsTabProps, "active" | "portalContainer" | "onConfigSaved">;
type RuleAction = "save" | "delete";

const NEW_RULE_SET = "__new__";
const EMPTY_RULE_SET: RuleSetItem = {
  name: "新建规则集",
  description: "",
  deduplicate: true,
  normalize_commas: true,
  expose_as_role: false,
  rules: [],
};
const RULE_MODES = [
  ["replace_tag", "整词替换"],
  ["exclude_tag", "整词屏蔽"],
  ["replace_text", "子串替换"],
  ["regex", "正则替换"],
] as const;

function normalizeRule(rule: RuleEntry) {
  const mode = String(rule.mode || rule.type || "replace_tag");
  const find = String(rule.find ?? rule.pattern ?? "");
  const replace = String(rule.replace ?? rule.replacement ?? "");
  return { ...rule, type: mode, mode, find, replace, enabled: rule.enabled !== false };
}

function RuleSetsEditor({ active, portalContainer, onConfigSaved }: RuleSetsEditorProps) {
  const [ruleSets, setRuleSets] = useState<RuleSetItem[]>([]);
  const [rulesDir, setRulesDir] = useState("resources/rules/");
  const [selectedId, setSelectedId] = useState<number>();
  const [draft, setDraft] = useState<RuleSetItem | null>(null);
  const [revision, setRevision] = useState(0);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState("");
  const [actionError, setActionError] = useState("");
  const [pending, setPending] = useState<RuleAction | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<RuleSetItem | null>(null);
  const deleteTrigger = useRef<HTMLButtonElement>(null);
  const formId = useId();

  useEffect(() => {
    if (!active) return;
    let ignore = false;
    setLoading(true);
    setLoadError("");
    void xcnApi.listRules()
      .then(({ items, rules_dir }) => {
        if (!ignore) {
          setRuleSets(items ?? []);
          if (rules_dir) setRulesDir(rules_dir);
        }
      })
      .catch((error: unknown) => {
        if (!ignore) setLoadError(errorMessage(error));
      })
      .finally(() => {
        if (!ignore) setLoading(false);
      });
    return () => { ignore = true; };
  }, [active, revision]);

  const selected = ruleSets.find((item) => item.id === selectedId) ?? ruleSets[0];
  const current = draft ?? selected ?? EMPTY_RULE_SET;
  const saved = current.id == null ? undefined : ruleSets.find((item) => item.id === current.id);
  const savedRole = current.expose_as_role && saved?.expose_as_role ? saved : null;
  const busy = loading || pending !== null || Boolean(loadError);

  function selectRuleSet(value: string) {
    setSelectedId(value === NEW_RULE_SET ? undefined : Number(value));
    setDraft(value === NEW_RULE_SET ? EMPTY_RULE_SET : null);
    setActionError("");
  }

  function updateDraft(patch: Partial<RuleSetItem>) {
    setDraft((previous) => ({ ...(previous ?? current), ...patch }));
  }

  function updateRule(index: number, patch: Partial<RuleEntry>) {
    updateDraft({
      rules: current.rules.map((rule, position) => position === index ? { ...normalizeRule(rule), ...patch } : rule),
    });
  }

  async function runRuleAction(action: RuleAction, perform: () => Promise<string>) {
    if (busy) return;
    setPending(action);
    setActionError("");
    try {
      const message = await perform();
      setRevision((value) => value + 1);
      showToast(message);
      await notifyConfigSaved(onConfigSaved).catch((error: unknown) => {
        showToast(`刷新角色目录失败 · ${errorMessage(error)}`, true);
      });
    } catch (error) {
      setActionError(errorMessage(error));
    } finally {
      setPending(null);
    }
  }

  function saveRuleSet(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void runRuleAction("save", async () => {
      const name = current.name.trim() || "Rule Set";
      if (ruleSets.some((item) => item.name === name && item.id !== current.id)) {
        throw new Error("规则集名称已存在");
      }
      const { item } = await xcnApi.saveRuleSet({
        ...current,
        name,
        expose_as_role: current.expose_as_role ?? false,
        rules: current.rules.map(normalizeRule),
      });
      setRuleSets((items) => [item, ...items.filter((entry) => entry.id !== item.id)]);
      setSelectedId(item.id);
      setDraft(null);
      return `已保存规则集「${item.name}」`;
    });
  }

  function deleteRuleSet() {
    const id = deleteTarget?.id;
    if (id == null) return;
    void runRuleAction("delete", async () => {
      await xcnApi.deleteRuleSet(id);
      setRuleSets((items) => items.filter((item) => item.id !== id));
      setSelectedId(undefined);
      setDraft(null);
      setDeleteTarget(null);
      return "已删除规则集";
    });
  }

  function closeDeleteDialog() {
    if (pending !== null) return;
    setDeleteTarget(null);
    setActionError("");
  }

  return (
    <>
      <div className={cn(PANEL_CLASS, "mb-3 flex flex-wrap items-center justify-between gap-2 px-3 py-2 text-xs text-muted-foreground")}>
        <p className="m-0 min-w-0">
          本地规则目录 <code className="break-all font-mono text-foreground">{rulesDir}</code>
        </p>
        <span>每个规则集对应一个独立 <code>.json</code> 文件，支持双向实时同步</span>
      </div>
      <form onSubmit={saveRuleSet} className={cn(PANEL_CLASS, "grid gap-3 p-3 sm:p-4")} aria-busy={loading || pending !== null}>
        <div className="flex flex-wrap items-end justify-between gap-2 border-b border-border pb-3">
          <div className={cn(FIELD_CLASS, "max-w-full")}>
            <label htmlFor={`${formId}-rule-set`}>选择规则集</label>
            <Select
              value={current.id == null ? NEW_RULE_SET : String(current.id)}
              disabled={busy}
              onValueChange={selectRuleSet}
            >
              <SelectTrigger id={`${formId}-rule-set`} className="w-full min-w-36 sm:w-48"><SelectValue /></SelectTrigger>
              <SelectContent container={portalContainer}>
                <SelectGroup>
                  {current.id == null && <SelectItem value={NEW_RULE_SET}>未保存的规则集</SelectItem>}
                  {ruleSets.map((item) => item.id != null && (
                    <SelectItem key={item.id} value={String(item.id)}>{item.name}</SelectItem>
                  ))}
                </SelectGroup>
              </SelectContent>
            </Select>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Button size="sm" disabled={busy} onClick={() => selectRuleSet(NEW_RULE_SET)}>
              <Plus aria-hidden="true" data-icon="inline-start" className="size-3.5" /> 新建规则
            </Button>
            <Button
              ref={deleteTrigger}
              size="sm"
              variant="destructive"
              disabled={busy || saved === undefined}
              onClick={() => {
                setActionError("");
                setDeleteTarget(saved ?? null);
              }}
            >
              <Trash2 aria-hidden="true" data-icon="inline-start" className="size-3.5" /> 删除规则
            </Button>
          </div>
        </div>
        {loadError && (
          <div className="grid justify-items-start gap-2 text-xs">
            <p role="alert" className="text-destructive">加载规则集失败 · {loadError}</p>
            <Button size="sm" onClick={() => setRevision((value) => value + 1)}>重试</Button>
          </div>
        )}
        <fieldset disabled={busy} className="grid min-w-0 gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <div className={cn(FIELD_CLASS, "min-w-40 flex-1")}>
              <label htmlFor={`${formId}-name`}>规则集名称</label>
              <Input id={`${formId}-name`} value={current.name} onChange={(event) => updateDraft({ name: event.target.value })} />
            </div>
            <label className="flex min-h-8 items-center gap-2 text-xs">
              <Checkbox checked={current.deduplicate} disabled={busy}
                onCheckedChange={(checked) => updateDraft({ deduplicate: checked === true })} />
              自动标签去重
            </label>
          </div>
          <div className="grid gap-1.5 rounded-lg border border-border/80 bg-secondary/45 px-3 py-2.5">
            <div className="flex flex-wrap items-center gap-2">
              <Switch
                id={`${formId}-expose`}
                checked={current.expose_as_role ?? false}
                disabled={busy}
                aria-describedby={current.expose_as_role ? `${formId}-expose-hint` : undefined}
                onCheckedChange={(expose_as_role) => updateDraft({ expose_as_role })}
              />
              <label htmlFor={`${formId}-expose`} className="text-xs font-medium text-foreground">允许在对话中 @ 调用</label>
              {savedRole && <Badge variant="success" className="font-mono text-[10.5px]">@{savedRole.name}</Badge>}
            </div>
            {current.expose_as_role && (
              <p id={`${formId}-expose-hint`} className="min-w-0 text-xs break-words text-muted-foreground">
                {savedRole ? <>在会话中输入 <code>@{savedRole.name}</code> 即可调用，不占用显存</> : "保存后可在会话中通过 @ 名称直接调用，不占用显存"}
              </p>
            )}
          </div>
          <div className="grid gap-2">
            {current.rules.length === 0 && (
              <div className="rounded-lg border border-dashed border-border bg-background px-3 py-4 text-center text-xs text-muted-foreground">
                暂无规则行，点击下方「添加规则行」创建整词替换、屏蔽或正则清洗规则。
              </div>
            )}
            {current.rules.map((storedRule, index) => {
              const rule = normalizeRule(storedRule);
              const rowId = `${formId}-rule-${index}`;
              return (
                <div key={rule.id ?? index} className="flex flex-wrap items-end gap-2 rounded-lg border border-border/80 bg-secondary/45 p-2.5">
                  <label className="flex min-h-8 items-center gap-1.5 text-xs text-muted-foreground">
                    <Checkbox checked={rule.enabled} disabled={busy} aria-label={`启用规则 ${index + 1}`}
                      onCheckedChange={(checked) => updateRule(index, { enabled: checked === true })} />
                    启用
                  </label>
                  <div className={FIELD_CLASS}>
                    <label htmlFor={`${rowId}-mode`}>模式</label>
                    <Select value={rule.mode} disabled={busy} onValueChange={(mode) => updateRule(index, { mode })}>
                      <SelectTrigger id={`${rowId}-mode`} className="w-32"><SelectValue /></SelectTrigger>
                      <SelectContent container={portalContainer}>
                        <SelectGroup>
                          {RULE_MODES.map(([value, label]) => <SelectItem key={value} value={value}>{label}</SelectItem>)}
                          {!RULE_MODES.some(([value]) => value === rule.mode) && <SelectItem value={rule.mode}>{rule.mode}</SelectItem>}
                        </SelectGroup>
                      </SelectContent>
                    </Select>
                  </div>
                  <div className={cn(FIELD_CLASS, "min-w-32 flex-1")}>
                    <label htmlFor={`${rowId}-find`}>查找</label>
                    <Input id={`${rowId}-find`} value={rule.find} onChange={(event) => updateRule(index, { find: event.target.value })} />
                  </div>
                  <div className={cn(FIELD_CLASS, "min-w-32 flex-1")}>
                    <label htmlFor={`${rowId}-replace`}>替换为</label>
                    <Input id={`${rowId}-replace`} disabled={rule.mode === "exclude_tag"} value={rule.replace}
                      onChange={(event) => updateRule(index, { replace: event.target.value })} />
                  </div>
                  <Button size="icon" variant="destructive" aria-label={`删除规则 ${index + 1}`}
                    onClick={() => updateDraft({ rules: current.rules.filter((_, position) => position !== index) })}>
                    <Trash2 aria-hidden="true" className="size-3.5" />
                  </Button>
                </div>
              );
            })}
          </div>
        </fieldset>
        {actionError && !deleteTarget && <p role="alert" className="text-xs text-destructive">{actionError}</p>}
        <div className="flex flex-wrap justify-between gap-2 border-t border-border pt-3">
          <Button size="sm" disabled={busy} onClick={() => updateDraft({ rules: [...current.rules, normalizeRule({ type: "replace_tag" })] })}>
            <Plus aria-hidden="true" data-icon="inline-start" className="size-3.5" /> 添加条目
          </Button>
          <Button type="submit" variant="default" size="sm" disabled={busy}>
            <Save aria-hidden="true" data-icon="inline-start" className="size-3.5" /> {pending === "save" ? "保存中…" : "保存规则"}
          </Button>
        </div>
      </form>
      <Dialog open={active && deleteTarget !== null} onOpenChange={(open) => { if (!open) closeDeleteDialog(); }}>
        <DialogContent container={portalContainer} hideClose className="w-[calc(100%_-_2rem)]" onCloseAutoFocus={(event) => {
          event.preventDefault();
          deleteTrigger.current?.focus();
        }}>
          <DialogHeader>
            <DialogTitle>删除规则集</DialogTitle>
            <DialogDescription>确认删除「{deleteTarget?.name}」？</DialogDescription>
          </DialogHeader>
          {actionError && <p role="alert" className="text-xs text-destructive">{actionError}</p>}
          <DialogFooter>
            <Button disabled={pending !== null} onClick={closeDeleteDialog}>取消</Button>
            <Button variant="destructive" disabled={busy} onClick={deleteRuleSet}>
              {pending === "delete" ? "正在删除…" : "确认删除"}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  );
}

const FN_GROUPS = [
  ["builtin", "内置工具"],
  ["rule_set", "清洗规则工具"],
  ["python_file", "本地脚本工具"],
] as const;
const DEFAULT_PROCESSORS_DIR = "resources/processors/";
const TEXT_FN_CONTRACT = {
  badge_protocol: "FN",
  text_input: "required",
  image_input: "none",
  image_cardinality: "merge_all",
  context_policy: "single_turn",
  invocation: "active",
  replayable: true,
  output_modalities: ["text"],
} satisfies Partial<ProcessorSpecInfo>;

type FnSource = (typeof FN_GROUPS)[number][0];
type ProcessorList = Awaited<ReturnType<typeof xcnApi.listProcessors>>;
type FnTestResult = Awaited<ReturnType<typeof xcnApi.testFnProcessor>>;
type FnTabProps = Pick<ExtensionsTabProps, "active" | "config" | "onConfigSaved">;
type FnEntry = {
  key: string;
  id: string;
  name: string;
  source: FnSource;
  enabled?: boolean;
  spec?: ProcessorSpecInfo;
  file?: CustomPythonProcessorInfo;
};
type FnCatalog = { directory: string; entries: FnEntry[] };

function asFnId(id: string) {
  const value = id.trim();
  return value.startsWith("fn:") ? value : `fn:${value}`;
}

function buildFnCatalog(response: ProcessorList, rules: RuleSetItem[]): FnCatalog {
  const files = response.custom_python_processors ?? response.custom_python ?? [];
  const fileIds = new Set(files.map((file) => asFnId(file.id)));
  const disabledIds = new Set(
    ("disabled_fn_ids" in response && Array.isArray(response.disabled_fn_ids) ? response.disabled_fn_ids : [])
      .filter((id): id is string => typeof id === "string")
      .map(asFnId),
  );
  const specs = new Map<string, ProcessorSpecInfo>();
  for (const spec of [...(response.processors ?? []), ...(response.items ?? [])]) {
    if (spec.badge_protocol === "FN" || spec.id.startsWith("fn:")) specs.set(asFnId(spec.id), spec);
  }

  // Active-only catalogs omit disabled built-ins and exposed rule sets.
  function addMissingSpec(id: string, display_name: string, source: "builtin" | "rule_set") {
    if (!specs.has(id)) {
      specs.set(id, { ...TEXT_FN_CONTRACT, id, display_name, source, enabled: false });
    }
  }
  addMissingSpec("fn:tag_cleanup", "标签清洗去重", "builtin");
  addMissingSpec("fn:extract_tags", "提取规范标签", "builtin");
  for (const rule of rules) {
    if (rule.expose_as_role && rule.id != null) addMissingSpec(`fn:rule_${rule.id}`, rule.name, "rule_set");
  }

  const entries: FnEntry[] = [];
  for (const [id, spec] of specs) {
    let source: FnSource = "builtin";
    if (spec.source === "rule_set" || id.startsWith("fn:rule_")) source = "rule_set";
    if (spec.source === "python_file" || spec.filename || id.startsWith("fn:py_")) source = "python_file";
    if (source === "python_file" && fileIds.has(id)) continue;
    entries.push({ key: id, id, source, name: spec.display_name || id, spec, enabled: disabledIds.has(id) ? false : spec.enabled });
  }
  for (const file of files) {
    const id = asFnId(file.id);
    const spec = file.status === "ok" ? file.spec ?? specs.get(id) : undefined;
    entries.push({
      key: `file:${file.path || file.filename}`,
      id,
      source: "python_file",
      name: spec?.display_name || file.filename || id,
      spec,
      enabled: file.enabled && !disabledIds.has(id),
      file,
    });
  }

  const directory = "processors_dir" in response && typeof response.processors_dir === "string"
    ? response.processors_dir
    : response.custom_dir;
  return { directory: directory || DEFAULT_PROCESSORS_DIR, entries };
}

function FnStatusBadge({ entry, enabled }: { entry: FnEntry; enabled: boolean }) {
  if (entry.file?.status === "error") return <Badge variant="destructive">加载报错</Badge>;
  return enabled ? (
    <span className="inline-flex items-center gap-1.5 text-[11px] text-muted-foreground">
      <span className="h-1.5 w-1.5 rounded-full bg-success" aria-hidden="true" />
      正常
    </span>
  ) : (
    <span className="text-[11px] text-muted-foreground/75">已停用</span>
  );
}

function FnProcessorsTab({ active, config, onConfigSaved }: FnTabProps) {
  const [catalog, setCatalog] = useState<FnCatalog | null>(null);
  const [selectedKey, setSelectedKey] = useState("");
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState("");
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState("");
  const scanVersion = useRef(0);

  const scan = useCallback(async (refreshRoles = false) => {
    const version = ++scanVersion.current;
    setLoading(true);
    setLoadError("");
    try {
      const [response, rules] = await Promise.all([
        xcnApi.listProcessors(),
        xcnApi.listRules().then(({ items }) => items ?? []).catch((): RuleSetItem[] => []),
      ]);
      if (version === scanVersion.current) setCatalog(buildFnCatalog(response, rules));
      if (refreshRoles) {
        await notifyConfigSaved(onConfigSaved).catch((error: unknown) => {
          showToast(`刷新角色目录失败 · ${errorMessage(error)}`, true);
        });
      }
    } catch (error) {
      if (version === scanVersion.current) setLoadError(errorMessage(error));
    } finally {
      if (version === scanVersion.current) setLoading(false);
    }
  }, [onConfigSaved]);

  useEffect(() => {
    if (!active) return;
    void scan();
    return () => { ++scanVersion.current; };
  }, [active, scan]);

  const entries = catalog?.entries ?? [];
  const selected = entries.find((entry) => entry.key === selectedKey) ?? entries[0];
  const disabledIds = new Set((config?.roles?.disabled_fn_ids ?? []).map(asFnId));
  const isEnabled = (entry: FnEntry) => entry.enabled ?? !disabledIds.has(entry.id);
  const busy = loading || saving;

  async function toggleProcessor(entry: FnEntry, enabled: boolean) {
    if (busy) return;
    setSaving(true);
    setSaveError("");
    try {
      const { config: latest } = await xcnApi.getConfig();
      const otherIds = (latest.roles?.disabled_fn_ids ?? []).filter((id) => asFnId(id) !== entry.id);
      await xcnApi.saveConfig({ roles: { disabled_fn_ids: enabled ? otherIds : [...otherIds, entry.id] } });
      ++scanVersion.current;
      setLoading(false);
      setCatalog((previous) => previous && {
        ...previous,
        entries: previous.entries.map((item) => item.id === entry.id ? { ...item, enabled } : item),
      });
      await notifyConfigSaved(onConfigSaved).catch((error: unknown) => {
        setSaveError(`启用状态已保存，刷新角色目录失败 · ${errorMessage(error)}`);
      });
    } catch (error) {
      setSaveError(errorMessage(error));
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="grid min-w-0 gap-3">
      <section className={cn(PANEL_CLASS, "grid gap-2 p-3 sm:p-4")}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="grid min-w-0 gap-1.5">
            <h2 className="m-0 text-sm font-semibold text-foreground">本地脚本目录</h2>
            <code className="w-fit max-w-full min-w-0 rounded-md border border-border bg-background px-2 py-1 font-mono text-[11px] wrap-anywhere text-muted-foreground">
              {catalog?.directory ?? DEFAULT_PROCESSORS_DIR}
            </code>
          </div>
          <Button size="sm" disabled={busy} onClick={() => void scan(true)}>
            <RefreshCw aria-hidden="true" data-icon="inline-start" className="size-3.5" />
            {loading ? "扫描中…" : "重新扫描"}
          </Button>
        </div>
        <p className="text-xs leading-relaxed text-muted-foreground">
          将自定义 Python 处理脚本放入上述目录后，点击「重新扫描」即可在对话中通过 @ 调用。
        </p>
        {loadError && <p role="alert" className="text-xs wrap-anywhere text-destructive">加载工具列表失败 · {loadError}</p>}
        {saveError && <p role="alert" className="text-xs wrap-anywhere text-destructive">更新工具状态失败 · {saveError}</p>}
      </section>

      {!catalog && loading && (
        <div className={cn(PANEL_CLASS, "px-4 py-8 text-center text-xs text-muted-foreground")}>
          正在扫描文本工具...
        </div>
      )}

      {catalog && (
        <div className="grid min-w-0 items-start gap-3 md:grid-cols-[256px_minmax(0,1fr)] lg:grid-cols-[290px_minmax(0,1fr)]">
          <aside className={cn(PANEL_CLASS, "flex min-h-0 flex-col")} aria-label="文本工具列表" aria-busy={loading}>
            <div className="flex max-h-[min(38vh,18rem)] flex-col gap-3 overflow-y-auto overflow-x-hidden p-2 [scrollbar-gutter:stable] md:max-h-[clamp(14rem,58vh,36rem)]">
              {FN_GROUPS.map(([source, label]) => {
                const group = entries.filter((entry) => entry.source === source);
                return (
                  <section key={source} className="flex shrink-0 flex-col gap-1">
                    <h3 className="m-0 px-2.5 py-1 text-xs font-medium text-muted-foreground">{label}</h3>
                    {group.length === 0 && <p className="px-2.5 py-1 text-xs text-muted-foreground">暂无工具</p>}
                    {group.map((entry) => {
                      const filename = entry.file?.filename ?? entry.spec?.filename;
                      return (
                        <Button
                          key={entry.key}
                          variant="ghost"
                          aria-pressed={entry.key === selected?.key}
                          disabled={saving}
                          className={cn(
                            "grid h-auto min-h-11 w-full min-w-0 grid-cols-[minmax(0,1fr)_auto] gap-2 border border-transparent px-2.5 py-1.5 text-left text-foreground hover:bg-accent/60",
                            entry.key === selected?.key && "border-input bg-accent",
                          )}
                          onClick={() => { setSelectedKey(entry.key); setSaveError(""); }}
                        >
                          <span className="grid min-w-0 gap-0.5">
                            <span className="truncate" title={entry.name}>{entry.name}</span>
                            <span className="truncate font-mono text-[10.5px] text-muted-foreground" title={filename || entry.id}>
                              {filename || entry.id}
                            </span>
                          </span>
                          <FnStatusBadge entry={entry} enabled={isEnabled(entry)} />
                        </Button>
                      );
                    })}
                  </section>
                );
              })}
            </div>
          </aside>
          {selected && (
            <FnDetails
              key={selected.key}
              entry={selected}
              enabled={isEnabled(selected)}
              busy={busy}
              onEnabledChange={(enabled) => void toggleProcessor(selected, enabled)}
            />
          )}
        </div>
      )}
    </div>
  );
}

const INPUT_LABELS = { required: "必填", optional: "可选", none: "无" };
const CONTEXT_LABELS = { multi_turn: "多轮对话", single_turn: "单轮模式", optional: "可选上下文" };
const IMAGE_LABELS = { merge_all: "合并多图", take_first: "仅取首张", take_last: "仅取末张", strict_one: "限定单图" };

function FnDetails({
  entry, enabled, busy, onEnabledChange,
}: {
  entry: FnEntry;
  enabled: boolean;
  busy: boolean;
  onEnabledChange: (enabled: boolean) => void;
}) {
  const [sample, setSample] = useState("masterpiece, blue sky, blue sky");
  const [testing, setTesting] = useState(false);
  const [result, setResult] = useState<FnTestResult | null>(null);
  const [testError, setTestError] = useState("");
  const formId = useId();
  const { spec, file } = entry;
  const filename = file?.path || file?.filename || spec?.filename;
  const failed = file?.status === "error";
  const sourceLabel = FN_GROUPS.find(([source]) => entry.source === source)?.[1];
  const canTest = !busy && !testing && !failed && (spec?.text_input !== "required" || Boolean(sample.trim()));
  const axes = spec ? [
    ["支持输入", `文本${INPUT_LABELS[spec.text_input]} · 图片${INPUT_LABELS[spec.image_input]} · ${IMAGE_LABELS[spec.image_cardinality]}`],
    ["对话模式", CONTEXT_LABELS[spec.context_policy]],
    ["运行方式", `${spec.invocation === "active" ? "主动调用" : "被动接入"} · ${spec.replayable ? "支持重算" : "不可重算"}`],
    ["输出类型", spec.output_modalities.map((kind) => kind === "text" ? "文本" : "图片").join(" / ") || "无"],
  ] : [];

  async function runSample(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!canTest) return;
    setTesting(true);
    setResult(null);
    setTestError("");
    try {
      setResult(await xcnApi.testFnProcessor({ fn_id: entry.id, text: sample }));
    } catch (error) {
      setTestError(errorMessage(error));
    } finally {
      setTesting(false);
    }
  }

  return (
    <section className={cn(PANEL_CLASS, "grid gap-3 p-3 sm:p-4")} aria-labelledby={`${formId}-heading`}>
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-3">
        <div className="flex min-w-0 items-center gap-2">
          <Badge variant="secondary" className="shrink-0 text-[10px]">工具</Badge>
          <h2 id={`${formId}-heading`} className="m-0 min-w-0 text-sm font-semibold wrap-anywhere text-foreground">{entry.name}</h2>
          {failed && <Badge variant="destructive" className="shrink-0 text-[10px]">加载报错</Badge>}
        </div>
        <div className="flex items-center gap-2">
          <Switch id={`${formId}-enabled`} checked={failed ? false : enabled} disabled={busy || testing || failed} onCheckedChange={onEnabledChange} />
          <label htmlFor={`${formId}-enabled`} className="text-xs text-foreground">启用工具</label>
        </div>
      </div>
      <dl className="m-0 grid min-w-0 gap-2 text-xs sm:grid-cols-2">
        <div className="min-w-0">
          <dt className="text-muted-foreground">Role ID</dt>
          <dd className="mx-0 mt-1 font-mono wrap-anywhere">{entry.id}</dd>
        </div>
        <div className="min-w-0">
          <dt className="text-muted-foreground">来源</dt>
          <dd className="mx-0 mt-1">{sourceLabel}</dd>
        </div>
        {filename && (
          <div className="min-w-0 sm:col-span-2">
            <dt className="text-muted-foreground">文件路径</dt>
            <dd className="mx-0 mt-1 font-mono wrap-anywhere">{filename}</dd>
          </div>
        )}
      </dl>
      {failed && (
        <p role="alert" className="rounded-lg border border-destructive/35 bg-destructive/10 p-3 text-xs wrap-anywhere whitespace-pre-wrap text-destructive">
          加载报错 · {file.error || "无法加载此脚本"}
        </p>
      )}

      <section className="grid gap-2 border-t border-border pt-3">
        <h3 className="m-0 text-xs font-semibold text-foreground">能力说明</h3>
        {spec ? (
          <dl className="m-0 grid min-w-0 gap-3 rounded-lg border border-border/80 bg-secondary/45 p-3 text-xs sm:grid-cols-2">
            {axes.map(([label, value]) => (
              <div className="min-w-0" key={label}>
                <dt className="text-[11px] text-muted-foreground">{label}</dt>
                <dd className="mx-0 mt-1 font-medium text-foreground">{value}</dd>
              </div>
            ))}
          </dl>
        ) : <p className="text-xs text-muted-foreground">暂无能力说明。</p>}
      </section>

      <form onSubmit={(event) => void runSample(event)} className="grid min-w-0 gap-2 border-t border-border pt-3" aria-busy={testing}>
        <div className={FIELD_CLASS}>
          <label htmlFor={`${formId}-sample`}>测试文本</label>
          <Textarea
            id={`${formId}-sample`}
            value={sample}
            rows={4}
            disabled={busy || testing || failed}
            className="resize-y font-mono"
            onChange={(event) => {
              setSample(event.target.value);
              setResult(null);
              setTestError("");
            }}
          />
        </div>
        <Button type="submit" variant="default" size="sm" disabled={!canTest} className="justify-self-start">
          <Zap aria-hidden="true" data-icon="inline-start" className="size-3.5" /> {testing ? "运行中…" : "测试运行"}
        </Button>
        {testError && <p role="alert" className="text-xs wrap-anywhere text-destructive">{testError}</p>}
        {result && (
          <div role="status" className="grid min-w-0 gap-2 rounded-lg border border-border/80 bg-secondary/45 p-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="m-0 text-xs font-semibold text-foreground">输出结果</h3>
              {typeof result.elapsed_ms === "number" && (
                <Badge variant="outline" className="tabular-nums">{result.elapsed_ms} ms</Badge>
              )}
            </div>
            <pre className="m-0 max-h-56 overflow-y-auto overflow-x-hidden rounded-md border border-border bg-background p-2.5 font-mono text-xs wrap-anywhere whitespace-pre-wrap text-foreground [scrollbar-gutter:stable]">
              {(result.output_text ?? result.result ?? result.text) || "（空文本）"}
            </pre>
            {typeof result.notice === "string" && result.notice && (
              <p className="text-xs wrap-anywhere whitespace-pre-wrap text-muted-foreground">提示 · {result.notice}</p>
            )}
          </div>
        )}
      </form>
    </section>
  );
}
