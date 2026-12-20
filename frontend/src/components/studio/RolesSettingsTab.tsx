import { useCallback, useEffect, useId, useRef, useState, type ReactNode } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  Copy,
  Cpu,
  DownloadCloud,
  Eye,
  GitBranch,
  HardDrive,
  ImagePlus,
  Loader2,
  Plus,
  RefreshCw,
  RotateCw,
  Save,
  ScanSearch,
  Trash2,
  Wrench,
  X,
  Zap,
} from "lucide-react";

import { buildMcpStdioConfig, copyExternalAccessText, getMcpRoleToken } from "@/components/node/ExternalAccessPopover";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";
import {
  showToast,
  xcnApi,
  type ConfigResponse,
  type LifecycleStatus,
  type LlamaServerInstallState,
  type LlamaServerStatus,
  type LlmModelInfo,
  type LlmProfile,
  type McpRoleConfig,
  type McpToolInfo,
  type PluginDirectoriesSummary,
  type PluginUpdateStatusResponse,
  type PluginUpdateSyncResponse,
  type ProcessorSpecInfo,
  type TaggerModelInfo,
  type TaggerRoleConfig,
  type XcnConfig,
} from "@/lib/api";
import { formatSize, prettifyModelName, type BadgeProtocol, type ImageCardinality } from "@/lib/processor-catalog";
import { cn } from "@/lib/utils";

import { notifyConfigSaved, SkillsSubTab } from "./SkillsSubTab";

export interface RolesSettingsTabProps {
  active: boolean;
  portalContainer?: HTMLElement | null;
  config: XcnConfig | null;
  onConfigSaved: () => Promise<void> | void;
  onLifecycleUpdate?: (lifecycle: LifecycleStatus) => void;
  onPluginRestartRequired?: (info: { afterCommit?: string; message?: string }) => void;
  hideSkillsSubTab?: boolean;
}

type Option<Value extends string = string> = readonly [value: Value, label: string];
type PortalProps = Pick<RolesSettingsTabProps, "portalContainer">;
type GlobalTagger = XcnConfig["tagger"] & Partial<Pick<TaggerRoleConfig, "name" | "enabled" | "image_cardinality">>;
type TaggerFields = Pick<TaggerRoleConfig, "model" | "general_threshold" | "character_threshold" | "exclude_tags" | "use_gpu" | "auto_unload">
  & Partial<Pick<TaggerRoleConfig, "name" | "enabled" | "image_cardinality">>;
type ExternalAccess = NonNullable<XcnConfig["external_access"]>;
type RoleOptions = NonNullable<XcnConfig["roles"]>;
type ReplayOptions = NonNullable<XcnConfig["replay"]>;
type SettingsSections = {
  llm: Pick<XcnConfig["llm"], "default_profile" | "profiles">;
  tagger: GlobalTagger;
  roles: RoleOptions;
  vram: XcnConfig["vram"];
  replay: ReplayOptions;
  paths: Pick<XcnConfig["paths"], "auto_discover_comfy_assets" | "auto_discover_lmstudio" | "llama_server_path" | "extra_llm_dirs" | "extra_tagger_dirs">;
  external_access: Omit<ExternalAccess, "bearer_token" | "mcp_roles">;
};
type SettingsPatch = { [Section in keyof SettingsSections]?: Partial<SettingsSections[Section]> };
type PatchSection = <Section extends keyof SettingsSections>(section: Section, patch: Partial<SettingsSections[Section]>) => void;
type McpRoleEdits = Partial<Pick<McpRoleConfig, "name" | "description" | "enabled" | "allow_read_post" | "allow_map" | "allow_run" | "allow_remote">>;
type Result = { text: string; failed?: boolean };
type SettingsSection = "roles" | "mcp_tools" | "skills" | "runtime";
type PendingAction = "config" | "mcp-create" | "mcp-save" | "mcp-rotate" | "mcp-delete" | "legacy-token";

const AUTO = "__auto__";
const FIELD_CLASS = "grid min-w-0 gap-1.5 text-xs text-muted-foreground";
const GRID_CLASS = "grid min-w-0 items-end gap-3 sm:grid-cols-2";
const PANEL_CLASS = "min-w-0 rounded-xl border border-border bg-card";
const SCROLL_CLASS = "overflow-y-auto overflow-x-hidden [scrollbar-gutter:stable]";
const TAB_TRIGGER_CLASS = "min-h-7 px-2.5 text-xs";
const ACTION_CLASS = "";
const PRIMARY_ACTION_CLASS = "";
const DELETE_ACTION_CLASS = "";
const PROVIDERS = [
  ["llama_server", "Local GGUF · llama-server"],
  ["transformers_local", "Local HF Transformers"],
  ["openai_api", "OpenAI 兼容 API"],
] as const;

function normalizeLlmProvider(raw?: string): string {
  const val = String(raw ?? "").trim();
  if (!val || val === "llama_cpp_subprocess" || val === "llama_cpp_inprocess" || val === "llama_cpp") {
    return "llama_server";
  }
  return val;
}
const UNLOAD_HOOKS = [
  ["none", "不自动卸载"],
  ["lms_unload_all", "LM Studio · lms unload --all"],
  ["ollama_keep_alive_0", "Ollama · keep_alive=0"],
] as const;
const CONTEXT_POLICIES = [["multi_turn", "多轮对话"], ["single_turn", "单轮模式"]] as const;
const IMAGE_POLICIES: readonly Option<ImageCardinality>[] = [
  ["merge_all", "合并多图"],
  ["take_first", "仅取首张"],
  ["take_last", "仅取末张"],
  ["strict_one", "限定单图"],
];
const FALLBACK_POLICIES = [
  ["fallback_to_cache", "使用上次缓存"],
  ["fail_fast", "立即中止"],
] as const;
const ROLE_FALLBACK_POLICIES = [["inherit", "继承全局"], ...FALLBACK_POLICIES] as const;
const SCAN_PATHS = [["extra_llm_dirs", "额外 LLM 目录"], ["extra_tagger_dirs", "额外 WD14 目录"]] as const;
type PathDrafts = Partial<Record<(typeof SCAN_PATHS)[number][0], string>>;
const MCP_PERMISSIONS = [
  ["allow_read_post", "允许读写消息"],
  ["allow_map", "允许编辑输出"],
  ["allow_run", "允许触发出图"],
  ["allow_remote", "允许局域网访问"],
] as const;

const MMAP_MODES = [
  ["auto", "自动（Windows GPU 优先 DirectIO / 异步直读，推荐）"],
  ["dio", "DirectIO 直读（dio，不占系统内存缓存）"],
  ["false", "非 mmap 异步上传（none，内存充足时最快）"],
  ["true", "内存映射（mmap）"],
] as const;

const LLM_DEFAULTS = {
  enabled: true,
  n_ctx: 4096,
  n_gpu_layers: -1,
  temperature: 0.75,
  max_tokens: 512,
  strip_thinking: true,
  system_prompt: "",
  auto_unload: false,
  use_mmap: "auto" as const,
  flash_attn: true,
  n_batch: 2048,
  n_threads: 0,
  preload_to_ram: false,
};
const TAGGER_DEFAULTS = {
  enabled: true,
  model: "",
  general_threshold: 0.35,
  character_threshold: 0.85,
  use_gpu: true,
  auto_unload: true,
  exclude_tags: "",
  image_cardinality: "merge_all" as const,
};
const EXTERNAL_DEFAULTS: ExternalAccess = {
  allow_remote: false,
  bearer_token: "",
  allow_read_post: true,
  allow_map: true,
  allow_run: false,
  allow_unauthenticated_loopback: true,
  disabled_mcp_tools: [],
};
const REPLAY_DEFAULTS: ReplayOptions = { default_fallback_policy: "fallback_to_cache", max_images: 8, default_max_retries: 0 };

type LlmPreset = Pick<LlmProfile, "name" | "provider"> & Partial<LlmProfile>;
const LLM_PRESETS: readonly LlmPreset[] = [
  { name: "Local GGUF · llama-server", provider: "llama_server", n_ctx: 4096, n_gpu_layers: -1, auto_unload: false },
  { name: "ToriiGate 单轮反推", provider: "llama_server", context_policy: "single_turn", image_cardinality: "take_first", auto_unload: false },
  { name: "LM Studio 本地服务", provider: "openai_api", base_url: "http://127.0.0.1:1234/v1", post_unload_hook: "lms_unload_all" },
  { name: "Ollama 本地服务", provider: "openai_api", base_url: "http://127.0.0.1:11434/v1", post_unload_hook: "ollama_keep_alive_0" },
  { name: "OpenAI 兼容 API", provider: "openai_api", post_unload_hook: "none" },
];

type RoleSummary = {
  key: string;
  name: string;
  protocol: BadgeProtocol;
  vision?: boolean;
  singleTurn?: boolean;
  disabled?: boolean;
};
type FnEntry = { id: string; name: string; source: string; spec?: ProcessorSpecInfo; error?: string };
type RoleEntry = RoleSummary & (
  | { kind: "llm"; index: number; profile: LlmProfile }
  | { kind: "tagger"; index: number; settings: TaggerRoleConfig }
  | { kind: "fn"; entry: FnEntry }
  | { kind: "mcp"; role: McpRoleConfig }
);
type DiscoveryItem = {
  key: string;
  name: string;
  path?: string;
  format: string;
  quant?: string;
  size: string;
  mmproj?: string;
  vision?: boolean;
  enroll: () => void;
};

function SettingsSelect<Value extends string>({
  label, value, choices, onValueChange, disabled, portalContainer,
}: PortalProps & {
  label: string;
  value: Value;
  choices: readonly Option<Value>[];
  onValueChange: (value: Value) => void;
  disabled?: boolean;
}) {
  const id = useId();
  return (
    <div className={FIELD_CLASS}>
      <label htmlFor={id}>{label}</label>
      <Select value={value} disabled={disabled} onValueChange={(next) => onValueChange(next as Value)}>
        <SelectTrigger id={id} className="min-w-0"><SelectValue /></SelectTrigger>
        <SelectContent container={portalContainer} className="max-w-[85vw]">
          {choices.map(([key, text]) => <SelectItem key={key} value={key}>{text}</SelectItem>)}
          {value && !choices.some(([key]) => key === value) && <SelectItem value={value}>{value}</SelectItem>}
        </SelectContent>
      </Select>
    </div>
  );
}

function SettingsNumber({
  label, value, placeholder, onChange, step = 1, min, max,
}: {
  label: string;
  value?: number | null;
  placeholder?: string;
  onChange: (value: number | undefined) => void;
  step?: number;
  min?: number;
  max?: number;
}) {
  const [input, setInput] = useState<string | null>(null);
  return (
    <label className={FIELD_CLASS}>
      {label}
      <Input
        type="number"
        value={input ?? value ?? ""}
        placeholder={placeholder}
        min={min}
        max={max}
        step={step}
        onBlur={() => setInput(null)}
        onChange={(event) => {
          setInput(event.currentTarget.value);
          const number = event.currentTarget.valueAsNumber;
          const bounded = Math.min(max ?? Infinity, Math.max(min ?? -Infinity, number));
          onChange(Number.isFinite(bounded) ? (step === 1 ? Math.round(bounded) : bounded) : undefined);
        }}
      />
    </label>
  );
}

function SettingsSwitch({ label, checked, onChange, disabled }: {
  label: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
  disabled?: boolean;
}) {
  return (
    <label className="flex min-h-8 cursor-pointer items-center gap-2.5 text-xs text-foreground">
      <Switch checked={checked} onCheckedChange={onChange} disabled={disabled} />
      {label}
    </label>
  );
}

function SettingsBlock({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className={cn(PANEL_CLASS, "grid gap-3 p-3 sm:p-4")}>
      <h2 className="m-0 text-sm font-semibold">{title}</h2>
      {children}
    </section>
  );
}

function Notice({ result, className }: { result: Result; className?: string }) {
  return (
    <p role={result.failed ? "alert" : "status"} className={cn(
      "m-0 min-w-0 break-words text-xs", result.failed ? "text-destructive" : "text-muted-foreground", className,
    )}>{result.text}</p>
  );
}

function protocolDotClass(protocol: BadgeProtocol, disabled?: boolean): string {
  if (disabled) return "bg-muted-foreground/45";
  if (protocol === "TORCH") return "bg-warning";
  if (protocol === "FN") return "bg-success";
  if (protocol === "MCP") return "bg-info";
  return "bg-info";
}

function RoleBadges({ role, compact = false }: { role: RoleSummary; compact?: boolean }) {
  return (
    <div className="flex min-w-0 flex-wrap items-center gap-1">
      <Badge variant="secondary" className="px-1.5 py-0 font-mono text-[10px]">{role.protocol}</Badge>
      {role.vision && <Badge variant="outline" className="px-1.5 py-0 text-[10px]"><Eye aria-hidden="true" className="size-2.5" /> 视觉</Badge>}
      {!compact && role.singleTurn && <Badge variant="outline" className="px-1.5 py-0 text-[10px]">单轮</Badge>}
      {role.disabled && <Badge variant="outline" className="px-1.5 py-0 text-[10px] text-muted-foreground">已停用</Badge>}
    </div>
  );
}

function DiscoveryRow({ model, disabled }: { model: DiscoveryItem; disabled: boolean }) {
  return (
    <li className="grid min-w-0 gap-1.5 rounded-lg border border-border bg-card p-2">
      <p className="m-0 truncate text-xs font-medium text-foreground" title={model.path || model.name}>{model.name}</p>
      <div className="flex flex-wrap items-center justify-between gap-1.5">
        <div className="flex flex-wrap items-center gap-1">
          {[model.format, model.quant, model.size].filter(Boolean).map((detail) => (
            <Badge key={detail} variant="secondary" className="px-1.5 py-0 font-mono text-[10px]">{detail}</Badge>
          ))}
          {model.mmproj ? (
            <Badge variant="outline" title={model.mmproj} className="px-1.5 py-0 text-[10px]"><Eye aria-hidden="true" className="size-2.5" /> mmproj</Badge>
          ) : model.vision ? <Badge variant="outline" className="px-1.5 py-0 text-[10px]">视觉</Badge> : null}
        </div>
        <Button size="xs" variant="outline" onClick={model.enroll} disabled={disabled}>添加角色</Button>
      </div>
    </li>
  );
}

function profileContext(profile: LlmProfile) {
  const toriiGate = `${profile.id} ${profile.name} ${profile.model ?? ""} ${profile.model_path ?? ""}`.toLowerCase().includes("toriigate");
  return profile.context_policy ?? (toriiGate ? "single_turn" : "multi_turn");
}

function modelPathKey(path = "") {
  const normalized = path.trim().replace(/\\/g, "/").replace(/\/+$/, "");
  return /^[a-z]:\//i.test(normalized) || normalized.startsWith("//") ? normalized.toLowerCase() : normalized;
}

function taggerProtocol(model: string, models: TaggerModelInfo[]): BadgeProtocol {
  return model.toLowerCase().endsWith(".onnx") || models.some((item) => item.name === model && item.backend === "onnx") ? "LOCAL" : "TORCH";
}

function newRoleId(prefix: string, existing: ReadonlyArray<{ id: string }>) {
  const used = new Set(existing.map(({ id }) => id.trim().toLowerCase()));
  const base = `${prefix}-${Date.now().toString(36)}`;
  let id = base;
  for (let suffix = 2; used.has(id); suffix += 1) id = `${base}-${suffix}`;
  return id;
}

function fnId(id: string) {
  return id.trim().replace(/^fn:/, "");
}

function fnSource(id: string, spec?: ProcessorSpecInfo, filename?: string) {
  if (spec?.source === "rule_set" || id.startsWith("fn:rule_")) return "规则集";
  if (filename || spec?.source === "python_file" || id.startsWith("fn:py_")) {
    return ["Python 文件", filename || spec?.filename].filter(Boolean).join(" · ");
  }
  return spec?.source && spec.source !== "builtin" ? spec.source : "内置";
}

const BUILTIN_FN_SPECS: ProcessorSpecInfo[] = ([
  ["fn:tag_cleanup", "标签清洗去重"],
  ["fn:extract_tags", "提取规范标签"],
] as const).map(([id, display_name]) => ({
  id, display_name, badge_protocol: "FN", source: "builtin", text_input: "required", image_input: "none",
  image_cardinality: "merge_all", context_policy: "single_turn", invocation: "active", replayable: true, output_modalities: ["text"],
}));

function listFnEntries(data: ConfigResponse | null, disabledIds: string[]): FnEntry[] {
  const entries = new Map<string, FnEntry>();
  for (const spec of [...BUILTIN_FN_SPECS, ...(data?.processors ?? [])]) {
    if (spec.badge_protocol !== "FN" && !spec.id.startsWith("fn:")) continue;
    entries.set(spec.id, { id: spec.id, name: spec.display_name || spec.id, source: fnSource(spec.id, spec), spec });
  }
  for (const item of data?.custom_python_processors ?? []) {
    if (!item.id) continue;
    const spec = item.spec ?? entries.get(item.id)?.spec;
    entries.set(item.id, {
      id: item.id, name: spec?.display_name || item.filename || item.id,
      source: fnSource(item.id, spec, item.filename), spec, error: item.status === "error" ? item.error : undefined,
    });
  }
  for (const rawId of disabledIds) {
    const id = `fn:${fnId(rawId)}`;
    if (id === "fn:" || entries.has(id)) continue;
    entries.set(id, { id, name: id, source: fnSource(id) });
  }
  return [...entries.values()];
}

function mergeFnMetadata(response: ConfigResponse, previous: ConfigResponse | null): ConfigResponse {
  const processors = response.processors ?? [];
  const seen = new Set(processors.map(({ id }) => id));
  const disabledIds = new Set((response.config.roles?.disabled_fn_ids ?? []).map(fnId));
  const disabledSpecs = previous?.processors?.filter((spec) =>
    (spec.badge_protocol === "FN" || spec.id.startsWith("fn:")) && disabledIds.has(fnId(spec.id)) && !seen.has(spec.id)
  ) ?? [];
  return disabledSpecs.length ? { ...response, processors: [...processors, ...disabledSpecs] } : response;
}

function LlmRoleEditor({
  profile, models, disabled, testing, canTest, onChange, onDelete, onTest, onPreload, portalContainer,
}: PortalProps & {
  profile: LlmProfile;
  models: LlmModelInfo[];
  disabled: boolean;
  testing: boolean;
  canTest: boolean;
  onChange: (patch: Partial<LlmProfile>) => void;
  onDelete: () => void;
  onTest: () => void;
  onPreload?: (target: "ram" | "vram") => void;
}) {
  const sysPromptId = useId();
  const sysHintId = useId();
  const provider = normalizeLlmProvider(profile.provider);
  const isGguf = provider === "llama_server";
  const isLocal = isGguf || provider === "transformers_local";
  const mmapValue =
    profile.use_mmap === true
      ? "true"
      : profile.use_mmap === false
        ? "false"
        : profile.use_mmap === "dio"
          ? "dio"
          : "auto";
  const localChoices: Option[] = [[AUTO, "自动选择本地模型"]];
  const seenPaths = new Set<string>();
  for (const model of models) {
    if (!model.path || model.is_embedding || seenPaths.has(model.path)) continue;
    const transformers = model.format?.toLowerCase() === "transformers";
    if (transformers !== (provider === "transformers_local")) continue;
    seenPaths.add(model.path);
    localChoices.push([model.path, [model.name, formatSize(model.size_gb), model.supports_vision || model.mmproj_path ? "VLM" : ""].filter(Boolean).join(" · ")]);
  }
  const contextPolicy = profileContext(profile);

  return (
    <fieldset disabled={disabled || testing} className="grid min-w-0 gap-4">
      <div className="grid min-w-0 gap-3">
        <div className={GRID_CLASS}>
          <label className={FIELD_CLASS}>
            显示名称
            <Input value={profile.name ?? ""} onChange={(event) => onChange({ name: event.currentTarget.value })} />
          </label>
          <label className={FIELD_CLASS}>
            Profile ID
            <Input value={profile.id ?? ""} className="font-mono" onChange={(event) => onChange({ id: event.currentTarget.value })} />
          </label>
        </div>
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
          <SettingsSwitch label="启用角色" checked={profile.enabled !== false} onChange={(enabled) => onChange({ enabled })} />
        </div>
      </div>
      <section className="grid min-w-0 gap-2 border-t border-border pt-3">
        <div className="flex items-center justify-between gap-2">
          <label htmlFor={sysPromptId} className="text-xs font-semibold text-foreground">
            系统提示词（可选）
          </label>
          {Boolean(profile.system_prompt?.trim()) && (
            <Button
              type="button"
              size="xs"
              variant="ghost"
              onClick={() => onChange({ system_prompt: "" })}
            >
              清空
            </Button>
          )}
        </div>
        <p id={sysHintId} className="m-0 text-[11px] text-muted-foreground">
          留空时不注入任何系统提示词；仅在填写此处或显式使用 {"{{ skill(...) }}"} 时生效。
        </p>
        <Textarea
          id={sysPromptId}
          aria-describedby={sysHintId}
          rows={3}
          value={profile.system_prompt ?? ""}
          placeholder="留空 = 不发送 system prompt（推荐用于自由对话与通用推理）"
          className="resize-y text-xs"
          onChange={(event) => onChange({ system_prompt: event.currentTarget.value })}
        />
      </section>
      <section className="grid min-w-0 gap-3 border-t border-border pt-3">
        <h3 className="m-0 text-xs font-semibold">推理参数与显存管理</h3>
        <SettingsSelect label="Provider" value={provider} choices={PROVIDERS} disabled={disabled || testing}
          portalContainer={portalContainer} onValueChange={(value) => onChange({ provider: value })} />
        {provider === "openai_api" ? (
          <div className={GRID_CLASS}>
            <label className={FIELD_CLASS}>
              Base URL
              <Input value={profile.base_url ?? ""} placeholder="https://example.com/v1"
                onChange={(event) => onChange({ base_url: event.currentTarget.value })} />
            </label>
            <label className={FIELD_CLASS}>
              API Key
              <Input type="password" autoComplete="off" value={profile.api_key ?? ""}
                onChange={(event) => onChange({ api_key: event.currentTarget.value })} />
            </label>
            <label className={FIELD_CLASS}>
              Model ID
              <Input value={profile.model ?? profile.model_name ?? ""} placeholder="留空自动选择 /models 的首个模型"
                onChange={(event) => onChange({ model: event.currentTarget.value, model_name: event.currentTarget.value })} />
            </label>
            <SettingsSelect label="用完自动释放显存" value={profile.post_unload_hook || "none"} choices={UNLOAD_HOOKS}
              portalContainer={portalContainer} disabled={disabled || testing} onValueChange={(post_unload_hook) => onChange({ post_unload_hook })} />
            <SettingsSwitch label="支持图片输入" checked={profile.supports_vision !== false}
              onChange={(supports_vision) => onChange({ supports_vision })} />
          </div>
        ) : (
          <>
            <div className={GRID_CLASS}>
              <SettingsSelect label="本地模型" value={profile.model_path || AUTO} choices={localChoices} disabled={disabled || testing}
                portalContainer={portalContainer} onValueChange={(value) => {
                  const model = models.find((item) => item.path === value);
                  onChange({ model_path: value === AUTO ? "" : value, mmproj_path: model?.mmproj_path ?? "", supports_vision: model?.supports_vision });
                }} />
              <label className={FIELD_CLASS}>
                视觉投影 mmproj 路径
                <Input value={profile.mmproj_path ?? ""} placeholder="留空自动配对同目录 mmproj"
                  onChange={(event) => onChange({ mmproj_path: event.currentTarget.value })} />
              </label>
              <SettingsNumber label="上下文长度 n_ctx" value={profile.n_ctx} placeholder="4096" onChange={(n_ctx) => onChange({ n_ctx })} />
              <SettingsNumber label="GPU 层数 n_gpu_layers（-1 = 全部）" value={profile.n_gpu_layers}
                placeholder="-1" onChange={(n_gpu_layers) => onChange({ n_gpu_layers })} />
              <SettingsNumber
                label="显存保留时长（秒，留空继承全局，0 = 立即释放）"
                value={profile.keep_alive_sec}
                placeholder="继承全局"
                min={0}
                max={3600}
                onChange={(keep_alive_sec) => onChange({ keep_alive_sec: keep_alive_sec ?? null })}
              />
              {isGguf && (
                <SettingsSelect
                  label="权重加载方式（mmap）"
                  value={mmapValue}
                  choices={MMAP_MODES}
                  disabled={disabled || testing}
                  portalContainer={portalContainer}
                  onValueChange={(value) =>
                    onChange({
                      use_mmap:
                        value === "true"
                          ? true
                          : value === "false"
                            ? false
                            : value === "dio"
                              ? "dio"
                              : "auto",
                    })
                  }
                />
              )}
              {isGguf && (
                <SettingsNumber
                  label="Prompt 批大小 n_batch"
                  value={profile.n_batch}
                  placeholder="2048"
                  min={64}
                  max={8192}
                  onChange={(n_batch) => onChange({ n_batch })}
                />
              )}
              {isGguf && (
                <SettingsNumber
                  label="CPU 线程数 n_threads（0 = 自动物理核）"
                  value={profile.n_threads}
                  placeholder="0"
                  min={0}
                  max={128}
                  onChange={(n_threads) => onChange({ n_threads })}
                />
              )}
            </div>
            <div className="flex flex-wrap gap-x-5 gap-y-1">
              <SettingsSwitch
                label="mmap 模式下冷启动前预热权重至运存页缓存 (L1)"
                checked={Boolean(profile.preload_to_ram)}
                onChange={(preload_to_ram) => onChange({ preload_to_ram })}
              />
              {isGguf && (
                <SettingsSwitch
                  label="启用 Flash Attention 加速"
                  checked={profile.flash_attn !== false}
                  onChange={(flash_attn) => onChange({ flash_attn })}
                />
              )}
              <SettingsSwitch
                label="每次生成后立即释放显存"
                checked={Boolean(profile.auto_unload)}
                onChange={(auto_unload) => onChange({ auto_unload })}
              />
            </div>
          </>
        )}
        <div className={GRID_CLASS}>
          <SettingsNumber label="Temperature" value={profile.temperature} placeholder="0.75" step={0.05}
            onChange={(temperature) => onChange({ temperature })} />
          <SettingsNumber label="Max Tokens" value={profile.max_tokens} placeholder="512" onChange={(max_tokens) => onChange({ max_tokens })} />
        </div>
        <div className="flex flex-wrap gap-x-5 gap-y-1">
          <SettingsSwitch label={"自动剥离 <think> 思考过程"} checked={profile.strip_thinking !== false}
            onChange={(strip_thinking) => onChange({ strip_thinking })} />
          <SettingsSwitch label="开启思考模式" checked={Boolean(profile.enable_thinking)}
            onChange={(enable_thinking) => onChange({ enable_thinking })} />
        </div>
      </section>
      <section className="grid min-w-0 gap-3 border-t border-border pt-3">
        <h3 className="m-0 text-xs font-semibold">对话与重算</h3>
        <div className={GRID_CLASS}>
          <SettingsSelect label="对话模式" value={contextPolicy} choices={CONTEXT_POLICIES} disabled={disabled || testing}
            portalContainer={portalContainer} onValueChange={(context_policy) => onChange({ context_policy })} />
          <SettingsSelect label="多图处理" value={profile.image_cardinality ?? (contextPolicy === "single_turn" ? "take_first" : "merge_all")}
            choices={IMAGE_POLICIES} disabled={disabled || testing} portalContainer={portalContainer}
            onValueChange={(image_cardinality) => onChange({ image_cardinality })} />
          <SettingsSelect label="失败处理" value={profile.fallback_policy || "inherit"} choices={ROLE_FALLBACK_POLICIES}
            disabled={disabled || testing} portalContainer={portalContainer}
            onValueChange={(value) => onChange({ fallback_policy: value === "inherit" ? "" : value })} />
          <SettingsNumber label="失败重试（0–2 次）" value={profile.max_retries} placeholder="继承全局" min={0} max={2}
            onChange={(max_retries) => onChange({ max_retries: max_retries ?? null })} />
        </div>
      </section>
      <div className="flex flex-wrap gap-2 border-t border-border pt-3">
        <Button className={ACTION_CLASS} onClick={onTest} disabled={!canTest}>
          <Zap aria-hidden="true" className="size-3.5" /> {testing ? "执行中…" : "测试可用"}
        </Button>
        {isLocal && onPreload && (
          <>
            <Button variant="outline" onClick={() => onPreload("ram")} disabled={!canTest} title="将模型权重预读到系统内存（不占显存），加快后续加载速度">
              <HardDrive aria-hidden="true" className="size-3.5" /> 预载到内存
            </Button>
            <Button variant="outline" onClick={() => onPreload("vram")} disabled={!canTest} title="立即加载到显存（连续对话免重载，空闲超时或出图前自动释放）">
              <Cpu aria-hidden="true" className="size-3.5" /> 加载到显存
            </Button>
          </>
        )}
        <Button variant="destructive" className={DELETE_ACTION_CLASS}
          disabled={disabled || testing} onClick={onDelete}>
          <Trash2 aria-hidden="true" className="size-3.5" /> 删除角色
        </Button>
      </div>
    </fieldset>
  );
}

function TaggerRoleEditor({
  settings, roleId, models, disabled, testing, canTest, onChange, onIdChange, onDelete, onTest, portalContainer,
}: PortalProps & {
  settings: TaggerFields;
  roleId: string;
  models: TaggerModelInfo[];
  disabled: boolean;
  testing: boolean;
  canTest: boolean;
  onChange: (patch: Partial<TaggerFields>) => void;
  onIdChange?: (id: string) => void;
  onDelete?: () => void;
  onTest: (file: File) => void;
}) {
  const imageInput = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const choices: Option[] = [[AUTO, "自动选择 WD14 模型"], ...models.map((model): Option => [
    model.name, [model.name, model.backend, formatSize(null, model.size_mb)].filter(Boolean).join(" · "),
  ])];
  return (
    <fieldset disabled={disabled || testing} className="grid min-w-0 gap-3">
      <div className={GRID_CLASS}>
        <label className={FIELD_CLASS}>
          显示名称
          <Input value={settings.name ?? ""} placeholder="WD14 图片反推"
            onChange={(event) => onChange({ name: event.currentTarget.value })} />
        </label>
        <label className={FIELD_CLASS}>
          Role ID
          <Input value={roleId} readOnly={!onIdChange} className="font-mono"
            onChange={(event) => onIdChange?.(event.currentTarget.value)} />
        </label>
      </div>
      <SettingsSwitch label="启用角色" checked={settings.enabled !== false} onChange={(enabled) => onChange({ enabled })} />
      <div className={GRID_CLASS}>
        <SettingsSelect label="WD14 模型" value={settings.model || AUTO} choices={choices} portalContainer={portalContainer}
          disabled={disabled || testing} onValueChange={(value) => onChange({ model: value === AUTO ? "" : value })} />
        <SettingsSelect label="多图处理" value={settings.image_cardinality ?? "merge_all"} choices={IMAGE_POLICIES}
          portalContainer={portalContainer} disabled={disabled || testing} onValueChange={(image_cardinality) => onChange({ image_cardinality })} />
        <SettingsNumber label="General 阈值" min={0} max={1} step={0.01} value={settings.general_threshold}
          onChange={(value) => onChange({ general_threshold: value ?? TAGGER_DEFAULTS.general_threshold })} />
        <SettingsNumber label="Character 阈值" min={0} max={1} step={0.01} value={settings.character_threshold}
          onChange={(value) => onChange({ character_threshold: value ?? TAGGER_DEFAULTS.character_threshold })} />
      </div>
      <label className={FIELD_CLASS}>
        屏蔽标签（逗号分隔）
        <Input value={settings.exclude_tags ?? ""} onChange={(event) => onChange({ exclude_tags: event.currentTarget.value })} />
      </label>
      <div className="flex flex-wrap gap-x-4 gap-y-1">
        <SettingsSwitch label="使用 GPU 加速" checked={settings.use_gpu !== false} onChange={(use_gpu) => onChange({ use_gpu })} />
        <SettingsSwitch label="用完自动卸载模型" checked={settings.auto_unload !== false} onChange={(auto_unload) => onChange({ auto_unload })} />
      </div>
      <input ref={imageInput} type="file" accept="image/*" hidden onChange={(event) => {
        const file = event.currentTarget.files?.[0];
        event.currentTarget.value = "";
        if (file && canTest) onTest(file);
      }} />
      <div
        className={cn("rounded-lg border border-dashed border-border bg-background/70 transition-colors", dragging && "border-primary bg-primary/10")}
        onDragOver={(event) => {
          event.preventDefault();
          event.dataTransfer.dropEffect = canTest ? "copy" : "none";
          if (canTest) setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          const file = event.dataTransfer.files[0];
          if (file && canTest) onTest(file);
        }}
      >
        <Button variant="ghost" className="h-auto min-h-18 w-full gap-2 p-3 whitespace-normal" disabled={!canTest}
          onClick={() => imageInput.current?.click()}>
          <ImagePlus aria-hidden="true" className="size-5" />
          {testing ? "正在反推标签…" : "选择或拖入图片测试反推"}
        </Button>
      </div>
      {onDelete && (
        <Button variant="destructive" className={cn(DELETE_ACTION_CLASS, "justify-self-start")} onClick={onDelete}>
          <Trash2 aria-hidden="true" className="size-3.5" /> 删除角色
        </Button>
      )}
    </fieldset>
  );
}

function FnRoleEditor({ entry, enabled, disabled, canTest, testing, onEnabledChange, onTest }: {
  entry: FnEntry;
  enabled: boolean;
  disabled: boolean;
  canTest: boolean;
  testing: boolean;
  onEnabledChange: (enabled: boolean) => void;
  onTest: (text: string) => void;
}) {
  const [sample, setSample] = useState("masterpiece, blue sky, blue sky");
  const spec = entry.spec;
  const inputLabels = { required: "必填", optional: "可选", none: "无" };
  const axes = spec ? [
    ["支持输入", `文本${inputLabels[spec.text_input]} · 图片${inputLabels[spec.image_input]} · ${IMAGE_POLICIES.find(([id]) => id === spec.image_cardinality)?.[1] ?? "合并多图"}`],
    ["对话模式", CONTEXT_POLICIES.find(([id]) => id === spec.context_policy)?.[1] ?? "可选上下文"],
    ["运行方式", `${spec.invocation === "active" ? "主动调用" : "被动接入"} · ${spec.replayable ? "支持重算" : "不可重算"}`],
    ["输出类型", spec.output_modalities.map((kind) => kind === "text" ? "文本" : "图片").join(" / ") || "无"],
  ] : [];
  return (
    <div className="grid min-w-0 gap-3">
      <dl className={cn(GRID_CLASS, "m-0 text-xs")}>
        <div className="min-w-0">
          <dt className="text-muted-foreground">Role ID</dt>
          <dd className="mx-0 mt-1 font-mono break-all">{entry.id}</dd>
        </div>
        <div className="min-w-0">
          <dt className="text-muted-foreground">来源</dt>
          <dd className="mx-0 mt-1 break-words">{entry.source}</dd>
        </div>
      </dl>
      <SettingsSwitch label="启用角色" checked={enabled} disabled={disabled || testing} onChange={onEnabledChange} />
      {entry.error && <Notice result={{ text: entry.error, failed: true }} />}
      <section className="grid gap-2 border-t border-border pt-3">
        <h3 className="m-0 text-xs font-semibold">能力说明</h3>
        {spec ? (
          <dl className={cn(GRID_CLASS, "m-0 rounded-lg border border-border bg-background p-3 text-xs")}>
            {axes.map(([label, value]) => (
              <div className="min-w-0" key={label}>
                <dt className="text-muted-foreground">{label}</dt>
                <dd className="mx-0 mt-1 break-words">{value}</dd>
              </div>
            ))}
          </dl>
        ) : <p className="text-xs text-muted-foreground">暂无能力说明。</p>}
      </section>
      <label className={FIELD_CLASS}>
        测试文本
        <Textarea value={sample} rows={4} disabled={disabled || testing} onChange={(event) => setSample(event.currentTarget.value)} />
      </label>
      <Button className={cn(ACTION_CLASS, "justify-self-start")} disabled={!canTest || !sample.trim() || Boolean(entry.error)}
        onClick={() => onTest(sample)}>
        <Zap aria-hidden="true" className="size-3.5" /> {testing ? "运行中…" : "测试运行"}
      </Button>
    </div>
  );
}

function McpRoleEditor({ role, pending, disabled, onChange, onSave, onRotate, onDelete }: {
  role: McpRoleConfig;
  pending: PendingAction | null;
  disabled: boolean;
  onChange: (patch: McpRoleEdits) => void;
  onSave: () => void;
  onRotate: () => void;
  onDelete: () => void;
}) {
  const token = getMcpRoleToken(role);
  const [copyNotice, setCopyNotice] = useState<Result | null>(null);
  const copy = (text: string, label: string) => void copyExternalAccessText(text, label).then(setCopyNotice);
  return (
    <fieldset disabled={disabled} className="grid min-w-0 gap-3">
      <div className={GRID_CLASS}>
        <label className={FIELD_CLASS}>
          显示名称
          <Input value={role.name} onChange={(event) => onChange({ name: event.currentTarget.value })} />
        </label>
        <label className={FIELD_CLASS}>
          Role ID
          <Input readOnly value={role.id} className="font-mono" />
        </label>
      </div>
      <label className={FIELD_CLASS}>
        描述
        <Textarea value={role.description ?? ""} rows={2} onChange={(event) => onChange({ description: event.currentTarget.value })} />
      </label>
      <SettingsSwitch label="启用角色" checked={role.enabled !== false} onChange={(enabled) => onChange({ enabled })} />
      <section className="grid gap-2 border-t border-border pt-3">
        <h3 className="m-0 text-xs font-semibold">访问权限</h3>
        <div className={cn(GRID_CLASS, "gap-y-1")}>
          {MCP_PERMISSIONS.map(([key, label]) => (
            <SettingsSwitch key={key} label={label} checked={Boolean(role[key])} onChange={(value) => onChange({ [key]: value })} />
          ))}
        </div>
      </section>
      <section className="grid min-w-0 gap-2 border-t border-border pt-3">
        <div className={GRID_CLASS}>
          <label className={FIELD_CLASS}>
            Role ID（身份 ID）
            <div className="flex items-center gap-1.5">
              <Input readOnly value={role.id} className="font-mono" />
              <Button size="icon" variant="outline" aria-label="复制 Role ID" title="复制 Role ID" onClick={() => copy(role.id, "Role ID")}>
                <Copy aria-hidden="true" className="size-3.5" />
              </Button>
            </div>
          </label>
          <label className={FIELD_CLASS}>
            Secret（独立密钥）
            <div className="flex items-center gap-1.5">
              <Input readOnly value={role.secret && role.secret !== "***" ? role.secret : "（仅本机可见）"} className="font-mono" />
              <Button size="icon" variant="outline" aria-label="复制 Secret" title="复制 Secret"
                disabled={!role.secret || role.secret === "***"}
                onClick={() => role.secret && copy(role.secret, "Secret")}>
                <Copy aria-hidden="true" className="size-3.5" />
              </Button>
            </div>
          </label>
        </div>
        <label className={FIELD_CLASS}>
          Bearer Token（合成凭证：xcn_&lt;Role ID&gt;.&lt;Secret&gt;）
          <Input readOnly value={token || `xcn_${role.id}.<role_secret>`} className="font-mono" />
        </label>
        <div className="flex flex-wrap gap-2">
          <Button className={ACTION_CLASS} disabled={!token} onClick={() => copy(token, "Bearer Token")}>
            <Copy aria-hidden="true" className="size-3.5" /> 复制 Token
          </Button>
          <Button className={ACTION_CLASS} onClick={() => copy(buildMcpStdioConfig(token || `xcn_${role.id}.<role_secret>`), "MCP 配置 JSON")}>
            <Copy aria-hidden="true" className="size-3.5" /> 复制配置
          </Button>
          <Button className={ACTION_CLASS} onClick={() => { setCopyNotice(null); onRotate(); }}>
            <RefreshCw aria-hidden="true" className="size-3.5" /> {pending === "mcp-rotate" ? "重置中…" : "重置 Token"}
          </Button>
        </div>
        <p className="m-0 text-xs text-muted-foreground">{token ? "每个 MCP 角色拥有独立的 Role ID 与 Secret，重置后旧 Token 立即失效。" : "Token 已隐藏，请在本机打开设置查看。"}</p>
        {copyNotice && <Notice result={copyNotice} />}
      </section>
      <div className="flex flex-wrap gap-2 border-t border-border pt-3">
        <Button variant="default" className={PRIMARY_ACTION_CLASS} disabled={!role.name.trim()} onClick={onSave}>
          <Save aria-hidden="true" className="size-3.5" /> {pending === "mcp-save" ? "正在保存…" : "保存更改"}
        </Button>
        <Button variant="destructive" className={DELETE_ACTION_CLASS} onClick={onDelete}>
          <Trash2 aria-hidden="true" className="size-3.5" /> 删除角色
        </Button>
      </div>
    </fieldset>
  );
}

const MCP_CAPABILITY_LABELS: Record<string, string> = {
  allow_read_post: "读写权限",
  allow_map: "输出权限",
  allow_run: "运行权限",
};

function McpToolsPanel({
  tools,
  disabledTools,
  disabled,
  onToggleTool,
  onEnableAll,
}: {
  tools: McpToolInfo[];
  disabledTools: Set<string>;
  disabled: boolean;
  onToggleTool: (toolName: string, enabled: boolean) => void;
  onEnableAll: () => void;
}) {
  const enabledCount = tools.filter((t) => !disabledTools.has(t.name)).length;
  return (
    <div className="grid min-w-0 gap-3">
      <SettingsBlock title={`MCP 工具开关（已启用 ${enabledCount} / ${tools.length}）`}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="m-0 text-xs text-muted-foreground">
            查看本插件向外部 AI（Codex / Claude Code / OpenClaw 等）暴露的所有 MCP 工具，并支持按需单独启停。停用后的工具会从 <code>tools/list</code> 隐藏并在调用时拒绝执行；修改后请点击右上角「保存配置」生效。
          </p>
          {disabledTools.size > 0 && (
            <Button size="xs" variant="outline" disabled={disabled} onClick={onEnableAll}>
              全部启用
            </Button>
          )}
        </div>
        {tools.length === 0 ? (
          <p className="m-0 py-6 text-center text-xs text-muted-foreground">暂无可用的 MCP 工具定义。</p>
        ) : (
          <div className="grid min-w-0 gap-2">
            {tools.map((tool) => {
              const isEnabled = !disabledTools.has(tool.name);
              const capLabel = MCP_CAPABILITY_LABELS[tool.capability] || tool.capability;
              return (
                <div
                  key={tool.name}
                  className={cn(
                    "flex flex-wrap items-start justify-between gap-3 rounded-lg border px-3 py-2.5 transition-colors",
                    isEnabled
                      ? "border-border bg-background/80"
                      : "border-border/60 bg-secondary/35 opacity-70"
                  )}
                >
                  <div className="grid min-w-0 flex-1 gap-1.5">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <Wrench aria-hidden="true" className="size-3.5 shrink-0 text-primary" />
                      <code className="font-mono text-xs font-semibold text-foreground">{tool.name}</code>
                      <Badge
                        variant={tool.category === "delete" ? "warning" : "secondary"}
                        className="px-1.5 py-0 text-[10px]"
                      >
                        {tool.category_label}
                      </Badge>
                      <Badge variant="outline" className="px-1.5 py-0 text-[10px] text-muted-foreground">
                        需 {capLabel}
                      </Badge>
                      {!isEnabled && (
                        <Badge variant="outline" className="px-1.5 py-0 text-[10px] text-destructive">
                          已停用
                        </Badge>
                      )}
                    </div>
                    <p className="m-0 text-xs leading-relaxed text-muted-foreground">
                      {tool.description}
                    </p>
                    {tool.params.length > 0 && (
                      <div className="flex flex-wrap items-center gap-1 pt-0.5">
                        <span className="text-[10.5px] text-muted-foreground/80">参数：</span>
                        {tool.params.map((p) => {
                          const req = tool.required_params.includes(p);
                          return (
                            <code
                              key={p}
                              className={cn(
                                "rounded border px-1.5 py-0 font-mono text-[10px]",
                                req
                                  ? "border-primary/40 bg-primary/10 text-foreground"
                                  : "border-border/70 bg-secondary/50 text-muted-foreground"
                              )}
                            >
                              {p}
                              {req ? "*" : ""}
                            </code>
                          );
                        })}
                      </div>
                    )}
                  </div>
                  <div className="flex shrink-0 items-center gap-2 pt-0.5">
                    <span className="text-[11px] text-muted-foreground">
                      {isEnabled ? "已启用" : "已停用"}
                    </span>
                    <Switch
                      disabled={disabled}
                      checked={isEnabled}
                      aria-label={`启停 MCP 工具 ${tool.name}`}
                      onCheckedChange={(checked) => onToggleTool(tool.name, checked)}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </SettingsBlock>
    </div>
  );
}

function PluginUpdateCard({
  active,
  onRestartRequired,
}: {
  active: boolean;
  onRestartRequired?: (info: { afterCommit?: string; message?: string }) => void;
}) {
  const [gitStatus, setGitStatus] = useState<PluginUpdateStatusResponse | null>(null);
  const [checking, setChecking] = useState(false);
  const [updating, setUpdating] = useState(false);
  const [syncResult, setSyncResult] = useState<PluginUpdateSyncResponse | null>(null);
  const [errMsg, setErrMsg] = useState("");
  const loadedOnceRef = useRef(false);

  const loadStatus = useCallback(async (checkRemote: boolean) => {
    setChecking(true);
    setErrMsg("");
    try {
      const res = await xcnApi.getPluginUpdateStatus(checkRemote);
      setGitStatus(res);
      if (checkRemote) {
        if (res.fetch_error) {
          showToast(`检查远端失败：${res.fetch_error}`, true);
        } else if (res.has_update) {
          showToast(`发现 ${res.behind_count} 个新提交，可点击同步更新`);
        } else if (res.ok) {
          showToast("当前插件已是最新版本");
        }
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setErrMsg(msg);
      if (checkRemote) showToast(msg, true);
    } finally {
      setChecking(false);
    }
  }, []);

  useEffect(() => {
    if (!active || loadedOnceRef.current) return;
    loadedOnceRef.current = true;
    void loadStatus(false);
  }, [active, loadStatus]);

  const handleSync = async () => {
    if (updating || checking) return;
    setUpdating(true);
    setErrMsg("");
    try {
      const res = await xcnApi.syncPluginUpdate();
      setSyncResult(res);
      if (res.status) setGitStatus(res.status);
      if (res.restart_required) {
        const msg =
          res.message ||
          `插件已更新至 ${res.after_commit || "最新版本"}，请重启 ComfyUI 以启动新版本插件。`;
        showToast(msg);
        onRestartRequired?.({ afterCommit: res.after_commit, message: msg });
      } else {
        showToast(res.message || "当前已是最新版本");
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setErrMsg(msg);
      showToast(msg, true);
    } finally {
      setUpdating(false);
    }
  };

  return (
    <SettingsBlock title="插件版本与 Git 自动更新">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <GitBranch aria-hidden="true" className="size-3.5 text-primary" />
          {gitStatus?.is_git_repo ? (
            <>
              <Badge variant="secondary" className="font-mono text-[10.5px]">
                {gitStatus.branch || "HEAD"}
              </Badge>
              <code className="font-mono text-xs text-foreground">
                {gitStatus.local_short || "-"}
              </code>
              {gitStatus.local_subject && (
                <span className="max-w-[340px] truncate text-muted-foreground" title={gitStatus.local_subject}>
                  {gitStatus.local_subject}
                </span>
              )}
              {gitStatus.dirty ? (
                <Badge variant="warning" className="text-[10px]">
                  存在未提交修改
                </Badge>
              ) : (
                <Badge variant="outline" className="text-[10px] text-success">
                  工作区干净
                </Badge>
              )}
              {gitStatus.has_update && (
                <Badge variant="default" className="text-[10px]">
                  有 {gitStatus.behind_count} 个新提交
                </Badge>
              )}
            </>
          ) : (
            <span className="text-muted-foreground">
              {checking ? "正在读取插件 Git 信息…" : gitStatus?.error || "等待读取插件 Git 状态"}
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <Button
            type="button"
            size="sm"
            variant="outline"
            disabled={checking || updating}
            onClick={() => void loadStatus(true)}
          >
            {checking ? (
              <Loader2 aria-hidden="true" className="size-3.5 motion-safe:animate-spin" />
            ) : (
              <RefreshCw aria-hidden="true" className="size-3.5" />
            )}
            {checking ? "检查中…" : "检查更新"}
          </Button>
          <Button
            type="button"
            size="sm"
            variant={gitStatus?.has_update ? "default" : "outline"}
            disabled={
              checking ||
              updating ||
              !gitStatus?.is_git_repo ||
              Boolean(gitStatus?.dirty) ||
              Boolean(gitStatus?.detached)
            }
            onClick={() => void handleSync()}
            title={
              gitStatus?.dirty
                ? "检测到未提交本地修改，请先清理或提交后再更新"
                : "从配置的 Git 远端拉取最新更新并同步词表子模块"
            }
          >
            {updating ? (
              <Loader2 aria-hidden="true" className="size-3.5 motion-safe:animate-spin" />
            ) : (
              <DownloadCloud aria-hidden="true" className="size-3.5" />
            )}
            {updating ? "同步中…" : "同步更新"}
          </Button>
        </div>
      </div>

      {gitStatus?.is_git_repo && (
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-muted-foreground">
          <span>
            远端：
            <code className="font-mono text-foreground/85">
              {gitStatus.remote_name || "无"}
              {gitStatus.remote_branch ? `/${gitStatus.remote_branch}` : ""}
            </code>
          </span>
          {gitStatus.remote_url && (
            <span className="truncate font-mono text-[10.5px]" title={gitStatus.remote_url}>
              {gitStatus.remote_url}
            </span>
          )}
          {gitStatus.local_date && <span className="tabular-nums">提交时间：{gitStatus.local_date.slice(0, 19).replace("T", " ")}</span>}
          {gitStatus.ahead_count > 0 && (
            <span className="text-warning">本地领先远端 {gitStatus.ahead_count} 个提交</span>
          )}
        </div>
      )}

      {gitStatus?.fetch_error && (
        <Notice result={{ text: `远端检查失败：${gitStatus.fetch_error}`, failed: true }} />
      )}
      {errMsg && <Notice result={{ text: errMsg, failed: true }} />}

      {gitStatus && gitStatus.pending_commits.length > 0 && (
        <div className="grid gap-1.5 rounded-lg border border-primary/35 bg-primary/8 p-2.5 text-xs">
          <div className="font-medium text-foreground">
            待同步的新提交（{gitStatus.behind_count} 条）：
          </div>
          <ul className="m-0 grid list-none gap-1 p-0">
            {gitStatus.pending_commits.map((c) => (
              <li key={c.sha} className="flex items-center justify-between gap-2 text-[11.5px]">
                <span className="min-w-0 truncate">
                  <code className="mr-1.5 font-mono text-primary">{c.sha}</code>
                  <span className="text-foreground/90">{c.subject}</span>
                </span>
                {c.date && <span className="shrink-0 font-mono text-[10.5px] text-muted-foreground">{c.date}</span>}
              </li>
            ))}
          </ul>
        </div>
      )}

      {syncResult?.restart_required && (
        <div className="flex items-start gap-2.5 rounded-lg border border-warning/55 bg-warning/10 px-3 py-2.5 text-xs">
          <RotateCw aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-warning" />
          <div className="grid gap-1">
            <div className="font-semibold text-foreground">
              同步完成（{syncResult.before_commit} → {syncResult.after_commit}），请重启 ComfyUI
            </div>
            <div className="text-muted-foreground">
              {syncResult.message || "新版本代码与前端资源已拉取到位，请重启 ComfyUI 并强制刷新浏览器（Ctrl+F5）以加载新版本插件。"}
            </div>
            {syncResult.submodule_warning && (
              <div className="text-[11px] text-warning">{syncResult.submodule_warning}</div>
            )}
          </div>
        </div>
      )}

      {syncResult && !syncResult.restart_required && syncResult.ok && (
        <div className="flex items-center gap-2 rounded-lg border border-border bg-secondary/40 px-3 py-2 text-xs text-muted-foreground">
          <CheckCircle2 aria-hidden="true" className="size-3.5 shrink-0 text-success" />
          <span>{syncResult.message || "当前插件已是最新版本。"}</span>
        </div>
      )}

      {gitStatus?.dirty && gitStatus.dirty_files.length > 0 && (
        <div className="flex items-start gap-2 rounded-lg border border-warning/40 bg-secondary/40 px-3 py-2 text-[11px] text-muted-foreground">
          <AlertTriangle aria-hidden="true" className="mt-0.5 size-3.5 shrink-0 text-warning" />
          <div className="min-w-0">
            <div>检测到未提交的受跟踪改动（为防覆盖已禁用自动更新）：</div>
            <code className="mt-0.5 block truncate font-mono text-[10.5px]">
              {gitStatus.dirty_files.slice(0, 5).join(" · ")}
            </code>
          </div>
        </div>
      )}
    </SettingsBlock>
  );
}

const LLAMA_BACKENDS = [
  ["auto", "自动匹配 GPU（推荐）"],
  ["cuda", "NVIDIA CUDA"],
  ["vulkan", "Vulkan（通用 GPU）"],
  ["cpu", "仅 CPU"],
] as const;

function LlamaServerRuntimeCard({
  active,
  initialStatus,
  customPath,
  binDirFallback,
  disabled,
  portalContainer,
  onCustomPathChange,
  onInstalled,
}: PortalProps & {
  active: boolean;
  initialStatus?: LlamaServerStatus;
  customPath: string;
  binDirFallback: string;
  disabled: boolean;
  onCustomPathChange: (val: string) => void;
  onInstalled?: () => void;
}) {
  const [status, setStatus] = useState<LlamaServerStatus | undefined>(initialStatus);
  const [installState, setInstallState] = useState<LlamaServerInstallState | null>(null);
  const [backend, setBackend] = useState<"auto" | "cuda" | "vulkan" | "cpu">("auto");
  const [installing, setInstalling] = useState(false);
  const [result, setResult] = useState<Result | null>(null);

  useEffect(() => {
    setStatus(initialStatus);
  }, [initialStatus]);

  useEffect(() => {
    if (!active && !installing) return;
    let alive = true;
    const poll = async () => {
      try {
        const res = await xcnApi.getLlamaRuntimeStatus();
        if (!alive) return;
        setStatus(res.llama_server);
        setInstallState(res.install_state);
        if (!res.install_state?.installing && installing) {
          setInstalling(false);
        }
      } catch {
        // ignore transient poll errors
      }
    };
    if (installing) {
      const timer = window.setInterval(() => void poll(), 450);
      return () => {
        alive = false;
        window.clearInterval(timer);
      };
    }
    return () => {
      alive = false;
    };
  }, [active, installing]);

  const busy = installing || Boolean(installState?.installing);
  const pct = Math.max(0, Math.min(100, Number(installState?.percent ?? 0)));
  const versionBadges = [status?.tag, status?.backend].filter(Boolean).join(" · ");
  const primaryDevice = status?.devices?.[0] || "";
  const needsRepair = Boolean(status?.needs_gpu_repair);

  async function handleInstall(force: boolean) {
    if (busy || disabled) return;
    setInstalling(true);
    setResult(null);
    setInstallState({
      installing: true,
      stage: "detecting",
      percent: 3,
      message: "正在检测 GPU 环境并拉取官方 llama-server…",
    });
    try {
      const res = await xcnApi.installLlamaRuntime({ backend, force });
      setStatus(res.llama_server);
      setInstallState(res.install_state);
      const msg = res.message || "已自动安装官方 llama-server";
      setResult({ text: msg });
      showToast(msg, false);
      onInstalled?.();
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      setResult({ text: message, failed: true });
      showToast(message, true);
    } finally {
      setInstalling(false);
    }
  }

  return (
    <SettingsBlock title="本地 GGUF 引擎（官方 llama-server · 自动托管）">
      <div className="flex min-w-0 flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2">
          <Badge variant={needsRepair ? "destructive" : status?.found ? "secondary" : "outline"} className="shrink-0 px-2 py-0.5 text-[11px]">
            {needsRepair
              ? "缺少 CUDA 运行库（将回退 CPU，点击修复）"
              : status?.found
                ? (versionBadges ? `已就绪 · ${versionBadges}` : "已检测到 llama-server")
                : "未安装（首次使用自动安装）"}
          </Badge>
          <span
            className="min-w-0 flex-1 break-all font-mono text-[11px] text-muted-foreground"
            title={primaryDevice || status?.path || status?.bin_dir || binDirFallback}
          >
            {needsRepair
              ? "检测到缺少对应 CUDA 运行库，下次使用或点击下方按钮将自动补齐 GPU 依赖。"
              : status?.found
                ? (primaryDevice ? `${primaryDevice}` : (status.path || "就绪"))
                : "无需手动下载：首次调用本地 GGUF 模型时将自动匹配 GPU 并安装，也可点击下方按钮预装。"}
          </span>
        </div>
      </div>
      <div className="flex flex-wrap items-end gap-2">
        <div className="min-w-44 flex-1">
          <SettingsSelect
            label="安装后端选择"
            value={backend}
            choices={LLAMA_BACKENDS}
            disabled={disabled || busy}
            portalContainer={portalContainer}
            onValueChange={(value) => setBackend(value as "auto" | "cuda" | "vulkan" | "cpu")}
          />
        </div>
        <Button
          type="button"
          size="sm"
          variant={status?.found && !needsRepair ? "outline" : "default"}
          disabled={disabled || busy}
          onClick={() => void handleInstall(Boolean(status?.found))}
        >
          {busy ? (
            <Loader2 aria-hidden="true" className="size-3.5 motion-safe:animate-spin" />
          ) : (
            <DownloadCloud aria-hidden="true" className="size-3.5" />
          )}
          {busy ? `安装中 ${pct}%` : (needsRepair ? "自动补齐 CUDA 依赖" : status?.found ? "更新至最新版" : "立即自动安装")}
        </Button>
      </div>
      {busy && (
        <div className="grid gap-1.5">
          <div className="h-1.5 w-full overflow-hidden rounded-full bg-secondary">
            <div className="h-full bg-primary transition-[width] duration-200" style={{ width: `${Math.max(4, pct)}%` }} />
          </div>
          <p className="m-0 text-[11px] text-muted-foreground">
            {installState?.message || "正在自动安装官方 llama-server…"}
          </p>
        </div>
      )}
      {result && <Notice result={result} />}
      <details className="rounded-lg border border-border/80 bg-secondary/30 px-3">
        <summary className="cursor-pointer py-2 text-xs font-medium text-muted-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
          高级：手动指定已有 llama-server 路径（通常无需配置）
        </summary>
        <div className="pb-3 pt-1">
          <label className={FIELD_CLASS}>
            自定义 llama-server 路径（留空则自动使用插件内置目录或系统 PATH）
            <Input
              value={customPath}
              placeholder="留空自动托管"
              className="font-mono"
              onChange={(event) => onCustomPathChange(event.currentTarget.value)}
            />
          </label>
        </div>
      </details>
    </SettingsBlock>
  );
}

function RuntimeSettings({
  active, settings, directories, llamaServer, patch, pathDrafts, onPathChange, disabled, pending, onRegenerateToken, onCopyToken, onCopyDirectory, onRestartRequired, portalContainer,
}: PortalProps & {
  active: boolean;
  settings: Pick<SettingsSections, "paths" | "replay" | "vram"> & { externalAccess: ExternalAccess };
  directories?: PluginDirectoriesSummary;
  llamaServer?: LlamaServerStatus;
  patch: PatchSection;
  pathDrafts: PathDrafts;
  onPathChange: (key: keyof PathDrafts, value: string) => void;
  disabled: boolean;
  pending: PendingAction | null;
  onRegenerateToken: () => void;
  onCopyToken: () => void;
  onCopyDirectory: (path: string, label: string) => void;
  onRestartRequired?: (info: { afterCommit?: string; message?: string }) => void;
}) {
  const { vram, replay, paths, externalAccess } = settings;
  const token = externalAccess.bearer_token;
  const resDirs = directories?.resources;
  const runDirs = directories?.runtime;
  const resourceEntries: ReadonlyArray<readonly [string, string]> = [
    ["llama-server 可执行程序", resDirs?.llama_cpp_bin || "resources/bin/llama.cpp/"],
    ["指令模板 (Skills)", resDirs?.skills || "resources/skills/"],
    ["随机词表 (Wildcards)", resDirs?.wildcards || "resources/wildcards/"],
    ["标签词典 (Tags)", resDirs?.tags || "resources/tags/"],
    ["自定义标签 CSV", resDirs?.custom_tags_file || "resources/tags/custom_tags.csv"],
    ["本地 LLM 模型", resDirs?.llm_models || "resources/models/llm/"],
    ["WD14 反推模型", resDirs?.tagger_models || "resources/models/tagger/"],
    ["Python 文本工具", resDirs?.processors || "resources/processors/"],
    ["清洗规则集 (Rules)", resDirs?.rules || "resources/rules/"],
    ["提示词库 (Prompts)", resDirs?.prompts || "resources/prompts/"],
  ];
  const runtimeEntries: ReadonlyArray<readonly [string, string]> = [
    ["运行配置文件", runDirs?.config_file || "runtime/config.json"],
    ["主数据库 (会话/历史)", runDirs?.db_file || "runtime/db/every_prompt.db"],
    ["会话图片附件", runDirs?.attachments || "runtime/attachments/"],
    ["词典索引缓存 (可删重建)", runDirs?.tag_index_db || "runtime/cache/tag_index.db"],
    ["词表偏移缓存 (可删重建)", runDirs?.wildcard_index || "runtime/cache/wildcard_idx/"],
  ];
  return (
    <div className="grid min-w-0 gap-3">
      <PluginUpdateCard active={active} onRestartRequired={onRestartRequired} />
      <fieldset disabled={disabled} className="grid min-w-0 gap-3">
      <SettingsBlock title="显存与缓存管理">
        <div className={GRID_CLASS}>
          <SettingsNumber
            label="默认显存保留时长（秒，0 = 用完立即释放）"
            value={vram.keep_alive_sec ?? 300}
            placeholder="300"
            min={0}
            max={3600}
            onChange={(keep_alive_sec) => patch("vram", { keep_alive_sec: keep_alive_sec ?? 300 })}
          />
          <SettingsNumber
            label="内存安全预留（GB，避免影响 ComfyUI）"
            value={vram.ram_reserve_gb ?? 6.0}
            placeholder="6.0"
            step={0.5}
            min={1}
            max={64}
            onChange={(ram_reserve_gb) => patch("vram", { ram_reserve_gb: ram_reserve_gb ?? 6.0 })}
          />
          <SettingsSwitch
            label="mmap 模式下启动前预载模型权重到内存（dio/none 模式自动跳过）"
            checked={Boolean(vram.preload_to_ram)}
            onChange={(preload_to_ram) => patch("vram", { preload_to_ram })}
          />
          <SettingsSwitch
            label="ComfyUI 出图前自动释放显存（保留内存预载）"
            checked={vram.unload_before_comfy_queue !== false}
            onChange={(unload_before_comfy_queue) => patch("vram", { unload_before_comfy_queue })}
          />
          <SettingsSwitch label="加载本地模型前释放 ComfyUI 显存" checked={vram.free_comfy_vram_before_load !== false}
            onChange={(free_comfy_vram_before_load) => patch("vram", { free_comfy_vram_before_load })} />
          <SettingsSwitch label="多角色串行加载（同时仅保留 1 个本地模型）" checked={vram.strict_serial_unload !== false}
            onChange={(strict_serial_unload) => patch("vram", { strict_serial_unload })} />
        </div>
      </SettingsBlock>
      <SettingsBlock title="默认重算与重试设置">
        <div className="grid min-w-0 gap-3 sm:grid-cols-3">
          <SettingsSelect label="失败处理方式" value={replay.default_fallback_policy} choices={FALLBACK_POLICIES}
            disabled={disabled} portalContainer={portalContainer}
            onValueChange={(default_fallback_policy) => patch("replay", { default_fallback_policy })} />
          <SettingsNumber label="单步最大图片数（1–32）" value={replay.max_images} min={1} max={32}
            onChange={(value) => patch("replay", { max_images: value ?? REPLAY_DEFAULTS.max_images })} />
          <SettingsNumber label="接口失败重试（0–2 次）" value={replay.default_max_retries} min={0} max={2}
            onChange={(value) => patch("replay", { default_max_retries: value ?? REPLAY_DEFAULTS.default_max_retries })} />
        </div>
      </SettingsBlock>
      <SettingsBlock title="插件专属目录总览（resources / runtime）">
        <p className="m-0 text-xs text-muted-foreground">
          所有可配置资源统一收口在 <code>resources/</code> 同级目录下，所有运行时状态与可重建缓存统一收口在 <code>runtime/</code>，插件启动时自动创建。
        </p>
        <dl className="m-0 grid min-w-0 gap-2 text-xs sm:grid-cols-2">
          {resourceEntries.map(([label, dirPath]) => (
            <div key={label} className="grid min-w-0 gap-1 rounded-md border border-border/80 bg-secondary/40 px-2.5 py-2">
              <dt className="text-[11px] font-medium text-muted-foreground">{label}</dt>
              <dd className="m-0 flex min-w-0 items-center justify-between gap-1.5">
                <code className="min-w-0 truncate font-mono text-[11px] text-foreground" title={dirPath}>{dirPath}</code>
                <Button
                  type="button"
                  size="icon"
                  variant="ghost"
                  className="size-6 shrink-0"
                  aria-label={`复制${label}路径`}
                  onClick={() => onCopyDirectory(dirPath, label)}
                >
                  <Copy aria-hidden="true" className="size-3" />
                </Button>
              </dd>
            </div>
          ))}
        </dl>
        <details className="rounded-lg border border-border/80 bg-secondary/35 px-3">
          <summary className="cursor-pointer py-2 text-xs font-medium text-muted-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
            运行时目录与缓存路径（runtime/）
          </summary>
          <dl className="m-0 grid min-w-0 gap-2 pb-3 text-xs sm:grid-cols-2">
            {runtimeEntries.map(([label, dirPath]) => (
              <div key={label} className="grid min-w-0 gap-1 rounded-md border border-border/70 bg-background/60 px-2.5 py-1.5">
                <dt className="text-[11px] text-muted-foreground">{label}</dt>
                <dd className="m-0 flex min-w-0 items-center justify-between gap-1.5">
                  <code className="min-w-0 truncate font-mono text-[11px] text-foreground" title={dirPath}>{dirPath}</code>
                  <Button
                    type="button"
                    size="icon"
                    variant="ghost"
                    className="size-6 shrink-0"
                    aria-label={`复制${label}路径`}
                    onClick={() => onCopyDirectory(dirPath, label)}
                  >
                    <Copy aria-hidden="true" className="size-3" />
                  </Button>
                </dd>
              </div>
            ))}
          </dl>
        </details>
      </SettingsBlock>
      <LlamaServerRuntimeCard
        active={active}
        initialStatus={llamaServer}
        customPath={paths.llama_server_path ?? ""}
        binDirFallback={resDirs?.llama_cpp_bin || "resources/bin/llama.cpp/"}
        disabled={disabled}
        portalContainer={portalContainer}
        onCustomPathChange={(val) => patch("paths", { llama_server_path: val })}
      />
      <SettingsBlock title="额外本地模型扫描目录">
        <div className={GRID_CLASS}>
          {SCAN_PATHS.map(([key, label]) => (
            <label className={FIELD_CLASS} key={key}>
              {label}
              <Textarea
                rows={2}
                value={pathDrafts[key] ?? (paths[key] ?? []).join("\n")}
                placeholder="多个目录用换行或分号分隔"
                className="resize-y font-mono"
                onChange={(event) => onPathChange(key, event.currentTarget.value)}
              />
            </label>
          ))}
          <SettingsSwitch label="自动发现 ComfyUI 模型目录" checked={paths.auto_discover_comfy_assets !== false}
            onChange={(auto_discover_comfy_assets) => patch("paths", { auto_discover_comfy_assets })} />
          <SettingsSwitch label="自动发现 LM Studio 模型" checked={paths.auto_discover_lmstudio !== false}
            onChange={(auto_discover_lmstudio) => patch("paths", { auto_discover_lmstudio })} />
        </div>
      </SettingsBlock>
      <SettingsBlock title="外部 MCP 全局设置">
        <SettingsSwitch label="允许本机免认证访问 MCP" checked={externalAccess.allow_unauthenticated_loopback !== false}
          onChange={(allow_unauthenticated_loopback) => patch("external_access", { allow_unauthenticated_loopback })} />
        <div className="grid gap-2 rounded-md border border-border bg-secondary/55 p-3">
          <p className="m-0 text-xs text-muted-foreground">全局默认设置，建议在角色管理中为每个 MCP 角色单独配置权限与 Token。</p>
          <div className={cn(GRID_CLASS, "gap-y-1")}>
            <SettingsSwitch label="允许全局局域网访问" checked={externalAccess.allow_remote}
              onChange={(allow_remote) => patch("external_access", { allow_remote })} />
            {MCP_PERMISSIONS.slice(0, 3).map(([key, label]) => (
              <SettingsSwitch key={key} label={`全局${label}`} checked={externalAccess[key]}
                onChange={(value) => patch("external_access", { [key]: value })} />
            ))}
          </div>
          <div className="flex flex-wrap items-end gap-2">
            <label className={cn(FIELD_CLASS, "flex-1 basis-48")}>
              全局 Bearer Token
              <Input readOnly value={token} placeholder="开启全局局域网访问并保存后生成" className="font-mono" />
            </label>
            <Button className={ACTION_CLASS} disabled={!token || token === "***"} onClick={onCopyToken}>
              <Copy aria-hidden="true" className="size-3.5" /> 复制 Token
            </Button>
            <Button className={ACTION_CLASS} onClick={onRegenerateToken}>
              <RefreshCw aria-hidden="true" className="size-3.5" /> {pending === "legacy-token" ? "生成中…" : "重新生成"}
            </Button>
          </div>
        </div>
      </SettingsBlock>
    </fieldset>
    </div>
  );
}

function RoleList({
  groups, selectedKey, models, loading, disabled, onSelect, onScan, onLlmPreset, onTaggerPreset, onMcpPreset, portalContainer,
}: PortalProps & {
  groups: ReadonlyArray<{ label: string; entries: RoleSummary[] }>;
  selectedKey: string;
  models: DiscoveryItem[];
  loading: boolean;
  disabled: boolean;
  onSelect: (key: string) => void;
  onScan: () => void;
  onLlmPreset: (preset: LlmPreset) => void;
  onTaggerPreset: () => void;
  onMcpPreset: () => void;
}) {
  const [adding, setAdding] = useState(false);
  const [showDiscovery, setShowDiscovery] = useState(false);
  const discoveryId = useId();
  function choosePreset(action: () => void) {
    setAdding(false);
    setShowDiscovery(false);
    action();
  }
  return (
    <aside className={cn(PANEL_CLASS, "flex min-h-0 flex-col md:h-full md:overflow-hidden")} aria-label="角色列表">
      <div className="flex shrink-0 flex-wrap items-center gap-1.5 border-b border-border px-2.5 py-2">
        <Popover open={adding} onOpenChange={setAdding}>
          <PopoverTrigger asChild>
            <Button size="sm" variant="outline" disabled={disabled || loading}>
              <Plus aria-hidden="true" className="size-3.5" /> 新增角色 <ChevronDown aria-hidden="true" className="size-3 text-muted-foreground" />
            </Button>
          </PopoverTrigger>
          <PopoverContent container={portalContainer} align="start" className={cn(
            "grid w-[min(18rem,85vw)] max-h-[var(--radix-popover-content-available-height)] gap-0.5 p-1.5",
            SCROLL_CLASS,
          )}>
            <span className="px-2 py-1 text-[11px] font-medium text-muted-foreground">语言模型</span>
            {LLM_PRESETS.map((preset) => (
              <Button key={preset.name} variant="ghost" className="h-auto min-h-8 justify-start gap-2 px-2 text-left text-xs text-foreground whitespace-normal"
                onClick={() => choosePreset(() => onLlmPreset(preset))}>
                <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-info" aria-hidden="true" />
                {preset.name}
              </Button>
            ))}
            <div className="my-1 h-px bg-border" />
            <span className="px-2 py-1 text-[11px] font-medium text-muted-foreground">图片反推</span>
            <Button variant="ghost" className="justify-start gap-2 px-2 text-xs text-foreground" onClick={() => choosePreset(onTaggerPreset)}>
              <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-warning" aria-hidden="true" />
              WD14 图片反推
            </Button>
            <div className="my-1 h-px bg-border" />
            <span className="px-2 py-1 text-[11px] font-medium text-muted-foreground">外部 MCP 角色</span>
            <Button variant="ghost" className="justify-start gap-2 px-2 text-xs text-foreground" onClick={() => choosePreset(onMcpPreset)}>
              <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-info" aria-hidden="true" />
              外部 MCP 角色
            </Button>
          </PopoverContent>
        </Popover>
        <Button size="sm" variant={showDiscovery ? "secondary" : "outline"} aria-expanded={showDiscovery} aria-controls={discoveryId}
          onClick={() => setShowDiscovery((show) => !show)}>
          <ScanSearch aria-hidden="true" className="size-3.5 text-muted-foreground" /> <span className="tabular-nums">发现 ({models.length})</span>
        </Button>
      </div>
      <div className={cn("max-h-[min(38vh,20rem)] min-h-0 flex-1 space-y-3 p-2 md:max-h-none", SCROLL_CLASS)}>
        <section id={discoveryId} className={cn("gap-2 rounded-lg border border-border bg-background p-2", showDiscovery ? "grid" : "hidden")}>
          <div className="flex items-center justify-between gap-1 px-0.5">
            <h3 className="m-0 text-xs font-medium text-foreground">未添加的本地模型</h3>
            <div className="flex items-center gap-0.5">
              <Button size="icon" variant="ghost" aria-label="刷新扫描" title="刷新扫描" disabled={disabled || loading} onClick={onScan}>
                <RefreshCw aria-hidden="true" className={cn("size-3.5", loading && "motion-safe:animate-spin")} />
              </Button>
              <Button size="icon" variant="ghost" aria-label="收起" title="收起" onClick={() => setShowDiscovery(false)}>
                <X aria-hidden="true" className="size-3.5" />
              </Button>
            </div>
          </div>
          {loading && <p role="status" className="px-0.5 text-xs text-muted-foreground">正在扫描模型…</p>}
          {models.length ? (
            <ul className="m-0 list-none space-y-1.5 p-0">
              {models.map((model) => (
                <DiscoveryRow key={model.key} model={{ ...model, enroll: () => choosePreset(model.enroll) }} disabled={disabled || loading} />
              ))}
            </ul>
          ) : !loading ? <p className="px-0.5 text-xs text-muted-foreground">扫描目录下暂无新模型</p> : null}
        </section>
        {groups.map(({ label, entries }) => (
          <section className="grid gap-1" key={label}>
            <div className="flex items-center justify-between px-2 py-0.5">
              <h3 className="m-0 text-[11px] font-medium text-muted-foreground">{label}</h3>
              <span className="font-mono text-[10.5px] text-muted-foreground/75 tabular-nums">{entries.length}</span>
            </div>
            {entries.length ? (
              <ul className="m-0 list-none space-y-1 p-0">
                {entries.map((role) => (
                  <li key={role.key}>
                    <button
                      type="button"
                      aria-pressed={role.key === selectedKey}
                      title={role.name}
                      onClick={() => onSelect(role.key)}
                      className={cn(
                        "grid min-h-11 w-full min-w-0 gap-1.5 rounded-md border border-transparent px-2.5 py-2 text-left transition-colors duration-150 hover:bg-accent/60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring",
                        role.key === selectedKey && "border-input bg-accent",
                        role.disabled && "opacity-60",
                      )}
                    >
                      <span className="flex min-w-0 items-center gap-2">
                        <span className={cn("h-1.5 w-1.5 shrink-0 rounded-full", protocolDotClass(role.protocol, role.disabled))} />
                        <span className="truncate text-xs font-medium text-foreground">{role.name}</span>
                      </span>
                      <RoleBadges role={role} compact />
                    </button>
                  </li>
                ))}
              </ul>
            ) : <p className="px-2 py-1 text-xs text-muted-foreground/75">暂无角色</p>}
          </section>
        ))}
      </div>
    </aside>
  );
}

async function quickTag(file: File, settings: GlobalTagger) {
  if (file.type && !file.type.startsWith("image/")) throw new Error("请选择图片文件");
  const { attachment } = await xcnApi.uploadAttachmentFile(file);
  try {
    const { roles: _roles, ...overrides } = settings;
    const result = await xcnApi.tagImages([attachment.filename], overrides);
    return typeof result.tags_text === "string" && result.tags_text ? result.tags_text : "（未检测到满足阈值的标签）";
  } finally {
    await xcnApi.deleteAttachment(attachment.filename).catch(() => undefined);
  }
}

export function RolesSettingsTab({ active, portalContainer, config, onConfigSaved, onLifecycleUpdate, onPluginRestartRequired, hideSkillsSubTab }: RolesSettingsTabProps) {
  const [section, setSection] = useState<SettingsSection>("roles");
  const [data, setData] = useState<ConfigResponse | null>(null);
  const [edits, setEdits] = useState<SettingsPatch>({});
  const [pathDrafts, setPathDrafts] = useState<PathDrafts>({});
  const [mcpItems, setMcpItems] = useState<McpRoleConfig[] | null>(null);
  const [mcpEdits, setMcpEdits] = useState<Record<string, McpRoleEdits>>({});
  const [selectedKey, setSelectedKey] = useState("");
  const [loading, setLoading] = useState(true);
  const [scan, setScan] = useState(0);
  const [loadError, setLoadError] = useState("");
  const [pending, setPending] = useState<PendingAction | null>(null);
  const [notice, setNotice] = useState<Result | null>(null);
  const [testingKey, setTestingKey] = useState("");
  const [trial, setTrial] = useState<(Result & { key: string }) | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<McpRoleConfig | null>(null);
  const [createMcpError, setCreateMcpError] = useState<string>("");
  const [createMcpDraft, setCreateMcpDraft] = useState<{
    name: string;
    id: string;
    description: string;
    allow_read_post: boolean;
    allow_map: boolean;
    allow_run: boolean;
    allow_remote: boolean;
  } | null>(null);
  const loadVersion = useRef(0);

  const adoptConfig = useCallback((response: ConfigResponse) => {
    setData((previous) => mergeFnMetadata(response, previous));
    setMcpItems(response.mcp_roles ?? response.config.external_access?.mcp_roles ?? []);
  }, []);

  useEffect(() => {
    if (active) setSection("roles");
  }, [active]);

  useEffect(() => {
    if (!active) return;
    const version = ++loadVersion.current;
    setLoading(true);
    setLoadError("");
    void xcnApi.getConfig()
      .then((response) => {
        if (loadVersion.current === version) adoptConfig(response);
      })
      .catch((error: unknown) => {
        if (loadVersion.current === version) setLoadError(error instanceof Error ? error.message : String(error));
      })
      .finally(() => {
        if (loadVersion.current === version) setLoading(false);
      });
    return () => { ++loadVersion.current; };
  }, [active, adoptConfig, scan]);

  const base = data?.config ?? config;
  if (!base) {
    return (
      <div className="p-4">
        <div className={cn(PANEL_CLASS, "grid gap-2 p-4")}>
          <Notice result={{ text: loadError || "正在加载角色配置…", failed: Boolean(loadError) }} />
          {loadError && <Button className="justify-self-start" onClick={() => setScan((count) => count + 1)}>重试</Button>}
        </div>
      </div>
    );
  }

  const tab = hideSkillsSubTab && section === "skills" ? "roles" : section;
  const llm = { ...base.llm, ...edits.llm };
  const profiles = llm.profiles ?? [];
  const tagger: GlobalTagger = { ...base.tagger, ...edits.tagger };
  const taggerRoles = tagger.roles ?? [];
  const roles: RoleOptions = { allow_unmanaged_local_models: false, disabled_fn_ids: [], ...base.roles, ...edits.roles };
  const paths = { ...base.paths, ...edits.paths };
  const vram = { ...base.vram, ...edits.vram };
  const replay = { ...REPLAY_DEFAULTS, ...base.replay, ...edits.replay };
  const externalAccess = { ...EXTERNAL_DEFAULTS, ...base.external_access, ...edits.external_access };
  const mcpRoles = mcpItems ?? externalAccess.mcp_roles ?? [];
  const mcpTools = data?.mcp_tools ?? [];
  const disabledMcpTools = new Set(
    (externalAccess.disabled_mcp_tools ?? []).map((t) => String(t || "").trim()).filter(Boolean)
  );
  const enabledMcpToolsCount = mcpTools.filter((t) => !disabledMcpTools.has(t.name)).length;
  const llmModels = data?.llm_models ?? [];
  const taggerModels = data?.tagger_models ?? [];
  const busy = pending !== null || loading;
  const actionLocked = busy || Boolean(testingKey);
  const dirty = Object.keys(edits).length > 0 || Object.keys(pathDrafts).length > 0;
  const disabledFnIds = new Set(roles.disabled_fn_ids.map(fnId));
  const managedPaths = new Set(profiles.map((profile) => modelPathKey(profile.model_path)).filter(Boolean));
  const managedTaggers = new Set(taggerRoles.map((role) => role.model.trim().toLowerCase()));

  function patchSection<Section extends keyof SettingsSections>(name: Section, patch: Partial<SettingsSections[Section]>) {
    setEdits((previous) => ({ ...previous, [name]: { ...previous[name], ...patch } }));
    setNotice(null);
    setTrial(null);
  }

  function toggleMcpTool(toolName: string, enabled: boolean) {
    const next = new Set(disabledMcpTools);
    if (enabled) next.delete(toolName);
    else next.add(toolName);
    patchSection("external_access", { disabled_mcp_tools: Array.from(next) });
  }

  function enableAllMcpTools() {
    patchSection("external_access", { disabled_mcp_tools: [] });
  }

  function editProfile(index: number, patch: Partial<LlmProfile>) {
    const nextProfiles = profiles.map((profile, position) => position === index ? { ...profile, ...patch } : profile);
    patchSection("llm", { profiles: nextProfiles, default_profile: "" });
  }

  function deleteProfile(index: number) {
    const remaining = profiles.filter((_, position) => position !== index);
    patchSection("llm", { profiles: remaining, default_profile: "" });
    setSelectedKey(remaining.length > 0 ? `llm:${Math.min(index, remaining.length - 1)}` : "");
  }

  function addProfile(preset: LlmPreset) {
    const id = newRoleId("llm", profiles);
    const role: LlmProfile = { ...LLM_DEFAULTS, ...preset, id };
    patchSection("llm", { profiles: [...profiles, role], default_profile: "" });
    setSelectedKey(`llm:${profiles.length}`);
  }

  function addTagger(model?: TaggerModelInfo) {
    const role: TaggerRoleConfig = {
      ...TAGGER_DEFAULTS,
      id: newRoleId("wd14", taggerRoles),
      name: model ? prettifyModelName(model.name) || model.name : "WD14 图片反推",
      model: model?.name ?? "",
    };
    patchSection("tagger", { roles: [...taggerRoles, role] });
    setSelectedKey(`tagger:role:${taggerRoles.length}`);
  }

  function editTagger(index: number, patch: Partial<TaggerRoleConfig>) {
    patchSection("tagger", { roles: taggerRoles.map((role, position) => position === index ? { ...role, ...patch } : role) });
  }

  function toggleFn(id: string, enabled: boolean) {
    const otherIds = roles.disabled_fn_ids.filter((value) => fnId(value) !== fnId(id));
    patchSection("roles", { disabled_fn_ids: enabled ? otherIds : [...otherIds, id] });
  }

  async function persist(action: PendingAction, success: string, operation: () => Promise<void>) {
    if (actionLocked) return;
    setPending(action);
    setNotice(null);
    let saved = false;
    try {
      await operation();
      saved = true;
      ++loadVersion.current;
      setLoading(false);
      await notifyConfigSaved(onConfigSaved);
      setNotice({ text: success });
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      setNotice({ text: saved ? `${success}，刷新失败 · ${message}` : message, failed: true });
    } finally {
      setPending(null);
    }
  }

  async function saveConfig() {
    const profileIds = profiles.map(({ id }) => id?.trim() || "");
    const taggerIds = taggerRoles.map(({ id }) => id.trim().toLowerCase());
    if (profileIds.some((id) => !id) || new Set(profileIds).size !== profileIds.length) {
      setNotice({ text: "每个大模型角色都需要唯一的 Profile ID", failed: true });
      return;
    }
    if (taggerIds.some((id) => !id) || new Set(taggerIds).size !== taggerIds.length) {
      setNotice({ text: "每个自定义 WD14 角色都需要唯一的 Role ID", failed: true });
      return;
    }
    const patch: SettingsPatch = { ...edits };
    if (edits.llm?.profiles) {
      patch.llm = { ...edits.llm, default_profile: "", profiles: profiles.map((profile, index) => ({
        ...profile, id: profileIds[index],
      })) };
    }
    if (edits.tagger?.roles) {
      patch.tagger = { ...edits.tagger, roles: taggerRoles.map((role) => ({ ...role, id: role.id.trim() })) };
    }
    for (const [key] of SCAN_PATHS) {
      const input = pathDrafts[key];
      if (input !== undefined) {
        patch.paths = { ...patch.paths, [key]: input.split(/[;\r\n]+/).map((path) => path.trim()).filter(Boolean) };
      }
    }
    await persist("config", "配置已保存", async () => {
      adoptConfig(await xcnApi.saveConfig(patch));
      setEdits({});
      setPathDrafts({});
    });
  }

  function clearMcpEdits(id: string) {
    setMcpEdits((previous) => {
      const { [id]: _removed, ...remaining } = previous;
      return remaining;
    });
  }

  async function runTrial(key: string, run: () => Promise<string>) {
    if (actionLocked) return;
    setTestingKey(key);
    setTrial(null);
    try {
      setTrial({ key, text: await run() });
    } catch (error) {
      setTrial({ key, text: error instanceof Error ? error.message : String(error), failed: true });
    } finally {
      setTestingKey("");
    }
  }

  const groups: { label: string; entries: RoleEntry[] }[] = [
    {
      label: "语言模型",
      entries: profiles.map((profile, index) => ({
        kind: "llm", key: `llm:${index}`, index, profile, name: profile.name?.trim() || profile.id || "未命名语言模型",
        protocol: profile.provider === "openai_api" ? "API" : profile.provider === "transformers_local" ? "LOCAL" : "GGUF",
        vision: profile.provider === "openai_api" ? profile.supports_vision !== false : Boolean(
          profile.mmproj_path || profile.supports_vision || llmModels.some((model) =>
            modelPathKey(model.path) === modelPathKey(profile.model_path) && (model.mmproj_path || model.supports_vision)),
        ),
        singleTurn: profileContext(profile) === "single_turn", disabled: profile.enabled === false,
      })),
    },
    {
      label: "图片反推",
      entries: taggerRoles.map((role, index): RoleEntry => ({
        kind: "tagger", key: `tagger:role:${index}`, index, name: role.name.trim() || role.id || "未命名反推角色", settings: role,
        protocol: taggerProtocol(role.model, taggerModels), vision: true, singleTurn: true, disabled: role.enabled === false,
      })),
    },
    {
      label: "文本工具",
      entries: listFnEntries(data, base.roles?.disabled_fn_ids ?? []).map((entry) => ({
        kind: "fn", key: entry.id, name: entry.name, protocol: "FN", entry,
        singleTurn: entry.spec?.context_policy === "single_turn",
        vision: Boolean(entry.spec && entry.spec.image_input !== "none"), disabled: disabledFnIds.has(fnId(entry.id)),
      })),
    },
    {
      label: "外部 MCP 角色",
      entries: mcpRoles.map((item) => {
        const role = { ...item, ...mcpEdits[item.id] };
        return { kind: "mcp", key: `mcp:${item.id}`, name: role.name.trim() || role.id, protocol: "MCP", disabled: role.enabled === false, role };
      }),
    },
  ];
  const allEntries = groups.flatMap((group) => group.entries);
  const selected = allEntries.find((entry) => entry.key === selectedKey) ?? allEntries[0] ?? null;

  const discovery: DiscoveryItem[] = [
    ...llmModels.filter((model) => model.path && !model.is_embedding && !managedPaths.has(modelPathKey(model.path))).map((model): DiscoveryItem => {
      const transformers = model.format?.toLowerCase() === "transformers";
      const vision = Boolean(model.supports_vision || model.mmproj_path);
      return {
        key: `llm:${model.path}`, name: model.name, path: model.path,
        format: transformers ? "HF Transformers" : model.format?.toUpperCase() || "GGUF",
        quant: model.quant, size: formatSize(model.size_gb), mmproj: model.mmproj_path, vision,
        enroll: () => {
          const singleTurn = /toriigate/i.test(`${model.name} ${model.path}`);
          addProfile({
            name: prettifyModelName(model.name) || model.name, provider: transformers ? "transformers_local" : "llama_server",
            model_path: model.path, mmproj_path: model.mmproj_path ?? "", supports_vision: vision,
            context_policy: singleTurn ? "single_turn" : "multi_turn", image_cardinality: singleTurn ? "take_first" : "merge_all",
          });
        },
      };
    }),
    ...taggerModels.filter((model) => !managedTaggers.has(model.name.trim().toLowerCase())).map((model): DiscoveryItem => ({
      key: `wd14:${model.name}`, name: model.name, path: typeof model.path === "string" ? model.path : undefined,
      format: taggerProtocol(model.name, taggerModels) === "LOCAL" ? "WD14 · ONNX" : "WD14 · TORCH",
      size: formatSize(null, model.size_mb), vision: true, enroll: () => addTagger(model),
    })),
  ];

  const testing = Boolean(selected && testingKey === selected.key);
  const canTest = !actionLocked;
  let editor: ReactNode = null;
  if (selected) {
    switch (selected.kind) {
      case "llm": {
        const { index, profile } = selected;
        editor = <LlmRoleEditor key={selected.key} profile={profile} models={llmModels} portalContainer={portalContainer}
          disabled={busy}
          canTest={canTest} testing={testing}
          onChange={(patch) => editProfile(index, patch)}
          onDelete={() => deleteProfile(index)}
          onTest={() => void runTrial(selected.key, async () => {
            const result = await xcnApi.testLlmProfile(profile);
            return typeof result.message === "string" && result.message ? result.message : "连接测试通过";
          })}
          onPreload={(target) => void runTrial(selected.key, async () => {
            const result = await xcnApi.preloadLlm({ profile_id: profile.id, profile, target });
            if (result.lifecycle) onLifecycleUpdate?.(result.lifecycle);
            return result.message || (target === "ram" ? "已预热到运存 (L1)" : "已载入显存 (L2)");
          })} />;
        break;
      }
      case "tagger": {
        const { index, settings } = selected;
        editor = <TaggerRoleEditor key={selected.key} settings={settings}
          roleId={settings.id} models={taggerModels} portalContainer={portalContainer}
          disabled={busy} canTest={canTest} testing={testing}
          onChange={(patch) => editTagger(index, patch)}
          onIdChange={(id) => editTagger(index, { id })}
          onDelete={() => {
            const remaining = taggerRoles.filter((_, position) => index !== position);
            patchSection("tagger", { roles: remaining });
            setSelectedKey(remaining.length > 0 ? `tagger:role:${Math.min(index, remaining.length - 1)}` : "");
          }}
          onTest={(file) => void runTrial(selected.key, () => quickTag(file, { ...tagger, ...settings }))} />;
        break;
      }
      case "fn":
        editor = <FnRoleEditor key={selected.key} entry={selected.entry} enabled={!selected.disabled} disabled={busy}
          canTest={canTest} testing={testing} onEnabledChange={(enabled) => toggleFn(selected.entry.id, enabled)}
          onTest={(sample) => void runTrial(selected.key, async () => {
            const result = await xcnApi.testFnProcessor({ fn_id: selected.entry.id, text: sample });
            return (result.output_text ?? result.result ?? result.text) || "（无文本输出）";
          })} />;
        break;
      case "mcp": {
        const { role } = selected;
        editor = <McpRoleEditor key={selected.key} role={role} pending={pending} disabled={actionLocked}
          onChange={(patch) => {
            setMcpEdits((previous) => ({ ...previous, [role.id]: { ...previous[role.id], ...patch } }));
            setNotice(null);
          }}
          onSave={() => void persist("mcp-save", "MCP 角色已保存", async () => {
            const result = await xcnApi.updateMcpRole(role.id, mcpEdits[role.id] ?? {});
            setMcpItems(result.items);
            clearMcpEdits(role.id);
          })}
          onRotate={() => void persist("mcp-rotate", "MCP 密钥已轮换", async () => {
            const result = await xcnApi.rotateMcpRoleSecret(role.id);
            setMcpItems(result.items);
          })}
          onDelete={() => setDeleteTarget(role)} />;
        break;
      }
    }
  }

  return (
    <Tabs value={tab} onValueChange={(value) => setSection(value as SettingsSection)} className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden text-foreground">
      <div className="z-10 grid min-w-0 shrink-0 gap-2 border-b border-border bg-background/95 px-4 pt-3 pb-2.5 backdrop-blur-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <TabsList aria-label="角色与设置" className="max-w-full flex-wrap">
            <TabsTrigger value="roles" className={TAB_TRIGGER_CLASS}>角色管理</TabsTrigger>
            <TabsTrigger value="mcp_tools" className={cn(TAB_TRIGGER_CLASS, "gap-1.5")}>
              MCP 工具
              {mcpTools.length > 0 && (
                <Badge variant="pill" className="px-1.5 py-0 text-[10px] tabular-nums">
                  {enabledMcpToolsCount}/{mcpTools.length}
                </Badge>
              )}
            </TabsTrigger>
            {!hideSkillsSubTab && <TabsTrigger value="skills" className={TAB_TRIGGER_CLASS}>指令模板</TabsTrigger>}
            <TabsTrigger value="runtime" className={TAB_TRIGGER_CLASS}>运行设置</TabsTrigger>
          </TabsList>
          {tab !== "skills" && (
            <div className="flex flex-wrap items-center gap-2">
              {dirty && <span className="inline-flex items-center gap-1.5 text-xs text-muted-foreground"><span className="h-1.5 w-1.5 rounded-full bg-warning" />有未保存更改</span>}
              <Button variant="default" size="sm" disabled={actionLocked || !dirty} onClick={() => void saveConfig()}>
                <Save aria-hidden="true" className="size-3.5" /> {pending === "config" ? "正在保存…" : "保存配置"}
              </Button>
            </div>
          )}
        </div>
        {tab !== "skills" && notice && <Notice result={notice} />}
      </div>
      {loadError && (
        <div className="flex shrink-0 flex-wrap items-center gap-2 px-4 pt-3">
          <Notice result={{ text: loadError, failed: true }} />
          <Button size="sm" disabled={actionLocked} onClick={() => setScan((count) => count + 1)}>重新加载</Button>
        </div>
      )}
      <TabsContent
        value="roles"
        forceMount
        className={cn(
          "mt-0 min-h-0 min-w-0 flex-1 p-4",
          tab !== "roles" ? "hidden" : cn("flex flex-col md:overflow-hidden", SCROLL_CLASS)
        )}
      >
        <div className="grid min-h-0 min-w-0 flex-1 items-start gap-3 md:grid-cols-[260px_minmax(0,1fr)] md:grid-rows-[minmax(0,1fr)] md:items-stretch lg:grid-cols-[290px_minmax(0,1fr)]">
          <RoleList groups={groups} selectedKey={selected?.key ?? ""} models={discovery} loading={loading}
            disabled={actionLocked} portalContainer={portalContainer}
            onSelect={setSelectedKey} onScan={() => setScan((count) => count + 1)}
            onLlmPreset={addProfile} onTaggerPreset={() => addTagger()}
            onMcpPreset={() => {
              setNotice(null);
              setCreateMcpDraft({
                name: "",
                id: "",
                description: "",
                allow_read_post: true,
                allow_map: true,
                allow_run: false,
                allow_remote: false,
              });
            }} />
          <section className={cn(PANEL_CLASS, "grid min-h-0 content-start gap-3 p-3 sm:p-4 md:h-full md:overflow-y-auto md:overflow-x-hidden [scrollbar-gutter:stable]")} aria-label="角色详情">
            {selected ? (
              <>
                <div className="grid min-w-0 gap-1.5 border-b border-border pb-3">
                  <h2 className="m-0 text-sm font-semibold break-words">{selected.name}</h2>
                  <RoleBadges role={selected} />
                </div>
                {editor}
                {trial?.key === selected.key && (
                  <Notice result={trial} className={cn("max-h-48 rounded-md border border-border bg-secondary p-2.5 font-mono whitespace-pre-wrap", SCROLL_CLASS)} />
                )}
              </>
            ) : (
              <p className="m-0 py-6 text-center text-xs text-muted-foreground">
                暂无选中的角色。可点击左侧「发现」添加本地模型，或点击「新增角色」手动创建。
              </p>
            )}
          </section>
        </div>
      </TabsContent>
      <TabsContent value="mcp_tools" forceMount className={cn("mt-0 min-h-0 min-w-0 flex-1 p-4", SCROLL_CLASS, tab !== "mcp_tools" && "hidden")}>
        <McpToolsPanel
          tools={mcpTools}
          disabledTools={disabledMcpTools}
          disabled={busy}
          onToggleTool={toggleMcpTool}
          onEnableAll={enableAllMcpTools}
        />
      </TabsContent>
      {!hideSkillsSubTab && (
        <TabsContent value="skills" forceMount className={cn("mt-0 min-h-0 min-w-0 flex-1 p-4", SCROLL_CLASS, tab !== "skills" && "hidden")}>
          <SkillsSubTab active={active && tab === "skills"} onConfigSaved={onConfigSaved} />
        </TabsContent>
      )}
      <TabsContent value="runtime" forceMount className={cn("mt-0 min-h-0 min-w-0 flex-1 p-4", SCROLL_CLASS, tab !== "runtime" && "hidden")}>
        <RuntimeSettings
          active={active && tab === "runtime"}
          settings={{ vram, replay, paths, externalAccess }}
          directories={data?.directories}
          llamaServer={data?.llama_server}
          patch={patchSection}
          pathDrafts={pathDrafts}
          onPathChange={(key, value) => {
            setPathDrafts((previous) => ({ ...previous, [key]: value }));
            setNotice(null);
          }}
          pending={pending}
          disabled={actionLocked}
          portalContainer={portalContainer}
          onCopyDirectory={(dirPath, label) => void copyExternalAccessText(dirPath, `${label}路径`).then(setNotice)}
          onCopyToken={() => void copyExternalAccessText(externalAccess.bearer_token, "全局 Bearer Token").then(setNotice)}
          onRestartRequired={onPluginRestartRequired}
          onRegenerateToken={() => void persist("legacy-token", "全局 Bearer Token 已重新生成", async () => {
            adoptConfig(await xcnApi.saveConfig({}, { regenerate_bearer_token: true }));
          })}
        />
      </TabsContent>

      <Dialog open={createMcpDraft !== null} onOpenChange={(open) => {
        if (!open && pending !== "mcp-create") {
          setCreateMcpDraft(null);
          setCreateMcpError("");
        }
      }}>
        <DialogContent container={portalContainer} className="w-[min(30rem,90vw)]" hideClose>
          <DialogHeader>
            <DialogTitle>新增 MCP 角色</DialogTitle>
            <DialogDescription>
              为每个外部 AI 客户端（如 Cursor、Claude、Codex）创建独立身份，系统将签发专属 Role ID 与 Secret 凭证。
            </DialogDescription>
          </DialogHeader>
          {createMcpDraft && (
            <form
              className="grid gap-3"
              onSubmit={(event) => {
                event.preventDefault();
                const name = createMcpDraft.name.trim();
                const id = createMcpDraft.id.trim().toLowerCase();
                if (!name && !id) {
                  setCreateMcpError("请填写显示名称或 Role ID");
                  return;
                }
                setCreateMcpError("");
                setPending("mcp-create");
                void xcnApi
                  .createMcpRole({
                    name: name || id,
                    ...(id ? { id } : {}),
                    description: createMcpDraft.description.trim(),
                    allow_read_post: createMcpDraft.allow_read_post,
                    allow_map: createMcpDraft.allow_map,
                    allow_run: createMcpDraft.allow_run,
                    allow_remote: createMcpDraft.allow_remote,
                  })
                  .then((response) => {
                    setMcpItems(response.items);
                    setSelectedKey(`mcp:${response.item.id}`);
                    setCreateMcpDraft(null);
                    setCreateMcpError("");
                    setNotice({ text: "MCP 角色已创建", failed: false });
                    onConfigSaved?.();
                  })
                  .catch((error) => {
                    setCreateMcpError(error instanceof Error ? error.message : String(error || "创建失败"));
                  })
                  .finally(() => {
                    setPending(null);
                  });
              }}
            >
              <div className={GRID_CLASS}>
                <label className={FIELD_CLASS}>
                  显示名称
                  <Input
                    autoFocus
                    placeholder="如：Cursor / Claude"
                    value={createMcpDraft.name}
                    disabled={actionLocked}
                    onChange={(event) => {
                      setCreateMcpError("");
                      setCreateMcpDraft({ ...createMcpDraft, name: event.currentTarget.value });
                    }}
                  />
                </label>
                <label className={FIELD_CLASS}>
                  Role ID（可选）
                  <Input
                    placeholder="留空自动生成，如 cursor"
                    value={createMcpDraft.id}
                    disabled={actionLocked}
                    className="font-mono"
                    onChange={(event) => {
                      setCreateMcpError("");
                      setCreateMcpDraft({ ...createMcpDraft, id: event.currentTarget.value });
                    }}
                  />
                </label>
              </div>
              <label className={FIELD_CLASS}>
                描述（可选）
                <Input
                  placeholder="用途备注"
                  value={createMcpDraft.description}
                  disabled={actionLocked}
                  onChange={(event) => {
                    setCreateMcpError("");
                    setCreateMcpDraft({ ...createMcpDraft, description: event.currentTarget.value });
                  }}
                />
              </label>
              <div className={cn(GRID_CLASS, "gap-y-1")}>
                {MCP_PERMISSIONS.map(([key, label]) => (
                  <SettingsSwitch
                    key={key}
                    label={label}
                    checked={createMcpDraft[key]}
                    disabled={actionLocked}
                    onChange={(value) => setCreateMcpDraft({ ...createMcpDraft, [key]: value })}
                  />
                ))}
              </div>
              {createMcpError && <Notice result={{ text: createMcpError, failed: true }} />}
              <DialogFooter>
                <Button type="button" disabled={pending === "mcp-create"} onClick={() => {
                  setCreateMcpDraft(null);
                  setCreateMcpError("");
                }}>取消</Button>
                <Button type="submit" variant="default" disabled={actionLocked || (!createMcpDraft.name.trim() && !createMcpDraft.id.trim())}>
                  {pending === "mcp-create" ? "创建中…" : "创建角色"}
                </Button>
              </DialogFooter>
            </form>
          )}
        </DialogContent>
      </Dialog>

      <Dialog open={deleteTarget !== null} onOpenChange={(open) => {
        if (!open && pending !== "mcp-delete") setDeleteTarget(null);
      }}>
        <DialogContent container={portalContainer} className="w-[min(28rem,88vw)]" hideClose>
          <DialogHeader>
            <DialogTitle>删除 MCP 角色</DialogTitle>
            <DialogDescription>
              删除「{deleteTarget?.name || deleteTarget?.id}」后，该角色的 Token 将立即失效。
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button autoFocus className={ACTION_CLASS} disabled={pending === "mcp-delete"} onClick={() => setDeleteTarget(null)}>取消</Button>
            <Button variant="destructive" className={DELETE_ACTION_CLASS} disabled={actionLocked} onClick={() => {
              if (!deleteTarget) return;
              void persist("mcp-delete", "MCP 角色已删除", async () => {
                const result = await xcnApi.deleteMcpRole(deleteTarget.id);
                setMcpItems(result.items);
                clearMcpEdits(deleteTarget.id);
                setDeleteTarget(null);
                setSelectedKey("");
              });
            }}>{pending === "mcp-delete" ? "删除中…" : "确认删除"}</Button>
          </DialogFooter>
          {notice?.failed && <Notice result={notice} />}
        </DialogContent>
      </Dialog>
    </Tabs>
  );
}
