/**
 * Unified LM Studio-style Searchable Processor Catalog aligned with backend
 * `ProcessorSpec` 4-axis contracts (`BaseProcessor` hierarchy).
 */

import type {
  LlmModelInfo,
  LlmProfile,
  ProcessorSpecInfo,
  TaggerModelInfo,
  TaggerRoleConfig,
} from "./api";

export interface ProcessorCap {
  key: "text" | "vision" | "tag" | "template" | "fn" | "single_turn";
  label: string;
  icon?: string;
}

export type ProcessorKind = "llm" | "tagger" | "template" | "fn";

export type BadgeProtocol = "LOCAL" | "GGUF" | "TORCH" | "API" | "FN" | "ACP" | "MCP" | "ECHO";
export type ContextPolicy = "multi_turn" | "single_turn" | "optional";
export type ImageCardinality = "merge_all" | "take_first" | "take_last" | "strict_one";
export type InvocationMode = "active" | "passive";

export interface ProcessorItem {
  value: string;
  group: string;
  kind: ProcessorKind;
  label: string;
  rawName: string;
  caps: ProcessorCap[];
  quant: string;
  format: string;
  size: string;
  supportsText: boolean;
  supportsImage: boolean;
  supportsContext: boolean;
  contextPolicy: ContextPolicy;
  imageCardinality: ImageCardinality;
  invocation: InvocationMode;
  replayable: boolean;
  badgeProtocol: BadgeProtocol;
  isSpeakOnly?: boolean;
  searchText: string;
}

export interface CatalogSources {
  profiles?: LlmProfile[];
  llmModels?: LlmModelInfo[];
  taggerModels?: TaggerModelInfo[];
  taggerRoles?: TaggerRoleConfig[];
  processors?: ProcessorSpecInfo[];
  allowUnmanagedLocalModels?: boolean;
  disabledFnIds?: string[];
}

export function prettifyModelName(rawName: string): string {
  return String(rawName || "")
    .replace(/\.(gguf|safetensors|onnx)$/i, "")
    .replace(/[-_.](?:IQ\d+_[A-Z0-9]+|Q\d+_[A-Z0-9_]+|BF16|FP16|F16|F32)$/i, "")
    .replace(/[-_]+/g, " ")
    .trim();
}

export function formatSize(sizeGb?: number | null, sizeMb?: number | null): string {
  if (typeof sizeGb === "number" && sizeGb > 0) {
    return `${sizeGb.toFixed(sizeGb >= 10 ? 1 : 2)} GB`;
  }
  if (typeof sizeMb === "number" && sizeMb > 0) {
    return sizeMb >= 1024 ? `${(sizeMb / 1024).toFixed(2)} GB` : `${Math.round(sizeMb)} MB`;
  }
  return "";
}

function isToriiGateName(hay: string): boolean {
  return hay.toLowerCase().includes("toriigate");
}

const BUILTIN_FNS: Array<{
  id: string;
  label: string;
  desc: string;
  search: string;
}> = [
  {
    id: "fn:tag_cleanup",
    label: "标签清洗去重",
    desc: "整词清洗与逗号去重",
    search: "fn:tag_cleanup fn 纯函数 清洗 去重 正义塑炼 cleanup tags",
  },
  {
    id: "fn:extract_tags",
    label: "提取规范标签",
    desc: "从混排文本提取标签",
    search: "fn:extract_tags fn 纯函数 提取 标签 规范 extract tags",
  },
];

function buildTaggerRoleItem(
  role: TaggerRoleConfig,
  taggerModels: TaggerModelInfo[] = [],
  serverSpec?: ProcessorSpecInfo
): ProcessorItem {
  const roleId = String(role.id || "").trim();
  const val = `tagger:role:${roleId}`;
  const modelName = String(role.model || "").trim();
  const matchedModel = (taggerModels || []).find((m) => m.name === modelName);
  const isOnnx =
    modelName.toLowerCase().endsWith(".onnx") ||
    String(matchedModel?.backend || "").toLowerCase() === "onnx";
  const proto: BadgeProtocol =
    serverSpec?.badge_protocol || (isOnnx ? "LOCAL" : "TORCH");
  const imageCardinality: ImageCardinality =
    role.image_cardinality || serverSpec?.image_cardinality || "merge_all";

  return {
    value: val,
    group: "图片反推",
    kind: "tagger",
    label: role.name || roleId,
    rawName: modelName || roleId,
    caps: [
      { key: "vision", label: "图片", icon: "🖼" },
      { key: "tag", label: "标签" },
    ],
    quant: "",
    format: proto,
    size: matchedModel ? formatSize(null, matchedModel.size_mb) : "",
    supportsText: serverSpec ? serverSpec.text_input !== "none" : false,
    supportsImage: serverSpec ? serverSpec.image_input !== "none" : true,
    supportsContext: false,
    contextPolicy: serverSpec?.context_policy || "single_turn",
    imageCardinality,
    invocation: serverSpec?.invocation || "active",
    replayable: serverSpec?.replayable ?? true,
    badgeProtocol: proto,
    searchText: `${role.name || ""} ${roleId} ${modelName} ${proto} wd14 tagger role 反推 图片 tag`.toLowerCase(),
  };
}

function buildSpecProcessorItem(spec: ProcessorSpecInfo): ProcessorItem {
  const isFn = spec.badge_protocol === "FN" || spec.id.startsWith("fn:");
  const isTagger = spec.id === "tagger" || spec.id.startsWith("tagger:");
  const kind: ProcessorKind = isFn ? "fn" : isTagger ? "tagger" : "llm";
  const caps: ProcessorCap[] = [];
  if (spec.text_input !== "none") caps.push({ key: "text", label: "文本" });
  if (spec.image_input !== "none") {
    caps.push({ key: "vision", label: "图片", icon: isTagger ? "🖼" : "👁" });
  }
  if (isTagger) caps.push({ key: "tag", label: "标签" });
  if (isFn) caps.push({ key: "fn", label: "工具" });
  if (spec.context_policy === "single_turn" && kind === "llm") {
    caps.push({ key: "single_turn", label: "单轮" });
  }
  return {
    value: spec.id,
    group: isFn ? "文本工具" : isTagger ? "图片反推" : "语言模型",
    kind,
    label: spec.display_name || spec.id,
    rawName: spec.id,
    caps,
    quant: "",
    format: spec.badge_protocol,
    size: isFn ? "0 显存" : "",
    supportsText: spec.text_input !== "none",
    supportsImage: spec.image_input !== "none",
    supportsContext: spec.context_policy !== "single_turn",
    contextPolicy: spec.context_policy,
    imageCardinality: spec.image_cardinality,
    invocation: spec.invocation,
    replayable: spec.replayable,
    badgeProtocol: spec.badge_protocol,
    searchText: `${spec.id} ${spec.display_name} ${spec.badge_protocol} ${spec.source || ""} ${spec.filename || ""}${
      isFn ? " fn 纯函数" : isTagger ? " wd14 tagger 反推 图片 tag" : " llm"
    }`.toLowerCase(),
  };
}

/**
 * Build the flat unified processor catalog from live backend config + discovered models + backend ProcessorSpecs.
 */
export function buildProcessorCatalog({
  profiles = [],
  llmModels = [],
  taggerModels = [],
  taggerRoles = [],
  processors = [],
  disabledFnIds = [],
}: CatalogSources = {}): ProcessorItem[] {
  const items: ProcessorItem[] = [];
  const seenValues = new Set<string>();
  const specById = new Map<string, ProcessorSpecInfo>();
  for (const spec of processors || []) {
    if (spec?.id) specById.set(spec.id, spec);
  }

  const disabledFnSet = new Set(
    (disabledFnIds || []).map((id) => String(id || "").trim()).filter(Boolean)
  );
  const isFnDisabled = (id: string): boolean => {
    if (disabledFnSet.has(id)) return true;
    if (id.startsWith("fn:") && disabledFnSet.has(id.slice(3))) return true;
    if (!id.startsWith("fn:") && disabledFnSet.has(`fn:${id}`)) return true;
    return false;
  };

  const normalizeModelPath = (value?: string | null): string =>
    String(value || "")
      .trim()
      .replace(/\\/g, "/")
      .toLowerCase();

  // 1) Zero-VRAM SpeakOnly / Direct Output — always pinned at the VERY TOP as session default
  seenValues.add("direct");
  items.push({
    value: "direct",
    group: "直接发言",
    kind: "template",
    label: "直接发言",
    rawName: "direct",
    caps: [
      { key: "text", label: "文本" },
      { key: "template", label: "直出" },
    ],
    quant: "",
    format: "LOCAL",
    size: "0 显存",
    supportsText: true,
    supportsImage: true,
    supportsContext: false,
    contextPolicy: "single_turn",
    imageCardinality: "merge_all",
    invocation: "active",
    replayable: true,
    badgeProtocol: "LOCAL",
    isSpeakOnly: true,
    searchText: "direct speak_only template 仅发言 直接发言 直接输出 模板 直出 动态变量 通配符 抽卡 文本",
  });

  // 2) Explicitly added LLM roles ONLY (discovered local models are metadata-only, never selectable directly)
  const chatModels = (llmModels || []).filter((m) => !m.is_embedding);
  for (const p of profiles || []) {
    const val = `llm:${p.id}`;
    const serverSpec = specById.get(val);
    if (p.enabled === false || serverSpec?.enabled === false) {
      seenValues.add(val);
      continue;
    }
    if (seenValues.has(val)) continue;
    const isApi = p.provider === "openai_api";
    const matchedLocal = !isApi && p.model_path
      ? chatModels.find((m) => normalizeModelPath(m.path) === normalizeModelPath(p.model_path))
      : undefined;
    const hasVision = serverSpec
      ? serverSpec.image_input !== "none"
      : isApi
      ? p.supports_vision !== false
      : Boolean(
          p.mmproj_path ||
            p.supports_vision ||
            matchedLocal?.supports_vision ||
            matchedLocal?.mmproj_path
        );
    const contextPolicy: ContextPolicy =
      p.context_policy ||
      serverSpec?.context_policy ||
      (isToriiGateName(`${p.id} ${p.name || ""} ${p.model || ""} ${p.model_path || ""}`)
        ? "single_turn"
        : "multi_turn");
    const isSingleTurn = contextPolicy === "single_turn";
    const imageCardinality: ImageCardinality =
      p.image_cardinality ||
      serverSpec?.image_cardinality ||
      (isSingleTurn ? "take_first" : "merge_all");
    const proto: BadgeProtocol =
      serverSpec?.badge_protocol ||
      (isApi ? "API" : p.provider === "transformers_local" ? "LOCAL" : "GGUF");

    seenValues.add(val);
    const caps: ProcessorCap[] = [{ key: "text", label: "文本" }];
    if (hasVision) caps.push({ key: "vision", label: "图片", icon: "👁" });
    if (contextPolicy === "single_turn") caps.push({ key: "single_turn", label: "单轮" });

    items.push({
      value: val,
      group: "语言模型",
      kind: "llm",
      label: p.name || p.id,
      rawName: String(p.model || p.model_name || matchedLocal?.name || p.id),
      caps,
      quant: matchedLocal?.quant || "",
      format: proto,
      size: isApi
        ? String(p.model || p.model_name || "在线")
        : formatSize(matchedLocal?.size_gb, null),
      supportsText: serverSpec ? serverSpec.text_input !== "none" : true,
      supportsImage: hasVision,
      supportsContext: contextPolicy !== "single_turn",
      contextPolicy,
      imageCardinality,
      invocation: serverSpec?.invocation || "active",
      replayable: serverSpec?.replayable ?? true,
      badgeProtocol: proto,
      searchText: `${p.name || ""} ${p.id} ${p.provider || ""} ${p.model || ""} ${p.model_name || ""} ${matchedLocal?.name || ""} ${matchedLocal?.quant || ""} ${proto} llm api 文本 ${
        hasVision ? "图片 vision vlm " : ""
      }${contextPolicy === "single_turn" ? "单轮 single_turn" : "多轮 multi_turn"}`.toLowerCase(),
    });
  }

  // 3) Explicitly added Image Tagger Roles (`tagger:role:*`) ONLY — unmanaged discovered WD14 models excluded
  for (const role of taggerRoles || []) {
    const roleId = String(role?.id || "").trim();
    if (!roleId) continue;
    const val = `tagger:role:${roleId}`;
    const serverSpec = specById.get(val);
    if (role.enabled === false || serverSpec?.enabled === false) {
      seenValues.add(val);
      continue;
    }
    if (seenValues.has(val)) continue;
    seenValues.add(val);
    items.push(buildTaggerRoleItem(role, taggerModels, serverSpec));
  }

  // 4) Pure Function IO Processors (`fn:*` — 0 ms / 0 VRAM)
  for (const fnMeta of BUILTIN_FNS) {
    if (seenValues.has(fnMeta.id)) continue;
    const serverSpec = specById.get(fnMeta.id);
    if (isFnDisabled(fnMeta.id) || serverSpec?.enabled === false) {
      seenValues.add(fnMeta.id);
      continue;
    }
    seenValues.add(fnMeta.id);
    items.push({
      value: fnMeta.id,
      group: "文本工具",
      kind: "fn",
      label: serverSpec?.display_name || fnMeta.label,
      rawName: fnMeta.id,
      caps: [
        { key: "fn", label: "工具" },
        { key: "text", label: "文本" },
      ],
      quant: "",
      format: "FN",
      size: "0 显存",
      supportsText: serverSpec ? serverSpec.text_input !== "none" : true,
      supportsImage: serverSpec ? serverSpec.image_input !== "none" : false,
      supportsContext: false,
      contextPolicy: "single_turn",
      imageCardinality: serverSpec?.image_cardinality || "merge_all",
      invocation: serverSpec?.invocation || "active",
      replayable: serverSpec?.replayable ?? true,
      badgeProtocol: "FN",
      searchText: fnMeta.search,
    });
  }

  // 5) Extra active explicit processors announced by backend (rule_set `fn:rule_*`, custom Python `fn:*`, `tagger:role:*`, etc.)
  //    Strictly ignore unmanaged discovered models (`llm:file:*`, bare `tagger`, unmanaged `tagger:<file>`).
  for (const spec of processors || []) {
    if (!spec?.id || seenValues.has(spec.id)) continue;
    if (spec.invocation !== "active") continue;
    if (spec.enabled === false) continue;
    if (spec.id === "direct" || spec.id === "template" || spec.id === "speak_only") continue;
    if (spec.id.startsWith("llm:file:")) continue;
    if (spec.id === "tagger") continue;
    if (spec.id.startsWith("tagger:") && !spec.id.startsWith("tagger:role:")) continue;
    const isFn = spec.badge_protocol === "FN" || spec.id.startsWith("fn:");
    if (isFn && isFnDisabled(spec.id)) continue;
    seenValues.add(spec.id);
    items.push(buildSpecProcessorItem(spec));
  }

  return items;
}

/**
 * Return strictly active roles (`invocation === "active"`) eligible for `@` / `+` role bar selection.
 */
export function getActiveProcessorsForMention(sources: CatalogSources = {}): ProcessorItem[] {
  return buildProcessorCatalog(sources).filter((it) => it.invocation === "active");
}

/**
 * Resolve capabilities & display metadata for any stored engine string
 * (gracefully handling legacy `direct` / `template` / `tagger` / `llm:default` / `random_*`,
 * managed `tagger:role:*`, and `fn:rule_*` / `fn:py_*` values).
 */
export function resolveProcessorMeta(
  engineValue: string | undefined | null,
  catalogSources: CatalogSources = {}
): ProcessorItem {
  const val = String(engineValue || "direct").trim();
  const catalog = buildProcessorCatalog(catalogSources);
  const directFallback =
    catalog.find((it) => it.value === "direct") || catalog[0];

  const exact = catalog.find((it) => it.value === val);
  if (exact) return exact;

  if (
    val === "direct" ||
    val === "template" ||
    val === "speak_only" ||
    val === "random_wildcard" ||
    val === "random_library" ||
    val === "external"
  ) {
    return directFallback;
  }

  // Any unmanaged / deleted / disabled role gracefully falls back to session default ("直接发言")
  return directFallback;
}
