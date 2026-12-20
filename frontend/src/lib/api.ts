/**
 * Typed REST API client for XCN Every Prompt backend (`/xcn_every_prompt/*`).
 */

const BASE = "/xcn_every_prompt";

export interface ApiBaseResponse {
  ok: boolean;
  error?: string;
}

export interface RamWarmModelInfo {
  path: string;
  name: string;
  size_mb: number;
  warmed_at: number;
}

export interface LifecycleStatus {
  state?: string;
  tier?: "unloaded" | "ram_warm" | "vram_hot" | "running" | string;
  active_slot?: string | null;
  active_engine?: string;
  active_model?: string;
  idle_remaining_sec?: number | null;
  ram_warm_models?: RamWarmModelInfo[];
  vram_mb?: number;
  vram?: {
    cuda_available?: boolean;
    device_name?: string;
    total_mb?: number;
    free_mb?: number;
    used_mb?: number;
  };
  ram?: {
    total_mb?: number;
    available_mb?: number;
    used_mb?: number;
    used_percent?: number;
  };
  [key: string]: unknown;
}

export interface SkillItem {
  id: string;
  label: string;
  description: string;
  jinja: string;
  instruction?: string;
  builtin?: boolean;
  is_modified?: boolean;
  default_instruction?: string;
  file_path?: string;
  writable?: boolean;
}

export interface PluginDirectoriesSummary {
  resources_root?: string;
  runtime_root?: string;
  resources?: {
    llama_cpp_bin?: string;
    skills?: string;
    wildcards?: string;
    tags?: string;
    tag_repos?: string;
    custom_tags_file?: string;
    models?: string;
    llm_models?: string;
    tagger_models?: string;
    processors?: string;
    rules?: string;
    prompts?: string;
  };
  runtime?: {
    config_file?: string;
    db_dir?: string;
    db_file?: string;
    attachments?: string;
    cache?: string;
    tag_index_db?: string;
    wildcard_index?: string;
  };
}

export interface LlmProfile {
  id: string;
  name: string;
  provider: string;
  model_path?: string;
  mmproj_path?: string;
  base_url?: string;
  api_key?: string;
  model?: string;
  model_name?: string;
  supports_vision?: boolean;
  n_ctx?: number;
  n_gpu_layers?: number;
  temperature?: number;
  top_p?: number;
  max_tokens?: number;
  repeat_penalty?: number;
  strip_thinking?: boolean;
  enable_thinking?: boolean;
  system_prompt?: string;
  auto_unload?: boolean;
  keep_alive_sec?: number | null;
  use_mmap?: "auto" | "dio" | boolean;
  flash_attn?: boolean;
  n_batch?: number;
  n_threads?: number;
  preload_to_ram?: boolean;
  post_unload_hook?: string;
  timeout_sec?: number;
  enabled?: boolean;
  context_policy?: "multi_turn" | "single_turn";
  image_cardinality?: "merge_all" | "take_first" | "take_last" | "strict_one";
  fallback_policy?: "" | "fail_fast" | "fallback_to_cache";
  max_retries?: number | null;
  [key: string]: unknown;
}

export interface TaggerRoleConfig {
  id: string;
  name: string;
  model: string;
  general_threshold: number;
  character_threshold: number;
  meta_threshold?: number;
  rating_threshold?: number;
  replace_underscore?: boolean;
  escape_brackets?: boolean;
  use_gpu: boolean;
  auto_unload: boolean;
  exclude_tags: string;
  sort_by_score?: boolean;
  enabled?: boolean;
  image_cardinality?: "merge_all" | "take_first" | "take_last" | "strict_one";
  fallback_policy?: "" | "fail_fast" | "fallback_to_cache";
}

export interface McpRoleConfig {
  id: string;
  name: string;
  secret?: string;
  token?: string;
  enabled: boolean;
  allow_remote: boolean;
  allow_read_post: boolean;
  allow_map: boolean;
  allow_run: boolean;
  description?: string;
  created_at?: number;
}

export interface LlmModelInfo {
  name: string;
  path?: string;
  size_gb?: number;
  quant?: string;
  format?: string;
  is_embedding?: boolean;
  supports_vision?: boolean;
  mmproj_path?: string;
  [key: string]: unknown;
}

export interface TaggerModelInfo {
  name: string;
  backend?: string;
  size_mb?: number;
  [key: string]: unknown;
}

export interface XcnConfig {
  version?: number;
  paths: {
    auto_discover_comfy_assets: boolean;
    auto_discover_lmstudio: boolean;
    llama_server_path?: string;
    extra_llm_dirs: string[];
    extra_tagger_dirs: string[];
    extra_wildcard_dirs: string[];
    extra_tag_csv_dirs: string[];
    extra_skill_dirs?: string[];
    extra_rule_dirs?: string[];
    extra_prompt_dirs?: string[];
  };
  vram: {
    free_comfy_vram_before_load: boolean;
    strict_serial_unload: boolean;
    keep_alive_sec?: number;
    unload_before_comfy_queue?: boolean;
    preload_to_ram?: boolean;
    ram_reserve_gb?: number;
  };
  tagger: {
    model: string;
    general_threshold: number;
    character_threshold: number;
    meta_threshold: number;
    rating_threshold: number;
    replace_underscore: boolean;
    escape_brackets: boolean;
    use_gpu: boolean;
    auto_unload: boolean;
    exclude_tags: string;
    sort_by_score: boolean;
    roles?: TaggerRoleConfig[];
  };
  llm: {
    default_profile: string;
    profiles: LlmProfile[];
    task_prompts: Record<string, string>;
    skill_meta?: Record<string, { label?: string; description?: string }>;
  };
  autocomplete: {
    enabled: boolean;
    max_results: number;
    replace_underscore: boolean;
    escape_brackets: boolean;
    append_comma: boolean;
  };
  external_access?: {
    allow_remote: boolean;
    bearer_token: string;
    allow_read_post: boolean;
    allow_map: boolean;
    allow_run: boolean;
    allow_unauthenticated_loopback?: boolean;
    mcp_roles?: McpRoleConfig[];
    disabled_mcp_tools?: string[];
  };
  roles?: {
    allow_unmanaged_local_models: boolean;
    disabled_fn_ids: string[];
  };
  replay?: {
    default_fallback_policy: "fail_fast" | "fallback_to_cache";
    max_images: number;
    default_max_retries: number;
  };
  [key: string]: unknown;
}

export interface ProcessorSpecInfo {
  id: string;
  display_name: string;
  badge_protocol: "LOCAL" | "GGUF" | "TORCH" | "API" | "FN" | "ACP" | "MCP" | "ECHO";
  category?: string;
  kind?: string;
  engine?: string;
  text_input: "required" | "optional" | "none";
  image_input: "required" | "optional" | "none";
  image_cardinality: "merge_all" | "take_first" | "take_last" | "strict_one";
  context_policy: "multi_turn" | "single_turn" | "optional";
  invocation: "active" | "passive";
  replayable: boolean;
  output_modalities: Array<"text" | "image" | "video">;
  enabled?: boolean;
  source?: "builtin" | "rule_set" | "python_file" | string;
  rule_set_id?: number;
  filename?: string;
}

export interface CustomPythonProcessorInfo {
  id: string;
  filename: string;
  path: string;
  status: "ok" | "error";
  error: string;
  enabled: boolean;
  description?: string;
  spec: ProcessorSpecInfo | null;
}

export interface AttachmentMeta {
  filename: string;
  name: string;
  url: string;
  size_kb?: number;
  width?: number | null;
  height?: number | null;
  media_type?: "image" | "video" | string;
  mime?: string;
  comfy_filename?: string;
  comfy_type?: string;
  subfolder?: string;
  source?: string;
  turn_seq?: number;
  turn_id?: number;
  message_id?: number;
  message_seq?: number;
  source_role?: "request" | "response" | "upload" | "wired" | "echo" | string;
  missing?: boolean;
  snapshot_echo_index?: number;
}

export type AssemblySeparatorKind = "newline" | "comma";

export interface AssemblyTurnItem {
  id: string;
  type: "turn";
  turn_id: number;
}

export interface AssemblyMessageItem {
  id: string;
  type: "message";
  message_id: number;
}

export interface AssemblyLatestItem {
  id: string;
  type: "latest";
}

export interface AssemblyExternalItem {
  id: string;
  type: "external";
  label?: string;
}

export interface AssemblyTextItem {
  id: string;
  type: "text";
  label: string;
  content: string;
  source_turn_id?: number;
  source_message_id?: number;
  source_seq?: number;
  source_role?: "request" | "response";
}

export interface AssemblySeparatorItem {
  id: string;
  type: "separator";
  sep_kind: AssemblySeparatorKind;
}

export type AssemblyItem =
  | AssemblyTurnItem
  | AssemblyMessageItem
  | AssemblyLatestItem
  | AssemblyExternalItem
  | AssemblyTextItem
  | AssemblySeparatorItem;

export type OutputKind = "string" | "image";

export interface StringOutputSpec {
  id: string;
  name: string;
  kind: "string";
  items: AssemblyItem[];
}

export interface ImageOutputSpec {
  id: string;
  name: string;
  kind: "image";
  source: "attachment" | "wired" | "unbound";
  filename: string;
  image_name: string;
  turn_seq?: number | null;
  turn_role?: "request" | "response" | "upload" | "wired" | string | null;
}

export type OutputSpec = StringOutputSpec | ImageOutputSpec;

export interface PortDeterminism {
  id?: string;
  name?: string;
  status: "fixed" | "wired" | "replay";
  affected_seqs: number[];
  uses_wired: boolean;
  label: string;
}

export interface ReplaySummary {
  unlocked_seqs: number[];
  replay_count: number;
  total_messages: number;
  dependency_notices?: Record<string, number[]>;
}

export interface ResolvedStringOutput extends StringOutputSpec {
  value: string;
  raw_value?: string;
  mode: string;
  label: string;
  selected_turn_ids?: number[];
  selected_seqs?: number[];
  char_count?: number;
  determinism?: PortDeterminism;
}

export interface ResolvedImageOutput extends ImageOutputSpec {
  url: string;
  exists: boolean;
  missing: boolean;
  width?: number | null;
  height?: number | null;
  unbound_final_only?: boolean;
  label: string;
  determinism?: PortDeterminism;
}

export type ResolvedOutput = ResolvedStringOutput | ResolvedImageOutput;

export const XCN_TAB_ID: string =
  typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
    ? crypto.randomUUID()
    : `tab_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;

export type SnapshotMode = "session" | "final_only";

export interface FinalOutputSnapshotEntry {
  id: string;
  name: string;
  kind: OutputKind;
  value?: string;
  unbound_final_only?: boolean;
}

export interface FinalOutputSnapshot {
  prompt: string;
  negative: string;
  raw_prompt: string;
  outputs?: FinalOutputSnapshotEntry[];
  captured_at?: number;
}

export interface SessionSnapshotPayload {
  schema_version: number;
  snapshot_hash: string;
  captured_at: number;
  truncated?: boolean;
  total_turns?: number;
  session: {
    id: string;
    title: string;
    join_mode: "newline" | "comma";
    append_latest: boolean;
  };
  turns: Array<Record<string, unknown>>;
  assembly: Array<Record<string, unknown>>;
  outputs?: Array<Record<string, unknown>>;
  output: {
    prompt: string;
    negative: string;
    raw_prompt: string;
    label?: string;
    outputs?: Array<Record<string, unknown>>;
  };
}

export interface RestoreSnapshotResponse extends ApiBaseResponse {
  action: "restored" | "matched" | "forked_copy";
  session_id: string;
  session: ChatSession;
  turns: ChatTurn[];
  images: AttachmentMeta[];
  assembled: AssembledOutput;
  snapshot?: SessionSnapshotPayload;
  missing_attachments?: number;
}

export interface ImportHandoffResponse extends RestoreSnapshotResponse {
  stats: {
    turns_imported: number;
    attachments_imported: number;
    missing_attachments?: number;
  };
}

export interface WorkflowProject {
  id: string;
  name: string;
  workflow_key: string;
  is_temporary: boolean;
  source_type: "canvas" | "png_import" | "json_import" | "canvas_draft" | string;
  tab_key?: string;
  has_cached_api_prompt: boolean;
  cached_api_prompt?: Record<string, unknown> | null;
  workflow_exists: boolean;
  disconnected: boolean;
  pinned: boolean;
  archived: boolean;
  session_count?: number;
  created_at: number;
  updated_at: number;
}

export interface PersistedComfyWorkflow {
  workflow_key: string;
  name: string;
  size: number;
  modified_at: number;
  exists: boolean;
  bound_project_id: string;
  bound_project_name: string;
}

export interface ChatSession {
  id: string;
  title: string;
  alias?: string;
  project_id?: string;
  project_name?: string;
  workflow_key?: string;
  is_temporary?: boolean;
  parent_session_id?: string;
  parent_snapshot_id?: number | null;
  pinned?: boolean;
  archived?: boolean;
  join_mode: "newline" | "comma";
  append_latest: boolean;
  assembly_items: AssemblyItem[];
  outputs?: OutputSpec[];
  has_explicit_outputs?: boolean;
  focused?: boolean;
  focused_node_id?: string;
  focused_node_title?: string;
  focused_at?: number;
  replay_config?: {
    default_fallback_policy?: "fail_fast" | "fallback_to_cache";
    max_images?: number;
    privacy_mode?: SnapshotMode;
    active_snapshot_id?: number | null;
    snapshot_unlock_seed?: boolean;
  };
  privacy_mode?: SnapshotMode;
  created_at: number;
  updated_at: number;
  turn_count?: number;
  message_count?: number;
  snapshot_count?: number;
  running_snapshot_count?: number;
}

export interface ChatActor {
  id: string;
  name: string;
  origin: "user" | "local" | "api" | "mcp" | "acp" | "echo" | string;
  protocol: "LOCAL" | "GGUF" | "TORCH" | "API" | "FN" | "ACP" | "MCP" | "ECHO" | string;
}

export interface InputBindingSource {
  type: "message" | "attachment" | "wired" | "external";
  message_id?: number;
  seq?: number;
  filename?: string;
  name?: string;
}

export interface InputBinding {
  text_from?: InputBindingSource | null;
  images_from?: InputBindingSource[];
  image_cardinality?: "merge_all" | "take_first" | "take_last" | "strict_one";
}

export interface ChatMessageMeta {
  engine?: string;
  model_used?: string;
  elapsed_ms?: number;
  used_vision?: boolean;
  vram_released?: boolean;
  edited?: boolean;
  notice?: string;
  replayable?: boolean;
  skills?: Array<{ id: string; label: string }>;
  skill_instruction?: string;
  use_context?: boolean;
  context_seqs?: number[];
  context_message_ids?: number[];
  params_summary?: string;
  seed?: number;
  task?: string;
  modality?: string;
  rendered_from_template?: boolean;
  speak_only?: boolean;
  status?: "ok" | "error" | "fallback" | string;
  error_code?: string;
  error_message?: string;
  fallback_policy?: "fail_fast" | "fallback_to_cache";
  fallback_used?: boolean;
  last_good_cache?: { text?: string; attachments?: AttachmentMeta[] } | null;
  retry_count?: number;
  max_retries?: number;
  awaiting_external?: boolean;
  reasoning?: string;
  load_ms?: number;
  gen_ms?: number;
  device?: string;
  cached_in_vram?: boolean;
  stopped?: boolean;
  streaming?: boolean;
  stream_stage?: string;
  stream_stage_message?: string;
  stream_id?: string;
  snapshot_replayed?: boolean;
  live_snapshot_id?: number;
  live_overlay_source?: "snapshot" | "trial";
  [key: string]: unknown;
}

export interface ChatMessage {
  id: number;
  session_id: string;
  seq: number;
  kind: "user" | "agent";
  actor: ChatActor;
  locked: boolean;
  reply_to: number | null;
  input_binding: InputBinding | null;
  raw_text: string;
  rendered_text: string;
  text: string;
  attachments: AttachmentMeta[];
  muted_from_ctx: boolean;
  starred: boolean;
  pinned_order: number | null;
  meta: ChatMessageMeta;
  created_at: number;
  updated_at: number;
}

export interface TurnRequest {
  text?: string;
  raw_text?: string;
  raw_template?: string;
  rendered_text?: string;
  rendered_from_template?: boolean;
  attachments?: AttachmentMeta[];
  llm_task?: string;
  use_context?: boolean;
  context_turn_ids?: number[];
  seed?: number;
  skills?: Array<{ id: string; label: string }>;
  params_summary?: string;
  [key: string]: unknown;
}

export interface ChatTurn {
  id: number;
  session_id: string;
  seq: number;
  engine: string;
  model_used: string;
  request: TurnRequest;
  response_text: string;
  response_meta: Record<string, unknown>;
  pinned_order: number | null;
  starred: boolean;
  muted_from_ctx: boolean;
  created_at: number;
  updated_at: number;
}

export interface AssembledOutput {
  session?: ChatSession;
  mode: string;
  label: string;
  selected_turn_ids: number[];
  selected_seqs: number[];
  assembly_items: AssemblyItem[];
  outputs?: ResolvedOutput[];
  replay_summary?: ReplaySummary;
  core_text: string;
  final_prompt: string;
  negative_prompt: string;
  trial_cached?: boolean;
  trial_seed?: number;
  trial_replayed_messages?: SnapshotReplayedMessage[];
  trial_replayed_seqs?: number[];
  latest_snapshot_id?: number;
  latest_snapshot_seed?: number;
  [key: string]: unknown;
}

export interface PromptLibraryItem {
  id: number;
  title: string;
  content: string;
  kind: "full" | "prefix" | "negative" | "artist" | "snippet" | string;
  folder: string;
  tags: string[];
  notes: string;
  favorite: boolean;
  use_count?: number;
  created_at?: number;
  updated_at?: number;
}

export interface HistoryItem {
  id: number;
  final_prompt: string;
  negative_prompt: string;
  raw_prompt: string;
  source_mode: string;
  llm_mode: string;
  llm_profile: string;
  seed: number;
  favorite: boolean;
  notes: string;
  use_count: number;
  created_at: number;
  last_used_at: number;
}

export interface TagSearchItem {
  name: string;
  name_spaced?: string;
  category: number;
  category_name?: string;
  post_count: number;
  aliases?: string;
  zh?: string;
  notes?: string;
  wiki_text?: string;
  wiki_url?: string;
  artist_prefix?: boolean;
}

export interface UpstreamTagRepoStatus {
  id: string;
  name: string;
  role: string;
  url: string;
  sparse?: boolean;
  installed: boolean;
  commit: string;
  committed_at: string;
  active_files: string[];
  size_bytes: number;
}

export interface TagSyncRepoResult {
  id: string;
  name: string;
  role: string;
  prev_commit: string;
  commit: string;
  committed_at: string;
  changed: boolean;
  matched_files: string[];
  duration_ms: number;
}

export interface TagSyncResponse {
  ok: boolean;
  updated?: boolean;
  rolled_back?: boolean;
  busy?: boolean;
  failed_repo?: string;
  error?: string;
  duration_ms?: number;
  sync_results?: TagSyncRepoResult[];
  repos?: UpstreamTagRepoStatus[];
  index?: {
    rebuilt?: boolean;
    count?: number;
    zh_count?: number;
  } | null;
}

export function buildDanbooruWikiUrl(tag: Pick<TagSearchItem, "name" | "wiki_url">): string {
  const raw = (tag.wiki_url || "").trim();
  if (raw.startsWith("https://") || raw.startsWith("http://")) return raw;
  const slug = (tag.name || "").trim().replace(/\s+/g, "_").toLowerCase();
  return `https://danbooru.donmai.us/wiki_pages/${encodeURIComponent(slug)}`;
}

export interface WildcardItem {
  name: string;
  token?: string;
  path?: string;
  line_count?: number;
  size_kb?: number;
  size_bytes?: number;
  source_dir?: string;
  writable?: boolean;
  editable?: boolean;
}

export interface WildcardContentResponse extends ApiBaseResponse {
  name: string;
  token: string;
  path: string;
  source_dir: string;
  size_bytes: number;
  size_kb: number;
  line_count: number;
  writable: boolean;
  editable: boolean;
  truncated: boolean;
  content: string;
  preview: string;
}

export interface CustomTagItem {
  name: string;
  name_spaced?: string;
  category: number;
  category_name?: string;
  post_count: number;
  aliases: string;
  zh: string;
  updated_at?: number;
}

export interface RuleEntry {
  id?: string;
  type: string;
  pattern?: string;
  replacement?: string;
  flags?: string;
  enabled?: boolean;
  [key: string]: unknown;
}

export interface RuleSetItem {
  id?: number;
  name: string;
  description: string;
  deduplicate: boolean;
  normalize_commas: boolean;
  rules: RuleEntry[];
  expose_as_role?: boolean;
}

export interface SnapshotReplayedMessage {
  id: number;
  seq: number;
  kind: string;
  actor?: ChatActor;
  rendered_text?: string;
  text?: string;
  attachments?: AttachmentMeta[];
  meta?: ChatMessageMeta;
  fallback_used?: boolean;
}

export interface SnapshotEchoMedia extends AttachmentMeta {
  role_name?: string;
  caption?: string;
  node_id?: string;
  prompt_id?: string;
  created_at?: number;
}

export interface RunSnapshotItem {
  id: number;
  session_id: string;
  project_id?: string;
  prompt_id?: string;
  status?: "running" | "completed" | "error" | "interrupted" | "preview" | string;
  is_preview?: boolean;
  pinned?: boolean;
  cached_from_prev?: boolean;
  is_temporary?: boolean;
  session_title?: string;
  seed: number;
  trigger_source: string;
  source_snapshot_id?: number | "preview" | null;
  seed_unlocked?: boolean;
  replayed_seqs: number[];
  replayed_messages?: SnapshotReplayedMessage[];
  outputs: Array<Record<string, unknown>>;
  echo_media?: SnapshotEchoMedia[];
  snapshot?: Record<string, unknown>;
  error_node_id?: string;
  error_message?: string;
  started_at?: number;
  finished_at?: number;
  created_at: number;
}

export interface StatusResponse extends ApiBaseResponse {
  lifecycle: LifecycleStatus;
  db: Record<string, unknown>;
  tags: Record<string, unknown>;
  wildcards_count: number;
  tagger_models_count: number;
  llm_models_count: number;
  comfy_root: string;
  directories?: PluginDirectoriesSummary;
}

export interface McpToolInfo {
  name: string;
  description: string;
  enabled: boolean;
  category: "read" | "write" | "delete" | "output" | "run" | string;
  category_label: string;
  capability: "allow_read_post" | "allow_map" | "allow_run" | string;
  params: string[];
  required_params: string[];
}

export interface ImageCopyPayload {
  source: "comfy" | "attachment";
  filename: string;
  subfolder?: string;
  type?: string;
  include_metadata?: boolean;
  comfy_filename?: string;
  comfy_subfolder?: string;
  comfy_type?: string;
}

export interface ImageCopyResponse extends ApiBaseResponse {
  copied_via: "os_clipboard" | "browser_fallback";
  export_url: string;
  width?: number;
  height?: number;
  include_metadata?: boolean;
  has_generation_metadata?: boolean;
  plugin_metadata?: Record<string, string>;
}

export interface PluginGitCommitSummary {
  sha: string;
  subject: string;
  date: string;
}

export interface PluginUpdateStatusResponse extends ApiBaseResponse {
  git_available: boolean;
  is_git_repo: boolean;
  repo_path?: string;
  branch: string;
  detached: boolean;
  remote_name: string;
  remote_branch: string;
  remote_url: string;
  upstream: string;
  local_commit: string;
  local_short: string;
  local_subject: string;
  local_date: string;
  remote_commit: string;
  remote_short: string;
  remote_subject: string;
  remote_date: string;
  dirty: boolean;
  dirty_files: string[];
  behind_count: number;
  ahead_count: number;
  has_update: boolean;
  can_fast_forward: boolean;
  checked_remote: boolean;
  fetch_error: string;
  pending_commits: PluginGitCommitSummary[];
}

export interface PluginUpdateSyncResponse extends ApiBaseResponse {
  code?: string;
  updated: boolean;
  restart_required: boolean;
  before_commit?: string;
  after_commit?: string;
  updated_commits?: PluginGitCommitSummary[];
  dirty_files?: string[];
  submodule_warning?: string;
  message?: string;
  status?: PluginUpdateStatusResponse;
}

export interface LlamaServerStatus {
  found: boolean;
  path?: string;
  source?: "config" | "env" | "plugin_bin" | "path" | "missing" | string;
  bin_dir?: string;
  tag?: string;
  backend?: string;
  version?: string;
  devices?: string[];
  needs_gpu_repair?: boolean;
  auto_install?: boolean;
  error?: string;
}

export interface LlamaServerInstallState {
  installing: boolean;
  stage: string;
  percent: number;
  downloaded_mb?: number;
  total_mb?: number;
  tag?: string;
  backend?: string;
  asset?: string;
  message?: string;
  error?: string;
  updated_at?: number;
}

export interface LlamaRuntimeStatusResponse extends ApiBaseResponse {
  llama_server: LlamaServerStatus;
  install_state: LlamaServerInstallState;
  message?: string;
}

export interface ConfigResponse extends ApiBaseResponse {
  config: XcnConfig;
  directories?: PluginDirectoriesSummary;
  llama_server?: LlamaServerStatus;
  llm_models: LlmModelInfo[];
  tagger_models: TaggerModelInfo[];
  skills?: SkillItem[];
  processors?: ProcessorSpecInfo[];
  mcp_roles?: McpRoleConfig[];
  mcp_tools?: McpToolInfo[];
  custom_python_processors?: CustomPythonProcessorInfo[];
}

export interface SkillsResponse extends ApiBaseResponse {
  items: SkillItem[];
  skills_dir?: string;
}

export interface SessionDetailResponse extends ApiBaseResponse {
  session: ChatSession;
  messages?: ChatMessage[];
  turns: ChatTurn[];
  images: AttachmentMeta[];
  assembled: AssembledOutput;
  last_diagnostic?: Record<string, unknown> | null;
}

function isLoopbackHost(): boolean {
  if (typeof window === "undefined") return true;
  const host = String(window.location?.hostname || "").toLowerCase();
  return host === "127.0.0.1" || host === "localhost" || host === "::1" || host === "[::1]";
}

export function getStoredBearerToken(): string {
  if (typeof window === "undefined" || isLoopbackHost()) return "";
  try {
    return String(window.localStorage?.getItem("xcn_bearer_token") || "").trim();
  } catch {
    return "";
  }
}

function buildAuthHeaders(existing?: HeadersInit, isFormData = false): HeadersInit | undefined {
  const token = getStoredBearerToken();
  const baseHeaders: Record<string, string> = {};
  if (!isFormData) {
    baseHeaders["Content-Type"] = "application/json";
  }
  if (token) {
    baseHeaders["Authorization"] = `Bearer ${token}`;
  }
  if (!existing) {
    return Object.keys(baseHeaders).length > 0 ? baseHeaders : undefined;
  }
  if (existing instanceof Headers) {
    const merged = new Headers(existing);
    for (const [k, v] of Object.entries(baseHeaders)) {
      if (!merged.has(k)) merged.set(k, v);
    }
    return merged;
  }
  if (Array.isArray(existing)) {
    return [...Object.entries(baseHeaders), ...existing];
  }
  return { ...baseHeaders, ...existing };
}

async function request<T = Record<string, unknown>>(path: string, options: RequestInit = {}): Promise<T> {
  const isFormData = typeof FormData !== "undefined" && options.body instanceof FormData;
  const res = await fetch(`${BASE}${path}`, {
    ...options,
    headers: buildAuthHeaders(options.headers, isFormData),
  });
  let data: (T & ApiBaseResponse) | null = null;
  try {
    data = (await res.json()) as T & ApiBaseResponse;
  } catch {
    throw new Error(`HTTP ${res.status} (${path})`);
  }
  if (!res.ok || (data && data.ok === false)) {
    throw new Error(data?.error || `HTTP ${res.status}`);
  }
  return data;
}

export interface SendMessagesPayload {
  engines?: string[];
  engine?: string;
  text?: string;
  attachments?: AttachmentMeta[];
  llm_task?: string;
  use_context?: boolean;
  context_message_ids?: number[];
  input_binding?: InputBinding | null;
  seed?: number;
  composer_state?: Record<string, unknown> | string;
  external_text?: string;
  pin_immediately?: boolean;
  stream_token?: string;
}

export interface SendMessagesResponse {
  ok: boolean;
  cancelled?: boolean;
  user_message: ChatMessage | null;
  agent_messages: ChatMessage[];
  messages: ChatMessage[];
  turns: ChatTurn[];
  images: AttachmentMeta[];
  assembled: AssembledOutput;
  lifecycle?: LifecycleStatus;
  notice?: string;
  used_vision?: boolean;
  errors?: Array<Record<string, unknown>>;
  [key: string]: unknown;
}

export interface RetryMessagePayload {
  seed?: number;
  composer_state?: Record<string, unknown> | string;
  external_text?: string;
  stream_token?: string;
}

export interface RetryMessageResponse {
  ok: boolean;
  cancelled?: boolean;
  message?: ChatMessage;
  messages?: ChatMessage[];
  turns?: ChatTurn[];
  images?: AttachmentMeta[];
  assembled: AssembledOutput;
  lifecycle?: LifecycleStatus;
}

export interface PreloadLlmResponse extends ApiBaseResponse {
  tier?: string;
  elapsed_ms?: number;
  size_mb?: number;
  cached_in_vram?: boolean;
  message?: string;
  lifecycle?: LifecycleStatus;
}

export type ChatStreamEvent =
  | { type: "ready"; stream_token: string }
  | { type: "user_message"; message: ChatMessage }
  | {
      type: "agent_start";
      stream_id: string;
      index?: number;
      message_id?: number;
      seq?: number;
      engine: string;
      actor: ChatActor;
      reply_to?: number | null;
    }
  | {
      type: "agent_stage";
      stream_id: string;
      index?: number;
      message_id?: number;
      engine: string;
      stage: string;
      cached_in_vram?: boolean;
      size_mb?: number;
      percent?: number;
      message?: string;
    }
  | {
      type: "agent_delta";
      stream_id: string;
      index?: number;
      message_id?: number;
      engine: string;
      content: string;
      reasoning: string;
    }
  | {
      type: "agent_done";
      stream_id: string;
      index?: number;
      message_id?: number;
      engine: string;
      message: ChatMessage;
    }
  | {
      type: "agent_error";
      stream_id: string;
      index?: number;
      message_id?: number;
      engine: string;
      message: ChatMessage;
      code?: string;
      error?: string;
    }
  | {
      type: "agent_cancelled";
      stream_id: string;
      index?: number;
      message_id?: number;
      engine: string;
      has_partial?: boolean;
    };

async function readSsePost<TComplete>(
  path: string,
  payload: Record<string, unknown>,
  opts: {
    onEvent?: (event: ChatStreamEvent) => void;
    signal?: AbortSignal;
  } = {}
): Promise<TComplete> {
  const res = await fetch(`${BASE}${path}`, {
    method: "POST",
    headers: buildAuthHeaders({ Accept: "text/event-stream" }, false),
    body: JSON.stringify(payload),
    signal: opts.signal,
  });

  const ctype = (res.headers.get("content-type") || "").toLowerCase();
  if (!res.ok || ctype.includes("application/json")) {
    let errData: (ApiBaseResponse & { hint?: string }) | null = null;
    try {
      errData = (await res.json()) as ApiBaseResponse & { hint?: string };
    } catch {
      // ignore non-json body
    }
    throw new Error(errData?.error || errData?.hint || `HTTP ${res.status} (${path})`);
  }

  if (!res.body) {
    throw new Error(`Streaming response body unavailable (${path})`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let completeResult: TComplete | null = null;

  const processFrame = (rawFrame: string) => {
    const trimmed = rawFrame.trim();
    if (!trimmed) return;
    let eventName = "message";
    const dataLines: string[] = [];
    for (const line of rawFrame.split(/\r?\n/)) {
      if (!line || line.startsWith(":")) continue;
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    if (dataLines.length === 0) return;
    const dataText = dataLines.join("\n");
    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(dataText) as Record<string, unknown>;
    } catch {
      return;
    }
    if (eventName === "complete") {
      completeResult = parsed as unknown as TComplete;
      return;
    }
    if (eventName === "error") {
      const errMsg =
        (typeof parsed.error === "string" && parsed.error) ||
        (typeof parsed.hint === "string" && parsed.hint) ||
        "流式执行失败";
      throw new Error(errMsg);
    }
    opts.onEvent?.({ ...parsed, type: (parsed.type as string) || eventName } as ChatStreamEvent);
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (value) {
        buffer += decoder.decode(value, { stream: true });
        let boundaryMatch = buffer.match(/\r?\n\r?\n/);
        while (boundaryMatch && boundaryMatch.index !== undefined) {
          const frame = buffer.slice(0, boundaryMatch.index);
          buffer = buffer.slice(boundaryMatch.index + boundaryMatch[0].length);
          processFrame(frame);
          boundaryMatch = buffer.match(/\r?\n\r?\n/);
        }
      }
      if (done) {
        buffer += decoder.decode();
        if (buffer.trim()) {
          processFrame(buffer);
        }
        break;
      }
    }
  } finally {
    try {
      reader.releaseLock();
    } catch {
      // ignore
    }
  }

  if (completeResult === null) {
    throw new Error("流式连接提前结束");
  }
  return completeResult;
}

export const xcnApi = {
  status: () => request<StatusResponse>("/status"),
  unloadVram: (includeComfy = true, clearRam = false) =>
    request<{ ok: boolean; lifecycle: LifecycleStatus }>("/vram/unload", {
      method: "POST",
      body: JSON.stringify({ include_comfy: includeComfy, clear_ram: clearRam }),
    }),
  cancelStream: (streamToken: string) =>
    request<{ ok: boolean; cancelled: boolean }>("/stream/cancel", {
      method: "POST",
      body: JSON.stringify({ stream_token: streamToken }),
    }),

  getConfig: () => request<ConfigResponse>("/config"),
  saveConfig: (
    patch: Partial<XcnConfig> | Record<string, unknown>,
    opts?: { regenerate_bearer_token?: boolean }
  ) =>
    request<ConfigResponse>("/config", {
      method: "POST",
      body: JSON.stringify({
        config: patch,
        ...(opts?.regenerate_bearer_token ? { regenerate_bearer_token: true } : {}),
      }),
    }),

  listSkills: () => request<SkillsResponse>("/skills"),
  saveSkill: (payload: {
    id: string;
    label?: string;
    description?: string;
    instruction: string;
  }) =>
    request<{ ok: boolean; item: SkillItem; items: SkillItem[] }>("/skills", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  resetSkill: (skillId: string) =>
    request<{ ok: boolean; item: SkillItem; items: SkillItem[] }>(
      `/skills/${encodeURIComponent(skillId)}/reset`,
      {
        method: "POST",
        body: JSON.stringify({}),
      }
    ),
  deleteSkill: (skillId: string) =>
    request<{ ok: boolean; deleted: boolean; items: SkillItem[] }>(
      `/skills/${encodeURIComponent(skillId)}`,
      {
        method: "DELETE",
      }
    ),

  listMcpRoles: () =>
    request<{
      ok: boolean;
      items: McpRoleConfig[];
      allow_unauthenticated_loopback?: boolean;
    }>("/mcp_roles"),
  createMcpRole: (payload: {
    name: string;
    id?: string;
    allow_remote?: boolean;
    allow_read_post?: boolean;
    allow_map?: boolean;
    allow_run?: boolean;
    enabled?: boolean;
    description?: string;
  }) =>
    request<{ ok: boolean; item: McpRoleConfig; items: McpRoleConfig[] }>("/mcp_roles", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  updateMcpRole: (roleId: string, patch: Partial<McpRoleConfig>) =>
    request<{ ok: boolean; item: McpRoleConfig; items: McpRoleConfig[] }>(
      `/mcp_roles/${encodeURIComponent(roleId)}`,
      {
        method: "PUT",
        body: JSON.stringify(patch),
      }
    ),
  rotateMcpRoleSecret: (roleId: string) =>
    request<{ ok: boolean; item: McpRoleConfig; items: McpRoleConfig[] }>(
      `/mcp_roles/${encodeURIComponent(roleId)}/rotate`,
      {
        method: "POST",
        body: JSON.stringify({}),
      }
    ),
  deleteMcpRole: (roleId: string) =>
    request<{ ok: boolean; deleted: boolean; items: McpRoleConfig[] }>(
      `/mcp_roles/${encodeURIComponent(roleId)}`,
      {
        method: "DELETE",
      }
    ),

  listProcessors: () =>
    request<{
      ok: boolean;
      items: ProcessorSpecInfo[];
      processors?: ProcessorSpecInfo[];
      custom_python_processors?: CustomPythonProcessorInfo[];
      custom_python?: CustomPythonProcessorInfo[];
      custom_dir?: string;
    }>("/processors"),
  testFnProcessor: (payload: { fn_id: string; text: string }) =>
    request<{
      ok: boolean;
      fn_id?: string;
      text?: string;
      output_text?: string;
      result?: string;
      elapsed_ms?: number;
      meta?: Record<string, unknown>;
      [key: string]: unknown;
    }>("/processors/test", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  listLlmModels: () =>
    request<{ ok: boolean; models: LlmModelInfo[]; profiles: LlmProfile[]; default_profile: string }>(
      "/models/llm"
    ),
  listTaggerModels: () =>
    request<{ ok: boolean; models: TaggerModelInfo[]; settings: XcnConfig["tagger"] }>("/models/tagger"),

  uploadAttachmentFile: (file: File | (Blob & { name?: string }), sessionId?: string) => {
    const fd = new FormData();
    fd.append("file", file, file.name || "pasted.png");
    const qs = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : "";
    return request<{ ok: boolean; attachment: AttachmentMeta }>(`/attachments/upload${qs}`, {
      method: "POST",
      body: fd,
    });
  },
  uploadAttachmentDataUrl: (dataUrl: string, filename = "pasted.png", sessionId?: string) => {
    const qs = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : "";
    return request<{ ok: boolean; attachment: AttachmentMeta }>(`/attachments/upload${qs}`, {
      method: "POST",
      body: JSON.stringify({ data_url: dataUrl, filename }),
    });
  },
  deleteAttachment: (filename: string) =>
    request<{ ok: boolean; deleted: boolean }>(`/attachments/${encodeURIComponent(filename)}`, {
      method: "DELETE",
    }),
  importComfyInputImage: (filename: string, sessionId?: string) =>
    request<{ ok: boolean; attachment: AttachmentMeta }>("/attachments/from_comfy_input", {
      method: "POST",
      body: JSON.stringify({ filename, ...(sessionId ? { session_id: sessionId } : {}) }),
    }),

  // ComfyUI Persisted Workflows & XCN Workflow Projects
  listComfyWorkflows: () =>
    request<{ ok: boolean; workflows_dir: string; items: PersistedComfyWorkflow[] }>("/comfy/workflows"),
  listProjects: (opts?: { include_temporary?: boolean; include_archived?: boolean }) => {
    const qs = new URLSearchParams();
    if (opts?.include_temporary === false) qs.set("include_temporary", "0");
    if (opts?.include_archived === false) qs.set("include_archived", "0");
    const q = qs.toString();
    return request<{
      ok: boolean;
      items: WorkflowProject[];
      orphan_session_count: number;
      workflows_dir: string;
    }>(q ? `/projects?${q}` : "/projects");
  },
  getProject: (projectId: string, opts?: { include_api_prompt?: boolean }) => {
    const qs = opts?.include_api_prompt ? "?include_api_prompt=1" : "";
    return request<{ ok: boolean; project: WorkflowProject; sessions: ChatSession[] }>(
      `/projects/${encodeURIComponent(projectId)}${qs}`
    );
  },
  createProject: (payload: {
    workflow_key: string;
    name?: string;
    source_type?: string;
    create_initial_session?: boolean;
    initial_session_title?: string;
    cached_api_prompt?: Record<string, unknown>;
  }) =>
    request<{ ok: boolean; project: WorkflowProject; session?: ChatSession | null }>("/projects", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  createTempProject: (payload: {
    name?: string;
    source_type?: string;
    tab_key?: string;
    embedded_snapshot?: SessionSnapshotPayload | null;
    final_snapshot?: FinalOutputSnapshot | null;
    cached_api_prompt?: Record<string, unknown>;
    create_initial_session?: boolean;
  }) =>
    request<{ ok: boolean; project: WorkflowProject; session?: ChatSession | null; action?: string }>(
      "/projects/temporary",
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    ),
  resolveCanvasProject: (payload: {
    is_persisted: boolean;
    is_temporary?: boolean;
    workflow_key?: string;
    workflow_name?: string;
    tab_key?: string;
    session_id?: string;
    embedded_snapshot?: SessionSnapshotPayload | null;
    final_snapshot?: FinalOutputSnapshot | null;
    cached_api_prompt?: Record<string, unknown>;
  }) =>
    request<{
      ok: boolean;
      mode: "persisted" | "temporary";
      project: WorkflowProject;
      session: ChatSession | null;
      sessions: ChatSession[];
      action: string;
    }>("/projects/resolve_canvas", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  updateProject: (
    projectId: string,
    patch: {
      name?: string;
      workflow_key?: string;
      pinned?: boolean;
      archived?: boolean;
      cached_api_prompt?: Record<string, unknown> | null;
    }
  ) =>
    request<{ ok: boolean; project: WorkflowProject }>(`/projects/${encodeURIComponent(projectId)}`, {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),
  promoteTempProject: (
    tempProjectId: string,
    payload: { is_persisted: boolean; workflow_key: string; name?: string }
  ) =>
    request<{
      ok: boolean;
      project: WorkflowProject;
      merged: boolean;
      session_id_map: Record<string, string>;
      sessions: ChatSession[];
    }>(`/projects/${encodeURIComponent(tempProjectId)}/promote`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  deleteProject: (projectId: string) =>
    request<{ ok: boolean; deleted: boolean; deleted_session_ids: string[] }>(
      `/projects/${encodeURIComponent(projectId)}`,
      { method: "DELETE" }
    ),
  clearTempProjects: () =>
    request<{ ok: boolean; deleted_project_ids: string[]; deleted_session_ids: string[] }>(
      "/projects/temporary",
      { method: "DELETE" }
    ),

  // Unified Q -> Process -> A Chat Sessions & Turns
  listSessions: (opts?: {
    project_id?: string;
    orphan_only?: boolean;
    include_temporary?: boolean;
    include_archived?: boolean;
    limit?: number;
  }) => {
    const qs = new URLSearchParams();
    if (opts?.project_id !== undefined) qs.set("project_id", opts.project_id);
    if (opts?.orphan_only) qs.set("orphan_only", "1");
    if (opts?.include_temporary === false) qs.set("include_temporary", "0");
    if (opts?.include_archived === false) qs.set("include_archived", "0");
    if (opts?.limit != null) qs.set("limit", String(opts.limit));
    const q = qs.toString();
    return request<{ ok: boolean; items: ChatSession[] }>(q ? `/sessions?${q}` : "/sessions");
  },
  createSession: (title = "", opts?: { alias?: string; project_id?: string }) =>
    request<{ ok: boolean; session: ChatSession }>("/sessions", {
      method: "POST",
      body: JSON.stringify({
        title,
        ...(opts?.alias ? { alias: opts.alias } : {}),
        ...(opts?.project_id ? { project_id: opts.project_id } : {}),
      }),
    }),
  moveSessionToProject: (sessionId: string, projectId: string) =>
    request<{ ok: boolean; session: ChatSession }>(
      `/sessions/${encodeURIComponent(sessionId)}/move`,
      {
        method: "POST",
        body: JSON.stringify({ project_id: projectId }),
      }
    ),
  forkSession: (
    sessionId: string,
    payload: {
      title?: string;
      up_to_message_id?: number;
      from_snapshot_id?: number;
      target_project_id?: string;
    } = {}
  ) =>
    request<{ ok: boolean; session: ChatSession }>(
      `/sessions/${encodeURIComponent(sessionId)}/fork`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    ),
  getSession: (sessionId: string, opts?: { create?: boolean }) => {
    const qs = opts?.create === false ? "?create=0" : "";
    return request<SessionDetailResponse>(`/sessions/${encodeURIComponent(sessionId)}${qs}`);
  },
  updateSession: (
    sessionId: string,
    patch: Partial<ChatSession> & {
      composer_state?: Record<string, unknown> | string;
      draft_prompt?: string;
      seed?: number;
      external_text?: string;
      snapshot_mode?: SnapshotMode;
      privacy_mode?: SnapshotMode;
    }
  ) =>
    request<{
      ok: boolean;
      session: ChatSession;
      messages?: ChatMessage[];
      turns: ChatTurn[];
      images?: AttachmentMeta[];
      assembled: AssembledOutput;
    }>(
      `/sessions/${encodeURIComponent(sessionId)}`,
      {
        method: "PUT",
        body: JSON.stringify(patch),
      }
    ),
  reportSessionFocus: (
    sessionId: string,
    payload: {
      node_id?: string | number;
      node_title?: string;
      snapshot_mode?: SnapshotMode;
      tab_id?: string;
    }
  ) =>
    request<{ ok: boolean; session: ChatSession }>(
      `/sessions/${encodeURIComponent(sessionId)}/focus`,
      {
        method: "POST",
        body: JSON.stringify({
          ...payload,
          tab_id: payload.tab_id ?? XCN_TAB_ID,
        }),
      }
    ),
  lockAllMessages: (
    sessionId: string,
    payload?: {
      commit_messages?: Array<{
        id: number;
        text?: string;
        rendered_text?: string;
        meta?: Record<string, unknown>;
      }>;
    }
  ) =>
    request<{
      ok: boolean;
      session?: ChatSession;
      messages: ChatMessage[];
      turns?: ChatTurn[];
      assembled: AssembledOutput;
    }>(`/sessions/${encodeURIComponent(sessionId)}/lock_all`, {
      method: "POST",
      body: JSON.stringify(payload || {}),
    }),
  sendMessages: (sessionId: string, payload: SendMessagesPayload) =>
    request<SendMessagesResponse>(`/sessions/${encodeURIComponent(sessionId)}/messages`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  sendMessagesStream: (
    sessionId: string,
    payload: SendMessagesPayload,
    opts?: { onEvent?: (event: ChatStreamEvent) => void; signal?: AbortSignal }
  ) =>
    readSsePost<SendMessagesResponse>(
      `/sessions/${encodeURIComponent(sessionId)}/messages/stream`,
      payload as unknown as Record<string, unknown>,
      opts
    ),
  updateMessage: (
    messageId: number,
    patch: {
      text?: string;
      raw_text?: string;
      rendered_text?: string;
      locked?: boolean;
      muted_from_ctx?: boolean;
      starred?: boolean;
      pinned?: boolean;
      pinned_order?: number | null;
      input_binding?: InputBinding | null;
      fallback_policy?: "fail_fast" | "fallback_to_cache";
      max_retries?: number;
      meta?: Record<string, unknown>;
      mark_edited?: boolean;
      composer_state?: Record<string, unknown> | string;
    }
  ) =>
    request<{
      ok: boolean;
      message: ChatMessage;
      messages?: ChatMessage[];
      turns?: ChatTurn[];
      assembled: AssembledOutput;
    }>(`/messages/${messageId}`, {
      method: "PUT",
      body: JSON.stringify(patch),
    }),
  deleteMessage: (
    messageId: number,
    payload: {
      composer_state?: Record<string, unknown> | string;
      draft_prompt?: string;
      seed?: number;
    } | null = null
  ) =>
    request<{
      ok: boolean;
      deleted: boolean;
      messages?: ChatMessage[];
      turns?: ChatTurn[];
      images?: AttachmentMeta[];
      assembled: AssembledOutput;
    }>(
      `/messages/${messageId}`,
      payload ? { method: "DELETE", body: JSON.stringify(payload) } : { method: "DELETE" }
    ),
  starMessage: (
    messageId: number,
    payload: { title?: string; kind?: string; folder?: string } = {}
  ) =>
    request<{ ok: boolean; message?: ChatMessage; prompt: PromptLibraryItem }>(
      `/messages/${messageId}/star`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    ),
  retryMessage: (messageId: number, payload: RetryMessagePayload = {}) =>
    request<RetryMessageResponse>(`/messages/${messageId}/retry`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  retryMessageStream: (
    messageId: number,
    payload: RetryMessagePayload = {},
    opts?: { onEvent?: (event: ChatStreamEvent) => void; signal?: AbortSignal }
  ) =>
    readSsePost<RetryMessageResponse>(
      `/messages/${messageId}/retry/stream`,
      payload as unknown as Record<string, unknown>,
      opts
    ),
  completeRemoteRun: (payload: {
    run_id: string;
    ok: boolean;
    session_id?: string;
    output_images?: Array<Record<string, unknown>>;
    error?: string;
    diagnostic?: Record<string, unknown> | null;
  }) =>
    request<{ ok: boolean }>("/remote_run/complete", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getMcpHttpUrl: () => {
    const origin = typeof window !== "undefined" ? window.location.origin : "http://127.0.0.1:8188";
    return `${origin}${BASE}/mcp`;
  },
  getLlmsTxtUrl: () => {
    const origin = typeof window !== "undefined" ? window.location.origin : "http://127.0.0.1:8188";
    return `${origin}${BASE}/llms.txt`;
  },
  getSessionContextMdUrl: (idOrAlias: string) => {
    const origin = typeof window !== "undefined" ? window.location.origin : "http://127.0.0.1:8188";
    return `${origin}${BASE}/sessions/${encodeURIComponent(idOrAlias || "default")}/context.md`;
  },
  getEventsStreamUrl: () => {
    const token = getStoredBearerToken();
    return token ? `${BASE}/events?token=${encodeURIComponent(token)}` : `${BASE}/events`;
  },
  deleteSession: (sessionId: string) =>
    request<{ ok: boolean; deleted: boolean; next_session_id?: string; items?: ChatSession[] }>(
      `/sessions/${encodeURIComponent(sessionId)}`,
      {
        method: "DELETE",
      }
    ),

  getSessionSnapshot: (sessionId: string, maxTurns?: number) => {
    const qs = maxTurns && maxTurns > 0 ? `?max_turns=${encodeURIComponent(String(maxTurns))}` : "";
    return request<{ ok: boolean; snapshot: SessionSnapshotPayload }>(
      `/sessions/${encodeURIComponent(sessionId)}/snapshot${qs}`
    );
  },

  restoreSessionSnapshot: (snapshot: SessionSnapshotPayload, forceNewSession = false) =>
    request<RestoreSnapshotResponse>("/sessions/restore_snapshot", {
      method: "POST",
      body: JSON.stringify({ snapshot, force_new_session: forceNewSession }),
    }),

  getSessionExportHandoffUrl: (sessionId: string) =>
    `${BASE}/sessions/${encodeURIComponent(sessionId)}/export_handoff`,

  importSessionHandoffZip: async (file: File): Promise<ImportHandoffResponse> => {
    const fd = new FormData();
    fd.append("file", file, file.name || "session.xcn-session.zip");
    const res = await fetch(`${BASE}/sessions/import_handoff`, {
      method: "POST",
      headers: buildAuthHeaders(undefined, true),
      body: fd,
    });
    const text = await res.text();
    let data: ImportHandoffResponse;
    try {
      data = JSON.parse(text) as ImportHandoffResponse;
    } catch {
      throw new Error(`HTTP ${res.status}: ${text.slice(0, 200)}`);
    }
    if (!res.ok || data.ok === false) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    return data;
  },
  assembleSession: (
    sessionId: string,
    payload: {
      composer_state?: Record<string, unknown> | string;
      draft_prompt?: string;
      seed?: number;
    } = {}
  ) =>
    request<{ ok: boolean; assembled: AssembledOutput }>(
      `/sessions/${encodeURIComponent(sessionId)}/assemble`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    ),
  clearSessionPins: (sessionId: string, composerState: Record<string, unknown> = {}) =>
    request<{
      ok: boolean;
      session: ChatSession;
      turns: ChatTurn[];
      images?: AttachmentMeta[];
      assembled: AssembledOutput;
    }>(
      `/sessions/${encodeURIComponent(sessionId)}/clear_pins`,
      {
        method: "POST",
        body: JSON.stringify({ composer_state: composerState }),
      }
    ),
  reorderSessionPins: (
    sessionId: string,
    turnIds: number[],
    composerState: Record<string, unknown> = {}
  ) =>
    request<{ ok: boolean; turns: ChatTurn[]; assembled: AssembledOutput }>(
      `/sessions/${encodeURIComponent(sessionId)}/reorder_pins`,
      {
        method: "POST",
        body: JSON.stringify({ turn_ids: turnIds, composer_state: composerState }),
      }
    ),
  echoToSession: (
    sessionId: string,
    payload: {
      role_name?: string;
      caption?: string;
      attachments?: Array<{
        filename: string;
        subfolder?: string;
        type?: string;
        name?: string;
        media_type?: string;
        mime?: string;
        url?: string;
      }>;
      node_id?: string;
      prompt_id?: string;
    }
  ) =>
    request<{
      ok: boolean;
      session_id: string;
      message: ChatMessage;
      actor: ChatActor;
      messages: ChatMessage[];
      turns: ChatTurn[];
      images: AttachmentMeta[];
      assembled: AssembledOutput;
    }>(`/sessions/${encodeURIComponent(sessionId)}/echo`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  runChatTurn: (
    sessionId: string,
    payload: {
      engine: string;
      text?: string;
      attachments?: AttachmentMeta[];
      llm_task?: string;
      use_context?: boolean;
      context_turn_ids?: number[];
      seed?: number;
      composer_state?: Record<string, unknown> | string;
      auto_archive?: boolean;
      pin_immediately?: boolean;
    }
  ) =>
    request<{
      ok: boolean;
      turn: ChatTurn;
      assembled: AssembledOutput;
      turns: ChatTurn[];
      images: AttachmentMeta[];
      lifecycle: LifecycleStatus;
      [key: string]: unknown;
    }>(`/sessions/${encodeURIComponent(sessionId)}/turns`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  updateTurn: (
    turnId: number,
    patch: {
      response_text?: string;
      response_meta?: Record<string, unknown>;
      pinned?: boolean;
      pinned_order?: number | null;
      starred?: boolean;
      muted_from_ctx?: boolean;
      composer_state?: Record<string, unknown> | string;
    }
  ) =>
    request<{ ok: boolean; turn: ChatTurn; turns: ChatTurn[]; assembled: AssembledOutput }>(
      `/turns/${turnId}`,
      {
        method: "PUT",
        body: JSON.stringify(patch),
      }
    ),
  starTurn: (turnId: number, payload: { title?: string; kind?: string; folder?: string } = {}) =>
    request<{ ok: boolean; turn: ChatTurn; prompt: PromptLibraryItem }>(`/turns/${turnId}/star`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  deleteTurn: (
    turnId: number,
    payload: {
      composer_state?: Record<string, unknown> | string;
      draft_prompt?: string;
      seed?: number;
    } | null = null
  ) =>
    request<{ ok: boolean; deleted: boolean; turns: ChatTurn[]; images: AttachmentMeta[]; assembled: AssembledOutput }>(
      `/turns/${turnId}`,
      payload ? { method: "DELETE", body: JSON.stringify(payload) } : { method: "DELETE" }
    ),

  composerPreview: (payload: {
    prompt: string;
    engine?: string;
    seed?: number;
    composer_state?: Record<string, unknown> | string;
  }) =>
    request<Record<string, unknown> & ApiBaseResponse>("/composer/preview", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  composerRun: (payload: {
    prompt: string;
    engine?: string;
    llm_task?: string;
    seed?: number;
    auto_archive?: boolean;
    composer_state?: Record<string, unknown> | string;
    record_history?: boolean;
  }) =>
    request<Record<string, unknown> & ApiBaseResponse>("/composer/run", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  listLibrary: ({
    q = "",
    kind = "",
    folder = "",
    favorite = false,
    limit = 200,
  }: {
    q?: string;
    kind?: string;
    folder?: string;
    favorite?: boolean;
    limit?: number;
  } = {}) => {
    const qs = new URLSearchParams();
    if (q) qs.set("q", q);
    if (kind) qs.set("kind", kind);
    if (folder) qs.set("folder", folder);
    if (favorite) qs.set("favorite", "1");
    qs.set("limit", String(limit));
    return request<{ ok: boolean; items: PromptLibraryItem[]; folders: string[]; prompts_dir?: string }>(`/library?${qs.toString()}`);
  },
  createPrompt: (item: Partial<PromptLibraryItem> & { content: string }) =>
    request<{ ok: boolean; item: PromptLibraryItem }>("/library", {
      method: "POST",
      body: JSON.stringify(item),
    }),
  updatePrompt: (id: number, patch: Partial<PromptLibraryItem>) =>
    request<{ ok: boolean; item: PromptLibraryItem }>(`/library/${id}`, {
      method: "PUT",
      body: JSON.stringify(patch),
    }),
  deletePrompt: (id: number) =>
    request<{ ok: boolean; deleted: boolean }>(`/library/${id}`, { method: "DELETE" }),
  rollLibrary: (filter: {
    kind?: string;
    folder?: string;
    favorite_only?: boolean;
    query?: string;
    seed?: number;
  }) =>
    request<{ ok: boolean; item: PromptLibraryItem | null }>("/library/roll", {
      method: "POST",
      body: JSON.stringify(filter),
    }),
  exportLibrary: () => request<{ ok: boolean; data: Record<string, unknown> }>("/library/export"),
  importLibrary: (data: Record<string, unknown>) =>
    request<{
      ok: boolean;
      imported_prompts: number;
      skipped_prompts: number;
      imported_rules: number;
    }>("/library/import", {
      method: "POST",
      body: JSON.stringify({ data }),
    }),
  importWorkflow: (workflow: Record<string, unknown> | string, sourceName: string, commit = false) =>
    request<{
      ok: boolean;
      items: Partial<PromptLibraryItem>[];
      imported_prompts?: number;
      skipped_prompts?: number;
    }>("/library/import_workflow", {
      method: "POST",
      body: JSON.stringify({ workflow, source_name: sourceName, commit }),
    }),

  listHistory: ({
    q = "",
    favorite = false,
    sourceMode = "",
    limit = 120,
  }: {
    q?: string;
    favorite?: boolean;
    sourceMode?: string;
    limit?: number;
  } = {}) => {
    const qs = new URLSearchParams();
    if (q) qs.set("q", q);
    if (favorite) qs.set("favorite", "1");
    if (sourceMode) qs.set("source_mode", sourceMode);
    qs.set("limit", String(limit));
    return request<{ ok: boolean; items: HistoryItem[] }>(`/history?${qs.toString()}`);
  },
  setHistoryFavorite: (id: number, favorite: boolean, notes?: string) =>
    request<{ ok: boolean; item: HistoryItem }>(`/history/${id}/favorite`, {
      method: "POST",
      body: JSON.stringify({ favorite, notes }),
    }),
  promoteHistory: (
    id: number,
    payload: { title?: string; kind?: string; folder?: string; use_raw?: boolean }
  ) =>
    request<{ ok: boolean; item: PromptLibraryItem }>(`/history/${id}/promote`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  deleteHistory: (id: number) =>
    request<{ ok: boolean; deleted: boolean }>(`/history/${id}`, { method: "DELETE" }),
  clearHistory: () =>
    request<{ ok: boolean; removed: number }>("/history/clear", {
      method: "POST",
      body: JSON.stringify({}),
    }),
  listRunSnapshots: (params: { session_id?: string; limit?: number } = {}) => {
    const qs = new URLSearchParams();
    if (params.session_id) qs.set("session_id", params.session_id);
    if (params.limit != null) qs.set("limit", String(params.limit));
    const query = qs.toString();
    return request<{ ok: boolean; items: RunSnapshotItem[] }>(
      query ? `/run_snapshots?${query}` : "/run_snapshots"
    );
  },
  listSessionRunSnapshots: (sessionId: string, limit = 30) =>
    request<{ ok: boolean; items: RunSnapshotItem[] }>(
      `/sessions/${encodeURIComponent(sessionId)}/run_snapshots?limit=${encodeURIComponent(String(limit))}`
    ),
  runSessionTrial: (
    sessionId: string,
    payload: { seed: number; external_text?: string; composer_state?: Record<string, unknown> }
  ) =>
    request<{
      ok: boolean;
      session_id: string;
      seed: number;
      prompt: string;
      negative: string;
      raw_prompt: string;
      replayed_seqs: number[];
      fallback_seqs: number[];
      replayed_messages?: SnapshotReplayedMessage[];
      trial_cached?: boolean;
      trial_seed?: number;
      trial_revision?: string;
      assembled: AssembledOutput;
    }>(`/sessions/${encodeURIComponent(sessionId)}/replay`, {
      method: "POST",
      body: JSON.stringify({ ...payload, commit: false }),
    }),
  setRunSnapshotPinned: (snapshotId: number, pinned: boolean) =>
    request<{ ok: boolean; snapshot: RunSnapshotItem }>(`/run_snapshots/${snapshotId}`, {
      method: "PATCH",
      body: JSON.stringify({ pinned }),
    }),
  deleteRunSnapshot: (snapshotId: number) =>
    request<{ ok: boolean; deleted: boolean }>(`/run_snapshots/${snapshotId}`, {
      method: "DELETE",
    }),
  pruneUnpinnedRunSnapshots: (sessionId: string, keepLatest = 0) =>
    request<{ ok: boolean; deleted_count: number }>(
      `/sessions/${encodeURIComponent(sessionId)}/run_snapshots/prune`,
      {
        method: "POST",
        body: JSON.stringify({ keep_latest: keepLatest }),
      }
    ),
  applyRunSnapshotToSession: (snapshotId: number) =>
    request<{
      ok: boolean;
      session_id: string;
      snapshot_id: number;
      updated_seqs: number[];
      session: ChatSession;
      messages: ChatMessage[];
      turns: ChatTurn[];
      assembled: AssembledOutput;
    }>(`/run_snapshots/${snapshotId}/apply`, {
      method: "POST",
      body: JSON.stringify({}),
    }),
  pinSnapshotEchoToSession: (snapshotId: number, mediaIndex?: number) =>
    request<{
      ok: boolean;
      session_id: string;
      snapshot_id: number;
      message: ChatMessage;
      session: ChatSession;
      messages: ChatMessage[];
      turns: ChatTurn[];
      images: AttachmentMeta[];
      assembled: AssembledOutput;
    }>(`/run_snapshots/${snapshotId}/pin_echo`, {
      method: "POST",
      body: JSON.stringify(mediaIndex !== undefined ? { media_index: mediaIndex } : {}),
    }),

  searchTags: ({
    q = "",
    category = "all",
    limit = 25,
  }: {
    q?: string;
    category?: string;
    limit?: number;
  } = {}) => {
    const qs = new URLSearchParams({ q, category, limit: String(limit) });
    return request<{ ok: boolean; items: TagSearchItem[] }>(`/tags/search?${qs.toString()}`);
  },
  rebuildTags: () =>
    request<Record<string, unknown> & ApiBaseResponse>("/tags/rebuild", {
      method: "POST",
      body: JSON.stringify({}),
    }),
  getTagRepos: () =>
    request<{ ok: boolean; git_available: boolean; repos: UpstreamTagRepoStatus[] }>("/tags/repos"),
  syncTags: async (payload: { include_dbr?: boolean; force_rebuild?: boolean } = {}): Promise<TagSyncResponse> => {
    const res = await fetch(`${BASE}/tags/sync`, {
      method: "POST",
      headers: buildAuthHeaders(),
      body: JSON.stringify(payload),
    });
    let data: TagSyncResponse | null = null;
    try {
      data = (await res.json()) as TagSyncResponse;
    } catch {
      return { ok: false, rolled_back: false, error: `HTTP ${res.status} (/tags/sync)` };
    }
    return data ?? { ok: false, rolled_back: false, error: `HTTP ${res.status}` };
  },
  listCustomTags: (params: { q?: string; limit?: number } = {}) => {
    const qs = new URLSearchParams();
    if (params.q) qs.set("q", params.q);
    if (params.limit != null) qs.set("limit", String(params.limit));
    const query = qs.toString();
    return request<{ ok: boolean; items: CustomTagItem[]; total?: number }>(
      query ? `/tags/custom?${query}` : "/tags/custom"
    );
  },
  saveCustomTag: (payload: {
    name: string;
    category?: number;
    zh?: string;
    aliases?: string;
    post_count?: number;
  }) =>
    request<{ ok: boolean; item: CustomTagItem }>("/tags/custom", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  deleteCustomTag: (name: string) => {
    const qs = new URLSearchParams({ name });
    return request<{ ok: boolean; deleted: boolean }>(`/tags/custom?${qs.toString()}`, {
      method: "DELETE",
    });
  },

  listWildcards: ({
    q = "",
    limit = 150,
    counts = false,
    refresh = false,
  }: {
    q?: string;
    limit?: number;
    counts?: boolean;
    refresh?: boolean;
  } = {}) => {
    const qs = new URLSearchParams({ q, limit: String(limit) });
    if (counts) qs.set("counts", "1");
    if (refresh) qs.set("refresh", "1");
    return request<{ ok: boolean; items: WildcardItem[]; local_dir?: string }>(
      `/wildcards?${qs.toString()}`
    );
  },
  getWildcardContent: (name: string) => {
    const qs = new URLSearchParams({ name });
    return request<WildcardContentResponse>(`/wildcards/content?${qs.toString()}`);
  },
  saveLocalWildcard: (payload: { name: string; content: string; overwrite?: boolean }) =>
    request<{
      ok: boolean;
      item: WildcardItem;
      name?: string;
      token?: string;
      path?: string;
      line_count?: number;
      size_bytes?: number;
      size_kb?: number;
    }>("/wildcards", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  cloneWildcardToLocal: (payload: { source_name: string; new_name?: string }) =>
    request<{
      ok: boolean;
      item: WildcardItem;
      name?: string;
      token?: string;
      path?: string;
      line_count?: number;
      size_bytes?: number;
      size_kb?: number;
    }>("/wildcards/clone", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  deleteLocalWildcard: (name: string) => {
    const qs = new URLSearchParams({ name });
    return request<{ ok: boolean; deleted: boolean }>(`/wildcards?${qs.toString()}`, {
      method: "DELETE",
    });
  },
  rollWildcard: (template: string, seed?: number) =>
    request<{ ok: boolean; result: string }>("/wildcards/roll", {
      method: "POST",
      body: JSON.stringify({ template, seed }),
    }),

  listRules: () => request<{ ok: boolean; items: RuleSetItem[]; rules_dir?: string }>("/rules"),
  saveRuleSet: (rs: RuleSetItem) =>
    request<{ ok: boolean; item: RuleSetItem }>("/rules", {
      method: "POST",
      body: JSON.stringify(rs),
    }),
  deleteRuleSet: (id: number) =>
    request<{ ok: boolean; deleted: boolean }>(`/rules/${id}`, { method: "DELETE" }),

  testLlmProfile: (profile: Partial<LlmProfile>) =>
    request<Record<string, unknown> & ApiBaseResponse>("/llm/test", {
      method: "POST",
      body: JSON.stringify({ profile }),
    }),
  preloadLlm: (payload: {
    profile_id?: string;
    profile?: Partial<LlmProfile>;
    target?: "ram" | "vram";
  }) =>
    request<PreloadLlmResponse>("/llm/preload", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getLlamaRuntimeStatus: () =>
    request<LlamaRuntimeStatusResponse>("/llm/runtime_status"),
  installLlamaRuntime: (payload: { backend?: "auto" | "cuda" | "vulkan" | "cpu"; force?: boolean } = {}) =>
    request<LlamaRuntimeStatusResponse>("/llm/install_runtime", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  tagImages: (attachments: Array<AttachmentMeta | string>, overrides?: Partial<XcnConfig["tagger"]>) =>
    request<Record<string, unknown> & ApiBaseResponse>("/tagger/tag", {
      method: "POST",
      body: JSON.stringify({ attachments, overrides }),
    }),

  listMcpTools: () => request<{ ok: boolean; items: McpToolInfo[] }>("/mcp_tools"),
  copyImage: (payload: ImageCopyPayload) =>
    request<ImageCopyResponse>("/images/copy", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getPluginUpdateStatus: (checkRemote = false) =>
    request<PluginUpdateStatusResponse>(
      `/plugin/update_status?check_remote=${checkRemote ? "1" : "0"}`
    ),
  syncPluginUpdate: () =>
    request<PluginUpdateSyncResponse>("/plugin/update", {
      method: "POST",
      body: JSON.stringify({}),
    }),
};

export function showToast(message: string, isError = false): void {
  if (typeof document === "undefined") return;
  const existing = document.querySelector(".xcn-toast-host");
  if (existing) existing.remove();
  const host = document.createElement("div");
  host.className = "xcn-scope xcn-toast-host";
  const el = document.createElement("div");
  el.className = `xcn-toast${isError ? " is-error" : ""}`;
  el.textContent = message;
  host.appendChild(el);
  const openDialog =
    document.querySelector<HTMLElement>("dialog.xcn-image-preview-dialog[open]") ||
    document.querySelector<HTMLElement>("dialog.xcn-studio-dialog[open]");
  (openDialog || document.body).appendChild(host);
  setTimeout(() => host.remove(), isError ? 4200 : 2400);
}
