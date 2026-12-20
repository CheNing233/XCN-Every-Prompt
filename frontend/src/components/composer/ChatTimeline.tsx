import * as React from "react";
import { createPortal } from "react-dom";
import { MessagePrimitive, ThreadPrimitive, type MessageState } from "@assistant-ui/react";
import {
  AlertTriangle,
  ArrowUpRight,
  BookmarkPlus,
  Check,
  ChevronRight,
  Copy,
  CornerUpLeft,
  ExternalLink,
  FileCode2,
  Film,
  ImagePlus,
  Loader2,
  Lock,
  MessageSquareQuote,
  Pencil,
  Pin,
  RotateCcw,
  Scissors,
  Settings2,
  Shield,
  Star,
  Trash2,
  Unlock,
  X,
  Zap,
  ZoomIn,
} from "lucide-react";
import type {
  AttachmentMeta,
  ChatMessage,
  InputBinding,
  InputBindingSource,
} from "@/lib/api";
import { showToast } from "@/lib/api";
import { buildAttachmentCopyTarget, copyPluginImage } from "@/lib/image-copy";
import { openImagePreview, type ImagePreviewItem } from "@/components/ui/ImagePreviewModal";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";
import type { XcnMessageMetadata } from "@/runtime/useXcnAssistantRuntime";

export interface HighlightSnippetPayload {
  text: string;
  messageId?: number;
  turnId?: number;
  messageSeq?: number;
  turnSeq?: number;
  role?: "request" | "response";
  createNewPort: boolean;
}

export interface RetryMessageOptions {
  freshSeed?: boolean;
  kind?: "user" | "agent";
  prevSeed?: number;
}

export interface ChatTimelineProps {
  messages: ChatMessage[];
  highlightedMessageId?: number | null;
  dependencyNotices?: Record<string, number[]>;
  referencedMessageIds?: Set<number>;
  onUpdateMessage: (
    messageId: number,
    patch: {
      text?: string;
      raw_text?: string;
      locked?: boolean;
      pinned?: boolean;
      starred?: boolean;
      muted_from_ctx?: boolean;
      input_binding?: InputBinding | null;
      fallback_policy?: "fail_fast" | "fallback_to_cache";
      max_retries?: number;
    }
  ) => Promise<void> | void;
  onStarMessage: (messageId: number) => Promise<void> | void;
  onDeleteMessage: (messageId: number) => Promise<void> | void;
  onRetryMessage?: (messageId: number, opts?: RetryMessageOptions) => Promise<void> | void;
  onQuoteMessage: (message: ChatMessage) => void;
  onReuseImage?: (att: AttachmentMeta) => void;
  onExportImageOutput?: (
    att: AttachmentMeta,
    meta: { turnSeq: number; role: "request" | "response" }
  ) => Promise<void> | void;
  targetStringOutputName?: string;
  pinnedMessageIdsInTarget?: Set<number>;
  onTogglePinToTarget?: (message: ChatMessage) => Promise<void> | void;
  onCreateOutputFromMessage?: (message: ChatMessage) => Promise<void> | void;
  onAddHighlightSnippet?: (payload: HighlightSnippetPayload) => Promise<void> | void;
  onCopyMessage?: (message: ChatMessage) => void;
  defaultFallbackPolicy?: "fail_fast" | "fallback_to_cache";
  compact?: boolean;
  readOnly?: boolean;
  emptyHint?: string;
  onPinSnapshotEcho?: (mediaIdx: number) => Promise<void> | void;
  className?: string;
  portalContainer?: HTMLElement | null;
}

interface TimelineContextValue {
  allMessages: ChatMessage[];
  messagesById: Map<number, ChatMessage>;
  highlightedMessageId: number | null;
  dependencyNotices: Record<string, number[]>;
  referencedMessageIds: Set<number>;
  editingMessageId: number | null;
  setEditingMessageId: React.Dispatch<React.SetStateAction<number | null>>;
  editDraft: string;
  setEditDraft: React.Dispatch<React.SetStateAction<string>>;
  busyMessageId: number | null;
  setBusyMessageId: React.Dispatch<React.SetStateAction<number | null>>;
  rawViewMessageIds: Set<number>;
  onToggleRawView: (messageId: number, showRaw: boolean) => void;
  onUpdateMessage: ChatTimelineProps["onUpdateMessage"];
  onStarMessage: ChatTimelineProps["onStarMessage"];
  onDeleteMessage: ChatTimelineProps["onDeleteMessage"];
  onRetryMessage?: ChatTimelineProps["onRetryMessage"];
  onQuoteMessage: ChatTimelineProps["onQuoteMessage"];
  onReuseImage?: ChatTimelineProps["onReuseImage"];
  onExportImageOutput?: ChatTimelineProps["onExportImageOutput"];
  onPinSnapshotEcho?: ChatTimelineProps["onPinSnapshotEcho"];
  targetStringOutputName: string;
  pinnedMessageIdsInTarget?: Set<number>;
  onTogglePinToTarget?: ChatTimelineProps["onTogglePinToTarget"];
  onCreateOutputFromMessage?: ChatTimelineProps["onCreateOutputFromMessage"];
  onCopyMessage?: ChatTimelineProps["onCopyMessage"];
  defaultFallbackPolicy: "fail_fast" | "fallback_to_cache";
  compact: boolean;
  readOnly: boolean;
  portalContainer?: HTMLElement | null;
}

const TimelineContext = React.createContext<TimelineContextValue | null>(null);

function formatMsgTime(ts?: number): string {
  if (!ts) return "";
  const d = new Date(ts * 1000);
  if (Number.isNaN(d.getTime())) return "";
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

function hasDynamicRenderSyntax(rawText?: string | null): boolean {
  const text = String(rawText || "");
  if (!text) return false;
  return (
    text.includes("{{") ||
    text.includes("{%") ||
    /__[A-Za-z0-9_\-./\\]+__/.test(text) ||
    /\{[^{}]*\|[^{}]*\}/.test(text)
  );
}

function isEchoMessage(msg: ChatMessage): boolean {
  return (
    msg.actor?.origin === "echo" ||
    String(msg.actor?.protocol || "").toUpperCase() === "ECHO"
  );
}

function isVideoAttachment(att: AttachmentMeta): boolean {
  if (String(att.media_type || "").toLowerCase() === "video") return true;
  if (String(att.mime || "").toLowerCase().startsWith("video/")) return true;
  return /\.(mp4|webm|mov|mkv|avi|m4v)$/i.test(String(att.filename || att.name || ""));
}

function isMessageFixedLocked(msg: ChatMessage): { fixed: boolean; reason: string } {
  const meta = msg.meta || {};
  const actor = msg.actor || ({} as ChatMessage["actor"]);
  if (isEchoMessage(msg)) {
    return { fixed: true, reason: "工作流回流结果固定保留，不参与提示词重算" };
  }
  if (actor.origin === "mcp" || actor.protocol === "MCP" || meta.replayable === false) {
    return { fixed: true, reason: "外部 MCP 或固定消息不可重算" };
  }
  if (meta.edited) {
    return { fixed: true, reason: "手动编辑过的消息不可重算，避免覆盖修改" };
  }
  return { fixed: false, reason: "" };
}

function resolveActorDotClass(msg: ChatMessage): string {
  const proto = String(msg.actor?.protocol || "").toUpperCase();
  const eng = String(msg.meta?.engine || msg.actor?.id || "");
  if (proto === "ECHO" || msg.actor?.origin === "echo") return "bg-primary";
  if (proto === "FN" || eng.startsWith("fn:")) return "bg-success";
  if (proto === "TORCH" || eng.startsWith("tagger")) return "bg-warning";
  if (proto === "MCP" || msg.actor?.origin === "mcp") return "bg-info";
  if (proto === "API" || msg.actor?.origin === "api" || proto === "GGUF" || proto === "LOCAL") {
    return "bg-info";
  }
  return "bg-muted-foreground";
}

function formatSpeakerParts(msg: ChatMessage): { seq: string; name: string; proto: string } {
  const name = String(msg.actor?.name || msg.meta?.model_used || msg.meta?.engine || "助手").trim();
  const proto = String(msg.actor?.protocol || "LOCAL").toUpperCase();
  return { seq: `#${msg.seq}`, name, proto };
}

function formatStreamStageLabel(stage?: string, detail?: string): string {
  if (stage === "installing_runtime") {
    return detail && detail.trim() ? detail.trim() : "正在自动准备官方 llama-server…";
  }
  switch (stage) {
    case "waiting_vram":
      return "等待本地模型资源…";
    case "freeing_vram":
      return "释放 ComfyUI 显存…";
    case "starting_worker":
      return "启动 llama-server…";
    case "loading_ram":
      return "预热运存…";
    case "loading_vram":
      return "载入显存…";
    case "prefill":
      return "处理输入…";
    case "thinking":
      return "思考中…";
    case "generating":
      return "生成中…";
    default:
      return "准备中…";
  }
}

function formatMetaSummary(msg: ChatMessage): string {
  const meta = msg.meta || {};
  if (meta.streaming) return "";
  const parts: string[] = [];
  if (isEchoMessage(msg)) {
    const atts = Array.isArray(msg.attachments) ? msg.attachments : [];
    const vids = atts.filter(isVideoAttachment).length;
    const imgs = atts.length - vids;
    if (imgs > 0) parts.push(`${imgs} 张图片`);
    if (vids > 0) parts.push(`${vids} 个视频`);
    const t = formatMsgTime(msg.created_at);
    if (t) parts.push(t);
    return parts.join(" · ");
  }
  if (meta.elapsed_ms !== undefined && meta.elapsed_ms !== null) {
    parts.push(`${meta.elapsed_ms}ms`);
  }
  if (meta.cached_in_vram) {
    parts.push("显存已加载");
  } else if (typeof meta.load_ms === "number" && meta.load_ms > 0) {
    parts.push(`加载 ${meta.load_ms}ms`);
  }
  if (typeof meta.device === "string" && meta.device.trim()) {
    const devRaw = meta.device.trim();
    const shortDev = devRaw.includes(":") ? devRaw.split(":", 1)[0].trim() : devRaw;
    if (shortDev) parts.push(shortDev);
  }
  if (meta.used_vision) {
    parts.push("识图");
  }
  if (meta.stopped) {
    parts.push("已停止");
  }
  if (typeof meta.vram_mb === "number" && meta.vram_mb > 0) {
    parts.push(`显存 ${Math.round(meta.vram_mb)}MB`);
  } else if (meta.vram_released && !meta.cached_in_vram) {
    parts.push("已释放显存");
  }
  if (meta.edited) {
    parts.push("已编辑");
  }
  if (typeof meta.retry_count === "number" && meta.retry_count > 0) {
    parts.push(`重试 ${meta.retry_count} 次`);
  }
  return parts.join(" · ");
}

const ThinkingDisclosure: React.FC<{
  reasoning: string;
  isStreaming: boolean;
  isThinkingStage: boolean;
}> = ({ reasoning, isStreaming, isThinkingStage }) => {
  const detailsRef = React.useRef<HTMLDetailsElement | null>(null);
  const userInteractedRef = React.useRef(false);

  React.useEffect(() => {
    const el = detailsRef.current;
    if (!el || userInteractedRef.current) return;
    if (isStreaming && isThinkingStage) {
      el.open = true;
    } else if (isStreaming && !isThinkingStage) {
      el.open = false;
    }
  }, [isStreaming, isThinkingStage]);

  return (
    <details
      ref={detailsRef}
      className="xcn-thinking-details mb-1.5 rounded-md border border-border/70 bg-secondary/35"
      onClick={(e) => e.stopPropagation()}
    >
      <summary
        onClick={() => {
          userInteractedRef.current = true;
        }}
        className="xcn-thinking-summary flex items-center gap-1.5 px-2 py-1 text-[11px] font-medium text-muted-foreground select-none hover:text-foreground"
      >
        <ChevronRight aria-hidden="true" className="xcn-thinking-chevron h-3 w-3 shrink-0" />
        <span>{isStreaming && isThinkingStage ? "正在思考…" : "思考过程"}</span>
        <span className="font-mono text-[10px] opacity-75 tabular-nums">
          ({reasoning.length} 字)
        </span>
      </summary>
      <div
        onWheel={(e) => {
          const el = e.currentTarget;
          if (el.scrollHeight > el.clientHeight + 2) e.stopPropagation();
        }}
        className="max-h-40 overflow-y-auto border-t border-border/60 px-2.5 py-1.5 font-mono text-[10.5px] leading-relaxed whitespace-pre-wrap break-words text-muted-foreground select-text"
      >
        {reasoning}
      </div>
    </details>
  );
};

function computeLocalDependencyNotice(
  msg: ChatMessage,
  messagesById: Map<number, ChatMessage>,
  allMessages: ChatMessage[],
  serverNotices: Record<string, number[]>
): number[] {
  const fromServer = serverNotices[String(msg.id)];
  if (Array.isArray(fromServer) && fromServer.length > 0) {
    return fromServer;
  }
  if (!msg.locked) return [];
  const unlockedSeqs = new Set<number>();
  const isUnlocked = (m: ChatMessage | undefined) =>
    Boolean(m && !m.locked && !isMessageFixedLocked(m).fixed);

  if (msg.reply_to != null) {
    const p = messagesById.get(Number(msg.reply_to));
    if (isUnlocked(p) && p) unlockedSeqs.add(p.seq);
  }
  const ib = msg.input_binding;
  if (ib?.text_from?.type === "message") {
    const p =
      ib.text_from.message_id != null
        ? messagesById.get(Number(ib.text_from.message_id))
        : allMessages.find((m) => m.seq === ib.text_from?.seq);
    if (isUnlocked(p) && p) unlockedSeqs.add(p.seq);
  }
  for (const imf of ib?.images_from || []) {
    if (imf.type === "message") {
      const p =
        imf.message_id != null
          ? messagesById.get(Number(imf.message_id))
          : allMessages.find((m) => m.seq === imf.seq);
      if (isUnlocked(p) && p) unlockedSeqs.add(p.seq);
    }
  }
  if (msg.kind === "user" && msg.raw_text) {
    for (const mm of msg.raw_text.matchAll(/\bmsg\s*\(\s*(\d+)\s*\)/g)) {
      const seq = Number(mm[1]);
      const p = allMessages.find((m) => m.seq === seq && m.seq < msg.seq);
      if (isUnlocked(p) && p) unlockedSeqs.add(p.seq);
    }
  }
  return Array.from(unlockedSeqs).sort((a, b) => a - b);
}

const StepLockButton: React.FC<{
  msg: ChatMessage;
  busy: boolean;
  dependencySeqs: number[];
  referencedByExcerpt: boolean;
  variant?: "processor" | "render";
  onToggle: (nextLocked: boolean) => void;
}> = ({ msg, busy, dependencySeqs, referencedByExcerpt, variant = "processor", onToggle }) => {
  const fixedInfo = isMessageFixedLocked(msg);
  const locked = msg.locked || fixedInfo.fixed;
  const isRender = variant === "render";

  const handleClick = (e: React.MouseEvent) => {
    e.stopPropagation();
    if (fixedInfo.fixed || busy) return;
    if (locked && referencedByExcerpt) {
      const confirmed = window.confirm(
        "此消息已被划词摘录引用，改为每次重算可能改变内容，确认切换？"
      );
      if (!confirmed) return;
    }
    onToggle(!locked);
  };

  return (
    <div className="inline-flex items-center gap-1.5">
      {fixedInfo.fixed ? (
        <span
          title={fixedInfo.reason}
          className="inline-flex h-5 cursor-default items-center gap-1 px-1 text-[10.5px] text-muted-foreground select-none"
        >
          <Shield className="h-2.5 w-2.5 opacity-75" />
          <span>不可重算</span>
        </span>
      ) : (
        <button
          type="button"
          disabled={busy}
          aria-pressed={!locked}
          onClick={handleClick}
          title={
            locked
              ? isRender
                ? "固定结果：出图时复用当前展开结果（点击切换为每次重算）"
                : "固定结果：出图时复用当前结果（点击切换为每次重算）"
              : isRender
              ? "每次重算：出图时按新 Seed 重新展开变量与词表（点击切换为固定结果）"
              : "每次重算：出图时重新运行此步骤（点击切换为固定结果）"
          }
          className={cn(
            "inline-flex h-5.5 items-center gap-1 rounded-md border px-2 text-[10.5px] font-medium transition-colors duration-150 disabled:opacity-55",
            locked
              ? "border-input bg-transparent text-muted-foreground hover:bg-accent hover:text-foreground"
              : "border-input bg-[color-mix(in_oklch,var(--card)_88%,var(--warning))] text-foreground hover:bg-accent"
          )}
        >
          {locked ? (
            <Lock className="h-2.5 w-2.5 text-muted-foreground" />
          ) : (
            <Unlock className="h-2.5 w-2.5 text-warning" />
          )}
          <span>{locked ? "固定结果" : "每次重算"}</span>
        </button>
      )}
      {dependencySeqs.length > 0 && (
        <span
          title={`前置步骤 ${dependencySeqs.map((s) => `#${s}`).join(", ")} 已设为每次重算，但本步仍为固定结果，不会自动联动`}
          className="inline-flex items-center gap-1 text-[10.5px] text-warning"
        >
          <span className="h-1.5 w-1.5 rounded-full bg-warning" aria-hidden="true" />
          未联动
        </span>
      )}
    </div>
  );
};

const StepConfigPopover: React.FC<{
  msg: ChatMessage;
  priorMessages: ChatMessage[];
  busy: boolean;
  defaultFallbackPolicy: "fail_fast" | "fallback_to_cache";
  portalContainer?: HTMLElement | null;
  onSave: (patch: {
    input_binding?: InputBinding | null;
    fallback_policy?: "fail_fast" | "fallback_to_cache";
    max_retries?: number;
    muted_from_ctx?: boolean;
  }) => Promise<void> | void;
}> = ({ msg, priorMessages, busy, defaultFallbackPolicy, portalContainer, onSave }) => {
  const [open, setOpen] = React.useState(false);
  const [textSourceKey, setTextSourceKey] = React.useState<string>("auto");
  const [selectedImageKeys, setSelectedImageKeys] = React.useState<Set<string>>(new Set());
  const [cardinality, setCardinality] = React.useState<
    "merge_all" | "take_first" | "take_last" | "strict_one"
  >("merge_all");
  const [fallbackPolicy, setFallbackPolicy] = React.useState<"fail_fast" | "fallback_to_cache">(
    defaultFallbackPolicy
  );
  const [maxRetries, setMaxRetries] = React.useState<number>(0);
  const [muted, setMuted] = React.useState<boolean>(false);

  React.useEffect(() => {
    if (!open) return;
    const ib = msg.input_binding || {};
    if (ib.text_from?.type === "external") {
      setTextSourceKey("external");
    } else if (ib.text_from?.type === "message") {
      const targetId =
        ib.text_from.message_id ??
        priorMessages.find((m) => m.seq === ib.text_from?.seq)?.id;
      setTextSourceKey(targetId != null ? `msg:${targetId}` : "auto");
    } else {
      setTextSourceKey("auto");
    }

    const keys = new Set<string>();
    for (const imf of ib.images_from || []) {
      if (imf.type === "wired") keys.add("wired");
      else if (imf.type === "message") {
        const mid =
          imf.message_id ?? priorMessages.find((m) => m.seq === imf.seq)?.id;
        if (mid != null) keys.add(`msg:${mid}`);
      } else if (imf.type === "attachment" && imf.filename) {
        keys.add(`att:${imf.filename}`);
      }
    }
    setSelectedImageKeys(keys);
    setCardinality(ib.image_cardinality || "merge_all");
    setFallbackPolicy(
      msg.meta?.fallback_policy === "fail_fast"
        ? "fail_fast"
        : msg.meta?.fallback_policy === "fallback_to_cache"
        ? "fallback_to_cache"
        : defaultFallbackPolicy
    );
    setMaxRetries(typeof msg.meta?.max_retries === "number" ? msg.meta.max_retries : 0);
    setMuted(Boolean(msg.muted_from_ctx));
  }, [open, msg, priorMessages, defaultFallbackPolicy]);

  const imageProducingPrior = React.useMemo(
    () =>
      priorMessages.filter(
        (m) => Array.isArray(m.attachments) && m.attachments.some((a) => !isVideoAttachment(a))
      ),
    [priorMessages]
  );

  const isApiStep =
    msg.actor?.origin === "api" ||
    String(msg.actor?.protocol || "").toUpperCase() === "API";

  const handleSave = async () => {
    let textFrom: InputBindingSource | null = null;
    if (textSourceKey === "external") {
      textFrom = { type: "external" };
    } else if (textSourceKey.startsWith("msg:")) {
      const mid = Number(textSourceKey.slice(4));
      const target = priorMessages.find((m) => m.id === mid);
      if (target) {
        textFrom = { type: "message", message_id: target.id, seq: target.seq };
      }
    }

    const imagesFrom: InputBindingSource[] = [];
    for (const key of selectedImageKeys) {
      if (key === "wired") {
        imagesFrom.push({ type: "wired" });
      } else if (key.startsWith("msg:")) {
        const mid = Number(key.slice(4));
        const target = priorMessages.find((m) => m.id === mid);
        if (target) {
          imagesFrom.push({ type: "message", message_id: target.id, seq: target.seq });
        }
      } else if (key.startsWith("att:")) {
        imagesFrom.push({ type: "attachment", filename: key.slice(4) });
      }
    }

    const nextBinding: InputBinding | null =
      textFrom || imagesFrom.length > 0 || cardinality !== "merge_all"
        ? {
            ...(textFrom ? { text_from: textFrom } : {}),
            ...(imagesFrom.length > 0 ? { images_from: imagesFrom } : {}),
            image_cardinality: cardinality,
          }
        : null;

    await onSave({
      input_binding: nextBinding,
      fallback_policy: fallbackPolicy,
      max_retries: isApiStep ? maxRetries : undefined,
      muted_from_ctx: muted,
    });
    setOpen(false);
  };

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <button
          type="button"
          title="步骤入参绑定、重放兜底与静音设置"
          onClick={(e) => e.stopPropagation()}
          className="inline-flex h-5.5 w-5.5 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-accent hover:text-foreground"
        >
          <Settings2 className="h-3 w-3" />
        </button>
      </PopoverTrigger>
      <PopoverContent
        container={portalContainer}
        align="end"
        side="bottom"
        sideOffset={6}
        onPointerDown={(e) => e.stopPropagation()}
        onKeyDown={(e) => e.stopPropagation()}
        onWheel={(e) => e.stopPropagation()}
        className="w-72 space-y-2.5 p-3 text-xs"
      >
        <div className="flex items-center justify-between border-b border-border pb-1.5">
          <span className="font-semibold text-foreground">步骤 #{msg.seq} 配置</span>
          <button
            type="button"
            onClick={() => setOpen(false)}
            className="rounded p-0.5 text-muted-foreground hover:bg-accent hover:text-foreground"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>

        {/* Text Binding */}
        <div className="space-y-1">
          <label className="text-[10.5px] font-medium text-muted-foreground">文本来源</label>
          <select
            value={textSourceKey}
            onChange={(e) => setTextSourceKey(e.target.value)}
            className="h-7 w-full rounded-md border border-input bg-background px-2 text-[11px] text-foreground"
          >
            <option value="auto">默认（前置消息）</option>
            <option value="external">连线文本</option>
            {priorMessages.map((pm) => (
              <option key={pm.id} value={`msg:${pm.id}`}>
                #{pm.seq} {pm.actor?.name || (pm.kind === "user" ? "用户" : "助手")}
              </option>
            ))}
          </select>
        </div>

        {/* Image Binding */}
        <div className="space-y-1">
          <label className="text-[10.5px] font-medium text-muted-foreground">
            图片来源（留空按默认）
          </label>
          <div className="max-h-24 space-y-1 overflow-y-auto rounded-md border border-border bg-background p-1.5 text-[11px]">
            <label className="flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={selectedImageKeys.has("wired")}
                onChange={(e) => {
                  const next = new Set(selectedImageKeys);
                  if (e.target.checked) next.add("wired");
                  else next.delete("wired");
                  setSelectedImageKeys(next);
                }}
              />
              <span>连线图</span>
            </label>
            {imageProducingPrior.map((pm) => {
              const key = `msg:${pm.id}`;
              return (
                <label key={key} className="flex cursor-pointer items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={selectedImageKeys.has(key)}
                    onChange={(e) => {
                      const next = new Set(selectedImageKeys);
                      if (e.target.checked) next.add(key);
                      else next.delete(key);
                      setSelectedImageKeys(next);
                    }}
                  />
                  <span className="truncate">
                    #{pm.seq} {pm.actor?.name || "用户"} ({pm.attachments.length}图)
                  </span>
                </label>
              );
            })}
          </div>
        </div>

        {/* Image Cardinality */}
        <div className="space-y-1">
          <label className="text-[10.5px] font-medium text-muted-foreground">多图处理</label>
          <select
            value={cardinality}
            onChange={(e) =>
              setCardinality(
                e.target.value as "merge_all" | "take_first" | "take_last" | "strict_one"
              )
            }
            className="h-7 w-full rounded-md border border-input bg-background px-2 text-[11px] text-foreground"
          >
            <option value="merge_all">合并多图</option>
            <option value="take_first">仅取首张</option>
            <option value="take_last">仅取末张</option>
            <option value="strict_one">限定单图</option>
          </select>
        </div>

        {/* Fallback Policy & Retries */}
        <div className="grid grid-cols-2 gap-2">
          <div className={cn("space-y-1", !isApiStep && "col-span-2")}>
            <label className="text-[10.5px] font-medium text-muted-foreground">失败处理</label>
            <select
              value={fallbackPolicy}
              onChange={(e) =>
                setFallbackPolicy(
                  e.target.value === "fallback_to_cache" ? "fallback_to_cache" : "fail_fast"
                )
              }
              className="h-7 w-full rounded-md border border-input bg-background px-2 text-[11px] text-foreground"
            >
              <option value="fallback_to_cache">使用上次缓存</option>
              <option value="fail_fast">立即中止</option>
            </select>
          </div>
          {isApiStep && (
            <div className="space-y-1">
              <label className="text-[10.5px] font-medium text-muted-foreground">失败重试</label>
              <select
                value={maxRetries}
                onChange={(e) => setMaxRetries(Number(e.target.value))}
                className="h-7 w-full rounded-md border border-input bg-background px-2 text-[11px] text-foreground"
              >
                <option value={0}>0 次</option>
                <option value={1}>1 次</option>
                <option value={2}>2 次</option>
              </select>
            </div>
          )}
        </div>

        {/* Mute from context */}
        <label className="flex cursor-pointer items-center justify-between pt-0.5 text-[11px] text-muted-foreground">
          <span>不计入对话历史</span>
          <Switch checked={muted} onCheckedChange={setMuted} />
        </label>

        <div className="flex justify-end gap-1.5 pt-1">
          <Button size="xs" variant="ghost" onClick={() => setOpen(false)}>
            取消
          </Button>
          <Button size="xs" variant="default" disabled={busy} onClick={() => void handleSave()}>
            保存
          </Button>
        </div>
      </PopoverContent>
    </Popover>
  );
};

const UserMessageCard: React.FC<{ msg: ChatMessage }> = ({ msg }) => {
  const ctx = React.useContext(TimelineContext);
  if (!ctx) return null;

  const meta = msg.meta || {};
  const attachments = Array.isArray(msg.attachments) ? msg.attachments : [];
  const skills = Array.isArray(meta.skills) ? meta.skills : [];
  const contextSeqs = Array.isArray(meta.context_seqs) ? meta.context_seqs : [];
  const showingRaw = ctx.rawViewMessageIds.has(msg.id);
  const renderedText = String(msg.rendered_text || msg.text || "");
  const rawText = String(msg.raw_text || renderedText || "");
  const displayText = showingRaw ? rawText : renderedText;
  const isDynamicUser = hasDynamicRenderSyntax(rawText);
  const showRenderLock =
    isDynamicUser ||
    !msg.locked ||
    Boolean(msg.input_binding?.text_from || msg.input_binding?.images_from?.length);
  const fixedInfo = isMessageFixedLocked(msg);
  const isHighlighted = ctx.highlightedMessageId === msg.id;
  const isBusy = ctx.busyMessageId === msg.id;
  const isPinned = ctx.pinnedMessageIdsInTarget
    ? ctx.pinnedMessageIdsInTarget.has(Number(msg.id))
    : msg.pinned_order !== null && msg.pinned_order !== undefined;

  const depSeqs = computeLocalDependencyNotice(
    msg,
    ctx.messagesById,
    ctx.allMessages,
    ctx.dependencyNotices
  );
  const timeStr = formatMsgTime(msg.created_at);

  return (
    <div
      data-turn-id={msg.id}
      data-message-id={msg.id}
      className={cn(
        "xcn-turn flex justify-end rounded-xl p-0.5 transition-all",
        isHighlighted && "ring-1 ring-primary bg-primary/8"
      )}
    >
      <div
        className={cn(
          "w-fit min-w-0 max-w-[90%] rounded-xl rounded-br-sm border bg-secondary/45 px-2.5 py-2 text-foreground",
          isPinned ? "border-input" : "border-border",
          ctx.compact ? "text-[11.5px]" : "text-xs"
        )}
      >
        {attachments.length > 0 && (() => {
          const userPreviewItems: ImagePreviewItem[] = attachments.map((a) => ({
            url: a.url || `/xcn_every_prompt/attachments/${encodeURIComponent(a.filename)}`,
            title: a.name || a.filename,
            width: a.width,
            height: a.height,
            copyTarget: buildAttachmentCopyTarget(a),
          }));
          return (
          <div className="mb-1.5 flex flex-wrap gap-1.5">
            {attachments.map((att, idx) => {
              return (
                <div
                  key={`${att.filename}_${idx}`}
                  className="group relative h-12 w-12 overflow-hidden rounded-md border border-border bg-background"
                >
                  <button
                    type="button"
                    title="点击预览大图（预览窗内可缩放、拖拽，Ctrl+C 复制）"
                    onClick={(e) => {
                      e.stopPropagation();
                      openImagePreview({ items: userPreviewItems, initialIndex: idx });
                    }}
                    className="block h-full w-full cursor-zoom-in"
                  >
                    <img
                      src={att.url || `/xcn_every_prompt/attachments/${encodeURIComponent(att.filename)}`}
                      alt={att.name || "attachment"}
                      className="h-full w-full object-cover"
                    />
                  </button>
                  {!ctx.readOnly && (
                  <div className="absolute inset-x-0.5 bottom-0.5 flex items-center justify-between gap-0.5">
                    {ctx.onExportImageOutput && !att.missing && (
                      <button
                        type="button"
                        title="导出为图片端口"
                        onClick={(e) => {
                          e.stopPropagation();
                          void ctx.onExportImageOutput?.(att, { turnSeq: msg.seq, role: "request" });
                        }}
                        className="flex h-5 w-5 items-center justify-center rounded bg-black/75 text-foreground opacity-90 transition-colors hover:bg-primary hover:text-primary-foreground"
                      >
                        <ImagePlus className="h-3 w-3" />
                      </button>
                    )}
                    {ctx.onReuseImage && (
                      <button
                        type="button"
                        title="将此图带入下方输入附件区"
                        onClick={(e) => {
                          e.stopPropagation();
                          ctx.onReuseImage?.(att);
                        }}
                        className="ml-auto flex h-5 w-5 items-center justify-center rounded bg-black/75 text-foreground opacity-90 transition-colors hover:bg-primary hover:text-primary-foreground"
                      >
                        <CornerUpLeft className="h-3 w-3" />
                      </button>
                    )}
                  </div>
                  )}
                </div>
              );
            })}
          </div>
          );
        })()}

        {skills.length > 0 && (
          <div className="mb-1 flex flex-wrap gap-1">
            {skills.map((s) => (
              <Badge key={s.id} variant="secondary" className="px-1.5 py-0 text-[10px]">
                <Zap className="h-2.5 w-2.5 text-muted-foreground" />
                {s.label || s.id}
              </Badge>
            ))}
          </div>
        )}

        {displayText ? (
          <div
            data-xcn-selectable="true"
            data-message-id={msg.id}
            data-message-seq={msg.seq}
            data-turn-id={msg.id}
            data-turn-seq={msg.seq}
            data-turn-role="request"
            className={cn(
              "whitespace-pre-wrap break-words leading-relaxed select-text",
              showingRaw ? "font-mono text-muted-foreground" : "text-foreground"
            )}
          >
            {displayText}
          </div>
        ) : showingRaw ? (
          <div className="font-mono text-[11px] text-muted-foreground/80">（无文本输入）</div>
        ) : null}

        <div className="mt-2 flex flex-wrap items-center gap-2 text-[10.5px] text-muted-foreground">
          <span className="font-mono font-medium text-foreground/80">#{msg.seq} 用户</span>
          <span
            role="group"
            aria-label="切换查看已渲染结果或原始输入"
            className="inline-flex items-center rounded-md bg-muted p-0.5 text-[10px]"
          >
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                ctx.onToggleRawView(msg.id, false);
              }}
              aria-pressed={!showingRaw}
              title="查看变量展开后的实际文本"
              className={cn(
                "rounded px-1.5 py-0 leading-4 transition-colors duration-150",
                !showingRaw
                  ? "bg-background font-medium text-foreground ring-1 ring-border"
                  : "text-muted-foreground hover:text-foreground"
              )}
            >
              展开
            </button>
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                ctx.onToggleRawView(msg.id, true);
              }}
              aria-pressed={showingRaw}
              title="查看发送前的原始输入"
              className={cn(
                "rounded px-1.5 py-0 leading-4 transition-colors duration-150",
                showingRaw
                  ? "bg-background font-medium text-foreground ring-1 ring-border"
                  : "text-muted-foreground hover:text-foreground"
              )}
            >
              原文
            </button>
          </span>

          {ctx.readOnly ? (
            meta.snapshot_replayed ? (
              <Badge
                variant="secondary"
                className="border border-primary/35 bg-primary/12 px-1.5 py-0 text-[10px] font-medium text-primary"
                title="此步骤在本次快照运行中动态重放产生"
              >
                本次重放
              </Badge>
            ) : null
          ) : (
            <>
              {showRenderLock && (
                <StepLockButton
                  msg={msg}
                  variant="render"
                  busy={isBusy}
                  dependencySeqs={depSeqs}
                  referencedByExcerpt={ctx.referencedMessageIds.has(msg.id)}
                  onToggle={async (nextLocked) => {
                    ctx.setBusyMessageId(msg.id);
                    try {
                      await ctx.onUpdateMessage(msg.id, { locked: nextLocked });
                    } finally {
                      ctx.setBusyMessageId(null);
                    }
                  }}
                />
              )}
              {meta.snapshot_replayed && meta.live_overlay_source && (
                <Badge
                  variant="secondary"
                  className="border border-primary/35 bg-primary/12 px-1.5 py-0 text-[10px] font-medium text-primary tabular-nums"
                  title={
                    meta.live_overlay_source === "trial"
                      ? "当前展示本次试算结果"
                      : meta.live_snapshot_id
                      ? `当前展示最新快照 #${meta.live_snapshot_id} 的重放结果`
                      : "当前展示最新运行的重放结果"
                  }
                >
                  {meta.live_overlay_source === "trial"
                    ? "试算结果"
                    : meta.live_snapshot_id
                    ? `快照 #${meta.live_snapshot_id}`
                    : "最新重放"}
                </Badge>
              )}
            </>
          )}

          {meta.params_summary ? <span className="tabular-nums">{String(meta.params_summary)}</span> : null}
          {contextSeqs.length > 0 && (
            <span className="text-muted-foreground">· 引用 #{contextSeqs.join(", #")}</span>
          )}
          <span className="ml-auto inline-flex items-center gap-1">
            {timeStr && <span className="tabular-nums opacity-75">{timeStr}</span>}
            {ctx.readOnly && (renderedText || rawText) && (
              <Button
                size="xs"
                variant="ghost"
                onClick={() => {
                  navigator.clipboard?.writeText(renderedText || rawText);
                  if (ctx.onCopyMessage) ctx.onCopyMessage(msg);
                  else showToast("已复制消息文本");
                }}
                title="复制消息文本"
                aria-label="复制消息文本"
                className="h-5 w-5 p-0 text-muted-foreground hover:text-foreground"
              >
                <Copy className="h-2.5 w-2.5" />
              </Button>
            )}
          </span>
        </div>

        {/* Action row for SpeakOnly / User message reuse (live editable mode only) */}
        {!ctx.readOnly && (
        <div className="mt-1.5 flex flex-wrap items-center justify-between gap-x-3 gap-y-1.5 border-t border-border pt-1.5">
          <div className="flex flex-wrap items-center gap-1">
            {renderedText && (
              <Button
                size="xs"
                variant={isPinned ? "secondary" : "outline"}
                aria-pressed={isPinned}
                disabled={isBusy}
                onClick={async () => {
                  ctx.setBusyMessageId(msg.id);
                  try {
                    if (ctx.onTogglePinToTarget) await ctx.onTogglePinToTarget(msg);
                    else await ctx.onUpdateMessage(msg.id, { pinned: !isPinned });
                  } finally {
                    ctx.setBusyMessageId(null);
                  }
                }}
                className="h-5.5 px-2 text-[10.5px]"
              >
                <Pin className={cn("h-2.5 w-2.5", isPinned ? "text-primary" : "text-muted-foreground")} />
                {isPinned ? `已在 ${ctx.targetStringOutputName}` : `拼入 ${ctx.targetStringOutputName}`}
              </Button>
            )}
            {isDynamicUser && !fixedInfo.fixed && ctx.onRetryMessage && (
              <Button
                size="xs"
                variant="outline"
                disabled={isBusy}
                onClick={async () => {
                  ctx.setBusyMessageId(msg.id);
                  try {
                    await ctx.onRetryMessage?.(msg.id, {
                      freshSeed: true,
                      kind: "user",
                      prevSeed: typeof meta.seed === "number" ? meta.seed : undefined,
                    });
                  } finally {
                    ctx.setBusyMessageId(null);
                  }
                }}
                title="按新随机种子重新展开此条输入（不影响下游已锁定步骤）"
                className="h-5.5 px-2 text-[10.5px]"
              >
                <RotateCcw className="h-2.5 w-2.5 text-muted-foreground" />
                重算
              </Button>
            )}
            <Button
              size="xs"
              variant="outline"
              onClick={() => ctx.onQuoteMessage(msg)}
              title={`在输入框中引用 #${msg.seq}`}
              className="h-5.5 px-2 text-[10.5px]"
            >
              <MessageSquareQuote className="h-2.5 w-2.5 text-muted-foreground" />
              引用
            </Button>
          </div>
          <div className="flex items-center gap-0.5">
            <Button
              size="xs"
              variant="ghost"
              onClick={() => {
                navigator.clipboard?.writeText(renderedText || rawText);
                if (ctx.onCopyMessage) ctx.onCopyMessage(msg);
                else showToast("已复制消息文本");
              }}
              title="复制"
              className="h-5.5 w-5.5 p-0"
            >
              <Copy className="h-2.5 w-2.5" />
            </Button>
            <Button
              size="xs"
              variant="ghost"
              disabled={isBusy}
              onClick={async () => {
                ctx.setBusyMessageId(msg.id);
                try {
                  await ctx.onDeleteMessage(msg.id);
                } finally {
                  ctx.setBusyMessageId(null);
                }
              }}
              title="删除此条消息"
              className="h-5.5 w-5.5 p-0 text-muted-foreground hover:text-destructive"
            >
              <Trash2 className="h-2.5 w-2.5" />
            </Button>
          </div>
        </div>
        )}
      </div>
    </div>
  );
};

const AgentMessageCard: React.FC<{ msg: ChatMessage }> = ({ msg }) => {
  const ctx = React.useContext(TimelineContext);
  if (!ctx) return null;

  const meta = msg.meta || {};
  const isStreaming = Boolean(meta.streaming);
  const isError = !isStreaming && meta.status === "error";
  const isFallback = Boolean(meta.fallback_used || meta.status === "fallback");
  const reasoningText = typeof meta.reasoning === "string" ? meta.reasoning : "";
  const isThinkingStage = meta.stream_stage === "thinking";
  const attachments = Array.isArray(msg.attachments) ? msg.attachments : [];
  const isEditing = ctx.editingMessageId === msg.id;
  const isHighlighted = ctx.highlightedMessageId === msg.id;
  const isBusy = ctx.busyMessageId === msg.id;
  const fixedInfo = isMessageFixedLocked(msg);
  const isPinned = ctx.pinnedMessageIdsInTarget
    ? ctx.pinnedMessageIdsInTarget.has(Number(msg.id))
    : msg.pinned_order !== null && msg.pinned_order !== undefined;

  const isEcho = isEchoMessage(msg);
  const isSnapshotEcho = isEcho && meta.source === "snapshot_echo";
  const hasText = Boolean(String(msg.text || "").trim());
  const actorDot = resolveActorDotClass(msg);
  const speaker = formatSpeakerParts(msg);
  const metaSummary = formatMetaSummary(msg);
  const priorMessages = React.useMemo(
    () => ctx.allMessages.filter((m) => m.seq < msg.seq),
    [ctx.allMessages, msg.seq]
  );
  const depSeqs = computeLocalDependencyNotice(
    msg,
    ctx.messagesById,
    ctx.allMessages,
    ctx.dependencyNotices
  );

  const [copyBusyKey, setCopyBusyKey] = React.useState<string | null>(null);
  const [copiedKey, setCopiedKey] = React.useState<string | null>(null);
  const [loadedDims, setLoadedDims] = React.useState<Record<string, { w: number; h: number }>>({});
  const copyTimerRef = React.useRef<number | null>(null);

  React.useEffect(() => {
    return () => {
      if (copyTimerRef.current != null) window.clearTimeout(copyTimerRef.current);
    };
  }, []);

  const handleCopyAttachmentImage = async (
    att: AttachmentMeta,
    actionKey: string,
    includeMetadata: boolean
  ) => {
    const target = buildAttachmentCopyTarget(att);
    if (!target || copyBusyKey) return;
    setCopyBusyKey(actionKey);
    try {
      const res = await copyPluginImage(target, { includeMetadata });
      if (res.ok) {
        setCopiedKey(actionKey);
        if (copyTimerRef.current != null) window.clearTimeout(copyTimerRef.current);
        copyTimerRef.current = window.setTimeout(() => setCopiedKey(null), 1600);
      }
    } finally {
      setCopyBusyKey(null);
    }
  };

  const handleTogglePin = async () => {
    ctx.setBusyMessageId(msg.id);
    try {
      if (ctx.onTogglePinToTarget) {
        await ctx.onTogglePinToTarget(msg);
      } else {
        await ctx.onUpdateMessage(msg.id, { pinned: !isPinned });
      }
    } finally {
      ctx.setBusyMessageId(null);
    }
  };

  const handleStar = async () => {
    if (msg.starred) {
      showToast("该气泡已收藏在提示词库中");
      return;
    }
    ctx.setBusyMessageId(msg.id);
    try {
      await ctx.onStarMessage(msg.id);
    } finally {
      ctx.setBusyMessageId(null);
    }
  };

  const handleSaveEdit = async () => {
    ctx.setBusyMessageId(msg.id);
    try {
      await ctx.onUpdateMessage(msg.id, { text: ctx.editDraft });
      ctx.setEditingMessageId(null);
    } finally {
      ctx.setBusyMessageId(null);
    }
  };

  const handleDelete = async () => {
    ctx.setBusyMessageId(msg.id);
    try {
      await ctx.onDeleteMessage(msg.id);
    } finally {
      ctx.setBusyMessageId(null);
    }
  };

  const handleRetry = async (freshSeed = false) => {
    if (!ctx.onRetryMessage) return;
    ctx.setBusyMessageId(msg.id);
    try {
      await ctx.onRetryMessage(msg.id, {
        freshSeed,
        kind: "agent",
        prevSeed: typeof meta.seed === "number" ? meta.seed : undefined,
      });
    } finally {
      ctx.setBusyMessageId(null);
    }
  };

  const handleCopy = () => {
    navigator.clipboard?.writeText(msg.text || "");
    if (ctx.onCopyMessage) {
      ctx.onCopyMessage(msg);
    } else {
      showToast("已复制气泡文本");
    }
  };

  return (
    <div
      data-turn-id={msg.id}
      data-message-id={msg.id}
      className={cn(
        "xcn-turn flex justify-start rounded-xl p-0.5 transition-all",
        isHighlighted && "ring-1 ring-primary bg-primary/8"
      )}
    >
      <div
        className={cn(
          "min-w-0 max-w-[94%] rounded-xl rounded-bl-sm border bg-card px-2.5 py-2 transition-colors",
          isEditing ? "w-full" : "w-fit",
          isError
            ? "border-destructive/45 bg-[color-mix(in_oklch,var(--card)_92%,var(--destructive))]"
            : isPinned
            ? "border-input"
            : "border-border",
          msg.muted_from_ctx && !isEcho && "opacity-65"
        )}
      >
        {/* Header: Speaker + Telemetry + Lock + Step Config */}
        <div className="mb-1.5 flex flex-wrap items-center justify-between gap-x-3 gap-y-1.5">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="inline-flex items-center gap-1.5 text-xs font-medium text-foreground">
              <span className={cn("h-1.5 w-1.5 shrink-0 rounded-full", actorDot)} aria-hidden="true" />
              <span className="font-mono text-[11px] text-muted-foreground">{speaker.seq}</span>
              <span className="truncate max-w-[180px]">{speaker.name}</span>
            </span>
            <span className="rounded bg-muted px-1 py-0 font-mono text-[10px] text-muted-foreground">
              {speaker.proto}
            </span>
            {isFallback && (
              <Badge
                variant="warning"
                title={String(meta.notice || "本步执行失败，已自动使用上次缓存")}
                className="px-1.5 py-0 text-[10px]"
              >
                回退缓存
              </Badge>
            )}
            {meta.notice && !isFallback && (
              <span
                title={String(meta.notice)}
                className="max-w-[180px] truncate text-[10.5px] text-warning"
              >
                · {String(meta.notice)}
              </span>
            )}
            {isStreaming && (
              <span className="inline-flex items-center gap-1 text-[10.5px] font-medium text-info">
                <Loader2 aria-hidden="true" className="h-2.5 w-2.5 motion-safe:animate-spin" />
                <span>{formatStreamStageLabel(meta.stream_stage, meta.stream_stage_message)}</span>
              </span>
            )}
            {metaSummary && (
              <span className="text-[10.5px] font-mono text-muted-foreground tabular-nums">{metaSummary}</span>
            )}
          </div>

          {!isStreaming && (
            ctx.readOnly ? (
              <div className="flex flex-wrap items-center gap-1">
                {meta.snapshot_replayed && !isFallback && (
                  <Badge
                    variant="secondary"
                    className="border border-primary/35 bg-primary/12 px-1.5 py-0 text-[10px] font-medium text-primary"
                    title="此步骤在本次快照运行中动态重放产生"
                  >
                    本次重放
                  </Badge>
                )}
                {(!isEcho || hasText) && !isError && (
                  <Button
                    size="xs"
                    variant="ghost"
                    onClick={handleCopy}
                    title="复制内容"
                    aria-label="复制内容"
                    className="h-5.5 w-5.5 p-0 text-muted-foreground hover:text-foreground"
                  >
                    <Copy className="h-3 w-3" />
                  </Button>
                )}
              </div>
            ) : isSnapshotEcho ? (
              <div className="flex flex-wrap items-center gap-1">
                {typeof meta.snapshot_id === "number" && (
                  <Badge
                    variant="secondary"
                    className="border border-primary/30 bg-primary/10 px-1.5 py-0 text-[10px] font-medium text-primary tabular-nums"
                    title={`来自最新运行快照 #${meta.snapshot_id} 的回流结果（点击图片下方保存按钮可保留到会话中）`}
                  >
                    快照 #{meta.snapshot_id}
                  </Badge>
                )}
                {hasText && !isError && (
                  <Button
                    size="xs"
                    variant="ghost"
                    onClick={handleCopy}
                    title="复制内容"
                    aria-label="复制内容"
                    className="h-5.5 w-5.5 p-0 text-muted-foreground hover:text-foreground"
                  >
                    <Copy className="h-3 w-3" />
                  </Button>
                )}
              </div>
            ) : !isEcho ? (
          <div className="flex flex-wrap items-center gap-1">
            {meta.snapshot_replayed && meta.live_overlay_source && !isFallback && (
              <Badge
                variant="secondary"
                className="border border-primary/35 bg-primary/12 px-1.5 py-0 text-[10px] font-medium text-primary tabular-nums"
                title={
                  meta.live_overlay_source === "trial"
                    ? "当前展示本次试算结果"
                    : meta.live_snapshot_id
                    ? `当前展示最新快照 #${meta.live_snapshot_id} 的重放结果`
                    : "当前展示最新运行的重放结果"
                }
              >
                {meta.live_overlay_source === "trial"
                  ? "试算结果"
                  : meta.live_snapshot_id
                  ? `快照 #${meta.live_snapshot_id}`
                  : "最新重放"}
              </Badge>
            )}
            <StepLockButton
              msg={msg}
              busy={isBusy}
              dependencySeqs={depSeqs}
              referencedByExcerpt={ctx.referencedMessageIds.has(msg.id)}
              onToggle={async (nextLocked) => {
                ctx.setBusyMessageId(msg.id);
                try {
                  await ctx.onUpdateMessage(msg.id, { locked: nextLocked });
                } finally {
                  ctx.setBusyMessageId(null);
                }
              }}
            />
            <StepConfigPopover
              msg={msg}
              priorMessages={priorMessages}
              busy={isBusy}
              defaultFallbackPolicy={ctx.defaultFallbackPolicy}
              portalContainer={ctx.portalContainer}
              onSave={async (patch) => {
                ctx.setBusyMessageId(msg.id);
                try {
                  await ctx.onUpdateMessage(msg.id, patch);
                } finally {
                  ctx.setBusyMessageId(null);
                }
              }}
            />
          </div>
            ) : null
          )}
        </div>

        {/* Output Media produced by Echo role or regular agent step */}
        {attachments.length > 0 && isEcho && (() => {
          const echoImageEntries = attachments
            .map((a, i) => ({ att: a, origIdx: i }))
            .filter(({ att: a }) => !isVideoAttachment(a));
          const echoPreviewItems: ImagePreviewItem[] = echoImageEntries.map(({ att: a, origIdx }) => {
            const dk = `${a.filename}_${origIdx}`;
            return {
              url: a.url || `/xcn_every_prompt/attachments/${encodeURIComponent(a.filename)}`,
              title: a.name || a.filename,
              width: (a.width && a.width > 0 ? a.width : loadedDims[dk]?.w) || undefined,
              height: (a.height && a.height > 0 ? a.height : loadedDims[dk]?.h) || undefined,
              copyTarget: buildAttachmentCopyTarget(a),
            };
          });
          return (
          <div
            className={cn(
              "mb-1.5 gap-2",
              attachments.length === 1
                ? "flex flex-col items-start"
                : ctx.compact
                ? "grid grid-cols-[repeat(2,minmax(0,136px))]"
                : attachments.length === 2
                ? "grid grid-cols-[repeat(2,minmax(0,184px))]"
                : "grid grid-cols-[repeat(2,minmax(0,184px))] sm:grid-cols-[repeat(3,minmax(0,184px))]"
            )}
          >
            {attachments.map((att, idx) => {
              const isVid = isVideoAttachment(att);
              const mediaUrl =
                att.url || `/xcn_every_prompt/attachments/${encodeURIComponent(att.filename)}`;
              const isLocalAttachment = mediaUrl.startsWith("/xcn_every_prompt/attachments/");
              if (isVid) {
                return (
                  <div
                    key={`echo_vid_${att.filename}_${idx}`}
                    className={cn(
                      "col-span-full w-fit min-w-[min(100%,220px)] overflow-hidden rounded-lg border border-border bg-background",
                      ctx.compact ? "max-w-[min(100%,260px)]" : "max-w-[min(100%,420px)]"
                    )}
                  >
                    <video
                      src={mediaUrl}
                      controls
                      playsInline
                      preload="metadata"
                      className={cn(
                        "block h-auto w-auto max-w-full bg-black object-contain",
                        ctx.compact ? "max-h-48" : "max-h-80"
                      )}
                    />
                    <div className="flex items-center justify-between gap-2 border-t border-border/70 px-2.5 py-1.5 text-[11px] text-muted-foreground">
                      <span className="inline-flex min-w-0 items-center gap-1.5 truncate">
                        <Film className="h-3 w-3 shrink-0 text-primary" />
                        <span className="truncate text-foreground/90">{att.name || att.filename}</span>
                        {typeof att.size_kb === "number" && att.size_kb > 0 && (
                          <span className="shrink-0 font-mono text-[10px]">
                            {att.size_kb >= 1024
                              ? `${(att.size_kb / 1024).toFixed(1)} MB`
                              : `${Math.round(att.size_kb)} KB`}
                          </span>
                        )}
                      </span>
                      <div className="flex shrink-0 items-center gap-1">
                        {ctx.onPinSnapshotEcho && typeof att.snapshot_echo_index === "number" && (
                          <button
                            type="button"
                            disabled={isBusy}
                            aria-label="保存到会话"
                            title="将此视频保存到当前会话"
                            onClick={(e) => {
                              e.stopPropagation();
                              const mediaIdx = att.snapshot_echo_index;
                              if (typeof mediaIdx === "number") {
                                void ctx.onPinSnapshotEcho?.(mediaIdx);
                              }
                            }}
                            className="inline-flex h-5 w-5 items-center justify-center rounded bg-secondary text-foreground transition-colors hover:bg-primary hover:text-primary-foreground"
                          >
                            <BookmarkPlus className="h-2.5 w-2.5" />
                          </button>
                        )}
                        <a
                          href={mediaUrl}
                          target="_blank"
                          rel="noreferrer"
                          className="inline-flex shrink-0 items-center gap-1 rounded px-1.5 py-0.5 text-[10.5px] text-foreground/85 hover:bg-accent"
                          title="在新标签页打开视频"
                        >
                          <ExternalLink className="h-3 w-3" />
                          打开
                        </a>
                      </div>
                    </div>
                  </div>
                );
              }
              const copyTarget = buildAttachmentCopyTarget(att);
              const cleanKey = `echo_clean_${idx}`;
              const fullKey = `echo_full_${idx}`;
              const isCleanCopied = copiedKey === cleanKey;
              const isFullCopied = copiedKey === fullKey;
              const dimKey = `${att.filename}_${idx}`;
              const imgW = (att.width && att.width > 0 ? att.width : loadedDims[dimKey]?.w) || 0;
              const imgH = (att.height && att.height > 0 ? att.height : loadedDims[dimKey]?.h) || 0;
              const maxSingleW = ctx.compact ? 240 : 380;
              const maxSingleH = ctx.compact ? 224 : 320;
              const singleCardWidth =
                attachments.length === 1 && imgW > 0 && imgH > 0
                  ? Math.max(
                      180,
                      Math.round(imgW * Math.min(maxSingleW / imgW, maxSingleH / imgH, 1)) + 2
                    )
                  : undefined;
              return (
                <div
                  key={`echo_img_${att.filename}_${idx}`}
                  style={singleCardWidth ? { width: `${singleCardWidth}px` } : undefined}
                  className={cn(
                    "group relative overflow-hidden rounded-lg border border-border bg-background",
                    attachments.length === 1 &&
                      (ctx.compact
                        ? "w-fit min-w-[min(100%,180px)] max-w-[min(100%,240px)]"
                        : "w-fit min-w-[min(100%,180px)] max-w-[min(100%,380px)]")
                  )}
                >
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      const previewIdx = Math.max(
                        0,
                        echoImageEntries.findIndex((entry) => entry.origIdx === idx)
                      );
                      openImagePreview({ items: echoPreviewItems, initialIndex: previewIdx });
                    }}
                    title="点击预览大图（预览窗内可缩放、拖拽，Ctrl+C 复制）"
                    className={cn(
                      "relative flex w-full cursor-zoom-in items-center justify-center overflow-hidden bg-black/25 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring",
                      attachments.length === 1
                        ? ""
                        : ctx.compact
                        ? "h-32"
                        : "h-44"
                    )}
                  >
                    <img
                      src={mediaUrl}
                      alt={att.name || "echo output"}
                      onLoad={(e) => {
                        if (att.width && att.height) return;
                        const nw = e.currentTarget.naturalWidth;
                        const nh = e.currentTarget.naturalHeight;
                        if (nw > 0 && nh > 0) {
                          setLoadedDims((prev) =>
                            prev[dimKey]?.w === nw && prev[dimKey]?.h === nh
                              ? prev
                              : { ...prev, [dimKey]: { w: nw, h: nh } }
                          );
                        }
                      }}
                      className={cn(
                        "transition-transform duration-150 group-hover:scale-[1.01]",
                        attachments.length === 1
                          ? ctx.compact
                            ? "block h-auto w-auto max-h-56 max-w-full object-contain"
                            : "block h-auto w-auto max-h-80 max-w-full object-contain"
                          : "h-full w-full object-cover"
                      )}
                    />
                    <span className="pointer-events-none absolute right-2 top-2 inline-flex items-center gap-1 rounded-md bg-black/70 px-1.5 py-0.5 text-[10px] font-medium text-white opacity-0 shadow-sm transition-opacity group-hover:opacity-100">
                      <ZoomIn className="h-2.5 w-2.5" />
                      预览
                    </span>
                  </button>
                  <div className="flex items-center justify-between gap-1 border-t border-border/70 bg-card/90 px-2 py-1 text-[10.5px]">
                    <span className="min-w-0 truncate text-muted-foreground" title={att.name || att.filename}>
                      {imgW > 0 && imgH > 0 ? `${imgW}×${imgH}` : att.name || att.filename}
                    </span>
                    <div className="flex shrink-0 items-center gap-0.5">
                      {copyTarget && (
                        <>
                          <button
                            type="button"
                            disabled={Boolean(copyBusyKey)}
                            aria-label="复制图片"
                            title="复制图片（不含多余生成信息，含 XCN 插件标识）"
                            onClick={(e) => {
                              e.stopPropagation();
                              void handleCopyAttachmentImage(att, cleanKey, false);
                            }}
                            className={cn(
                              "inline-flex h-5 w-5 items-center justify-center rounded transition-colors",
                              isCleanCopied
                                ? "bg-success/20 text-success"
                                : "bg-secondary text-foreground hover:bg-primary hover:text-primary-foreground"
                            )}
                          >
                            {copyBusyKey === cleanKey ? (
                              <Loader2 className="h-2.5 w-2.5 motion-safe:animate-spin" />
                            ) : isCleanCopied ? (
                              <Check className="h-2.5 w-2.5" />
                            ) : (
                              <Copy className="h-2.5 w-2.5" />
                            )}
                          </button>
                          <button
                            type="button"
                            disabled={Boolean(copyBusyKey)}
                            aria-label="复制并携带生成信息"
                            title="复制并携带生成信息（含 ComfyUI 元数据与 XCN 插件标识）"
                            onClick={(e) => {
                              e.stopPropagation();
                              void handleCopyAttachmentImage(att, fullKey, true);
                            }}
                            className={cn(
                              "inline-flex h-5 w-5 items-center justify-center rounded transition-colors",
                              isFullCopied
                                ? "bg-success/20 text-success"
                                : "bg-secondary text-foreground hover:bg-primary hover:text-primary-foreground"
                            )}
                          >
                            {copyBusyKey === fullKey ? (
                              <Loader2 className="h-2.5 w-2.5 motion-safe:animate-spin" />
                            ) : isFullCopied ? (
                              <Check className="h-2.5 w-2.5" />
                            ) : (
                              <FileCode2 className="h-2.5 w-2.5" />
                            )}
                          </button>
                        </>
                      )}
                      {ctx.onPinSnapshotEcho && typeof att.snapshot_echo_index === "number" && (
                        <button
                          type="button"
                          disabled={isBusy}
                          aria-label="保存到会话"
                          title="将此结果保存到当前会话"
                          onClick={(e) => {
                            e.stopPropagation();
                            const mediaIdx = att.snapshot_echo_index;
                            if (typeof mediaIdx === "number") {
                              void ctx.onPinSnapshotEcho?.(mediaIdx);
                            }
                          }}
                          className="inline-flex h-5 w-5 items-center justify-center rounded bg-secondary text-foreground transition-colors hover:bg-primary hover:text-primary-foreground"
                        >
                          <BookmarkPlus className="h-2.5 w-2.5" />
                        </button>
                      )}
                      <a
                        href={mediaUrl}
                        target="_blank"
                        rel="noreferrer"
                        aria-label="新标签页打开"
                        title="新标签页打开原图"
                        className="inline-flex h-5 w-5 items-center justify-center rounded bg-secondary text-foreground transition-colors hover:bg-accent"
                      >
                        <ExternalLink className="h-2.5 w-2.5" />
                      </a>
                      {!ctx.readOnly && ctx.onReuseImage && isLocalAttachment && !att.missing && (
                        <button
                          type="button"
                          aria-label="带入下方输入附件区"
                          title="带入下方输入附件区（继续识图/改图）"
                          onClick={(e) => {
                            e.stopPropagation();
                            ctx.onReuseImage?.(att);
                          }}
                          className="inline-flex h-5 w-5 items-center justify-center rounded bg-secondary text-foreground transition-colors hover:bg-primary hover:text-primary-foreground"
                        >
                          <CornerUpLeft className="h-2.5 w-2.5" />
                        </button>
                      )}
                      {!ctx.readOnly && ctx.onExportImageOutput && isLocalAttachment && !att.missing && (
                        <button
                          type="button"
                          aria-label="导出为图片输出端口"
                          title="导出为图片输出端口"
                          onClick={(e) => {
                            e.stopPropagation();
                            void ctx.onExportImageOutput?.(att, { turnSeq: msg.seq, role: "response" });
                          }}
                          className="inline-flex h-5 w-5 items-center justify-center rounded bg-secondary text-foreground transition-colors hover:bg-primary hover:text-primary-foreground"
                        >
                          <ImagePlus className="h-3 w-3" />
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
          );
        })()}

        {attachments.length > 0 && !isEcho && (() => {
          const respPreviewItems: ImagePreviewItem[] = attachments.map((a) => ({
            url: a.url || `/xcn_every_prompt/attachments/${encodeURIComponent(a.filename)}`,
            title: a.name || a.filename,
            width: a.width,
            height: a.height,
            copyTarget: buildAttachmentCopyTarget(a),
          }));
          return (
          <div className="mb-1.5 flex flex-wrap gap-1.5">
            {attachments.map((att, idx) => {
              return (
                <div
                  key={`resp_${att.filename}_${idx}`}
                  className="group relative h-16 w-16 overflow-hidden rounded-md border border-border bg-background"
                >
                  <button
                    type="button"
                    title="点击预览大图（预览窗内可缩放、拖拽，Ctrl+C 复制）"
                    onClick={(e) => {
                      e.stopPropagation();
                      openImagePreview({ items: respPreviewItems, initialIndex: idx });
                    }}
                    className="block h-full w-full cursor-zoom-in"
                  >
                    <img
                      src={att.url || `/xcn_every_prompt/attachments/${encodeURIComponent(att.filename)}`}
                      alt={att.name || "output"}
                      className="h-full w-full object-cover"
                    />
                  </button>
                  {!ctx.readOnly && (
                  <div className="absolute inset-x-0.5 bottom-0.5 flex items-center justify-between gap-0.5">
                    {ctx.onExportImageOutput && !att.missing && (
                      <button
                        type="button"
                        title="导出为图片端口"
                        onClick={(e) => {
                          e.stopPropagation();
                          void ctx.onExportImageOutput?.(att, { turnSeq: msg.seq, role: "response" });
                        }}
                        className="flex h-5 w-5 items-center justify-center rounded bg-black/75 text-foreground opacity-90 transition-colors hover:bg-primary hover:text-primary-foreground"
                      >
                        <ImagePlus className="h-3 w-3" />
                      </button>
                    )}
                    {ctx.onReuseImage && (
                      <button
                        type="button"
                        title="将此产出图带入下方输入附件区"
                        onClick={(e) => {
                          e.stopPropagation();
                          ctx.onReuseImage?.(att);
                        }}
                        className="ml-auto flex h-5 w-5 items-center justify-center rounded bg-black/75 text-foreground opacity-90 transition-colors hover:bg-primary hover:text-primary-foreground"
                      >
                        <CornerUpLeft className="h-3 w-3" />
                      </button>
                    )}
                  </div>
                  )}
                </div>
              );
            })}
          </div>
          );
        })()}

        {/* Collapsible <think> reasoning disclosure (live during thinking & inspectable after completion) */}
        {!isError && reasoningText && (
          <ThinkingDisclosure
            reasoning={reasoningText}
            isStreaming={isStreaming}
            isThinkingStage={isThinkingStage}
          />
        )}

        {/* Error Body OR Inline Edit OR Regular / Streaming Text Body */}
        {isError ? (
          <div className="space-y-2 rounded-md border border-destructive/35 bg-background px-2.5 py-2 text-xs">
            <div className="flex items-start gap-1.5 text-foreground">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-destructive" />
              <div className="min-w-0 flex-1 space-y-0.5">
                <div className="font-mono text-[10.5px] font-semibold text-destructive">
                  {meta.error_code || "执行失败"}
                </div>
                <div className="break-words text-[11px] text-muted-foreground">
                  {meta.error_message || "步骤执行失败"}
                </div>
              </div>
            </div>
            {!ctx.readOnly && (
            <div className="flex items-center justify-end gap-1.5">
              {ctx.onRetryMessage && (
                <Button
                  size="xs"
                  variant="outline"
                  disabled={isBusy}
                  onClick={() => void handleRetry(false)}
                  className="h-6 px-2 text-[10.5px]"
                >
                  <RotateCcw className="h-3 w-3" />
                  重试
                </Button>
              )}
              <Button
                size="xs"
                variant="destructive"
                disabled={isBusy}
                onClick={() => void handleDelete()}
                className="h-6 px-2 text-[10.5px]"
              >
                <Trash2 className="h-3 w-3" />
                删除
              </Button>
            </div>
            )}
          </div>
        ) : isEditing ? (
          <div className="space-y-1.5">
            <Textarea
              value={ctx.editDraft}
              onChange={(e) => ctx.setEditDraft(e.target.value)}
              onKeyDown={(e) => {
                e.stopPropagation();
                if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
                  e.preventDefault();
                  void handleSaveEdit();
                } else if (e.key === "Escape") {
                  e.preventDefault();
                  ctx.setEditingMessageId(null);
                }
              }}
              onWheel={(e) => e.stopPropagation()}
              className="min-h-[84px] text-xs font-mono"
            />
            <div className="flex justify-end gap-1.5">
              <Button
                size="xs"
                variant="outline"
                onClick={() => ctx.setEditingMessageId(null)}
                disabled={isBusy}
              >
                <X className="h-3 w-3" />
                取消
              </Button>
              <Button
                size="xs"
                variant="default"
                onClick={() => void handleSaveEdit()}
                disabled={isBusy}
              >
                <Check className="h-3 w-3" />
                保存
              </Button>
            </div>
          </div>
        ) : isEcho && !hasText ? null : (
          <div
            data-xcn-selectable="true"
            data-message-id={msg.id}
            data-message-seq={msg.seq}
            data-turn-id={msg.id}
            data-turn-seq={msg.seq}
            data-turn-role="response"
            onWheel={(e) => {
              const el = e.currentTarget;
              if (el.scrollHeight > el.clientHeight + 2) e.stopPropagation();
            }}
            className={cn(
              "max-h-[220px] overflow-y-auto whitespace-pre-wrap break-words rounded-md border border-border/60 bg-background px-2.5 py-2 font-mono leading-relaxed text-foreground/95 select-text",
              ctx.compact ? "text-[11px]" : "text-[11.5px]"
            )}
          >
            {isStreaming ? (
              msg.text ? (
                <>
                  {msg.text}
                  <span
                    aria-hidden="true"
                    className="xcn-stream-caret ml-0.5 inline-block h-3.5 w-1.5 align-text-bottom rounded-[1px] bg-primary"
                  />
                </>
              ) : (
                <span className="text-muted-foreground">
                  {formatStreamStageLabel(meta.stream_stage, meta.stream_stage_message)}
                </span>
              )
            ) : (
              msg.text || "(空)"
            )}
          </div>
        )}

        {/* Action Bar (for normal non-error, non-streaming DB agent bubbles in live mode) */}
        {!ctx.readOnly && !isSnapshotEcho && !isError && !isStreaming && (
          <div className="mt-1.5 flex flex-wrap items-center justify-between gap-x-3 gap-y-1.5">
            <div className="flex flex-wrap items-center gap-1">
              {(!isEcho || hasText) && (
                <Button
                  size="xs"
                  variant={isPinned ? "secondary" : "outline"}
                  aria-pressed={isPinned}
                  disabled={isBusy}
                  onClick={() => void handleTogglePin()}
                  title={
                    isPinned
                      ? `从端口「${ctx.targetStringOutputName}」移出`
                      : `加入当前文本端口「${ctx.targetStringOutputName}」`
                  }
                  className="h-6 px-2 text-[10.5px]"
                >
                  <Pin className={cn("h-2.5 w-2.5", isPinned ? "text-primary" : "text-muted-foreground")} />
                  {isPinned ? `已在 ${ctx.targetStringOutputName}` : `拼入 ${ctx.targetStringOutputName}`}
                </Button>
              )}

              {!isEcho && ctx.onCreateOutputFromMessage && (
                <Button
                  size="xs"
                  variant="outline"
                  disabled={isBusy}
                  onClick={() => void ctx.onCreateOutputFromMessage?.(msg)}
                  title="以此消息新建独立文本端口"
                  className="h-6 px-2 text-[10.5px]"
                >
                  <ArrowUpRight className="h-2.5 w-2.5 text-muted-foreground" />
                  新建端口
                </Button>
              )}

              {!fixedInfo.fixed && ctx.onRetryMessage && (
                <Button
                  size="xs"
                  variant="outline"
                  disabled={isBusy}
                  onClick={() => void handleRetry(true)}
                  title="重新运行此步骤（不影响其他步骤）"
                  className="h-6 px-2 text-[10.5px]"
                >
                  <RotateCcw className="h-2.5 w-2.5 text-muted-foreground" />
                  重算
                </Button>
              )}

              {!isEcho && (
                <Button
                  size="xs"
                  variant={msg.starred ? "secondary" : "outline"}
                  aria-pressed={Boolean(msg.starred)}
                  disabled={isBusy}
                  onClick={() => void handleStar()}
                  title="收藏到提示词库"
                  className="h-6 px-2 text-[10.5px]"
                >
                  <Star
                    className={cn(
                      "h-2.5 w-2.5",
                      msg.starred ? "fill-warning text-warning" : "text-muted-foreground"
                    )}
                  />
                  {msg.starred ? "已收藏" : "收藏"}
                </Button>
              )}

              {(!isEcho || hasText) && (
                <Button
                  size="xs"
                  variant="outline"
                  onClick={() => ctx.onQuoteMessage(msg)}
                  title={`在输入框中引用 #${msg.seq}`}
                  className="h-6 px-2 text-[10.5px]"
                >
                  <MessageSquareQuote className="h-2.5 w-2.5 text-muted-foreground" />
                  引用
                </Button>
              )}
            </div>

            <div className="flex items-center gap-0.5">
              {!isEcho && (
                <Button
                  size="xs"
                  variant="ghost"
                  onClick={() => {
                    if (isEditing) {
                      ctx.setEditingMessageId(null);
                    } else {
                      ctx.setEditDraft(msg.text || "");
                      ctx.setEditingMessageId(msg.id);
                    }
                  }}
                  title="编辑此条内容（编辑后将变为不可重算）"
                  className="h-6 w-6 p-0"
                >
                  <Pencil className="h-3 w-3" />
                </Button>
              )}
              {(!isEcho || hasText) && (
                <Button
                  size="xs"
                  variant="ghost"
                  onClick={handleCopy}
                  title="复制内容"
                  className="h-6 w-6 p-0"
                >
                  <Copy className="h-3 w-3" />
                </Button>
              )}
              <Button
                size="xs"
                variant="ghost"
                disabled={isBusy}
                onClick={() => void handleDelete()}
                title="删除此条消息"
                className="h-6 w-6 p-0 text-muted-foreground hover:text-destructive"
              >
                <Trash2 className="h-3 w-3" />
              </Button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

const ChatMessageRow: React.FC<{ message: MessageState }> = ({ message }) => {
  const ctx = React.useContext(TimelineContext);
  if (!ctx) return null;

  const custom = message.metadata?.custom as Partial<XcnMessageMetadata> | undefined;
  const fallbackMsg = custom?.message;
  const msg = (fallbackMsg ? ctx.messagesById.get(Number(fallbackMsg.id)) : undefined) || fallbackMsg;
  if (!msg) return null;

  return (
    <MessagePrimitive.Root>
      {msg.kind === "user" ? <UserMessageCard msg={msg} /> : <AgentMessageCard msg={msg} />}
    </MessagePrimitive.Root>
  );
};

interface FloatingSelectionState {
  text: string;
  left: number;
  top: number;
  messageId?: number;
  messageSeq?: number;
  role?: "request" | "response";
}

/**
 * `assistant-ui` powered chronological `QAAAAAA` timeline with Highlight-to-Capsule selection bar.
 */
export const ChatTimeline: React.FC<ChatTimelineProps> = ({
  messages,
  highlightedMessageId = null,
  dependencyNotices = {},
  referencedMessageIds = new Set<number>(),
  onUpdateMessage,
  onStarMessage,
  onDeleteMessage,
  onRetryMessage,
  onQuoteMessage,
  onReuseImage,
  onExportImageOutput,
  targetStringOutputName = "prompt",
  pinnedMessageIdsInTarget,
  onTogglePinToTarget,
  onCreateOutputFromMessage,
  onAddHighlightSnippet,
  onCopyMessage,
  defaultFallbackPolicy = "fallback_to_cache",
  compact = false,
  readOnly = false,
  emptyHint,
  onPinSnapshotEcho,
  className,
  portalContainer,
}) => {
  const [editingMessageId, setEditingMessageId] = React.useState<number | null>(null);
  const [editDraft, setEditDraft] = React.useState("");
  const [busyMessageId, setBusyMessageId] = React.useState<number | null>(null);
  const [rawViewMessageIds, setRawViewMessageIds] = React.useState<Set<number>>(() => new Set());
  const [selectionBar, setSelectionBar] = React.useState<FloatingSelectionState | null>(null);
  const viewportRef = React.useRef<HTMLDivElement | null>(null);
  const selectionBarRef = React.useRef<HTMLDivElement | null>(null);

  const onToggleRawView = React.useCallback((messageId: number, showRaw: boolean) => {
    setRawViewMessageIds((prev) => {
      const next = new Set(prev);
      if (showRaw) next.add(messageId);
      else next.delete(messageId);
      return next;
    });
  }, []);

  const messagesById = React.useMemo(
    () => new Map(messages.map((m) => [Number(m.id), m])),
    [messages]
  );

  React.useEffect(() => {
    if (!highlightedMessageId || !viewportRef.current) return;
    const el = viewportRef.current.querySelector(`[data-message-id="${highlightedMessageId}"]`);
    if (el instanceof HTMLElement) {
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, [highlightedMessageId]);

  const inspectSelection = React.useCallback(() => {
    if (readOnly || !onAddHighlightSnippet || !viewportRef.current) {
      setSelectionBar(null);
      return;
    }
    const activeEl = document.activeElement;
    if (activeEl && (activeEl.tagName === "TEXTAREA" || activeEl.tagName === "INPUT")) {
      setSelectionBar(null);
      return;
    }
    const sel = window.getSelection();
    if (!sel || sel.isCollapsed || sel.rangeCount === 0) {
      setSelectionBar(null);
      return;
    }
    const selectedText = sel.toString().trim();
    if (!selectedText) {
      setSelectionBar(null);
      return;
    }
    const range = sel.getRangeAt(0);
    const commonEl =
      range.commonAncestorContainer.nodeType === Node.ELEMENT_NODE
        ? (range.commonAncestorContainer as HTMLElement)
        : range.commonAncestorContainer.parentElement;
    const bubbleEl = commonEl?.closest?.("[data-xcn-selectable='true']") as HTMLElement | null;
    if (!bubbleEl || !viewportRef.current.contains(bubbleEl)) {
      setSelectionBar(null);
      return;
    }
    const rect = range.getBoundingClientRect();
    if (rect.width < 2 && rect.height < 2) {
      setSelectionBar(null);
      return;
    }
    const msgIdRaw = Number(bubbleEl.dataset.messageId ?? bubbleEl.dataset.turnId);
    const msgSeqRaw = Number(bubbleEl.dataset.messageSeq ?? bubbleEl.dataset.turnSeq);
    const roleRaw = bubbleEl.dataset.turnRole;

    const hostRect = portalContainer ? portalContainer.getBoundingClientRect() : null;
    const useHostCoords = Boolean(
      hostRect &&
        (portalContainer?.tagName === "DIALOG" ||
          Math.abs(hostRect.left) > 0.5 ||
          Math.abs(hostRect.top) > 0.5)
    );
    const originLeft = useHostCoords && hostRect ? hostRect.left : 0;
    const originTop = useHostCoords && hostRect ? hostRect.top : 0;
    const boundW = useHostCoords && hostRect ? hostRect.width : window.innerWidth;
    const boundH = useHostCoords && hostRect ? hostRect.height : window.innerHeight;
    const relLeft = rect.left - originLeft;
    const relTop = rect.top - originTop;
    const relBottom = rect.bottom - originTop;
    const left = Math.min(Math.max(relLeft + rect.width / 2, 130), Math.max(130, boundW - 130));
    const top = relTop > 52 ? relTop - 40 : Math.min(relBottom + 8, Math.max(12, boundH - 44));
    setSelectionBar({
      text: selectedText,
      left,
      top,
      messageId: Number.isFinite(msgIdRaw) ? msgIdRaw : undefined,
      messageSeq: Number.isFinite(msgSeqRaw) ? msgSeqRaw : undefined,
      role: roleRaw === "request" || roleRaw === "response" ? roleRaw : undefined,
    });
  }, [readOnly, onAddHighlightSnippet, portalContainer]);

  const scheduleInspectSelection = React.useCallback(() => {
    window.requestAnimationFrame(() => inspectSelection());
  }, [inspectSelection]);

  React.useEffect(() => {
    if (!selectionBar) return;
    const onPointerDown = (e: PointerEvent) => {
      if (selectionBarRef.current?.contains(e.target as Node)) return;
      setSelectionBar(null);
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setSelectionBar(null);
    };
    document.addEventListener("pointerdown", onPointerDown, true);
    document.addEventListener("keydown", onKeyDown, true);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown, true);
      document.removeEventListener("keydown", onKeyDown, true);
    };
  }, [selectionBar]);

  const ctxValue = React.useMemo<TimelineContextValue>(
    () => ({
      allMessages: messages,
      messagesById,
      highlightedMessageId,
      dependencyNotices,
      referencedMessageIds,
      editingMessageId,
      setEditingMessageId,
      editDraft,
      setEditDraft,
      busyMessageId,
      setBusyMessageId,
      rawViewMessageIds,
      onToggleRawView,
      onUpdateMessage,
      onStarMessage,
      onDeleteMessage,
      onRetryMessage,
      onQuoteMessage,
      onReuseImage,
      onExportImageOutput,
      onPinSnapshotEcho,
      targetStringOutputName,
      pinnedMessageIdsInTarget,
      onTogglePinToTarget,
      onCreateOutputFromMessage,
      onCopyMessage,
      defaultFallbackPolicy,
      compact,
      readOnly,
      portalContainer,
    }),
    [
      messages,
      messagesById,
      highlightedMessageId,
      dependencyNotices,
      referencedMessageIds,
      editingMessageId,
      editDraft,
      busyMessageId,
      rawViewMessageIds,
      onToggleRawView,
      onUpdateMessage,
      onStarMessage,
      onDeleteMessage,
      onRetryMessage,
      onQuoteMessage,
      onReuseImage,
      onExportImageOutput,
      onPinSnapshotEcho,
      targetStringOutputName,
      pinnedMessageIdsInTarget,
      onTogglePinToTarget,
      onCreateOutputFromMessage,
      onCopyMessage,
      defaultFallbackPolicy,
      compact,
      readOnly,
      portalContainer,
    ]
  );

  const renderMessage = React.useCallback(
    ({ message }: { message: MessageState }) => <ChatMessageRow message={message} />,
    []
  );

  const handleTriggerHighlight = (createNewPort: boolean) => {
    if (!selectionBar || !onAddHighlightSnippet) return;
    const payload: HighlightSnippetPayload = {
      text: selectionBar.text,
      messageId: selectionBar.messageId,
      turnId: selectionBar.messageId,
      messageSeq: selectionBar.messageSeq,
      turnSeq: selectionBar.messageSeq,
      role: selectionBar.role,
      createNewPort,
    };
    setSelectionBar(null);
    window.getSelection()?.removeAllRanges();
    void onAddHighlightSnippet(payload);
  };

  return (
    <TimelineContext.Provider value={ctxValue}>
      <ThreadPrimitive.Root
        className={cn(
          "xcn-scope flex min-h-0 flex-1 flex-col overflow-hidden rounded-xl border border-border bg-background",
          className
        )}
      >
        <ThreadPrimitive.Viewport
          ref={viewportRef}
          autoScroll
          onMouseUp={scheduleInspectSelection}
          onKeyUp={scheduleInspectSelection}
          onScroll={() => {
            if (selectionBar) setSelectionBar(null);
          }}
          onWheel={(e) => {
            const el = e.currentTarget;
            if (el.scrollHeight > el.clientHeight + 2) {
              e.stopPropagation();
            }
          }}
          className="flex-1 overflow-y-auto p-2 space-y-2"
        >
          {messages.length === 0 ? (
            readOnly ? (
              <div className="flex h-full min-h-[110px] flex-col items-center justify-center gap-1 rounded-lg border border-dashed border-border bg-card/40 p-4 text-center text-xs text-muted-foreground">
                <div>{emptyHint || "该快照暂无可展示的对话消息"}</div>
              </div>
            ) : (
            <div className="flex h-full min-h-[110px] flex-col items-center justify-center gap-1.5 rounded-lg border border-dashed border-border bg-card/40 p-4 text-center text-xs text-muted-foreground">
              <div className="font-medium text-foreground">多角色协作会话</div>
              <div className="max-w-md text-[11px] leading-relaxed">
                在下方输入提示词，输入 <span className="font-mono text-foreground">/</span> 插入动态变量或引用已有内容，输入{" "}
                <span className="font-mono text-foreground">@</span> 点名处理角色参与本轮回复，按 Ctrl+Enter 发送。
              </div>
            </div>
            )
          ) : (
            <ThreadPrimitive.Messages>{renderMessage}</ThreadPrimitive.Messages>
          )}
        </ThreadPrimitive.Viewport>
      </ThreadPrimitive.Root>

      {/* Highlight-to-Capsule Floating Action Bar (划词创建胶囊) */}
      {selectionBar &&
        typeof document !== "undefined" &&
        createPortal(
          <div
            ref={selectionBarRef}
            role="toolbar"
            aria-label="划词创建胶囊"
            style={{
              left: `${selectionBar.left}px`,
              top: `${selectionBar.top}px`,
              transform: "translateX(-50%)",
            }}
            onMouseDown={(e) => {
              e.preventDefault();
              e.stopPropagation();
            }}
            onPointerDown={(e) => e.stopPropagation()}
            className="xcn-scope pointer-events-auto fixed z-[2147483150] flex items-center gap-1 rounded-lg border border-border bg-popover px-1.5 py-1 shadow-[0_6px_24px_rgba(0,0,0,0.45)]"
          >
            <button
              type="button"
              onClick={() => handleTriggerHighlight(false)}
              title={`将选中文本加入端口「${targetStringOutputName}」（自动锁定原消息）`}
              className="inline-flex h-6 items-center gap-1 rounded-md bg-primary px-2 text-[11px] font-medium text-primary-foreground transition-colors duration-150 hover:bg-[var(--primary-hover)]"
            >
              <Scissors className="h-3 w-3" />
              拼入 {targetStringOutputName}
            </button>
            <button
              type="button"
              onClick={() => handleTriggerHighlight(true)}
              title="以选中文本新建独立文本端口（自动锁定原消息）"
              className="inline-flex h-6 items-center gap-1 rounded-md border border-input bg-transparent px-2 text-[11px] font-medium text-foreground transition-colors duration-150 hover:bg-accent"
            >
              <ArrowUpRight className="h-3 w-3 text-muted-foreground" />
              新建端口
            </button>
            <button
              type="button"
              onClick={() => {
                navigator.clipboard?.writeText(selectionBar.text);
                setSelectionBar(null);
                window.getSelection()?.removeAllRanges();
                showToast("已复制选中文本");
              }}
              title="复制选中文本"
              className="inline-flex h-6 w-6 items-center justify-center rounded-md text-muted-foreground hover:bg-accent hover:text-foreground"
            >
              <Copy className="h-3 w-3" />
            </button>
          </div>,
          portalContainer || document.body
        )}
    </TimelineContext.Provider>
  );
};
