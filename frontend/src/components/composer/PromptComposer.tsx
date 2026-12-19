import * as React from "react";
import { ComposerPrimitive } from "@assistant-ui/react";
import {
  ArrowRight,
  BookOpen,
  History,
  Image as ImageIcon,
  ImagePlus,
  Info,
  Loader2,
  Lock,
  MessageSquare,
  MessagesSquare,
  Paperclip,
  Pin,
  Plug,
  Plus,
  Send,
  Slash,
  Sparkles,
  Square,
  Tag,
  X,
} from "lucide-react";
import type {
  AttachmentMeta,
  ChatMessage,
  SkillItem,
  XcnConfig,
} from "@/lib/api";
import { showToast } from "@/lib/api";
import { openImagePreview } from "@/components/ui/ImagePreviewModal";
import { buildAttachmentCopyTarget } from "@/lib/image-copy";
import { detectJinjaContext } from "@/lib/jinja-tokens";
import { resolveProcessorMeta, type CatalogSources, type ProcessorItem } from "@/lib/processor-catalog";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { cn } from "@/lib/utils";
import {
  CommandPickerPopover,
  type CommandPickerHandle,
  type CommandPickerMode,
  type CommandPickerSelection,
  type SyntaxPickerKind,
} from "./CommandPickerPopover";
import { ModelPickerPopover } from "./ModelPickerPopover";

export type StudioTabId =
  | "compose"
  | "runtime"
  | "assets"
  | "library"
  | "wildcards"
  | "tags"
  | "random"
  | "history"
  | "extensions"
  | "rules"
  | "skills"
  | "fn"
  | "roles"
  | "models";

export interface PromptComposerProps extends CatalogSources {
  prompt: string;
  onPromptChange: (nextPrompt: string) => void;
  engine: string;
  onEngineChange: (nextEngine: string, item: ProcessorItem) => void;
  secondaryEngines: string[];
  onSecondaryEnginesChange: (next: string[]) => void;
  primaryDismissed?: boolean;
  onPrimaryDismissedChange?: (dismissed: boolean) => void;
  attachments: AttachmentMeta[];
  onAttachmentsChange: (next: AttachmentMeta[]) => void;
  onUploadFiles: (files: FileList | File[]) => Promise<void> | void;
  sessionImages?: AttachmentMeta[];
  wiredImageName?: string | null;
  onPullWiredImage?: () => Promise<void> | void;
  useContext: boolean;
  onUseContextChange: (next: boolean) => void;
  contextMessageIds: number[];
  onContextMessageIdsChange: (next: number[]) => void;
  messages?: ChatMessage[];
  skills?: SkillItem[];
  autocompleteSettings?: Partial<XcnConfig["autocomplete"]>;
  isRunning?: boolean;
  onSend: (overrideText?: string) => Promise<void> | void;
  onStop?: () => void;
  onSendToAssembly?: (text: string) => Promise<boolean | void> | boolean | void;
  activeOutputName?: string;
  onSlashAction?: (command: string) => Promise<void> | void;
  onOpenStudioTab?: (tab: StudioTabId) => void;
  tagCount?: number;
  portalContainer?: HTMLElement | null;
  compact?: boolean;
  className?: string;
}

interface ActiveTriggerState {
  mode: CommandPickerMode;
  syntaxKind?: SyntaxPickerKind;
  query: string;
  replaceStart: number;
  replaceEnd: number;
}

function extractClauseToken(value: string, caret: number): { token: string; start: number; end: number } {
  const before = value.slice(0, caret);
  let start = 0;
  for (let i = before.length - 1; i >= 0; i -= 1) {
    const ch = before[i];
    if (ch === "," || ch === "，" || ch === "\n" || ch === "(" || ch === "[" || ch === "}") {
      start = i + 1;
      break;
    }
  }
  while (start < before.length && /\s/.test(before[start])) start += 1;
  return { token: before.slice(start), start, end: caret };
}

function extractWhitespaceToken(value: string, caret: number): { token: string; start: number; end: number } {
  const before = value.slice(0, caret);
  let start = 0;
  for (let i = before.length - 1; i >= 0; i -= 1) {
    const ch = before[i];
    if (/\s/.test(ch) || ch === "," || ch === "，" || ch === "(" || ch === "[" || ch === "}") {
      start = i + 1;
      break;
    }
  }
  return { token: before.slice(start), start, end: caret };
}

function analyzeTriggerAtCaret(value: string, caret: number): ActiveTriggerState | null {
  const before = value.slice(0, caret);
  const after = value.slice(caret);

  // 1. Inside `{{ ...` Jinja2 context
  const jinjaCtx = detectJinjaContext(before, after);
  if (jinjaCtx) {
    return {
      mode: "syntax",
      syntaxKind: jinjaCtx.mode,
      query: jinjaCtx.query,
      replaceStart: jinjaCtx.replaceStart,
      replaceEnd: jinjaCtx.replaceEnd,
    };
  }

  // 2. Clause-level token (`/`, `@`, `__`)
  const clause = extractClauseToken(value, caret);
  const ws = extractWhitespaceToken(value, caret);

  if (clause.token.startsWith("/")) {
    return {
      mode: "slash",
      query: clause.token,
      replaceStart: clause.start,
      replaceEnd: clause.end,
    };
  }
  if (ws.token.startsWith("/")) {
    return {
      mode: "slash",
      query: ws.token,
      replaceStart: ws.start,
      replaceEnd: ws.end,
    };
  }

  if (clause.token.startsWith("@")) {
    return {
      mode: "at",
      query: clause.token,
      replaceStart: clause.start,
      replaceEnd: clause.end,
    };
  }
  if (ws.token.startsWith("@")) {
    return {
      mode: "at",
      query: ws.token,
      replaceStart: ws.start,
      replaceEnd: ws.end,
    };
  }

  if (clause.token.startsWith("__")) {
    return {
      mode: "syntax",
      syntaxKind: "wildcard_legacy",
      query: clause.token.slice(2),
      replaceStart: clause.start,
      replaceEnd: clause.end,
    };
  }
  if (ws.token.startsWith("__")) {
    return {
      mode: "syntax",
      syntaxKind: "wildcard_legacy",
      query: ws.token.slice(2),
      replaceStart: ws.start,
      replaceEnd: ws.end,
    };
  }

  // 3. Regular Danbooru EN (>=2 chars) or ZH (>=1 char) tag completion
  const plainToken = clause.token.trim();
  if (!plainToken || plainToken.includes("{{") || plainToken.includes("}}")) {
    return null;
  }
  const hasNonAscii = /[^\x00-\x7f]/.test(plainToken);
  const minLen = hasNonAscii ? 1 : 2;
  if (plainToken.length >= minLen) {
    return {
      mode: "syntax",
      syntaxKind: "tag_plain",
      query: plainToken,
      replaceStart: clause.start,
      replaceEnd: clause.end,
    };
  }

  return null;
}

const KEYBOARD_INSERT_INPUT_TYPES = new Set([
  "insertText",
  "insertFromComposition",
]);

const KEYBOARD_DELETE_INPUT_TYPES = new Set([
  "deleteContentBackward",
  "deleteContentForward",
  "deleteWordBackward",
  "deleteWordForward",
  "deleteSoftLineBackward",
  "deleteSoftLineForward",
  "deleteHardLineBackward",
  "deleteHardLineForward",
]);

function stripAtTokenCleanly(value: string, start: number, end: number): { nextVal: string; nextCaret: number } {
  const rawBefore = value.slice(0, start);
  const rawAfter = value.slice(end);
  const before = rawBefore.replace(/[ \t]+$/, "");
  const after = rawAfter.replace(/^[ \t]+/, "");
  const needSpace =
    before.length > 0 &&
    after.length > 0 &&
    !/[\r\n]$/.test(before) &&
    !/^[\r\n,，.。!！?？;；:：)\]}>]/.test(after);
  const nextVal = before + (needSpace ? " " : "") + after;
  const nextCaret = before.length + (needSpace ? 1 : 0);
  return { nextVal, nextCaret };
}

export const PromptComposer: React.FC<PromptComposerProps> = ({
  prompt,
  onPromptChange,
  engine,
  onEngineChange,
  secondaryEngines,
  onSecondaryEnginesChange,
  primaryDismissed = false,
  onPrimaryDismissedChange,
  attachments,
  onAttachmentsChange,
  onUploadFiles,
  sessionImages = [],
  wiredImageName = null,
  onPullWiredImage,
  useContext,
  onUseContextChange,
  contextMessageIds,
  onContextMessageIdsChange,
  messages = [],
  skills,
  profiles,
  llmModels,
  taggerModels,
  taggerRoles,
  processors,
  allowUnmanagedLocalModels,
  disabledFnIds,
  autocompleteSettings,
  isRunning = false,
  onSend,
  onStop,
  onSendToAssembly,
  activeOutputName,
  onSlashAction,
  onOpenStudioTab,
  tagCount,
  portalContainer,
  compact = false,
  className,
}) => {
  const [attachOpen, setAttachOpen] = React.useState(false);
  const [showSessionImgList, setShowSessionImgList] = React.useState(false);
  const [isDragOver, setIsDragOver] = React.useState(false);

  const [pickerOpen, setPickerOpen] = React.useState(false);
  const [pickerMode, setPickerMode] = React.useState<CommandPickerMode>("slash_panel");
  const [syntaxKind, setSyntaxKind] = React.useState<SyntaxPickerKind>("jinja_fn");
  const [pickerQuery, setPickerQuery] = React.useState("");
  const [activeRange, setActiveRange] = React.useState<{ start: number; end: number } | null>(null);

  const cardRef = React.useRef<HTMLDivElement | null>(null);
  const textareaRef = React.useRef<HTMLTextAreaElement | null>(null);
  const fileInputRef = React.useRef<HTMLInputElement | null>(null);
  const pickerRef = React.useRef<CommandPickerHandle | null>(null);
  const lastCaretRef = React.useRef<number>(prompt.length);
  const isComposingRef = React.useRef(false);
  const lastTypingKeyAtRef = React.useRef<number>(0);
  const suppressAutocompleteUntilRef = React.useRef<number>(0);

  const catalogSources = React.useMemo(
    () => ({ profiles, llmModels, taggerModels, taggerRoles, processors, allowUnmanagedLocalModels, disabledFnIds }),
    [profiles, llmModels, taggerModels, taggerRoles, processors, allowUnmanagedLocalModels, disabledFnIds]
  );

  const processor = React.useMemo(
    () => resolveProcessorMeta(engine, catalogSources),
    [engine, catalogSources]
  );

  const secondaryItems = React.useMemo(
    () => secondaryEngines.map((eid) => resolveProcessorMeta(eid, catalogSources)),
    [secondaryEngines, catalogSources]
  );

  const activeItems = React.useMemo(() => {
    const list: ProcessorItem[] = [];
    if (!primaryDismissed || secondaryItems.length === 0) {
      list.push(processor);
    }
    for (const sec of secondaryItems) {
      if (!list.some((it) => it.value === sec.value)) {
        list.push(sec);
      }
    }
    return list;
  }, [primaryDismissed, processor, secondaryItems]);

  // Context lock: if all active dispatched roles are `single_turn` (or primary itself is single_turn with no multi_turn secondary)
  const hasAnyMultiTurn = activeItems.some((it) => it.contextPolicy === "multi_turn");
  const isContextLockedSingleTurn = !hasAnyMultiTurn;
  const savedUserContextRef = React.useRef<boolean>(useContext);
  const wasContextLockedRef = React.useRef<boolean>(isContextLockedSingleTurn);

  React.useEffect(() => {
    if (!isContextLockedSingleTurn && wasContextLockedRef.current) {
      // Restoring user's saved multi-turn preference when switching back from single_turn
      if (useContext !== savedUserContextRef.current) {
        onUseContextChange(savedUserContextRef.current);
      }
    }
    wasContextLockedRef.current = isContextLockedSingleTurn;
  }, [isContextLockedSingleTurn, useContext, onUseContextChange]);

  const effectiveUseContext = isContextLockedSingleTurn ? false : useContext;
  const anySupportsText = activeItems.some((it) => it.supportsText);
  const anySupportsImage = activeItems.some((it) => it.supportsImage);
  const anyNonSpeakOnly = activeItems.some((it) => !it.isSpeakOnly);

  const closePicker = React.useCallback(() => {
    setPickerOpen(false);
    setActiveRange(null);
  }, []);

  const evaluateCaretTrigger = React.useCallback(
    (nextValue: string, caretPos: number) => {
      lastCaretRef.current = caretPos;
      if (isComposingRef.current) return;
      const trig = analyzeTriggerAtCaret(nextValue, caretPos);
      if (!trig) {
        if (pickerMode !== "slash_panel" && pickerMode !== "at_panel") {
          setPickerOpen(false);
          setActiveRange(null);
        }
        return;
      }
      setPickerMode(trig.mode);
      if (trig.syntaxKind) setSyntaxKind(trig.syntaxKind);
      setPickerQuery(trig.query);
      setActiveRange({ start: trig.replaceStart, end: trig.replaceEnd });
      setPickerOpen(true);
    },
    [pickerMode]
  );

  const handleOpenPanel = React.useCallback(
    (targetMode: "slash_panel" | "at_panel") => {
      const el = textareaRef.current;
      if (el) {
        lastCaretRef.current = el.selectionStart ?? prompt.length;
      } else {
        lastCaretRef.current = prompt.length;
      }
      setActiveRange(null);
      setPickerQuery("");
      if (pickerOpen && pickerMode === targetMode) {
        setPickerOpen(false);
      } else {
        setPickerMode(targetMode);
        setPickerOpen(true);
      }
    },
    [prompt.length, pickerOpen, pickerMode]
  );

  const insertAtRange = React.useCallback(
    (textToInsert: string, start: number, end: number, isPlainTag = false) => {
      const before = prompt.slice(0, start);
      const after = prompt.slice(end);
      const cleanedAfter = isPlainTag && after.startsWith(",") ? after.slice(1).trimStart() : after;
      const needLeadingSpace =
        before.length > 0 && !/[\s,([]$/.test(before) && !textToInsert.startsWith(" ");
      const actualInsert = needLeadingSpace && start === end ? ` ${textToInsert}` : textToInsert;
      const nextVal = before + actualInsert + cleanedAfter;
      const nextCaret = before.length + actualInsert.length;

      onPromptChange(nextVal);
      lastCaretRef.current = nextCaret;
      closePicker();

      requestAnimationFrame(() => {
        const el = textareaRef.current;
        if (el) {
          el.focus();
          el.setSelectionRange(nextCaret, nextCaret);
        }
      });
    },
    [prompt, onPromptChange, closePicker]
  );

  const addSecondaryRole = React.useCallback(
    (roleValue: string, roleItem?: ProcessorItem) => {
      if (!primaryDismissed && roleValue === processor.value) {
        showToast(`「${roleItem?.label || roleValue}」已是当前主选角色`);
        return;
      }
      if (secondaryEngines.includes(roleValue)) {
        return;
      }
      onSecondaryEnginesChange([...secondaryEngines, roleValue]);
    },
    [primaryDismissed, processor.value, secondaryEngines, onSecondaryEnginesChange]
  );

  const handleRemoveSecondaryRole = React.useCallback(
    (roleValue: string) => {
      const next = secondaryEngines.filter((v) => v !== roleValue);
      onSecondaryEnginesChange(next);
      if (next.length === 0 && primaryDismissed) {
        onPrimaryDismissedChange?.(false);
      }
    },
    [secondaryEngines, onSecondaryEnginesChange, primaryDismissed, onPrimaryDismissedChange]
  );

  const handlePickerSelect = React.useCallback(
    (selection: CommandPickerSelection) => {
      if (selection.kind === "role" && selection.roleValue) {
        // Strip `@query` at `activeRange` cleanly if triggered by `@` in textarea
        if (pickerMode === "at" && activeRange) {
          const { nextVal, nextCaret } = stripAtTokenCleanly(
            prompt,
            activeRange.start,
            activeRange.end
          );
          onPromptChange(nextVal);
          lastCaretRef.current = nextCaret;
          requestAnimationFrame(() => {
            const el = textareaRef.current;
            if (el) {
              el.focus();
              el.setSelectionRange(nextCaret, nextCaret);
            }
          });
        }
        addSecondaryRole(selection.roleValue, selection.roleItem);
        closePicker();
        return;
      }

      if (selection.kind === "action" && selection.action) {
        if (activeRange) {
          const before = prompt.slice(0, activeRange.start);
          const after = prompt.slice(activeRange.end);
          onPromptChange((before + after).replace(/^\s+/, ""));
        }
        closePicker();
        void onSlashAction?.(selection.action);
        return;
      }

      if (selection.kind === "insert" && selection.insertText !== undefined) {
        const isPanel = pickerMode === "slash_panel" || pickerMode === "at_panel";
        if (activeRange && !isPanel) {
          insertAtRange(
            selection.insertText,
            activeRange.start,
            activeRange.end,
            Boolean(selection.isPlainTag)
          );
        } else {
          const el = textareaRef.current;
          const start = el ? (el.selectionStart ?? lastCaretRef.current) : lastCaretRef.current;
          const end = el ? (el.selectionEnd ?? start) : start;
          insertAtRange(selection.insertText, start, end, Boolean(selection.isPlainTag));
        }
      }
    },
    [
      activeRange,
      pickerMode,
      prompt,
      onPromptChange,
      closePicker,
      onSlashAction,
      insertAtRange,
      addSecondaryRole,
    ]
  );

  const handlePaste = async (e: React.ClipboardEvent) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    const files: File[] = [];
    for (const item of Array.from(items)) {
      if (item.type && item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) files.push(file);
      }
    }
    if (files.length > 0) {
      e.preventDefault();
      e.stopPropagation();
      await onUploadFiles(files);
    }
  };

  const handleDrop = async (e: React.DragEvent) => {
    if (e.dataTransfer?.files?.length) {
      e.preventDefault();
      e.stopPropagation();
      setIsDragOver(false);
      await onUploadFiles(e.dataTransfer.files);
    }
  };

  const addExistingSessionImage = (att: AttachmentMeta) => {
    if (!attachments.some((a) => a.filename === att.filename)) {
      onAttachmentsChange([
        ...attachments,
        { filename: att.filename, name: att.name || att.filename, url: att.url },
      ]);
    }
    setAttachOpen(false);
    setShowSessionImgList(false);
  };

  const handleInputKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    e.stopPropagation();
    if (pickerOpen) {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        pickerRef.current?.moveSelection(1);
        return;
      }
      if (e.key === "ArrowUp") {
        e.preventDefault();
        pickerRef.current?.moveSelection(-1);
        return;
      }
      if ((e.key === "Tab" || e.key === "Enter") && !e.ctrlKey && !e.metaKey) {
        if (pickerRef.current?.hasItems()) {
          e.preventDefault();
          pickerRef.current.acceptSelection();
          return;
        }
      }
      if (e.key === "Escape") {
        e.preventDefault();
        closePicker();
        return;
      }
    }

    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      let overrideText: string | undefined;
      if (pickerOpen && pickerMode === "at" && activeRange) {
        const { nextVal } = stripAtTokenCleanly(prompt, activeRange.start, activeRange.end);
        overrideText = nextVal;
        onPromptChange(nextVal);
      }
      closePicker();
      if (!isRunning) {
        void onSend(overrideText);
      }
      return;
    }

    const isCtrlOrMetaOnly = (e.ctrlKey || e.metaKey) && !e.altKey;
    const isShiftInsert = e.shiftKey && e.key === "Insert";
    const isTypingKey =
      !isCtrlOrMetaOnly &&
      !isShiftInsert &&
      (e.key.length === 1 || e.key === "Process" || e.key === "Unidentified" || e.key === "Dead");
    if (isTypingKey) {
      suppressAutocompleteUntilRef.current = 0;
      lastTypingKeyAtRef.current = performance.now();
    } else if (
      isShiftInsert ||
      (isCtrlOrMetaOnly && ["v", "x", "z", "y"].includes(e.key.toLowerCase()))
    ) {
      suppressAutocompleteUntilRef.current = performance.now() + 200;
    }
  };

  const quotedMessages = React.useMemo(() => {
    const map = new Map(messages.map((m) => [m.id, m]));
    return contextMessageIds.map((id) => ({ id, msg: map.get(id) }));
  }, [messages, contextMessageIds]);

  const hasText = prompt.trim().length > 0;
  const canRelayEmpty =
    anyNonSpeakOnly &&
    messages.length > 0 &&
    (effectiveUseContext || contextMessageIds.length > 0 || !anySupportsText);
  const canSendNow = hasText || attachments.length > 0 || !anySupportsText || canRelayEmpty;

  return (
    <div
      ref={cardRef}
      onPaste={handlePaste}
      onDragOver={(e) => {
        if (e.dataTransfer?.types?.includes("Files")) {
          e.preventDefault();
          e.stopPropagation();
          setIsDragOver(true);
        }
      }}
      onDragLeave={() => setIsDragOver(false)}
      onDrop={handleDrop}
      onKeyDown={(e) => e.stopPropagation()}
      onKeyUp={(e) => e.stopPropagation()}
      onKeyPress={(e) => e.stopPropagation()}
      className={cn(
        "xcn-scope relative flex flex-col gap-1.5 rounded-xl border bg-card p-2 shadow-sm transition-colors",
        isDragOver ? "border-primary bg-primary/5" : "border-border",
        className
      )}
    >
      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        multiple
        className="hidden"
        onChange={(e) => {
          if (e.target.files?.length) {
            void onUploadFiles(e.target.files);
          }
          e.target.value = "";
        }}
      />

      {/* 1. Image Attachment Strip */}
      {attachments.length > 0 && (() => {
        const attachmentPreviewItems = attachments.map((a) => ({
          url: a.url || `/xcn_every_prompt/attachments/${encodeURIComponent(a.filename)}`,
          title: a.name || a.filename,
          width: a.width,
          height: a.height,
          copyTarget: buildAttachmentCopyTarget(a),
        }));
        return (
        <div className="flex flex-wrap gap-1.5 px-0.5">
          {attachments.map((att, idx) => (
            <div
              key={`${att.filename}_${idx}`}
              className="relative h-11 w-11 overflow-hidden rounded-md border border-border bg-background"
            >
              <button
                type="button"
                title="点击预览大图（预览窗内可缩放、拖拽，Ctrl+C 复制）"
                onClick={(e) => {
                  e.stopPropagation();
                  openImagePreview({ items: attachmentPreviewItems, initialIndex: idx });
                }}
                className="block h-full w-full cursor-zoom-in"
              >
                <img
                  src={att.url || `/xcn_every_prompt/attachments/${encodeURIComponent(att.filename)}`}
                  alt={att.name || "attachment"}
                  className="h-full w-full object-cover"
                />
              </button>
              <button
                type="button"
                title="移除附件"
                onClick={(e) => {
                  e.stopPropagation();
                  onAttachmentsChange(attachments.filter((_, i) => i !== idx));
                }}
                className="absolute top-0.5 right-0.5 flex h-4 w-4 items-center justify-center rounded-full bg-black/80 text-[10px] text-white hover:bg-destructive"
              >
                <X className="h-2.5 w-2.5" />
              </button>
            </div>
          ))}
        </div>
        );
      })()}

      {/* 2. Quoted Context Message Chips */}
      {!isContextLockedSingleTurn && quotedMessages.length > 0 && (
        <div className="flex flex-wrap gap-1 px-0.5">
          {quotedMessages.map(({ id, msg }) => (
            <Badge key={id} variant="outline" className="gap-1 pr-1 text-[10.5px] text-foreground">
              <span>引用 #{msg ? msg.seq : id}</span>
              <button
                type="button"
                onClick={() =>
                  onContextMessageIdsChange(contextMessageIds.filter((mid) => mid !== id))
                }
                className="rounded p-0.5 text-muted-foreground hover:bg-accent hover:text-foreground"
                aria-label="移除引用"
              >
                <X className="h-2.5 w-2.5" />
              </button>
            </Badge>
          ))}
        </div>
      )}

      {/* 3. Single-Row Role Bar: [● Primary ⌄] [Secondary ×] [+] */}
      <div
        className="flex items-center gap-1.5 overflow-x-auto pb-0.5"
        onWheel={(e) => e.stopPropagation()}
      >
        {!primaryDismissed ? (
          <div className="inline-flex shrink-0 items-center">
            <ModelPickerPopover
              value={engine}
              onChange={onEngineChange}
              {...catalogSources}
              portalContainer={portalContainer}
              compact={compact}
              className={cn(
                secondaryEngines.length > 0 && onPrimaryDismissedChange && "rounded-r-none border-r-0"
              )}
            />
            {secondaryEngines.length > 0 && onPrimaryDismissedChange && (
              <button
                type="button"
                title="本轮临时跳过主选角色，仅由右侧副选角色处理"
                onClick={() => onPrimaryDismissedChange(true)}
                className={cn(
                  "inline-flex items-center justify-center rounded-r-md border border-input bg-transparent px-1.5 text-muted-foreground transition-colors hover:bg-destructive/15 hover:text-destructive",
                  compact ? "h-6.5" : "h-7.5"
                )}
              >
                <X className="h-3 w-3" />
              </button>
            )}
          </div>
        ) : (
          <button
            type="button"
            onClick={() => onPrimaryDismissedChange?.(false)}
            title="主选角色已在本轮临时跳过，点击恢复"
            className="inline-flex h-6.5 shrink-0 items-center gap-1 rounded-md border border-dashed border-input bg-transparent px-2 text-[11px] text-muted-foreground transition-colors hover:bg-accent hover:text-foreground"
          >
            <Plus className="h-3 w-3" />
            恢复 {processor.label}
          </button>
        )}

        {secondaryItems.map((sec) => (
          <span
            key={sec.value}
            className="inline-flex h-6.5 shrink-0 items-center gap-1.5 rounded-md border border-input bg-secondary px-2 text-[11px] font-medium text-foreground"
          >
            <span
              className={cn(
                "h-1.5 w-1.5 shrink-0 rounded-full",
                sec.kind === "tagger" ? "bg-warning" : sec.kind === "fn" ? "bg-success" : "bg-info"
              )}
              aria-hidden="true"
            />
            <span className="max-w-[120px] truncate">{sec.label}</span>
            <span className="font-mono text-[10px] text-muted-foreground">
              {sec.badgeProtocol}
            </span>
            <button
              type="button"
              title={`移除副选角色「${sec.label}」`}
              onClick={() => handleRemoveSecondaryRole(sec.value)}
              className="rounded p-0.5 text-muted-foreground hover:bg-background/60 hover:text-foreground"
              aria-label={`移除 ${sec.label}`}
            >
              <X className="h-2.5 w-2.5" />
            </button>
          </span>
        ))}

        <Button
          size="icon"
          variant={pickerOpen && (pickerMode === "at_panel" || pickerMode === "at") ? "secondary" : "outline"}
          onClick={() => handleOpenPanel("at_panel")}
          title="点名追加副选角色同题回复（也可在输入框键入 @ 触发）"
          aria-label="添加处理角色"
          className={cn(
            "shrink-0",
            compact ? "h-6.5 w-6.5" : "h-7.5 w-7.5"
          )}
        >
          <Plus className="h-3.5 w-3.5" />
        </Button>

        {!primaryDismissed && processor.isSpeakOnly && secondaryEngines.length > 0 && (
          <span className="shrink-0 text-[10.5px] text-muted-foreground">
            仅由副选处理
          </span>
        )}
      </div>

      {/* 4. Modality Deck (Image-only WD14) OR assistant-ui ComposerPrimitive Input (preserving text draft) */}
      <ComposerPrimitive.Root
        onSubmit={(e) => {
          e.preventDefault();
        }}
        className="flex flex-col gap-1.5"
      >
        {!anySupportsText ? (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border bg-background px-2.5 py-2 text-xs">
            <span className="inline-flex min-w-0 items-center gap-1.5 text-muted-foreground">
              <ImageIcon className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
              <span className="truncate">
                {attachments.length > 0
                  ? `已附带 ${attachments.length} 张图 · 点击右侧反推标签`
                  : wiredImageName
                  ? `已检测到连线图（${wiredImageName}）· 直接发送即可反推标签`
                  : "图片反推需要图片输入（支持拖拽、粘贴或连线接入）"}
                {hasText ? " · 文本草稿已保留" : ""}
              </span>
            </span>
            <div className="flex flex-wrap items-center gap-1.5">
              <Button
                size="xs"
                variant="outline"
                onClick={() => fileInputRef.current?.click()}
              >
                <ImagePlus className="h-3 w-3 text-muted-foreground" />
                选图/贴图
              </Button>
              {sessionImages.length > 0 && (
                <Button
                  size="xs"
                  variant="outline"
                  onClick={() => addExistingSessionImage(sessionImages[0])}
                >
                  <History className="h-3 w-3 text-muted-foreground" />
                  会话图 ({sessionImages.length})
                </Button>
              )}
              {wiredImageName && onPullWiredImage && (
                <Button
                  size="xs"
                  variant="outline"
                  onClick={() => void onPullWiredImage()}
                  title={`带入上游连线图：${wiredImageName}`}
                >
                  <Plug className="h-3 w-3 text-muted-foreground" />
                  带入连线图
                </Button>
              )}
            </div>
          </div>
        ) : (
          <>
            {attachments.length > 0 && !anySupportsImage && (
              <div className="flex items-center gap-1.5 rounded-md border border-border bg-[color-mix(in_oklch,var(--card)_90%,var(--info))] px-2.5 py-1.5 text-[11px] text-foreground">
                <Info className="h-3.5 w-3.5 shrink-0 text-info" />
                <span>当前选中角色仅支持文本，发送时将自动忽略已附带的 {attachments.length} 张图片</span>
              </div>
            )}

            <ComposerPrimitive.Input
              ref={textareaRef}
              submitOnEnter={false}
              minRows={compact ? 2 : 3}
              maxRows={compact ? 6 : 8}
              placeholder={
                canRelayEmpty
                  ? "输入指令或留空直接接力 · / 变量与引用 · @ 点名角色 · Ctrl+Enter 发送"
                  : "输入提示词或指令 · / 插入动态变量与引用 · @ 点名角色 · Ctrl+Enter 发送"
              }
              onPaste={() => {
                suppressAutocompleteUntilRef.current = performance.now() + 200;
              }}
              onCut={() => {
                suppressAutocompleteUntilRef.current = performance.now() + 200;
              }}
              onDrop={() => {
                suppressAutocompleteUntilRef.current = performance.now() + 200;
              }}
              onChange={(e) => {
                const val = e.target.value;
                onPromptChange(val);
                const pos = e.target.selectionStart ?? val.length;
                lastCaretRef.current = pos;

                const nativeEvt = e.nativeEvent as Partial<InputEvent> | undefined;
                const inputType = typeof nativeEvt?.inputType === "string" ? nativeEvt.inputType : "";
                const now = performance.now();
                const suppressed = now <= suppressAutocompleteUntilRef.current;
                if (suppressed) {
                  suppressAutocompleteUntilRef.current = 0;
                }

                const isInlinePickerOpen =
                  pickerOpen && pickerMode !== "slash_panel" && pickerMode !== "at_panel";

                if (suppressed || isComposingRef.current || nativeEvt?.isComposing) {
                  if (suppressed && isInlinePickerOpen) {
                    closePicker();
                  }
                  return;
                }

                const recentKeyboardInput = now - lastTypingKeyAtRef.current < 800;
                const isKeyboardInsert =
                  KEYBOARD_INSERT_INPUT_TYPES.has(inputType) &&
                  (inputType === "insertFromComposition" || recentKeyboardInput);
                const isKeyboardDelete = KEYBOARD_DELETE_INPUT_TYPES.has(inputType);

                if (isKeyboardInsert) {
                  evaluateCaretTrigger(val, pos);
                } else if (isKeyboardDelete && isInlinePickerOpen) {
                  evaluateCaretTrigger(val, pos);
                } else if (isInlinePickerOpen) {
                  closePicker();
                }
              }}
              onSelect={(e) => {
                const target = e.currentTarget;
                lastCaretRef.current = target.selectionStart ?? prompt.length;
              }}
              onCompositionStart={() => {
                isComposingRef.current = true;
                suppressAutocompleteUntilRef.current = 0;
                lastTypingKeyAtRef.current = performance.now();
              }}
              onCompositionEnd={(e) => {
                isComposingRef.current = false;
                const target = e.currentTarget;
                const pos = target.selectionStart ?? target.value.length;
                lastCaretRef.current = pos;
                if (e.data) {
                  lastTypingKeyAtRef.current = performance.now();
                  evaluateCaretTrigger(target.value, pos);
                }
              }}
              onKeyDown={handleInputKeyDown}
              onWheel={(e) => {
                const el = e.currentTarget;
                if (el.scrollHeight > el.clientHeight + 2) {
                  e.stopPropagation();
                }
              }}
              className={cn(
                "w-full resize-none rounded-lg border border-input bg-background px-2.5 py-2 text-xs text-foreground placeholder:text-muted-foreground/65 focus:border-primary focus:outline-none focus:ring-2 focus:ring-ring",
                compact ? "min-h-[54px]" : "min-h-[72px]"
              )}
            />
          </>
        )}

        {/* 5. Composer Bottom Toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-1.5 pt-0.5">
          <div className="flex flex-wrap items-center gap-1.5">
            {/* Attachments & Studio Tools Popover */}
            <Popover
              open={attachOpen}
              onOpenChange={(next) => {
                setAttachOpen(next);
                if (!next) setShowSessionImgList(false);
              }}
            >
              <PopoverTrigger asChild>
                <Button
                  size="icon"
                  variant="outline"
                  className={compact ? "h-7 w-7" : "h-7.5 w-7.5"}
                  title="添加图片附件 / 会话历史图 / 打开工作台"
                >
                  <Paperclip className="h-3.5 w-3.5" />
                </Button>
              </PopoverTrigger>
              <PopoverContent
                container={portalContainer}
                align="start"
                side="top"
                sideOffset={6}
                className="w-64 p-1.5"
                onPointerDown={(e) => e.stopPropagation()}
                onWheel={(e) => e.stopPropagation()}
              >
                {showSessionImgList ? (
                  <div className="space-y-1">
                    <div className="flex items-center justify-between px-1.5 py-1 text-[11px] font-semibold text-foreground">
                      <span>本会话历史图片 ({sessionImages.length})</span>
                      <button
                        type="button"
                        onClick={() => setShowSessionImgList(false)}
                        className="text-[11px] text-primary hover:underline"
                      >
                        返回
                      </button>
                    </div>
                    <div className="max-h-48 overflow-y-auto space-y-1">
                      {sessionImages.length === 0 ? (
                        <div className="px-2 py-3 text-center text-[11px] text-muted-foreground">
                          暂无会话图片，支持拖拽或 Ctrl+V 粘贴
                        </div>
                      ) : (
                        sessionImages.map((img, i) => (
                          <button
                            key={`${img.filename}_${i}`}
                            type="button"
                            onClick={() => addExistingSessionImage(img)}
                            className="flex w-full items-center justify-between gap-2 rounded-md px-1.5 py-1 text-left text-xs hover:bg-accent"
                          >
                            <span className="flex items-center gap-2 min-w-0">
                              <img
                                src={img.url}
                                alt={img.name || img.filename}
                                className="h-7 w-7 shrink-0 rounded object-cover"
                              />
                              <span className="truncate">{img.name || img.filename}</span>
                            </span>
                            {(img.message_seq ?? img.turn_seq) ? (
                              <span className="shrink-0 text-[10px] text-muted-foreground tabular-nums">
                                #{img.message_seq ?? img.turn_seq}
                              </span>
                            ) : null}
                          </button>
                        ))
                      )}
                    </div>
                  </div>
                ) : (
                  <div className="space-y-1">
                    <div className="px-2 pt-1 text-[10.5px] font-medium text-muted-foreground">
                      图片附件
                    </div>
                    <button
                      type="button"
                      onClick={() => {
                        setAttachOpen(false);
                        fileInputRef.current?.click();
                      }}
                      className="flex w-full items-center justify-between rounded-md px-2 py-1.5 text-xs hover:bg-accent"
                    >
                      <span className="inline-flex items-center gap-2">
                        <ImagePlus className="h-3.5 w-3.5 text-muted-foreground" />
                        上传图片
                      </span>
                      <span className="text-[10.5px] text-muted-foreground">拖拽/粘贴</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => setShowSessionImgList(true)}
                      className="flex w-full items-center justify-between rounded-md px-2 py-1.5 text-xs hover:bg-accent"
                    >
                      <span className="inline-flex items-center gap-2">
                        <History className="h-3.5 w-3.5 text-muted-foreground" />
                        会话图片 ({sessionImages.length})
                      </span>
                      <span className="text-[10.5px] text-muted-foreground">复用</span>
                    </button>
                    {wiredImageName && onPullWiredImage && (
                      <button
                        type="button"
                        onClick={() => {
                          setAttachOpen(false);
                          void onPullWiredImage();
                        }}
                        className="flex w-full items-center justify-between rounded-md px-2 py-1.5 text-xs hover:bg-accent"
                      >
                        <span className="inline-flex min-w-0 items-center gap-2">
                          <Plug className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
                          <span className="truncate">连线图 ({wiredImageName})</span>
                        </span>
                        <span className="shrink-0 text-[10.5px] text-muted-foreground">上游</span>
                      </button>
                    )}

                    {onOpenStudioTab && (
                      <>
                        <div className="my-1 h-px bg-border" />
                        <div className="px-2 pt-0.5 text-[10.5px] font-medium text-muted-foreground">
                          工作台工具
                        </div>
                        <button
                          type="button"
                          onClick={() => {
                            setAttachOpen(false);
                            onOpenStudioTab("library");
                          }}
                          className="flex w-full items-center justify-between rounded-md px-2 py-1.5 text-xs hover:bg-accent"
                        >
                          <span className="inline-flex items-center gap-2">
                            <BookOpen className="h-3.5 w-3.5 text-muted-foreground" />
                            提示词库
                          </span>
                          <span className="text-[10.5px] text-muted-foreground">预设</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            setAttachOpen(false);
                            onOpenStudioTab("tags");
                          }}
                          className="flex w-full items-center justify-between rounded-md px-2 py-1.5 text-xs hover:bg-accent"
                        >
                          <span className="inline-flex items-center gap-2">
                            <Tag className="h-3.5 w-3.5 text-muted-foreground" />
                            标签词典
                          </span>
                          <span className="text-[10.5px] text-muted-foreground tabular-nums">
                            {tagCount && tagCount > 0
                              ? tagCount >= 1000
                                ? `${Math.round(tagCount / 1000)}k`
                                : tagCount.toLocaleString()
                              : "词典"}
                          </span>
                        </button>
                      </>
                    )}
                  </div>
                )}
              </PopoverContent>
            </Popover>

            {/* `/` Render Injection Button (Skills, random_lib, pick, wildcards, msg/preset/external refs) */}
            {anySupportsText && (
              <Button
                size="sm"
                variant={
                  pickerOpen && (pickerMode === "slash_panel" || pickerMode === "slash")
                    ? "secondary"
                    : "outline"
                }
                onClick={() => handleOpenPanel("slash_panel")}
                title="插入快捷指令、随机抽词或引用已有内容（输入 / 触发）"
                className={cn(compact ? "h-7 px-2 text-[11px]" : "h-7.5 px-2.5 text-xs")}
              >
                <Slash className="h-3 w-3 text-muted-foreground" />
                注入
              </Button>
            )}

            {/* Context Mode: Static read-only metadata when locked to single-turn; clean toggle button when multi-turn */}
            {isContextLockedSingleTurn ? (
              <span
                title="当前角色仅支持单轮处理，不携带历史消息（可用 / 手动引用）"
                className="inline-flex h-7 cursor-default items-center gap-1.5 px-1.5 text-[11px] text-muted-foreground select-none"
              >
                <Lock className="h-3 w-3 opacity-75" />
                单轮模式
              </span>
            ) : (
              <Button
                size="sm"
                variant={effectiveUseContext ? "secondary" : "outline"}
                aria-pressed={effectiveUseContext}
                onClick={() => {
                  const nextVal = !useContext;
                  savedUserContextRef.current = nextVal;
                  onUseContextChange(nextVal);
                }}
                title={
                  effectiveUseContext
                    ? "当前：发送时携带对话历史（点击切换为「仅本轮」）"
                    : "当前：仅发送本次输入，不带历史（点击切换为「带上下文」）"
                }
                className={cn(
                  compact ? "h-7 px-2 text-[11px]" : "h-7.5 px-2.5 text-xs",
                  !effectiveUseContext && "text-muted-foreground"
                )}
              >
                {effectiveUseContext ? (
                  <MessagesSquare className="h-3 w-3 text-foreground" />
                ) : (
                  <MessageSquare className="h-3 w-3 text-muted-foreground" />
                )}
                {effectiveUseContext ? "带上下文" : "仅本轮"}
              </Button>
            )}
          </div>

          {/* Right: Direct-to-Assembly Anonymous Capsule + Primary Send / Stop CTA */}
          <div className="flex items-center gap-1.5">
            {onSendToAssembly && anySupportsText && (
              <Button
                size="sm"
                variant="outline"
                disabled={isRunning || !hasText}
                onClick={async () => {
                  const text = prompt.trim();
                  if (!text) return;
                  closePicker();
                  const ok = await onSendToAssembly(text);
                  if (ok !== false) {
                    onPromptChange("");
                  }
                }}
                title={`直接创建匿名文本胶囊拼入「${activeOutputName || "prompt"}」（不进入会话，不调模型）`}
                className={cn(compact ? "h-7 px-2 text-[11px]" : "h-7.5 px-2.5 text-xs")}
              >
                <Pin className="h-3 w-3 text-muted-foreground" />
                <span>{compact ? "发送到拼接" : "发送到拼接"}</span>
              </Button>
            )}
            {isRunning && onStop ? (
              <Button
                type="button"
                size="sm"
                variant="destructive"
                onClick={onStop}
                title="停止当前流式生成（已输出的部分内容将保留）"
                className={compact ? "h-7 px-2.5" : "h-7.5 px-3"}
              >
                <Square aria-hidden="true" className="h-3 w-3 fill-current" />
                <span>停止</span>
              </Button>
            ) : anySupportsText && hasText ? (
              <ComposerPrimitive.Send
                disabled={isRunning}
                onClick={() => closePicker()}
                title="发送（Ctrl+Enter）"
                className={cn(
                  "inline-flex items-center gap-1.5 rounded-md bg-primary px-3 text-xs font-medium text-primary-foreground shadow-xs transition-colors duration-150 hover:bg-[var(--primary-hover)] disabled:pointer-events-none disabled:opacity-55",
                  compact ? "h-7 px-2.5" : "h-7.5"
                )}
              >
                {isRunning ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : compact ? (
                  <ArrowRight className="h-3.5 w-3.5" />
                ) : (
                  <>
                    <Send className="h-3 w-3" />
                    <span>发送</span>
                  </>
                )}
              </ComposerPrimitive.Send>
            ) : (
              <Button
                size="sm"
                variant="default"
                disabled={isRunning || !canSendNow}
                onClick={() => {
                  closePicker();
                  void onSend();
                }}
                title={
                  !anySupportsText
                    ? "开始反推图片标签"
                    : canRelayEmpty
                    ? "基于当前会话历史直接接力生成"
                    : "发送（Ctrl+Enter）"
                }
                className={compact ? "h-7 px-2.5" : "h-7.5 px-3"}
              >
                {isRunning ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : compact ? (
                  <ArrowRight className="h-3.5 w-3.5" />
                ) : (
                  <>
                    <Sparkles className="h-3 w-3" />
                    <span>{!anySupportsText ? "反推" : canRelayEmpty && !hasText ? "接力" : "发送"}</span>
                  </>
                )}
              </Button>
            )}
          </div>
        </div>
      </ComposerPrimitive.Root>

      {/* Unified `/` Render, `@` Process Role, and Passive Syntax Autocomplete Popover */}
      <CommandPickerPopover
        ref={pickerRef}
        open={pickerOpen}
        onOpenChange={(next) => {
          if (!next) closePicker();
          else setPickerOpen(true);
        }}
        mode={pickerMode}
        syntaxKind={syntaxKind}
        query={pickerQuery}
        anchorRef={cardRef}
        skills={skills}
        messages={messages}
        {...catalogSources}
        autocompleteSettings={autocompleteSettings}
        onSelect={handlePickerSelect}
        portalContainer={portalContainer}
      />
    </div>
  );
};
