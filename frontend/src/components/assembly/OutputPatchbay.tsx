import * as React from "react";
import { createPortal } from "react-dom";
import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Copy,
  CornerDownLeft,
  ExternalLink,
  FileCode2,
  GripVertical,
  Image as ImageIcon,
  ImagePlus,
  Lock,
  Pencil,
  Plug,
  Plus,
  RotateCcw,
  Scissors,
  Trash2,
  Type,
  Upload,
  X,
} from "lucide-react";
import {
  showToast,
  type AssemblyItem,
  type AssemblySeparatorKind,
  type AssemblyTextItem,
  type AttachmentMeta,
  type ChatMessage,
  type ChatTurn,
  type ImageOutputSpec,
  type OutputSpec,
  type PortDeterminism,
  type ReplaySummary,
  type ResolvedImageOutput,
  type ResolvedOutput,
  type ResolvedStringOutput,
  type StringOutputSpec,
} from "@/lib/api";
import {
  assemblyItemKindKey,
  computePortDeterminism,
  createImageOutput,
  createStringOutput,
  createTextAssemblyItem,
  insertSeparatorItem,
  previewAssembledOutput,
  removeAssemblyItem,
  reorderAssemblyItems,
  shortKindLabel,
  shortKindLabelFromMessage,
  toggleSeparatorKind,
  uniqueOutputName,
  upsertTextAssemblyItem,
} from "@/lib/assembly";
import type { CanvasPortInfo } from "@/components/studio/StudioDialog";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Popover, PopoverAnchor, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import { copyPluginImage, type ImageCopyTarget } from "@/lib/image-copy";
import { cn } from "@/lib/utils";

export interface OutputPatchbayProps {
  outputs: OutputSpec[];
  resolvedOutputs?: ResolvedOutput[];
  activeOutputId: string;
  onSelectOutput: (id: string) => void;
  onChangeOutputs: (
    nextOutputs: OutputSpec[],
    meta?: { removedIndex?: number; removedPortId?: string; nextActiveId?: string; isUndo?: boolean }
  ) => Promise<boolean> | boolean | void;
  canUndoOutputs?: boolean;
  onUndoOutputs?: () => Promise<void> | void;
  turns?: ChatTurn[];
  messages?: ChatMessage[];
  replaySummary?: ReplaySummary | null;
  onLockAllMessages?: () => Promise<void> | void;
  sessionImages?: AttachmentMeta[];
  wiredImageName?: string | null;
  onUploadImageForOutput?: (outputId: string, file: File) => Promise<void> | void;
  canvasPorts?: CanvasPortInfo[];
  onAdoptExtraCanvasSlot?: (slot: CanvasPortInfo) => void;
  onRemoveExtraCanvasSlot?: (slotIndex: number) => void;
  externalText?: string;
  draftPrompt?: string;
  joinMode?: "newline" | "comma";
  onFocusTurn?: (turnId: number) => void;
  rulesEnabled?: boolean;
  onRulesEnabledChange?: (enabled: boolean) => void;
  layout?: "inline" | "panel";
  portalContainer?: HTMLElement | null;
  className?: string;
}

const CAPSULE_DOTS: Record<string, string> = {
  turn_llm: "bg-info",
  turn_tagger: "bg-warning",
  turn_direct: "bg-success",
  text: "bg-muted-foreground/70",
  snippet: "bg-info/80",
  external: "bg-success",
  latest: "bg-info",
};

const PortDot: React.FC<{
  kind: "string" | "image" | "warning";
  wired?: boolean;
  className?: string;
}> = ({ kind, wired, className }) => {
  if (kind === "warning") {
    return (
      <span
        className={cn(
          "inline-block h-1.5 w-1.5 shrink-0 rounded-full",
          wired ? "bg-warning" : "border-[1.5px] border-warning/80 bg-transparent",
          className
        )}
      />
    );
  }
  if (kind === "image") {
    return (
      <span
        className={cn(
          "inline-block h-1.5 w-1.5 shrink-0 rounded-full",
          wired ? "bg-info" : "border-[1.5px] border-info/80 bg-transparent",
          className
        )}
      />
    );
  }
  return (
    <span
      className={cn(
        "inline-block h-1.5 w-1.5 shrink-0 rounded-full",
        wired ? "bg-success" : "border-[1.5px] border-success/80 bg-transparent",
        className
      )}
    />
  );
};

function imageSourceBadge(role?: string | null, turnSeq?: number | null): string {
  if (role === "response" && turnSeq) return `#${turnSeq} 产出`;
  if (role === "request" && turnSeq) return `#${turnSeq} 附带`;
  if (role === "wired") return "连线图";
  return "本地图";
}

export const OutputPatchbay: React.FC<OutputPatchbayProps> = ({
  outputs,
  resolvedOutputs = [],
  activeOutputId,
  onSelectOutput,
  onChangeOutputs,
  canUndoOutputs = false,
  onUndoOutputs,
  turns = [],
  messages = [],
  replaySummary = null,
  onLockAllMessages,
  sessionImages = [],
  wiredImageName = null,
  onUploadImageForOutput,
  canvasPorts = [],
  onAdoptExtraCanvasSlot,
  onRemoveExtraCanvasSlot,
  externalText = "",
  draftPrompt = "",
  joinMode = "newline",
  onFocusTurn,
  rulesEnabled,
  onRulesEnabledChange,
  layout = "inline",
  portalContainer,
  className,
}) => {
  const [drawerOpen, setDrawerOpen] = React.useState<boolean>(true);
  const [addMenuOpen, setAddMenuOpen] = React.useState(false);

  // Drag & drop state for active string output capsules
  const [draggedId, setDraggedId] = React.useState<string | null>(null);
  const [dragOverId, setDragOverId] = React.useState<string | null>(null);

  // Inline rename state
  const [renamingId, setRenamingId] = React.useState<string | null>(null);
  const [renameDraft, setRenameDraft] = React.useState("");

  // Wired-port delete confirmation popover
  const [confirmDeleteIdx, setConfirmDeleteIdx] = React.useState<number | null>(null);
  const deleteAnchorRef = React.useRef<HTMLElement | null>(null);

  // Clear-output confirmation popover
  const [confirmClearId, setConfirmClearId] = React.useState<string | null>(null);
  const clearAnchorRef = React.useRef<HTMLElement | null>(null);

  // Tab strip horizontal scroll controls (hidden native scrollbar + <> arrows)
  const tabStripRef = React.useRef<HTMLDivElement | null>(null);
  const tabBtnRefs = React.useRef<Map<string, HTMLElement>>(new Map());
  const [tabScroll, setTabScroll] = React.useState({
    hasOverflow: false,
    canLeft: false,
    canRight: false,
  });

  // Right-click context menu on port tabs
  const [portContextMenu, setPortContextMenu] = React.useState<{
    outputId: string;
    idx: number;
    x: number;
    y: number;
  } | null>(null);
  const contextMenuRef = React.useRef<HTMLDivElement | null>(null);

  // Text / snippet capsule editor popover
  const [editorOpen, setEditorOpen] = React.useState(false);
  const [editingItem, setEditingItem] = React.useState<AssemblyTextItem | null>(null);
  const [editorLabel, setEditorLabel] = React.useState("");
  const [editorContent, setEditorContent] = React.useState("");
  const editorAnchorRef = React.useRef<HTMLElement | null>(null);
  const addTextBtnRef = React.useRef<HTMLButtonElement | null>(null);

  // Image upload input for binding directly to an IMAGE output port
  const imgUploadInputRef = React.useRef<HTMLInputElement | null>(null);

  // Lightbox preview for inspecting full-size image outputs
  const [lightboxUrl, setLightboxUrl] = React.useState<string | null>(null);
  const [lightboxTitle, setLightboxTitle] = React.useState<string>("");
  const [lightboxCopyTarget, setLightboxCopyTarget] = React.useState<ImageCopyTarget | null>(null);

  const safeOutputs: OutputSpec[] = React.useMemo(
    () =>
      outputs.length > 0
        ? outputs
        : [{ id: "out_prompt", name: "prompt", kind: "string", items: [] }],
    [outputs]
  );

  const activeIdx = React.useMemo(() => {
    const idx = safeOutputs.findIndex((o) => o.id === activeOutputId);
    return idx >= 0 ? idx : 0;
  }, [safeOutputs, activeOutputId]);

  const activeOutput = safeOutputs[activeIdx];
  const primaryStringIdx = React.useMemo(
    () => safeOutputs.findIndex((o) => o.kind === "string"),
    [safeOutputs]
  );

  const resolvedById = React.useMemo(() => {
    const m = new Map<string, ResolvedOutput>();
    for (const r of resolvedOutputs) {
      if (r && r.id) m.set(r.id, r);
    }
    return m;
  }, [resolvedOutputs]);

  const turnsById = React.useMemo(
    () => new Map(turns.map((t) => [Number(t.id), t])),
    [turns]
  );

  const messagesById = React.useMemo(
    () => new Map(messages.map((m) => [Number(m.id), m])),
    [messages]
  );

  const unlockedReplaySeqs = React.useMemo(() => {
    if (replaySummary && Array.isArray(replaySummary.unlocked_seqs)) {
      return replaySummary.unlocked_seqs;
    }
    return messages
      .filter((m) => {
        const meta = m.meta || {};
        const actor = m.actor || ({} as ChatMessage["actor"]);
        if (meta.replayable === false || meta.edited) return false;
        if (actor.origin === "mcp" || actor.protocol === "MCP") return false;
        return !m.locked;
      })
      .map((m) => m.seq)
      .sort((a, b) => a - b);
  }, [replaySummary, messages]);

  const localDeterminismList = React.useMemo(
    () => computePortDeterminism(safeOutputs, messages, turns),
    [safeOutputs, messages, turns]
  );

  const [lockingAll, setLockingAll] = React.useState(false);

  // Extra canvas ports kept alive across session switch because they still carry wires
  const extraWiredCanvasPorts = React.useMemo(
    () => canvasPorts.filter((p) => p.slotIndex >= safeOutputs.length && p.wired),
    [canvasPorts, safeOutputs.length]
  );

  const activeCanvasPort = canvasPorts[activeIdx];
  const activeResolved = resolvedById.get(activeOutput.id);

  const handleAddOutput = (kind: "string" | "image") => {
    const created =
      kind === "image"
        ? createImageOutput("image", safeOutputs)
        : createStringOutput("text", safeOutputs, []);
    const next = [...safeOutputs, created];
    onChangeOutputs(next, { nextActiveId: created.id });
    onSelectOutput(created.id);
    setDrawerOpen(true);
    setAddMenuOpen(false);
  };

  const handleCommitRename = (outputId: string) => {
    const trimmed = renameDraft.trim();
    if (!trimmed) {
      setRenamingId(null);
      return;
    }
    const finalName = uniqueOutputName(trimmed, safeOutputs, outputId);
    const next = safeOutputs.map((o) => (o.id === outputId ? { ...o, name: finalName } : o));
    onChangeOutputs(next);
    setRenamingId(null);
  };

  const executeDeleteOutput = (idx: number) => {
    if (idx === 0) {
      showToast("0 号主文本端口不可删除，可直接重命名或清空内容", true);
      return;
    }
    if (safeOutputs.length <= 1) {
      showToast("至少需保留 1 个输出端口", true);
      return;
    }
    const removedPortId = safeOutputs[idx]?.id;
    const next = safeOutputs.filter((_, i) => i !== idx);
    const nextActive = next[Math.min(idx, next.length - 1)]?.id || next[0].id;
    setConfirmDeleteIdx(null);
    onChangeOutputs(next, { removedIndex: idx, removedPortId, nextActiveId: nextActive });
    onSelectOutput(nextActive);
  };

  const updateTabScroll = React.useCallback(() => {
    const el = tabStripRef.current;
    if (!el) return;
    const hasOverflow = el.scrollWidth > el.clientWidth + 2;
    const canLeft = el.scrollLeft > 2;
    const canRight = el.scrollLeft + el.clientWidth < el.scrollWidth - 2;
    setTabScroll((prev) =>
      prev.hasOverflow === hasOverflow && prev.canLeft === canLeft && prev.canRight === canRight
        ? prev
        : { hasOverflow, canLeft, canRight }
    );
  }, []);

  React.useEffect(() => {
    if (layout !== "inline") return;
    const el = tabStripRef.current;
    if (!el) return;
    updateTabScroll();
    const ro = new ResizeObserver(() => updateTabScroll());
    ro.observe(el);
    return () => ro.disconnect();
  }, [layout, updateTabScroll, safeOutputs, extraWiredCanvasPorts.length, drawerOpen, renamingId]);

  React.useEffect(() => {
    if (layout !== "inline") return;
    const strip = tabStripRef.current;
    const btn = tabBtnRefs.current.get(activeOutput.id);
    if (!strip || !btn) return;
    const btnLeft = btn.offsetLeft;
    const btnRight = btnLeft + btn.offsetWidth;
    if (btnLeft < strip.scrollLeft) {
      strip.scrollTo({ left: Math.max(0, btnLeft - 8), behavior: "smooth" });
    } else if (btnRight > strip.scrollLeft + strip.clientWidth) {
      strip.scrollTo({ left: btnRight - strip.clientWidth + 8, behavior: "smooth" });
    }
  }, [layout, activeOutput.id, safeOutputs.length]);

  React.useEffect(() => {
    if (!portContextMenu) return;
    const close = () => setPortContextMenu(null);
    const onPointerDown = (e: PointerEvent) => {
      if (contextMenuRef.current?.contains(e.target as Node)) return;
      close();
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") close();
    };
    window.addEventListener("pointerdown", onPointerDown, true);
    window.addEventListener("keydown", onKeyDown, true);
    window.addEventListener("resize", close);
    return () => {
      window.removeEventListener("pointerdown", onPointerDown, true);
      window.removeEventListener("keydown", onKeyDown, true);
      window.removeEventListener("resize", close);
    };
  }, [portContextMenu]);

  const scrollTabStrip = (dir: -1 | 1) => {
    const el = tabStripRef.current;
    if (!el) return;
    const step = Math.max(120, Math.round(el.clientWidth * 0.65));
    el.scrollBy({ left: dir * step, behavior: "smooth" });
  };

  const startRenameOutput = (out: OutputSpec) => {
    setPortContextMenu(null);
    setRenamingId(out.id);
    setRenameDraft(out.name);
  };

  const openPortContextMenu = (e: React.MouseEvent, out: OutputSpec, idx: number) => {
    e.preventDefault();
    e.stopPropagation();
    const menuW = 204;
    const menuH = 210;
    const vw = typeof window !== "undefined" ? window.innerWidth : 1280;
    const vh = typeof window !== "undefined" ? window.innerHeight : 800;
    const x = Math.max(8, Math.min(e.clientX, vw - menuW - 8));
    const y = Math.max(8, Math.min(e.clientY, vh - menuH - 8));
    setPortContextMenu({ outputId: out.id, idx, x, y });
  };

  const requestDeleteOutput = (idx: number, anchorEl?: HTMLElement | null) => {
    if (idx === 0) {
      showToast("0 号主文本端口不可删除，可直接重命名或清空内容", true);
      return;
    }
    if (safeOutputs.length <= 1) {
      showToast("至少需保留 1 个输出端口", true);
      return;
    }
    const port = canvasPorts[idx];
    if (port?.wired) {
      deleteAnchorRef.current = anchorEl || tabBtnRefs.current.get(safeOutputs[idx]?.id || "") || null;
      setConfirmDeleteIdx(idx);
      return;
    }
    executeDeleteOutput(idx);
  };

  const updateActiveOutput = (updater: (cur: OutputSpec) => OutputSpec) => {
    const next = safeOutputs.map((o, i) => (i === activeIdx ? updater(o) : o));
    onChangeOutputs(next);
  };

  const updateActiveStringItems = (nextItems: AssemblyItem[]) => {
    if (activeOutput.kind !== "string") return;
    updateActiveOutput((cur) =>
      cur.kind === "string" ? { ...cur, items: nextItems } : cur
    );
  };

  const activeStringItems = React.useMemo(() => {
    if (activeOutput.kind !== "string") return [];
    const hasLookup = turnsById.size > 0 || messagesById.size > 0;
    return (activeOutput.items || []).filter((item) => {
      if (!hasLookup) return true;
      if (item.type === "turn") {
        return turnsById.has(Number(item.turn_id)) || messagesById.has(Number(item.turn_id));
      }
      if (item.type === "message") {
        return messagesById.has(Number(item.message_id)) || turnsById.has(Number(item.message_id));
      }
      return true;
    });
  }, [activeOutput, turnsById, messagesById]);

  const isActivePrimaryString = activeOutput.kind === "string" && activeIdx === primaryStringIdx;

  const activeStringText = React.useMemo(() => {
    if (activeOutput.kind !== "string") return "";
    const resolvedStr = activeResolved?.kind === "string" ? (activeResolved as ResolvedStringOutput) : null;
    if (resolvedStr && typeof resolvedStr.value === "string") {
      return resolvedStr.value;
    }
    return previewAssembledOutput(activeStringItems, {
      turns,
      messages,
      externalText,
      joinMode,
      draftPrompt,
      allowFallback: isActivePrimaryString,
    });
  }, [
    activeOutput.kind,
    activeResolved,
    activeStringItems,
    turns,
    messages,
    externalText,
    joinMode,
    draftPrompt,
    isActivePrimaryString,
  ]);

  const activeStringLabel = React.useMemo(() => {
    if (activeOutput.kind !== "string") return "";
    const resolvedStr = activeResolved?.kind === "string" ? (activeResolved as ResolvedStringOutput) : null;
    if (resolvedStr?.label) return resolvedStr.label;
    return isActivePrimaryString ? "默认取最新结果" : "暂无胶囊";
  }, [activeOutput.kind, activeResolved, isActivePrimaryString]);

  const hasExternal = activeStringItems.some((i) => i.type === "external");
  const hasLatest = activeStringItems.some((i) => i.type === "latest");
  const hasItems = activeStringItems.length > 0;

  const openTextEditor = (anchor: HTMLElement | null, existing: AssemblyTextItem | null) => {
    editorAnchorRef.current = anchor || addTextBtnRef.current;
    setEditingItem(existing);
    setEditorLabel(existing?.label || "");
    setEditorContent(existing?.content || "");
    setEditorOpen(true);
  };

  const commitTextEditor = () => {
    if (activeOutput.kind !== "string") return;
    const trimmed = editorContent.trim();
    if (!trimmed) return;
    const item = createTextAssemblyItem(
      editorLabel,
      trimmed,
      editingItem?.id,
      editingItem
        ? {
            source_turn_id: editingItem.source_turn_id,
            source_message_id: editingItem.source_message_id,
            source_seq: editingItem.source_seq,
            source_role: editingItem.source_role,
          }
        : undefined
    );
    updateActiveStringItems(upsertTextAssemblyItem(activeOutput.items || [], item));
    setEditorOpen(false);
  };

  const handleInsertSeparator = (kind: AssemblySeparatorKind) => {
    if (activeOutput.kind !== "string") return;
    updateActiveStringItems(insertSeparatorItem(activeOutput.items || [], kind));
  };

  const handleToggleExternal = () => {
    if (activeOutput.kind !== "string") return;
    const items = activeOutput.items || [];
    if (hasExternal) {
      updateActiveStringItems(items.filter((i) => i.type !== "external"));
    } else {
      updateActiveStringItems([
        ...items,
        { id: `ext_${Date.now().toString(36)}`, type: "external", label: "连线文本" },
      ]);
    }
  };

  const handleToggleLatest = () => {
    if (activeOutput.kind !== "string") return;
    const items = activeOutput.items || [];
    if (hasLatest) {
      updateActiveStringItems(items.filter((i) => i.type !== "latest"));
    } else {
      updateActiveStringItems([...items, { id: "latest", type: "latest" }]);
    }
  };

  const resolveTextForOutput = (out: OutputSpec, idx: number): string => {
    if (out.kind !== "string") return "";
    const resolved = resolvedById.get(out.id);
    const resolvedStr = resolved?.kind === "string" ? (resolved as ResolvedStringOutput) : null;
    if (resolvedStr && typeof resolvedStr.value === "string") {
      return resolvedStr.value;
    }
    return previewAssembledOutput(out.items || [], {
      turns,
      messages,
      externalText,
      joinMode,
      draftPrompt,
      allowFallback: idx === primaryStringIdx,
    });
  };

  const handleCopyOutputText = (out: OutputSpec, idx: number) => {
    const txt = resolveTextForOutput(out, idx);
    if (!txt) {
      showToast(`端口「${out.name}」输出为空`, true);
      return;
    }
    navigator.clipboard?.writeText(txt);
    showToast(`已复制端口「${out.name}」的文本输出`);
  };

  const handleCopyText = () => {
    handleCopyOutputText(activeOutput, activeIdx);
  };

  const handleClearOutputItems = (outputId: string) => {
    const next = safeOutputs.map((o) =>
      o.id === outputId && o.kind === "string" ? { ...o, items: [] } : o
    );
    return onChangeOutputs(next);
  };

  const requestClearOutputItems = (outputId: string, anchorEl?: HTMLElement | null) => {
    clearAnchorRef.current = anchorEl || tabBtnRefs.current.get(outputId) || null;
    setConfirmClearId(outputId);
  };

  const executeClearOutputItems = async (outputId: string) => {
    const target = safeOutputs.find((o) => o.id === outputId);
    setConfirmClearId(null);
    const committed = await handleClearOutputItems(outputId);
    if (target && committed !== false) {
      showToast(`已清空端口「${target.name}」的输出胶囊，可点击「撤销」还原`);
    }
  };

  const handleClearImageForOutput = (outputId: string) => {
    const next = safeOutputs.map((o) =>
      o.id === outputId && o.kind === "image"
        ? {
            ...o,
            source: "unbound" as const,
            filename: "",
            image_name: "",
            turn_seq: null,
            turn_role: null,
          }
        : o
    );
    onChangeOutputs(next);
  };

  const handleBindImageAttachment = (att: AttachmentMeta) => {
    if (activeOutput.kind !== "image") return;
    updateActiveOutput((cur) =>
      cur.kind === "image"
        ? {
            ...cur,
            source: "attachment",
            filename: att.filename,
            image_name: att.name || att.filename,
            turn_seq: att.turn_seq ?? null,
            turn_role: att.source_role || "upload",
          }
        : cur
    );
  };

  const handleBindWiredImage = () => {
    if (activeOutput.kind !== "image") return;
    updateActiveOutput((cur) =>
      cur.kind === "image"
        ? {
            ...cur,
            source: "wired",
            filename: "",
            image_name: "画布连线图",
            turn_seq: null,
            turn_role: "wired",
          }
        : cur
    );
  };

  const handleClearImageBinding = () => {
    if (activeOutput.kind !== "image") return;
    updateActiveOutput((cur) =>
      cur.kind === "image"
        ? {
            ...cur,
            source: "unbound",
            filename: "",
            image_name: "",
            turn_seq: null,
            turn_role: null,
          }
        : cur
    );
  };

  const renderReplayOverview = () => {
    const count = unlockedReplaySeqs.length;
    const seqTxt = unlockedReplaySeqs.map((s) => `#${s}`).join(", ");
    return (
      <div className="inline-flex shrink-0 items-center gap-2 text-[11px]">
        {count === 0 ? (
          <span
            title="全部步骤已固定，出图时直接复用当前结果"
            className="inline-flex items-center gap-1.5 px-1 text-muted-foreground"
          >
            <span className="h-1.5 w-1.5 rounded-full bg-success" aria-hidden="true" />
            <span>全部固定</span>
          </span>
        ) : (
          <>
            <span
              title={`出图时将重新计算以下步骤：${seqTxt}`}
              className="inline-flex items-center gap-1.5 px-1 text-foreground tabular-nums"
            >
              <span className="h-1.5 w-1.5 rounded-full bg-warning" aria-hidden="true" />
              <span className="max-w-[140px] truncate">{count} 步重算</span>
            </span>
            {onLockAllMessages && (
              <Button
                size="xs"
                variant="outline"
                disabled={lockingAll}
                onClick={() => {
                  setLockingAll(true);
                  Promise.resolve(onLockAllMessages()).finally(() => setLockingAll(false));
                }}
                title="将全部步骤设为固定结果，下次出图直接复用"
                className="h-6 px-2 text-[10.5px]"
              >
                <Lock className="h-2.5 w-2.5 text-muted-foreground" />
                全部固定
              </Button>
            )}
          </>
        )}
      </div>
    );
  };

  const activeDeterminism: PortDeterminism | undefined =
    activeResolved?.determinism || localDeterminismList[activeIdx];

  const renderInspectorHeader = () => {
    const isRenaming = renamingId === activeOutput.id;
    const isWired = Boolean(activeCanvasPort?.wired);
    const expectedType = activeOutput.kind === "image" ? "IMAGE" : "STRING";
    const hasTypeConflict = Boolean(
      isWired && activeCanvasPort?.type && activeCanvasPort.type.toUpperCase() !== expectedType
    );
    return (
      <div className="flex flex-wrap items-center justify-between gap-1.5">
        <div className="flex min-w-0 flex-wrap items-center gap-1.5">
          <PortDot kind={hasTypeConflict ? "warning" : activeOutput.kind} wired={isWired} />
          {isRenaming ? (
            <div className="flex items-center gap-1">
              <Input
                autoFocus
                value={renameDraft}
                onChange={(e) => setRenameDraft(e.target.value)}
                onKeyDown={(e) => {
                  e.stopPropagation();
                  if (e.key === "Enter") {
                    e.preventDefault();
                    handleCommitRename(activeOutput.id);
                  } else if (e.key === "Escape") {
                    e.preventDefault();
                    setRenamingId(null);
                  }
                }}
                onBlur={() => handleCommitRename(activeOutput.id)}
                className="h-6 w-32 px-1.5 text-[11px]"
              />
              <Button
                size="xs"
                variant="ghost"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => handleCommitRename(activeOutput.id)}
                className="h-5 w-5 p-0 text-success"
              >
                <Check className="h-3 w-3" />
              </Button>
            </div>
          ) : (
            <button
              type="button"
              onDoubleClick={() => {
                setRenamingId(activeOutput.id);
                setRenameDraft(activeOutput.name);
              }}
              onClick={() => {
                setRenamingId(activeOutput.id);
                setRenameDraft(activeOutput.name);
              }}
              title="点击重命名输出端口（实时同步至画布节点右侧）"
              className="group inline-flex min-w-0 items-center gap-1 rounded-md px-1 py-0.5 text-xs font-semibold text-foreground transition-colors hover:bg-accent"
            >
              <span className="truncate max-w-[140px]">{activeOutput.name}</span>
              <Pencil className="h-2.5 w-2.5 shrink-0 text-muted-foreground opacity-55 group-hover:opacity-100" />
            </button>
          )}

          <span className="inline-flex shrink-0 items-center text-[11px] text-muted-foreground tabular-nums">
            {activeOutput.kind === "image" ? "图片" : "文本"} #{activeIdx + 1}
          </span>
          {activeDeterminism && (
            <span
              title={
                activeDeterminism.status === "replay"
                  ? activeDeterminism.affected_seqs.length > 0
                    ? `引用了「每次重算」步骤（${activeDeterminism.affected_seqs.map((s) => `#${s}`).join(", ")}），出图时会自动更新`
                    : "包含动态变量，出图时会自动重新展开"
                  : activeDeterminism.status === "wired"
                  ? "包含上游连线输入，会随上游内容自动更新"
                  : "所有来源均已锁定，重复出图结果保持不变"
              }
              className="inline-flex shrink-0 items-center gap-1.5 text-[11px] text-muted-foreground"
            >
              <span
                aria-hidden="true"
                className={cn(
                  "h-1.5 w-1.5 rounded-full",
                  activeDeterminism.status === "replay"
                    ? "bg-warning"
                    : activeDeterminism.status === "wired"
                    ? "bg-info"
                    : "bg-success"
                )}
              />
              <span>{activeDeterminism.label}</span>
            </span>
          )}
          {hasTypeConflict && (
            <span
              title={`画布端口 #${activeIdx + 1} 当前连线类型与本端口不一致，请先断开或调整连线`}
              className="inline-flex shrink-0 items-center gap-1 rounded-md border border-border bg-[color-mix(in_oklch,var(--card)_88%,var(--warning))] px-1.5 py-0.5 text-[10.5px] text-foreground"
            >
              <AlertTriangle className="h-3 w-3 text-warning" />
              类型冲突
            </span>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-1">
          {activeOutput.kind === "string" && (
            <Button
              size="xs"
              variant="ghost"
              onClick={handleCopyText}
              title={`复制端口「${activeOutput.name}」的输出文本`}
              className="h-6 w-6 p-0 text-muted-foreground hover:text-foreground"
            >
              <Copy className="h-3 w-3" />
            </Button>
          )}

          {activeIdx > 0 && (
            <Popover
              open={confirmDeleteIdx === activeIdx}
              onOpenChange={(open) => {
                if (!open) setConfirmDeleteIdx(null);
              }}
            >
              <PopoverTrigger asChild>
                <Button
                  size="xs"
                  variant="ghost"
                  onClick={() => requestDeleteOutput(activeIdx)}
                  title={isWired ? "移除已连线的输出端口（需确认）" : "移除此输出端口"}
                  aria-label="移除输出端口"
                  className="h-6 w-6 p-0 text-muted-foreground hover:text-destructive"
                >
                  <Trash2 className="h-3 w-3" />
                </Button>
              </PopoverTrigger>
              <PopoverContent
                container={portalContainer}
                align="end"
                className="w-60 space-y-2 p-2.5"
                onPointerDown={(e) => e.stopPropagation()}
              >
                <div className="flex items-start gap-1.5 text-[11.5px] text-foreground">
                  <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-warning" />
                  <span>
                    端口「{activeOutput.name}」在画布上已连线，移除将断开下游连接，确认移除？
                  </span>
                </div>
                <div className="flex justify-end gap-1.5">
                  <Button size="xs" variant="ghost" onClick={() => setConfirmDeleteIdx(null)}>
                    取消
                  </Button>
                  <Button
                    size="xs"
                    variant="destructive"
                    onClick={() => executeDeleteOutput(activeIdx)}
                  >
                    确认移除
                  </Button>
                </div>
              </PopoverContent>
            </Popover>
          )}
        </div>
      </div>
    );
  };

  const renderStringInspector = () => {
    const strOutput = activeOutput as StringOutputSpec;
    return (
      <div className={cn("flex min-h-0 flex-col gap-1.5", layout === "panel" && "flex-1 overflow-hidden")}>
        {/* Capsule Actions Toolbar */}
        <div className="flex flex-wrap items-center gap-1.5">
          <Button
            ref={addTextBtnRef}
            size="xs"
            variant="outline"
            onClick={() => openTextEditor(addTextBtnRef.current, null)}
            title="新增固定文本胶囊（如画质前缀或固定后缀，直接拼入本端口）"
            className="h-6 px-2 text-[10.5px]"
          >
            + 文本
          </Button>
          <Button
            size="xs"
            variant={hasExternal ? "secondary" : "outline"}
            aria-pressed={hasExternal}
            onClick={handleToggleExternal}
            title="将画布连线接入的外部文本加入本端口"
            className={cn(
              "h-6 px-2 text-[10.5px]",
              hasExternal && "border-input text-foreground"
            )}
          >
            {hasExternal ? (
              <Check className="h-2.5 w-2.5 text-success" />
            ) : (
              <Plug className="h-2.5 w-2.5 text-muted-foreground" />
            )}
            连线文本
          </Button>
          <Button
            size="xs"
            variant={hasLatest ? "secondary" : "outline"}
            aria-pressed={hasLatest}
            onClick={handleToggleLatest}
            title="加入动态的「最新结果」胶囊"
            className={cn(
              "h-6 px-2 text-[10.5px]",
              hasLatest && "border-input text-foreground"
            )}
          >
            {hasLatest ? (
              <Check className="h-2.5 w-2.5 text-info" />
            ) : (
              <Plus className="h-2.5 w-2.5 text-muted-foreground" />
            )}
            最新
          </Button>
          <Button
            size="xs"
            variant="outline"
            onClick={() => handleInsertSeparator("newline")}
            title="插入独立换行分隔胶囊，可拖拽调序或点击切换为英文逗号"
            className="h-6 px-2 text-[10.5px]"
          >
            <CornerDownLeft className="h-2.5 w-2.5 text-muted-foreground" />
            换行
          </Button>
          <Button
            size="xs"
            variant="outline"
            onClick={() => handleInsertSeparator("comma")}
            title="插入独立英文逗号分隔胶囊，可拖拽调序或点击切换为换行"
            className="h-6 px-2 text-[10.5px]"
          >
            , 逗号
          </Button>
          <div className="ml-auto flex shrink-0 items-center gap-1">
            {onUndoOutputs && (
              <Button
                type="button"
                size="xs"
                variant="ghost"
                disabled={!canUndoOutputs}
                onClick={() => void onUndoOutputs()}
                title={
                  canUndoOutputs
                    ? "撤销上一轮输出变更（可还原清空或调整前的输出内容）"
                    : "暂无可撤销的上一轮输出变更"
                }
                className="h-6 px-1.5 text-[10.5px] text-muted-foreground hover:text-foreground disabled:opacity-40"
              >
                <RotateCcw aria-hidden="true" className="h-2.5 w-2.5" />
                撤销
              </Button>
            )}
            <Popover
              open={confirmClearId === activeOutput.id && (layout !== "inline" || drawerOpen)}
              onOpenChange={(open) => {
                if (open) {
                  setConfirmClearId(activeOutput.id);
                } else if (confirmClearId === activeOutput.id) {
                  setConfirmClearId(null);
                }
              }}
            >
              <PopoverTrigger asChild>
                <Button
                  type="button"
                  size="xs"
                  variant="ghost"
                  disabled={!hasItems}
                  title={
                    hasItems
                      ? isActivePrimaryString
                        ? "清空输出胶囊（需二次确认），恢复自动输出最新结果"
                        : "清空当前端口的全部输出胶囊（需二次确认）"
                      : "当前端口暂无可清空的输出胶囊"
                  }
                  className="h-6 px-1.5 text-[10.5px] text-muted-foreground hover:text-destructive disabled:opacity-40"
                >
                  清空输出
                </Button>
              </PopoverTrigger>
              <PopoverContent
                container={portalContainer}
                align="end"
                side="bottom"
                sideOffset={6}
                className="w-64 space-y-2 p-2.5"
                onPointerDown={(e) => e.stopPropagation()}
                onKeyDown={(e) => e.stopPropagation()}
              >
                <div className="flex items-start gap-1.5 text-[11.5px] text-foreground">
                  <AlertTriangle aria-hidden="true" className="mt-0.5 h-3.5 w-3.5 shrink-0 text-warning" />
                  <span>
                    确认清空端口「{activeOutput.name}」的 {activeStringItems.length} 个输出胶囊？清空后可点击旁边的「撤销」还原上一轮。
                  </span>
                </div>
                <div className="flex justify-end gap-1.5">
                  <Button
                    type="button"
                    size="xs"
                    variant="ghost"
                    autoFocus
                    onClick={() => setConfirmClearId(null)}
                  >
                    取消
                  </Button>
                  <Button
                    type="button"
                    size="xs"
                    variant="destructive"
                    onClick={() => executeClearOutputItems(activeOutput.id)}
                  >
                    确认清空
                  </Button>
                </div>
              </PopoverContent>
            </Popover>
          </div>
        </div>

        {/* Unified Capsule Sequence Strip (1 capsule = direct output, N capsules = assembly) */}
        <div className="flex min-h-[30px] flex-wrap items-center gap-1 rounded-lg border border-border bg-background px-1.5 py-1">
          {activeStringItems.length === 0 ? (
            <span className="px-1.5 py-0.5 text-[11px] text-muted-foreground">
              {isActivePrimaryString
                ? activeStringLabel || "默认取最新结果"
                : "空端口 · 在气泡点拼入或划选文字加入"}
            </span>
          ) : (
            activeStringItems.map((item) => {
              const turn = item.type === "turn" ? turnsById.get(Number(item.turn_id)) : null;
              const msgRef =
                item.type === "message"
                  ? messagesById.get(Number(item.message_id))
                  : item.type === "turn"
                  ? messagesById.get(Number(item.turn_id))
                  : null;
              const isSnippet =
                item.type === "text" &&
                (item.source_turn_id !== undefined || item.source_message_id !== undefined);
              const kindKey = assemblyItemKindKey(item, turn, msgRef);
              const isSeparator = item.type === "separator";
              const dotClass = isSnippet
                ? CAPSULE_DOTS.snippet
                : item.type === "turn" || item.type === "message"
                ? CAPSULE_DOTS[`turn_${kindKey}`] || CAPSULE_DOTS.turn_direct
                : CAPSULE_DOTS[kindKey] || CAPSULE_DOTS.text;

              let label = "";
              let title = "";
              if ((item.type === "turn" || item.type === "message") && (msgRef || turn)) {
                const seqNum = msgRef?.seq ?? turn?.seq ?? 0;
                const bodyTxt = msgRef
                  ? String(msgRef.text || msgRef.rendered_text || "")
                  : String(turn?.response_text || "");
                const tagLbl = msgRef ? shortKindLabelFromMessage(msgRef) : shortKindLabel(turn);
                label = `#${seqNum} ${tagLbl}`;
                title = `拖拽调序 · 点击定位 #${seqNum}\n${bodyTxt.slice(0, 140)}`;
              } else if (item.type === "latest") {
                label = "最新结果";
                title = "拖拽调序 · 自动取本会话最新一条结果";
              } else if (item.type === "external") {
                label = "连线文本";
                title = "拖拽调序 · 接入画布上游连线文本";
              } else if (item.type === "text") {
                const srcInfo =
                  item.source_seq !== undefined
                    ? `来自第 #${item.source_seq} 轮${item.source_role === "request" ? "发送" : "结果"}划词摘录\n`
                    : "";
                label = item.label || (isSnippet ? "划词片段" : "固定文本");
                title = `${srcInfo}拖拽调序 · 点击编辑内容\n${String(item.content || "").slice(0, 160)}`;
              } else if (item.type === "separator") {
                label = item.sep_kind === "comma" ? ", 逗号" : "↵ 换行";
                title = "拖拽调序 · 点击切换 ↵ 换行 / , 英文逗号";
              }

              return (
                <div
                  key={item.id}
                  draggable
                  data-asm-id={item.id}
                  data-asm-type={item.type}
                  title={title}
                  onClick={(e) => {
                    e.stopPropagation();
                    if (item.type === "separator") {
                      updateActiveStringItems(toggleSeparatorKind(strOutput.items || [], item.id));
                    } else if (item.type === "text") {
                      openTextEditor(e.currentTarget, item);
                    } else if ((item.type === "turn" || item.type === "message") && onFocusTurn) {
                      const targetId = msgRef?.id ?? turn?.id;
                      if (targetId != null) onFocusTurn(Number(targetId));
                    }
                  }}
                  onDragStart={(e) => {
                    setDraggedId(item.id);
                    e.stopPropagation();
                    if (e.dataTransfer) {
                      e.dataTransfer.effectAllowed = "move";
                      e.dataTransfer.setData("text/x-xcn-asm-id", item.id);
                    }
                  }}
                  onDragOver={(e) => {
                    if (!draggedId && !e.dataTransfer?.types?.includes("text/x-xcn-asm-id")) return;
                    e.preventDefault();
                    e.stopPropagation();
                    if (e.dataTransfer) e.dataTransfer.dropEffect = "move";
                    if (draggedId !== item.id) setDragOverId(item.id);
                  }}
                  onDragLeave={() => {
                    if (dragOverId === item.id) setDragOverId(null);
                  }}
                  onDrop={(e) => {
                    e.preventDefault();
                    e.stopPropagation();
                    setDragOverId(null);
                    const sourceId = draggedId || e.dataTransfer?.getData("text/x-xcn-asm-id") || "";
                    if (sourceId && sourceId !== item.id) {
                      updateActiveStringItems(
                        reorderAssemblyItems(strOutput.items || [], sourceId, item.id)
                      );
                    }
                    setDraggedId(null);
                  }}
                  onDragEnd={() => {
                    setDraggedId(null);
                    setDragOverId(null);
                  }}
                  className={cn(
                    "inline-flex cursor-grab items-center gap-1 rounded-md border px-2 py-0.5 text-[11px] font-medium select-none transition-colors duration-150 active:cursor-grabbing",
                    isSeparator
                      ? "border-dashed border-input bg-card text-muted-foreground hover:bg-accent hover:text-foreground"
                      : "border-input bg-secondary/80 text-foreground hover:bg-accent",
                    draggedId === item.id && "opacity-45 scale-95",
                    dragOverId === item.id && "ring-2 ring-primary"
                  )}
                >
                  <GripVertical className="h-2.5 w-2.5 shrink-0 text-muted-foreground opacity-60" />
                  {!isSeparator && (
                    <span className={cn("h-1.5 w-1.5 shrink-0 rounded-full", dotClass)} aria-hidden="true" />
                  )}
                  {isSnippet && <Scissors className="h-2.5 w-2.5 shrink-0 text-muted-foreground" />}
                  <span className="max-w-[140px] truncate">{label}</span>
                  {item.type === "text" && <Pencil className="h-2.5 w-2.5 shrink-0 text-muted-foreground opacity-70" />}
                  <button
                    type="button"
                    title="移除此胶囊"
                    onClick={(e) => {
                      e.stopPropagation();
                      updateActiveStringItems(removeAssemblyItem(strOutput.items || [], item.id));
                    }}
                    className="ml-0.5 rounded p-0.5 text-muted-foreground hover:bg-background/60 hover:text-foreground"
                    aria-label="移除胶囊"
                  >
                    <X className="h-2.5 w-2.5" />
                  </button>
                </div>
              );
            })
          )}
        </div>

        {/* Meta & Rules Row */}
        <div className="flex flex-wrap items-center justify-between gap-2 px-0.5 text-[11px] text-muted-foreground tabular-nums">
          <div className="flex min-w-0 flex-wrap items-center gap-2">
            <span className="truncate">
              {activeStringText.length} 字 · {activeStringLabel.replace(/[📌⚡🔌]\s*/g, "").trim()}
            </span>
            {layout === "inline" && activeDeterminism && (
              <span
                title={
                  activeDeterminism.status === "replay"
                    ? activeDeterminism.affected_seqs.length > 0
                      ? `引用了「每次重算」步骤（${activeDeterminism.affected_seqs.map((s) => `#${s}`).join(", ")}），出图时会自动更新`
                      : "包含动态变量，出图时会自动重新展开"
                    : activeDeterminism.status === "wired"
                    ? "包含上游连线输入，会随上游内容自动更新"
                    : "所有来源均已锁定，重复出图结果保持不变"
                }
                className="inline-flex shrink-0 items-center gap-1 text-[10.5px] text-muted-foreground"
              >
                <span
                  aria-hidden="true"
                  className={cn(
                    "h-1.5 w-1.5 rounded-full",
                    activeDeterminism.status === "replay"
                      ? "bg-warning"
                      : activeDeterminism.status === "wired"
                      ? "bg-info"
                      : "bg-success"
                  )}
                />
                <span>{activeDeterminism.label}</span>
              </span>
            )}
          </div>
          <div className="flex shrink-0 items-center gap-1.5">
            {onRulesEnabledChange && (
              <label className="inline-flex cursor-pointer select-none items-center gap-1.5">
                <Switch
                  checked={Boolean(rulesEnabled)}
                  onCheckedChange={(checked) => onRulesEnabledChange(Boolean(checked))}
                />
                <span>应用清洗规则</span>
              </label>
            )}
            {layout === "inline" && (
              <Button
                size="xs"
                variant="ghost"
                onClick={handleCopyText}
                title={`复制端口「${activeOutput.name}」的输出文本`}
                aria-label="复制输出文本"
                className="h-5 w-5 p-0 text-muted-foreground hover:text-foreground"
              >
                <Copy className="h-3 w-3" />
              </Button>
            )}
          </div>
        </div>

        {/* Live Output Preview */}
        <div
          onWheel={(e) => {
            const el = e.currentTarget;
            if (el.scrollHeight > el.clientHeight + 2) e.stopPropagation();
          }}
          className={cn(
            "overflow-y-auto whitespace-pre-wrap break-words rounded-lg border border-border bg-background px-2.5 py-2 font-mono text-[11.5px] leading-relaxed text-foreground/95 select-text",
            layout === "panel" ? "min-h-[64px] flex-1" : "max-h-[84px] min-h-[36px]"
          )}
        >
          {activeStringText || (
            <span className="text-muted-foreground/75">
              {isActivePrimaryString
                ? "（暂无输出：发送消息后自动输出最新结果，也可在上方组合胶囊或在气泡划选文字加入）"
                : "（暂无输出：可在气泡点击拼入、在气泡内划选任意文字加入，或点击上方 + 文本）"}
            </span>
          )}
        </div>
      </div>
    );
  };

  const renderImageInspector = () => {
    const imgOutput = activeOutput as ImageOutputSpec;
    const resolvedImg =
      activeResolved?.kind === "image" ? (activeResolved as ResolvedImageOutput) : null;
    const imgUrl =
      resolvedImg?.url ||
      (imgOutput.source === "attachment" && imgOutput.filename
        ? `/xcn_every_prompt/attachments/${encodeURIComponent(imgOutput.filename)}`
        : "");
    const isMissing = Boolean(resolvedImg?.missing);
    const dimsText =
      resolvedImg?.width && resolvedImg?.height
        ? `${resolvedImg.width}×${resolvedImg.height}`
        : "";
    const metaDesc =
      imgOutput.source === "wired"
        ? `画布连线图${wiredImageName ? `（${wiredImageName}）` : ""}`
        : isMissing
        ? `本地图片缺失（${imgOutput.filename}）`
        : imgOutput.source === "attachment"
        ? `${dimsText ? `${dimsText} · ` : ""}${imageSourceBadge(imgOutput.turn_role, imgOutput.turn_seq)}`
        : "尚未绑定图片";

    if (layout === "inline") {
      return (
        <div className="flex items-stretch gap-2 rounded-lg border border-border bg-background p-2">
          {/* Compact Left Thumbnail Preview */}
          <div className="relative flex h-[78px] w-[78px] shrink-0 items-center justify-center overflow-hidden rounded-md border border-border bg-card">
            {imgOutput.source === "attachment" && imgUrl && !isMissing ? (
              <button
                type="button"
                onClick={() => {
                  setLightboxUrl(imgUrl);
                  setLightboxTitle(`${imgOutput.name} · ${metaDesc}`);
                  setLightboxCopyTarget(
                    imgOutput.filename
                      ? { source: "attachment", filename: imgOutput.filename }
                      : null
                  );
                }}
                title="点击查看大图"
                className="flex h-full w-full items-center justify-center p-1"
              >
                <img
                  src={imgUrl}
                  alt={imgOutput.image_name || imgOutput.name}
                  className="h-full w-full rounded-[3px] object-contain"
                />
              </button>
            ) : imgOutput.source === "wired" ? (
              <div className="flex flex-col items-center gap-1 text-[10px] text-foreground">
                <Plug className="h-4 w-4 text-info" />
                <span>连线图</span>
              </div>
            ) : (
              <div className="flex flex-col items-center gap-1 text-[10px] text-muted-foreground">
                {isMissing ? (
                  <AlertTriangle className="h-4 w-4 text-warning" />
                ) : (
                  <ImageIcon className="h-4 w-4 opacity-50" />
                )}
                <span>{isMissing ? "缺失" : "待选图"}</span>
              </div>
            )}
          </div>

          {/* Right Pool Strip + Actions */}
          <div className="flex min-w-0 flex-1 flex-col justify-between gap-1.5">
            <div className="flex items-center justify-between gap-1.5">
              <span
                className={cn(
                  "truncate text-[10.5px] tabular-nums",
                  isMissing ? "text-warning" : "text-muted-foreground"
                )}
                title={metaDesc}
              >
                {metaDesc}
              </span>
              <div className="flex shrink-0 items-center gap-1">
                {onUploadImageForOutput && (
                  <Button
                    size="xs"
                    variant="outline"
                    onClick={() => imgUploadInputRef.current?.click()}
                    className="h-6 px-1.5 text-[10.5px]"
                  >
                    <Upload className="h-2.5 w-2.5" />
                    上传
                  </Button>
                )}
                <Button
                  size="xs"
                  variant={imgOutput.source === "wired" ? "secondary" : "outline"}
                  aria-pressed={imgOutput.source === "wired"}
                  onClick={handleBindWiredImage}
                  title="直接输出上游连线接入的图片"
                  className="h-6 px-1.5 text-[10.5px]"
                >
                  {imgOutput.source === "wired" ? (
                    <Check className="h-2.5 w-2.5 text-info" />
                  ) : (
                    <Plug className="h-2.5 w-2.5 text-muted-foreground" />
                  )}
                  连线图
                </Button>
                {onUndoOutputs && (
                  <Button
                    type="button"
                    size="xs"
                    variant="ghost"
                    disabled={!canUndoOutputs}
                    onClick={() => void onUndoOutputs()}
                    title={canUndoOutputs ? "撤销上一轮输出变更" : "暂无可撤销的上一轮输出变更"}
                    className="h-6 px-1 text-[10.5px] text-muted-foreground hover:text-foreground disabled:opacity-40"
                  >
                    <RotateCcw aria-hidden="true" className="h-2.5 w-2.5" />
                    撤销
                  </Button>
                )}
                {imgOutput.source !== "unbound" && (
                  <Button
                    size="xs"
                    variant="ghost"
                    onClick={handleClearImageBinding}
                    title="解除绑定"
                    className="h-6 px-1 text-[10.5px] text-muted-foreground hover:text-destructive"
                  >
                    解绑
                  </Button>
                )}
              </div>
            </div>

            <div
              className="flex items-center gap-1.5 overflow-x-auto py-0.5"
              onWheel={(e) => e.stopPropagation()}
            >
              {sessionImages.length === 0 ? (
                <span className="text-[10.5px] text-muted-foreground/75">
                  会话暂无图片 · 可点击右上「上传」或在聊天区贴图
                </span>
              ) : (
                sessionImages.map((att) => {
                  const selected =
                    imgOutput.source === "attachment" && imgOutput.filename === att.filename;
                  return (
                    <button
                      key={att.filename}
                      type="button"
                      onClick={() => handleBindImageAttachment(att)}
                      title={`${att.name || att.filename} (${imageSourceBadge(att.source_role, att.turn_seq)})`}
                      className={cn(
                        "relative h-11 w-11 shrink-0 overflow-hidden rounded-md bg-card transition-colors",
                        selected
                          ? "border-2 border-primary"
                          : "border border-border opacity-85 hover:border-input hover:opacity-100"
                      )}
                    >
                      <img
                        src={att.url || `/xcn_every_prompt/attachments/${encodeURIComponent(att.filename)}`}
                        alt={att.name || att.filename}
                        className="h-full w-full object-cover"
                      />
                      {selected && (
                        <span className="absolute right-0.5 top-0.5 flex h-3.5 w-3.5 items-center justify-center rounded-full bg-primary text-primary-foreground">
                          <Check className="h-2.5 w-2.5 stroke-[3]" />
                        </span>
                      )}
                    </button>
                  );
                })
              )}
            </div>
          </div>
        </div>
      );
    }

    // Studio Panel Mode (Side-by-Side 2-Column Layout: Left Full-Height Preview | Right Pool + Actions)
    return (
      <div className="grid min-h-0 flex-1 grid-cols-[minmax(132px,46%)_minmax(0,1fr)] gap-2 overflow-hidden">
        {/* Left Column: Full-Height Bound Image Preview */}
        <div className="flex min-h-0 min-w-0 flex-col overflow-hidden rounded-lg border border-border bg-background">
          {imgOutput.source === "attachment" && imgUrl && !isMissing ? (
            <button
              type="button"
              onClick={() => {
                setLightboxUrl(imgUrl);
                setLightboxTitle(`${imgOutput.name} · ${metaDesc}`);
              }}
              title="点击放大查看原图"
              className="flex min-h-0 w-full flex-1 items-center justify-center overflow-hidden p-2 transition-colors hover:bg-accent/35"
            >
              <img
                src={imgUrl}
                alt={imgOutput.image_name || imgOutput.name}
                className="h-full w-full rounded object-contain"
              />
            </button>
          ) : imgOutput.source === "wired" ? (
            <div className="flex min-h-0 flex-1 flex-col items-center justify-center gap-1.5 px-3 py-2 text-center text-xs text-foreground">
              <Plug className="h-5 w-5 shrink-0 text-info" />
              <div className="font-medium">透传连线图</div>
              <div className="text-[10.5px] leading-snug text-muted-foreground">
                {wiredImageName ? `当前连线：${wiredImageName}` : "出图时直接输出上游连线图片"}
              </div>
            </div>
          ) : (
            <div className="flex min-h-0 flex-1 flex-col items-center justify-center gap-1.5 px-3 py-2 text-center text-xs text-muted-foreground">
              {isMissing ? (
                <AlertTriangle className="h-5 w-5 shrink-0 text-warning" />
              ) : (
                <ImageIcon className="h-5 w-5 shrink-0 opacity-45" />
              )}
              <div>{isMissing ? "附件文件缺失" : "尚未绑定图片"}</div>
              <div className="text-[10.5px] leading-snug text-muted-foreground/80">
                {isMissing ? "请重选图片或导入会话包" : "从右侧图片池点选或上传"}
              </div>
            </div>
          )}

          <div className="flex w-full shrink-0 items-center justify-between gap-1.5 border-t border-border bg-card px-2 py-1.5 text-[10.5px] tabular-nums">
            <span
              className={cn("min-w-0 truncate", isMissing ? "text-warning" : "text-muted-foreground")}
              title={metaDesc}
            >
              {metaDesc}
            </span>
            <div className="flex shrink-0 items-center gap-1.5">
              {onUndoOutputs && (
                <button
                  type="button"
                  disabled={!canUndoOutputs}
                  onClick={() => void onUndoOutputs()}
                  title={canUndoOutputs ? "撤销上一轮输出变更" : "暂无可撤销的上一轮输出变更"}
                  className="inline-flex shrink-0 items-center gap-0.5 text-[10px] text-muted-foreground hover:text-foreground disabled:opacity-40"
                >
                  <RotateCcw aria-hidden="true" className="h-2.5 w-2.5" />
                  撤销
                </button>
              )}
              {imgOutput.source !== "unbound" && (
                <button
                  type="button"
                  onClick={handleClearImageBinding}
                  className="shrink-0 text-[10px] text-muted-foreground hover:text-destructive"
                >
                  解绑
                </button>
              )}
            </div>
          </div>
        </div>

        {/* Right Column: Session Image Pool + Bind Actions */}
        <div className="flex min-h-0 min-w-0 flex-col gap-1.5 overflow-hidden">
          <div className="flex shrink-0 items-center justify-between gap-1 px-0.5">
            <span className="truncate text-[11px] font-medium text-muted-foreground">
              会话图片池 ({sessionImages.length})
            </span>
          </div>

          <div className="grid shrink-0 grid-cols-2 gap-1">
            {onUploadImageForOutput && (
              <Button
                size="xs"
                variant="outline"
                onClick={() => imgUploadInputRef.current?.click()}
                title="上传本地图片并绑定到此端口"
                className="h-6.5 w-full px-1.5 text-[10.5px]"
              >
                <ImagePlus className="h-3 w-3 shrink-0" />
                <span className="truncate">上传</span>
              </Button>
            )}
            <Button
              size="xs"
              variant={imgOutput.source === "wired" ? "secondary" : "outline"}
              aria-pressed={imgOutput.source === "wired"}
              onClick={handleBindWiredImage}
              title="直接输出上游连线接入的图片"
              className={cn(
                "h-6.5 w-full px-1.5 text-[10.5px]",
                !onUploadImageForOutput && "col-span-2"
              )}
            >
              {imgOutput.source === "wired" ? (
                <Check className="h-3 w-3 shrink-0 text-info" />
              ) : (
                <Plug className="h-3 w-3 shrink-0 text-muted-foreground" />
              )}
              <span className="truncate">连线图</span>
            </Button>
          </div>

          {/* Session Image Pool 2-Column Scrollable Grid */}
          <div className="min-h-0 flex-1 overflow-y-auto rounded-lg border border-border bg-background p-1.5">
            {sessionImages.length === 0 ? (
              <div className="flex h-full min-h-[64px] items-center justify-center px-2 text-center text-[10.5px] leading-relaxed text-muted-foreground/75">
                会话暂无图片，可点上方「上传」或在左侧贴图
              </div>
            ) : (
              <div className="grid grid-cols-2 gap-1.5">
                {sessionImages.map((att) => {
                  const selected =
                    imgOutput.source === "attachment" && imgOutput.filename === att.filename;
                  return (
                    <button
                      key={att.filename}
                      type="button"
                      onClick={() => handleBindImageAttachment(att)}
                      title={`${att.name || att.filename} · ${imageSourceBadge(att.source_role, att.turn_seq)}`}
                      className={cn(
                        "group relative aspect-square w-full overflow-hidden rounded-md bg-card transition-colors",
                        selected
                          ? "border-2 border-primary"
                          : "border border-border hover:border-input"
                      )}
                    >
                      <img
                        src={att.url || `/xcn_every_prompt/attachments/${encodeURIComponent(att.filename)}`}
                        alt={att.name || att.filename}
                        className="h-full w-full object-cover"
                      />
                      <span className="absolute inset-x-0 bottom-0 truncate bg-black/75 px-1 py-0.5 text-left text-[9.5px] leading-tight text-white/95">
                        {imageSourceBadge(att.source_role, att.turn_seq)}
                      </span>
                      {selected && (
                        <span className="absolute right-0.5 top-0.5 flex h-3.5 w-3.5 items-center justify-center rounded-full bg-primary text-primary-foreground shadow">
                          <Check className="h-2.5 w-2.5 stroke-[3]" />
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      </div>
    );
  };

  const activeExpectedType = activeOutput.kind === "image" ? "IMAGE" : "STRING";
  const activeHasTypeConflict = Boolean(
    activeCanvasPort?.wired &&
      activeCanvasPort?.type &&
      activeCanvasPort.type.toUpperCase() !== activeExpectedType
  );
  const contextTarget =
    portContextMenu && safeOutputs[portContextMenu.idx]?.id === portContextMenu.outputId
      ? {
          out: safeOutputs[portContextMenu.idx],
          idx: portContextMenu.idx,
          wired: Boolean(canvasPorts[portContextMenu.idx]?.wired),
          determinism:
            resolvedById.get(portContextMenu.outputId)?.determinism ||
            localDeterminismList[portContextMenu.idx],
        }
      : null;

  return (
    <div
      className={cn(
        "xcn-scope flex flex-col rounded-xl border border-border bg-card",
        layout === "inline"
          ? "shrink-0 overflow-hidden"
          : "min-h-0 flex-1 gap-2 overflow-hidden p-2.5",
        className
      )}
    >
      <input
        ref={imgUploadInputRef}
        type="file"
        accept="image/*"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f && activeOutput.kind === "image" && onUploadImageForOutput) {
            void onUploadImageForOutput(activeOutput.id, f);
          }
          e.target.value = "";
        }}
      />

      {layout === "inline" ? (
        /* ================= CANVAS NODE COMPACT TABBED PATCHBAY ================= */
        <>
          <div
            className={cn(
              "relative flex items-end gap-1.5 bg-background/85 px-2",
              drawerOpen ? "pt-1.5 pb-0" : "py-1.5"
            )}
          >
            {drawerOpen && (
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-x-0 bottom-0 z-0 h-px bg-border"
              />
            )}

            {/* Left / Main Zone: Switchable Output Port Tab Bar */}
            <div className="relative z-10 flex min-w-0 flex-1 items-end gap-0.5">
              {tabScroll.hasOverflow && (
                <button
                  type="button"
                  disabled={!tabScroll.canLeft}
                  onClick={() => scrollTabStrip(-1)}
                  title="向左滚动端口"
                  aria-label="向左滚动端口"
                  className={cn(
                    "inline-flex h-6 w-5 shrink-0 items-center justify-center rounded-md text-foreground/75 transition-colors hover:bg-card hover:text-foreground disabled:pointer-events-none disabled:opacity-35",
                    drawerOpen && "mb-1"
                  )}
                >
                  <ChevronLeft className="h-3.5 w-3.5" />
                </button>
              )}

              <div className="relative min-w-0 flex-1">
                {tabScroll.canLeft && (
                  <div
                    aria-hidden="true"
                    className="pointer-events-none absolute inset-y-0 left-0 z-20 w-4 bg-gradient-to-r from-[color-mix(in_oklch,var(--background)_88%,transparent)] to-transparent"
                  />
                )}
                {tabScroll.canRight && (
                  <div
                    aria-hidden="true"
                    className="pointer-events-none absolute inset-y-0 right-0 z-20 w-4 bg-gradient-to-l from-[color-mix(in_oklch,var(--background)_88%,transparent)] to-transparent"
                  />
                )}
                <div
                  ref={tabStripRef}
                  role="tablist"
                  aria-label="输出端口"
                  onScroll={updateTabScroll}
                  onWheel={(e) => {
                    const el = tabStripRef.current;
                    if (!el || el.scrollWidth <= el.clientWidth + 2) {
                      e.stopPropagation();
                      return;
                    }
                    e.preventDefault();
                    e.stopPropagation();
                    const delta = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
                    el.scrollLeft += delta;
                  }}
                  className="xcn-no-scrollbar flex min-w-0 items-end gap-0.5 overflow-x-auto"
                >
                {safeOutputs.map((out, idx) => {
                  const isSelected = out.id === activeOutput.id;
                  const isRenaming = renamingId === out.id;
                  const slot = canvasPorts[idx];
                  const wired = Boolean(slot?.wired);
                  const expectedType = out.kind === "image" ? "IMAGE" : "STRING";
                  const tabTypeConflict = Boolean(
                    wired && slot?.type && slot.type.toUpperCase() !== expectedType
                  );
                  const resolved = resolvedById.get(out.id);
                  const tabDet = resolved?.determinism || localDeterminismList[idx];
                  const imgThumb =
                    out.kind === "image" && out.source === "attachment" && out.filename
                      ? (resolved?.kind === "image" && resolved.url) ||
                        `/xcn_every_prompt/attachments/${encodeURIComponent(out.filename)}`
                      : "";

                  if (isRenaming) {
                    return (
                      <div
                        key={out.id}
                        ref={(el) => {
                          if (el) tabBtnRefs.current.set(out.id, el);
                          else tabBtnRefs.current.delete(out.id);
                        }}
                        className={cn(
                          "relative z-10 inline-flex h-7 shrink-0 items-center gap-1 border border-border bg-card px-1.5 shadow-[inset_0_2px_0_0_var(--primary)]",
                          drawerOpen ? "rounded-t-md border-b-0" : "rounded-md"
                        )}
                        onClick={(e) => e.stopPropagation()}
                        onPointerDown={(e) => e.stopPropagation()}
                      >
                        <PortDot kind={tabTypeConflict ? "warning" : out.kind} wired={wired} />
                        <input
                          autoFocus
                          value={renameDraft}
                          onFocus={(e) => e.currentTarget.select()}
                          onChange={(e) => setRenameDraft(e.target.value)}
                          onKeyDown={(e) => {
                            e.stopPropagation();
                            if (e.key === "Enter") {
                              e.preventDefault();
                              handleCommitRename(out.id);
                            } else if (e.key === "Escape") {
                              e.preventDefault();
                              setRenamingId(null);
                            }
                          }}
                          onBlur={() => handleCommitRename(out.id)}
                          aria-label="重命名输出端口"
                          className="h-5 w-24 rounded border border-primary/60 bg-background px-1.5 text-[11px] font-medium text-foreground outline-none"
                        />
                        <button
                          type="button"
                          onMouseDown={(e) => e.preventDefault()}
                          onClick={() => handleCommitRename(out.id)}
                          title="确认重命名"
                          className="inline-flex h-4 w-4 items-center justify-center rounded text-success hover:bg-accent"
                        >
                          <Check className="h-3 w-3" />
                        </button>
                      </div>
                    );
                  }

                  return (
                    <button
                      key={out.id}
                      ref={(el) => {
                        if (el) tabBtnRefs.current.set(out.id, el);
                        else tabBtnRefs.current.delete(out.id);
                      }}
                      type="button"
                      role="tab"
                      aria-selected={isSelected}
                      onClick={() => {
                        onSelectOutput(out.id);
                        if (!drawerOpen) setDrawerOpen(true);
                      }}
                      onDoubleClick={(e) => {
                        e.stopPropagation();
                        onSelectOutput(out.id);
                        startRenameOutput(out);
                      }}
                      onContextMenu={(e) => openPortContextMenu(e, out, idx)}
                      title={`端口 #${idx + 1} · ${out.name}（${out.kind === "image" ? "图片" : "文本"}${
                        tabDet ? ` · ${tabDet.label}` : ""
                      }${wired ? " · 已连线" : " · 未连线"}）\n双击重命名 · 右键更多操作`}
                      className={cn(
                        "inline-flex shrink-0 items-center gap-1.5 px-2.5 text-[11.5px] transition-colors duration-150 select-none",
                        drawerOpen
                          ? isSelected
                            ? "relative z-10 h-7 rounded-t-md border border-b-0 border-border bg-card font-semibold text-foreground shadow-[inset_0_2px_0_0_var(--primary)]"
                            : "mb-px h-[27px] rounded-t-md border border-transparent bg-transparent font-medium text-muted-foreground hover:bg-card/55 hover:text-foreground"
                          : isSelected
                          ? "h-7 rounded-md border border-input bg-card font-semibold text-foreground shadow-[inset_0_2px_0_0_var(--primary)]"
                          : "h-7 rounded-md border border-transparent bg-transparent font-medium text-muted-foreground hover:bg-card/55 hover:text-foreground"
                      )}
                    >
                      <PortDot kind={tabTypeConflict ? "warning" : out.kind} wired={wired} />
                      {imgThumb && (
                        <img
                          src={imgThumb}
                          alt=""
                          className="h-3.5 w-3.5 rounded-[3px] object-cover ring-1 ring-white/15"
                        />
                      )}
                      <span className="max-w-[104px] truncate">{out.name}</span>
                    </button>
                  );
                })}

                {extraWiredCanvasPorts.map((slot) => (
                  <Popover key={`extra_${slot.slotIndex}`}>
                    <PopoverTrigger asChild>
                      <button
                        type="button"
                        title={`画布端口 #${slot.slotIndex + 1}（${slot.name}）仍连着下游节点，当前会话尚未绑定内容`}
                        className={cn(
                          "inline-flex h-6 shrink-0 items-center gap-1.5 rounded-md border border-border bg-[color-mix(in_oklch,var(--card)_90%,var(--warning))] px-2 text-[10.5px] font-medium text-foreground hover:bg-accent",
                          drawerOpen && "mb-1"
                        )}
                      >
                        <PortDot kind="warning" wired />
                        <span className="max-w-[82px] truncate">{slot.name}</span>
                        <span className="text-[10px] text-muted-foreground">待绑定</span>
                      </button>
                    </PopoverTrigger>
                    <PopoverContent
                      container={portalContainer}
                      className="w-60 space-y-2 p-2.5 text-[11.5px]"
                      onPointerDown={(e) => e.stopPropagation()}
                    >
                      <div className="text-foreground">
                        画布端口「{slot.name}」(#{slot.slotIndex + 1}) 已连线，当前会话尚未绑定该端口。
                      </div>
                      <div className="flex justify-end gap-1.5">
                        {onAdoptExtraCanvasSlot && (
                          <Button
                            size="xs"
                            variant="default"
                            onClick={() => onAdoptExtraCanvasSlot(slot)}
                          >
                            绑定
                          </Button>
                        )}
                        {onRemoveExtraCanvasSlot && (
                          <Button
                            size="xs"
                            variant="destructive"
                            onClick={() => onRemoveExtraCanvasSlot(slot.slotIndex)}
                          >
                            移除
                          </Button>
                        )}
                      </div>
                    </PopoverContent>
                  </Popover>
                ))}
                </div>
              </div>

              {tabScroll.hasOverflow && (
                <button
                  type="button"
                  disabled={!tabScroll.canRight}
                  onClick={() => scrollTabStrip(1)}
                  title="向右滚动端口"
                  aria-label="向右滚动端口"
                  className={cn(
                    "inline-flex h-6 w-5 shrink-0 items-center justify-center rounded-md text-foreground/75 transition-colors hover:bg-card hover:text-foreground disabled:pointer-events-none disabled:opacity-35",
                    drawerOpen && "mb-1"
                  )}
                >
                  <ChevronRight className="h-3.5 w-3.5" />
                </button>
              )}

              {/* Compact + Output Popover */}
              <Popover open={addMenuOpen} onOpenChange={setAddMenuOpen}>
                <PopoverTrigger asChild>
                  <Button
                    size="xs"
                    variant="ghost"
                    title="新增输出端口（文本或图片）"
                    aria-label="新增输出端口"
                    className={cn(
                      "h-6 w-6 shrink-0 p-0 text-muted-foreground hover:bg-card hover:text-foreground",
                      drawerOpen && "mb-1"
                    )}
                  >
                    <Plus className="h-3.5 w-3.5" />
                  </Button>
                </PopoverTrigger>
                <PopoverContent
                  container={portalContainer}
                  align="end"
                  sideOffset={6}
                  onPointerDown={(e) => e.stopPropagation()}
                  className="w-44 space-y-1 p-1.5"
                >
                  <button
                    type="button"
                    onClick={() => handleAddOutput("string")}
                    className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-xs text-foreground transition-colors hover:bg-accent"
                  >
                    <PortDot kind="string" wired />
                    <Type className="h-3.5 w-3.5 text-muted-foreground" />
                    <span>新增文本端口</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => handleAddOutput("image")}
                    className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-xs text-foreground transition-colors hover:bg-accent"
                  >
                    <PortDot kind="image" wired />
                    <ImageIcon className="h-3.5 w-3.5 text-muted-foreground" />
                    <span>新增图片端口</span>
                  </button>
                </PopoverContent>
              </Popover>
            </div>

            {/* Right Utility Zone: Replay Status & Collapse */}
            <div
              className={cn(
                "relative z-10 flex shrink-0 items-center gap-1.5",
                drawerOpen && "mb-1"
              )}
            >
              <span aria-hidden="true" className="h-3.5 w-px bg-border" />
              {renderReplayOverview()}
              <Button
                size="xs"
                variant="ghost"
                onClick={() => setDrawerOpen((v) => !v)}
                title={drawerOpen ? "收起输出编辑区，留出更多聊天空间" : "展开输出编辑区"}
                className="h-6 shrink-0 px-1.5 text-[10.5px] text-muted-foreground hover:bg-card hover:text-foreground"
              >
                {drawerOpen ? (
                  <>
                    收起 <ChevronUp className="h-3 w-3" />
                  </>
                ) : (
                  <>
                    展开 <ChevronDown className="h-3 w-3" />
                  </>
                )}
              </Button>
            </div>
          </div>

          {drawerOpen && (
            <div className="flex flex-col gap-1.5 bg-card p-2">
              {activeHasTypeConflict && (
                <div className="flex items-center gap-1.5 rounded-md border border-border bg-[color-mix(in_oklch,var(--card)_88%,var(--warning))] px-2 py-1 text-[11px] text-foreground">
                  <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-warning" />
                  <span>
                    画布端口 #{activeIdx + 1} 当前连线类型与「{activeOutput.name}」不一致，请先断开或调整连线
                  </span>
                </div>
              )}
              {activeOutput.kind === "image" ? renderImageInspector() : renderStringInspector()}
            </div>
          )}
        </>
      ) : (
        /* ================= STUDIO WIDE PATCHBAY + INSPECTOR ================= */
        <>
          {/* Band 1: Header Controls */}
          <div className="flex flex-wrap items-center justify-between gap-1.5">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs font-semibold text-foreground tabular-nums">
                输出端口 ({safeOutputs.length})
              </span>
              {renderReplayOverview()}
            </div>
            <div className="flex items-center gap-1.5">
              <Button
                size="xs"
                variant="outline"
                onClick={() => handleAddOutput("string")}
                title="新增文本端口"
                className="h-6.5 px-2 text-[10.5px]"
              >
                <Plus className="h-3 w-3 text-muted-foreground" />
                文本
              </Button>
              <Button
                size="xs"
                variant="outline"
                onClick={() => handleAddOutput("image")}
                title="新增图片端口"
                className="h-6.5 px-2 text-[10.5px]"
              >
                <Plus className="h-3 w-3 text-muted-foreground" />
                图片
              </Button>
            </div>
          </div>

          {/* Band 2: Vertical 1:1 Port Rack */}
          <div className="max-h-[144px] shrink-0 space-y-1 overflow-y-auto rounded-lg border border-border bg-background p-1">
            {safeOutputs.map((out, idx) => {
              const isSelected = out.id === activeOutput.id;
              const wired = Boolean(canvasPorts[idx]?.wired);
              const resolved = resolvedById.get(out.id);

              let summary = "";
              let thumbUrl = "";
              if (out.kind === "image") {
                const rImg = resolved?.kind === "image" ? (resolved as ResolvedImageOutput) : null;
                if (out.source === "wired") {
                  summary = "连线图";
                } else if (rImg?.missing) {
                  summary = "图片缺失";
                } else if (out.source === "attachment" && out.filename) {
                  thumbUrl =
                    rImg?.url ||
                    `/xcn_every_prompt/attachments/${encodeURIComponent(out.filename)}`;
                  summary =
                    rImg?.width && rImg?.height
                      ? `${rImg.width}×${rImg.height}`
                      : imageSourceBadge(out.turn_role, out.turn_seq);
                } else {
                  summary = "待选图";
                }
              } else {
                const rStr = resolved?.kind === "string" ? (resolved as ResolvedStringOutput) : null;
                const charCnt =
                  rStr?.char_count ??
                  previewAssembledOutput(out.items || [], {
                    turns,
                    messages,
                    externalText,
                    joinMode,
                    draftPrompt,
                    allowFallback: idx === primaryStringIdx,
                  }).length;
                const capCnt = (out.items || []).filter((i) => i.type !== "separator").length;
                summary =
                  capCnt > 0 ? `${capCnt} 胶囊 · ${charCnt}字` : charCnt > 0 ? `${charCnt}字` : "空";
              }

              return (
                <div
                  key={out.id}
                  ref={(el) => {
                    if (el) tabBtnRefs.current.set(out.id, el);
                    else tabBtnRefs.current.delete(out.id);
                  }}
                  role="button"
                  tabIndex={0}
                  onClick={() => onSelectOutput(out.id)}
                  onDoubleClick={() => {
                    onSelectOutput(out.id);
                    startRenameOutput(out);
                  }}
                  onContextMenu={(e) => openPortContextMenu(e, out, idx)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      onSelectOutput(out.id);
                    }
                  }}
                  className={cn(
                    "group relative flex items-center justify-between gap-2 rounded-md border px-2 py-1.5 transition-colors duration-150",
                    isSelected
                      ? "border-border bg-accent text-foreground"
                      : "border-transparent bg-transparent text-muted-foreground hover:bg-accent/50 hover:text-foreground"
                  )}
                >
                  <div className="flex min-w-0 items-center gap-2">
                    <span className="w-3.5 shrink-0 font-mono text-[10.5px] text-muted-foreground tabular-nums">
                      {idx + 1}
                    </span>
                    <PortDot kind={out.kind} wired={wired} />
                    {out.kind === "image" ? (
                      <ImageIcon className="h-3 w-3 shrink-0 text-muted-foreground" />
                    ) : (
                      <Type className="h-3 w-3 shrink-0 text-muted-foreground" />
                    )}
                    <span className="truncate text-xs font-medium text-foreground">{out.name}</span>
                  </div>

                  <div className="flex shrink-0 items-center gap-1.5">
                    <span className="max-w-[100px] truncate text-[10.5px] text-muted-foreground tabular-nums">
                      {summary}
                    </span>
                    {thumbUrl && (
                      <img
                        src={thumbUrl}
                        alt=""
                        className="h-5 w-5 rounded object-cover ring-1 ring-border"
                      />
                    )}
                  </div>
                </div>
              );
            })}

            {extraWiredCanvasPorts.map((slot) => (
              <div
                key={`panel_extra_${slot.slotIndex}`}
                className="flex items-center justify-between gap-2 rounded-md border border-border bg-[color-mix(in_oklch,var(--card)_90%,var(--warning))] px-2 py-1.5 text-[11px]"
              >
                <div className="flex min-w-0 items-center gap-1.5 text-foreground">
                  <span className="w-4 font-mono text-[10px] text-muted-foreground tabular-nums">{slot.slotIndex + 1}</span>
                  <PortDot kind="warning" wired />
                  <span className="truncate font-medium">{slot.name}</span>
                  <span className="text-[10px] text-muted-foreground">待绑定</span>
                </div>
                <div className="flex shrink-0 items-center gap-1">
                  {onAdoptExtraCanvasSlot && (
                    <Button
                      size="xs"
                      variant="outline"
                      onClick={() => onAdoptExtraCanvasSlot(slot)}
                      className="h-6 px-2 text-[10.5px]"
                    >
                      绑定
                    </Button>
                  )}
                  {onRemoveExtraCanvasSlot && (
                    <Button
                      size="xs"
                      variant="ghost"
                      onClick={() => onRemoveExtraCanvasSlot(slot.slotIndex)}
                      className="h-6 px-1.5 text-[10.5px] text-muted-foreground hover:text-destructive"
                    >
                      移除
                    </Button>
                  )}
                </div>
              </div>
            ))}
          </div>

          {/* Band 3: Focused Output Inspector */}
          <div className="flex min-h-0 flex-1 flex-col gap-1.5 overflow-hidden border-t border-border pt-2">
            {renderInspectorHeader()}
            {activeOutput.kind === "image" ? renderImageInspector() : renderStringInspector()}
          </div>
        </>
      )}

      {/* Wired-Port Delete Confirmation Popover (for inline tabs & context menu) */}
      <Popover
        open={
          confirmDeleteIdx !== null &&
          (layout === "inline" || confirmDeleteIdx !== activeIdx)
        }
        onOpenChange={(open) => {
          if (!open) setConfirmDeleteIdx(null);
        }}
      >
        <PopoverAnchor virtualRef={deleteAnchorRef} />
        <PopoverContent
          container={portalContainer}
          align="start"
          side="bottom"
          sideOffset={6}
          className="w-60 space-y-2 p-2.5"
          onPointerDown={(e) => e.stopPropagation()}
        >
          {confirmDeleteIdx !== null && safeOutputs[confirmDeleteIdx] && (
            <>
              <div className="flex items-start gap-1.5 text-[11.5px] text-foreground">
                <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-warning" />
                <span>
                  端口「{safeOutputs[confirmDeleteIdx].name}」在画布上已连线，移除将断开下游连接，确认移除？
                </span>
              </div>
              <div className="flex justify-end gap-1.5">
                <Button size="xs" variant="ghost" onClick={() => setConfirmDeleteIdx(null)}>
                  取消
                </Button>
                <Button
                  size="xs"
                  variant="destructive"
                  onClick={() => executeDeleteOutput(confirmDeleteIdx)}
                >
                  确认移除
                </Button>
              </div>
            </>
          )}
        </PopoverContent>
      </Popover>

      {/* Clear-Output Confirmation Popover (for right-clicking an inactive port tab or collapsed drawer) */}
      <Popover
        open={
          confirmClearId !== null &&
          (confirmClearId !== activeOutput.id || (layout === "inline" && !drawerOpen))
        }
        onOpenChange={(open) => {
          if (!open) setConfirmClearId(null);
        }}
      >
        <PopoverAnchor virtualRef={clearAnchorRef} />
        <PopoverContent
          container={portalContainer}
          align="start"
          side="bottom"
          sideOffset={6}
          className="w-64 space-y-2 p-2.5"
          onPointerDown={(e) => e.stopPropagation()}
          onKeyDown={(e) => e.stopPropagation()}
        >
          {(() => {
            const target = confirmClearId ? safeOutputs.find((o) => o.id === confirmClearId) : null;
            if (!target || target.kind !== "string") return null;
            return (
              <>
                <div className="flex items-start gap-1.5 text-[11.5px] text-foreground">
                  <AlertTriangle aria-hidden="true" className="mt-0.5 h-3.5 w-3.5 shrink-0 text-warning" />
                  <span>
                    确认清空端口「{target.name}」的 {(target.items || []).length} 个输出胶囊？清空后可点击「撤销」还原上一轮。
                  </span>
                </div>
                <div className="flex justify-end gap-1.5">
                  <Button
                    type="button"
                    size="xs"
                    variant="ghost"
                    autoFocus
                    onClick={() => setConfirmClearId(null)}
                  >
                    取消
                  </Button>
                  <Button
                    type="button"
                    size="xs"
                    variant="destructive"
                    onClick={() => executeClearOutputItems(target.id)}
                  >
                    确认清空
                  </Button>
                </div>
              </>
            );
          })()}
        </PopoverContent>
      </Popover>

      {/* Right-Click Context Menu for Output Port Tabs */}
      {portContextMenu &&
        contextTarget &&
        typeof document !== "undefined" &&
        createPortal(
          <div
            ref={contextMenuRef}
            role="menu"
            style={{ left: portContextMenu.x, top: portContextMenu.y }}
            onPointerDown={(e) => e.stopPropagation()}
            onContextMenu={(e) => {
              e.preventDefault();
              e.stopPropagation();
            }}
            className="xcn-scope fixed z-[2147483150] w-52 rounded-lg border border-border bg-popover p-1 text-popover-foreground shadow-[0_12px_32px_rgba(0,0,0,0.52)] pointer-events-auto"
          >
            <div className="px-2 py-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="flex min-w-0 items-center gap-1.5 text-xs font-semibold text-foreground">
                  <PortDot kind={contextTarget.out.kind} wired={contextTarget.wired} />
                  <span className="truncate">{contextTarget.out.name}</span>
                </span>
                <span className="shrink-0 text-[10px] text-muted-foreground tabular-nums">
                  {contextTarget.out.kind === "image" ? "图片" : "文本"} #{contextTarget.idx + 1}
                </span>
              </div>
              <div className="mt-0.5 flex items-center gap-1.5 text-[10.5px] text-muted-foreground">
                {contextTarget.determinism && (
                  <>
                    <span
                      aria-hidden="true"
                      className={cn(
                        "h-1.5 w-1.5 rounded-full",
                        contextTarget.determinism.status === "replay"
                          ? "bg-warning"
                          : contextTarget.determinism.status === "wired"
                          ? "bg-info"
                          : "bg-success"
                      )}
                    />
                    <span>{contextTarget.determinism.label}</span>
                    <span>·</span>
                  </>
                )}
                <span>{contextTarget.wired ? "已连线" : "未连线"}</span>
              </div>
            </div>

            <div className="my-1 h-px bg-border" />

            <button
              type="button"
              role="menuitem"
              onClick={() => {
                onSelectOutput(contextTarget.out.id);
                startRenameOutput(contextTarget.out);
              }}
              className="flex w-full items-center justify-between gap-2 rounded-md px-2 py-1.5 text-left text-xs text-foreground transition-colors hover:bg-accent"
            >
              <span className="inline-flex items-center gap-2">
                <Pencil className="h-3.5 w-3.5 text-muted-foreground" />
                <span>重命名端口</span>
              </span>
              <span className="text-[10px] text-muted-foreground">双击</span>
            </button>

            {contextTarget.out.kind === "string" && (
              <button
                type="button"
                role="menuitem"
                onClick={() => {
                  setPortContextMenu(null);
                  handleCopyOutputText(contextTarget.out, contextTarget.idx);
                }}
                className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-xs text-foreground transition-colors hover:bg-accent"
              >
                <Copy className="h-3.5 w-3.5 text-muted-foreground" />
                <span>复制输出文本</span>
              </button>
            )}

            {contextTarget.out.kind === "string" &&
              (contextTarget.out.items || []).length > 0 && (
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    const targetId = contextTarget.out.id;
                    const anchor = tabBtnRefs.current.get(targetId) || null;
                    setPortContextMenu(null);
                    requestClearOutputItems(targetId, anchor);
                  }}
                  className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-xs text-foreground transition-colors hover:bg-accent"
                >
                  <X className="h-3.5 w-3.5 text-muted-foreground" />
                  <span>清空端口胶囊</span>
                </button>
              )}

            {contextTarget.out.kind === "image" && contextTarget.out.source !== "unbound" && (
              <button
                type="button"
                role="menuitem"
                onClick={() => {
                  setPortContextMenu(null);
                  handleClearImageForOutput(contextTarget.out.id);
                }}
                className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-xs text-foreground transition-colors hover:bg-accent"
              >
                <X className="h-3.5 w-3.5 text-muted-foreground" />
                <span>解除图片绑定</span>
              </button>
            )}

            {contextTarget.idx > 0 && (
              <>
                <div className="my-1 h-px bg-border" />
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    const targetIdx = contextTarget.idx;
                    const anchor = tabBtnRefs.current.get(contextTarget.out.id) || null;
                    setPortContextMenu(null);
                    requestDeleteOutput(targetIdx, anchor);
                  }}
                  className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-xs text-destructive transition-colors hover:bg-destructive/15"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  <span>删除端口</span>
                </button>
              </>
            )}
          </div>,
          portalContainer || document.body
        )}

      {/* Fixed Text / Highlighted Snippet Capsule Editor Popover */}
      <Popover open={editorOpen} onOpenChange={setEditorOpen}>
        <PopoverAnchor virtualRef={editorAnchorRef} />
        <PopoverContent
          container={portalContainer}
          align={layout === "panel" ? "end" : "start"}
          collisionPadding={12}
          side="bottom"
          sideOffset={6}
          onPointerDown={(e) => e.stopPropagation()}
          onKeyDown={(e) => e.stopPropagation()}
          onWheel={(e) => e.stopPropagation()}
          className="w-[min(360px,90vw)] space-y-2 p-3"
        >
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-semibold text-foreground">
              {editingItem?.source_message_id !== undefined ||
              editingItem?.source_turn_id !== undefined
                ? "编辑划词摘录"
                : editingItem
                ? "编辑固定文本"
                : "新增固定文本"}
            </span>
            {editingItem?.source_seq !== undefined && (
              <span className="text-[10.5px] text-muted-foreground">
                来自 #{editingItem.source_seq}
              </span>
            )}
          </div>
          <Input
            value={editorLabel}
            onChange={(e) => setEditorLabel(e.target.value)}
            placeholder="胶囊短名（如：画质前缀 / 光影摘录）"
            className="h-7 text-xs"
          />
          <Textarea
            value={editorContent}
            onChange={(e) => setEditorContent(e.target.value)}
            onKeyDown={(e) => {
              e.stopPropagation();
              if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
                e.preventDefault();
                commitTextEditor();
              } else if (e.key === "Escape") {
                e.preventDefault();
                setEditorOpen(false);
              }
            }}
            placeholder="输入要拼入当前文本端口的内容"
            className="min-h-[78px] font-mono text-xs"
          />
          <div className="flex justify-end gap-1.5">
            <Button size="xs" variant="outline" onClick={() => setEditorOpen(false)}>
              取消
            </Button>
            <Button size="xs" variant="default" onClick={commitTextEditor}>
              {editingItem ? "保存修改" : "加入当前端口"}
            </Button>
          </div>
        </PopoverContent>
      </Popover>

      {/* Lightbox Image Preview Overlay (portaled to unscaled viewport root) */}
      {lightboxUrl &&
        typeof document !== "undefined" &&
        createPortal(
          <div
            role="dialog"
            aria-modal="true"
            onClick={() => setLightboxUrl(null)}
            onKeyDown={(e) => {
              if (e.key === "Escape") setLightboxUrl(null);
            }}
            onPointerDown={(e) => e.stopPropagation()}
            className="xcn-scope fixed inset-0 z-[2147483200] flex items-center justify-center bg-black/80 p-6 backdrop-blur-xs pointer-events-auto"
          >
            <div
              onClick={(e) => e.stopPropagation()}
              className="relative flex max-h-[90vh] max-w-[90vw] flex-col overflow-hidden rounded-xl border border-border bg-card shadow-[0_18px_56px_rgba(0,0,0,0.56)]"
            >
              <div className="flex items-center justify-between gap-4 border-b border-border px-3 py-2 text-xs text-foreground">
                <span className="truncate font-medium">{lightboxTitle || "图片预览"}</span>
                <div className="flex shrink-0 items-center gap-1">
                  {lightboxCopyTarget && (
                    <>
                      <Button
                        size="xs"
                        variant="ghost"
                        aria-label="复制图片"
                        title="复制图片（不含多余生成信息，含 XCN 插件标识）"
                        onClick={() => void copyPluginImage(lightboxCopyTarget, { includeMetadata: false })}
                        className="h-6 w-6 p-0"
                      >
                        <Copy className="h-3.5 w-3.5" />
                      </Button>
                      <Button
                        size="xs"
                        variant="ghost"
                        aria-label="复制并携带生成信息"
                        title="复制并携带生成信息（含 ComfyUI 元数据与 XCN 插件标识）"
                        onClick={() => void copyPluginImage(lightboxCopyTarget, { includeMetadata: true })}
                        className="h-6 w-6 p-0"
                      >
                        <FileCode2 className="h-3.5 w-3.5" />
                      </Button>
                    </>
                  )}
                  <a
                    href={lightboxUrl}
                    target="_blank"
                    rel="noreferrer"
                    aria-label="新标签页打开"
                    title="新标签页打开原图"
                    className="inline-flex h-6 w-6 items-center justify-center rounded-md text-foreground hover:bg-accent"
                  >
                    <ExternalLink className="h-3.5 w-3.5" />
                  </a>
                  <Button
                    size="xs"
                    variant="ghost"
                    onClick={() => setLightboxUrl(null)}
                    className="h-6 w-6 p-0"
                  >
                    <X className="h-3.5 w-3.5" />
                  </Button>
                </div>
              </div>
              <div className="flex items-center justify-center bg-background p-3">
                <img
                  src={lightboxUrl}
                  alt={lightboxTitle}
                  title={lightboxCopyTarget ? "点击复制图片（含 XCN 插件标识）" : undefined}
                  onClick={() => {
                    if (lightboxCopyTarget) {
                      void copyPluginImage(lightboxCopyTarget, { includeMetadata: false });
                    }
                  }}
                  className={cn(
                    "max-h-[78vh] max-w-[84vw] rounded object-contain",
                    lightboxCopyTarget && "cursor-pointer"
                  )}
                />
              </div>
            </div>
          </div>,
          portalContainer || document.body
        )}
    </div>
  );
};
