import * as React from "react";
import { createRoot, type Root } from "react-dom/client";
import {
  Check,
  ChevronLeft,
  ChevronRight,
  Copy,
  ExternalLink,
  FileCode2,
  Loader2,
  Maximize2,
  Minus,
  Plus,
  X,
} from "lucide-react";
import {
  copyPluginImage,
  inferImageCopyTargetFromUrl,
  type ImageCopyTarget,
} from "@/lib/image-copy";
import { showToast } from "@/lib/api";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

export interface ImagePreviewItem {
  url: string;
  title?: string;
  subtitle?: string;
  width?: number | null;
  height?: number | null;
  copyTarget?: ImageCopyTarget | null;
}

export interface OpenImagePreviewOptions {
  items: ImagePreviewItem[];
  initialIndex?: number;
}

interface PreviewStoreState {
  open: boolean;
  openSeq: number;
  items: ImagePreviewItem[];
  index: number;
}

const MIN_SCALE = 0.1;
const MAX_SCALE = 8;
const ZOOM_BUTTON_STEP = 1.25;
const STAGE_PADDING = 48;

function clamp(val: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, val));
}

function computeFitScale(
  stageW: number,
  stageH: number,
  natW: number,
  natH: number,
  capAtOne: boolean
): number {
  if (stageW <= 0 || stageH <= 0 || natW <= 0 || natH <= 0) return 1;
  const availW = Math.max(64, stageW - STAGE_PADDING);
  const availH = Math.max(64, stageH - STAGE_PADDING);
  const raw = Math.min(availW / natW, availH / natH);
  return clamp(capAtOne ? Math.min(raw, 1) : raw, MIN_SCALE, MAX_SCALE);
}

// =========================================================================
// Singleton Store + Top-Layer <dialog> Host
// =========================================================================

const PREVIEW_HOST_ID = "xcn-every-prompt-image-preview-host";
let _previewHost: HTMLDivElement | null = null;
let _previewRoot: Root | null = null;
let _storeState: PreviewStoreState = {
  open: false,
  openSeq: 0,
  items: [],
  index: 0,
};
const _listeners = new Set<() => void>();

function emitStore() {
  for (const fn of _listeners) fn();
}

function subscribeStore(listener: () => void): () => void {
  _listeners.add(listener);
  return () => {
    _listeners.delete(listener);
  };
}

function getStoreSnapshot(): PreviewStoreState {
  return _storeState;
}

function ensurePreviewHostMounted(): void {
  if (typeof document === "undefined") return;
  if (!_previewHost || !document.body.contains(_previewHost)) {
    const existing = document.getElementById(PREVIEW_HOST_ID) as HTMLDivElement | null;
    _previewHost = existing || document.createElement("div");
    _previewHost.id = PREVIEW_HOST_ID;
    if (!_previewHost.parentElement) {
      document.body.appendChild(_previewHost);
    }
    _previewRoot = createRoot(_previewHost);
    _previewRoot.render(<ImagePreviewDialog />);
  }
}

export function openImagePreview(itemOrOptions: ImagePreviewItem | OpenImagePreviewOptions): void {
  ensurePreviewHostMounted();
  const isMulti = "items" in itemOrOptions;
  const rawItems = isMulti ? itemOrOptions.items : [itemOrOptions];
  const validItems = rawItems.filter((it) => Boolean(it && String(it.url || "").trim()));
  if (validItems.length === 0) return;

  const rawIdx = isMulti ? Number(itemOrOptions.initialIndex ?? 0) : 0;
  const safeIdx = Math.max(0, Math.min(validItems.length - 1, Number.isFinite(rawIdx) ? rawIdx : 0));

  _storeState = {
    open: true,
    openSeq: _storeState.openSeq + 1,
    items: validItems,
    index: safeIdx,
  };
  emitStore();
}

export function closeImagePreview(): void {
  if (!_storeState.open) return;
  _storeState = {
    ..._storeState,
    open: false,
  };
  emitStore();
}

function setPreviewIndex(nextIndex: number): void {
  if (!_storeState.open || _storeState.items.length <= 1) return;
  const len = _storeState.items.length;
  const wrapped = ((nextIndex % len) + len) % len;
  if (wrapped === _storeState.index) return;
  _storeState = {
    ..._storeState,
    index: wrapped,
  };
  emitStore();
}

// =========================================================================
// Interactive 90vw × 90vh Image Preview Modal Component
// =========================================================================

const ImagePreviewDialog: React.FC = () => {
  const state = React.useSyncExternalStore(subscribeStore, getStoreSnapshot, getStoreSnapshot);
  const dialogRef = React.useRef<HTMLDialogElement | null>(null);
  const stageRef = React.useRef<HTMLDivElement | null>(null);

  const currentItem = state.items[state.index] || null;
  const hasMultiple = state.items.length > 1;
  const effectiveCopyTarget = React.useMemo<ImageCopyTarget | null>(() => {
    if (!currentItem) return null;
    return currentItem.copyTarget ?? inferImageCopyTargetFromUrl(currentItem.url);
  }, [currentItem]);

  const [stageSize, setStageSize] = React.useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const [natSize, setNatSize] = React.useState<{ w: number; h: number } | null>(null);
  const [loadStatus, setLoadStatus] = React.useState<"loading" | "ready" | "error">("loading");
  const [scale, setScale] = React.useState<number>(1);
  const [offset, setOffset] = React.useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [isDragging, setIsDragging] = React.useState(false);

  const [copyBusy, setCopyBusy] = React.useState<"clean" | "full" | null>(null);
  const [copiedMode, setCopiedMode] = React.useState<"clean" | "full" | null>(null);

  const scaleRef = React.useRef(scale);
  const offsetRef = React.useRef(offset);
  const hasUserTransformedRef = React.useRef(false);
  const dragStateRef = React.useRef<{
    pointerId: number;
    startX: number;
    startY: number;
    startTx: number;
    startTy: number;
  } | null>(null);
  const backdropDownOutsideRef = React.useRef(false);
  const copyTimerRef = React.useRef<number | null>(null);

  scaleRef.current = scale;
  offsetRef.current = offset;

  React.useEffect(() => {
    return () => {
      if (copyTimerRef.current != null) window.clearTimeout(copyTimerRef.current);
    };
  }, []);

  // Open / close native top-layer <dialog>
  React.useEffect(() => {
    const el = dialogRef.current;
    if (!el) return;
    if (state.open) {
      if (!el.open) {
        el.showModal();
      }
      el.focus({ preventScroll: true });
    } else if (el.open) {
      el.close();
    }
  }, [state.open, state.openSeq]);

  // Measure preview stage size dynamically
  React.useEffect(() => {
    const stage = stageRef.current;
    if (!stage || !state.open) return;
    const updateSize = () => {
      const rect = stage.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        setStageSize((prev) =>
          Math.abs(prev.w - rect.width) < 1 && Math.abs(prev.h - rect.height) < 1
            ? prev
            : { w: rect.width, h: rect.height }
        );
      }
    };
    updateSize();
    const ro = new ResizeObserver(updateSize);
    ro.observe(stage);
    return () => ro.disconnect();
  }, [state.open]);

  // Reset per-image state when active image changes
  React.useEffect(() => {
    if (!state.open || !currentItem) return;
    hasUserTransformedRef.current = false;
    setOffset({ x: 0, y: 0 });
    setScale(1);
    setLoadStatus("loading");
    setCopiedMode(null);
    if (currentItem.width && currentItem.height && currentItem.width > 0 && currentItem.height > 0) {
      setNatSize({ w: currentItem.width, h: currentItem.height });
    } else {
      setNatSize(null);
    }
  }, [state.open, state.openSeq, state.index, currentItem?.url]);

  // Auto-fit newly loaded image (and keep fitted on resize if user hasn't zoomed/panned)
  React.useEffect(() => {
    if (!state.open || !natSize || stageSize.w <= 0 || stageSize.h <= 0) return;
    if (hasUserTransformedRef.current) return;
    const fit = computeFitScale(stageSize.w, stageSize.h, natSize.w, natSize.h, true);
    setScale(fit);
    setOffset({ x: 0, y: 0 });
  }, [state.open, natSize, stageSize]);

  const zoomAtClientPoint = React.useCallback(
    (nextScaleRaw: number, clientX?: number, clientY?: number) => {
      const nextScale = clamp(nextScaleRaw, MIN_SCALE, MAX_SCALE);
      const curScale = scaleRef.current;
      const curOffset = offsetRef.current;
      hasUserTransformedRef.current = true;

      if (
        clientX === undefined ||
        clientY === undefined ||
        !stageRef.current ||
        Math.abs(nextScale - curScale) < 1e-5
      ) {
        setScale(nextScale);
        return;
      }

      const rect = stageRef.current.getBoundingClientRect();
      const px = clientX - (rect.left + rect.width / 2);
      const py = clientY - (rect.top + rect.height / 2);
      const ix = (px - curOffset.x) / curScale;
      const iy = (py - curOffset.y) / curScale;
      setScale(nextScale);
      setOffset({
        x: px - ix * nextScale,
        y: py - iy * nextScale,
      });
    },
    []
  );

  const handleFitView = React.useCallback(() => {
    hasUserTransformedRef.current = false;
    if (natSize && stageSize.w > 0 && stageSize.h > 0) {
      setScale(computeFitScale(stageSize.w, stageSize.h, natSize.w, natSize.h, false));
    } else {
      setScale(1);
    }
    setOffset({ x: 0, y: 0 });
  }, [natSize, stageSize]);

  const handleActualSize = React.useCallback(() => {
    hasUserTransformedRef.current = true;
    setScale(1);
    setOffset({ x: 0, y: 0 });
  }, []);

  const handleCopyCurrent = React.useCallback(
    async (includeMetadata: boolean) => {
      if (!currentItem || copyBusy) return;
      const mode: "clean" | "full" = includeMetadata ? "full" : "clean";
      if (!effectiveCopyTarget) {
        showToast("当前图片不支持通过插件复制", true);
        return;
      }
      setCopyBusy(mode);
      try {
        const res = await copyPluginImage(effectiveCopyTarget, { includeMetadata });
        if (res.ok) {
          setCopiedMode(mode);
          if (copyTimerRef.current != null) window.clearTimeout(copyTimerRef.current);
          copyTimerRef.current = window.setTimeout(() => setCopiedMode(null), 1600);
        }
      } finally {
        setCopyBusy(null);
      }
    },
    [currentItem, effectiveCopyTarget, copyBusy]
  );

  // Non-passive wheel zoom centered on cursor
  React.useEffect(() => {
    const stage = stageRef.current;
    if (!stage || !state.open) return;

    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      e.stopPropagation();
      const clampedDelta = Math.max(-180, Math.min(180, e.deltaY));
      const factor = Math.exp(-clampedDelta * 0.0022);
      zoomAtClientPoint(scaleRef.current * factor, e.clientX, e.clientY);
    };

    stage.addEventListener("wheel", onWheel, { passive: false });
    return () => stage.removeEventListener("wheel", onWheel);
  }, [state.open, zoomAtClientPoint]);

  // Global capture-phase keyboard shortcuts while preview dialog is open:
  // ESC closes preview, Ctrl+C copies clean image (no generation metadata + XCN plugin metadata),
  // +/-/0/1 zoom controls, Left/Right gallery navigation.
  React.useEffect(() => {
    if (!state.open) return;

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        closeImagePreview();
        return;
      }

      if (
        (e.ctrlKey || e.metaKey) &&
        !e.altKey &&
        !e.shiftKey &&
        e.key.toLowerCase() === "c"
      ) {
        const selText = window.getSelection()?.toString()?.trim() || "";
        if (!selText) {
          e.preventDefault();
          e.stopPropagation();
          void handleCopyCurrent(false);
        }
        return;
      }

      if (e.ctrlKey || e.metaKey || e.altKey) return;

      if (e.key === "+" || e.key === "=") {
        e.preventDefault();
        e.stopPropagation();
        zoomAtClientPoint(scaleRef.current * ZOOM_BUTTON_STEP);
      } else if (e.key === "-" || e.key === "_") {
        e.preventDefault();
        e.stopPropagation();
        zoomAtClientPoint(scaleRef.current / ZOOM_BUTTON_STEP);
      } else if (e.key === "0") {
        e.preventDefault();
        e.stopPropagation();
        handleFitView();
      } else if (e.key === "1") {
        e.preventDefault();
        e.stopPropagation();
        handleActualSize();
      } else if (e.key === "ArrowLeft" && hasMultiple) {
        e.preventDefault();
        e.stopPropagation();
        setPreviewIndex(state.index - 1);
      } else if (e.key === "ArrowRight" && hasMultiple) {
        e.preventDefault();
        e.stopPropagation();
        setPreviewIndex(state.index + 1);
      }
    };

    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [
    state.open,
    state.index,
    hasMultiple,
    handleCopyCurrent,
    zoomAtClientPoint,
    handleFitView,
    handleActualSize,
  ]);

  const handleStagePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    // Ignore pointerdown initiated on floating controls / buttons inside the stage
    if ((e.target as HTMLElement)?.closest("button, a")) return;
    e.preventDefault();
    e.stopPropagation();
    e.currentTarget.setPointerCapture(e.pointerId);
    dragStateRef.current = {
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      startTx: offsetRef.current.x,
      startTy: offsetRef.current.y,
    };
    setIsDragging(true);
  };

  const handleStagePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragStateRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    const dx = e.clientX - drag.startX;
    const dy = e.clientY - drag.startY;
    if (Math.abs(dx) > 2 || Math.abs(dy) > 2) {
      hasUserTransformedRef.current = true;
    }
    setOffset({
      x: drag.startTx + dx,
      y: drag.startTy + dy,
    });
  };

  const endStageDrag = (e: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragStateRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    dragStateRef.current = null;
    setIsDragging(false);
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  const handleStageDoubleClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if ((e.target as HTMLElement)?.closest("button, a")) return;
    if (!natSize || stageSize.w <= 0 || stageSize.h <= 0) return;
    const fitScale = computeFitScale(stageSize.w, stageSize.h, natSize.w, natSize.h, true);
    const isNearFit = Math.abs(scaleRef.current - fitScale) < 0.06;
    if (isNearFit) {
      const targetScale = fitScale < 0.92 ? 1 : 2;
      zoomAtClientPoint(targetScale, e.clientX, e.clientY);
    } else {
      hasUserTransformedRef.current = false;
      setScale(fitScale);
      setOffset({ x: 0, y: 0 });
    }
  };

  const isPointerOutsideDialog = (e: React.PointerEvent<HTMLDialogElement>): boolean => {
    const el = dialogRef.current;
    if (!el) return false;
    const r = el.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  };

  const zoomPercent = Math.round(scale * 100);
  const displayTitle = currentItem?.title || "图片预览";
  const displayDims = natSize ? `${natSize.w}×${natSize.h}` : "";

  return (
    <dialog
      ref={dialogRef}
      tabIndex={-1}
      aria-label={displayTitle}
      className="xcn-image-preview-dialog xcn-scope"
      onCancel={(e) => {
        e.preventDefault();
        closeImagePreview();
      }}
      onClose={() => {
        if (_storeState.open) closeImagePreview();
      }}
      onPointerDown={(e) => {
        e.stopPropagation();
        backdropDownOutsideRef.current = e.target === dialogRef.current && isPointerOutsideDialog(e);
      }}
      onPointerUp={(e) => {
        e.stopPropagation();
        if (backdropDownOutsideRef.current && isPointerOutsideDialog(e)) {
          backdropDownOutsideRef.current = false;
          closeImagePreview();
          return;
        }
        backdropDownOutsideRef.current = false;
      }}
      onKeyDown={(e) => e.stopPropagation()}
      onKeyUp={(e) => e.stopPropagation()}
      onKeyPress={(e) => e.stopPropagation()}
      onWheel={(e) => e.stopPropagation()}
    >
      {state.open && currentItem && (
        <>
          {/* Top Bar */}
          <div className="flex h-11 shrink-0 items-center justify-between gap-3 border-b border-border bg-card px-3.5">
            <div className="flex min-w-0 items-center gap-2.5">
              <span className="truncate text-xs font-medium text-foreground" title={displayTitle}>
                {displayTitle}
              </span>
              {currentItem.subtitle && (
                <span
                  className="hidden truncate text-[11px] text-muted-foreground sm:inline"
                  title={currentItem.subtitle}
                >
                  {currentItem.subtitle}
                </span>
              )}
              {displayDims && (
                <span className="shrink-0 rounded bg-secondary px-1.5 py-0.5 font-mono text-[10.5px] text-muted-foreground tabular-nums">
                  {displayDims}
                </span>
              )}
              {hasMultiple && (
                <span className="shrink-0 font-mono text-[11px] text-muted-foreground tabular-nums">
                  {state.index + 1} / {state.items.length}
                </span>
              )}
            </div>

            <div className="flex shrink-0 items-center gap-1.5">
              {effectiveCopyTarget && (
                <>
                  <Button
                    size="xs"
                    variant={copiedMode === "clean" ? "secondary" : "outline"}
                    disabled={Boolean(copyBusy)}
                    onClick={() => void handleCopyCurrent(false)}
                    title="复制图片（已去除生成信息，含 XCN 插件标识 · Ctrl+C）"
                    className={cn(
                      "h-7 gap-1.5 px-2.5 text-[11px]",
                      copiedMode === "clean" && "border-success/50 text-success"
                    )}
                  >
                    {copyBusy === "clean" ? (
                      <Loader2 className="h-3.5 w-3.5 motion-safe:animate-spin" />
                    ) : copiedMode === "clean" ? (
                      <Check className="h-3.5 w-3.5" />
                    ) : (
                      <Copy className="h-3.5 w-3.5" />
                    )}
                    <span>{copiedMode === "clean" ? "已复制" : "复制"}</span>
                    <kbd className="hidden rounded border border-border/80 bg-background/80 px-1 py-0 font-mono text-[9.5px] text-muted-foreground sm:inline">
                      Ctrl+C
                    </kbd>
                  </Button>
                  <Button
                    size="icon"
                    variant={copiedMode === "full" ? "secondary" : "ghost"}
                    disabled={Boolean(copyBusy)}
                    aria-label="复制并携带生成信息"
                    title="复制并携带生成信息（含 ComfyUI 元数据与 XCN 插件标识）"
                    onClick={() => void handleCopyCurrent(true)}
                    className={cn(
                      "h-7 w-7",
                      copiedMode === "full" && "text-success"
                    )}
                  >
                    {copyBusy === "full" ? (
                      <Loader2 className="h-3.5 w-3.5 motion-safe:animate-spin" />
                    ) : copiedMode === "full" ? (
                      <Check className="h-3.5 w-3.5" />
                    ) : (
                      <FileCode2 className="h-3.5 w-3.5" />
                    )}
                  </Button>
                </>
              )}

              <a
                href={currentItem.url}
                target="_blank"
                rel="noreferrer"
                aria-label="新标签页打开原图"
                title="新标签页打开原图"
                className="inline-flex h-7 w-7 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-accent hover:text-foreground"
              >
                <ExternalLink className="h-3.5 w-3.5" />
              </a>

              <div className="mx-0.5 h-4 w-px bg-border" aria-hidden="true" />

              <Button
                size="icon"
                variant="ghost"
                aria-label="关闭预览"
                title="关闭预览 (Esc)"
                onClick={closeImagePreview}
                className="h-7 w-7 text-muted-foreground hover:text-foreground"
              >
                <X className="h-4 w-4" />
              </Button>
            </div>
          </div>

          {/* Interactive Pan & Zoom Darkroom Stage */}
          <div
            ref={stageRef}
            onPointerDown={handleStagePointerDown}
            onPointerMove={handleStagePointerMove}
            onPointerUp={endStageDrag}
            onPointerCancel={endStageDrag}
            onDoubleClick={handleStageDoubleClick}
            className={cn(
              "relative flex min-h-0 flex-1 items-center justify-center overflow-hidden bg-[#090A0D] select-none touch-none",
              isDragging ? "cursor-grabbing" : "cursor-grab"
            )}
          >
            {loadStatus === "loading" && (
              <div className="pointer-events-none absolute inset-0 flex items-center justify-center text-muted-foreground">
                <Loader2 className="h-6 w-6 motion-safe:animate-spin" />
              </div>
            )}

            {loadStatus === "error" ? (
              <div className="flex flex-col items-center gap-2 text-xs text-muted-foreground">
                <span>图片加载失败</span>
                <a
                  href={currentItem.url}
                  target="_blank"
                  rel="noreferrer"
                  className="text-primary underline-offset-4 hover:underline"
                >
                  尝试在新标签页打开
                </a>
              </div>
            ) : (
              <img
                key={`${state.openSeq}_${state.index}_${currentItem.url}`}
                ref={(el) => {
                  if (el && el.complete && el.naturalWidth > 0) {
                    setNatSize((prev) =>
                      prev && prev.w === el.naturalWidth && prev.h === el.naturalHeight
                        ? prev
                        : { w: el.naturalWidth, h: el.naturalHeight }
                    );
                    setLoadStatus((prev) => (prev === "ready" ? prev : "ready"));
                  }
                }}
                src={currentItem.url}
                alt={displayTitle}
                draggable={false}
                onLoad={(e) => {
                  const nw = e.currentTarget.naturalWidth;
                  const nh = e.currentTarget.naturalHeight;
                  if (nw > 0 && nh > 0) {
                    setNatSize({ w: nw, h: nh });
                  }
                  setLoadStatus("ready");
                }}
                onError={() => setLoadStatus("error")}
                style={{
                  width: natSize ? `${natSize.w}px` : undefined,
                  height: natSize ? `${natSize.h}px` : undefined,
                  maxWidth: natSize ? "none" : "100%",
                  maxHeight: natSize ? "none" : "100%",
                  transform: `translate3d(${offset.x}px, ${offset.y}px, 0) scale(${scale})`,
                  transformOrigin: "center center",
                }}
                className={cn(
                  "xcn-preview-checkerboard shrink-0 rounded-[2px] shadow-[0_12px_40px_rgba(0,0,0,0.6)] will-change-transform",
                  loadStatus === "ready" ? "opacity-100" : "opacity-0"
                )}
              />
            )}

            {/* Gallery Prev / Next Controls (only when previewing multi-image set) */}
            {hasMultiple && (
              <>
                <button
                  type="button"
                  aria-label="上一张"
                  title="上一张 (←)"
                  onClick={(e) => {
                    e.stopPropagation();
                    setPreviewIndex(state.index - 1);
                  }}
                  className="absolute left-3 top-1/2 flex h-9 w-9 -translate-y-1/2 items-center justify-center rounded-full border border-border/80 bg-card/85 text-foreground shadow-lg backdrop-blur-sm transition-colors hover:bg-accent"
                >
                  <ChevronLeft className="h-5 w-5" />
                </button>
                <button
                  type="button"
                  aria-label="下一张"
                  title="下一张 (→)"
                  onClick={(e) => {
                    e.stopPropagation();
                    setPreviewIndex(state.index + 1);
                  }}
                  className="absolute right-3 top-1/2 flex h-9 w-9 -translate-y-1/2 items-center justify-center rounded-full border border-border/80 bg-card/85 text-foreground shadow-lg backdrop-blur-sm transition-colors hover:bg-accent"
                >
                  <ChevronRight className="h-5 w-5" />
                </button>
              </>
            )}
          </div>

          {/* Dedicated Bottom Control Bar (Zero overlap with image stage) */}
          <div className="flex h-10 shrink-0 items-center justify-between gap-3 border-t border-border bg-card px-3.5 text-[11px] text-foreground">
            <span className="hidden select-none whitespace-nowrap text-[10.5px] text-muted-foreground sm:inline">
              滚轮缩放 · 拖拽移动 · 双击切换
            </span>

            <div className="mx-auto flex items-center gap-1 sm:mx-0">
              <Button
                size="icon"
                variant="ghost"
                aria-label="缩小"
                title="缩小 (-)"
                disabled={scale <= MIN_SCALE + 0.001}
                onClick={() => zoomAtClientPoint(scaleRef.current / ZOOM_BUTTON_STEP)}
                className="h-6 w-6 text-muted-foreground hover:text-foreground"
              >
                <Minus className="h-3.5 w-3.5" />
              </Button>
              <button
                type="button"
                onClick={handleFitView}
                title="适应窗口 (0)"
                className="h-6 min-w-[46px] rounded px-1 text-center font-mono text-[11px] text-foreground tabular-nums transition-colors hover:bg-accent"
              >
                {zoomPercent}%
              </button>
              <Button
                size="icon"
                variant="ghost"
                aria-label="放大"
                title="放大 (+)"
                disabled={scale >= MAX_SCALE - 0.001}
                onClick={() => zoomAtClientPoint(scaleRef.current * ZOOM_BUTTON_STEP)}
                className="h-6 w-6 text-muted-foreground hover:text-foreground"
              >
                <Plus className="h-3.5 w-3.5" />
              </Button>

              <div className="mx-1 h-3.5 w-px bg-border" aria-hidden="true" />

              <Button
                size="xs"
                variant="ghost"
                onClick={handleFitView}
                title="适应窗口 (0)"
                className="h-6 gap-1 px-2 text-[11px] text-muted-foreground hover:text-foreground"
              >
                <Maximize2 className="h-3 w-3" />
                <span>适应</span>
              </Button>
              <Button
                size="xs"
                variant={Math.abs(scale - 1) < 0.02 ? "secondary" : "ghost"}
                onClick={handleActualSize}
                title="原始像素 100% (1)"
                className="h-6 px-2 font-mono text-[11px] tabular-nums"
              >
                1:1
              </Button>
            </div>

            <span className="hidden select-none whitespace-nowrap font-mono text-[10.5px] text-muted-foreground md:inline">
              Ctrl+C 复制 · Esc 关闭
            </span>
          </div>
        </>
      )}
    </dialog>
  );
};
