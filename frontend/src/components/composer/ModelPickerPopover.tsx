import * as React from "react";
import { ChevronDown, Search, X } from "lucide-react";
import {
  buildProcessorCatalog,
  resolveProcessorMeta,
  type CatalogSources,
  type ProcessorCap,
  type ProcessorItem,
} from "@/lib/processor-catalog";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";

export interface ModelPickerPopoverProps extends CatalogSources {
  value: string;
  onChange: (nextEngine: string, item: ProcessorItem) => void;
  portalContainer?: HTMLElement | null;
  disabled?: boolean;
  compact?: boolean;
  className?: string;
}

function CapBadge({ cap, showTitle = false }: { cap: ProcessorCap; showTitle?: boolean }) {
  const tooltip = showTitle
    ? cap.key === "vision"
      ? "此角色支持图像输入"
      : cap.key === "text"
      ? "此角色支持文本输入"
      : cap.key === "tag"
      ? "输出提示词标签"
      : cap.key === "fn"
      ? "文本工具（0 显存，即时完成）"
      : cap.key === "single_turn"
      ? "单轮角色（仅处理本次输入，不带历史）"
      : "直接展开变量并输出"
    : undefined;

  return (
    <span
      title={tooltip}
      className="inline-flex items-center rounded bg-muted px-1.5 py-0 text-[10px] font-medium leading-4 text-muted-foreground whitespace-nowrap"
    >
      {cap.label}
    </span>
  );
}

function dotColorClass(kind: ProcessorItem["kind"]): string {
  if (kind === "llm") return "bg-info";
  if (kind === "tagger") return "bg-warning";
  if (kind === "fn") return "bg-success";
  return "bg-muted-foreground/75";
}

/**
 * Unified LM Studio-style searchable Processor Picker for LLM, VLM,
 * WD14 Tagger, and zero-VRAM Jinja2 Template execution.
 */
export const ModelPickerPopover: React.FC<ModelPickerPopoverProps> = ({
  value,
  onChange,
  profiles,
  llmModels,
  taggerModels,
  taggerRoles,
  processors,
  allowUnmanagedLocalModels,
  disabledFnIds,
  portalContainer,
  disabled = false,
  compact = false,
  className,
}) => {
  const [open, setOpen] = React.useState(false);
  const [query, setQuery] = React.useState("");
  const [activeIdx, setActiveIdx] = React.useState(0);
  const searchInputRef = React.useRef<HTMLInputElement | null>(null);
  const listRef = React.useRef<HTMLDivElement | null>(null);

  const catalogSources = React.useMemo(
    () => ({ profiles, llmModels, taggerModels, taggerRoles, processors, allowUnmanagedLocalModels, disabledFnIds }),
    [profiles, llmModels, taggerModels, taggerRoles, processors, allowUnmanagedLocalModels, disabledFnIds]
  );
  const catalog = React.useMemo(() => buildProcessorCatalog(catalogSources), [catalogSources]);

  const resolvedCurrent = React.useMemo(
    () => resolveProcessorMeta(value, catalogSources),
    [value, catalogSources]
  );

  const filtered = React.useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return catalog;
    return catalog.filter((it) => it.searchText.includes(q));
  }, [catalog, query]);

  React.useEffect(() => {
    if (open) {
      setQuery("");
      const idx = catalog.findIndex((it) => it.value === resolvedCurrent.value);
      setActiveIdx(idx >= 0 ? idx : 0);
      const timer = setTimeout(() => searchInputRef.current?.focus(), 0);
      return () => clearTimeout(timer);
    }
    return undefined;
  }, [open, catalog, resolvedCurrent.value]);

  React.useEffect(() => {
    if (activeIdx >= filtered.length) {
      setActiveIdx(Math.max(0, filtered.length - 1));
    }
  }, [filtered.length, activeIdx]);

  const handleSelect = React.useCallback(
    (item: ProcessorItem) => {
      setOpen(false);
      onChange(item.value, item);
    },
    [onChange]
  );

  const handleSearchKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    e.stopPropagation();
    if (e.key === "ArrowDown") {
      e.preventDefault();
      if (filtered.length > 0) {
        setActiveIdx((prev) => (prev + 1) % filtered.length);
      }
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      if (filtered.length > 0) {
        setActiveIdx((prev) => (prev - 1 + filtered.length) % filtered.length);
      }
    } else if (e.key === "Enter") {
      e.preventDefault();
      const target = filtered[activeIdx];
      if (target) handleSelect(target);
    } else if (e.key === "Escape") {
      e.preventDefault();
      setOpen(false);
    }
  };

  // Group filtered items preserving catalog group ordering
  const grouped = React.useMemo(() => {
    const sections: Array<{ group: string; items: Array<{ item: ProcessorItem; flatIndex: number }> }> = [];
    let currentGroup = "";
    filtered.forEach((item, flatIndex) => {
      if (item.group !== currentGroup) {
        currentGroup = item.group;
        sections.push({ group: currentGroup, items: [] });
      }
      sections[sections.length - 1].items.push({ item, flatIndex });
    });
    return sections;
  }, [filtered]);

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <button
          type="button"
          disabled={disabled}
          title={`选择处理角色（${resolvedCurrent.caps.map((c) => c.label).join(" / ")}）`}
          className={cn(
            "inline-flex items-center gap-1.5 rounded-md border border-input bg-transparent px-2 py-1 text-xs font-medium text-foreground transition-colors duration-150 hover:bg-accent disabled:opacity-55 max-w-full",
            compact ? "h-6.5 px-2 text-[11px]" : "h-7.5",
            className
          )}
        >
          <span className={cn("h-1.5 w-1.5 shrink-0 rounded-full", dotColorClass(resolvedCurrent.kind))} />
          <span className="truncate max-w-[180px]">{resolvedCurrent.label}</span>
          <ChevronDown className="h-3 w-3 shrink-0 text-muted-foreground" />
        </button>
      </PopoverTrigger>
      <PopoverContent
        container={portalContainer}
        align="start"
        side="top"
        sideOffset={6}
        className="w-[min(450px,92vw)] p-0 overflow-hidden"
        onWheel={(e) => e.stopPropagation()}
        onPointerDown={(e) => e.stopPropagation()}
      >
        {/* Search header */}
        <div className="flex items-center gap-1.5 border-b border-border bg-background px-2.5 py-2">
          <Search className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
          <Input
            ref={searchInputRef}
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setActiveIdx(0);
            }}
            onKeyDown={handleSearchKeyDown}
            placeholder="搜索角色名称、能力（文本 / 图片 / 标签）或直接发言..."
            className="h-6.5 border-0 bg-transparent px-1 text-xs shadow-none focus-visible:ring-0"
          />
          <button
            type="button"
            onClick={() => setOpen(false)}
            className="rounded p-0.5 text-muted-foreground hover:bg-accent hover:text-foreground"
            aria-label="关闭模型选择器"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>

        {/* Scrollable grouped list */}
        <div
          ref={listRef}
          className="max-h-[290px] overflow-y-auto p-1.5 space-y-1"
          onWheel={(e) => e.stopPropagation()}
        >
          {grouped.length === 0 ? (
            <div className="py-6 text-center text-xs text-muted-foreground">没有匹配的角色</div>
          ) : (
            grouped.map((section, sectionIdx) => {
              const isDirectTop =
                section.group === "直接发言" &&
                section.items.length === 1 &&
                section.items[0].item.value === "direct";
              return (
              <div
                key={section.group}
                className={cn(
                  "space-y-0.5",
                  isDirectTop && sectionIdx < grouped.length - 1 && "border-b border-border/70 pb-1.5 mb-1"
                )}
              >
                {!isDirectTop && (
                  <div className="px-2 pt-1.5 pb-0.5 text-[11px] font-medium text-muted-foreground">
                    {section.group}
                  </div>
                )}
                {section.items.map(({ item, flatIndex }) => {
                  const isCurrent = item.value === resolvedCurrent.value;
                  const isFocused = flatIndex === activeIdx;
                  return (
                    <button
                      key={item.value}
                      type="button"
                      onMouseEnter={() => setActiveIdx(flatIndex)}
                      onClick={() => handleSelect(item)}
                      className={cn(
                        "flex w-full items-center justify-between gap-2 rounded-md px-2 py-1.5 text-left transition-colors duration-150",
                        isCurrent
                          ? "bg-accent border border-input text-foreground"
                          : isFocused
                          ? "bg-accent/70 border border-transparent text-foreground"
                          : "border border-transparent hover:bg-accent/50"
                      )}
                    >
                      <div className="flex min-w-0 items-center gap-1.5 flex-wrap">
                        <span className={cn("h-1.5 w-1.5 shrink-0 rounded-full", dotColorClass(item.kind))} />
                        <span
                          title={item.rawName}
                          className="truncate text-xs font-medium text-foreground max-w-[190px]"
                        >
                          {item.label}
                        </span>
                        {item.quant ? (
                          <span className="rounded bg-muted px-1 py-0 text-[10px] font-mono text-muted-foreground">
                            {item.quant}
                          </span>
                        ) : null}
                        <span className="inline-flex items-center gap-1">
                          {item.caps.map((cap) => (
                            <CapBadge key={cap.key} cap={cap} showTitle />
                          ))}
                        </span>
                      </div>
                      <div className="flex shrink-0 items-center gap-1.5">
                        {item.format ? (
                          <span className="rounded bg-muted px-1.5 py-0 text-[10px] font-mono font-medium leading-4 text-muted-foreground">
                            {item.format}
                          </span>
                        ) : null}
                        {item.size ? (
                          <span className="text-[10.5px] font-mono text-muted-foreground tabular-nums">
                            {item.size}
                          </span>
                        ) : null}
                      </div>
                    </button>
                  );
                })}
              </div>
              );
            })
          )}
        </div>

        {/* Footer */}
        <div className="border-t border-border bg-background px-2.5 py-1.5 text-[10.5px] text-muted-foreground">
          仅列出已添加的角色（可在「角色设置」中添加模型）· 仅支持文本的角色发送时自动忽略附图
        </div>
      </PopoverContent>
    </Popover>
  );
};
