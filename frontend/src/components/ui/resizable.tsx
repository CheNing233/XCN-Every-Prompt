import { GripVertical } from "lucide-react";
import {
  Group as ResizableGroup,
  Panel as ResizablePanel,
  Separator as ResizableSeparator,
  useDefaultLayout,
  usePanelRef,
  type GroupProps,
  type PanelProps,
  type SeparatorProps,
} from "react-resizable-panels";
import { cn } from "@/lib/utils";

export function ResizablePanelGroup({
  className,
  orientation = "horizontal",
  ...props
}: GroupProps) {
  return (
    <ResizableGroup
      orientation={orientation}
      className={cn(
        "flex h-full w-full min-h-0 min-w-0",
        orientation === "vertical" && "flex-col",
        className
      )}
      {...props}
    />
  );
}

export function ResizableHandle({
  withHandle = false,
  className,
  ...props
}: SeparatorProps & { withHandle?: boolean }) {
  return (
    <ResizableSeparator
      className={cn(
        "group relative flex w-2 shrink-0 cursor-col-resize items-center justify-center bg-transparent select-none outline-none transition-colors",
        "after:absolute after:inset-y-0 after:left-1/2 after:w-px after:-translate-x-1/2 after:bg-border after:transition-colors",
        "hover:after:w-0.5 hover:after:bg-primary/60",
        "data-[separator=active]:after:w-0.5 data-[separator=active]:after:bg-primary",
        "focus-visible:ring-1 focus-visible:ring-ring",
        className
      )}
      {...props}
    >
      {withHandle ? (
        <div className="z-10 flex h-6 w-3 items-center justify-center rounded-sm border border-border bg-card text-muted-foreground opacity-70 shadow-2xs transition-opacity group-hover:opacity-100">
          <GripVertical className="h-3 w-3" />
        </div>
      ) : null}
    </ResizableSeparator>
  );
}

export { ResizablePanel, useDefaultLayout, usePanelRef };
export type { GroupProps, PanelProps, SeparatorProps };
