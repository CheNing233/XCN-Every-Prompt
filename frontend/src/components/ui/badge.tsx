import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-[10.5px] font-medium whitespace-nowrap transition-colors",
  {
    variants: {
      variant: {
        default: "border-transparent bg-muted text-muted-foreground",
        secondary: "border-transparent bg-muted text-muted-foreground",
        outline: "border-border bg-transparent text-muted-foreground",
        pill: "rounded-full border-transparent bg-muted px-2 text-muted-foreground tabular-nums",
        destructive:
          "border-destructive/35 bg-[color-mix(in_oklch,var(--card)_88%,var(--destructive))] text-destructive",
        success:
          "border-border bg-[color-mix(in_oklch,var(--card)_90%,var(--success))] text-foreground",
        warning:
          "border-border bg-[color-mix(in_oklch,var(--card)_90%,var(--warning))] text-foreground",
        info:
          "border-border bg-[color-mix(in_oklch,var(--card)_90%,var(--info))] text-foreground",
      },
    },
    defaultVariants: {
      variant: "secondary",
    },
  }
);

export interface BadgeProps
  extends React.HTMLAttributes<HTMLSpanElement>,
    VariantProps<typeof badgeVariants> {}

function Badge({ className, variant, ...props }: BadgeProps) {
  return <span className={cn(badgeVariants({ variant }), className)} {...props} />;
}

export { Badge, badgeVariants };
