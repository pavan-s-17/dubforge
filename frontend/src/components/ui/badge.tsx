import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";

import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium transition-colors",
  {
    variants: {
      variant: {
        default: "border-cyan-500/40 bg-cyan-500/15 text-cyan-300",
        emerald: "border-emerald-500/40 bg-emerald-500/15 text-emerald-300",
        amber: "border-amber-500/40 bg-amber-500/15 text-amber-300",
        rose: "border-rose-500/40 bg-rose-500/15 text-rose-300",
        violet: "border-violet-500/40 bg-violet-500/15 text-violet-300",
        secondary: "border-zinc-700 bg-zinc-800/80 text-zinc-300",
      },
    },
    defaultVariants: {
      variant: "default",
    },
  }
);

export interface BadgeProps
  extends React.HTMLAttributes<HTMLDivElement>,
    VariantProps<typeof badgeVariants> {}

export function Badge({ className, variant, ...props }: BadgeProps) {
  return <div className={cn(badgeVariants({ variant }), className)} {...props} />;
}
