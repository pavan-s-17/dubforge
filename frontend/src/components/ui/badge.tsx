import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";

import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center gap-1 rounded-[2px] border px-1.5 py-0.5 text-[10px] font-medium uppercase tracking-[0.05em] transition-colors",
  {
    variants: {
      variant: {
        default: "border-[#06B6D4]/45 bg-[#06B6D4]/15 text-[#4CD7F6]",
        emerald: "border-[#10B981]/45 bg-[#10B981]/15 text-[#4EDEA3]",
        amber: "border-[#F59E0B]/45 bg-[#F59E0B]/15 text-[#FFB95F]",
        rose: "border-[#EF4444]/45 bg-[#EF4444]/15 text-[#FFB4AB]",
        violet: "border-[#8B5CF6]/45 bg-[#8B5CF6]/15 text-[#A78BFA]",
        secondary: "border-[#242933] bg-[#181C24] text-[#94A3B8]",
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
