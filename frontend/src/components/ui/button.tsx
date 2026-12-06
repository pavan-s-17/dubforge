import * as React from "react";
import { Slot } from "@radix-ui/react-slot";
import { cva, type VariantProps } from "class-variance-authority";

import { cn } from "@/lib/utils";

const buttonVariants = cva(
  "inline-flex items-center justify-center gap-1.5 whitespace-nowrap rounded-[4px] text-[11px] font-semibold tracking-[0.02em] transition-all focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[#06B6D4] disabled:pointer-events-none disabled:opacity-45 cursor-pointer active:scale-[0.98]",
  {
    variants: {
      variant: {
        default: "bg-[#06B6D4] text-[#0B0D10] hover:bg-[#4CD7F6] glow-cyan",
        secondary:
          "bg-[#181C24] text-[#E1E2EB] hover:bg-[#272A30] border border-[#242933]",
        outline:
          "border border-[#242933] bg-[#0B0D10] text-[#BCC9CD] hover:bg-[#181C24] hover:text-[#E1E2EB]",
        ghost:
          "text-[#94A3B8] hover:bg-[#181C24] hover:text-[#E1E2EB]",
        destructive:
          "bg-[#EF4444]/90 text-[#0B0D10] hover:bg-[#EF4444]",
      },
      size: {
        default: "h-7 px-3 py-1",
        sm: "h-7 rounded-[4px] px-2.5 text-[11px]",
        lg: "h-8 rounded-[4px] px-3.5 text-xs",
        icon: "h-7 w-7",
      },
    },
    defaultVariants: {
      variant: "default",
      size: "default",
    },
  }
);

export interface ButtonProps
  extends React.ButtonHTMLAttributes<HTMLButtonElement>,
    VariantProps<typeof buttonVariants> {
  asChild?: boolean;
}

export const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant, size, asChild = false, ...props }, ref) => {
    const Comp = asChild ? Slot : "button";
    return (
      <Comp
        className={cn(buttonVariants({ variant, size, className }))}
        ref={ref}
        {...props}
      />
    );
  }
);
Button.displayName = "Button";
