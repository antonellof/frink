import type { ComponentProps } from "react";
import { ChevronDown } from "lucide-react";
import { cn } from "@/lib/utils";

/** The browser's list of choices behind a field of ours: its own arrow is
 * placed differently in each browser, and in none in the middle. */
export function Select({ className, small, ...props }: ComponentProps<"select"> & { small?: boolean }) {
  return (
    <span className={cn("relative inline-flex items-center", className)}>
      <select
        {...props}
        className={cn(
          "w-full cursor-pointer appearance-none text-ellipsis",
          small
            ? "bg-transparent pr-4 text-2xs text-muted outline-none"
            : "h-9 rounded-lg border border-line bg-raised pr-8 pl-3 text-sm text-fg hover:border-line-strong",
        )}
      />
      <ChevronDown
        aria-hidden
        className={cn(
          "pointer-events-none absolute text-muted",
          small ? "right-0 size-3" : "right-2.5 size-4",
        )}
      />
    </span>
  );
}
