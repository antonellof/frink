import type * as React from "react";
import { cn } from "@/lib/utils";

/** The header every screen shares: title, one sentence, right-hand actions. */
export function PageHeader({
  title,
  description,
  actions,
  className,
}: {
  title: React.ReactNode;
  description?: React.ReactNode;
  actions?: React.ReactNode;
  className?: string;
}) {
  return (
    <div
      className={cn(
        "flex flex-wrap items-end justify-between gap-x-4 gap-y-2",
        className,
      )}
    >
      <div className="min-w-0 space-y-1.5">
        <h1 className="font-mono text-2xl font-semibold tracking-tight">{title}</h1>
        {description ? (
          <div className="text-sm text-muted">{description}</div>
        ) : null}
      </div>
      {actions ? (
        <div className="flex flex-wrap items-center gap-2">{actions}</div>
      ) : null}
    </div>
  );
}

/** A scrolling screen body with the standard gutters and max width. */
export function Page({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div className="h-full overflow-y-auto">
      <div
        className={cn(
          "mx-auto flex w-full max-w-6xl flex-col gap-6 p-4 md:p-8",
          className,
        )}
        {...props}
      />
    </div>
  );
}

/** The name of a part of a screen. */
export function SectionTitle({
  icon: Icon,
  children,
  actions,
}: {
  icon?: React.ComponentType<{ className?: string }>;
  children: React.ReactNode;
  actions?: React.ReactNode;
}) {
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
      <h2 className="flex items-center gap-2 font-mono text-lg font-semibold tracking-tight">
        {Icon ? <Icon className="size-4 text-ink" /> : null}
        {children}
      </h2>
      <span className="flex-1" />
      {actions}
    </div>
  );
}
