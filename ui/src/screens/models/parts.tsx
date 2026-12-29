// What a model's card and a model's row are both made of.

import type { ReactNode } from "react";
import { ModelIcon } from "@/components/model-icon";
import { Select } from "@/components/ui/select";
import { fitOf, type Host } from "@/lib/machine";
import { fmtNum } from "@/lib/format";
import { estimate, type Sample } from "@/lib/speed";
import { cn } from "@/lib/utils";

/** A model's tile: its maker's icon, or its first letters. */
export function ModelTile({ name }: { name: string }) {
  return (
    <ModelIcon model={name} className="size-9 rounded-lg border border-line">
      <Monogram name={name} />
    </ModelIcon>
  );
}

/** A tile with the first letters of a name. */
export function Monogram({ name }: { name: string }) {
  const letters = name.replace(/[^\p{L}\p{N}]/gu, "").slice(0, 2);
  return (
    <span
      aria-hidden
      className="grid size-9 shrink-0 place-items-center rounded-lg border border-line bg-inset font-mono text-xs font-semibold text-ink uppercase"
    >
      {letters || "?"}
    </span>
  );
}

/** How much of the machine a file would take. */
export function FitBar({ bytes, host }: { bytes: number | null | undefined; host: Host | null }) {
  const fit = fitOf(bytes, host);
  if (!fit) return null;
  return (
    <div
      className="flex items-center gap-2"
      title={`About ${Math.round(fit.share * 100)}% of the memory a model can have here, with room for the chat`}
    >
      <span className="h-1.5 w-16 shrink-0 overflow-hidden rounded-full bg-inset">
        <span
          className={cn("block h-full rounded-full", fit.fits ? "bg-ink" : "bg-warn")}
          style={{ width: `${Math.min(100, Math.max(4, fit.share * 100))}%` }}
        />
      </span>
      <span className={cn("text-xs whitespace-nowrap", fit.fits ? "text-muted" : "text-warn")}>
        {fit.label}
      </span>
    </div>
  );
}

/** What an answer here ran at, or what one that did suggests. */
export function Speed({
  name,
  bytes,
  speeds,
}: {
  name: string;
  bytes: number | null | undefined;
  speeds: readonly Sample[];
}) {
  const speed = estimate(speeds, name, bytes);
  if (!speed) return null;
  const rate = fmtNum(speed.rate, speed.rate < 10 ? 1 : 0);
  return (
    <span
      className="text-xs whitespace-nowrap text-muted"
      title={
        speed.measured
          ? "The fastest answer it gave on this machine"
          : `Judged by its size and by how fast ${speed.from} answered on this machine`
      }
    >
      {speed.measured ? `${rate} tok/s` : `Est. ${rate} tok/s`}
    </span>
  );
}

export function Picker<T extends string>({
  label,
  value,
  onChange,
  children,
}: {
  label: string;
  value: T;
  onChange: (next: T) => void;
  children: ReactNode;
}) {
  return (
    <Select
      aria-label={label}
      value={value}
      onChange={(e) => onChange(e.target.value as T)}
    >
      {children}
    </Select>
  );
}
