import { Brain } from "lucide-react";
import { gearTitle, type ThinkGears } from "@/lib/think-gears";
import { cn } from "@/lib/utils";

/**
 * The think level, one segment per gear the served model advertises,
 * least thinking first. Not drawn for a model with none or only one: a
 * control that does nothing is worse than none. The server's default
 * gear is marked, and picking it sends nothing (`thinkToWire`).
 */
export function ThinkControl({
  gears,
  value,
  onChange,
}: {
  gears: ThinkGears;
  value: string | null;
  onChange: (gear: string) => void;
}) {
  if (gears.supported.length < 2) return null;
  return (
    <div
      role="radiogroup"
      aria-label="Think level"
      title="How much the model thinks before it answers. The options are the ones this checkpoint's chat template has."
      className="inline-flex h-7 items-center rounded-md border border-line bg-raised p-0.5"
    >
      <Brain className="mx-1 size-3.5 shrink-0 text-faint" aria-hidden />
      {gears.supported.map((gear) => {
        const active = gear === value;
        return (
          <button
            key={gear}
            type="button"
            role="radio"
            aria-checked={active}
            onClick={() => onChange(gear)}
            title={gearTitle(gears, gear)}
            className={cn(
              "h-full rounded px-2 text-2xs font-medium transition-colors",
              active
                ? "bg-inset text-fg"
                : "text-muted hover:bg-inset/60 hover:text-fg",
            )}
          >
            {gear}
          </button>
        );
      })}
    </div>
  );
}
