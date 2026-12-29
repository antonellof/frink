import * as Popover from "@radix-ui/react-popover";
import { Check, Lightbulb } from "lucide-react";
import { Button } from "@/components/ui/button";
import { gearTitle, type ThinkGears } from "@/lib/think-gears";
import { cn } from "@/lib/utils";

/**
 * The think level: a menu of the gears the served model advertises, least
 * thinking first. Not drawn for a model with none or only one: a control
 * that does nothing is worse than none. Picking the server's default gear
 * sends nothing (`thinkToWire`).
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
    <Popover.Root>
      <Popover.Trigger asChild>
        <Button
          type="button"
          variant="ghost"
          size="iconSm"
          aria-label={`Think level: ${value ?? "default"}`}
          title={`Think level: ${value ?? "default"}`}
          className="text-fg"
        >
          <Lightbulb />
        </Button>
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content
          align="end"
          side="top"
          sideOffset={14}
          collisionPadding={12}
          role="radiogroup"
          aria-label="Think level"
          className="z-50 w-56 rounded-2xl border border-line bg-raised p-1.5 shadow-pop"
        >
          {gears.supported.map((gear) => (
            <Popover.Close key={gear} asChild>
              <button
                type="button"
                role="radio"
                aria-checked={gear === value}
                title={gearTitle(gears, gear)}
                onClick={() => onChange(gear)}
                className="flex w-full items-center gap-3 rounded-lg px-2.5 py-2 text-left text-sm capitalize hover:bg-inset"
              >
                <Check className={cn("size-4", gear !== value && "invisible")} />
                {gear}
              </button>
            </Popover.Close>
          ))}
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
}
