import * as Popover from "@radix-ui/react-popover";
import { Check, Lightbulb, LightbulbOff } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { ThinkLevel } from "@/lib/think-gears";
import { cn } from "@/lib/utils";

/**
 * How much the model thinks before it answers. `levels` is `null` for a
 * model that does not, and the button is then off. `aria-disabled` rather
 * than `disabled`, which would also silence the label that says why.
 */
export function ThinkControl({
  levels,
  current,
  onChange,
}: {
  levels: ThinkLevel[] | null;
  current: ThinkLevel | null;
  onChange: (id: string) => void;
}) {
  if (!levels)
    return (
      <Button
        type="button"
        variant="ghost"
        size="iconSm"
        aria-disabled
        aria-label="This model has no thinking"
        className="cursor-default opacity-40 hover:bg-transparent"
      >
        <Lightbulb />
      </Button>
    );
  const label = `Thinking: ${current?.label.toLowerCase()}`;
  return (
    <Popover.Root>
      <Popover.Trigger asChild>
        <Button
          type="button"
          variant="ghost"
          size="iconSm"
          aria-label={label}
          title={label}
          className="text-fg"
        >
          {current?.id !== "off" ? <Lightbulb /> : <LightbulbOff />}
        </Button>
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content
          align="end"
          side="top"
          sideOffset={14}
          collisionPadding={12}
          role="radiogroup"
          aria-label="Thinking"
          className="z-50 w-64 rounded-2xl border border-line bg-raised p-1.5 shadow-pop data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:zoom-in-95"
        >
          {levels.map(({ id, label, note }) => (
            <Popover.Close key={id} asChild>
              <button
                type="button"
                role="radio"
                aria-checked={id === current?.id}
                onClick={() => onChange(id)}
                className="flex w-full items-center gap-3 rounded-lg px-2.5 py-2 text-left text-sm hover:bg-inset"
              >
                <Check className={cn("size-4 shrink-0", id !== current?.id && "invisible")} />
                <span className="flex-1">{label}</span>
                {note ? <span className="text-xs text-faint">{note}</span> : null}
              </button>
            </Popover.Close>
          ))}
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
}
