import * as Popover from "@radix-ui/react-popover";
import { Link } from "react-router";
import { SlidersHorizontal } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Field, Input, Textarea } from "@/components/ui/field";
import { parseReasoningBudget } from "@/lib/sampling-wire";
import { DEFAULT_SAMPLING, type Sampling } from "@/screens/chat/runtime";

export function SamplingPanel({
  value,
  onChange,
  onChatSystem,
}: {
  value: Sampling;
  onChange: (next: Sampling) => void;
  onChatSystem: () => void;
}) {
  const set = <K extends keyof Sampling>(key: K, next: Sampling[K]) =>
    onChange({ ...value, [key]: next });
  // The system prompt is not a sampling setting, so a reset leaves it.
  const defaults: Sampling = {
    ...DEFAULT_SAMPLING,
    system: value.system,
    model: value.model,
  };
  const changed = (Object.keys(defaults) as (keyof Sampling)[]).some(
    (key) => JSON.stringify(value[key]) !== JSON.stringify(defaults[key]),
  );

  return (
    <Popover.Root>
      <Popover.Trigger asChild>
        <Button variant="default" size="sm">
          <SlidersHorizontal />
          <span className="hidden sm:inline">Sampling</span>
          {changed ? (
            <span
              role="img"
              aria-label="changed from the defaults"
              title="Changed from the defaults"
              className="size-1.5 rounded-full bg-warn"
            />
          ) : null}
        </Button>
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content
          align="end"
          sideOffset={6}
          collisionPadding={12}
          className="z-50 w-[min(24rem,calc(100vw-1.5rem))] space-y-3 rounded-xl border border-line bg-raised p-3 shadow-pop data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:zoom-in-95"
        >
          <div className="grid grid-cols-3 gap-2">
            <Field label="temperature">
              <Input
                type="number"
                min="0"
                max="2"
                step="0.05"
                value={value.temperature}
                onChange={(e) => set("temperature", Number(e.target.value))}
              />
            </Field>
            <Field label="top_p">
              <Input
                type="number"
                min="0"
                max="1"
                step="0.05"
                value={value.topP}
                onChange={(e) => set("topP", Number(e.target.value))}
              />
            </Field>
            <Field label="top_k">
              <Input
                type="number"
                min="0"
                step="1"
                value={value.topK}
                onChange={(e) => set("topK", Math.max(0, Math.round(Number(e.target.value))))}
              />
            </Field>
            <Field label="min_p">
              <Input
                type="number"
                min="0"
                max="1"
                step="0.01"
                value={value.minP}
                onChange={(e) => set("minP", Number(e.target.value))}
              />
            </Field>
            <Field label="max_tokens">
              {/* Empty is a value: no cap, the context is the limit. A
                  reasoning model counts its thinking against this
                  number, and a cap that fits an answer rarely fits the
                  thought that precedes it. */}
              <Input
                type="number"
                min="1"
                step="1"
                placeholder="no cap"
                value={value.maxTokens ?? ""}
                onChange={(e) => {
                  const n = Math.round(Number(e.target.value));
                  set("maxTokens", e.target.value === "" || n < 1 ? null : n);
                }}
              />
            </Field>
          </div>
          {value.temperature > 1.2 ? (
            <p role="status" className="text-2xs text-warn">
              Above about 1.2, small models start to write nonsense
              {value.topK === 0 && value.minP === 0
                ? ", and with top_k and min_p at 0 nothing holds them back"
                : ""}
              . Most answers are best between 0 and 1.
            </p>
          ) : null}
          {changed ? (
            <Button size="sm" onClick={() => onChange(defaults)}>
              Reset to defaults
            </Button>
          ) : null}
          <p className="text-2xs text-faint">
            These go back to the defaults when the model changes. With no cap, an answer runs until the model stops or the context
            fills; Stop cancels it on the server. A cap counts thinking too.
          </p>
          <Field
            label="reasoning_budget_tokens"
            hint="Tokens of thinking allowed before the server closes the thought and the answer begins. Empty is unrestricted; 0 skips thinking."
          >
            {/* Empty is unrestricted (llama.cpp's -1, which the box folds
                onto empty). Unlike max_tokens this never cuts the
                answer: once the budget is spent the server forces the
                closing tag and the model answers with whatever is left. */}
            <Input
              type="number"
              min="0"
              step="1"
              placeholder="unrestricted"
              value={value.reasoningBudget ?? ""}
              onChange={(e) =>
                set(
                  "reasoningBudget",
                  parseReasoningBudget(e.target.value, value.reasoningBudget),
                )
              }
            />
          </Field>
          <Field
            label="system prompt"
            hint="Sent as the first message of every request, not stored on the server."
          >
            <Textarea
              rows={3}
              placeholder="You are a helpful assistant."
              value={value.system}
              onChange={(e) => set("system", e.target.value)}
            />
          </Field>
          <Popover.Close asChild>
            <button type="button" className="link mr-4 text-xs" onClick={onChatSystem}>
              A system prompt for this chat only
            </button>
          </Popover.Close>
          <Link to="/ui/settings" className="link text-xs">
            All samplers and settings
          </Link>
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
}
