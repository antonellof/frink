import { useMemo, type ReactNode } from "react";
import { useAuiState } from "@assistant-ui/react";
import * as Popover from "@radix-ui/react-popover";
import { FoldVertical } from "lucide-react";
import { Button } from "@/components/ui/button";
import { chatUse, contextTokens, nearlyFull, type ChatUse } from "@/lib/chat-context";
import { fmtCount, fmtInt } from "@/lib/format";
import { cn } from "@/lib/utils";

/** How much of the model's context this chat fills, as the server counted
 * it for the last answer, and what the chat has cost so far. Nothing before
 * there is an answer. */
export function ContextGauge({ size, onCompact }: { size: number | null; onCompact: () => void }) {
  const messages = useAuiState((s) => s.thread.messages);
  const isRunning = useAuiState((s) => s.thread.isRunning);
  const used = useMemo(() => contextTokens(messages), [messages]);
  const use = useMemo(() => chatUse(messages), [messages]);
  if (used === null || !size || !use) return null;
  const share = Math.min(1, used / size);
  const full = nearlyFull(used, size);
  const percent = share < 0.01 ? "<1%" : `${Math.round(share * 100)}%`;
  const compact = (
    <Button
      size="sm"
      disabled={isRunning}
      onClick={onCompact}
      title="The model goes on from a summary of the older messages"
    >
      <FoldVertical className="size-3.5" />
      Summarise
    </Button>
  );
  return (
    <span className="flex items-center gap-1.5">
      <Popover.Root>
        <Popover.Trigger
          aria-label={`Context: ${percent} used, ${fmtInt(used)} of ${fmtInt(size)} tokens`}
          title={`${percent} of the context used`}
          className={cn(
            "grid size-7 place-items-center rounded-full hover:bg-inset data-[state=open]:bg-inset",
            full ? "text-warn" : "text-muted",
          )}
        >
          <svg viewBox="0 0 16 16" className="size-4 -rotate-90" fill="none" strokeWidth="2.5" aria-hidden>
            <circle cx="8" cy="8" r="6" className="stroke-line-strong" />
            <circle cx="8" cy="8" r="6" stroke="currentColor" pathLength="1" strokeDasharray={`${share} 1`} />
          </svg>
        </Popover.Trigger>
        <Popover.Portal>
          <Popover.Content
            side="top"
            align="end"
            sideOffset={14}
            collisionPadding={12}
            aria-label="Context"
            className="z-50 max-h-(--radix-popover-content-available-height) w-72 overflow-y-auto rounded-xl border border-line bg-raised p-4 text-xs text-muted shadow-pop data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:zoom-in-95"
          >
            <p className="text-sm">
              <span className="font-medium text-fg">Context</span>
              {" · "}
              <span className="font-mono">
                {fmtCount(used, 2)} / {fmtCount(size, 2)}
              </span>
            </p>
            <div className="mt-2.5 h-1.5 overflow-hidden rounded-full bg-inset">
              <div
                className={cn("h-full min-w-1.5 rounded-full", full ? "bg-warn" : "bg-ok")}
                style={{ width: `${share * 100}%` }}
              />
            </div>
            <p className="mt-2 flex justify-between">
              <span>{percent} used</span>
              <span>{fmtCount(Math.max(0, size - used), 2)} remaining</span>
            </p>
            <Counts use={use} />
            {full ? (
              <p className="mt-3 text-warn">
                A long chat stops fitting. Summarise it, or load the model with a larger context.
              </p>
            ) : null}
            <div className="mt-3 flex justify-end">{compact}</div>
          </Popover.Content>
        </Popover.Portal>
      </Popover.Root>
      {full ? compact : null}
    </span>
  );
}

/** The tokens and speeds, as the server measured them. */
function Counts({ use: { read, cached, written, readRate, writeRate, last } }: { use: ChatUse }) {
  return (
    <>
      <Section title="Across all answers">
        <Row label="Prompt tokens read" note={cached > 0 && `${fmtInt(cached)} reused from the KV cache`}>
          {fmtInt(read)} tok
        </Row>
        <Row label="Tokens written">{fmtInt(written)} tok</Row>
      </Section>
      <Section title="Last answer · KV cache">
        <Row
          label="Prompt"
          note={last.cached > 0 && `${fmtInt(last.prompt - last.cached)} read + ${fmtInt(last.cached)} cached`}
        >
          {fmtInt(last.prompt)} tok
        </Row>
        <Row label="Written">{fmtInt(last.written)} tok</Row>
        <Row label="In the KV cache" strong>
          {fmtInt(last.prompt + last.written)} tok
        </Row>
      </Section>
      {readRate || writeRate ? (
        <Section title="Average speed">
          {readRate ? <Row label="Reading prompts">{readRate.toFixed(1)} t/s</Row> : null}
          {writeRate ? <Row label="Writing">{writeRate.toFixed(1)} t/s</Row> : null}
        </Section>
      ) : null}
    </>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="mt-3 border-t border-line pt-3">
      <h3 className="mb-2 text-2xs tracking-wide text-faint uppercase">{title}</h3>
      <div className="space-y-1.5">{children}</div>
    </section>
  );
}

function Row({
  label,
  note,
  strong,
  children,
}: {
  label: string;
  note?: string | false;
  strong?: boolean;
  children: ReactNode;
}) {
  return (
    <div>
      <p className="flex justify-between gap-4">
        <span>{label}</span>
        <span className={cn("font-mono tabular-nums", strong && "font-medium text-fg")}>{children}</span>
      </p>
      {note ? <p className="text-2xs text-faint">{note}</p> : null}
    </div>
  );
}
