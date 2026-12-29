import { useAuiState } from "@assistant-ui/react";
import { Button } from "@/components/ui/button";
import { contextTokens, nearlyFull } from "@/lib/chat-context";
import { fmtInt } from "@/lib/format";
import { cn } from "@/lib/utils";

/** How much of the model's context this chat fills, as the server counted
 * it for the last answer. Nothing before there is one. */
export function ContextGauge({ size, onCompact }: { size: number | null; onCompact: () => void }) {
  const used = useAuiState((s) => contextTokens(s.thread.messages));
  const isRunning = useAuiState((s) => s.thread.isRunning);
  if (used === null || !size) return null;
  const share = Math.min(1, used / size);
  const full = nearlyFull(used, size);
  const text = `${fmtInt(used)} of ${fmtInt(size)} tokens of context used${
    full ? ". A long chat stops fitting: summarise it, or load the model with a larger context" : ""
  }`;
  const gauge = (
    <span
      role="img"
      aria-label={text}
      title={text}
      className={cn("flex items-center gap-1.5 text-2xs", full ? "text-warn" : "text-faint")}
    >
      <svg viewBox="0 0 16 16" className="size-4 -rotate-90" fill="none" strokeWidth="2.5">
        <circle cx="8" cy="8" r="6" className="stroke-line" />
        <circle cx="8" cy="8" r="6" stroke="currentColor" pathLength="1" strokeDasharray={`${share} 1`} />
      </svg>
      <span className="hidden sm:inline">{share < 0.01 ? "<1" : Math.round(share * 100)}%</span>
    </span>
  );
  if (!full) return gauge;
  return (
    <span className="flex items-center gap-1.5">
      {gauge}
      <Button size="sm" disabled={isRunning} onClick={onCompact} title="The model goes on from a summary of the older messages">
        Summarise
      </Button>
    </span>
  );
}
