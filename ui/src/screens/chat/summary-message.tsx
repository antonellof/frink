import { useState } from "react";
import { useAuiState } from "@assistant-ui/react";
import { ChevronRight, FoldVertical } from "lucide-react";
import { summaryKeeps } from "@/lib/compact";
import { cn } from "@/lib/utils";
import { partsText } from "@/screens/chat/runtime";
import { TurnButtons } from "@/screens/chat/turn-actions";

/** A summary stands between the turns, folded: it is for the model. */
export function SummaryMessage() {
  const text = useAuiState((s) => partsText(s.message.content).text);
  const keeps = useAuiState((s) => summaryKeeps(s.message.metadata.custom) ?? 0);
  const status = useAuiState((s) => s.message.status?.type);
  const [open, setOpen] = useState(false);
  const label =
    status === "running"
      ? "Summarising the chat…"
      : status !== "complete" || !text.trim()
        ? "The summary was not finished, so the chat is still sent whole"
        : `Summarised: the model now reads this${keeps ? ", the last exchanges" : ""} and what follows`;
  return (
    <div className="group rounded-xl border border-dashed border-line px-3 py-2">
      <div className="flex items-center gap-2 text-xs text-muted">
        <FoldVertical className={cn("size-3.5 shrink-0", status === "running" && "animate-pulse")} aria-hidden />
        <button
          type="button"
          aria-expanded={open}
          disabled={!text}
          onClick={() => setOpen(!open)}
          className="flex min-w-0 flex-1 items-center gap-1 text-left enabled:hover:text-fg"
        >
          {label}
          {text ? <ChevronRight className={cn("size-3.5 shrink-0 transition-transform", open && "rotate-90")} /> : null}
        </button>
        <span className="flex items-center opacity-0 transition-opacity group-focus-within:opacity-100 group-hover:opacity-100">
          <TurnButtons />
        </span>
      </div>
      {open ? (
        <p dir="auto" className="mt-2 max-h-96 overflow-y-auto text-sm whitespace-pre-wrap text-muted">
          {text}
        </p>
      ) : null}
    </div>
  );
}
