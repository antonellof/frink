import { useContext, useState } from "react";
import { useAuiState } from "@assistant-ui/react";
import { GitFork, Loader2, Trash2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { TurnContext, type TurnActions } from "@/screens/chat/turn-context";

/** What the server does with a saved message: forks the chat there, or
 * deletes from there on. */
export function TurnButtons({ canFork = false }: { canFork?: boolean }) {
  const actions = useContext(TurnContext);
  const id = useAuiState((s) => s.message.id);
  const isRunning = useAuiState((s) => s.thread.isRunning);
  const [busy, setBusy] = useState<keyof TurnActions | null>(null);
  const [error, setError] = useState<string | null>(null);
  // Deleting cannot be undone, so it takes a second press.
  const [sure, setSure] = useState(false);
  if (!actions) return null;

  const run = (action: keyof TurnActions) => {
    setBusy(action);
    setError(null);
    actions[action](id)
      .catch((cause: unknown) => setError(cause instanceof Error ? cause.message : String(cause)))
      .finally(() => {
        setBusy(null);
        setSure(false);
      });
  };

  return (
    <>
      {canFork ? (
        <Button
          variant="ghost"
          size="iconSm"
          aria-label="Fork the chat here"
          title="Fork the chat here: a new one with everything up to this message"
          disabled={!!busy || isRunning}
          onClick={() => run("fork")}
        >
          {busy === "fork" ? <Loader2 className="animate-spin" /> : <GitFork />}
        </Button>
      ) : null}
      <Button
        variant="ghost"
        size={sure ? "sm" : "iconSm"}
        aria-label={sure ? undefined : "Delete message"}
        title="Delete this message and everything after it"
        className={cn(sure && "text-err")}
        disabled={!!busy || isRunning}
        onBlur={() => setSure(false)}
        onClick={() => (sure ? run("remove") : setSure(true))}
      >
        <Trash2 />
        {sure ? "Delete from here on?" : null}
      </Button>
      {error ? (
        <span role="alert" className="text-xs text-err">
          {error}
        </span>
      ) : null}
    </>
  );
}
