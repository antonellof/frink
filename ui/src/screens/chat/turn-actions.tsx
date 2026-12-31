import { useContext, useState } from "react";
import { useAuiState } from "@assistant-ui/react";
import { GitFork, Loader2, Trash2 } from "lucide-react";
import { Confirm } from "@/components/ui/confirm";
import { Button } from "@/components/ui/button";
import { TurnContext, type TurnActions } from "@/screens/chat/turn-context";

/** What the server does with a saved message: forks the chat there, or
 * deletes from there on. */
export function TurnButtons({ canFork = false }: { canFork?: boolean }) {
  const actions = useContext(TurnContext);
  const id = useAuiState((s) => s.message.id);
  const isRunning = useAuiState((s) => s.thread.isRunning);
  const [busy, setBusy] = useState<keyof TurnActions | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [deleting, setDeleting] = useState(false);
  if (!actions) return null;

  const run = (action: keyof TurnActions) => {
    setBusy(action);
    setError(null);
    actions[action](id)
      .catch((cause: unknown) => setError(cause instanceof Error ? cause.message : String(cause)))
      .finally(() => setBusy(null));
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
        size="iconSm"
        aria-label="Delete message"
        title="Delete this message and everything after it"
        disabled={!!busy || isRunning}
        onClick={() => setDeleting(true)}
      >
        {busy === "remove" ? <Loader2 className="animate-spin" /> : <Trash2 />}
      </Button>
      <Confirm
        open={deleting}
        title="Delete from here on?"
        onConfirm={() => run("remove")}
        onClose={() => setDeleting(false)}
      >
        This message and everything after it are deleted from the chat. This cannot be undone.
      </Confirm>
      {error ? (
        <span role="alert" className="text-xs text-err">
          {error}
        </span>
      ) : null}
    </>
  );
}
