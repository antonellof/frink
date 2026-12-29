import { useContext, useState } from "react";
import { useAuiState } from "@assistant-ui/react";
import { GitFork, Loader2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { ForkContext } from "@/screens/chat/fork-context";

export function ForkButton() {
  const fork = useContext(ForkContext);
  const id = useAuiState((s) => s.message.id);
  const isRunning = useAuiState((s) => s.thread.isRunning);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  if (!fork) return null;
  return (
    <>
    <Button
      variant="ghost"
      size="iconSm"
      aria-label="Fork the chat here"
      title="Fork the chat here: a new one with everything up to this message"
      disabled={busy || isRunning}
      onClick={() => {
        setBusy(true);
        setError(null);
        fork(id)
          .catch((cause: unknown) => setError(cause instanceof Error ? cause.message : String(cause)))
          .finally(() => setBusy(false));
      }}
    >
      {busy ? <Loader2 className="animate-spin" /> : <GitFork />}
    </Button>
    {error ? (
      <span role="alert" className="text-xs text-err">
        {error}
      </span>
    ) : null}
    </>
  );
}
