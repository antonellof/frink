import { useState, useSyncExternalStore, type ReactNode } from "react";
import { ArrowUp, Loader2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { sayWhy } from "@/lib/agent-sessions";
import { onPrefsChange, prefs } from "@/lib/prefs";
import { cn } from "@/lib/utils";

/** A message to an agent. What is typed stays until the server has it. */
export function MessageBox({
  label,
  placeholder,
  send,
  blocked,
  onSend,
  rows = 1,
  children,
}: {
  label: string;
  placeholder: string;
  /** What the button does. */
  send: string;
  /** Why a message cannot be sent now, or null. */
  blocked: string | null;
  onSend: (text: string) => Promise<void>;
  rows?: number;
  children?: ReactNode;
}) {
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const { sendOnEnter } = useSyncExternalStore(onPrefsChange, prefs);
  const ready = !blocked && !busy && !!text.trim();
  const submit = async () => {
    if (!ready) return;
    setBusy(true);
    setError(null);
    try {
      await onSend(text);
      setText("");
    } catch (cause) {
      setError(sayWhy(cause));
    } finally {
      setBusy(false);
    }
  };
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        void submit();
      }}
      className="w-full rounded-3xl border border-line bg-box px-2.5 py-2 shadow-pop focus-within:border-line-strong"
    >
      {error ? (
        <p role="alert" className="px-2 pt-1 pb-1.5 text-xs break-words text-err">
          {error}
        </p>
      ) : null}
      <div className="flex items-end gap-2">
        <textarea
          rows={rows}
          dir="auto"
          value={text}
          aria-label={label}
          placeholder={placeholder}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key !== "Enter" || e.shiftKey || e.nativeEvent.isComposing) return;
            if (!sendOnEnter && !e.metaKey && !e.ctrlKey) return;
            e.preventDefault();
            void submit();
          }}
          className={cn(
            "field-sizing-content max-h-48 min-w-0 flex-1 resize-none bg-transparent px-2 py-1 text-base leading-6 outline-none placeholder:text-faint",
            rows > 1 ? "min-h-20" : "min-h-8",
          )}
        />
        {children}
        <Button
          type="submit"
          variant="primary"
          size="round"
          className="size-8"
          aria-label={send}
          title={blocked ?? send}
          disabled={!ready}
        >
          {busy ? <Loader2 className="animate-spin" /> : <ArrowUp className="translate-y-[0.5px]" />}
        </Button>
      </div>
    </form>
  );
}
