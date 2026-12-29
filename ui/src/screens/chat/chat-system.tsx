import * as Dialog from "@radix-ui/react-dialog";
import { ScrollText } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/field";

export function ChatSystemDialog({
  open,
  onOpenChange,
  value,
  fallback,
  onSave,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  value: string;
  /** The prompt in Settings. */
  fallback: string;
  onSave: (text: string) => void;
}) {
  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/40" />
        <Dialog.Content className="fixed top-1/2 left-1/2 z-50 w-[min(36rem,calc(100vw-2rem))] -translate-x-1/2 -translate-y-1/2 rounded-2xl border border-line bg-raised p-4 shadow-pop outline-none">
          <Dialog.Title className="text-sm font-semibold">This chat's system prompt</Dialog.Title>
          <Dialog.Description className="mt-0.5 mb-3 text-xs text-faint">
            Sent before the messages of this chat, from the next one on. Empty, the
            prompt in Settings is used.
          </Dialog.Description>
          <form
            onSubmit={(event) => {
              event.preventDefault();
              onSave(String(new FormData(event.currentTarget).get("system") ?? "").trim());
              onOpenChange(false);
            }}
          >
            <Textarea
              name="system"
              rows={7}
              aria-label="System prompt"
              defaultValue={value}
              placeholder={fallback || "You are a helpful assistant."}
            />
            <div className="mt-3 flex justify-end gap-2">
              <Dialog.Close asChild>
                <Button variant="ghost" size="sm">
                  Cancel
                </Button>
              </Dialog.Close>
              <Button type="submit" variant="primary" size="sm">
                Save
              </Button>
            </div>
          </form>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

/** Says, above the messages, that this chat has a prompt of its own. */
export function ChatSystemNote({ text, onEdit }: { text: string; onEdit: () => void }) {
  return (
    <button
      type="button"
      onClick={onEdit}
      title="Edit this chat's system prompt"
      className="mx-auto mt-4 flex max-w-full items-center gap-2 rounded-lg border border-line px-3 py-1.5 text-xs text-muted hover:text-fg"
    >
      <ScrollText className="size-3.5 shrink-0" aria-hidden />
      <span className="truncate">{text}</span>
    </button>
  );
}
