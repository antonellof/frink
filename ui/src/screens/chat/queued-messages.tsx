import { Clock3, Pencil, Play, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { Waiting } from "@/screens/chat/use-send-queue";

/** What waits to be sent, above the box. */
export function QueuedMessages({
  items,
  held,
  blocked,
  onSend,
  onEdit,
  onRemove,
}: {
  items: readonly Waiting[];
  /** Stopped: nothing goes out until the reader says so. */
  held: boolean;
  blocked: boolean;
  onSend: () => void;
  onEdit: (item: Waiting) => void;
  onRemove: (id: string) => void;
}) {
  if (!items.length) return null;
  return (
    <div className="mb-1 border-b border-line px-1.5 pb-1.5">
      <p className="flex items-center gap-2 py-1 text-2xs text-faint">
        <Clock3 className="size-3" aria-hidden />
        <span className="flex-1">{held ? "Waiting for you" : "Sent when the answer is done"}</span>
        {held ? (
          <Button type="button" size="sm" disabled={blocked} onClick={onSend}>
            <Play />
            Send
          </Button>
        ) : null}
      </p>
      <ul className="max-h-32 overflow-y-auto">
        {items.map((item) => (
          <li key={item.id} className="flex items-center gap-1 text-sm text-muted">
            <span className="min-w-0 flex-1 truncate" title={item.text}>
              {item.text}
              {item.files ? (
                <span className="text-faint"> + {item.files === 1 ? "1 file" : `${item.files} files`}</span>
              ) : null}
            </span>
            {item.files ? null : (
              <Button type="button" variant="ghost" size="iconSm" aria-label="Edit waiting message" onClick={() => onEdit(item)}>
                <Pencil />
              </Button>
            )}
            <Button type="button" variant="ghost" size="iconSm" aria-label="Remove waiting message" onClick={() => onRemove(item.id)}>
              <X />
            </Button>
          </li>
        ))}
      </ul>
    </div>
  );
}
