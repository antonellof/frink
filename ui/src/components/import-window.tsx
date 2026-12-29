import { useState } from "react";
import * as Dialog from "@radix-ui/react-dialog";
import { Button } from "@/components/ui/button";
import { Window } from "@/components/ui/window";
import type { ChatFromFile } from "@/lib/chat-file";

export type Offered = { file: string; chats: ChatFromFile[] };

/** The chats a file holds, to choose from before any is added. */
export function ImportWindow({
  offered: { file, chats },
  onImport,
  onClose,
}: {
  offered: Offered;
  onImport: (chats: ChatFromFile[]) => void;
  onClose: () => void;
}) {
  const [left, setLeft] = useState<ReadonlySet<number>>(new Set());
  const taken = chats.filter((_, i) => !left.has(i));
  return (
    <Dialog.Root open onOpenChange={(open) => !open && onClose()}>
      <Window title="Import chats" className="max-w-lg">
        <p className="truncate px-5 pb-2 text-xs text-muted">From {file}</p>
        <ul className="min-h-0 flex-1 overflow-y-auto px-3">
          {chats.map((chat, i) => (
            <li key={i}>
              <label className="flex cursor-pointer items-center gap-3 rounded-lg px-2 py-2 text-sm hover:bg-inset">
                <input
                  type="checkbox"
                  checked={!left.has(i)}
                  onChange={() => {
                    const next = new Set(left);
                    if (!next.delete(i)) next.add(i);
                    setLeft(next);
                  }}
                  className="size-4 shrink-0 accent-ink"
                />
                <span className="min-w-0 flex-1">
                  <span className="block truncate">{chat.title || "Untitled chat"}</span>
                  <span className="block truncate text-xs text-faint">
                    {[
                      `${chat.messages.length} ${chat.messages.length === 1 ? "message" : "messages"}`,
                      chat.messages.find((message) => message.role === "user")?.content.trim(),
                    ]
                      .filter(Boolean)
                      .join(" · ")}
                  </span>
                </span>
              </label>
            </li>
          ))}
        </ul>
        <div className="flex shrink-0 items-center justify-between gap-3 border-t border-line px-5 py-3">
          <button
            type="button"
            className="text-xs text-muted hover:text-fg"
            onClick={() => setLeft(new Set(left.size ? [] : chats.keys()))}
          >
            {left.size ? "Select all" : "Select none"}
          </button>
          <Button disabled={!taken.length} onClick={() => onImport(taken)}>
            Import {taken.length === 1 ? "1 chat" : `${taken.length} chats`}
          </Button>
        </div>
      </Window>
    </Dialog.Root>
  );
}
