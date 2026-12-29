import * as Dialog from "@radix-ui/react-dialog";
import { X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { MOD } from "@/lib/screens";

/** One line per key the app answers to. The keys themselves are bound in
 * `app-shell.tsx` and in the composer. */
const SHORTCUTS: [string, string[]][] = [
  ["New chat", [MOD, "Shift", "O"]],
  ["Search chats", [MOD, "K"]],
  ["Close the tab", [MOD, "Shift", "X"]],
  ["The tab before, or the next", [MOD, "Alt", "Shift", "[ or ]"]],
  ["Rename the open chat", [MOD, "Shift", "E"]],
  ["Delete the open chat", [MOD, "Shift", "D"]],
  ["Choose a model", [MOD, "Shift", "M"]],
  ["Settings", [MOD, ","]],
  ["Show or hide the sidebar", [MOD, "Shift", "S"]],
  ["Send, or as set in Settings", ["Enter"]],
  ["New line", ["Shift", "Enter"]],
  ["Write a message", ["any letter"]],
  ["Create an image", ["/image"]],
  ["Stop the answer", ["Esc"]],
  ["This list", [MOD, "/"]],
];

export function ShortcutsDialog({
  open,
  onOpenChange,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/40 data-[state=open]:animate-in data-[state=open]:fade-in-0" />
        <Dialog.Content
          aria-describedby={undefined}
          className="fixed top-1/2 left-1/2 z-50 w-[min(26rem,calc(100vw-2rem))] -translate-x-1/2 -translate-y-1/2 rounded-2xl border border-line bg-raised p-4 shadow-pop outline-none"
        >
          <div className="mb-3 flex items-center">
            <Dialog.Title className="flex-1 text-sm font-semibold">
              Keyboard shortcuts
            </Dialog.Title>
            <Dialog.Close asChild>
              <Button variant="ghost" size="iconSm" aria-label="Close">
                <X />
              </Button>
            </Dialog.Close>
          </div>
          <dl className="space-y-2 text-sm">
            {SHORTCUTS.map(([what, keys]) => (
              <div key={what} className="flex items-center justify-between gap-4">
                <dt className="text-muted">{what}</dt>
                <dd className="flex gap-1">
                  {keys.map((key) => (
                    <kbd
                      key={key}
                      className="rounded border border-line bg-inset px-1.5 py-0.5 font-sans text-2xs"
                    >
                      {key}
                    </kbd>
                  ))}
                </dd>
              </div>
            ))}
          </dl>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
