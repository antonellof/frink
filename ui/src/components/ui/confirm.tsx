import { useRef, type ReactNode } from "react";
import * as Dialog from "@radix-ui/react-dialog";
import { Button } from "@/components/ui/button";

/**
 * Asks before what cannot be undone. The one way Studio asks it, so that
 * it looks and answers the same everywhere: Cancel has the keyboard, and
 * Escape or a press beside the window is a no.
 */
export function Confirm({
  open,
  title,
  action = "Delete",
  keep = "Cancel",
  onConfirm,
  onClose,
  children,
}: {
  open: boolean;
  title: string;
  /** What the button that does it says. */
  action?: string;
  /** And the one that does not. */
  keep?: string;
  onConfirm: () => void;
  onClose: () => void;
  /** What will happen. */
  children: ReactNode;
}) {
  const cancel = useRef<HTMLButtonElement>(null);
  const from = useRef<Element | null>(null);
  return (
    <Dialog.Root open={open} onOpenChange={(next) => !next && onClose()}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/40 backdrop-blur-xs data-[state=open]:animate-in data-[state=open]:fade-in-0" />
        <Dialog.Content
          role="alertdialog"
          // For React it is inside the row that opened it, whose own menu
          // is not meant here.
          onContextMenu={(e) => e.stopPropagation()}
          onOpenAutoFocus={(e) => {
            e.preventDefault();
            from.current = document.activeElement;
            cancel.current?.focus();
          }}
          onCloseAutoFocus={(e) => {
            e.preventDefault();
            if (from.current instanceof HTMLElement && from.current.isConnected) from.current.focus();
          }}
          className="fixed top-1/2 left-1/2 z-50 w-[min(28rem,calc(100vw-2rem))] -translate-x-1/2 -translate-y-1/2 rounded-2xl border border-line bg-bg p-5 shadow-pop outline-none data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:zoom-in-95"
        >
          <Dialog.Title className="text-lg font-semibold">{title}</Dialog.Title>
          <Dialog.Description className="mt-2 text-sm text-muted [overflow-wrap:anywhere]">
            {children}
          </Dialog.Description>
          <div className="mt-5 flex justify-end gap-2">
            <Dialog.Close asChild>
              <Button ref={cancel}>{keep}</Button>
            </Dialog.Close>
            <Button
              variant="danger"
              onClick={() => {
                onClose();
                onConfirm();
              }}
            >
              {action}
            </Button>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
