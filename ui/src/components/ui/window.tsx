import type { ReactNode } from "react";
import * as Dialog from "@radix-ui/react-dialog";
import { X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

/** A window over the page, inside a `Dialog.Root`: its title, what can be
 * done beside it, and what it shows. */
export function Window({
  title,
  actions,
  className,
  onClosed,
  children,
}: {
  title: string;
  actions?: ReactNode;
  className?: string;
  /** Takes the focus, when nothing on the page opened it. */
  onClosed?: () => void;
  children: ReactNode;
}) {
  return (
    <Dialog.Portal>
      <Dialog.Overlay className="fixed inset-0 z-50 bg-black/40 backdrop-blur-xs data-[state=open]:animate-in data-[state=open]:fade-in-0" />
      <Dialog.Content
        aria-describedby={undefined}
        onCloseAutoFocus={(e) => {
          if (!onClosed) return;
          e.preventDefault();
          onClosed();
        }}
        className={cn(
          "fixed top-1/2 left-1/2 z-50 flex max-h-[calc(100dvh-2rem)] w-[calc(100vw-2rem)] -translate-x-1/2 -translate-y-1/2 flex-col overflow-hidden rounded-2xl border border-line bg-bg shadow-pop outline-none data-[state=open]:animate-in data-[state=open]:fade-in-0",
          className,
        )}
      >
        <div className="flex shrink-0 items-center gap-1 px-5 pt-4 pb-3">
          <Dialog.Title className="min-w-0 flex-1 truncate text-lg font-semibold">{title}</Dialog.Title>
          {actions}
          <Dialog.Close asChild>
            <Button variant="ghost" size="iconSm" aria-label="Close">
              <X />
            </Button>
          </Dialog.Close>
        </div>
        {children}
      </Dialog.Content>
    </Dialog.Portal>
  );
}
