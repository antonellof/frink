import { useEffect, useRef } from "react";
import { useAuiState } from "@assistant-ui/react";
import * as Dialog from "@radix-ui/react-dialog";
import { Link } from "react-router";
import { Grid3x3, Maximize2, X } from "lucide-react";
import { Experts, WHAT_EXPERTS_ARE } from "@/components/experts/experts";
import { Button } from "@/components/ui/button";
import type { Offer } from "@/lib/experts";
import { useExpertsFeed } from "@/lib/use-experts";
import { cn } from "@/lib/utils";

/** At the top right of the chat, where the panel opens. */
export function ExpertsButton({
  offer,
  open,
  onOpen,
}: {
  offer: Offer;
  open: boolean;
  onOpen: (open: boolean) => void;
}) {
  if (offer.state === "unknown") return null;
  const off = offer.state === "none";
  const label = off ? offer.why : open ? "Hide the experts at work" : "Show the experts at work";
  return (
    <button
      type="button"
      // Not `disabled`: its reason has to be reachable.
      aria-disabled={off}
      aria-pressed={off ? undefined : open}
      aria-label={off ? `Experts at work: ${label}` : label}
      onClick={() => !off && onOpen(!open)}
      className={cn(
        // Clear of the scroll bar, and readable over a message on a narrow window.
        "absolute top-2 right-4 z-10 grid size-8 place-items-center rounded-full bg-bg/85",
        off ? "cursor-default text-faint" : "text-muted hover:bg-inset hover:text-fg",
        open && "bg-inset text-fg",
      )}
    >
      <Grid3x3 className="size-4" />
    </button>
  );
}

export function ExpertsPanel({
  beside,
  modelId,
  onClose,
}: {
  beside: boolean;
  modelId: string | null;
  onClose: () => void;
}) {
  const { feed, state } = useExpertsFeed(true, modelId);
  const running = useAuiState((s) => s.thread.isRunning);
  const ran = useRef(running);
  useEffect(() => {
    if (running && !ran.current) feed.answerBegins();
    ran.current = running;
  }, [running, feed]);
  const body = (
    <div className="min-h-0 flex-1 overflow-y-auto">
      <div className="space-y-4 px-4 pb-4">
        <p className="text-xs text-muted">{WHAT_EXPERTS_ARE}</p>
        <Experts feed={feed} state={state} wide={false} />
      </div>
    </div>
  );
  const page = (
    <Button asChild variant="ghost" size="iconSm">
      <Link to="/ui/experts" aria-label="Open as a page">
        <Maximize2 />
      </Link>
    </Button>
  );
  const heading = "min-w-0 flex-1 truncate text-sm font-semibold";
  const header = "flex shrink-0 items-center gap-1 px-4 pt-3 pb-2";
  if (beside)
    return (
      <aside aria-label="Experts at work" className="flex w-96 shrink-0 flex-col border-l border-line bg-bg xl:w-[28rem]">
        <div className={header}>
          <h2 className={heading}>Experts at work</h2>
          {page}
          <Button variant="ghost" size="iconSm" aria-label="Close" onClick={onClose}>
            <X />
          </Button>
        </div>
        {body}
      </aside>
    );
  return (
    <Dialog.Root open onOpenChange={(open) => !open && onClose()}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/40" />
        <Dialog.Content
          aria-describedby={undefined}
          // The sheet and not its first button, whose tooltip would cover the text.
          onOpenAutoFocus={(event) => {
            event.preventDefault();
            (event.currentTarget as HTMLElement).focus();
          }}
          className="animate-in slide-in-from-right fixed inset-y-0 right-0 z-50 flex w-full max-w-md flex-col border-l border-line bg-bg pt-[env(safe-area-inset-top)] pb-[env(safe-area-inset-bottom)] shadow-pop outline-none motion-reduce:animate-none"
        >
          <div className={header}>
            <Dialog.Title className={heading}>Experts at work</Dialog.Title>
            {page}
            <Dialog.Close asChild>
              <Button variant="ghost" size="iconSm" aria-label="Close">
                <X />
              </Button>
            </Dialog.Close>
          </div>
          {body}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
