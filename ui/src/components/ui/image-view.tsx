import { useContext, useState } from "react";
import * as Dialog from "@radix-ui/react-dialog";
import { ChevronLeft, ChevronRight, Download, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { saveFile } from "@/lib/download";
import { cn } from "@/lib/utils";
import { GalleryContext } from "@/screens/chat/gallery-context";

/** The file name an image is saved under. */
function fileName(name: string, src: string) {
  const type = /^data:image\/(\w+)/.exec(src)?.[1] ?? "png";
  const ext = type === "jpeg" ? "jpg" : type;
  return `${name.replace(/\.\w{1,5}$/, "") || "image"}.${ext}`;
}

/** An image in the page, which opens at full size when pressed. The arrows
 * then go through the other images of the chat. */
export function ImageView({
  src,
  name,
  className,
  plain,
}: {
  src: string;
  name: string;
  className?: string;
  /** No frame of its own: what it is in has one. */
  plain?: boolean;
}) {
  const gallery = useContext(GalleryContext);
  const [shown, setShown] = useState([{ name, data: src }]);
  const [at, setAt] = useState(0);
  const here = shown[at];
  const several = shown.length > 1;
  const step = (by: number) => setAt((at + by + shown.length) % shown.length);
  return (
    <Dialog.Root
      onOpenChange={(open) => {
        if (!open) return;
        const all = gallery();
        const own = all.findIndex((image) => image.data === src);
        // One not sent yet is in no message, and is looked at alone.
        setShown(own < 0 ? [{ name, data: src }] : all);
        setAt(Math.max(own, 0));
      }}
    >
      <Dialog.Trigger asChild>
        <button
          type="button"
          aria-label={`Open ${name}`}
          className={cn(
            "block overflow-hidden",
            !plain && "rounded-xl border border-line bg-inset transition-colors hover:border-line-strong",
          )}
        >
          <img src={src} alt={name} className={cn("block object-contain", className)} />
        </button>
      </Dialog.Trigger>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/70 data-[state=open]:animate-in data-[state=open]:fade-in-0" />
        <Dialog.Content
          aria-describedby={undefined}
          onKeyDown={(event) => {
            if (!several) return;
            if (event.key === "ArrowLeft") step(-1);
            if (event.key === "ArrowRight") step(1);
          }}
          className="fixed inset-4 z-50 flex flex-col gap-3 outline-none sm:inset-8"
        >
          <div className="flex items-center gap-2 rounded-xl border border-line bg-raised px-3 py-2">
            <Dialog.Title className="min-w-0 flex-1 truncate text-sm font-medium">
              {here.name}
            </Dialog.Title>
            {several ? (
              <>
                <Button variant="ghost" size="iconSm" aria-label="Previous image" onClick={() => step(-1)}>
                  <ChevronLeft />
                </Button>
                <span className="font-mono text-2xs text-faint">
                  {at + 1} / {shown.length}
                </span>
                <Button variant="ghost" size="iconSm" aria-label="Next image" onClick={() => step(1)}>
                  <ChevronRight />
                </Button>
              </>
            ) : null}
            <Button
              variant="ghost"
              size="sm"
              onClick={() => saveFile(fileName(here.name, here.data), here.data)}
            >
              <Download />
              Save
            </Button>
            <Dialog.Close asChild>
              <Button variant="ghost" size="iconSm" aria-label="Close">
                <X />
              </Button>
            </Dialog.Close>
          </div>
          <Dialog.Close className="flex min-h-0 flex-1 items-center justify-center" tabIndex={-1}>
            {/* A drawing is dark lines on nothing. */}
            <img
              src={here.data}
              alt={here.name}
              className={cn(
                "max-h-full max-w-full rounded-lg object-contain",
                here.data.startsWith("data:image/svg") && "h-full bg-white p-3",
              )}
            />
          </Dialog.Close>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
