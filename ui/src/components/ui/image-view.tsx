import * as Dialog from "@radix-ui/react-dialog";
import { Download, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { saveFile } from "@/lib/download";
import { cn } from "@/lib/utils";

/** The file name an image is saved under. */
function fileName(name: string, src: string) {
  const type = /^data:image\/(\w+)/.exec(src)?.[1] ?? "png";
  const ext = type === "jpeg" ? "jpg" : type;
  return `${name.replace(/\.\w{1,5}$/, "") || "image"}.${ext}`;
}

/** An image in the page, which opens at full size when pressed. */
export function ImageView({
  src,
  name,
  className,
}: {
  src: string;
  name: string;
  className?: string;
}) {
  return (
    <Dialog.Root>
      <Dialog.Trigger asChild>
        <button
          type="button"
          aria-label={`Open ${name}`}
          className="block overflow-hidden rounded-xl border border-line bg-inset transition-colors hover:border-line-strong"
        >
          <img src={src} alt={name} className={cn("block object-contain", className)} />
        </button>
      </Dialog.Trigger>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/70 data-[state=open]:animate-in data-[state=open]:fade-in-0" />
        <Dialog.Content
          aria-describedby={undefined}
          className="fixed inset-4 z-50 flex flex-col gap-3 outline-none sm:inset-8"
        >
          <div className="flex items-center gap-2 rounded-xl border border-line bg-raised px-3 py-2">
            <Dialog.Title className="min-w-0 flex-1 truncate text-sm font-medium">
              {name}
            </Dialog.Title>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => saveFile(fileName(name, src), src)}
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
            <img src={src} alt={name} className="max-h-full max-w-full rounded-lg object-contain" />
          </Dialog.Close>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
