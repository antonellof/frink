import { AttachmentPrimitive, useAuiState } from "@assistant-ui/react";
import { FileText, X } from "lucide-react";
import { ImageView } from "@/components/ui/image-view";

function useFile() {
  const name = useAuiState((s) => s.attachment.name);
  const image = useAuiState((s) => {
    const part = s.attachment.content?.find((p) => p.type === "image");
    return part?.type === "image" ? part.image : null;
  });
  const pages = useAuiState(
    (s) => s.attachment.content?.filter((p) => p.type === "image").length ?? 0,
  );
  return { name: pages > 1 ? `${name}, ${pages} pages` : name, image };
}

function FileChip({ name }: { name: string }) {
  return (
    <span className="flex h-14 max-w-56 items-center gap-2 rounded-xl border border-line bg-inset px-3 text-xs">
      <FileText className="size-4 shrink-0 text-faint" aria-hidden />
      <span className="truncate font-medium" title={name}>
        {name}
      </span>
    </span>
  );
}

/** A file waiting in the composer: small, and removable. */
export function ComposerAttachment() {
  const { name, image } = useFile();
  return (
    <AttachmentPrimitive.Root className="relative">
      {image ? (
        <ImageView src={image} name={name} className="size-14 object-cover" />
      ) : (
        <FileChip name={name} />
      )}
      <AttachmentPrimitive.Remove
        aria-label={`Remove ${name}`}
        className="absolute -top-1.5 -right-1.5 grid size-5 place-items-center rounded-full border border-line bg-raised text-muted hover:border-line-strong hover:text-fg"
      >
        <X className="size-3" />
      </AttachmentPrimitive.Remove>
    </AttachmentPrimitive.Root>
  );
}

/** A file in a sent message: large enough to see. */
export function MessageAttachment() {
  const { name, image } = useFile();
  return image ? (
    <ImageView src={image} name={name} className="max-h-72 max-w-full sm:max-w-sm" />
  ) : (
    <FileChip name={name} />
  );
}
