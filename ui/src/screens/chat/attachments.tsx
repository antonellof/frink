import { Fragment } from "react";
import * as Dialog from "@radix-ui/react-dialog";
import { AttachmentPrimitive, useAuiState } from "@assistant-ui/react";
import { FileText, X } from "lucide-react";
import { CopyButton } from "@/components/ui/copy-button";
import { ImageView } from "@/components/ui/image-view";
import { Window } from "@/components/ui/window";
import { fmtBytes, fmtInt } from "@/lib/format";
import { HighlightedCode } from "@/screens/chat/code";

function useFile() {
  const name = useAuiState((s) => s.attachment.name);
  const image = useAuiState((s) => {
    const part = s.attachment.content?.find((p) => p.type === "image");
    return part?.type === "image" ? part.image : null;
  });
  const pages = useAuiState(
    (s) => s.attachment.content?.filter((p) => p.type === "image").length ?? 0,
  );
  const text = useAuiState((s) => {
    const part = s.attachment.content?.find((p) => p.type === "text");
    return part?.type === "text" ? part.text : "";
  });
  return { text, name: pages > 1 ? `${name}, ${pages} pages` : name, image };
}

/** The words of the language a file's name says it is in. */
const languageOf = (name: string) => /\.(\w+)$/.exec(name)?.[1].toLowerCase();

/** A text file, which opens to be read when pressed. */
function FileChip({ name, text }: { name: string; text: string }) {
  return (
    <Dialog.Root>
      <Dialog.Trigger asChild>
        <button
          type="button"
          aria-label={`Open ${name}`}
          className="flex h-14 max-w-56 items-center gap-2 rounded-xl border border-line bg-inset px-3 text-xs hover:border-line-strong"
        >
          <FileText className="size-4 shrink-0 text-faint" aria-hidden />
          <span className="truncate font-medium">{name}</span>
        </button>
      </Dialog.Trigger>
      <Window
        title={name}
        className="max-w-4xl"
        actions={<CopyButton getText={() => text} label="Copy the text" />}
      >
        <p className="px-5 pb-2 text-xs text-muted">
          {fmtInt(text.split("\n").length)} lines · {fmtBytes(new Blob([text]).size)}
        </p>
        <pre className="aui-md min-h-0 flex-1 overflow-auto border-t border-line px-5 py-3 font-mono text-xs whitespace-pre-wrap [overflow-wrap:anywhere]">
          <HighlightedCode as={Fragment} language={languageOf(name)} code={text} />
        </pre>
      </Window>
    </Dialog.Root>
  );
}

/** A file waiting in the composer: small, and removable. */
export function ComposerAttachment() {
  const { name, image, text } = useFile();
  return (
    <AttachmentPrimitive.Root className="relative">
      {image ? (
        <ImageView src={image} name={name} className="size-14 object-cover" />
      ) : (
        <FileChip name={name} text={text} />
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
  const { name, image, text } = useFile();
  return image ? (
    <ImageView src={image} name={name} className="max-h-72 max-w-full sm:max-w-sm" />
  ) : (
    <FileChip name={name} text={text} />
  );
}
