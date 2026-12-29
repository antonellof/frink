import { ComposerPrimitive, useAui, useAuiState } from "@assistant-ui/react";
import { Button } from "@/components/ui/button";
import { IMAGE_REQUEST_KEY } from "@/lib/attachments";
import type { ExportedRepository } from "@/lib/conversations";
import { reworded, withEdit } from "@/lib/edit-turn";
import { parseImageRequest } from "@/lib/image-server";
import { cn } from "@/lib/utils";
import { ComposerAttachment } from "@/screens/chat/attachments";

/**
 * Rewording a turn, of either side.
 *
 * Save keeps what was said after it. Send, for a question, asks again from
 * there; an image request stays one.
 */
export function EditComposer() {
  const aui = useAui();
  const request = useAuiState((s) => s.message.metadata.custom?.[IMAGE_REQUEST_KEY]);
  const isAnswer = useAuiState((s) => s.message.role === "assistant");
  const isRunning = useAuiState((s) => s.thread.isRunning);
  const isEmpty = useAuiState((s) => !s.composer.text.trim());
  // A file added here is only read when the turn is sent.
  const hasNewFile = useAuiState((s) => {
    const sent = new Set(s.message.attachments?.map((file) => file.id));
    return s.composer.attachments.some((file) => !sent.has(file.id));
  });

  const save = () => {
    const { text, attachments } = aui.composer.getState();
    const { id } = aui.message.getState();
    const kept = new Set(attachments.map((file) => file.id));
    const chat = aui.thread.export() as unknown as ExportedRepository;
    const next = withEdit(
      chat,
      id,
      (message) => {
        const files = message.attachments?.filter((file) => kept.has((file as { id: string }).id));
        return { ...reworded(message, text.trim()), ...(files ? { attachments: files } : {}) };
      },
      () => crypto.randomUUID(),
    );
    aui.composer.cancel();
    aui.thread.import(next as never);
  };

  return (
    <ComposerPrimitive.Root
      onSubmit={(event) => {
        if (isAnswer) {
          event.preventDefault();
          if (!isRunning && !isEmpty) save();
          return;
        }
        const imageRequest = parseImageRequest(request);
        if (!imageRequest) return;
        event.preventDefault();
        const text = aui.composer.getState().text.trim();
        const { id, parentId } = aui.message.getState();
        if (!text) return;
        aui.composer.cancel();
        aui.thread.append({
          parentId,
          sourceId: id,
          role: "user",
          content: [{ type: "text", text }],
          metadata: { custom: { [IMAGE_REQUEST_KEY]: imageRequest } },
        });
      }}
      className={cn(
        "w-full rounded-2xl border border-line bg-raised p-2",
        !isAnswer && "ml-auto max-w-[min(44rem,88%)]",
      )}
    >
      <div className="flex flex-wrap gap-2.5 px-1.5 pt-1.5 pb-1 empty:hidden">
        <ComposerPrimitive.Attachments components={{ Attachment: ComposerAttachment }} />
      </div>
      <ComposerPrimitive.Input
        autoFocus
        // An answer has lines of its own, so Enter makes one.
        submitMode={isAnswer ? "ctrlEnter" : "enter"}
        aria-label={isAnswer ? "Edit the answer" : "Edit the message"}
        dir="auto"
        className="w-full resize-none bg-transparent px-1.5 py-1 text-base outline-none"
      />
      <div className="mt-1.5 flex justify-end gap-2">
        <ComposerPrimitive.Cancel asChild>
          <Button variant="ghost" size="sm">
            Cancel
          </Button>
        </ComposerPrimitive.Cancel>
        <Button
          type="button"
          variant={isAnswer ? "primary" : "default"}
          size="sm"
          disabled={isRunning || isEmpty || hasNewFile}
          title={
            hasNewFile
              ? "A new file goes with Send"
              : "Keep the rest of the chat, and do not ask the model"
          }
          onClick={save}
        >
          Save
        </Button>
        {isAnswer ? null : (
          <Button type="submit" variant="primary" size="sm">
            Send
          </Button>
        )}
      </div>
    </ComposerPrimitive.Root>
  );
}
