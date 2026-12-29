import { useEffect, useRef } from "react";
import { useAui, useAuiState } from "@assistant-ui/react";
import { useSearchParams } from "react-router";
import { loadDrafts, NEW_CHAT, saveDraft } from "@/lib/drafts";

/** The files added in each chat and not sent. A reload forgets them: they
 * can be larger than the browser's storage. */
const files = new Map<string, File[]>();

/** Keeps what is in the composer with the chat it was put in. */
export function useDraft(conversationId: string | null) {
  const aui = useAui();
  const text = useAuiState((s) => s.composer.text);
  const chat = conversationId ?? NEW_CHAT;
  const last = useRef<string | null>(null);

  useEffect(() => {
    if (last.current === chat) {
      const timer = setTimeout(() => saveDraft(chat, text), 300);
      return () => clearTimeout(timer);
    }
    const from = last.current;
    last.current = chat;
    // A new chat gets its id with its first answer. What has been typed
    // since goes with it.
    if (from === NEW_CHAT && aui.thread.getState().messages.length) {
      saveDraft(NEW_CHAT, "");
      saveDraft(chat, text);
      return;
    }
    if (from !== null) {
      saveDraft(from, text);
      const added = aui.composer.getState().attachments;
      files.set(
        from,
        added.flatMap((one) => one.file ?? []),
      );
      if (added.length) aui.composer.clearAttachments();
    }
    for (const file of files.get(chat) ?? []) {
      // Refused now, by a model that reads no images: the composer says so.
      aui.composer.addAttachment(file).catch(() => {});
    }
    aui.composer.setText(loadDrafts()[chat] ?? "");
  }, [aui, chat, text]);
}

/** `/ui/chat?q=text` writes the text in the box. It is not sent: a link
 * from elsewhere must not start a generation. */
export function useLinkedText() {
  const aui = useAui();
  const [params, setParams] = useSearchParams();
  const linked = params.get("q");
  useEffect(() => {
    if (linked === null) return;
    aui.composer.setText(linked);
    setParams({}, { replace: true });
  }, [aui, linked, setParams]);
}
