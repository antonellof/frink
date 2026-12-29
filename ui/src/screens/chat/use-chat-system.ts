import { useState } from "react";
import { useAuiState } from "@assistant-ui/react";
import { recordedSystem } from "@/lib/chat-context";
import { NEW_CHAT } from "@/lib/drafts";

/**
 * The open chat's own system prompt; `null` is none, and the one in
 * Settings applies.
 *
 * What was typed here holds until an answer records it.
 */
export function useChatSystem(conversationId: string | null) {
  const chat = conversationId ?? NEW_CHAT;
  const recorded = useAuiState((s) => recordedSystem(s.thread.messages));
  const started = useAuiState((s) => s.thread.messages.length > 0);
  const [edit, setEdit] = useState<{ chat: string; text: string } | null>(null);
  const [last, setLast] = useState(chat);
  if (last !== chat) {
    setLast(chat);
    // A new chat got its id: the same chat still.
    if (last === NEW_CHAT && started && edit?.chat === NEW_CHAT) setEdit({ ...edit, chat });
    else setEdit(null);
  }
  const system = edit?.chat === chat ? edit.text : recorded;
  return [system, (text: string) => setEdit({ chat, text })] as const;
}
