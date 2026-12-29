// Changing a turn's words without asking the model again.

import type { ExportedItem, ExportedRepository } from "./conversations.ts";

/** Marks an answer a person rewrote, in the message's `metadata.custom`. */
export const EDITED_KEY = "edited";

type Message = ExportedItem["message"];

/**
 * The chat with `messageId` reworded, and what follows it still below.
 *
 * The store only appends, so nothing is changed in place: the new wording
 * is another version of the turn, and the rest of the open branch is copied
 * under it. The old version keeps its own.
 */
export function withEdit(
  chat: ExportedRepository,
  messageId: string,
  change: (message: Message) => Message,
  newId: () => string,
): ExportedRepository {
  const byId = new Map(chat.messages.map((item) => [item.message.id, item]));
  const branch: ExportedItem[] = [];
  for (let at = byId.get(chat.headId ?? undefined); at; at = byId.get(at.parentId ?? undefined)) {
    branch.unshift(at);
    if (at.message.id === messageId) break;
  }
  if (branch[0]?.message.id !== messageId) return chat;

  let parentId = branch[0].parentId;
  const copies = branch.map(({ message, ...item }, i) => {
    const id = newId();
    const copy = { ...item, parentId, message: { ...(i ? message : change(message)), id } };
    parentId = id;
    return copy;
  });
  return { ...chat, headId: parentId, messages: [...chat.messages, ...copies] };
}

/** `message` saying `text`. An answer loses what was measured about it: the
 * model did not write this one. */
export function reworded(message: Message, text: string): Message {
  const content = [
    ...message.content.filter((part) => part.type !== "text"),
    { type: "text", text },
  ];
  if (message.role !== "assistant") return { ...message, content };
  const { stats: _stats, ...custom } = (message.metadata?.custom ?? {}) as Record<string, unknown>;
  return {
    ...message,
    content,
    status: { type: "complete", reason: "unknown" },
    metadata: { ...message.metadata, custom: { ...custom, [EDITED_KEY]: true } },
  };
}
