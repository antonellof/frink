// A conversation as a Markdown file.

import { ATTACHMENTS_KEY, parseAttached } from "./attachments.ts";
import { conversationLabel, type Conversation, type StoredMessage } from "./conversations.ts";

/** The turns on screen: the selected leaf and its ancestors, oldest
 * first. Other branches are versions the user moved away from. */
export function activeBranch(conversation: Conversation): StoredMessage[] {
  const byId = new Map(conversation.messages.map((m) => [m.id, m]));
  const out: StoredMessage[] = [];
  let at = byId.get(conversation.head_id ?? "") ?? conversation.messages.at(-1);
  // Deleting as it goes ends the walk on a parent that points back.
  while (at && byId.delete(at.id)) {
    out.unshift(at);
    at = byId.get(at.parent_id ?? "");
  }
  return out;
}

const WHO: Record<string, string> = { user: "You", assistant: "Assistant", system: "System" };

export function conversationToMarkdown(conversation: Conversation): string {
  const head = [`# ${conversationLabel(conversation)}`];
  if (conversation.model) head.push(`Model: ${conversation.model}`);
  const turns = activeBranch(conversation).map((message) => {
    const custom = message.metadata?.custom as Record<string, unknown> | undefined;
    const files = parseAttached(custom?.[ATTACHMENTS_KEY]).map((file) =>
      file.kind === "image" ? `![${file.name.replace(/[[\]\n]/g, " ")}](${file.data})` : `*Attached: ${file.name}*`,
    );
    return [`## ${WHO[message.role] ?? message.role}`, ...files, message.content.trim()]
      .filter(Boolean)
      .join("\n\n");
  });
  return `${[...head, ...turns].join("\n\n")}\n`;
}

/** A file name from a title: readable, and safe on every system. */
export function exportName(conversation: Pick<Conversation, "id" | "title">): string {
  const name = conversationLabel(conversation)
    .normalize("NFC")
    .replace(/[^\p{L}\p{N}]+/gu, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 60);
  return `${name || "chat"}.md`;
}
