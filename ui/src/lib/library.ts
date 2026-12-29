// How the saved chats are laid out: the pinned ones, the groups, the rest
// by when they were last used, and the archive.

import { conversationLabel, type ConversationSummary } from "./conversations.ts";

export type RecencyBucket = "Today" | "Yesterday" | "Previous 7 days" | "Older";

const BUCKETS: RecencyBucket[] = ["Today", "Yesterday", "Previous 7 days", "Older"];

/**
 * Which bucket a conversation falls in by its `updated_at` (seconds),
 * against `now` (milliseconds). Local-midnight boundaries, as every
 * chat client draws them.
 */
export function recencyBucket(updatedAtSeconds: number, now: number): RecencyBucket {
  const startOfToday = new Date(now);
  startOfToday.setHours(0, 0, 0, 0);
  const day = 24 * 60 * 60 * 1000;
  const at = updatedAtSeconds * 1000;
  if (at >= startOfToday.getTime()) return "Today";
  if (at >= startOfToday.getTime() - day) return "Yesterday";
  if (at >= startOfToday.getTime() - 7 * day) return "Previous 7 days";
  return "Older";
}

export type Section = {
  kind: "pinned" | "group" | "recent" | "archived" | "found";
  label: string;
  entries: ConversationSummary[];
};

export function librarySections(chats: readonly ConversationSummary[], now: number): Section[] {
  const by = new Map<string, Section>();
  for (const chat of chats) {
    const [kind, label]: [Section["kind"], string] = chat.archived
      ? ["archived", "Archived"]
      : chat.pinned
        ? ["pinned", "Pinned"]
        : chat.group
          ? ["group", chat.group]
          : ["recent", recencyBucket(chat.updated_at, now)];
    // A group can be called "Today".
    const key = `${kind}:${label}`;
    const section = by.get(key) ?? { kind, label, entries: [] };
    section.entries.push(chat);
    by.set(key, section);
  }
  const all = [...by.values()];
  const of = (kind: Section["kind"]) => all.filter((section) => section.kind === kind);
  return [
    ...of("pinned"),
    ...of("group").sort((a, b) => a.label.localeCompare(b.label)),
    ...BUCKETS.flatMap((label) => of("recent").filter((section) => section.label === label)),
    ...of("archived"),
  ];
}

/**
 * The chats that have the words in their name, or that the server found
 * them in: those carry a `snippet`. An older server searches nothing and
 * lists every chat, without one.
 */
export function foundChats(
  chats: readonly ConversationSummary[],
  found: readonly ConversationSummary[],
  query: string,
): ConversationSummary[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  const snippets = new Map(found.map(({ id, snippet }) => [id, snippet]));
  return chats.flatMap((chat) => {
    const name = conversationLabel(chat).toLowerCase();
    if (words.every((word) => name.includes(word))) return [chat];
    const snippet = snippets.get(chat.id);
    return snippet ? [{ ...chat, snippet }] : [];
  });
}
