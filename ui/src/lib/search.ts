// What the search window lists. Every result is a place to go, so a result
// is a label and an address; the window only draws them.

import { conversationLabel, type ConversationSummary } from "./conversations.ts";
import { chatPath } from "./chat-tabs.ts";
import { NEW_CHAT } from "./drafts.ts";
import { fmtAgo, fmtBytes, isNum } from "./format.ts";
import { foundChats } from "./library.ts";
import { matchesSetting, SETTING_FACTS, SETTING_SECTIONS, wordsOf } from "./setting-facts.ts";

export type HitKind = "chat" | "archived" | "message" | "model" | "setting" | "action" | "hub";

export type Hit = {
  /** One of a kind in the window: a row keeps its light while others arrive. */
  id: string;
  kind: HitKind;
  label: string;
  /** Said at its end: when, how large, in which section. */
  meta?: string;
  /** The text around what was found in a message. */
  snippet?: string;
  pinned?: boolean;
  /** The keys that do the same. */
  keys?: string;
  /** A path, or `#…` for a window over the page one is on. */
  to: string;
  /** The chat it opens, which can go in a tab of its own. */
  chat?: string;
};

export type HitSection = { id: string; title: string; hits: Hit[]; /** How many are not shown. */ more: number };

/** A section shows this many until it is opened. */
export const SECTION_LIMIT = 5;

export type SearchIn = {
  query: string;
  chats: readonly ConversationSummary[];
  /** What the server found in messages. */
  found: readonly ConversationSummary[];
  models: readonly { id: string; size_bytes?: number | null }[];
  /** Pages and commands; those with `keys` are offered before anything is typed. */
  actions: readonly Omit<Hit, "kind">[];
  /** ms: what "ago" is counted from. */
  now: number;
  /** The section shown whole. */
  opened: string | null;
};

const chatHit = (chat: ConversationSummary, now: number): Hit => ({
  id: `chat:${chat.id}`,
  kind: chat.archived ? "archived" : "chat",
  label: conversationLabel(chat),
  meta: fmtAgo(chat.updated_at, now),
  pinned: chat.pinned,
  to: chatPath(chat.id),
  chat: chat.id,
});

export function searchSections({ query, chats, found, models, actions, now, opened }: SearchIn): HitSection[] {
  const words = wordsOf(query);
  const newest = [...chats].sort((a, b) => b.updated_at - a.updated_at);
  const all: [string, string, Hit[]][] = [];

  if (!words.length) {
    all.push(["chats", "Recents", newest.filter((chat) => !chat.archived).map((chat) => chatHit(chat, now))]);
    all.push(["actions", "Actions", actions.filter((a) => a.keys).map((a) => ({ ...a, kind: "action" }))]);
  } else {
    const has = (text: string) => words.every((word) => text.toLowerCase().includes(word));
    const matches = foundChats(newest, found, query);
    const named = matches.filter((chat) => !chat.snippet).map((chat) => chatHit(chat, now));
    all.push(["chats", "Chats", [...named.filter((h) => h.kind === "chat"), ...named.filter((h) => h.kind === "archived")]]);
    all.push([
      "messages",
      "In messages",
      matches.flatMap((chat) =>
        chat.snippet ? [{ ...chatHit(chat, now), kind: "message" as const, snippet: chat.snippet }] : [],
      ),
    ]);
    all.push([
      "models",
      "Your models",
      models
        .filter((model) => has(model.id))
        .map((model) => ({
          id: `model:${model.id}`,
          kind: "model",
          label: model.id,
          meta: isNum(model.size_bytes) ? fmtBytes(model.size_bytes) : undefined,
          to: `/ui/models?model=${encodeURIComponent(model.id)}`,
        })),
    ]);
    const settings = SETTING_FACTS.filter((fact) => matchesSetting(fact, words));
    // Those called so before those that only mention it.
    const called = settings.filter((fact) => has(fact.label));
    all.push([
      "settings",
      "Settings",
      [...called, ...settings.filter((fact) => !called.includes(fact))].map((fact) => ({
        id: `setting:${fact.id}`,
        kind: "setting",
        label: fact.label,
        meta: SETTING_SECTIONS[fact.section],
        to: `#settings/${fact.section}/${fact.id}`,
      })),
    ]);
    all.push([
      "actions",
      "Actions",
      [
        ...actions.filter((a) => has(a.label)).map((a): Hit => ({ ...a, kind: "action" })),
        {
          id: "hub",
          kind: "hub",
          label: `Search Hugging Face for “${query.trim()}”`,
          to: `/ui/models?view=explore&q=${encodeURIComponent(query.trim())}`,
        },
      ],
    ]);
  }

  return all.flatMap(([id, title, hits]) => {
    if (!hits.length || (opened && opened !== id)) return [];
    // A row that says "1 more" takes the place of the one.
    const shown = opened === id || hits.length === SECTION_LIMIT + 1 ? hits : hits.slice(0, SECTION_LIMIT);
    return [{ id, title, hits: shown, more: hits.length - shown.length }];
  });
}

/** The row `by` places from `at`, round the end; the first when `at` has gone. */
export function steppedRow(rows: readonly string[], at: string | null, by: number): string | null {
  if (!rows.length) return null;
  const from = at === null ? 0 : Math.max(0, rows.indexOf(at));
  return rows[(from + by + rows.length) % rows.length];
}

/** `text` in pieces, the ones that a word of the query matched marked. */
export function marked(text: string, query: string): { text: string; hit: boolean }[] {
  const words = wordsOf(query).map((word) => word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  if (!words.length) return [{ text, hit: false }];
  return text
    .split(new RegExp(`(${words.join("|")})`, "i"))
    .map((piece, i) => ({ text: piece, hit: i % 2 === 1 }))
    .filter((piece) => piece.text);
}

export const NEW_CHAT_ACTION = { id: "new-chat", label: "New chat", to: chatPath(NEW_CHAT) };
