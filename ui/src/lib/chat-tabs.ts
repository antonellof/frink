// The open chats, as a row of tabs.
//
// As in a browser, and in llama.cpp's web UI: going to a chat shows it in the
// tab one is in, and only asking for a tab adds one. The address says which
// chat is on the screen; this only remembers which others are open.

import { CONVERSATIONS_CHANGED } from "./conversations.ts";
import { NEW_CHAT } from "./drafts.ts";

export type Tabs = {
  /** Chat ids in the order of the row, and at most one `NEW_CHAT`. */
  ids: readonly string[];
  /** The tab last on the screen. */
  current: string | null;
};

const KEY = "frink.studio.tabs.v1";

/** The address of a chat, or of a new one. */
export const chatPath = (id: string | null) =>
  id && id !== NEW_CHAT ? `/ui/chat/${encodeURIComponent(id)}` : "/ui/chat";

/** The page went to `id`: to its tab, or in the tab it was in. */
export function followed({ ids, current }: Tabs, id: string): Tabs {
  if (ids.includes(id)) {
    // A new chat that was left has nothing to keep: its text is a draft.
    const left = current === NEW_CHAT && id !== NEW_CHAT;
    return { ids: left ? ids.filter((tab) => tab !== NEW_CHAT) : ids, current: id };
  }
  const here = current !== null && ids.includes(current);
  return { ids: here ? ids.map((tab) => (tab === current ? id : tab)) : [...ids, id], current: id };
}

/** `tabs` without `gone`. When the tab on the screen is among them, the
 * nearest one left of it is next, or else the nearest one right of it. */
export function closed({ ids, current }: Tabs, gone: readonly string[]): Tabs {
  const stays = (id: string) => !gone.includes(id);
  const rest = ids.filter(stays);
  if (current === null || stays(current)) return { ids: rest, current };
  const at = ids.indexOf(current);
  const next = ids.slice(0, at).filter(stays).at(-1) ?? ids.slice(at).find(stays);
  return { ids: rest, current: next ?? NEW_CHAT };
}

/** The tab `by` places from the current one, round the end. */
export function stepped({ ids, current }: Tabs, by: 1 | -1): string | null {
  if (!ids.length) return null;
  const at = current === null ? -1 : ids.indexOf(current);
  if (at < 0) return by > 0 ? ids[0] : ids[ids.length - 1];
  return ids[(at + by + ids.length) % ids.length];
}

export function parseTabs(value: unknown): Tabs {
  const ids = Array.isArray(value) ? value.filter((id): id is string => typeof id === "string" && !!id) : [];
  return { ids: [...new Set(ids)], current: null };
}

let now: Tabs | null = null;
const listeners = new Set<() => void>();

export function chatTabs(): Tabs {
  if (now) return now;
  try {
    now = parseTabs(JSON.parse(localStorage.getItem(KEY) ?? "null"));
  } catch {
    now = { ids: [], current: null };
  }
  return now;
}

export function onTabsChange(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

function set(next: Tabs) {
  const { ids, current } = chatTabs();
  if (next.current === current && next.ids.join("\n") === ids.join("\n")) return;
  now = next;
  try {
    localStorage.setItem(KEY, JSON.stringify(next.ids));
  } catch {
    /* private browsing: they last until the page closes */
  }
  for (const listener of listeners) listener();
}

/** With one chat open there is no row. */
export const hasTabs = () => chatTabs().ids.length > 1;

export const followRoute = (id: string) => set(followed(chatTabs(), id));

/** Adds a tab at the end, without going to it. */
export function openTab(id: string) {
  const { ids, current } = chatTabs();
  if (!ids.includes(id)) set({ ids: [...ids, id], current });
}

/** Closes tabs, and says where the page should be then. No chat is deleted. */
export function closeTabs(gone: readonly string[]): string {
  set(closed(chatTabs(), gone));
  return chatPath(chatTabs().current);
}

/** Drops the tabs of chats the server no longer has. */
export function keepTabs(known: ReadonlySet<string>) {
  const { ids, current } = chatTabs();
  // The one on the screen can be newer than the list.
  closeTabs(ids.filter((id) => id !== NEW_CHAT && id !== current && !known.has(id)));
}

if (typeof window !== "undefined") {
  window.addEventListener(CONVERSATIONS_CHANGED, (event) => {
    const change = (event as CustomEvent<{ id?: string; deleted?: boolean } | null>).detail;
    if (change?.deleted && change.id) closeTabs([change.id]);
  });
}
