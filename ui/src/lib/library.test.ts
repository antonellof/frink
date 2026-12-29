import assert from "node:assert/strict";
import { test } from "node:test";
import type { ConversationSummary } from "./conversations.ts";
import { foundChats, librarySections } from "./library.ts";

const NOW = new Date(2026, 11, 29, 12).getTime();
const chat = (id: string, daysAgo: number, rest: Partial<ConversationSummary> = {}) =>
  ({ id, title: id, updated_at: NOW / 1000 - daysAgo * 86400, ...rest }) as ConversationSummary;

test("each chat is in one section, and the sections keep their order", () => {
  const sections = librarySections(
    [
      chat("old", 30),
      chat("work", 0, { group: "Work" }),
      chat("away", 0, { archived: true, pinned: true, group: "Work" }),
      chat("now", 0),
      chat("odd", 1, { group: "Today" }),
      chat("week", 5),
      chat("day", 1),
      chat("pin", 9, { pinned: true, group: "Work" }),
    ],
    NOW,
  );
  assert.deepEqual(
    sections.map((s) => [s.kind, s.label, ...s.entries.map((e) => e.id)]),
    [
      ["pinned", "Pinned", "pin"],
      ["group", "Today", "odd"],
      ["group", "Work", "work"],
      ["recent", "Today", "now"],
      ["recent", "Yesterday", "day"],
      ["recent", "Previous 7 days", "week"],
      ["recent", "Older", "old"],
      ["archived", "Archived", "away"],
    ],
  );
});

test("a search finds names here and words in messages through the server", () => {
  const chats = [chat("Rome in May", 0), chat("b", 1), chat("c", 2)];
  const found = [{ ...chats[1], snippet: "…to Rome…" }, chats[2]];
  assert.deepEqual(foundChats(chats, found, " may rome"), [chats[0], { ...chats[1], snippet: "…to Rome…" }]);
  assert.deepEqual(foundChats(chats, [], "rome paris"), []);
});
