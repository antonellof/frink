import assert from "node:assert/strict";
import { test } from "node:test";
import type { ConversationSummary } from "./conversations.ts";
import { fmtAgo } from "./format.ts";
import { marked, searchSections, SECTION_LIMIT, steppedRow, type SearchIn } from "./search.ts";
import { SETTING_FACTS } from "./setting-facts.ts";

const NOW = new Date(2026, 11, 29, 12).getTime();
const chat = (id: string, daysAgo: number, rest: Partial<ConversationSummary> = {}) =>
  ({ id, title: id, updated_at: NOW / 1000 - daysAgo * 86400, ...rest }) as ConversationSummary;
const actions = [
  { id: "new", label: "New chat", to: "/ui/chat", keys: "O" },
  { id: "models", label: "Models", to: "/ui/models" },
];
const look = (next: Partial<SearchIn>) =>
  searchSections({ query: "", chats: [], found: [], models: [], actions, now: NOW, opened: null, ...next });
const ids = (sections: ReturnType<typeof look>) => sections.map((s) => [s.id, ...s.hits.map((h) => h.id)]);

test("before anything is typed: the newest chats, none archived, and what has a key", () => {
  const chats = [chat("a", 3), chat("b", 1), chat("gone", 0, { archived: true })];
  assert.deepEqual(ids(look({ chats })), [
    ["chats", "chat:b", "chat:a"],
    ["actions", "new"],
  ]);
});

test("a chat is found once: by its name, or else in its messages; archived ones last", () => {
  const chats = [chat("Rome", 5), chat("Rome old", 0, { archived: true }), chat("b", 1), chat("c", 2)];
  const found = [{ ...chats[0], snippet: "…Rome…" }, { ...chats[2], snippet: "…to Rome…" }, chats[3]];
  const [named, messages, last] = look({ chats, found, query: "rome" });
  assert.deepEqual(named.hits.map((h) => [h.kind, h.label]), [["chat", "Rome"], ["archived", "Rome old"]]);
  assert.deepEqual(messages.hits.map((h) => [h.kind, h.label, h.snippet]), [["message", "b", "…to Rome…"]]);
  assert.equal(last.hits.at(-1)?.to, "/ui/models?view=explore&q=rome");
});

test("models, settings and pages lead to where they are", () => {
  const hits = look({ query: "MODEL", models: [{ id: "org/a model?", size_bytes: 1024 }] }).flatMap((s) => s.hits);
  const to = (id: string) => hits.find((h) => h.id === id)?.to;
  assert.equal(to("model:org/a model?"), "/ui/models?model=org%2Fa%20model%3F");
  assert.equal(to("setting:makerIcons"), "#settings/display/makerIcons");
  assert.equal(to("models"), "/ui/models");
});

test("a setting called so comes before one that only mentions it", () => {
  const section = look({ query: "temperature" }).find((s) => s.id === "settings");
  assert.equal(section?.hits[0].label, "temperature");
  assert.ok(section.hits.length > 1);
});

test("a section shows a few, and all of them once it is opened, alone", () => {
  const chats = Array.from({ length: SECTION_LIMIT + 3 }, (_, i) => chat(`c${i}`, i));
  assert.deepEqual(look({ chats }).map((s) => [s.id, s.hits.length, s.more])[0], ["chats", SECTION_LIMIT, 3]);
  assert.deepEqual(look({ chats, opened: "chats" }).map((s) => [s.id, s.hits.length, s.more]), [
    ["chats", SECTION_LIMIT + 3, 0],
  ]);
  const one = look({ chats: chats.slice(0, SECTION_LIMIT + 1) })[0];
  assert.deepEqual([one.hits.length, one.more], [SECTION_LIMIT + 1, 0]);
});

test("the arrows go round, and start again when their row has gone", () => {
  assert.equal(steppedRow(["a", "b"], "b", 1), "a");
  assert.equal(steppedRow(["a", "b"], "a", -1), "b");
  assert.equal(steppedRow(["a", "b"], null, 1), "b");
  assert.equal(steppedRow(["a", "b"], "gone", 1), "b");
  assert.equal(steppedRow([], "a", 1), null);
});

test("the words found are marked, and are text and not a pattern", () => {
  assert.deepEqual(marked("to Rome (May)", "(may) rome"), [
    { text: "to ", hit: false },
    { text: "Rome", hit: true },
    { text: " ", hit: false },
    { text: "(May)", hit: true },
  ]);
  assert.deepEqual(marked("a.b", " "), [{ text: "a.b", hit: false }]);
});

test("how long ago", () => {
  const ago = (seconds: number) => fmtAgo(NOW / 1000 - seconds, NOW);
  assert.deepEqual([5, 60, 7300, 86_400, 3 * 86_400].map(ago), [
    "just now",
    "1 minute ago",
    "2 hours ago",
    "1 day ago",
    "3 days ago",
  ]);
  assert.doesNotMatch(ago(40 * 86_400), /ago/);
});

test("no two settings share an id: it is their address", () => {
  assert.equal(new Set(SETTING_FACTS.map((f) => f.id)).size, SETTING_FACTS.length);
});
