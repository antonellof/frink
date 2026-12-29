import assert from "node:assert/strict";
import { test } from "node:test";
import { chatPath, chatTabs, closed, closeTabs, followed, followRoute, hasTabs, keepTabs, openTab, parseTabs, stepped } from "./chat-tabs.ts";

const tabs = (ids: string, current: string | null) => ({ ids: ids.split(" ").filter(Boolean), current });

test("a chat is shown in the tab one is in, and a new chat keeps its tab when it gets a name", () => {
  assert.deepEqual(followed(tabs("", null), "a"), tabs("a", "a"));
  assert.deepEqual(followed(tabs("a b c", "b"), "d"), tabs("a d c", "d"));
  assert.deepEqual(followed(tabs("a new", "new"), "b"), tabs("a b", "b"));
  assert.deepEqual(followed(tabs("a b", null), "c"), tabs("a b c", "c"));
});

test("a chat that is open is gone to, and a new chat left for it closes", () => {
  assert.deepEqual(followed(tabs("a b", "a"), "b"), tabs("a b", "b"));
  assert.deepEqual(followed(tabs("a new b", "new"), "b"), tabs("a b", "b"));
  // The same address twice is no leaving.
  assert.deepEqual(followed(tabs("a new", "new"), "new"), tabs("a new", "new"));
});

test("closing the tab on the screen goes left, then right, then to a new chat", () => {
  assert.deepEqual(closed(tabs("a b c", "b"), ["b"]), tabs("a c", "a"));
  assert.deepEqual(closed(tabs("a b c", "a"), ["a"]), tabs("b c", "b"));
  assert.deepEqual(closed(tabs("a b c", "c"), ["b", "c"]), tabs("a", "a"));
  assert.deepEqual(closed(tabs("a b c", "b"), ["a", "b"]), tabs("c", "c"));
  assert.deepEqual(closed(tabs("a", "a"), ["a"]), tabs("", "new"));
  assert.deepEqual(closed(tabs("a b", "a"), ["b", "x"]), tabs("a", "a"));
});

test("the next and the last tab go round the end", () => {
  assert.equal(stepped(tabs("a b c", "c"), 1), "a");
  assert.equal(stepped(tabs("a b c", "a"), -1), "c");
  assert.equal(stepped(tabs("a b c", "b"), -1), "a");
  assert.equal(stepped(tabs("a b", null), -1), "b");
  assert.equal(stepped(tabs("", null), 1), null);
});

test("saved tabs are read back once each, and what is not one is dropped", () => {
  assert.deepEqual(parseTabs(["a", 3, "a", "", "b"]), tabs("a b", null));
  assert.deepEqual(parseTabs({ ids: ["a"] }), tabs("", null));
});

test("a tab is added behind the one on the screen, and a chat the server lost goes", () => {
  followRoute("a");
  assert.equal(hasTabs(), false);
  openTab("b/c");
  openTab("b/c");
  openTab("gone");
  assert.deepEqual(chatTabs(), tabs("a b/c gone", "a"));
  // The one on the screen may be too new for the list.
  keepTabs(new Set(["b/c"]));
  assert.deepEqual(chatTabs(), tabs("a b/c", "a"));
  assert.equal(closeTabs(["a"]), "/ui/chat/b%2Fc");
  assert.equal(closeTabs(["b/c"]), "/ui/chat");
  assert.equal(chatPath("new"), "/ui/chat");
});
