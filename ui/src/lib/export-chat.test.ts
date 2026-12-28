// The exported file holds the branch on screen, and nothing twice.

import assert from "node:assert/strict";
import { test } from "node:test";

import type { Conversation } from "./conversations.ts";
import { activeBranch, conversationToMarkdown, exportName } from "./export-chat.ts";

const node = (id: string, parent_id: string | null, role: string, content: string, custom = {}) => ({
  id,
  parent_id,
  role,
  content,
  created_at: 0,
  metadata: { custom },
});
const PNG = "data:image/png;base64,iVBORw0KGgo=";
const chat = {
  id: "c1",
  title: "Cats / dogs?",
  model: "m",
  head_id: "a2",
  messages: [
    node("u1", null, "user", "Which?", {
      attachments: [{ kind: "image", name: "a.png", data: PNG }, { kind: "text", name: "n.md", data: "x" }],
    }),
    node("a1", "u1", "assistant", "A dog."),
    node("a2", "u1", "assistant", "A cat."),
  ],
} as unknown as Conversation;

test("the selected branch, with its images", () => {
  assert.equal(
    conversationToMarkdown(chat),
    `# Cats / dogs?\n\nModel: m\n\n## You\n\n![a.png](${PNG})\n\n*Attached: n.md*\n\nWhich?\n\n## Assistant\n\nA cat.\n`,
  );
});

test("a parent loop ends", () => {
  const loop = {
    ...chat,
    head_id: "b",
    messages: [node("a", "b", "user", "1"), node("b", "a", "assistant", "2")],
  } as unknown as Conversation;
  assert.deepEqual(activeBranch(loop).map((m) => m.id), ["a", "b"]);
});

test("a title becomes a file name", () => {
  assert.equal(exportName(chat), "Cats-dogs.md");
  assert.equal(exportName({ id: "x", title: "È già tardi" }), "È-già-tardi.md");
  assert.equal(exportName({ id: "x", title: "///" }), "chat.md");
});

test("a long title makes a file name every system takes", () => {
  assert.equal(exportName({ id: "x", title: "a".repeat(200) }), `${"a".repeat(60)}.md`);
});
