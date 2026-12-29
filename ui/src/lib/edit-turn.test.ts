// An edit that is only saved: what was said after it has to stay, and so
// does the version before it.

import assert from "node:assert/strict";
import { test } from "node:test";
import type { ExportedItem } from "./conversations.ts";
import { reworded, withEdit } from "./edit-turn.ts";

const item = (id: string, parentId: string | null, role = "user"): ExportedItem => ({
  parentId,
  message: { id, role, content: [{ type: "text", text: id }] },
});
const CHAT = {
  headId: "u2",
  messages: [item("u1", null), item("a1", "u1", "assistant"), item("a1b", "u1", "assistant"), item("u2", "a1")],
};
const ids = () => {
  let n = 0;
  return () => `n${++n}`;
};
const shape = (messages: readonly ExportedItem[]) =>
  messages.map((m) => [m.message.id, m.parentId, m.message.content[0].text]);

test("a new version takes the rest of the open branch with it", () => {
  const next = withEdit(CHAT, "a1", (m) => reworded(m, "better"), ids());
  assert.deepEqual(next.messages.slice(0, 4), CHAT.messages);
  assert.deepEqual(shape(next.messages.slice(4)), [["n1", "u1", "better"], ["n2", "n1", "u2"]]);
  assert.equal(next.headId, "n2");
});

test("the first turn can be reworded, and one on another branch cannot", () => {
  const first = withEdit(CHAT, "u1", (m) => reworded(m, "hi"), ids());
  assert.deepEqual(shape(first.messages.slice(4)), [["n1", null, "hi"], ["n2", "n1", "a1"], ["n3", "n2", "u2"]]);
  assert.equal(withEdit(CHAT, "a1b", (m) => m, ids()), CHAT);
});

test("a reworded answer keeps its thought and loses its measurements", () => {
  const answer = {
    id: "a",
    role: "assistant",
    content: [{ type: "reasoning", text: "hm" }, { type: "text", text: "old" }],
    status: { type: "incomplete", reason: "cancelled" },
    metadata: { custom: { stats: { line: "9 tok/s" }, model: "m" } },
  };
  const next = reworded(answer, "new");
  assert.deepEqual(next.content, [{ type: "reasoning", text: "hm" }, { type: "text", text: "new" }]);
  assert.deepEqual(next.metadata, { custom: { model: "m", edited: true } });
  assert.equal(next.status?.type, "complete");
  assert.deepEqual(reworded({ ...answer, role: "user" }, "q").metadata, answer.metadata);
});
