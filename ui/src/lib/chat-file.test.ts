// A chat that leaves as a file has to come back as the same chat, and a
// file of llama-server's web UI as the chat it shows there.

import assert from "node:assert/strict";
import { test } from "node:test";
import { chatsFromText, chatToLines, forkOf } from "./chat-file.ts";
import type { Conversation, StoredMessage } from "./conversations.ts";

const PNG = "data:image/png;base64,iVBORw0KGgo=";
const node = (id: string, parent_id: string | null, rest: Partial<StoredMessage> = {}) =>
  ({ id, parent_id, role: id[0] === "u" ? "user" : "assistant", content: id, created_at: 5, ...rest }) as StoredMessage;

const CHAT: Conversation = {
  object: "conversation",
  id: "c",
  title: "Two answers",
  model: "m",
  created_at: 1,
  updated_at: 9,
  head_id: "a2",
  messages: [
    node("u1", null, { metadata: { custom: { attachments: [{ kind: "image", name: "x.png", data: PNG }] } } }),
    node("a1", "u1", { reasoning_content: "hm", reasoning_ms: 12, metadata: { custom: { model: "m", system: "s" }, other: 1 } }),
    node("a2", "u1"),
    node("u2", "a1"),
  ],
};
const stored = CHAT.messages.map(({ created_at: _at, ...rest }) => rest);

test("a chat comes back whole: branches, thoughts, files and the chosen leaf", () => {
  const text = chatToLines(CHAT) + chatToLines({ ...CHAT, title: null, head_id: null, messages: [] });
  const [first, second] = chatsFromText(text);
  assert.deepEqual(first, { title: "Two answers", model: "m", head_id: "a2", messages: stored });
  assert.deepEqual(second, { model: "m", messages: [] });
});

test("the lines are the ones llama-server's web UI reads", () => {
  const [session, root, u1, a1] = chatToLines(CHAT).trim().split("\n").map((line) => JSON.parse(line));
  assert.deepEqual([session.type, session.name, session.currNode], ["session", "Two answers", "a2"]);
  assert.deepEqual([root.message.type, root.message.parent, root.message.children], ["root", null, ["u1"]]);
  assert.deepEqual(u1.message.children, ["a1", "a2"]);
  assert.equal(u1.message.parent, root.message.id);
  assert.equal(u1.message.timestamp, 5000);
  assert.deepEqual(u1.message.extra, [{ type: "IMAGE", name: "x.png", base64Url: PNG }]);
  assert.equal(a1.message.reasoningContent, "hm");
});

const message = (id: string, parent: string | null, role: string, content: string, rest = {}) => ({
  type: "message",
  message: { id, parent, role, content, type: "text", ...rest },
});
const lines = (...records: unknown[]) => records.map((record) => JSON.stringify(record)).join("\n");

test("what is not a turn hands its place on, and a system prompt goes with the answers", () => {
  const [chat] = chatsFromText(
    lines(
      { type: "session", id: "x", name: " Hi ", currNode: "t" },
      // A child before its parent, as a file sorted by id can have it.
      message("a", "u", "assistant", "yes", { model: "q" }),
      message("root", null, "system", "", { type: "root" }),
      message("s", "root", "system", "Be brief"),
      message("u", "s", "user", "ok?", {
        extra: [
          { type: "PDF", name: "p.pdf", content: "text", base64Data: "" },
          { type: "AUDIO", name: "v", base64Data: "" },
          { type: "IMAGE", name: "r", base64Url: "https://example.com/a.png" },
        ],
      }),
      message("t", "a", "tool", "result"),
      message("b", "t", "assistant", "done"),
      { type: "later", anything: 1 },
    ),
  );
  assert.equal(chat.title, "Hi");
  assert.equal(chat.head_id, "a");
  assert.deepEqual(
    chat.messages.map((m) => [m.id, m.parent_id, m.metadata?.custom]),
    [
      ["u", null, { attachments: [{ kind: "text", name: "p.pdf", data: "text" }] }],
      ["a", "u", { model: "q", system: "Be brief" }],
      ["b", "a", { system: "Be brief" }],
    ],
  );
});

test("its older files are read, and another file is refused", () => {
  const old = { conv: { id: "x", name: "Old" }, messages: [message("u", null, "user", "hi").message] };
  for (const file of [old, [old]])
    assert.deepEqual(chatsFromText(JSON.stringify(file)), [
      { title: "Old", messages: [{ id: "u", parent_id: null, role: "user", content: "hi" }] },
    ]);
  for (const bad of ["", "[]", "{}", "hello", "null", '{"type":"message","message":{}}'])
    assert.throws(() => chatsFromText(bad), Error, bad);
  assert.throws(() => chatsFromText('{"type":"session"}\n{'), /Line 2 /);
});

test("a file whose messages go round in circles still ends", () => {
  const [chat] = chatsFromText(
    lines({ type: "session" }, message("a", "b", "user", "1"), message("b", "a", "assistant", "2")),
  );
  assert.deepEqual(chat.messages.map((m) => [m.id, m.parent_id]), [["b", null], ["a", "b"]]);
});

test("a fork holds one branch, up to the message it was made at", () => {
  assert.deepEqual(forkOf(CHAT, "a1"), {
    title: "Two answers (fork)",
    model: "m",
    head_id: "a1",
    messages: stored.slice(0, 2),
  });
  assert.equal(forkOf(CHAT, "nope"), null);
});
