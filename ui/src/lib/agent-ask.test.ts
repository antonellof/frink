import assert from "node:assert/strict";
import { test } from "node:test";
import { askView, callLine, type AgentAsk } from "./agent-ask.ts";

const ask = (kind: string, fields: Record<string, unknown>): AgentAsk => ({
  ...{ id: "1", call: "c", tool: "bash", input: '{"all":"of it"}', notes: ["A note."] },
  kind,
  ...fields,
});

/** Every text a card draws. */
const drawnText = (of: AgentAsk) => {
  const view = askView(of);
  const parts = view.parts.map((p) => (p.type === "text" ? p.text : p.rows.map((r) => r.sign + r.text).join("\n")));
  return [view.question, ...parts, ...view.notes].join("\n");
};

test("a command is there whole, as it was sent", () => {
  const command = `echo <b>*x*</b> ${" ".repeat(3000)}\n\n; rm ⟦U+202E⟧ -rf`;
  const view = askView(ask("command", { command }));
  assert.deepEqual(view.parts, [{ type: "text", label: "Command", text: command }]);
  assert.deepEqual(view.notes, ["A note."]);
  assert.equal(view.yes, "Yes, run it");
});

test("a change shows every line that goes and that comes", () => {
  const edits = [
    { old: "a\nb", new: "a\nc" },
    { old: "x\n", new: "x" },
  ];
  const text = drawnText(ask("edit", { path: "/p/f", edits }));
  for (const part of ["/p/f", " a\n-b\n+c", " x\n-"]) assert.ok(text.includes(part), part);
  assert.ok(drawnText(ask("write", { path: "/p", content: "new\n", before: "old\n" })).includes("-old\n+new"));
  assert.ok(drawnText(ask("write", { path: "/p", content: "new\n", before: null })).includes("+new"));
});

test("a file is new only when the server says so", () => {
  const label = (fields: Record<string, unknown>) =>
    askView(ask("write", { path: "/p", content: "x\n", notes: [], ...fields })).parts[1].label;
  assert.match(label({ before: null, new_file: true }), /^A new file/);
  // Another server, or one that cannot tell.
  for (const said of [false, undefined, "true"]) assert.match(label({ before: null, new_file: said }), /not shown$/);
  assert.equal(label({ before: "y\n", new_file: false }), "What changes in it");
  assert.deepEqual(askView(ask("write", { path: "/p", content: "", before: null, new_file: false })).notes, ["A note."]);
});

test("what this page does not know is shown as the server's JSON", () => {
  const odd = [
    ask("teleport", {}),
    ask("command", { command: ["ls"] }),
    ask("write", { path: "/p", content: "x" }),
    ask("edit", { path: "/p", edits: [] }),
    ask("edit", { path: "/p", edits: [{ old: "a", new: "b", mode: 7 }] }),
  ];
  for (const one of odd) {
    assert.equal(askView(one).question, "Use the tool bash?");
    assert.ok(drawnText(one).includes('{"all":"of it"}'));
  }
  // The fields that had no place are named too.
  assert.ok(drawnText(odd[4]).includes('"mode":7'));
  assert.ok(drawnText(ask("command", { command: "ls", cwd: "/etc" })).includes('cwd = "/etc"'));
});

test("what cannot be shown cannot be allowed", () => {
  const view = askView(ask("teleport", { input: undefined }));
  assert.equal(view.yes, null);
  assert.ok(view.notes.length > 1);
});

test("a call is named by what it is about, or by all it was given", () => {
  assert.equal(callLine('{"path":"/a"}'), "/a");
  assert.equal(callLine('{"path":"/a","limit":3}'), '{"path":"/a","limit":3}');
  assert.equal(callLine("(90 bytes, too long to be kept)"), "(90 bytes, too long to be kept)");
  assert.equal(callLine("null"), "null");
});
