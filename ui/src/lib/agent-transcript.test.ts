import assert from "node:assert/strict";
import { test } from "node:test";
import type { AgentAsk } from "./agent-ask.ts";
import { EMPTY, fold, heldTo, openAsks, type AgentEvent, type ToolItem } from "./agent-transcript.ts";

type What = AgentEvent extends infer E ? (E extends unknown ? Omit<E, "n" | "at"> : never) : never;
const events = (...all: What[]) => all.map((what, i) => ({ n: i + 1, at: 1000 + i, ...what }) as AgentEvent);
const question = (id: string, call = "c"): AgentAsk => ({
  ...{ id, call, tool: "bash", kind: "command", command: id, input: "{}", notes: [] },
});
const user = (text: string): What => ({ type: "user", text });
const call = (id: string, input = "{}"): What => ({ type: "tool_started", call: id, tool: "bash", input });
const asked = (id: string, call?: string): What => ({ type: "asked", ask: question(id, call) });
const answered = (ask: string, yes: boolean, by = "user"): What => ({ type: "answered", ask, yes, by });
const begun = [user("go"), { type: "started", continued: false }] satisfies What[];
const ids = (of: ReturnType<typeof fold>) => openAsks(of).map((item) => item.ask?.id);

test("pieces of an answer are one, and a call has its question and output", () => {
  const one = fold(
    EMPTY,
    events(...begun, { type: "text", text: "Hel" }, { type: "text", text: "lo" }, call("c"), asked("q"), answered("q", true), {
      type: "tool_ended",
      ...{ call: "c", output: "done", failed: false },
    }),
  );
  assert.deepEqual(one.items.map((item) => item.kind), ["user", "text", "tool"]);
  const tool = one.items[2] as ToolItem;
  assert.deepEqual([tool.ask?.id, tool.answer, tool.output], ["q", { yes: true, by: "user" }, "done"]);
  assert.equal(one.state, "working");
});

test("it is the same however the events arrive, and the old one is untouched", () => {
  const all = events(...begun, { type: "text", text: "a" }, { type: "text", text: "b" }, call("c"), asked("q"));
  let bit = EMPTY;
  for (const event of all) {
    const before = structuredClone(bit);
    const next = fold(bit, [event]);
    assert.deepEqual(bit, before);
    bit = next;
  }
  assert.deepEqual(bit, fold(EMPTY, all));
});

test("a question is open until it is answered, here or elsewhere", () => {
  const two = fold(EMPTY, events(...begun, call("1"), call("2"), asked("a", "1"), asked("b", "2")));
  assert.deepEqual([ids(two), two.state], [["a", "b"], "waiting"]);
  const next = (what: What) => fold(two, [{ n: 9, at: 0, ...what } as AgentEvent]);
  const one = next(answered("a", false, "timeout"));
  assert.deepEqual([ids(one), one.state], [["b"], "waiting"]);
  for (const end of [
    { type: "turn_ended", stopped: true },
    { type: "ended", reason: "", code: null, stderr: "" },
    // The server was killed, and the session went on after it.
    user("again"),
  ] satisfies What[])
    assert.deepEqual(ids(next(end)), [], end.type);
});

test("two calls with one id each get their own question", () => {
  const both = fold(EMPTY, events(...begun, call("", "first"), call("", "second"), asked("a", ""), asked("b", "")));
  const tools = both.items.filter((item) => item.kind === "tool");
  assert.deepEqual(tools.map((tool) => [tool.input, tool.ask?.id]), [["first", "a"], ["second", "b"]]);
  // One without a call that is known is there all the same.
  assert.deepEqual(ids(fold(EMPTY, events(...begun, asked("x", "nowhere")))), ["x"]);
  // An unfinished call of the turn before is not taken for this one's.
  const later = fold(EMPTY, events(...begun, call("c"), user("more"), call("c"), asked("q")));
  assert.equal((later.items[1] as ToolItem).ask, null);
});

test("the server's list ends a session whose history stops short", () => {
  const open = fold(EMPTY, events(...begun, call("c"), asked("q")));
  assert.deepEqual(ids(heldTo(open, 50, { state: "ended", askedAt: 60 })), []);
  assert.deepEqual(ids(heldTo(open, 50, { state: "ended", askedAt: 40 })), ["q"], "the list is older");
  assert.deepEqual(ids(heldTo(open, 50, { state: "idle", askedAt: 60 })), ["q"]);
  assert.deepEqual(ids(heldTo(open, 50, null)), ["q"]);
});

test("an event of a newer server is told of", () => {
  const { items } = fold(EMPTY, [{ n: 1, at: 0, type: "moon" } as unknown as AgentEvent]);
  assert.ok(items[0].kind === "notice" && items[0].text.includes("moon"));
});
