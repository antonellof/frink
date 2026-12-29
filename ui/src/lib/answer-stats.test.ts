// A stopped answer says so, now and after a reload.

import assert from "node:assert/strict";
import { test } from "node:test";

import { answerPhase, promptPhase, statsOf } from "./answer-stats.ts";
import { pendingAppend, restoredStatus } from "./conversations.ts";

const stopped = {
  id: "a1",
  role: "assistant",
  content: [{ type: "text", text: "Half an ans" }],
  status: { type: "incomplete", reason: "cancelled" },
  metadata: { custom: { keep: 1 } },
};

test("a stopped answer has an outcome although no stats reached it", () => {
  assert.equal(statsOf(stopped)?.outcome, "stopped-by-you");
  assert.equal(statsOf(stopped), statsOf({ ...stopped }));
  assert.equal(statsOf({ status: { type: "running" } }), undefined);
  assert.equal(statsOf({ status: { type: "incomplete", reason: "error" } }), undefined);
});

test("the outcome is stored, so a reload still offers Continue", () => {
  const { messages } = pendingAppend(
    { headId: "a1", messages: [{ parentId: null, message: stopped }] },
    new Set(),
  );
  const metadata = messages[0]?.metadata;
  assert.equal((metadata?.custom as { keep: number }).keep, 1);
  assert.deepEqual(restoredStatus(metadata), { type: "incomplete", reason: "cancelled" });
});

test("what the server measured is kept over the status", () => {
  const stats = { line: "x", requestId: "r", outcome: "length" as const, usage: null };
  assert.equal(statsOf({ ...stopped, metadata: { custom: { stats } } }), stats);
});

test("the prompt's speed counts the tokens that were read", () => {
  const usage = { prompt_tokens: 100, prompt_eval_duration_ms: 200, prompt_per_second: 500 };
  assert.deepEqual(promptPhase(usage), { tokens: 100, ms: 200, rate: 500 });
  assert.deepEqual(promptPhase({ ...usage, cached_tokens: 90 }), { tokens: 10, ms: 200, rate: 50 });
  assert.equal(promptPhase({ ...usage, cached_tokens: 100 }), null);
});

test("a phase the server did not time has tokens and no speed", () => {
  assert.deepEqual(promptPhase({ prompt_tokens: 9 }), { tokens: 9, ms: null, rate: null });
  assert.deepEqual(answerPhase({ completion_tokens: 3 }), { tokens: 3, ms: null, rate: null });
  assert.equal(promptPhase(null), null);
  assert.equal(answerPhase({}), null);
});
