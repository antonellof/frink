// A stopped answer says so, now and after a reload.

import assert from "node:assert/strict";
import { test } from "node:test";

import { statsOf } from "./answer-stats.ts";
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
