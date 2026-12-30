import assert from "node:assert/strict";
import { test } from "node:test";
import { rateLine, rateOf, readingLine, readLive } from "./live-answer.ts";

const prompt = (processed: number, total = 4000, cache = 0) => ({
  prompt: { total, cache, processed, time_ms: 1 },
});

test("a long prompt says how far it is, once some of it is done", () => {
  assert.deepEqual(readingLine(prompt(0)), { text: "Reading 4,000 tokens", done: null });
  assert.deepEqual(readingLine(prompt(1000)), { text: "Reading 1,000 of 4,000 tokens", done: 0.25 });
  assert.equal(readingLine(prompt(4000))?.done, null);
});

test("a short prompt, or one mostly read before, says nothing", () => {
  assert.equal(readingLine(prompt(0, 900)), null);
  assert.equal(readingLine(prompt(3500, 4000, 3500)), null);
  assert.equal(readingLine(null), null);
});

test("a wait of some seconds is explained, however short the prompt", () => {
  assert.equal(readingLine(prompt(0, 900), 2), null);
  assert.equal(readingLine(prompt(0, 900), 3)?.text, "Reading 900 tokens");
  assert.equal(readingLine(prompt(512, 900), 9)?.text, "Reading 512 of 900 tokens");
  assert.equal(readingLine(null, 2), null);
  assert.equal(readingLine(null, 3)?.text, "Waiting for the model");
});

test("a speed is told after a few tokens", () => {
  assert.equal(rateOf({ predicted_n: 2, predicted_per_second: 900 }), null);
  assert.equal(rateOf({ predicted_n: 20, predicted_per_second: 42.4 }), 42.4);
  assert.equal(rateOf({}), null);
  assert.equal(rateLine({ rate: 42.4 }), "42 tok/s");
  assert.equal(rateLine({ rate: 4.24 }), "4.2 tok/s");
  assert.equal(rateLine({}), null);
  assert.equal(readLive({ live: 3 }), null);
});
