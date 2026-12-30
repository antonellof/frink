import assert from "node:assert/strict";
import { test } from "node:test";
import { readOn, UNREAD } from "./read-to-end.ts";

const box = (scrollHeight: number, scrollTop = 0, clientHeight = 100) => ({ scrollHeight, scrollTop, clientHeight });

test("a box is read once its end has been in view", () => {
  assert.equal(UNREAD.done, false);
  assert.equal(readOn(UNREAD, box(0, 0, 0)).done, false, "it is not drawn yet");
  assert.equal(readOn(UNREAD, box(100)).done, true, "all of it fits");
  const top = readOn(UNREAD, box(500));
  assert.deepEqual([top.done, top.below], [false, 400]);
  assert.equal(readOn(top, box(500, 390)).done, false);
  const end = readOn(top, box(500, 399.6));
  assert.deepEqual([end.done, end.below], [true, 0]);
  assert.equal(readOn(end, box(500, 0)).done, true, "and stays so on the way back");
});

test("content that has grown has another end", () => {
  const end = readOn(UNREAD, box(500, 400));
  const grown = readOn(end, box(900, 400));
  assert.equal(grown.done, false);
  assert.equal(readOn(grown, box(900, 800)).done, true);
});
