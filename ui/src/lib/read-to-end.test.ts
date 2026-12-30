import assert from "node:assert/strict";
import { test } from "node:test";
import { edgeIn, readOn, UNREAD } from "./read-to-end.ts";

const box = (scrollHeight: number, scrollTop = 0, clientHeight = 100, offsetWidth = 300) => ({
  scrollHeight,
  scrollTop,
  clientHeight,
  offsetWidth,
});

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

test("another width is read again, and what opens after it too", () => {
  const end = readOn(UNREAD, box(900, 800, 100, 300));
  const wide = readOn(end, box(500, 0, 100, 600));
  assert.equal(wide.done, false);
  // Less high than it once was, and more than it was when it was read.
  const read = readOn(wide, box(500, 400, 100, 600));
  assert.equal(readOn(read, box(700, 0, 100, 600)).done, false);
  // Its content became shorter, and then a fold was opened.
  const shorter = readOn(read, box(400, 0, 100, 600));
  assert.equal(shorter.done, true);
  assert.equal(readOn(shorter, box(480, 0, 100, 600)).done, false);
});

test("an end that the card itself keeps out of sight is not in view", () => {
  assert.deepEqual(edgeIn(180, 100, 200), { under: 0, past: false });
  assert.deepEqual(edgeIn(230, 100, 200), { under: 30, past: false });
  assert.deepEqual(edgeIn(90, 100, 200), { under: 0, past: true });
  const under = readOn(UNREAD, box(100), { under: 30, past: false });
  assert.deepEqual([under.done, under.below], [false, 30]);
  assert.equal(readOn(UNREAD, box(100), { under: 0, past: true }).done, false, "jumped over");
  assert.equal(readOn(under, box(100), { under: 0, past: false }).done, true);
});
