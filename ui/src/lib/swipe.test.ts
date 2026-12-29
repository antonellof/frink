import assert from "node:assert/strict";
import { test } from "node:test";
import { swipeOf } from "./swipe.ts";

const swipe = (x: number, y: number, ms: number) =>
  swipeOf({ x: 100, y: 100, at: 1000 }, { x: 100 + x, y: 100 + y, at: 1000 + ms });

test("a quick, level movement is a swipe", () => {
  assert.equal(swipe(80, 10, 200), "right");
  assert.equal(swipe(-80, -40, 700), "left");
});

test("a short, slow or slanting one is not", () => {
  assert.equal(swipe(59, 0, 200), null);
  assert.equal(swipe(200, 0, 701), null);
  assert.equal(swipe(80, 41, 200), null);
  assert.equal(swipe(80, -41, 200), null);
});
