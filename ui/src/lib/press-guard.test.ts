import assert from "node:assert/strict";
import { test } from "node:test";
import { PressGuard, SETTLE_MS } from "./press-guard.ts";

test("a button takes a press once it has stood still for a while", () => {
  const guard = new PressGuard();
  assert.ok(!guard.settled("10,10", 1000));
  assert.ok(!guard.settled("10,10", 1000 + SETTLE_MS - 1));
  assert.ok(guard.settled("10,10", 1000 + SETTLE_MS));
  guard.settled("10,10", 1900);
  // It moved between two looks: the press finds it out.
  assert.ok(!guard.settled("10,40", 2000));
  assert.ok(guard.settled("10,40", 2000 + SETTLE_MS));
  guard.restart();
  assert.ok(!guard.settled("10,40", 9000));
  assert.ok(!guard.settled(null, 9000 + SETTLE_MS));
  assert.ok(!guard.settled(null, 99_000), "nowhere is no place to press");
});

test("a press counts from when it was made, not from when it is handled", () => {
  const guard = new PressGuard();
  guard.settled("10,10", 1000);
  guard.settled("10,10", 1400);
  assert.ok(!guard.settled("10,10", 1800, 1450));
  assert.ok(guard.settled("10,10", 1800, 1500));
});

test("a page that stood still starts again", () => {
  const guard = new PressGuard();
  guard.settled("10,10", 1000);
  assert.ok(!guard.settled("10,10", 4000, 3900));
  assert.ok(guard.settled("10,10", 4000 + SETTLE_MS));
});
