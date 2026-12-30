import assert from "node:assert/strict";
import { test } from "node:test";
import { PressGuard, SETTLE_MS } from "./press-guard.ts";

test("a button takes a press once it has stood still for a while", () => {
  const guard = new PressGuard();
  assert.ok(!guard.settled("10,10", 1000));
  assert.ok(!guard.settled("10,10", 1000 + SETTLE_MS - 1));
  assert.ok(guard.settled("10,10", 1000 + SETTLE_MS));
  // It moved between two looks: the press finds it out.
  assert.ok(!guard.settled("10,40", 2000));
  assert.ok(guard.settled("10,40", 2000 + SETTLE_MS));
  guard.restart();
  assert.ok(!guard.settled("10,40", 9000));
  assert.ok(!guard.settled(null, 9000 + SETTLE_MS));
  assert.ok(!guard.settled(null, 99_000), "nowhere is no place to press");
});
