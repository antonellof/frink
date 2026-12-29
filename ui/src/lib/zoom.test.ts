import assert from "node:assert/strict";
import { test } from "node:test";

import { MAX_ZOOM, wheelFactor, WHOLE, zoomed } from "./zoom.ts";

test("what is under the pointer stays there", () => {
  const at = { scale: 2, x: 30, y: -10 };
  const point = { x: 100, y: 50 };
  const next = zoomed(at, 1.5, point);
  const under = (z: typeof at) => [(point.x - z.x) / z.scale, (point.y - z.y) / z.scale];
  assert.equal(next.scale, 3);
  assert.deepEqual(under(next), under(at));
});

test("an image is never smaller than whole, and is then in the middle", () => {
  assert.deepEqual(zoomed({ scale: 1.2, x: 40, y: 9 }, 0.5, { x: 7, y: 7 }), WHOLE);
  assert.equal(zoomed({ ...WHOLE, scale: 10 }, 5).scale, MAX_ZOOM);
});

test("the wheel turned away makes it larger, and back undoes it", () => {
  assert.ok(wheelFactor(-100, false) > 1);
  assert.ok(Math.abs(wheelFactor(-100, false) * wheelFactor(100, false) - 1) < 1e-12);
});
