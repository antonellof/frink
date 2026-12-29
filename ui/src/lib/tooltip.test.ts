import assert from "node:assert/strict";
import { test } from "node:test";

import { tooltipPlace, tooltipText } from "./tooltip.ts";

test("an icon is named, and words are not repeated", () => {
  const icon = { text: " ", hasIcon: true, label: "Copy answer", title: "Copy the whole answer" };
  assert.equal(tooltipText(icon), "Copy answer");
  assert.equal(tooltipText({ ...icon, label: null }), "Copy the whole answer");
  assert.equal(tooltipText({ ...icon, text: "Copy", title: null }), null);
  assert.equal(tooltipText({ ...icon, text: "Copy", title: "Copy" }), null);
  assert.equal(tooltipText({ ...icon, text: "Copy" }), "Copy the whole answer");
  // The dark sheet behind a drawer is a button too.
  assert.equal(tooltipText({ ...icon, hasIcon: false }), null);
});

test("a label stays in the window, over its command where it fits", () => {
  const size = { width: 100, height: 20 };
  const window = { width: 400 };
  const at = (left: number, top: number) => ({ left, top, width: 20, height: 20 });
  assert.deepEqual(tooltipPlace(at(200, 100), size, window), { left: 160, top: 74 });
  assert.deepEqual(tooltipPlace(at(0, 10), size, window), { left: 8, top: 36 });
  assert.deepEqual(tooltipPlace(at(380, 100), size, window), { left: 292, top: 74 });
});
