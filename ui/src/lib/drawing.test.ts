import assert from "node:assert/strict";
import { test } from "node:test";
import { drawingKind, drawingSize } from "./drawing.ts";

test("a drawing is known by its fence and what is in it", () => {
  assert.equal(drawingKind("Mermaid", "graph TD; A-->B"), "mermaid");
  assert.equal(drawingKind("svg", "<svg viewBox='0 0 1 1'/>"), "svg");
  assert.equal(drawingKind("xml", '<?xml version="1.0"?>\n<!-- a dot -->\n<svg></svg>'), "svg");
  assert.equal(drawingKind("xml", "<feed><svg></svg></feed>"), null);
  assert.equal(drawingKind("svg", "not a drawing"), null);
  assert.equal(drawingKind("rust", "<svg/>"), null);
  assert.equal(drawingKind("mermaid", " \n"), null);
  assert.equal(drawingKind("mermaid", "x".repeat(500_001)), null);
});

test("its size is the one it states, else its view box's", () => {
  const size = (width: string | null, height: string | null, viewBox: string | null) =>
    drawingSize({ width, height, viewBox });
  assert.deepEqual(size("20", "10px", "0 0 1 1"), { width: 20, height: 10 });
  assert.deepEqual(size("100%", null, "-8 -8 120.5,40"), { width: 120.5, height: 40 });
  assert.equal(size("100%", "5em", null), null);
  assert.equal(size(null, null, "0 0 0 10"), null);
});
