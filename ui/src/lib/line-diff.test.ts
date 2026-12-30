import assert from "node:assert/strict";
import { test } from "node:test";
import { diffRows, drawn, fileLines, folded, type Row } from "./line-diff.ts";

const show = (rows: Row[]) => rows.map((row) => row.sign + row.text).join("|");
const side = (rows: Row[], not: string) => rows.filter((row) => row.sign !== not).map((row) => row.text);

test("the smallest change is found", () => {
  assert.equal(show(diffRows(["a", "b", "c", "d"], ["a", "x", "c", "d", "e"])), " a|-b|+x| c| d|+e");
  assert.equal(show(diffRows([], ["a"])), "+a");
  assert.equal(show(diffRows(["a"], [])), "-a");
  assert.equal(show(diffRows([], [])), "");
});

test("both texts can be read back from any diff, with their numbers", () => {
  let seed = 7;
  const random = (n: number) => (seed = (seed * 1103515245 + 12345) % 2147483648) % n;
  for (let i = 0; i < 400; i++) {
    const text = () => Array.from({ length: random(14) }, () => "abc"[random(3)]);
    const [before, after] = [text(), text()];
    const rows = diffRows(before, after);
    assert.deepEqual(side(rows, "+"), before);
    assert.deepEqual(side(rows, "-"), after);
    assert.deepEqual(rows.filter((r) => r.was).map((r) => r.was), before.map((_, i) => i + 1));
    assert.deepEqual(rows.filter((r) => r.now).map((r) => r.now), after.map((_, i) => i + 1));
  }
});

test("two long texts with nothing in common are there whole", () => {
  const many = (name: string) => Array.from({ length: 50_000 }, (_, i) => `${name}${i}`);
  const [before, after] = [many("a"), many("b")];
  const rows = diffRows(before, after);
  assert.deepEqual([side(rows, "+"), side(rows, "-")], [before, after]);
});

test("a file that loses its last line end has changed", () => {
  assert.deepEqual(fileLines("a\nb\n"), ["a", "b"]);
  assert.deepEqual(fileLines(""), []);
  const rows = diffRows(fileLines("a\n"), fileLines("a"));
  assert.equal(show(rows), "-a|+a");
  assert.deepEqual(rows.map((row) => row.bare), [false, true]);
});

test("no line is left out without being counted", () => {
  const before = Array.from({ length: 100 }, (_, i) => `${i}`);
  const after = before.map((line, i) => (i === 20 ? "x" : i === 80 ? "y" : line));
  const rows = diffRows(before, after);
  const pieces = folded(rows);
  assert.deepEqual(pieces.map((p) => [p.hidden, p.rows.length]), [
    [true, 17], [false, 8], [true, 53], [false, 8], [true, 16],
  ]);
  for (const most of [0, 3, 8, 9, 16, Infinity]) {
    const now = drawn(pieces, most);
    const said = now.pieces.reduce((n, piece) => n + piece.rows.length, 0) + now.left.lines;
    assert.equal(said, rows.length, `at most ${most}`);
    assert.ok(now.pieces.filter((p) => !p.hidden).flatMap((p) => p.rows).length <= most);
  }
});

test("what is left out says how much of it is added and removed", () => {
  const pieces = folded(diffRows(["a", "b", "c", "d"], ["a", "x", "y", "z", "d"]));
  const { added, removed, lines } = drawn(pieces, 2).left;
  const all = pieces.flatMap((piece) => piece.rows).slice(2);
  assert.equal(lines, all.length);
  assert.equal(added, all.filter((row) => row.sign === "+").length);
  assert.equal(removed, all.filter((row) => row.sign === "-").length);
  assert.ok(added && removed && lines > added + removed);
});
