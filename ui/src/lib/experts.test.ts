import assert from "node:assert/strict";
import { test } from "node:test";
import {
  apply,
  begin,
  cellAt,
  cellBox,
  cellText,
  DARK_MS,
  glow,
  layerRow,
  layOut,
  offerOf,
  places,
  readBitmap,
  readRate,
  refusal,
  shade,
  startAnswer,
  stepCell,
  summary,
  type ExpertsEvent,
  type ExpertsView,
} from "./experts.ts";
import { eventReader } from "./event-line.ts";

const layer = (block: number, uses: number[], partial = false) => ({
  block,
  experts: uses.length,
  used: 2,
  uses,
  partial,
});

const view = (more: Partial<ExpertsView> = {}): ExpertsView => ({
  model: "m",
  load_id: 1,
  layers: [layer(2, [5, 0, 1, 0]), layer(7, [0, 0, 0, 0])],
  placement: { device: "metal", on_cpu: null, shared_memory: true },
  file_bytes: 1000,
  store: null,
  ...more,
});

const streamed = (held: [number, string][], reading: [number, number][] = []) =>
  view({
    store: {
      budget_bytes: 400,
      experts_bytes: 800,
      counters: { hits: 0, misses: 2, evictions: 0, bytes_read: 200 },
      held: { bytes: 200, layers: held, reading },
    },
  });

const change = (more: Partial<Extract<ExpertsEvent, { type: "change" }>>) => ({
  type: "change" as const,
  at_ms: 0,
  uses: [],
  counters: null,
  held: null,
  ...more,
});

test("changes add up, and this answer counts from where it began", () => {
  const a = begin(view(), 0);
  apply(a, change({ uses: [[0, [0, 2, 3, 1]]] }), 10);
  startAnswer(a);
  apply(a, change({ uses: [[0, [3, 1200]], [1, [2, 4]], [9, [0, 1]]] }), 20);
  assert.deepEqual([...a.layers[0].uses], [7, 0, 1, 1201]);
  assert.equal(a.layers[0].litAt[3], 20);
  const answer = summary(a, "answer");
  assert.deepEqual([answer.used, answer.all, answer.perToken], [2, 8, "2"]);
  assert.deepEqual(answer.busiest[0], { cell: { layer: 0, expert: 3 }, uses: 1200 });
  assert.equal(summary(a, "load").used, 4);
  assert.deepEqual(layerRow(a.layers[0], "load"), {
    block: 2, experts: 4, used: 3, busiest: 3, most: 1201, held: null,
  });
});

test("a server started again has the same load id and does not go on", () => {
  const a = begin(view(), 0);
  startAnswer(a);
  const again = begin(view({ layers: [layer(2, [1, 0, 0, 0]), layer(7, [0, 0, 0, 0])] }), 5, a);
  assert.equal(again.since, "look");
  assert.equal(summary(again, "answer").used, 0);
  apply(again, change({ uses: [[0, [0, 2]]] }), 6);
  assert.deepEqual(summary(again, "answer").busiest.map((b) => b.uses), [2]);
});

test("a break in the same load goes on with the answer; another load does not", () => {
  const a = begin(view(), 0);
  startAnswer(a);
  const more = [layer(2, [9, 0, 1, 0], true), layer(7, [0, 0, 0, 0])];
  const on = begin(view({ layers: more }), 5, a);
  assert.equal(summary(on, "answer").busiest[0].uses, 4);
  assert.deepEqual([on.since, on.gap], ["answer", true]);
  const other = begin(view({ layers: more, load_id: 2 }), 5, a);
  assert.deepEqual([summary(other, "answer").used, other.since, other.gap], [0, "look", false]);
});

test("a bitmap starts at expert zero, the lowest bit", () => {
  assert.deepEqual([...readBitmap("010a", 12)], [1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1]);
});

test("a cell says what it is and where", () => {
  const a = begin(streamed([[0, "01"], [1, "00"]], [[0, 3]]), 0);
  apply(a, change({ uses: [[0, [0, 1199, 2, 28800]]] }), 1);
  assert.equal(cellText(a, { layer: 0, expert: 0 }, "load"), "Layer 2, expert 0, used 1,204 times, 4 % of this layer, in memory");
  assert.equal(cellText(a, { layer: 0, expert: 3 }, "load"), "Layer 2, expert 3, not used, being read from disk");
  assert.equal(cellText(a, { layer: 1, expert: 1 }, "load"), "Layer 7, expert 1, not used, on disk only");
  assert.equal(cellText(begin(view(), 0), { layer: 0, expert: 2 }, "load"), "Layer 2, expert 2, used once, 17 % of this layer");
});

test("a use lights an expert, the light fades, and nothing blinks fast", () => {
  const a = begin(view(), 0);
  const [l] = a.layers;
  const use = (at: number) => apply(a, change({ uses: [[0, [0, 1]]] }), at);
  assert.equal(glow(l, 0, 0), 0);
  use(100);
  const once = glow(l, 0, 100);
  assert.ok(once > 0.5, `${once}`);
  assert.ok(glow(l, 0, 1100) < once / 3, "about a second later");
  assert.equal(glow(l, 0, 100 + DARK_MS), 0);
  assert.equal(glow(l, 1, 100), 0, "and no other");
  // Used more often than three times a second, it hardly dims in between.
  for (let at = 10_000; at < 13_000; at += 300) use(at);
  const low = glow(l, 0, 12_999);
  use(13_000);
  assert.ok(glow(l, 0, 13_000) - low < 0.25, `${low}`);
  assert.ok(glow(l, 0, 13_000) > once);
  assert.equal(shade(0, 10), 0);
  assert.ok(shade(1, 100) > 0.05, "rarely is not never");
});

for (const [name, layers, experts, width, perLine] of [
  ["8 experts in a panel", 30, 8, 350, 8],
  ["256 experts on a phone", 90, 256, 320, 56],
  ["384 experts on a page", 92, 384, 1200, 192],
] as const) {
  test(`${name}: every cell has a place of its own inside the width`, () => {
    const shape = Array.from({ length: layers }, () => ({ experts }));
    const grid = layOut(shape, width);
    const seen = new Set<string>();
    for (let l = 0; l < layers; l++)
      for (let e = 0; e < experts; e++) {
        const { x, y } = cellBox(grid, { layer: l, expert: e });
        assert.ok(x >= grid.left && x + grid.cell <= width, `${x}`);
        assert.ok(y + grid.cell <= grid.height);
        seen.add(`${x},${y}`);
        if (e % 37 === 0)
          assert.deepEqual(cellAt(grid, shape, x + 1, y + 1), { layer: l, expert: e });
      }
    assert.equal(seen.size, layers * experts);
    assert.equal(cellAt(grid, shape, 2, 2), null, "the numbers are no cell");
    assert.equal(grid.perLine, perLine, "lines as even as fit");
  });
}

test("the arrow keys stay inside the grid", () => {
  const shape = [{ experts: 8 }, { experts: 4 }];
  assert.deepEqual(stepCell(shape, { layer: 0, expert: 7 }, "ArrowRight"), { layer: 0, expert: 7 });
  assert.deepEqual(stepCell(shape, { layer: 0, expert: 7 }, "ArrowDown"), { layer: 1, expert: 3 });
  assert.deepEqual(stepCell(shape, { layer: 1, expert: 0 }, "End"), { layer: 1, expert: 3 });
  assert.equal(stepCell(shape, { layer: 0, expert: 0 }, "a"), null);
});

test("the picture says where the parts are, and no more than is known", () => {
  const whole = places(begin(view(), 0), 0);
  assert.match(whole.memory.lines[0], /the system decides which pages/);
  assert.equal(whole.rate, null);
  assert.equal(whole.memory.title, "Memory, one for CPU and GPU");
  assert.equal(whole.gpu, "Computes all layers, with Metal");
  assert.equal(whole.disk.note, "Experts are not streamed from it");
  assert.equal(places(begin(view({ layers: [] }), 0), 0).disk.note, "The model's file");
  const some = begin(streamed([[0, "03"], [1, "00"]]), 0);
  const { memory, disk } = places(some, 0);
  assert.equal(memory.lines[0], "2 of 8 experts: 200 B of the 400 B set aside for them");
  assert.match(memory.lines[1], /about 200 B/);
  assert.equal(memory.share, 0.5);
  assert.equal(disk.note, "200 B of experts read for answers so far");
  const cpu = view({ placement: { device: "cpu", on_cpu: "no kernel", shared_memory: false } });
  assert.deepEqual(
    [places(begin(cpu, 0), 0).cpu, places(begin(cpu, 0), 0).gpu],
    ["Computes all layers", "Not used: no kernel"],
  );
  const cuda = view({ placement: { device: "cuda", on_cpu: null, shared_memory: false } });
  assert.equal(places(begin(cuda, 0), 0).gpuMemory, true);
});

test("the rate is what the last two seconds read, and falls to zero", () => {
  const a = begin(streamed([]), 0);
  const read = (bytes_read: number, at: number) =>
    apply(a, change({ counters: { hits: 0, misses: 0, evictions: 0, bytes_read } }), at);
  read(1200, 1000);
  assert.equal(readRate(a, 1000), 500);
  read(2200, 3500);
  assert.equal(readRate(a, 3500), 500, "what was read before the window is not in it");
  assert.equal(readRate(a, 9000), 0);
});

test("a refusal says why in a few words", () => {
  const typed = (status: number, type: string) => ({ status, message: "x", body: { error: { type } } });
  assert.equal(refusal({ status: 404, message: "", body: null }), "This server is too old to show its experts");
  assert.equal(refusal(typed(503, "model_not_loaded")), "No model is loaded");
  assert.equal(refusal(typed(429, "too_many_watchers")), "x");
  const dense = offerOf(view({ layers: [] }));
  assert.equal(dense.state === "none" && dense.why, "This model has no experts");
  assert.equal(offerOf(view()).state, "ready");
});

test("events may arrive in pieces", () => {
  const got: string[] = [];
  const read = eventReader<ExpertsEvent>((e) => got.push(e.type));
  read('data: {"type":"id');
  read('le"}\n\ndata: {"type":"end","reason":"swapped"}\n');
  assert.deepEqual(got, ["idle"]);
  read("\n");
  assert.deepEqual(got, ["idle", "end"]);
});
