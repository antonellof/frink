import assert from "node:assert/strict";
import { test } from "node:test";
import { Background, SharedRun, type LeftRun } from "./background.ts";

type Update = { text?: string; status?: string };

/** An answer whose updates the test sends. */
function answer() {
  const steps: (Update | Error | null)[] = [];
  let wake = () => {};
  let stopped = false;
  const run = new SharedRun<Update>(async function* (signal) {
    signal.addEventListener("abort", () => {
      stopped = true;
      wake();
    });
    while (!stopped) {
      const step = steps.shift();
      if (step === undefined) await new Promise<void>((resolve) => (wake = resolve));
      else if (step === null) return;
      else if (step instanceof Error) throw step;
      else yield step;
    }
  });
  const send = async (step: Update | Error | null) => {
    steps.push(step);
    wake();
    await settle();
  };
  return { run, send, stopped: () => stopped };
}
const settle = () => new Promise((resolve) => setTimeout(resolve, 2));

function follow(run: SharedRun<Update>) {
  const leave = new AbortController();
  const seen: Update[] = [];
  const end = (async () => {
    for await (const update of run.follow(leave.signal)) seen.push(update);
  })();
  return { seen, end, leave: () => leave.abort() };
}

test("an answer left and followed again goes on, with all of it", async () => {
  const { run, send, stopped } = answer();
  const first = follow(run);
  await send({ text: "a" });
  assert.equal(run.watched, true);
  first.leave();
  await first.end;
  assert.deepEqual([run.watched, stopped()], [false, false]);
  await send({ text: "ab" });
  const second = follow(run);
  await settle();
  assert.deepEqual(second.seen, [{ text: "ab" }]);
  await send({ status: "complete" });
  await send(null);
  await second.end;
  assert.deepEqual(second.seen.at(-1), { text: "ab", status: "complete" });
  assert.deepEqual(first.seen, [{ text: "a" }]);
});

test("a failure reaches whoever follows, also when they come after it", async () => {
  const { run, send } = answer();
  await send({ text: "a" });
  await send(new Error("no"));
  await run.ended;
  const late = follow(run);
  await assert.rejects(late.end, /no/);
  assert.deepEqual(late.seen, [{ text: "a" }]);
});

function background() {
  const saved: [string, Update | null][] = [];
  let release = () => {};
  const runs = new Background<Update>((chat, { run }: LeftRun<Update>) => {
    saved.push([chat, run.latest]);
    return new Promise((resolve) => (release = resolve));
  });
  return { runs, saved, release: () => release() };
}

test("an answer that ends while nobody looks is saved once, in its chat", async () => {
  const { runs, saved, release } = background();
  const { run, send } = answer();
  let told = 0;
  runs.subscribe(() => told++);
  runs.keep("a", { run, parentId: "q" });
  assert.deepEqual([[...runs.running()], runs.running() === runs.running()], [["a"], true]);
  await send({ text: "done" });
  await send(null);
  assert.deepEqual(saved, [["a", { text: "done" }]]);
  // Opened while it is being saved: the chat is read after that.
  let taken: unknown = "waiting";
  void runs.take("a").then((left) => (taken = left));
  await settle();
  assert.equal(taken, "waiting");
  release();
  await settle();
  assert.deepEqual([taken, runs.running().size, told], [null, 0, 2]);
});

test("an answer picked up again is not saved here, and one dropped is stopped", async () => {
  const { runs, saved } = background();
  const one = answer();
  runs.keep("a", { run: one.run, parentId: "q" });
  assert.equal((await runs.take("a"))?.parentId, "q");
  assert.equal(await runs.take("a"), null);
  await one.send(null);
  const two = answer();
  runs.keep("b", { run: two.run, parentId: "q" });
  await settle();
  runs.drop("b");
  runs.drop("b");
  await settle();
  assert.deepEqual([saved, one.stopped(), two.stopped(), runs.running().size], [[], false, true, 0]);
});

test("an answer that cannot be saved is let go", async () => {
  const runs = new Background<Update>(() => Promise.reject(new Error("404")));
  const { run, send } = answer();
  runs.keep("a", { run, parentId: "q" });
  await send(null);
  assert.equal(runs.running().size, 0);
});

test("an answer stopped from outside is saved as far as it came", async () => {
  const { runs, saved } = background();
  const one = answer();
  runs.keep("a", { run: one.run, parentId: "q" });
  await settle();
  runs.stop("a");
  runs.stop("nobody");
  await settle();
  assert.equal(one.stopped(), true);
  await one.send(null);
  await settle();
  assert.deepEqual([saved.length, one.run.stopped], [1, true]);
});
