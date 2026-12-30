import assert from "node:assert/strict";
import { test } from "node:test";
import { ApiError } from "./api.ts";
import { summary, type ExpertsEvent, type ExpertsView } from "./experts.ts";
import { ExpertsFeed } from "./experts-feed.ts";

const soon = () => new Promise((resolve) => setTimeout(resolve, 5));

/** A server whose stream the test writes. */
function server() {
  const streams: { send: (event: ExpertsEvent) => void; cut: () => void; signal: AbortSignal }[] =
    [];
  const open = async (_: string, signal: AbortSignal) =>
    new ReadableStream<Uint8Array>({
      start(controller) {
        const send = (event: ExpertsEvent) =>
          controller.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(event)}\n\n`));
        const cut = () => controller.close();
        signal.addEventListener("abort", cut);
        streams.push({ send, cut, signal });
      },
    });
  return { streams, open };
}

/** Lets what is under way finish while the timers stand still. */
const settle = async () => {
  for (let i = 0; i < 20; i++) await Promise.resolve();
  await new Promise((resolve) => setImmediate(resolve));
};

const LAYERS = 90;
const EXPERTS = 256;

/** The shape of a very large model. */
const large = (load_id = 0): { type: "view" } & ExpertsView => ({
  type: "view",
  model: "large",
  load_id,
  layers: Array.from({ length: LAYERS }, (_, l) => ({
    block: l + 3,
    experts: EXPERTS,
    used: 8,
    uses: Array<number>(EXPERTS).fill(0),
    partial: false,
  })),
  placement: { device: "cpu", on_cpu: null, shared_memory: false },
  file_bytes: null,
  store: null,
});

test("a large model's stream is followed, and every event is drawn", async () => {
  const { streams, open } = server();
  const feed = new ExpertsFeed(open);
  let drawn = 0;
  feed.onDraw(() => drawn++);
  feed.connect();
  await soon();
  streams[0].send(large());
  for (let i = 0; i < 20; i++)
    streams[0].send({
      type: "change",
      at_ms: i * 100,
      uses: Array.from({ length: LAYERS }, (_, l) => [l, [(i * 11 + l) % EXPERTS, 1]]),
      counters: null,
      held: null,
    });
  await soon();
  assert.equal(drawn, 21);
  const { activity } = feed.get();
  assert.deepEqual(
    [summary(activity!, "load").used, summary(activity!, "load").all],
    [20 * LAYERS, LAYERS * EXPERTS],
  );
  assert.equal(feed.get().version, 1, "the words wait for their turn");
  feed.disconnect();
  assert.ok(streams[0].signal.aborted);
});

test("it ends with the model, says so, and leaves no connection", async (t) => {
  const { streams, open } = server();
  const feed = new ExpertsFeed(open);
  t.after(() => feed.disconnect());
  feed.connect();
  feed.connect();
  await soon();
  assert.equal(streams.length, 1, "one connection at a time");
  streams[0].send(large());
  streams[0].send({ type: "end", reason: "unloaded" });
  await soon();
  assert.equal(feed.get().note, "The model was unloaded.");
  assert.ok(streams[0].signal.aborted);
});

test("a server that refuses is not asked again and again", async (t) => {
  let asked = 0;
  const feed = new ExpertsFeed(async () => {
    asked++;
    throw new ApiError(404, "", null);
  });
  t.after(() => feed.disconnect());
  feed.connect();
  await soon();
  assert.equal(feed.get().note, "This server is too old to show its experts");
  feed.connect();
  await soon();
  assert.equal(asked, 1);
});

for (const reason of ["asleep", "unloaded", "shutdown"] as const)
  test(`after ${reason} it comes back, slowly or with the next answer`, async (t) => {
    t.mock.timers.enable({ apis: ["setTimeout"] });
    const { streams, open } = server();
    let away = false;
    let asked = 0;
    const feed = new ExpertsFeed((path, signal) => {
      asked++;
      if (away) return Promise.reject(new ApiError(503, "", null));
      return open(path, signal);
    });
    t.after(() => feed.disconnect());
    feed.connect();
    await settle();
    streams[0].send(large());
    streams[0].send({ type: "end", reason });
    await settle();
    away = true;
    t.mock.timers.tick(9_000);
    await settle();
    assert.equal(asked, 1, "no hurry");
    t.mock.timers.tick(1_000);
    await settle();
    assert.equal(asked, 2);
    t.mock.timers.tick(10_000);
    await settle();
    assert.equal(asked, 3, "refused with 503 is not for good");
    away = false;
    feed.answerBegins();
    await settle();
    assert.equal(streams.length, 2, "an answer does not wait for the timer");
    streams[1].send(large(1));
    await settle();
    assert.equal(feed.get().activity?.view.load_id, 1);
    assert.equal(feed.get().note, null);
    streams[1].cut();
    await settle();
    feed.disconnect();
    t.mock.timers.tick(60_000);
    await settle();
    assert.equal(streams.length, 2, "a closed panel has no timer left over");
  });

test("a line that stays silent is a dead one", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "Date"] });
  const { streams, open } = server();
  const feed = new ExpertsFeed(open);
  t.after(() => feed.disconnect());
  feed.connect();
  await settle();
  streams[0].send(large());
  await settle();
  for (let i = 0; i < 4; i++) {
    t.mock.timers.tick(15_000);
    streams[0].send({ type: "idle" });
    await settle();
  }
  feed.answerBegins();
  await settle();
  assert.equal(streams.length, 1, "a quiet server is not a dead one");
  t.mock.timers.tick(40_000);
  await settle();
  assert.equal(streams.length, 2);
  assert.ok(streams[0].signal.aborted);
  assert.equal(feed.get().note, "The connection was lost. Trying again.");
  feed.disconnect();
  t.mock.timers.tick(100_000);
  await settle();
  assert.equal(streams.length, 2, "nor is a closed panel");
});

test("an answer does not wait on a line that is overdue", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "Date"] });
  const { streams, open } = server();
  const feed = new ExpertsFeed(open);
  t.after(() => feed.disconnect());
  feed.connect();
  await settle();
  streams[0].send(large());
  await settle();
  t.mock.timers.tick(18_000);
  feed.answerBegins();
  await settle();
  assert.equal(streams.length, 2);
});
