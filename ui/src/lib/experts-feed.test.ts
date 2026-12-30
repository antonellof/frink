import assert from "node:assert/strict";
import { test } from "node:test";
import { ApiError } from "./api.ts";
import { summary, type ExpertsEvent, type ExpertsView } from "./experts.ts";
import { ExpertsFeed } from "./experts-feed.ts";

const soon = () => new Promise((resolve) => setTimeout(resolve, 5));

/** A server whose stream the test writes. */
function server() {
  const streams: { send: (event: ExpertsEvent) => void; signal: AbortSignal }[] = [];
  const open = async (_: string, signal: AbortSignal) =>
    new ReadableStream<Uint8Array>({
      start(controller) {
        const send = (event: ExpertsEvent) =>
          controller.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(event)}\n\n`));
        signal.addEventListener("abort", () => controller.close());
        streams.push({ send, signal });
      },
    });
  return { streams, open };
}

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
