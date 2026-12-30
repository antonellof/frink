import assert from "node:assert/strict";
import { test, type TestContext } from "node:test";
import { ApiError } from "./api.ts";
import { SessionFeed } from "./session-feed.ts";

/** A server with a history, whose streams the test ends. */
function server(t: TestContext) {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const history: string[] = [];
  const lines: { path: string; send: (n: number) => void; cut: () => void; signal: AbortSignal }[] = [];
  let refusal: Error | null = null;
  const open = async (path: string, signal: AbortSignal) => {
    if (refusal) throw refusal;
    return new ReadableStream<Uint8Array>({
      start(controller) {
        const send = (n: number) =>
          controller.enqueue(
            new TextEncoder().encode(`id: ${n}\ndata: ${JSON.stringify({ n, at: 0, type: "text", text: history[n - 1] })}\n\n`),
          );
        lines.push({ path, send, cut: () => controller.close(), signal });
        signal.addEventListener("abort", () => controller.error(new Error("hung up")));
        const after = Number(/after=(\d+)/.exec(path)?.[1]);
        history.forEach((_, i) => i >= after && send(i + 1));
      },
    });
  };
  const add = (text: string) => lines.at(-1)?.send(history.push(text));
  const feed = new SessionFeed("s", open);
  t.after(() => feed.disconnect());
  const settle = async (ms = 60) => {
    for (let i = 0; i < 5; i++) await new Promise((resolve) => setImmediate(resolve));
    t.mock.timers.tick(ms);
    for (let i = 0; i < 5; i++) await new Promise((resolve) => setImmediate(resolve));
  };
  const text = () => feed.get().transcript.items.map((item) => ("text" in item ? item.text : "?")).join("");
  return { feed, history, lines, add, settle, text, refuse: (why: Error | null) => (refusal = why) };
}

test("it catches up after a cut, and says nothing twice", async (t) => {
  const { feed, history, lines, add, settle, text } = server(t);
  history.push("a", "b");
  feed.connect();
  feed.connect();
  await settle();
  assert.deepEqual([text(), lines.length, feed.get().line], ["ab", 1, "live"]);
  lines[0].cut();
  await settle();
  assert.equal(feed.get().line, "lost");
  history.push("c");
  await settle(2000);
  await settle();
  assert.ok(lines[1].path.endsWith("after=2"), lines[1].path);
  assert.deepEqual([text(), feed.get().line], ["abc", "live"]);
  // A proxy that ignores where it was to go on from.
  lines[1].send(1);
  lines[1].send(3);
  add("d");
  await settle();
  assert.equal(text(), "abcd");
});

test("a gap is filled by asking again", async (t) => {
  const { feed, history, lines, settle, text } = server(t);
  history.push("a");
  feed.connect();
  await settle();
  history.push("b", "c");
  lines[0].send(3);
  await settle();
  assert.ok(lines[0].signal.aborted, "the broken line is hung up");
  await settle(2000);
  await settle();
  assert.equal(text(), "abc");
});

test("a silent line is lost, and a refusal is final but for a full house", async (t) => {
  const { feed, lines, settle, refuse } = server(t);
  feed.connect();
  await settle();
  await settle(41_000);
  assert.equal(feed.get().line, "lost");
  refuse(new ApiError(429, "16 pages follow", null));
  await settle(2000);
  assert.deepEqual([feed.get().line, feed.get().trouble], ["lost", "16 pages follow."]);
  refuse(new ApiError(404, "no", { error: { type: "agents_no_session" } }));
  await settle(2000);
  assert.deepEqual([feed.get().line, feed.get().trouble], ["refused", "This session was deleted."]);
  refuse(null);
  await settle(60_000);
  assert.equal(lines.length, 1);
});
