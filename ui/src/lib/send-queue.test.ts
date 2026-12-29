import assert from "node:assert/strict";
import { test } from "node:test";
import { SendQueue } from "./send-queue.ts";

function queueOf(...ids: string[]) {
  const queue = new SendQueue<string>();
  for (const id of ids) queue.add("a", { id, text: id, files: 0, message: id });
  return queue;
}
const ids = (queue: SendQueue<string>, chat = "a") => queue.of(chat).items.map((item) => item.id).join("");

test("messages leave in the order they came, and only for their chat", () => {
  const queue = queueOf("1", "2");
  assert.equal(queue.next("b"), undefined);
  assert.equal(queue.next("a")?.message, "1");
  assert.equal(ids(queue), "2");
  assert.equal(queue.remove("a", "9"), undefined);
  assert.equal(queue.remove("a", "2")?.id, "2");
  assert.equal(queue.next("a"), undefined);
});

test("a held queue sends nothing until it is let go", () => {
  const queue = queueOf("1", "2");
  queue.hold("a", true);
  assert.equal(queue.next("a"), undefined);
  assert.equal(queue.remove("a", "1")?.id, "1");
  assert.equal(queue.of("a").held, true);
  queue.hold("a", false);
  assert.equal(queue.next("a")?.id, "2");
  // Emptied, it is not held for what comes later.
  queue.hold("a", true);
  assert.equal(queue.of("a").held, false);
});

test("a new chat's messages follow it to its id", () => {
  const queue = queueOf("1");
  queue.rename("a", "b");
  assert.equal(ids(queue), "");
  assert.equal(ids(queue, "b"), "1");
});

test("what is read stays the same object until it changes, and a change is told", () => {
  const queue = queueOf("1");
  assert.equal(queue.of("a"), queue.of("a"));
  assert.equal(queue.of("x"), queue.of("y"));
  let told = 0;
  const stop = queue.subscribe(() => told++);
  queue.hold("a", true);
  queue.hold("a", true);
  assert.equal(told, 1);
  stop();
  queue.hold("a", false);
  assert.equal(told, 1);
});
