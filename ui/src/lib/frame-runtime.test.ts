// A visible code frame's own script, run from the source TEXT it ships
// as.
//
// The frame document's script is evaluated here in a fresh `node:vm`
// context with a stand-in for the few page APIs it touches (`parent`,
// `document`, event listeners), so a helper that reached outside its
// own body would fail here rather than in a browser. What the frame
// draws needs a browser; what is pinned here is the protocol (output,
// size, done), the cap, and the document: the policy before
// any script, no network, the block's code unable to close the script.

import assert from "node:assert/strict";
import { test } from "node:test";
import vm from "node:vm";

import { SANDBOX_SOURCE } from "./run-code.ts";
import { frameCsp, frameDocument } from "./frame-runtime.ts";

type Msg = Record<string, unknown>;

/** The one inline script of a frame document. */
function scriptOf(doc: string): string {
  const open = doc.indexOf("<script>") + "<script>".length;
  return doc.slice(open, doc.indexOf("</script>", open));
}

interface FakePage {
  messages: Msg[];
  fire(type: string, event?: Record<string, unknown>): void;
  setBody(shown: boolean, height: number): void;
}

/**
 * Run a frame document's script against a stand-in page. Resolves once
 * the frame says `done`.
 */
function runFrame(
  language: "javascript" | "html",
  code: string,
  cap = 1000,
  /** The document's height before the code runs: an empty body still
   * has one (its margins, or `100vh`), which must not size the frame. */
  initialHeight = 0,
): { page: FakePage; done: Promise<Msg[]> } {
  const messages: Msg[] = [];
  const listeners = new Map<string, ((e: unknown) => void)[]>();
  let shown = false;
  let height = initialHeight;
  let resolve: (ms: Msg[]) => void = () => {};
  const done = new Promise<Msg[]>((r) => (resolve = r));
  const body = {
    querySelector: () => (shown ? {} : null),
    get textContent() {
      return "";
    },
  };
  const ctx: Record<string, unknown> = {
    console: { log() {}, warn() {}, error() {} },
    setTimeout,
    clearTimeout,
    parent: {
      postMessage(m: Msg, target: string) {
        assert.equal(target, "*");
        const copy = JSON.parse(JSON.stringify(m)) as Msg;
        messages.push(copy);
        if (copy.kind === "done") resolve(messages);
      },
    },
    document: {
      readyState: "interactive",
      body,
      documentElement: {
        get scrollHeight() {
          return height;
        },
      },
    },
    addEventListener(type: string, fn: (e: unknown) => void) {
      listeners.set(type, [...(listeners.get(type) ?? []), fn]);
    },
  };
  vm.createContext(ctx);
  vm.runInContext(scriptOf(frameDocument("f1", language, code, cap)), ctx);
  const page: FakePage = {
    messages,
    fire(type, event = {}) {
      for (const fn of listeners.get(type) ?? []) fn({ preventDefault() {}, ...event });
    },
    setBody(s, h) {
      shown = s;
      height = h;
    },
  };
  return { page, done };
}

const strip = (ms: Msg[]) =>
  ms.map(({ source, id, ...rest }) => {
    assert.equal(source, SANDBOX_SOURCE);
    assert.equal(id, "f1");
    return rest;
  });

test("JavaScript in a frame reports its output, its size and its result", async () => {
  const { done } = runFrame(
    "javascript",
    `console.log("drew", 2); console.warn("careful"); 6 * 7`,
    1000,
    150,
  );
  const ms = strip(await done);
  assert.deepEqual(ms, [
    // Nothing on the body yet: the frame asks for no height.
    { kind: "size", height: 0 },
    { kind: "output", stream: "stdout", text: "drew 2\n" },
    { kind: "output", stream: "stderr", text: "careful\n" },
    { kind: "done", result: "42" },
  ]);
});

test("a frame that shows something asks for its height", async () => {
  const run = runFrame("javascript", `1`);
  // What the code would have drawn, before the frame measures at done.
  run.page.setBody(true, 312.4);
  const ms = strip(await run.done);
  assert.deepEqual(ms.slice(-2), [
    { kind: "size", height: 313 },
    { kind: "done", result: "1" },
  ]);
});

test("a thrown error, top-level await and a rejected promise", async () => {
  const thrown = strip(await runFrame("javascript", `console.log("before"); null.x`).done);
  assert.deepEqual(thrown.at(-2), { kind: "output", stream: "stdout", text: "before\n" });
  assert.match(String(thrown.at(-1)?.error), /^TypeError: /);

  const awaited = strip(
    await runFrame("javascript", `await new Promise((r) => setTimeout(r, 5)); console.log("after")`)
      .done,
  );
  assert.deepEqual(awaited.at(-2), { kind: "output", stream: "stdout", text: "after\n" });
  assert.deepEqual(awaited.at(-1), { kind: "done" });

  const rejected = strip(await runFrame("javascript", `Promise.reject(new RangeError("no"))`).done);
  assert.deepEqual(rejected.at(-1), { kind: "done", error: "RangeError: no" });
});

test("the frame caps its own output", async () => {
  const ms = strip(await runFrame("javascript", `for (let i = 0; i < 50; i++) console.log("xxxx")`, 12).done);
  const text = ms
    .filter((m) => m.kind === "output")
    .map((m) => m.text)
    .join("");
  assert.equal(text, "xxxx\nxxxx\nxx");
});

test("an HTML page is done at load, and its script errors are reported", async () => {
  const run = runFrame("html", `<canvas></canvas><script>boom()</script>`);
  assert.deepEqual(run.page.messages, []);
  run.page.fire("error", { message: "Uncaught ReferenceError: boom is not defined" });
  run.page.setBody(true, 150);
  run.page.fire("DOMContentLoaded");
  run.page.fire("load");
  const ms = strip(await run.done);
  assert.deepEqual(ms, [
    { kind: "output", stream: "stderr", text: "Uncaught ReferenceError: boom is not defined\n" },
    { kind: "size", height: 150 },
    { kind: "done" },
  ]);
});

test("the frame document has no network, and the code cannot escape its script", () => {
  const csp = frameCsp();
  assert.match(csp, /^default-src 'none'/);
  assert.doesNotMatch(csp, /connect-src|https?:|\*/);
  assert.match(csp, /script-src 'unsafe-inline' 'unsafe-eval'(;|$)/);

  const hostile = `</script><script>parent.document.cookie</script><!--`;
  const js = frameDocument("f1", "javascript", hostile, 10);
  // The policy is in force before the first script runs.
  const meta = js.indexOf('http-equiv="Content-Security-Policy"');
  assert.ok(meta > 0 && meta < js.indexOf("<script>"));
  // One script element: the code is data inside it, not markup.
  assert.equal(js.match(/<script/g)?.length, 1);
  assert.equal(js.match(/<\/script/g)?.length, 1);

  // An HTML block IS markup, and follows the frame's own head unchanged,
  // so the policy and the frame's script come before any of it.
  const page = `<!doctype html><html><head><title>t</title></head><body><canvas></canvas></body></html>`;
  const html = frameDocument("f1", "html", page, 10);
  assert.ok(html.endsWith(page));
  const policy = html.indexOf('http-equiv="Content-Security-Policy"');
  const own = html.indexOf("<script>");
  assert.ok(policy > 0 && policy < own && own < html.indexOf(page));
});
