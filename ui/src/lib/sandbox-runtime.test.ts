// The sandbox's own code, run from the source TEXT it ships as.
//
// The JavaScript worker is evaluated here in a fresh `node:vm` context
// from `jsWorkerSource()`, exactly the string the iframe turns into a
// worker, so a helper that reached outside its own body would fail here
// rather than in a browser. The Python worker needs Pyodide and a
// browser, so only its document-level guarantees are pinned: the CSP,
// the pinned files and the sandbox flags.

import assert from "node:assert/strict";
import { test } from "node:test";
import vm from "node:vm";

import { MAX_IMAGES, SANDBOX_SOURCE } from "./run-code.ts";
import {
  jsWorkerSource,
  PY_PRELUDE,
  PYODIDE_CDN_URL,
  PYODIDE_INTEGRITY,
  PYODIDE_VERSION,
  pyWorkerSource,
  SANDBOX_FLAGS,
  sandboxCsp,
  sandboxDocument,
} from "./sandbox-runtime.ts";

type Msg = Record<string, unknown>;

/** Run `code` in a JS worker built from its shipped source. */
function runJs(code: string, cap = 1000): Promise<Msg[]> {
  return new Promise((resolve) => {
    const messages: Msg[] = [];
    const ctx: Record<string, unknown> = {
      console: { log() {}, warn() {}, error() {} },
      setTimeout,
      clearTimeout,
      setInterval,
      clearInterval,
      // A copy into this realm, as structured clone would make one.
      postMessage(m: Msg) {
        messages.push(JSON.parse(JSON.stringify(m)));
        if (m.kind === "done") resolve(messages);
      },
    };
    vm.createContext(ctx);
    vm.runInContext(jsWorkerSource(), ctx);
    (ctx.onmessage as (e: unknown) => void)({ data: { code, cap } });
  });
}

const outputs = (ms: Msg[]) =>
  ms.filter((m) => m.kind === "output").map((m) => `${m.stream}:${m.text}`);
const done = (ms: Msg[]) => {
  const { kind: _kind, ...rest } = ms[ms.length - 1];
  return rest;
};

test("console output is captured and the last expression is the result", async () => {
  const ms = await runJs(`
    console.log("hello", 1, {a: [2]});
    console.error("oops");
    const x = 6 * 7;
    x;
  `);
  assert.deepEqual(ms[0], { kind: "status", phase: "running" });
  assert.deepEqual(outputs(ms), ["stdout:hello 1 {a: [2]}\n", "stderr:oops\n"]);
  assert.deepEqual(done(ms), { result: "42" });
});

test("a thrown error is the run's error, and output before it is kept", async () => {
  const ms = await runJs(`console.log("before"); null.x;`);
  assert.deepEqual(outputs(ms), ["stdout:before\n"]);
  assert.match(String(done(ms).error), /^TypeError: /);

  const thrown = await runJs(`throw "plain"`);
  assert.deepEqual(done(thrown), { error: 'Uncaught "plain"' });

  const syntax = await runJs(`let = ;`);
  assert.match(String(done(syntax).error), /^SyntaxError: /);
});

test("top-level await runs, and a returned promise is awaited", async () => {
  const ms = await runJs(`
    await new Promise((r) => setTimeout(r, 5));
    console.log("after await");
  `);
  assert.deepEqual(outputs(ms), ["stdout:after await\n"]);
  assert.deepEqual(done(ms), {});

  const promised = await runJs(`Promise.resolve([1, 2])`);
  assert.deepEqual(done(promised), { result: "[1, 2]" });
});

test("a run waits for the timers it left, then ends", async () => {
  const ms = await runJs(`
    setTimeout(() => console.log("later"), 10);
    let n = 0;
    const h = setInterval(() => { n++; if (n === 3) { clearInterval(h); console.log("ticks", n); } }, 1);
    setTimeout(() => { throw new Error("in a callback"); }, 1);
    "sync result";
  `);
  const out = outputs(ms);
  assert.ok(out.includes("stdout:later\n"), out.join("|"));
  assert.ok(out.includes("stdout:ticks 3\n"), out.join("|"));
  assert.ok(out.includes("stderr:Uncaught Error: in a callback\n"), out.join("|"));
  assert.deepEqual(done(ms), { result: '"sync result"' });
});

test("the worker caps its own output, before it reaches the page", async () => {
  const ms = await runJs(`for (let i = 0; i < 1000; i++) console.log("0123456789");`, 25);
  const text = outputs(ms)
    .map((s) => s.slice("stdout:".length))
    .join("");
  assert.equal(text.length, 25);
  // Once full, nothing more is posted at all.
  assert.equal(ms.filter((m) => m.kind === "output").length, 3);
});

test("the code runs at global scope and cannot see the worker's closure", async () => {
  const ms = await runJs(`[typeof emit, typeof cap, typeof take, typeof describe]`);
  assert.deepEqual(done(ms), {
    result: '["undefined", "undefined", "undefined", "undefined"]',
  });
});

test("the sandbox document isolates the code from the app and the network", () => {
  assert.equal(SANDBOX_FLAGS, "allow-scripts");
  assert.doesNotMatch(SANDBOX_FLAGS, /same-origin/);

  const csp = sandboxCsp(PYODIDE_CDN_URL);
  assert.match(csp, /default-src 'none'/);
  assert.match(csp, new RegExp(`connect-src ${PYODIDE_CDN_URL}(;|$)`));
  assert.match(csp, /worker-src blob:(;|$)/);
  assert.doesNotMatch(csp, /\*/);
  assert.match(PYODIDE_CDN_URL, new RegExp(`/v${PYODIDE_VERSION}/full/$`));

  const doc = sandboxDocument(PYODIDE_CDN_URL);
  // The policy is in force before the first script runs.
  const meta = doc.indexOf('http-equiv="Content-Security-Policy"');
  const script = doc.indexOf("<script>");
  assert.ok(meta > 0 && meta < script);
  // One script element: nothing inside the payload can close it.
  assert.equal(doc.match(/<script/g)?.length, 1);
  assert.equal(doc.match(/<\/script/g)?.length, 1);
  assert.ok(doc.includes(SANDBOX_SOURCE));
});

test("every core Pyodide file is pinned by hash", () => {
  const py = pyWorkerSource(PYODIDE_CDN_URL);
  for (const file of [
    "pyodide.mjs",
    "pyodide.asm.mjs",
    "pyodide.asm.wasm",
    "python_stdlib.zip",
    "pyodide-lock.json",
  ]) {
    assert.match(PYODIDE_INTEGRITY[file] ?? "", /^sha384-[A-Za-z0-9+/]{64}$/, file);
    assert.ok(py.includes(PYODIDE_INTEGRITY[file]), file);
  }
});

test("Python draws matplotlib headless and sends figures as PNG", () => {
  const py = pyWorkerSource(PYODIDE_CDN_URL);
  // The backend is set before any cell can import matplotlib, and it is
  // the one written here, not Pyodide's DOM backend ("window is not
  // defined" in a worker).
  assert.ok(PY_PRELUDE.includes("environ['MPLBACKEND'] = 'module://_frink_mpl'"));
  assert.ok(PY_PRELUDE.includes("savefig(buf, format='png')"));
  assert.ok(py.includes(JSON.stringify(PY_PRELUDE)));
  assert.ok(py.includes(`"maxImages":${MAX_IMAGES}`));
});
