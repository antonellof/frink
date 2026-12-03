// The code that runs INSIDE the code sandbox, and the document that
// carries it there.
//
// The sandbox is an `<iframe sandbox="allow-scripts">` (no
// `allow-same-origin`, so its origin is opaque) whose `srcdoc` is built
// here. That document holds a tiny host script, which never runs model
// code itself: it starts one Web Worker per run, forwards the worker's
// messages to the page, and terminates the worker on Stop or timeout.
//
// The functions below are shipped as SOURCE TEXT
// (`Function.prototype.toString`), because an opaque-origin document
// cannot load a script from this app's origin. Each must therefore be
// self-contained: it may use its parameters and standard globals and
// nothing else from this module. `sandbox-runtime.test.ts` runs the
// JavaScript worker from that text in a `node:vm` context, which is
// what proves the text alone is enough.

import {
  describeValue,
  IMAGE_MAX_CHARS,
  MAX_IMAGES,
  SANDBOX_SOURCE,
  takeWithin,
} from "./run-code.ts";

/** Pyodide release the Python runner loads, pinned exactly. */
export const PYODIDE_VERSION = "314.0.8";

/** jsDelivr's copy of that release. */
export const PYODIDE_CDN_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

/**
 * Subresource-integrity hashes of the five files Pyodide's core is made
 * of, so the interpreter that runs is byte-for-byte the release that was
 * reviewed, whoever serves it. They were computed from the CDN copy and
 * checked identical to the `pyodide@314.0.8` npm tarball, so a
 * self-hosted copy of that tarball matches them too. Packages loaded
 * later (`numpy`, ...) are checked by Pyodide itself against the sha256
 * in `pyodide-lock.json`, which is pinned here.
 */
export const PYODIDE_INTEGRITY: Readonly<Record<string, string>> = {
  "pyodide.mjs":
    "sha384-VR+eYp8LZKGhhQ7Nql3TONJIMizM0VRxz87k6V7IyuQHElicjy7ULmkOuB2LFR3b",
  "pyodide.asm.mjs":
    "sha384-zZV4ZBUhsbFzcmaHqwfipWI/BS8YH7Duesu1Rrtyx1HRqFAyz+Mt/HRiMtNyWdwU",
  "pyodide.asm.wasm":
    "sha384-L3e25SSwmf8Q0I8qcgGD/PNkK1wyivO8lWFSko3xXQZ8uLNcYkZXJlX8LU3oVH/o",
  "python_stdlib.zip":
    "sha384-ShW1Tjb4ytDLumQGuwRa/PTLxHcN6agBzp2wIRZSJNK8tEt2QMRDnG69N58KhHqM",
  "pyodide-lock.json":
    "sha384-o8SQQvpVlZnOl04+3dFTJipKxul9GbViVusA379wlOrfHSgxbzt0yPiqCTxOiYES",
};

/** The iframe's `sandbox` attribute. Adding `allow-same-origin` would
 * hand model code this app's origin, its storage and its API key. */
export const SANDBOX_FLAGS = "allow-scripts";

/**
 * The sandbox document's Content-Security-Policy.
 *
 * `connect-src` is the whole network the sandbox has: Pyodide's own
 * directory and nothing else, so code cannot call the frink API, post
 * what it computed anywhere, or open a socket. `script-src` allows
 * inline (the host script), eval (that is what running JavaScript is),
 * WebAssembly, the `blob:` workers the host creates and Pyodide's
 * directory. Workers started from `blob:` URLs inherit this policy.
 */
export function sandboxCsp(indexUrl: string): string {
  return [
    "default-src 'none'",
    `script-src 'unsafe-inline' 'unsafe-eval' 'wasm-unsafe-eval' blob: ${indexUrl}`,
    "worker-src blob:",
    `connect-src ${indexUrl}`,
    "base-uri 'none'",
    "form-action 'none'",
  ].join("; ");
}

// ---------------------------------------------------------------------------
// Runs inside the iframe.

interface HostConfig {
  source: string;
  workers: { javascript: string; python: string };
}

type Msg = Record<string, unknown>;

/** The iframe's only script. Never evaluates model code. */
export function hostMain(cfg: HostConfig): void {
  const urls: Record<string, string> = {};
  for (const lang of ["javascript", "python"] as const) {
    const blob = new Blob([cfg.workers[lang]], { type: "text/javascript" });
    urls[lang] = URL.createObjectURL(blob);
  }
  const live = new Map<string, Worker>();
  // One Python interpreter loaded ahead of need and never used, so a
  // second Python run starts at once yet still in a fresh interpreter:
  // one run cannot leave state (or a patched `print`) for the next.
  let spare: Worker | null = null;
  // Classic workers only: Chrome refuses a MODULE worker whose script is
  // a `blob:` URL minted by an opaque origin, while a classic worker may
  // still `import()` modules, which is all the Python worker needs.
  const spawn = (lang: string) => new Worker(urls[lang], { name: `frink-${lang}` });
  const send = (m: Msg) => parent.postMessage({ source: cfg.source, ...m }, "*");
  const str = (v: unknown) => (typeof v === "string" ? v : undefined);
  const finish = (id: string) => {
    const w = live.get(id);
    if (!w) return;
    live.delete(id);
    w.terminate();
  };
  const run = (id: string, lang: string, code: string, cap: number) => {
    if (!Object.hasOwn(urls, lang)) {
      send({ kind: "done", id, error: `cannot run ${lang}` });
      return;
    }
    let w: Worker;
    if (lang === "python" && spare) {
      w = spare;
      spare = null;
    } else {
      w = spawn(lang);
    }
    if (lang === "python" && !spare) spare = spawn("python");
    live.set(id, w);
    w.onmessage = (e: MessageEvent) => {
      if (live.get(id) !== w) return;
      const m: Msg = typeof e.data === "object" && e.data ? e.data : {};
      if (m.kind === "output") {
        const text = str(m.text);
        if (text) {
          send({ kind: "output", id, stream: m.stream === "stderr" ? "stderr" : "stdout", text });
        }
      } else if (m.kind === "image") {
        const data = str(m.data);
        if (data) send({ kind: "image", id, mime: "image/png", data });
      } else if (m.kind === "status") {
        send({
          kind: "status",
          id,
          phase: m.phase === "running" ? "running" : "loading",
          detail: str(m.detail),
        });
      } else if (m.kind === "done") {
        send({ kind: "done", id, result: str(m.result), error: str(m.error) });
        finish(id);
      }
    };
    w.onerror = (e: ErrorEvent) => {
      e.preventDefault();
      if (live.get(id) !== w) return;
      send({ kind: "done", id, error: e.message || "the runtime failed to start" });
      finish(id);
    };
    w.postMessage({ code, cap });
  };
  addEventListener("message", (e: MessageEvent) => {
    if (e.source !== parent) return;
    const m: Msg = typeof e.data === "object" && e.data ? e.data : {};
    const id = str(m.id);
    if (!id) return;
    if (m.type === "run") {
      const code = str(m.code) ?? "";
      const cap = typeof m.cap === "number" ? m.cap : 0;
      run(id, String(m.language), code, cap);
    } else if (m.type === "stop") {
      finish(id);
    }
  });
  send({ kind: "ready" });
}

// ---------------------------------------------------------------------------
// Runs inside a JavaScript worker, one per run.

type Stream = "stdout" | "stderr";
type Fn = (...args: unknown[]) => unknown;

/**
 * Captures the console, evaluates the code at global scope, and reports
 * the completion value (what a console would print for the last
 * expression) or the thrown error. A run is done once the code returned,
 * its promise settled, and every timer it left has fired or been cleared;
 * a `setInterval` nobody clears runs into the timeout.
 */
export function jsWorkerMain(
  take: typeof takeWithin,
  describe: typeof describeValue,
): void {
  const g = globalThis as unknown as Record<string, unknown> & {
    postMessage: (m: Msg) => void;
  };
  const post = (m: Msg) => g.postMessage(m);
  let cap = 0;
  let used = 0;
  let cut = false;
  const emit = (stream: Stream, text: string) => {
    if (cut || text === "") return;
    const kept = take(used, text, cap);
    used += kept.length;
    if (kept) post({ kind: "output", stream, text: kept });
    if (kept.length < text.length) cut = true;
  };
  const line = (args: unknown[]) =>
    args.map((a) => (typeof a === "string" ? a : describe(a))).join(" ") + "\n";
  const con = console as unknown as Record<string, Fn>;
  for (const k of ["log", "info", "debug", "trace", "table", "dir"]) {
    con[k] = (...a: unknown[]) => emit("stdout", line(a));
  }
  for (const k of ["warn", "error"]) {
    con[k] = (...a: unknown[]) => emit("stderr", line(a));
  }
  const errorText = (e: unknown) =>
    e instanceof Error ? `${e.name}: ${e.message}` : `Uncaught ${describe(e)}`;

  const setT = setTimeout;
  const clearT = clearTimeout;
  const setI = setInterval;
  const clearI = clearInterval;
  const timers = new Set<unknown>();
  let outcome: Msg | null = null;
  let reported = false;
  const settle = () => {
    if (reported || !outcome || timers.size > 0) return;
    // One macrotask later, so microtasks the last callback queued
    // (a `.then` that logs) still land before the worker is ended.
    setT(() => {
      if (reported || !outcome || timers.size > 0) return;
      reported = true;
      post({ kind: "done", ...outcome });
    }, 0);
  };
  const guard = (fn: unknown, args: unknown[]) => {
    try {
      if (typeof fn === "function") (fn as Fn)(...args);
    } catch (e) {
      emit("stderr", `Uncaught ${errorText(e)}\n`);
    }
  };
  g.setTimeout = (fn: unknown, ms?: number, ...args: unknown[]) => {
    const h = setT(() => {
      timers.delete(h);
      guard(fn, args);
      settle();
    }, ms);
    timers.add(h);
    return h;
  };
  g.setInterval = (fn: unknown, ms?: number, ...args: unknown[]) => {
    const h = setI(() => guard(fn, args), ms);
    timers.add(h);
    return h;
  };
  const clear = (h: unknown, native: Fn) => {
    native(h);
    if (timers.delete(h)) settle();
  };
  g.clearTimeout = (h: unknown) => clear(h, clearT as Fn);
  g.clearInterval = (h: unknown) => clear(h, clearI as Fn);
  if (typeof g.addEventListener === "function") {
    (g.addEventListener as Fn)("unhandledrejection", (e: PromiseRejectionEvent) => {
      e.preventDefault();
      emit("stderr", `Uncaught (in promise) ${errorText(e.reason)}\n`);
    });
  }

  g.onmessage = async (e: { data: { code: string; cap: number } }) => {
    cap = e.data.cap;
    const code = e.data.code;
    post({ kind: "status", phase: "running" });
    try {
      let value: unknown;
      try {
        // Indirect eval: global scope, so the code sees none of this
        // closure, and the completion value of a script is the value of
        // its last expression statement.
        value = (0, eval)(code);
      } catch (err) {
        // Top-level `await` is a SyntaxError in a script. Run it as an
        // async function body instead; there is no completion value then.
        if (!(err instanceof SyntaxError) || !/\bawait\b/.test(code)) throw err;
        const AsyncFunction = (async () => {}).constructor as new (
          body: string,
        ) => () => Promise<unknown>;
        value = await new AsyncFunction(code)();
      }
      if (
        value !== null &&
        (typeof value === "object" || typeof value === "function") &&
        typeof (value as { then?: unknown }).then === "function"
      ) {
        value = await value;
      }
      outcome = value === undefined ? {} : { result: describe(value) };
    } catch (err) {
      outcome = { error: errorText(err) };
    }
    settle();
  };
}

// ---------------------------------------------------------------------------
// Runs inside a Python worker.

interface PyConfig {
  indexUrl: string;
  integrity: Record<string, string>;
  /** Figures per run, and the largest one in base64 characters. */
  maxImages: number;
  imageMaxChars: number;
}

interface Pyodide {
  setStdout(o: { write: (buf: Uint8Array) => number }): void;
  setStderr(o: { write: (buf: Uint8Array) => number }): void;
  setStdin(o: { error: boolean }): void;
  runPython(code: string): unknown;
  loadPackagesFromImports(
    code: string,
    o: { messageCallback: (m: string) => void; errorCallback: (m: string) => void },
  ): Promise<unknown>;
  globals: { get(name: string): ((src: string) => Promise<unknown>) & { destroy(): void } };
  registerJsModule(name: string, module: object): void;
}

/**
 * Python run once per interpreter, before any cell: the cell runner, and
 * matplotlib made headless. Pyodide's own matplotlib backend draws into
 * the page's DOM, which a worker does not have (`plt.show()` failed with
 * "window is not defined"). `MPLBACKEND` points matplotlib, whenever the
 * cell imports it, at a backend written here: Agg's canvas, and a `show`
 * that renders every open figure to PNG and sends it to the page. A cell
 * that leaves figures open without calling `show` gets them shown at its
 * end, as a notebook does. `savefig` is plain Agg and works as usual.
 */
export const PY_PRELUDE = [
  "import os as _frink_os, sys as _frink_sys",
  "import traceback as _frink_tb, warnings as _frink_warnings",
  // Pyodide's matplotlib build warns on every savefig; it is not the cell's doing.
  "_frink_warnings.filterwarnings('ignore', message='The [xy] parameter as float was deprecated')",
  "from pyodide.code import eval_code_async as _frink_eval",
  "_frink_os.makedirs('/tmp/_frink', exist_ok=True)",
  "with open('/tmp/_frink/_frink_mpl.py', 'w') as _f:",
  "    _f.write('''",
  "from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas",
  "from matplotlib.backend_bases import FigureManagerBase as FigureManager",
  "",
  "def show(*args, **kwargs):",
  "    import base64, io",
  "    from matplotlib import pyplot",
  "    from _frink import image",
  "    for num in pyplot.get_fignums():",
  "        buf = io.BytesIO()",
  "        pyplot.figure(num).savefig(buf, format='png')",
  "        image(base64.b64encode(buf.getvalue()).decode('ascii'))",
  "    pyplot.close('all')",
  "''')",
  "_frink_sys.path.append('/tmp/_frink')",
  "_frink_os.environ['MPLBACKEND'] = 'module://_frink_mpl'",
  "def _frink_flush():",
  "    plt = _frink_sys.modules.get('matplotlib.pyplot')",
  "    if plt is None or not plt.get_fignums():",
  "        return",
  "    try:",
  "        import _frink_mpl",
  "        _frink_mpl.show()",
  "    except Exception as e:",
  "        print(f'could not show the figures: {e}', file=_frink_sys.stderr)",
  // One cell in a fresh namespace. The answer is "R" + the repr of the
  // last expression, "E" + a traceback trimmed to the cell's own frames
  // (Pyodide's runner frames above them are noise), or None.
  "async def _frink_run(src):",
  "    try:",
  "        value = await _frink_eval(src, {'__name__': '__main__'}, filename='<cell>')",
  "    except BaseException as e:",
  "        tb = e.__traceback__",
  "        while tb is not None and tb.tb_frame.f_code.co_filename != '<cell>':",
  "            tb = tb.tb_next",
  "        _frink_flush()",
  "        return 'E' + ''.join(_frink_tb.format_exception(type(e), e, tb))",
  "    _frink_flush()",
  "    return None if value is None else 'R' + repr(value)",
].join("\n");

/**
 * Loads Pyodide as soon as the worker starts (so a spare is warm), then
 * runs one cell: imports resolved to packages first, stdout and stderr
 * streamed, and the repr of the last expression returned, as a notebook
 * would show it.
 */
export function pyWorkerMain(
  cfg: PyConfig,
  prelude: string,
  take: typeof takeWithin,
): void {
  const g = globalThis as unknown as Record<string, unknown> & {
    postMessage: (m: Msg) => void;
  };
  const post = (m: Msg) => g.postMessage(m);
  const realFetch = fetch.bind(globalThis);
  const pinned = (url: string) => {
    if (!url.startsWith(cfg.indexUrl)) return undefined;
    const name = url.slice(cfg.indexUrl.length);
    return Object.hasOwn(cfg.integrity, name) ? cfg.integrity[name] : undefined;
  };
  // Pyodide fetches its wasm, stdlib and lock file itself; this adds the
  // pinned hash to each of those requests, so a file that differs from
  // the reviewed release fails to load instead of running. Pyodide only
  // logs a failed wasm fetch and then waits for ever, so a pinned file
  // that fails also rejects `pinFailed`, which the load races.
  let failPin: (e: Error) => void = () => {};
  const pinFailed = new Promise<never>((_, reject) => (failPin = reject));
  pinFailed.catch(() => {});
  g.fetch = (input: RequestInfo | URL, init?: RequestInit) => {
    const url =
      typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    const integrity = pinned(url);
    if (!integrity) return realFetch(input, init);
    const res = realFetch(input, { ...init, integrity });
    const name = url.slice(cfg.indexUrl.length);
    res.then(
      (r) => r.ok || failPin(new Error(`could not load ${name}: HTTP ${r.status}`)),
      (e) => failPin(new Error(`could not load ${name} (does it match its pinned hash?): ${e}`)),
    );
    return res;
  };
  // Pyodide refuses to start in a classic worker, which it detects by
  // `importScripts` working. It needs a module context only for its own
  // `import()` of `pyodide.asm.mjs`, which this worker does itself below
  // and hands over as `createPyodideModule`; `import()` works in a
  // classic worker. Nothing here loads a classic script.
  g.importScripts = undefined;
  // A module import cannot carry an integrity hash, so the two JS files
  // are fetched with one and imported from a `blob:` URL of the bytes
  // that passed it.
  // Built with `Function` so no bundler rewrites the import expression.
  const dynamicImport = new Function("u", "return import(u)") as (
    u: string,
  ) => Promise<Record<string, unknown>>;
  const importPinned = async (name: string) => {
    const res = await realFetch(cfg.indexUrl + name, {
      integrity: pinned(cfg.indexUrl + name),
    }).catch((e) => {
      throw new Error(`could not load ${name} (does it match its pinned hash?): ${e}`);
    });
    if (!res.ok) throw new Error(`could not load ${name}: HTTP ${res.status}`);
    const blob = new Blob([await res.text()], { type: "text/javascript" });
    const url = URL.createObjectURL(blob);
    try {
      return await dynamicImport(url);
    } finally {
      URL.revokeObjectURL(url);
    }
  };

  let cap = 0;
  let used = 0;
  let cut = false;
  const emit = (stream: Stream, text: string) => {
    if (cut || text === "") return;
    const kept = take(used, text, cap);
    used += kept.length;
    if (kept) post({ kind: "output", stream, text: kept });
    if (kept.length < text.length) cut = true;
  };
  const decoders = { stdout: new TextDecoder(), stderr: new TextDecoder() };
  const writer = (stream: Stream) => ({
    write: (buf: Uint8Array) => {
      emit(stream, decoders[stream].decode(buf, { stream: true }));
      return buf.length;
    },
  });

  let loaded = false;
  const ready: Promise<Pyodide> = (async () => {
    const loader = await importPinned("pyodide.mjs");
    const asm = await importPinned("pyodide.asm.mjs");
    const loadPyodide = loader.loadPyodide as (o: object) => Promise<Pyodide>;
    const py = await Promise.race([
      loadPyodide({ indexURL: cfg.indexUrl, createPyodideModule: asm.default }),
      pinFailed,
    ]);
    py.setStdout(writer("stdout"));
    py.setStderr(writer("stderr"));
    // `input()` raises OSError rather than blocking a worker forever.
    py.setStdin({ error: true });
    // `plt.show()` hands each figure here as base64 PNG (PY_PRELUDE).
    let images = 0;
    py.registerJsModule("_frink", {
      image: (data: unknown) => {
        if (typeof data !== "string" || data.length > cfg.imageMaxChars) return;
        if (images >= cfg.maxImages) return;
        images += 1;
        post({ kind: "image", data });
      },
    });
    py.runPython(prelude);
    loaded = true;
    return py;
  })();
  ready.catch(() => {});

  g.onmessage = async (e: { data: { code: string; cap: number } }) => {
    cap = e.data.cap;
    const code = e.data.code;
    const done: Msg = { kind: "done" };
    try {
      if (!loaded) post({ kind: "status", phase: "loading", detail: "Loading Python" });
      const py = await ready;
      await py.loadPackagesFromImports(code, {
        messageCallback: (m) => post({ kind: "status", phase: "loading", detail: m }),
        errorCallback: (m) => emit("stderr", `${m}\n`),
      });
      post({ kind: "status", phase: "running" });
      const runCell = py.globals.get("_frink_run");
      try {
        const answer = await runCell(code);
        if (typeof answer === "string" && answer.startsWith("R")) done.result = answer.slice(1);
        if (typeof answer === "string" && answer.startsWith("E")) done.error = answer.slice(1);
      } finally {
        runCell.destroy();
      }
    } catch (err) {
      done.error = err instanceof Error ? err.message : String(err);
    }
    emit("stdout", decoders.stdout.decode());
    emit("stderr", decoders.stderr.decode());
    post(done);
  };
}

// ---------------------------------------------------------------------------
// Assembly.

/** Source of the JavaScript worker, for code that never names the page. */
export function jsWorkerSource(): string {
  return `(${jsWorkerMain.toString()})((${takeWithin.toString()}),(${describeValue.toString()}));`;
}

/** Source of the Python worker. */
export function pyWorkerSource(indexUrl: string): string {
  const cfg: PyConfig = {
    indexUrl,
    integrity: { ...PYODIDE_INTEGRITY },
    maxImages: MAX_IMAGES,
    imageMaxChars: IMAGE_MAX_CHARS,
  };
  return `(${pyWorkerMain.toString()})(${JSON.stringify(cfg)},${JSON.stringify(PY_PRELUDE)},(${takeWithin.toString()}));`;
}

/** A value as a JS literal that is safe inside an HTML `<script>`. */
function scriptLiteral(v: unknown): string {
  return JSON.stringify(v)
    .replace(/</g, "\\u003c");
}

/** The sandbox iframe's whole document. */
export function sandboxDocument(indexUrl: string): string {
  const cfg: HostConfig = {
    source: SANDBOX_SOURCE,
    workers: { javascript: jsWorkerSource(), python: pyWorkerSource(indexUrl) },
  };
  const csp = sandboxCsp(indexUrl).replace(/&/g, "&amp;").replace(/"/g, "&quot;");
  const host = hostMain.toString();
  if (/<\/script/i.test(host)) throw new Error("host script cannot be inlined");
  return (
    `<!doctype html><html><head><meta charset="utf-8">` +
    `<meta http-equiv="Content-Security-Policy" content="${csp}">` +
    `<script>(${host})(${scriptLiteral(cfg)});</script>` +
    `</head><body></body></html>`
  );
}
