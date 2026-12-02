// The page's side of the code sandbox: one hidden iframe, shared by every
// code block, created on the first Run and never before.
//
// This module is loaded with a dynamic `import()` on that first click,
// so neither it nor the sandbox runtime it inlines is in the main
// bundle. Pyodide itself is not in any bundle: the Python worker fetches
// it, hash-pinned, the first time Python runs. See `lib/run-code.ts` for
// the isolation model and `lib/sandbox-runtime.ts` for what runs inside.

import {
  LOAD_TIMEOUT_MS,
  normalizeIndexUrl,
  OUTPUT_CAP_CHARS,
  parseSandboxEvent,
  RUN_TIMEOUT_MS,
  type RunAction,
  type RunLanguage,
  type SandboxCommand,
} from "@/lib/run-code";
import { PYODIDE_CDN_URL, SANDBOX_FLAGS, sandboxDocument } from "@/lib/sandbox-runtime";

/** Where Pyodide comes from: the pinned CDN release unless a build sets
 * `VITE_FRINK_PYODIDE_URL` to a self-hosted copy of the same release. */
function pyodideIndexUrl(): string | null {
  const configured = import.meta.env.VITE_FRINK_PYODIDE_URL as string | undefined;
  return configured ? normalizeIndexUrl(configured) : PYODIDE_CDN_URL;
}

type Listener = (a: RunAction) => void;

interface Sandbox {
  frame: HTMLIFrameElement;
  ready: Promise<void>;
  listeners: Map<string, Listener>;
}

let sandbox: Sandbox | null = null;

function openSandbox(indexUrl: string): Sandbox {
  if (sandbox) return sandbox;
  const frame = document.createElement("iframe");
  frame.setAttribute("sandbox", SANDBOX_FLAGS);
  frame.setAttribute("referrerpolicy", "no-referrer");
  frame.setAttribute("aria-hidden", "true");
  frame.title = "Code sandbox";
  frame.tabIndex = -1;
  frame.hidden = true;
  frame.srcdoc = sandboxDocument(indexUrl);

  const listeners = new Map<string, Listener>();
  let markReady = () => {};
  const ready = new Promise<void>((resolve) => (markReady = resolve));
  window.addEventListener("message", (e) => {
    // Only the iframe this module created, whose origin is opaque.
    if (e.source !== frame.contentWindow || e.origin !== "null") return;
    const ev = parseSandboxEvent(e.data);
    if (!ev) return;
    if (ev.kind === "ready") {
      markReady();
      return;
    }
    const { id, ...action } = ev;
    listeners.get(id)?.(action);
  });
  document.body.appendChild(frame);
  sandbox = { frame, ready, listeners };
  return sandbox;
}

function send(s: Sandbox, cmd: SandboxCommand) {
  // An opaque origin cannot be named as a target, hence "*". The
  // message is the code the user chose to run, nothing secret.
  s.frame.contentWindow?.postMessage(cmd, "*");
}

let nextId = 0;

export interface RunHandle {
  stop(): void;
}

/**
 * Run `code` in the sandbox, reporting every step to `onAction`.
 *
 * The run ends with exactly one of: a `done` from the runtime, `fail`,
 * `stop` (from `stop()`), or `timeout`, after which `onAction` is never
 * called again. Loading has its own, longer timeout; the run timeout
 * starts when the code starts.
 */
export function startRun(
  language: RunLanguage,
  code: string,
  onAction: Listener,
): RunHandle {
  const indexUrl = pyodideIndexUrl();
  if (!indexUrl) {
    onAction({
      kind: "fail",
      error: "VITE_FRINK_PYODIDE_URL is not a plain http(s) directory URL",
    });
    return { stop() {} };
  }
  const s = openSandbox(indexUrl);
  const id = `run-${++nextId}`;
  let ended = false;
  let running = false;
  let timer: ReturnType<typeof setTimeout> | undefined;

  const end = (a: RunAction) => {
    if (ended) return;
    ended = true;
    clearTimeout(timer);
    s.listeners.delete(id);
    if (a.kind !== "done") send(s, { type: "stop", id });
    onAction(a);
  };
  const arm = (ms: number) => {
    clearTimeout(timer);
    timer = setTimeout(() => end({ kind: "timeout" }), ms);
  };

  s.listeners.set(id, (a) => {
    if (ended) return;
    if (a.kind === "done") {
      end(a);
      return;
    }
    if (a.kind === "status") {
      // Once. The code itself can post a "running" status, and must not
      // be able to restart its own clock by doing so.
      if (running) return;
      if (a.phase === "running") {
        running = true;
        arm(RUN_TIMEOUT_MS);
      }
    }
    onAction(a);
  });
  arm(LOAD_TIMEOUT_MS);
  void s.ready.then(() => {
    if (!ended) send(s, { type: "run", id, language, code, cap: OUTPUT_CAP_CHARS });
  });
  return { stop: () => end({ kind: "stop" }) };
}
