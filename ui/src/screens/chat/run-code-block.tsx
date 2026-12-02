import { useCallback, useEffect, useRef, useState } from "react";
import type { SyntaxHighlighterProps } from "@assistant-ui/react-markdown";
import { Play, Square, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { CopyButton } from "@/components/ui/copy-button";
import { fmtMs } from "@/lib/format";
import {
  initialRun,
  isActive,
  OUTPUT_CAP_CHARS,
  reduceRun,
  RUN_TIMEOUT_MS,
  type RunAction,
  type RunLanguage,
  type RunState,
} from "@/lib/run-code";
import type { RunHandle } from "./code-sandbox";

// A fenced JavaScript or Python block with a Run button and, once run,
// its output underneath. Nothing runs until the button is pressed, and
// the code runs in the browser's sandbox, never on the server: see
// `lib/run-code.ts`.
//
// It renders the whole block (header, code, output) because the header
// and the output must share one run's state, and the markdown primitive
// renders a header and a highlighter as siblings with no parent of ours
// between them. `markdown.tsx` hands runnable fences here and suppresses
// their ordinary header.

function statusLine(s: RunState, language: RunLanguage): string {
  const took =
    s.startedAt !== undefined && s.endedAt !== undefined
      ? ` in ${fmtMs(s.endedAt - s.startedAt)}`
      : "";
  switch (s.phase) {
    case "loading":
      return s.detail ?? (language === "python" ? "Loading Python" : "Starting");
    case "running":
      return "Running";
    case "done":
      return `Finished${took}`;
    case "failed":
      return took ? `Failed${took}` : "Failed";
    case "stopped":
      return "Stopped";
    case "timeout":
      return s.startedAt !== undefined
        ? `Stopped after ${RUN_TIMEOUT_MS / 1000} s, the time limit`
        : "Gave up loading the runtime";
  }
}

export function RunCodeBlock({
  components: { Pre, Code },
  language,
  code,
  run,
}: SyntaxHighlighterProps & { run: RunLanguage }) {
  const [state, setState] = useState<RunState | null>(null);
  const handle = useRef<RunHandle | null>(null);
  // Which run the state belongs to. A callback from an earlier run, or
  // from a run whose block unmounted, is dropped rather than applied.
  const current = useRef<object | null>(null);

  useEffect(
    () => () => {
      current.current = null;
      handle.current?.stop();
    },
    [],
  );

  const onRun = useCallback(async () => {
    handle.current?.stop();
    const token = {};
    current.current = token;
    setState(initialRun());
    const apply = (a: RunAction) => {
      if (current.current !== token) return;
      setState((s) => (s ? reduceRun(s, a, performance.now()) : s));
    };
    try {
      const { startRun } = await import("./code-sandbox");
      if (current.current !== token) return;
      handle.current = startRun(run, code, apply);
    } catch (e) {
      apply({ kind: "fail", error: `could not start the sandbox: ${String(e)}` });
    }
  }, [code, run]);

  const onStop = useCallback(() => handle.current?.stop(), []);
  const onClear = useCallback(() => {
    handle.current?.stop();
    current.current = null;
    setState(null);
  }, []);

  const active = state !== null && isActive(state.phase);
  const hasOutput =
    state !== null &&
    (state.chunks.length > 0 || state.result !== undefined || state.error !== undefined);

  return (
    <>
      <div className="aui-code-header flex items-center gap-2 bg-inset px-3 py-1.5">
        <span className="font-mono text-2xs tracking-wide text-faint uppercase">
          {language}
        </span>
        <span className="flex-1" />
        {active ? (
          <Button type="button" variant="ghost" size="sm" onClick={onStop} title="Stop">
            <Square />
            <span>Stop</span>
          </Button>
        ) : (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            onClick={onRun}
            title={`Run in a sandbox in this browser (${
              run === "python" ? "Python via Pyodide" : "JavaScript"
            }), never on the server`}
          >
            <Play />
            <span>{state ? "Run again" : "Run"}</span>
          </Button>
        )}
        <CopyButton getText={() => code} label="Copy code" />
      </div>
      <Pre>
        <Code>{code}</Code>
      </Pre>
      {state ? (
        <div className="aui-code-output" role="region" aria-label="Output">
          <div className="flex items-center gap-2 border-b border-line px-3 py-1 text-2xs text-faint">
            <span aria-live="polite">
              {statusLine(state, run)}
              {state.truncated
                ? ` · output cut at ${Math.round(OUTPUT_CAP_CHARS / 1024)} K characters`
                : ""}
            </span>
            <span className="flex-1" />
            {!active ? (
              <Button
                type="button"
                variant="ghost"
                size="iconSm"
                onClick={onClear}
                aria-label="Clear output"
                title="Clear output"
              >
                <X />
              </Button>
            ) : null}
          </div>
          {hasOutput ? (
            <div className="max-h-80 overflow-auto px-3 py-2 font-mono text-code break-words whitespace-pre-wrap">
              {state.chunks.map((c, i) => (
                <span key={i} className={c.stream === "stderr" ? "text-err" : undefined}>
                  {c.text}
                </span>
              ))}
              {state.result !== undefined ? (
                <div className="text-muted">
                  <span className="text-faint select-none">{"⇒ "}</span>
                  {state.result}
                </div>
              ) : null}
              {state.error !== undefined ? <div className="text-err">{state.error}</div> : null}
            </div>
          ) : null}
        </div>
      ) : null}
    </>
  );
}
