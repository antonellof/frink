import {
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type KeyboardEvent,
} from "react";
import type { SyntaxHighlighterProps } from "@assistant-ui/react-markdown";
import {
  ChevronDown,
  ChevronUp,
  CircleAlert,
  Eye,
  LoaderCircle,
  Maximize2,
  Play,
  RotateCcw,
  Square,
  X,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { CopyButton } from "@/components/ui/copy-button";
import {
  initialRun,
  isActive,
  OUTPUT_CAP_CHARS,
  reduceRun,
  runTarget,
  type RunAction,
  type RunLanguage,
  type RunState,
} from "@/lib/run-code";
import {
  codeCollapsed,
  lineCount,
  offersTabs,
  RUN_VERB,
  statusText,
  statusTone,
} from "@/lib/run-view";
import { cn } from "@/lib/utils";
import { HighlightedCode } from "./code";
import type { RunHandle } from "./code-sandbox";

// A fenced JavaScript or Python block with a Run button, or an HTML
// block with a Preview button, and, once run, its output underneath:
// text, figures, and for HTML or JavaScript that uses the page, the
// sandboxed frame it drew in. Nothing runs until the button is pressed,
// and the code runs in the browser's sandbox, never on the server: see
// `lib/run-code.ts`.
//
// The block is one card: header (language, Code / Preview tabs for a
// page, Copy), the code, the run bar right under it (Run, Stop, the
// status, Expand, Clear), and the output right under the bar, so the
// button and what it produces are in one place. What shows when is in
// `lib/run-view.ts`.
//
// It renders the whole card because the header, the bar and the output
// share one run's state, and the markdown primitive renders a header
// and a highlighter as siblings with no parent of ours between them.
// `markdown.tsx` hands runnable fences here and suppresses their
// ordinary header.
//
// Expand lifts the output panel itself into the top layer (the Popover
// API) and stretches it over the window. The panel is never moved in
// the document, because a moved iframe reloads, which would end its run:
// the frame keeps its sandbox, its state and its animation, and only
// its viewport grows. A canvas the code sized once at startup keeps that
// size until Run again, which the enlarged panel offers.

/** Where a frame run's iframe goes: attached once, never moved. */
function FrameSlot({ frame }: { frame: HTMLIFrameElement }) {
  const host = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    // Appending a node that is already in place still moves it, and a
    // moved iframe reloads (ending its run), so only ever once.
    const el = host.current;
    if (el && frame.parentNode !== el) el.appendChild(frame);
  }, [frame]);
  return <div ref={host} className="aui-code-frame-host" />;
}

function Status({ state, run }: { state: RunState; run: RunLanguage }) {
  const tone = statusTone(state.phase);
  return (
    <span
      className={cn(
        "flex min-w-0 items-center gap-1.5 truncate text-2xs",
        tone === "error" ? "text-err" : "text-faint",
      )}
      aria-live="polite"
    >
      {tone === "busy" ? (
        <LoaderCircle className="size-3 shrink-0 animate-spin" aria-hidden />
      ) : tone === "error" ? (
        <CircleAlert className="size-3 shrink-0" aria-hidden />
      ) : null}
      <span className="truncate">
        {statusText(state, run)}
        {state.truncated
          ? ` · output cut at ${Math.round(OUTPUT_CAP_CHARS / 1024)} K characters`
          : ""}
      </span>
    </span>
  );
}

type View = "code" | "preview";

export function RunCodeBlock({
  components: { Pre, Code },
  language,
  code,
  run,
}: SyntaxHighlighterProps & { run: RunLanguage }) {
  const [state, setState] = useState<RunState | null>(null);
  const [frame, setFrame] = useState<HTMLIFrameElement | null>(null);
  const [view, setView] = useState<View>("code");
  const [expanded, setExpanded] = useState(false);
  // The reader's own Show code / Hide code, which beats the default.
  const [codeOpen, setCodeOpen] = useState<boolean | null>(null);
  const handle = useRef<RunHandle | null>(null);
  // Which run the state belongs to. A callback from an earlier run, or
  // from a run whose block unmounted, is dropped rather than applied.
  const current = useRef<object | null>(null);
  const output = useRef<HTMLDivElement>(null);
  const expandButton = useRef<HTMLButtonElement>(null);
  const closeButton = useRef<HTMLButtonElement>(null);
  const ids = useId();
  const codeTab = `${ids}-code-tab`;
  const previewTab = `${ids}-preview-tab`;
  const codePanel = `${ids}-code`;
  const outputPanel = `${ids}-output`;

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
    setFrame(null);
    const toFrame = runTarget(run, code) === "frame";
    setState(initialRun(toFrame));
    // A page is what the reader asked for: show it, not the code.
    if (offersTabs(run, code)) setView("preview");
    const apply = (a: RunAction) => {
      if (current.current !== token) return;
      setState((s) => (s ? reduceRun(s, a, performance.now()) : s));
    };
    try {
      const { startRun } = await import("./code-sandbox");
      if (current.current !== token) return;
      handle.current = startRun(run, code, apply);
      setFrame(handle.current.frame ?? null);
    } catch (e) {
      apply({ kind: "fail", error: `could not start the sandbox: ${String(e)}` });
    }
  }, [code, run]);

  const onStop = useCallback(() => handle.current?.stop(), []);
  const onClear = useCallback(() => {
    handle.current?.stop();
    current.current = null;
    setExpanded(false);
    setState(null);
    setFrame(null);
    setView("code");
    setCodeOpen(null);
  }, []);

  const closeExpanded = useCallback(() => {
    setExpanded(false);
    // Back to the control that opened it, for a keyboard reader.
    requestAnimationFrame(() => expandButton.current?.focus());
  }, []);

  // Lift the output panel into the top layer while expanded. Where the
  // Popover API is missing, the `data-expanded` styles alone still lay
  // it over the page.
  useLayoutEffect(() => {
    const el = output.current;
    if (!expanded || !el) return;
    const lift = typeof el.showPopover === "function";
    if (lift) {
      el.setAttribute("popover", "manual");
      el.showPopover();
    }
    closeButton.current?.focus();
    return () => {
      if (lift) {
        if (el.matches(":popover-open")) el.hidePopover();
        el.removeAttribute("popover");
      }
    };
  }, [expanded]);

  // Esc closes it. A key pressed while focus is inside the sandboxed
  // frame never reaches this page; the close button is always there.
  useEffect(() => {
    if (!expanded) return;
    const onKey = (e: globalThis.KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        closeExpanded();
      }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [expanded, closeExpanded]);

  const active = state !== null && isActive(state.phase);
  const hasText =
    state !== null &&
    (state.chunks.length > 0 || state.result !== undefined || state.error !== undefined);
  const tabbed = state !== null && offersTabs(run, code);
  const showCode = !tabbed || view === "code";
  const showOutput = state !== null && (!tabbed || view === "preview");
  const lines = lineCount(code);
  const collapsible = !tabbed && codeCollapsed(code, state, null);
  const collapsed = !tabbed && codeCollapsed(code, state, codeOpen);
  const canExpand = state !== null && (frame !== null || state.images > 0);

  const onTabKey = (e: KeyboardEvent<HTMLButtonElement>) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight" && e.key !== "Home" && e.key !== "End") {
      return;
    }
    e.preventDefault();
    const next: View =
      e.key === "Home" ? "code" : e.key === "End" ? "preview" : view === "code" ? "preview" : "code";
    setView(next);
    document.getElementById(next === "code" ? codeTab : previewTab)?.focus();
  };

  const runTitle = `${RUN_VERB[run]} in a sandbox in this browser (${
    run === "python" ? "Python via Pyodide" : run === "html" ? "no network" : "JavaScript"
  }), never on the server`;

  const runButton = (size: "sm" | "iconSm") =>
    active ? (
      <Button
        type="button"
        variant="default"
        size={size}
        onClick={onStop}
        title="Stop"
        aria-label="Stop"
      >
        <Square />
        {size === "sm" ? <span>Stop</span> : null}
      </Button>
    ) : (
      <Button
        type="button"
        variant="default"
        size={size}
        onClick={onRun}
        title={runTitle}
        aria-label={state ? `${RUN_VERB[run]} again` : RUN_VERB[run]}
      >
        {state ? <RotateCcw /> : run === "html" ? <Eye /> : <Play />}
        {size === "sm" ? <span>{state ? `${RUN_VERB[run]} again` : RUN_VERB[run]}</span> : null}
      </Button>
    );

  return (
    <div className="aui-code-run">
      <div className="aui-code-header flex items-center gap-2 bg-inset px-3 py-1.5">
        <span className="font-mono text-2xs tracking-wide text-faint uppercase">
          {language}
        </span>
        {tabbed ? (
          <div
            role="tablist"
            aria-label="Show"
            className="ml-1 flex items-center rounded-md border border-line bg-raised p-0.5"
          >
            {(["code", "preview"] as const).map((v) => (
              <button
                key={v}
                id={v === "code" ? codeTab : previewTab}
                type="button"
                role="tab"
                aria-selected={view === v}
                aria-controls={v === "code" ? codePanel : outputPanel}
                tabIndex={view === v ? 0 : -1}
                onClick={() => setView(v)}
                onKeyDown={onTabKey}
                className={cn(
                  "h-6 rounded px-2 text-xs font-medium transition-colors",
                  view === v ? "bg-inset text-fg" : "text-faint hover:text-fg",
                )}
              >
                {v === "code" ? "Code" : "Preview"}
              </button>
            ))}
          </div>
        ) : null}
        <span className="flex-1" />
        <CopyButton getText={() => code} label="Copy code" />
      </div>

      <div
        id={codePanel}
        hidden={!showCode}
        {...(tabbed ? { role: "tabpanel", "aria-labelledby": codeTab } : {})}
        className={cn("aui-code-body relative", collapsed && "max-h-48 overflow-hidden")}
      >
        <Pre>
          <HighlightedCode as={Code} language={language} code={code} />
        </Pre>
        {collapsed ? (
          <div className="aui-code-fade absolute inset-x-0 bottom-0 flex justify-center pt-10 pb-2">
            <Button
              type="button"
              variant="default"
              size="sm"
              onClick={() => setCodeOpen(true)}
              aria-expanded={false}
              aria-controls={codePanel}
            >
              <ChevronDown />
              <span>Show code ({lines} lines)</span>
            </Button>
          </div>
        ) : null}
      </div>

      <div className="aui-code-bar flex items-center gap-2 px-2 py-1.5">
        {runButton("sm")}
        {state ? <Status state={state} run={run} /> : null}
        <span className="flex-1" />
        {collapsible && !collapsed && showCode ? (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            onClick={() => setCodeOpen(false)}
            aria-expanded
            aria-controls={codePanel}
          >
            <ChevronUp />
            <span>Hide code</span>
          </Button>
        ) : null}
        {canExpand && showOutput ? (
          <Button
            ref={expandButton}
            type="button"
            variant="ghost"
            size="iconSm"
            onClick={() => setExpanded(true)}
            aria-label="Expand output"
            title="Expand output"
          >
            <Maximize2 />
          </Button>
        ) : null}
        {state && !active ? (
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

      {state ? (
        <div
          ref={output}
          id={outputPanel}
          hidden={!showOutput && !expanded}
          className="aui-code-output"
          data-expanded={expanded ? "" : undefined}
          {...(tabbed
            ? { role: "tabpanel", "aria-labelledby": previewTab }
            : { role: "region", "aria-label": "Output" })}
          {...(expanded
            ? { role: "dialog", "aria-modal": true, "aria-label": `${language} output` }
            : {})}
        >
          {expanded ? (
            <div className="flex items-center gap-2 border-b border-line bg-inset px-3 py-1.5">
              <span className="font-mono text-2xs tracking-wide text-faint uppercase">
                {language}
              </span>
              {runButton("iconSm")}
              <Status state={state} run={run} />
              <span className="flex-1" />
              <Button
                ref={closeButton}
                type="button"
                variant="ghost"
                size="sm"
                onClick={closeExpanded}
                aria-label="Close expanded output"
                title="Close (Esc)"
              >
                <X />
                <span>Close</span>
              </Button>
            </div>
          ) : null}
          {frame ? <FrameSlot frame={frame} /> : null}
          {hasText ? (
            <div
              className={cn(
                "aui-code-text overflow-auto px-3 py-2 font-mono text-code break-words whitespace-pre-wrap",
                expanded
                  ? frame
                    ? "max-h-[30vh] shrink-0 border-t border-line"
                    : "min-h-0 flex-1"
                  : state.images > 0
                    ? "max-h-[36rem]"
                    : "max-h-80",
                frame && !expanded && "border-t border-line",
              )}
            >
              {state.chunks.map((c, i) =>
                c.stream === "image" ? (
                  <img
                    key={i}
                    className={cn(
                      "my-1 block",
                      // Enlarged, a figure scales up to the panel, one
                      // screenful each; its PNG brings its own background.
                      expanded
                        ? "h-[calc(100vh-9rem)] w-full object-contain"
                        : "h-auto max-w-full bg-white",
                    )}
                    src={`data:image/png;base64,${c.data}`}
                    alt="Figure"
                  />
                ) : (
                  <span key={i} className={c.stream === "stderr" ? "text-err" : undefined}>
                    {c.text}
                  </span>
                ),
              )}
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
    </div>
  );
}
