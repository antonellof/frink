import { useState } from "react";
import { useAuiState } from "@assistant-ui/react";
import { ChevronRight, Loader2, Wrench } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/field";
import { parseArgs, readSteps, type ToolCall, type ToolStep } from "@/lib/tools";
import { cn } from "@/lib/utils";
import { BUILT_IN, decide } from "@/screens/chat/tool-runs";

/** The tools an answer used before it was written, in order. */
export function ToolSteps() {
  const custom = useAuiState((s) => s.message.metadata.custom);
  const running = useAuiState((s) => s.message.status?.type === "running");
  const steps = readSteps(custom);
  if (!steps.length) return null;
  return (
    <div className="mb-3 space-y-2">
      {steps.map((step, i) => (
        <Step key={i} step={step} running={running} />
      ))}
    </div>
  );
}

function Step({ step, running }: { step: ToolStep; running: boolean }) {
  return (
    <>
      {step.thought.trim() ? (
        <details className="rounded-lg border border-line bg-inset px-2.5 py-1.5 text-xs text-muted">
          <summary className="cursor-pointer hover:text-fg">Thought</summary>
          <p className="mt-1.5 whitespace-pre-wrap break-words">{step.thought.trim()}</p>
        </details>
      ) : null}
      {step.text.trim() ? <p className="whitespace-pre-wrap break-words">{step.text.trim()}</p> : null}
      {step.calls.map((call) => (
        <Call key={call.id} call={call} running={running} />
      ))}
    </>
  );
}

/** What the call would do, as something to read before saying yes. */
function argsText(call: ToolCall): string {
  const args = parseArgs(call.args);
  if ("error" in args) return call.args;
  const code = BUILT_IN.find((t) => t.name === call.name)?.code;
  if (code && typeof args.value.code === "string") return args.value.code;
  return Object.keys(args.value).length ? JSON.stringify(args.value, null, 2) : "";
}

const Text = ({ children, bad }: { children: string; bad?: boolean }) => (
  <pre
    className={cn(
      "max-h-72 overflow-auto rounded-lg border border-line bg-sunken p-3 font-mono text-code whitespace-pre-wrap break-words",
      bad && "text-err",
    )}
  >
    {children}
  </pre>
);

function Call({ call, running }: { call: ToolCall; running: boolean }) {
  const [chosen, setChosen] = useState<boolean | null>(null);
  const tool = BUILT_IN.find((t) => t.name === call.name);
  // After a stop, or in a chat opened again, nobody is waiting any more.
  const asking = running && call.state === "waiting";
  const busy = running && call.state === "running";
  const open = chosen ?? asking;
  const text = argsText(call);
  return (
    <div className={cn("rounded-lg border bg-inset", asking ? "border-ink/60" : "border-line")}>
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setChosen(!open)}
        className="flex w-full items-center gap-2 px-2.5 py-1.5 text-left text-xs text-muted hover:text-fg"
      >
        <ChevronRight aria-hidden className={cn("size-3.5 shrink-0 transition-transform", open && "rotate-90")} />
        <Wrench className="size-3.5 shrink-0" aria-hidden />
        <span className="min-w-0 flex-1 truncate font-medium">{tool?.label ?? call.name}
          {call.from ? <span className="font-normal text-faint"> on {call.from}</span> : null}
        </span>
        {busy ? <Loader2 className="size-3.5 animate-spin" aria-label="Running" /> : null}
        {asking ? <Badge tone="strong">waits for you</Badge> : null}
        {call.state === "failed" ? <Badge tone="err">failed</Badge> : null}
        {call.state === "refused" ? <Badge>not allowed</Badge> : null}
        {!running && !call.result ? <Badge>not run</Badge> : null}
      </button>
      {open ? (
        <div className="space-y-2 border-t border-line p-2.5">
          {text ? <Text>{text}</Text> : <p className="text-xs text-faint">Called without arguments.</p>}
          {asking ? call.byHand ? <ByHand call={call} /> : <Ask call={call} /> : null}
          {call.result && call.state !== "refused" ? (
            <Text bad={call.state === "failed"}>{call.result}</Text>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

function Ask({ call }: { call: ToolCall }) {
  return (
    <div className="flex flex-wrap gap-2">
      <Button size="sm" variant="primary" onClick={() => decide(call.id, "once")}>
        Run once
      </Button>
      <Button
        size="sm"
        title="Run this tool from now on without asking. The Tools menu takes it back"
        onClick={() => {
          decide(call.id, "always");
        }}
      >
        Always run
      </Button>
      <Button size="sm" variant="ghost" onClick={() => decide(call.id, "refuse")}>
        Do not run
      </Button>
    </div>
  );
}

/** A tool of the reader's own: they are the one who runs it. */
function ByHand({ call }: { call: ToolCall }) {
  const [result, setResult] = useState("");
  return (
    <form
      className="space-y-2"
      onSubmit={(e) => {
        e.preventDefault();
        decide(call.id, { result });
      }}
    >
      <Textarea
        value={result}
        onChange={(e) => setResult(e.target.value)}
        rows={3}
        aria-label={`Result of ${call.name}`}
        placeholder="Type or paste what this tool returns"
        className="font-mono text-code"
      />
      <div className="flex gap-2">
        <Button size="sm" variant="primary" type="submit" disabled={!result.trim()}>
          Send the result
        </Button>
        <Button size="sm" variant="ghost" onClick={() => decide(call.id, "refuse")} type="button">
          Refuse
        </Button>
      </div>
    </form>
  );
}

