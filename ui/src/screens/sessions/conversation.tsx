import { memo, useMemo, useState } from "react";
import { TextMessagePartProvider } from "@assistant-ui/react";
import { ChevronRight, CircleStop, Loader2, Wrench } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Notice } from "@/components/ui/feedback";
import { askView, BY, callLine } from "@/lib/agent-ask";
import type { Item, ToolItem } from "@/lib/agent-transcript";
import { cn } from "@/lib/utils";
import { QuietMarkdown } from "@/screens/chat/markdown";
import { Output } from "@/screens/sessions/exact";
import { AskNotes, AskParts } from "@/screens/sessions/question-card";

/** Items drawn before the reader asks for the earlier ones. */
const MOST_ITEMS = 150;

export function Conversation({ items, isRunning }: { items: Item[]; isRunning: boolean }) {
  const [most, setMost] = useState(MOST_ITEMS);
  const from = Math.max(0, items.length - most);
  return (
    <div className="mx-auto w-full max-w-3xl space-y-4 px-4 py-4">
      {from ? (
        <Button size="sm" onClick={() => setMost(most + MOST_ITEMS)}>
          Show earlier ones ({from})
        </Button>
      ) : null}
      {items.slice(from).map((item, i, shown) => (
        <Entry key={item.key} item={item} isRunning={isRunning && i === shown.length - 1} isOver={!isRunning} />
      ))}
      {isRunning && items.at(-1)?.kind !== "text" ? (
        <p className="flex items-center gap-2 text-xs text-muted">
          <Loader2 className="size-3.5 animate-spin" aria-hidden />
          The agent is at work
        </p>
      ) : null}
    </div>
  );
}

const Entry = memo(function Entry({
  item,
  isRunning,
  isOver,
}: {
  item: Item;
  isRunning: boolean;
  isOver: boolean;
}) {
  switch (item.kind) {
    case "user":
      return (
        <p dir="auto" className="ml-auto w-fit max-w-[85%] rounded-2xl bg-inset px-4 py-2 text-base break-words whitespace-pre-wrap">
          {item.text}
        </p>
      );
    case "text":
      return (
        <TextMessagePartProvider text={item.text} isRunning={isRunning}>
          <QuietMarkdown />
        </TextMessagePartProvider>
      );
    case "thought":
      return (
        <details className="rounded-lg border border-line bg-inset px-2.5 py-1.5 text-xs text-muted">
          <summary className="cursor-pointer hover:text-fg">Thought</summary>
          <p dir="auto" className="mt-1.5 break-words whitespace-pre-wrap">
            {item.text.trim()}
          </p>
        </details>
      );
    case "notice":
      return (
        <Notice className="text-xs">
          <span className="break-words whitespace-pre-wrap">{item.text}</span>
        </Notice>
      );
    case "ended":
      return (
        <div className="space-y-2 rounded-lg border border-line px-3 py-2.5 text-sm">
          <p className="flex items-start gap-2 text-muted">
            <CircleStop className="mt-0.5 size-4 shrink-0" aria-hidden />
            <span className="min-w-0 break-words">
              {item.reason}
              {item.code === null ? null : ` Its exit code was ${item.code}.`}
            </span>
          </p>
          {item.stderr.trim() ? (
            <>
              <p className="text-xs text-muted">The last it wrote to its error output</p>
              <Output text={item.stderr} bad={false} />
            </>
          ) : null}
        </div>
      );
    case "tool":
      return <ToolEntry item={item} isOver={isOver} />;
  }
});

function ToolEntry({ item, isOver }: { item: ToolItem; isOver: boolean }) {
  const { ask, answer, output, failed } = item;
  const isOpen = !!ask && !answer;
  // The card has an open question whole. Here it would be there twice.
  const [chosen, setChosen] = useState<boolean | null>(null);
  const open = chosen ?? (!isOpen && !!ask);
  const view = useMemo(() => (ask ? askView(ask) : null), [ask]);
  const first = view?.parts[0];
  const line = first?.type === "text" ? first.text : callLine(item.input);
  return (
    <div className={cn("rounded-lg border bg-inset", isOpen ? "border-warn/50" : "border-line")}>
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setChosen(!open)}
        className="flex w-full items-center gap-2 px-2.5 py-1.5 text-left text-xs text-muted hover:text-fg"
      >
        <ChevronRight aria-hidden className={cn("size-3.5 shrink-0 transition-transform", open && "rotate-90")} />
        <Wrench className="size-3.5 shrink-0" aria-hidden />
        <span className="shrink-0 font-medium">{item.tool}</span>
        {open ? <span className="flex-1" /> : <span className="exact min-w-0 flex-1 truncate !whitespace-nowrap">{line}</span>}
        {isOpen ? (
          <Badge tone="warn">waits for you</Badge>
        ) : answer ? (
          <Badge>{answer.yes ? "you said yes" : (BY[answer.by] ?? `no: ${answer.by}`)}</Badge>
        ) : null}
        {failed && answer?.yes !== false ? <Badge tone="err">failed</Badge> : null}
        {output === null && !isOpen && !isOver && answer?.yes !== false ? (
          <Loader2 className="size-3.5 animate-spin" aria-label="Running" />
        ) : null}
      </button>
      {open ? (
        <div className="space-y-2 border-t border-line p-2.5">
          {view ? (
            <>
              {view.notes.length ? <AskNotes notes={view.notes} /> : null}
              <div tabIndex={0} role="group" aria-label="What it asked for" className="relative max-h-96 overflow-y-auto">
                <AskParts view={view} />
              </div>
            </>
          ) : <Output text={item.input} bad={false} />}
          {output === null ? null : (
            <>
              <p className="text-xs text-muted">{answer?.yes === false ? "What the agent was told" : "Output"}</p>
              <Output text={output} bad={failed && answer?.yes !== false} />
            </>
          )}
        </div>
      ) : null}
    </div>
  );
}
