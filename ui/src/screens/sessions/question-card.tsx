import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type RefObject } from "react";
import { Maximize2, Minimize2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { askView, type AgentAsk, type AskView } from "@/lib/agent-ask";
import { answerAsk, sayWhy } from "@/lib/agent-sessions";
import { fmtDuration } from "@/lib/format";
import { PressGuard } from "@/lib/press-guard";
import { useNow } from "@/lib/use-seconds";
import { cn } from "@/lib/utils";
import { Diff, ExactText } from "@/screens/sessions/exact";

/** What a question is about, with everything that would be done. */
export function AskParts({ view }: { view: AskView }) {
  return (
    <div className="space-y-2">
      {view.parts.map((part, i) => (
        <div key={i} className="space-y-1">
          <p className="text-xs text-muted">{part.label}</p>
          {part.type === "text" ? <ExactText>{part.text}</ExactText> : <Diff rows={part.rows} numbered={part.numbered} />}
        </div>
      ))}
      {view.notes.map((note, i) => (
        <p key={i} className="exact text-code text-warn">
          {note}
        </p>
      ))}
    </div>
  );
}

/** Takes only presses that were begun and ended on buttons that had stood
 * still for a while. The handlers go around the buttons. */
function useSettledPresses(row: RefObject<HTMLElement | null>) {
  const [guard] = useState(() => new PressGuard());
  const [settled, setSettled] = useState(false);
  /** Whether the press under way began in time. `null`: none that was seen. */
  const began = useRef<boolean | null>(null);

  const look = () => {
    const buttons = [...(row.current?.querySelectorAll("button") ?? [])];
    const place = buttons.map((button) => {
      const { left, top } = button.getBoundingClientRect();
      return `${Math.round(left)},${Math.round(top)}`;
    });
    return guard.settled(place.join() || null, performance.now());
  };
  const newest = useRef(look);
  useEffect(() => {
    newest.current = look;
  });
  useEffect(() => {
    const timer = setInterval(() => setSettled(newest.current()), 100);
    // A tab that comes to the front shows it for the first time.
    const seen = () => guard.restart();
    document.addEventListener("visibilitychange", seen);
    return () => {
      clearInterval(timer);
      document.removeEventListener("visibilitychange", seen);
    };
  }, [guard]);

  return {
    settled,
    handlers: {
      onPointerDownCapture: () => {
        began.current = look();
      },
      // Nor does such a press move the keyboard from No to Yes.
      onMouseDownCapture: (e: React.MouseEvent) => {
        if (!look()) e.preventDefault();
      },
      onKeyDownCapture: (e: React.KeyboardEvent) => {
        // A key that is held down was pressed for something else.
        if (e.repeat && (e.key === "Enter" || e.key === " ")) e.preventDefault();
        else began.current = look();
      },
      onClickCapture: (e: React.MouseEvent) => {
        if (!look() || began.current === false) {
          e.preventDefault();
          e.stopPropagation();
        }
        began.current = null;
      },
    },
  };
}

/** Whether the keyboard may be taken from where it is: not out of a text
 * that is being written, and not out of a window over the page. */
function mayTakeFocus(): boolean {
  const at = document.activeElement;
  if (at?.closest("[role=dialog]")) return false;
  if (at instanceof HTMLTextAreaElement || at instanceof HTMLInputElement) return !at.value;
  return true;
}

/** The oldest open question, over the message box, where text that arrives
 * does not move it. */
export function QuestionCard({
  session,
  ask,
  askedAt,
  more,
  answerWithin,
  pageWithin,
  isLost,
}: {
  session: string;
  ask: AgentAsk;
  askedAt: number;
  /** Questions that wait behind this one. */
  more: number;
  answerWithin: number;
  pageWithin: number;
  /** The server cannot see that this page is open. */
  isLost: boolean;
}) {
  const view = useMemo(() => askView(ask), [ask]);
  const title = useId();
  const row = useRef<HTMLDivElement>(null);
  const no = useRef<HTMLButtonElement>(null);
  const { settled, handlers } = useSettledPresses(row);
  const [sent, setSent] = useState<boolean | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tall, setTall] = useState(false);
  const left = askedAt + answerWithin - useNow();
  const isOver = left <= 0;

  useLayoutEffect(() => {
    if (mayTakeFocus()) no.current?.focus({ preventScroll: true });
  }, []);

  const answer = async (yes: boolean) => {
    if (sent !== null || isOver) return;
    setSent(yes);
    setError(null);
    try {
      // The card goes when the session says that it was answered.
      await answerAsk(session, ask.id, yes);
    } catch (cause) {
      setSent(null);
      setError(sayWhy(cause));
    }
  };
  const shut = sent !== null || isOver;
  return (
    <section aria-labelledby={title} className="rounded-2xl border border-warn/50 bg-raised shadow-pop">
      <header className="flex items-center gap-2 px-4 pt-3 pb-2">
        <h2 id={title} className="min-w-0 flex-1 text-sm font-semibold break-words">
          {view.question}
        </h2>
        {more ? <span className="text-xs text-muted">{more} more after this</span> : null}
        <Button
          variant="ghost"
          size="iconSm"
          aria-label={tall ? "Make the question smaller" : "Make the question larger"}
          onClick={() => setTall(!tall)}
        >
          {tall ? <Minimize2 /> : <Maximize2 />}
        </Button>
      </header>
      <Whole className={tall ? "max-h-[65dvh]" : "max-h-[32dvh]"}>
        <AskParts view={view} />
      </Whole>
      <footer className="space-y-2 px-4 pt-2 pb-3">
        {error ? (
          <p role="alert" className="text-xs break-words text-err">
            {error}
          </p>
        ) : null}
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
          <div
            ref={row}
            {...handlers}
            className={cn("flex gap-4 transition-opacity", !settled && !shut && "opacity-50")}
          >
            {/* `aria-disabled`: a button that is `disabled` would drop the focus. */}
            <Button ref={no} aria-disabled={shut} className="min-w-20 focus:outline-2 focus:outline-offset-2 focus:outline-ink aria-disabled:opacity-45" onClick={() => void answer(false)}>
              No
            </Button>
            {view.yes ? (
              <Button aria-disabled={shut} className="aria-disabled:opacity-45" onClick={() => void answer(true)}>
                {view.yes}
              </Button>
            ) : null}
          </div>
          <p className="min-w-0 flex-1 basis-52 text-xs text-muted tabular-nums">
            {sent !== null
              ? `You said ${sent ? "yes" : "no"}.`
              : isOver
                ? "The time for an answer is over, so it is no."
                : isLost
                  ? `Without the connection it is no after ${fmtDuration(pageWithin / 1000)}.`
                  : `Without an answer it is no in ${fmtDuration(left / 1000)}, or ${fmtDuration(pageWithin / 1000)} after you leave this page.`}
          </p>
        </div>
      </footer>
    </section>
  );
}

/** A box that scrolls, and says so while there is more below. */
function Whole({ className, children }: { className: string; children: React.ReactNode }) {
  const box = useRef<HTMLDivElement>(null);
  const [below, setBelow] = useState(0);
  useEffect(() => {
    const at = box.current;
    if (!at) return;
    const look = () => setBelow(Math.max(0, Math.round(at.scrollHeight - at.clientHeight - at.scrollTop)));
    const sizes = new ResizeObserver(look);
    sizes.observe(at);
    for (const child of at.children) sizes.observe(child);
    at.addEventListener("scroll", look, { passive: true });
    return () => {
      sizes.disconnect();
      at.removeEventListener("scroll", look);
    };
  }, []);
  return (
    <>
      <div ref={box} tabIndex={0} role="group" aria-label="What it asks for" className={cn("relative overflow-y-auto px-4", className)}>
        {children}
      </div>
      {/* Always there, so that reading to the end does not move the buttons. */}
      <p className={cn("border-t px-4 pt-1.5 text-xs", below > 4 ? "border-line font-medium text-warn" : "border-transparent text-faint")}>
        {below > 4 ? (
          <>
            There is more below.{" "}
            <button
              type="button"
              className="link"
              onClick={() => box.current?.scrollBy({ top: box.current.clientHeight * 0.9, behavior: "smooth" })}
            >
              Scroll on
            </button>
          </>
        ) : (
          "Nothing more below."
        )}
      </p>
    </>
  );
}
