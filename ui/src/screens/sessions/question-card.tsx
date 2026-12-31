import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type RefObject } from "react";
import { Maximize2, Minimize2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { askView, type AgentAsk, type AskView } from "@/lib/agent-ask";
import { answerAsk, sayWhy } from "@/lib/agent-sessions";
import { fmtDuration } from "@/lib/format";
import { PressGuard } from "@/lib/press-guard";
import { edgeIn, readOn, UNREAD, type Reading } from "@/lib/read-to-end";
import { useNow } from "@/lib/use-seconds";
import { cn } from "@/lib/utils";
import { Diff, ExactText } from "@/screens/sessions/exact";

/** What the reader should know first. Over the parts and never in their box,
 * where it could be out of sight. */
export function AskNotes({ notes }: Pick<AskView, "notes">) {
  return (
    <div className="space-y-2">
      {notes.map((note, i) => (
        <p key={i} className="exact text-code text-warn [word-break:normal]! [overflow-wrap:anywhere]!">
          {note}
        </p>
      ))}
    </div>
  );
}

/** What a question is about, with everything that would be done. */
export function AskParts({ view }: { view: Pick<AskView, "parts"> }) {
  return (
    <div className="space-y-2">
      {view.parts.map((part, i) => (
        <div key={i} className="space-y-1">
          <p className="text-xs text-muted">{part.label}</p>
          {part.type === "text" ? <ExactText>{part.text}</ExactText> : <Diff rows={part.rows} numbered={part.numbered} />}
        </div>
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

  /** `made`: when the press was, on the clock of `performance.now()`. */
  const look = (made?: number) => {
    const buttons = [...(row.current?.querySelectorAll("button") ?? [])];
    const place = buttons.map((button) => {
      const { left, top } = button.getBoundingClientRect();
      return `${Math.round(left)},${Math.round(top)}`;
    });
    return guard.settled(place.join() || null, performance.now(), made);
  };
  const newest = useRef(look);
  useEffect(() => {
    newest.current = look;
  });
  useEffect(() => {
    const timer = setInterval(() => setSettled(newest.current()), 100);
    // A tab or a window that comes to the front shows it for the first
    // time, and the click that brings it there is not an answer.
    const seen = () => guard.restart();
    document.addEventListener("visibilitychange", seen);
    window.addEventListener("focus", seen);
    return () => {
      clearInterval(timer);
      document.removeEventListener("visibilitychange", seen);
      window.removeEventListener("focus", seen);
    };
  }, [guard]);

  return {
    settled,
    handlers: {
      onPointerDownCapture: (e: React.PointerEvent) => {
        began.current = look(e.nativeEvent.timeStamp);
      },
      // Nor does such a press move the keyboard from No to Yes.
      onMouseDownCapture: (e: React.MouseEvent) => {
        if (!look(e.nativeEvent.timeStamp)) e.preventDefault();
      },
      onKeyDownCapture: (e: React.KeyboardEvent) => {
        // A key that is held down was pressed for something else.
        if (e.repeat && (e.key === "Enter" || e.key === " ")) e.preventDefault();
        else began.current = look(e.nativeEvent.timeStamp);
      },
      onClickCapture: (e: React.MouseEvent) => {
        if (!look(e.nativeEvent.timeStamp) || began.current === false) {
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
  if (at?.closest("[role=dialog], [role=alertdialog]")) return false;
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
  const card = useRef<HTMLElement>(null);
  const foot = useRef<HTMLElement>(null);
  const [notesBox, notesRead] = useReading(card, foot);
  const [partsBox, partsRead] = useReading(card, foot);
  const isRead = partsRead.done && (notesRead.done || !view.notes.length);
  const hints = useId();

  useLayoutEffect(() => {
    if (mayTakeFocus()) no.current?.focus({ preventScroll: true });
  }, []);

  const answer = async (yes: boolean) => {
    if (sent !== null || isOver || (yes && !isRead)) return;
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
    // It takes the room there is, from the parts first. In a low window
    // (`low:`) nothing in it scrolls by itself, and all of it does, under the
    // buttons, which are always in sight.
    <section
      ref={card}
      aria-labelledby={title}
      className="relative flex min-h-0 flex-col overflow-y-auto rounded-2xl border border-warn/50 bg-raised shadow-pop *:shrink-0"
    >
      <header className="flex items-center gap-2 px-4 pt-3 pb-2">
        <h2 id={title} className="min-w-0 flex-1 text-sm font-semibold break-words">
          {view.question}
        </h2>
        {more ? <span className="text-xs text-muted">{more} more after this</span> : null}
        <Button
          variant="ghost"
          size="iconSm"
          className="low:hidden"
          aria-label={tall ? "Make the question smaller" : "Make the question larger"}
          onClick={() => setTall(!tall)}
        >
          {tall ? <Minimize2 /> : <Maximize2 />}
        </Button>
      </header>
      {view.notes.length ? (
        <>
          <Whole box={notesBox} label="What to know first" className="max-h-[16dvh] pb-1">
            <AskNotes notes={view.notes} />
          </Whole>
          {notesRead.below ? (
            <p id={`${hints}-notes`} className={cn(MORE, "border-line low:hidden")}>
              <More reading={notesRead} onScroll={() => scrollOn(notesBox, card)} />
            </p>
          ) : null}
        </>
      ) : null}
      <Whole
        box={partsBox}
        label="What it asks for"
        className={cn("min-h-16 shrink!", tall ? "max-h-[55dvh]" : "max-h-[32dvh]")}
      >
        <AskParts view={view} />
      </Whole>
      <footer ref={foot} className="sticky bottom-0 bg-raised">
        {/* Always there, so that reading to the end does not move the buttons. */}
        <p id={`${hints}-parts`} className={cn(MORE, partsRead.below ? "border-line" : "border-transparent")}>
          {partsRead.below ? (
            <More reading={partsRead} onScroll={() => scrollOn(partsBox, card)} />
          ) : isRead ? (
            <span className="font-normal text-faint">Nothing more below.</span>
          ) : (
            "You can say yes once you have seen the end of the notes above."
          )}
        </p>
        <div className="space-y-2 px-4 pt-2 pb-3">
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
                <Button
                  aria-disabled={shut || !isRead}
                  aria-describedby={isRead ? undefined : `${hints}-notes ${hints}-parts`}
                  className="aria-disabled:opacity-45"
                  onClick={() => void answer(true)}
                >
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
        </div>
      </footer>
    </section>
  );
}

/** How far the reader is in a box of the card, whose foot covers its end. */
function useReading(
  card: RefObject<HTMLElement | null>,
  foot: RefObject<HTMLElement | null>,
): [RefObject<HTMLDivElement | null>, Reading] {
  const box = useRef<HTMLDivElement>(null);
  const [reading, setReading] = useState(UNREAD);
  useEffect(() => {
    const at = box.current;
    const holder = card.current;
    if (!at || !holder) return;
    const look = () => {
      const { top, bottom } = holder.getBoundingClientRect();
      const to = foot.current?.getBoundingClientRect().top ?? bottom;
      const edge = edgeIn(at.getBoundingClientRect().bottom, top, to);
      setReading((was) => readOn(was, at, edge));
    };
    const sizes = new ResizeObserver(look);
    for (const one of [holder, ...holder.children, ...at.children]) sizes.observe(one);
    // The card's own scrolling, and on its way down that of the box.
    holder.addEventListener("scroll", look, { passive: true, capture: true });
    return () => {
      sizes.disconnect();
      holder.removeEventListener("scroll", look, { capture: true });
    };
  }, [card, foot]);
  return [box, reading];
}

function scrollOn(box: RefObject<HTMLElement | null>, card: RefObject<HTMLElement | null>) {
  const at = box.current;
  if (!at || !card.current) return;
  // The keyboard scrolls on from there, and is not lost with the button.
  at.focus({ preventScroll: true });
  const scrolls = at.scrollHeight - at.clientHeight - at.scrollTop > 1 ? at : card.current;
  scrolls.scrollBy({ top: scrolls.clientHeight * (scrolls === at ? 0.9 : 0.5), behavior: "smooth" });
}

const MORE = "border-t px-4 pt-1.5 text-xs font-medium text-warn";

function More({ reading, onScroll }: { reading: Reading; onScroll: () => void }) {
  return (
    <>
      There is more below.{reading.done ? "" : " You can say yes once you have seen the end."}{" "}
      <button type="button" className="link" onClick={onScroll}>
        Scroll on
      </button>
    </>
  );
}

function Whole({
  box,
  label,
  className,
  children,
}: {
  box: RefObject<HTMLDivElement | null>;
  label: string;
  className: string;
  children: React.ReactNode;
}) {
  return (
    <div
      ref={box}
      tabIndex={0}
      role="group"
      aria-label={label}
      className={cn("relative overflow-y-auto px-4 low:max-h-none! low:shrink-0! low:overflow-visible!", className)}
    >
      {children}
    </div>
  );
}
