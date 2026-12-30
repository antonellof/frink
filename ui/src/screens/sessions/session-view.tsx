import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { ArrowDown, ArrowLeft, Square } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Notice, Skeleton } from "@/components/ui/feedback";
import { agentsOffer, sayWhy, saySession, stopSession } from "@/lib/agent-sessions";
import { heldTo, openAsks } from "@/lib/agent-transcript";
import { useFollowing, useSessionFeed } from "@/lib/use-agents";
import { cn } from "@/lib/utils";
import { Conversation } from "@/screens/sessions/conversation";
import { MessageBox } from "@/screens/sessions/message-box";
import { QuestionCard } from "@/screens/sessions/question-card";
import type { Offered } from "@/screens/sessions/session-list";
import { StateBadge } from "@/screens/sessions/state-badge";

export function SessionView({ id, offer }: { id: string; offer: Offered }) {
  const { view, askedAt } = offer;
  const [feed, { transcript: said, line, trouble, heardAt }] = useSessionFeed(id);
  const about = view.sessions.find((session) => session.id === id);
  const agent = view.agents.find((one) => one.id === about?.agent)?.name ?? about?.agent ?? "The agent";
  const transcript = heldTo(said, heardAt, about ? { state: about.state, askedAt } : null);
  const state = transcript.state ?? about?.state ?? "starting";
  const atWork = state === "starting" || state === "working" || state === "waiting";
  useFollowing(feed, id, atWork);

  const asks = openAsks(transcript);
  const [ask] = asks;
  const waits = !!ask;
  useEffect(() => {
    document.title = `${waits ? "(?) Waits for you" : (about?.title ?? "Coding agent")} - Frink Studio`;
    return () => {
      document.title = "Frink Studio";
    };
  }, [waits, about?.title]);

  // The keyboard does not go with the last card.
  const foot = useRef<HTMLDivElement>(null);
  const waited = useRef(false);
  useEffect(() => {
    if (!waits && waited.current && document.activeElement === document.body)
      foot.current?.querySelector("textarea")?.focus({ preventScroll: true });
    waited.current = waits;
  }, [waits]);

  // The end stays in sight, unless the reader has scrolled up.
  const box = useRef<HTMLDivElement>(null);
  const [atEnd, setAtEnd] = useState(true);
  const toEnd = () => box.current?.scrollTo({ top: box.current.scrollHeight });
  useLayoutEffect(() => {
    const at = box.current;
    if (!at || !atEnd) return;
    const inner = at.firstElementChild;
    const follow = new ResizeObserver(() => at.scrollTo({ top: at.scrollHeight }));
    follow.observe(at);
    if (inner) follow.observe(inner);
    return () => follow.disconnect();
  }, [atEnd, line]);

  const refused = line === "refused";
  const begun = transcript.items.length > 0;
  return (
    <div className="flex h-full flex-col">
      <header className="flex shrink-0 items-center gap-2 border-b border-line px-3 py-2">
        <Button asChild variant="ghost" size="icon">
          <Link to="/ui/sessions" aria-label="All sessions">
            <ArrowLeft />
          </Link>
        </Button>
        <div className="min-w-0 flex-1">
          <h1 className="truncate text-sm font-semibold">
            <bdi>{about?.title ?? "Session"}</bdi>
          </h1>
          <p className="flex items-center gap-2 text-xs text-muted">
            <StateBadge state={state} />
            <span className="shrink-0">{agent}</span>
            <span className="exact truncate !whitespace-nowrap" title={about?.folder}>
              {about?.folder}
            </span>
          </p>
        </div>
        {state === "ended" || refused ? null : <StopButton key={atWork ? "turn" : "program"} id={id} atWork={atWork} />}
      </header>

      <div className="relative min-h-0 flex-1 overflow-hidden">
        <div
          ref={box}
          onScroll={(e) => {
            const { scrollHeight, clientHeight, scrollTop } = e.currentTarget;
            setAtEnd(scrollHeight - clientHeight - scrollTop < 40);
          }}
          className="relative h-full overflow-y-auto"
        >
          {begun ? (
            <Conversation items={transcript.items} isRunning={state === "starting" || state === "working"} />
          ) : refused ? null : (
            <Skeleton className="mx-auto mt-4 h-40 max-w-3xl" />
          )}
        </div>
        {atEnd ? null : (
          <Button
            size="iconSm"
            aria-label="To the end"
            className="absolute bottom-1 left-1/2 -translate-x-1/2 rounded-full shadow-pop"
            onClick={toEnd}
          >
            <ArrowDown />
          </Button>
        )}
      </div>

      <div ref={foot} className="relative mx-auto flex min-h-0 w-full max-w-3xl flex-col gap-2 px-3 pt-2 pb-3">
        <p role="status" className="sr-only">
          {waits ? "The agent asks a question and waits for your answer." : ""}
        </p>
        {refused ? <Notice tone="err">{trouble}</Notice> : null}
        {line === "lost" ? (
          <Notice tone="warn">The connection to the server was lost. Trying again. {trouble}</Notice>
        ) : null}
        {ask?.ask && !refused ? (
          <QuestionCard
            key={ask.ask.id}
            session={id}
            ask={ask.ask}
            askedAt={ask.askedAt}
            more={asks.length - 1}
            answerWithin={view.answer_within_ms}
            pageWithin={view.page_within_ms}
            isLost={line === "lost"}
          />
        ) : null}
        {refused ? null : (
          // In a low window the question gets its room: nothing can be sent now.
          <div className={cn("shrink-0", waits && "[@media(max-height:480px)]:not-focus-within:hidden")}>
            <MessageBox
              label="Message to the agent"
              placeholder={
                waits
                  ? "It waits for your answer above"
                  : atWork
                    ? "The agent is at work"
                    : state === "ended"
                      ? "Write to go on: the agent starts again"
                      : "Write to the agent"
              }
              send="Send"
              blocked={atWork ? "A message can be sent when the agent has finished its turn" : null}
              onSend={async (text) => {
                await saySession(id, text);
                // Another page may have ended the line of this one meanwhile.
                feed.connect();
                void agentsOffer.look();
                toEnd();
              }}
            />
          </div>
        )}
      </div>
    </div>
  );
}

/** The first press ends the turn. The second, or one between turns, ends
 * the program, which a message starts again. */
function StopButton({ id, atWork }: { id: string; atWork: boolean }) {
  const [pressed, setPressed] = useState<"no" | "sending" | "yes">("no");
  const [error, setError] = useState<string | null>(null);
  const endsProgram = !atWork || pressed === "yes";
  const stop = async () => {
    setPressed("sending");
    setError(null);
    // So long that a double press is one.
    const pause = new Promise((resolve) => setTimeout(resolve, 600));
    try {
      await stopSession(id);
      await pause;
      setPressed("yes");
    } catch (cause) {
      setPressed("no");
      setError(sayWhy(cause));
    }
    void agentsOffer.look();
  };
  const what = endsProgram ? "End the program" : "Stop";
  return (
    <span className="relative">
      <Button
        size="sm"
        disabled={pressed === "sending"}
        title={
          endsProgram
            ? "Ends the agent's program. A message starts it again, in the same conversation"
            : "Ends this turn, with open questions answered no. A second press ends the program"
        }
        onClick={() => void stop()}
      >
        <Square className="fill-current" />
        {what}
      </Button>
      {error ? (
        <span role="alert" className="absolute top-full right-0 z-10 mt-1 w-56 rounded-md border border-err/35 bg-err-soft px-2 py-1 text-xs text-err">
          {error}
        </span>
      ) : null}
    </span>
  );
}
