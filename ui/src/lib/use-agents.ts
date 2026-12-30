import { useEffect, useState, useSyncExternalStore } from "react";
import { agentsOffer, type AgentsOffer } from "@/lib/agent-sessions";
import { SessionFeed, type SessionFeedState } from "@/lib/session-feed";

const LOOK_MS = 4000;

/** Whether the server runs coding agents. Asked when it answers again after
 * it did not, since it may have been started with other options. */
export function useAgentsOffer(serverAnswers: boolean): AgentsOffer {
  useEffect(() => {
    void agentsOffer.look();
  }, [serverAnswers]);
  return useSyncExternalStore(agentsOffer.subscribe, agentsOffer.get);
}

/** The same, kept up to date while the page can be seen. */
export function useAgentsWatched(): AgentsOffer {
  useEffect(() => {
    const look = () => {
      if (document.visibilityState === "visible") void agentsOffer.look();
    };
    look();
    const timer = setInterval(look, LOOK_MS);
    document.addEventListener("visibilitychange", look);
    return () => {
      clearInterval(timer);
      document.removeEventListener("visibilitychange", look);
    };
  }, []);
  return useSyncExternalStore(agentsOffer.subscribe, agentsOffer.get);
}

/** One feed for as long as the session is on the screen. */
export function useSessionFeed(id: string): [SessionFeed, SessionFeedState] {
  const [feed] = useState(() => new SessionFeed(id));
  return [feed, useSyncExternalStore(feed.subscribe, feed.get)];
}

/**
 * Keeps the feed connected while the page can be seen, and out of sight while
 * the agent is at work: a question that no page hears of is soon a no.
 *
 * A browser gives a server six connections, for all tabs together, and an
 * open stream holds one. So of the tabs out of sight one follows a session,
 * and none follows one that waits for a message.
 */
export function useFollowing(feed: SessionFeed, id: string, atWork: boolean) {
  useEffect(() => {
    let turn = new AbortController();
    const follow = () => {
      turn.abort();
      turn = new AbortController();
      const { signal } = turn;
      if (document.visibilityState === "visible") return feed.connect();
      if (!atWork) return feed.disconnect();
      if (!navigator.locks) return;
      const name = `frink.session.${id}`;
      /** Holds the lock until the next change. */
      const hold = () =>
        new Promise<void>((done) => {
          if (signal.aborted) return done();
          feed.connect();
          signal.addEventListener("abort", () => done());
        });
      void navigator.locks
        .request(name, { ifAvailable: true }, (lock) => {
          if (lock) return hold();
          if (!signal.aborted) feed.disconnect();
          void navigator.locks.request(name, { signal }, hold).catch(() => {
            /* the tab is seen again, or the turn is over */
          });
        })
        .catch(() => {
          /* without locks it stays as it is, connected */
        });
    };
    // The browser keeps a page that was left for the way back, and its stream
    // with it: to the server someone would still be there.
    const leave = () => {
      turn.abort();
      feed.disconnect();
    };
    follow();
    document.addEventListener("visibilitychange", follow);
    window.addEventListener("pagehide", leave);
    window.addEventListener("pageshow", follow);
    return () => {
      turn.abort();
      document.removeEventListener("visibilitychange", follow);
      window.removeEventListener("pagehide", leave);
      window.removeEventListener("pageshow", follow);
    };
  }, [feed, id, atWork]);
  useEffect(() => () => feed.disconnect(), [feed]);
}
