// One session that is followed: its stream, and what it said so far.
import { ApiError, routes } from "./api.ts";
import { kindOf, openEvents, sayWhy } from "./agent-sessions.ts";
import { EMPTY, fold, type AgentEvent, type Transcript } from "./agent-transcript.ts";
import { readEvents, type Open } from "./event-line.ts";

const RETRY_MS = 1500;
/** Events are drawn together that come within so long. */
const DRAW_MS = 50;

export type SessionFeedState = {
  transcript: Transcript;
  /** `refused`: the server will not have it, and says why in `trouble`. */
  line: "connecting" | "live" | "lost" | "refused";
  trouble: string | null;
  /** When the last event came, by this computer's clock. */
  heardAt: number;
};

export class SessionFeed {
  private state: SessionFeedState = { transcript: EMPTY, line: "connecting", trouble: null, heardAt: 0 };
  private listeners = new Set<() => void>();
  private connection: AbortController | null = null;
  private retry: ReturnType<typeof setTimeout> | undefined;
  private drawing: ReturnType<typeof setTimeout> | undefined;
  private waiting: AgentEvent[] = [];
  /** The number of the last event there is. */
  private last = 0;
  private heardAt = 0;
  private readonly id: string;
  private readonly open: Open;

  constructor(id: string, open: Open = openEvents) {
    this.id = id;
    this.open = open;
  }

  get = () => this.state;

  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => void this.listeners.delete(listener);
  };

  connect() {
    if (this.connection) return;
    clearTimeout(this.retry);
    this.connection = new AbortController();
    void this.follow(this.connection);
  }

  disconnect() {
    this.connection?.abort();
    this.connection = null;
    clearTimeout(this.retry);
  }

  private say(change: Partial<SessionFeedState>) {
    this.state = { ...this.state, ...change };
    for (const tell of this.listeners) tell();
  }

  private draw() {
    clearTimeout(this.drawing);
    this.drawing = undefined;
    if (!this.waiting.length) return;
    const transcript = fold(this.state.transcript, this.waiting);
    this.waiting = [];
    this.say({ transcript, heardAt: this.heardAt });
  }

  private take(event: AgentEvent) {
    // A line that was opened again may repeat what came over the first.
    if (event.n <= this.last) return;
    if (event.n !== this.last + 1) throw new Error("part of the session's history did not arrive");
    this.last = event.n;
    this.heardAt = Date.now();
    this.waiting.push(event);
    this.drawing ??= setTimeout(() => this.draw(), DRAW_MS);
  }

  private async follow(connection: AbortController) {
    const { signal } = connection;
    let refused: string | null = null;
    let trouble: string | null = null;
    try {
      const path = `${routes.adminAgent(this.id, "events")}?after=${this.last}`;
      await readEvents<AgentEvent>(this.open, path, signal, (event) => this.take(event), () => {
        if (!signal.aborted && this.state.line !== "live") this.say({ line: "live", trouble: null });
      });
    } catch (cause) {
      trouble = sayWhy(cause);
      // It would say the same again, but for a place that gets free.
      const isRefusal = cause instanceof ApiError && cause.status >= 400 && cause.status < 500;
      if (isRefusal && cause.status !== 429) refused = trouble;
      if (kindOf(cause) === "agents_no_session") refused = "This session was deleted.";
    }
    if (signal.aborted) return;
    this.connection = null;
    this.draw();
    if (refused) return this.say({ line: "refused", trouble: refused });
    this.say({ line: "lost", trouble });
    this.retry = setTimeout(() => this.connect(), RETRY_MS);
  }
}
