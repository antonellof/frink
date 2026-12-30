// One open view of the experts: the stream, what it said so far, and who
// has to hear of it. It exists only while something is on the screen.
import { ApiError, openStream, routes } from "./api.ts";
import {
  apply,
  begin,
  ENDED,
  eventReader,
  refusal,
  startAnswer,
  type Activity,
  type ExpertsEvent,
} from "./experts.ts";

const RETRY_MS = 3000;
/** Words change at most this often: nobody reads ten a second. */
const WORDS_MS = 500;

export type FeedState = {
  activity: Activity | null;
  /** Said instead of "live". */
  note: string | null;
  /** Another number whenever the words are due again. */
  version: number;
  /** When that was. */
  at: number;
};

type Open = (path: string, signal: AbortSignal) => Promise<ReadableStream<Uint8Array>>;

export class ExpertsFeed {
  private state: FeedState = { activity: null, note: null, version: 0, at: 0 };
  private words = new Set<() => void>();
  private drawings = new Set<(whole: boolean) => void>();
  private wordsTimer: ReturnType<typeof setTimeout> | undefined;
  private rateTimer: ReturnType<typeof setTimeout> | undefined;
  private retry: ReturnType<typeof setTimeout> | undefined;
  private connection: AbortController | null = null;
  private readonly open: Open;

  constructor(open: Open = openStream) {
    this.open = open;
  }

  get = () => this.state;

  /** For React: called when the words are due. */
  subscribe = (listener: () => void) => {
    this.words.add(listener);
    return () => void this.words.delete(listener);
  };

  /** For the canvas: called at every event, `whole` when more than the
   * experts just used may look different. */
  onDraw(listener: (whole: boolean) => void) {
    this.drawings.add(listener);
    return () => void this.drawings.delete(listener);
  }

  connect() {
    if (this.connection) return;
    clearTimeout(this.retry);
    const connection = new AbortController();
    this.connection = connection;
    void this.follow(connection);
  }

  disconnect() {
    this.connection?.abort();
    this.connection = null;
    clearTimeout(this.retry);
    clearTimeout(this.wordsTimer);
    clearTimeout(this.rateTimer);
    this.wordsTimer = undefined;
  }

  answerBegins() {
    if (this.state.activity) startAnswer(this.state.activity);
    this.changed(true, true);
  }

  private changed(whole: boolean, now = false) {
    for (const draw of this.drawings) draw(whole);
    if (now) return this.say();
    this.wordsTimer ??= setTimeout(() => this.say(), WORDS_MS);
  }

  private say(note = this.state.note) {
    clearTimeout(this.wordsTimer);
    this.wordsTimer = undefined;
    this.state = { ...this.state, note, version: this.state.version + 1, at: performance.now() };
    for (const tell of this.words) tell();
  }

  private take(event: ExpertsEvent) {
    const now = performance.now();
    if (event.type === "view") {
      this.state = { ...this.state, activity: begin(event, now, this.state.activity) };
      this.say(null);
      this.changed(true);
    } else if (event.type === "change" && this.state.activity) {
      apply(this.state.activity, event, now);
      this.changed(!!event.held);
      if (!event.counters) return;
      // Once more when the reading has stopped, so its rate goes to zero.
      clearTimeout(this.rateTimer);
      this.rateTimer = setTimeout(() => this.say(), 2500);
    } else if (event.type === "end") {
      this.disconnect();
      this.say(ENDED[event.reason]);
      if (event.reason === "swapped") this.again();
    }
  }

  private async follow(connection: AbortController) {
    try {
      const body = await this.open(`${routes.adminExperts}?stream=true`, connection.signal);
      const reader = body.getReader();
      const decoder = new TextDecoder();
      const read = eventReader((event) => {
        if (!connection.signal.aborted) this.take(event);
      });
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        read(decoder.decode(value, { stream: true }));
      }
      if (connection.signal.aborted) return;
      this.say("The connection was lost. Trying again.");
    } catch (cause) {
      if (connection.signal.aborted) return;
      const refused = cause instanceof ApiError && cause.status !== 0;
      this.say(refused ? refusal(cause) : "The connection was lost. Trying again.");
      // It would say the same again, but for a place that gets free.
      if (refused && cause.status !== 429) return;
    }
    this.connection = null;
    this.again();
  }

  private again() {
    this.retry = setTimeout(() => this.connect(), RETRY_MS);
  }
}
