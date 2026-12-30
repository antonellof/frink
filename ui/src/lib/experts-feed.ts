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
/** While the server is away or holds no model. Asking wakes no model. */
const AWAY_MS = 10_000;
/** The server says something every 15 s. A proxy can keep a line open whose
 * other end is gone, so a longer silence is a lost connection. */
const SILENCE_MS = 40_000;
/** By then it should have spoken: no time to wait when an answer begins. */
const OVERDUE_MS = 17_000;
/** Words change at most this often: nobody reads ten a second. */
const WORDS_MS = 500;

const LOST = "The connection was lost. Trying again.";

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
  private silence: ReturnType<typeof setTimeout> | undefined;
  private heardAt = 0;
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
    clearTimeout(this.silence);
    clearTimeout(this.wordsTimer);
    clearTimeout(this.rateTimer);
    this.wordsTimer = undefined;
  }

  answerBegins() {
    if (this.connection && Date.now() - this.heardAt > OVERDUE_MS) this.disconnect();
    // Whatever it waited for: there is a model now, or soon.
    this.connect();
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
      this.again(event.reason === "swapped" ? RETRY_MS : AWAY_MS);
    }
  }

  private heard() {
    this.heardAt = Date.now();
    clearTimeout(this.silence);
    this.silence = setTimeout(() => {
      this.disconnect();
      this.say(LOST);
      this.connect();
    }, SILENCE_MS);
  }

  private async follow(connection: AbortController) {
    let wait = RETRY_MS;
    try {
      const body = await this.open(`${routes.adminExperts}?stream=true`, connection.signal);
      const reader = body.getReader();
      const decoder = new TextDecoder();
      const read = eventReader((event) => {
        if (!connection.signal.aborted) this.take(event);
      });
      for (;;) {
        this.heard();
        const { value, done } = await reader.read();
        if (done || connection.signal.aborted) break;
        read(decoder.decode(value, { stream: true }));
      }
      if (connection.signal.aborted) return;
      this.say(LOST);
    } catch (cause) {
      if (connection.signal.aborted) return;
      const refused = cause instanceof ApiError && cause.status !== 0;
      this.say(refused ? refusal(cause) : LOST);
      if (refused && cause.status >= 500) wait = AWAY_MS;
      // It would say the same again, but for a place that gets free.
      else if (refused && cause.status !== 429) return;
    }
    this.connection = null;
    clearTimeout(this.silence);
    this.again(wait);
  }

  private again(wait: number) {
    this.retry = setTimeout(() => this.connect(), wait);
  }
}
