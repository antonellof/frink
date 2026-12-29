// Answers that go on while the reader is in another chat.
//
// An answer is a stream that one thread shows. When the reader leaves, the
// thread stops following it and the answer is kept here under its chat:
// it is either picked up again when they come back, or saved when it ends.

/** One answer, which can be followed, left, and followed again. Each update
 * carries the whole answer, so a follower only needs the latest. */
export class SharedRun<U extends object> {
  latest: U | null = null;
  /** Nobody is looking: what is said about the connection has no reader. */
  watched = false;
  /** Fulfilled when it ends, however it ends. */
  readonly ended: Promise<void>;
  error: unknown = null;
  private done = false;
  private changed = 0;
  private wake: (() => void)[] = [];
  private readonly abort = new AbortController();

  constructor(start: (signal: AbortSignal, run: SharedRun<U>) => AsyncIterable<U>) {
    this.ended = this.read(start);
  }

  private async read(start: (signal: AbortSignal, run: SharedRun<U>) => AsyncIterable<U>) {
    try {
      // After the constructor, so that `start` is given a whole object.
      await null;
      for await (const update of start(this.abort.signal, this)) {
        this.latest = { ...this.latest, ...update };
        this.tell();
      }
    } catch (cause) {
      this.error = cause;
    }
    this.done = true;
    this.tell();
  }

  private tell() {
    this.changed++;
    for (const wake of this.wake.splice(0)) wake();
  }

  stop() {
    this.abort.abort();
  }

  get stopped(): boolean {
    return this.abort.signal.aborted;
  }

  /** Everything so far and what comes, until `signal`. */
  async *follow(signal: AbortSignal): AsyncGenerator<U, void> {
    this.watched = true;
    let seen = this.latest ? -1 : 0;
    try {
      while (!signal.aborted) {
        if (seen !== this.changed && this.latest) {
          seen = this.changed;
          yield this.latest;
        } else if (this.done) {
          if (this.error) throw this.error;
          return;
        } else {
          await new Promise<void>((resolve) => {
            this.wake.push(resolve);
            signal.addEventListener("abort", () => resolve(), { once: true });
          });
        }
      }
    } finally {
      this.watched = false;
    }
  }
}

export type LeftRun<U extends object> = { run: SharedRun<U>; parentId: string };

/** The answers left behind, one a chat. */
export class Background<U extends object> {
  private readonly left = new Map<string, LeftRun<U> & { saving?: Promise<void> }>();
  private readonly listeners = new Set<() => void>();
  private ids: ReadonlySet<string> = new Set();
  private readonly save: (chat: string, left: LeftRun<U>) => Promise<void>;

  constructor(save: (chat: string, left: LeftRun<U>) => Promise<void>) {
    this.save = save;
  }

  private tell() {
    this.ids = new Set(this.left.keys());
    for (const listener of this.listeners) listener();
  }

  keep(chat: string, left: LeftRun<U>) {
    const entry: LeftRun<U> & { saving?: Promise<void> } = { ...left };
    this.left.set(chat, entry);
    this.tell();
    void left.run.ended.then(() => {
      // Picked up again, and the thread saves it.
      if (this.left.get(chat) !== entry) return;
      entry.saving = this.save(chat, left)
        .catch(() => {
          /* the chat was deleted, or the server is gone */
        })
        .then(() => {
          if (this.left.get(chat) === entry) this.left.delete(chat);
          this.tell();
        });
    });
  }

  /** The answer of `chat`, for a thread to go on with. One that has ended
   * is waited for instead, and is then in the chat. */
  async take(chat: string): Promise<LeftRun<U> | null> {
    const entry = this.left.get(chat);
    if (!entry) return null;
    if (entry.saving) {
      await entry.saving;
      return null;
    }
    this.left.delete(chat);
    this.tell();
    return entry;
  }

  /** The chat is gone, and so is the use of its answer. */
  drop(chat: string) {
    const entry = this.left.get(chat);
    if (!entry) return;
    this.left.delete(chat);
    entry.run.stop();
    this.tell();
  }

  /** Ends the answer of `chat` where it is; what there is of it is saved. */
  stop(chat: string) {
    this.left.get(chat)?.run.stop();
  }

  /** The chats with an answer on its way. The same set until it changes. */
  running = (): ReadonlySet<string> => this.ids;

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };
}
