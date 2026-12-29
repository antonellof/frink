// Messages written while an answer is being generated: each is sent when
// the one before it is answered.
//
// They stay with their chat. Stopping an answer holds them until the reader
// sends one, so that Stop never starts another generation.

export type Queued<M> = { id: string; text: string; files: number; message: M };
export type ChatQueue<M> = { items: readonly Queued<M>[]; held: boolean };

export class SendQueue<M> {
  private readonly none: ChatQueue<M> = { items: [], held: false };
  private readonly chats = new Map<string, ChatQueue<M>>();
  private readonly listeners = new Set<() => void>();

  of(chat: string): ChatQueue<M> {
    return this.chats.get(chat) ?? this.none;
  }

  private set(chat: string, next: ChatQueue<M>) {
    if (next.items.length) this.chats.set(chat, next);
    else this.chats.delete(chat);
    for (const listener of this.listeners) listener();
  }

  add(chat: string, item: Queued<M>) {
    const now = this.of(chat);
    this.set(chat, { ...now, items: [...now.items, item] });
  }

  remove(chat: string, id: string): Queued<M> | undefined {
    const now = this.of(chat);
    const found = now.items.find((item) => item.id === id);
    if (found) this.set(chat, { ...now, items: now.items.filter((item) => item !== found) });
    return found;
  }

  hold(chat: string, held: boolean) {
    const now = this.of(chat);
    if (now.items.length && now.held !== held) this.set(chat, { ...now, held });
  }

  /** The next message to send, taken out of the queue. */
  next(chat: string): Queued<M> | undefined {
    const now = this.of(chat);
    return now.held || !now.items.length ? undefined : this.remove(chat, now.items[0].id);
  }

  /** A new chat got its id. */
  rename(from: string, to: string) {
    const now = this.of(from);
    if (from === to || !now.items.length) return;
    this.chats.delete(from);
    this.set(to, now);
  }

  /** An arrow, to be handed to `useSyncExternalStore`. */
  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };
}
