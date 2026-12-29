import { useCallback, useEffect, useRef, useSyncExternalStore } from "react";
import { useAui, useAuiState, type CreateAppendMessage } from "@assistant-ui/react";
import { NEW_CHAT } from "@/lib/drafts";
import { SendQueue, type Queued } from "@/lib/send-queue";
import { useLatest } from "@/lib/use-latest";

type Message = Exclude<CreateAppendMessage, string>;

/** Outside React: leaving a chat keeps what waits in it. */
const queue = new SendQueue<Message>();

/** The messages waiting in this chat, sent one by one as answers end.
 * `onAnswer` may start a run of its own first, and says so with `true`. */
export function useSendQueue(conversationId: string | null, blocked: boolean, onAnswer: () => boolean) {
  const aui = useAui();
  const chat = conversationId ?? NEW_CHAT;
  const isRunning = useAuiState((s) => s.thread.isRunning);
  const count = useAuiState((s) => s.thread.messages.length);
  // An answer that failed or was stopped does not send the next message.
  const endedWell = useAuiState((s) => s.thread.messages.at(-1)?.status?.type !== "incomplete");
  const { items, held } = useSyncExternalStore(queue.subscribe, () => queue.of(chat));

  const first = useLatest(onAnswer);
  const last = useRef(chat);
  const ran = useRef(false);
  /** How long the chat has to be before the next message: the last one sent
   * from here has its answer. A run is not running yet when it is asked for. */
  const due = useRef(0);
  useEffect(() => {
    const from = last.current;
    last.current = chat;
    if (from !== chat) {
      // A new chat gets its id with its first answer. Any other change is
      // the reader leaving, and what waited there is held.
      if (from === NEW_CHAT && count) queue.rename(from, chat);
      else {
        queue.hold(from, true);
        ran.current = false;
        due.current = 0;
      }
    }
    if (isRunning) {
      ran.current = true;
      return;
    }
    const ended = ran.current;
    ran.current = false;
    if (ended && !endedWell) queue.hold(chat, true);
    if (ended && endedWell && first.current()) {
      due.current = count + 1;
      return;
    }
    if (blocked || count < due.current) return;
    const next = queue.next(chat);
    if (!next) return;
    due.current = count + 2;
    aui.thread.append(next.message);
  }, [aui, chat, isRunning, count, endedWell, blocked, items, held, first]);

  const add = useCallback(
    (text: string, message: Message) =>
      queue.add(chat, {
        id: `${Date.now()}-${Math.random()}`,
        text,
        files: message.attachments?.length ?? 0,
        message,
      }),
    [chat],
  );
  const remove = useCallback((id: string) => queue.remove(chat, id), [chat]);
  const release = useCallback(() => queue.hold(chat, false), [chat]);
  return { items, held, add, remove, release };
}

export type Waiting = Queued<Message>;
