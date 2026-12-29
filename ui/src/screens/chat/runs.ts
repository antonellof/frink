// The answer on screen, and the ones left behind in other chats.

import type { ChatModelRunResult, ThreadMessage } from "@assistant-ui/react";
import { Background, SharedRun } from "@/lib/background";
import {
  CONVERSATIONS_CHANGED,
  pendingAppend,
  updateConversation,
  type ExportedRepository,
} from "@/lib/conversations";

export type Run = SharedRun<ChatModelRunResult>;

export const background = new Background<ChatModelRunResult>(
  async (chat, { run, parentId }) => {
    // A failed answer is not saved from a thread either.
    if (run.error || !run.latest) return;
    const id = `bg-${Date.now()}-${Math.random().toString(36).slice(2)}`;
    // A thread gives an answer stopped in it this status; nothing did here.
    const status = run.stopped ? { status: { type: "incomplete", reason: "cancelled" } } : {};
    const item = { parentId, message: { ...run.latest, ...status, id, role: "assistant" } };
    const answer = { headId: id, messages: [item] } as unknown as ExportedRepository;
    await updateConversation(chat, {
      append: pendingAppend(answer, new Set([parentId])).messages,
      head_id: id,
    });
  },
);

if (typeof window !== "undefined") {
  window.addEventListener(CONVERSATIONS_CHANGED, (event) => {
    const change = (event as CustomEvent<{ id?: string; deleted?: boolean } | null>).detail;
    if (change?.deleted && change.id) background.drop(change.id);
  });
}

let onScreen: Run | null = null;

/** The server's name for each answer, once it has said it. */
const requests = new WeakMap<Run, string>();
export const nameRun = (run: Run, requestId: string) => requests.set(run, requestId);
export const requestOnScreen = () => onScreen && (requests.get(onScreen) ?? null);

/** Hands `run` to a thread. The thread's Stop stops it; leaving does not. */
export async function* show(run: Run, signal: AbortSignal): AsyncGenerator<ChatModelRunResult, void> {
  onScreen = run;
  const stop = () => {
    if (onScreen === run) run.stop();
  };
  signal.addEventListener("abort", stop, { once: true });
  try {
    yield* run.follow(signal);
  } finally {
    signal.removeEventListener("abort", stop);
    if (onScreen === run) onScreen = null;
  }
}

/** Before a thread is emptied: its answer goes on, when the chat and the
 * question are saved and there is a place to put it. */
export function leave(
  chat: string | null,
  messages: readonly ThreadMessage[],
  stored: ReadonlySet<string>,
) {
  const parentId = messages.at(-2)?.id;
  if (!onScreen || !chat || messages.at(-1)?.status?.type !== "running") return;
  if (!parentId || !stored.has(parentId)) return;
  const run = onScreen;
  onScreen = null;
  background.keep(chat, { run, parentId });
}
