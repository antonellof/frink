// What the keyboard asks of whatever part of the page has the open chat.

/** Rename or delete the open chat, or choose its model. */
export type ChatCommand = "rename" | "delete" | "models";

const NAME = "frink-chat-command";

export const sendChatCommand = (command: ChatCommand) =>
  window.dispatchEvent(new CustomEvent(NAME, { detail: command }));

/** Returns how to stop listening. */
export function onChatCommand(run: (command: ChatCommand) => void): () => void {
  const listener = (event: Event) => run((event as CustomEvent<ChatCommand>).detail);
  window.addEventListener(NAME, listener);
  return () => window.removeEventListener(NAME, listener);
}
