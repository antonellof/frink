import { createContext } from "react";

export type TurnActions = {
  /** Copies the chat up to a message into a new one and opens it. */
  fork: (messageId: string) => Promise<void>;
  /** Deletes a message and what is below it. */
  remove: (messageId: string) => Promise<void>;
};

/** What can be done with a saved turn; `null` where chats are not kept by
 * a server. */
export const TurnContext = createContext<TurnActions | null>(null);
