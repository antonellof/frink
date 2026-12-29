import { createContext } from "react";

/** Copies the chat up to a message into a new one and opens it; `null`
 * where chats have no place to be copied to. */
export const ForkContext = createContext<((messageId: string) => Promise<void>) | null>(null);
