import { chatsFromText, type ChatFromFile } from "./chat-file.ts";
import { createConversation, updateConversation, type Conversation } from "./conversations.ts";

/** The most messages the store takes in one request. */
const MAX_APPEND = 256;

/** The chats in a file, or in a ZIP of such files, which is what
 * llama-server's web UI writes for several. */
export async function readChats(file: Blob): Promise<ChatFromFile[]> {
  const bytes = new Uint8Array(await file.arrayBuffer());
  const text = new TextDecoder();
  if (bytes[0] !== 0x50 || bytes[1] !== 0x4b) return chatsFromText(text.decode(bytes));
  const { unzipSync } = await import("fflate");
  const files = unzipSync(bytes, { filter: ({ name }) => /\.jsonl?$/i.test(name) && !/settings\.json$/i.test(name) });
  const chats = Object.values(files).flatMap((entry) => chatsFromText(text.decode(entry)));
  if (!chats.length) throw new Error("There are no chats in that file.");
  return chats;
}

/** Write a chat to the store as a new one. */
export async function storeChat({ messages, head_id, ...rest }: ChatFromFile): Promise<Conversation> {
  let chat = await createConversation({ ...rest, messages: messages.slice(0, MAX_APPEND) });
  for (let at = MAX_APPEND; at < messages.length; at += MAX_APPEND)
    chat = await updateConversation(chat.id, { append: messages.slice(at, at + MAX_APPEND) });
  return head_id ? updateConversation(chat.id, { head_id }) : chat;
}
