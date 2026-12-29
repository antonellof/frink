// Chats as a file, and back.
//
// The lines are the ones llama-server's web UI writes: a `session` record,
// then a `message` record for each of its messages. So a file moves either
// way. What Studio keeps and that UI does not have rides under `frink`.

import { ATTACHMENTS_KEY, parseAttached, type Attached } from "./attachments.ts";
import { MODEL_KEY, SYSTEM_KEY } from "./chat-context.ts";
import type { Conversation, ConversationRole, NewMessage } from "./conversations.ts";

export type ChatFromFile = {
  title?: string;
  model?: string;
  head_id?: string;
  messages: NewMessage[];
};

type Json = Record<string, unknown>;

/** The store's limits (`frink-server/src/conversations.rs`). */
const MAX_TITLE = 200;
const MAX_ID = 128;

const customOf = (metadata: Json | null | undefined) => (metadata?.custom ?? {}) as Json;

export function chatToLines(chat: Conversation): string {
  // That UI hangs every chat from one empty root.
  const root = `${chat.id}-root`;
  const children = new Map<string, string[]>();
  for (const { id, parent_id } of chat.messages) {
    const parent = parent_id ?? root;
    children.set(parent, [...(children.get(parent) ?? []), id]);
  }
  const message = (id: string, parent: string | null, at: number, rest: Json) => ({
    type: "message",
    message: {
      id,
      convId: chat.id,
      timestamp: at * 1000,
      parent,
      children: children.get(id) ?? [],
      ...rest,
    },
  });
  const records: Json[] = [
    {
      type: "session",
      harness: "frink-studio",
      id: chat.id,
      name: chat.title ?? "",
      lastModified: chat.updated_at * 1000,
      currNode: chat.head_id,
      ...(chat.model ? { model: chat.model } : {}),
    },
    message(root, null, chat.created_at, { type: "root", role: "system", content: "" }),
    ...chat.messages.map((node) => {
      const { [ATTACHMENTS_KEY]: attached, ...custom } = customOf(node.metadata);
      const files = parseAttached(attached);
      return message(node.id, node.parent_id ?? root, node.created_at, {
        type: "text",
        role: node.role,
        content: node.content,
        ...(node.reasoning_content ? { reasoningContent: node.reasoning_content } : {}),
        ...(typeof custom[MODEL_KEY] === "string" ? { model: custom[MODEL_KEY] } : {}),
        ...(files.length ? { extra: files.map(toExtra) } : {}),
        frink: {
          ...(typeof node.reasoning_ms === "number" ? { reasoning_ms: node.reasoning_ms } : {}),
          ...(node.metadata ? { metadata: { ...node.metadata, custom } } : {}),
        },
      });
    }),
  ];
  return `${records.map((record) => JSON.stringify(record)).join("\n")}\n`;
}

function toExtra({ kind, name, data }: Attached): Json {
  return kind === "image"
    ? { type: "IMAGE", name, base64Url: data }
    : { type: "TEXT", name, content: data };
}

/** Images and text; the text of a PDF. Sound and video have no place in a
 * chat here. */
function fromExtra(extra: unknown): Attached[] {
  if (!Array.isArray(extra)) return [];
  return parseAttached(
    extra.map(({ type, name, base64Url, content }: Json) =>
      type === "IMAGE"
        ? { kind: "image", name, data: base64Url }
        : { kind: "text", name, data: content },
    ),
  );
}

/** The chats in a file's text; it throws at a file that has none. */
export function chatsFromText(text: string): ChatFromFile[] {
  const sessions = readSessions(text);
  if (!sessions.length) throw new Error("There are no chats in that file.");
  return sessions.map(({ conv, messages }) => fromSession(conv, messages));
}

type Session = { conv: Json; messages: Json[] };

function readSessions(text: string): Session[] {
  let whole: unknown;
  try {
    whole = JSON.parse(text);
  } catch {
    whole = undefined;
  }
  // That UI's older files: one array, or one chat.
  const old = (Array.isArray(whole) ? whole : [whole]) as (Partial<Session> | undefined)[];
  if (old.length && old.every((item) => item?.conv && Array.isArray(item.messages)))
    return old as Session[];

  const sessions: Session[] = [];
  for (const [i, line] of text.split("\n").entries()) {
    if (!line.trim()) continue;
    let record: Json;
    try {
      record = JSON.parse(line);
    } catch {
      throw new Error(`Line ${i + 1} is not JSON: this is not a file of chats.`);
    }
    if (record?.type === "session") sessions.push({ conv: record, messages: [] });
    else if (record?.type === "message" && record.message && typeof record.message === "object")
      sessions.at(-1)?.messages.push(record.message as Json);
  }
  return sessions;
}

const ROLES: readonly unknown[] = ["user", "assistant"];

/**
 * A session as the store takes it: parents first, and only what a person
 * and a model said. A message left out (the root, a tool's result, a
 * system prompt) hands its place to the one above it.
 */
function fromSession(conv: Json, messages: readonly Json[]): ChatFromFile {
  const byId = new Map(messages.map((message) => [String(message.id), message]));
  const kept = new Map<string, NewMessage>();
  // For each message seen: the nearest one kept at or above it, and the
  // system prompt it was written under.
  const seen = new Map<string, { id: string | null; system: string | null }>();

  const place = (id: string): { id: string | null; system: string | null } => {
    // Up to the first one already placed, then down again: a chat can be
    // longer than a stack, and a broken file can go round in circles.
    const path: Json[] = [];
    let above = { id: null as string | null, system: null as string | null };
    for (let at: string | null = id; at !== null; ) {
      const done = seen.get(at);
      if (done) {
        above = done;
        break;
      }
      const message = byId.get(at);
      if (!message) break;
      seen.set(at, above);
      path.push(message);
      at = typeof message.parent === "string" ? message.parent : null;
    }
    for (const message of path.reverse()) {
      const own = String(message.id);
      const content = typeof message.content === "string" ? message.content : "";
      if (ROLES.includes(message.role) && own.length <= MAX_ID && message.type !== "root") {
        kept.set(own, toStored(message, own, content, above));
        above = { id: own, system: above.system };
      } else if (message.role === "system" && content.trim()) {
        above = { id: above.id, system: content };
      }
      seen.set(own, above);
    }
    return above;
  };

  for (const id of byId.keys()) place(id);
  const head = typeof conv.currNode === "string" ? (seen.get(conv.currNode)?.id ?? null) : null;
  const title = typeof conv.name === "string" ? conv.name.trim().slice(0, MAX_TITLE) : "";
  return {
    ...(title ? { title } : {}),
    ...(typeof conv.model === "string" ? { model: conv.model } : {}),
    ...(head ? { head_id: head } : {}),
    messages: [...kept.values()],
  };
}

function toStored(
  message: Json,
  id: string,
  content: string,
  above: { id: string | null; system: string | null },
): NewMessage {
  const ours = (message.frink ?? {}) as { reasoning_ms?: unknown; metadata?: Json };
  const files = fromExtra(message.extra);
  const thought = message.reasoningContent ?? message.thinking;
  const answer = message.role === "assistant";
  const custom: Json = {
    ...(answer && typeof message.model === "string" ? { [MODEL_KEY]: message.model } : {}),
    ...(answer && above.system !== null ? { [SYSTEM_KEY]: above.system } : {}),
    ...customOf(ours.metadata),
    ...(files.length ? { [ATTACHMENTS_KEY]: files } : {}),
  };
  const metadata = {
    ...ours.metadata,
    ...(Object.keys(custom).length || ours.metadata?.custom ? { custom } : {}),
  };
  return {
    id,
    parent_id: above.id,
    role: message.role as ConversationRole,
    content,
    ...(typeof thought === "string" && thought ? { reasoning_content: thought } : {}),
    ...(typeof ours.reasoning_ms === "number" ? { reasoning_ms: ours.reasoning_ms } : {}),
    ...(Object.keys(metadata).length ? { metadata } : {}),
  };
}

/** The chat up to and including `messageId`, as a new one. */
export function forkOf(chat: Conversation, messageId: string): ChatFromFile | null {
  const byId = new Map(chat.messages.map((message) => [message.id, message]));
  const messages: NewMessage[] = [];
  for (let at = byId.get(messageId); at; at = byId.get(at.parent_id ?? "")) {
    byId.delete(at.id);
    const { created_at: _at, reasoning_content, reasoning_ms, metadata, ...rest } = at;
    messages.unshift({
      ...rest,
      ...(reasoning_content ? { reasoning_content } : {}),
      ...(typeof reasoning_ms === "number" ? { reasoning_ms } : {}),
      ...(metadata ? { metadata } : {}),
    });
  }
  if (!messages.length) return null;
  return {
    ...(chat.title ? { title: `${chat.title.slice(0, MAX_TITLE - 7)} (fork)` } : {}),
    ...(chat.model ? { model: chat.model } : {}),
    head_id: messageId,
    messages,
  };
}
