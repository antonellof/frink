// The transcript as the server receives it: which turns are replayed,
// and with what.
//
// Pure so it can be pinned without a thread runtime. `runtime.ts`
// flattens assistant-ui's messages into `HistoryTurn`s and sends what
// this returns.

import type { ChatMessage, ContentPart } from "./api.ts";
import { fileText, type Attached } from "./attachments.ts";

export type HistoryTurn = {
  role: string;
  /** The turn's answer text, its thought left out. */
  text: string;
  /** The run ended in an error rather than an answer. */
  failed: boolean;
  /** An assistant turn's thought, where the reader wants it sent back. */
  thought?: string;
  /** Images and text files added to a user turn. */
  files?: readonly Attached[];
  /** A user turn that asked the image server, not the model. */
  imageRequest?: boolean;
};

/**
 * A user turn's content: the plain string it always was, unless it holds
 * an image. Files go above the question, images first.
 */
function userContent(turn: HistoryTurn): string | ContentPart[] {
  const files = turn.files ?? [];
  const text = [
    ...files.filter((f) => f.kind === "text").map((f) => fileText(f.name, f.data)),
    ...(turn.text ? [turn.text] : []),
  ].join("\n\n");
  const images = files.filter((f) => f.kind === "image");
  if (!images.length) return text;
  return [
    ...images.map((f) => ({ type: "image_url" as const, image_url: { url: f.data } })),
    ...(text ? [{ type: "text" as const, text }] : []),
  ];
}

/**
 * The user and assistant turns, answers only.
 *
 * A failed turn carries no answer worth replaying and is dropped. An
 * assistant turn cut off inside its thought has no answer either, but
 * it is still a turn: it goes back with empty content, so the history
 * keeps alternating. Dropping it left two user turns in a row, which a
 * template that enforces alternation refuses. Its thought is sent only
 * where the settings ask for thoughts, or by `Continue` on that turn.
 *
 * A request for an image and the image that answered it are both left
 * out: the model saw neither, and replaying the request alone would ask
 * it to draw.
 */
export function historyToWire(turns: readonly HistoryTurn[]): ChatMessage[] {
  const wire: ChatMessage[] = [];
  let imageTurn = false;
  for (const turn of turns) {
    if (turn.role !== "user" && turn.role !== "assistant") continue;
    if (turn.role === "user") imageTurn = !!turn.imageRequest;
    if (imageTurn || turn.failed) continue;
    const content = turn.role === "user" ? userContent(turn) : turn.text;
    if (!content.length && turn.role !== "assistant") continue;
    const thought = turn.role === "assistant" && turn.thought;
    wire.push({ role: turn.role, content, ...(thought ? { reasoning_content: thought } : {}) });
  }
  return wire;
}

/** Whether replaying these turns would send an image. */
export function sendsImages(turns: readonly HistoryTurn[]): boolean {
  return historyToWire(turns).some((message) => Array.isArray(message.content));
}
