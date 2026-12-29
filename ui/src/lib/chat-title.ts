// A chat's title, written by the model from its first exchange.

const LONGEST = 80;
const SHOWN = 1500;

/** `{{USER}}` and `{{ASSISTANT}}` stand for the exchange, as in llama.cpp's UI. */
export const TITLE_PROMPT =
  "Name this chat in at most six words, in the language of the question. Answer with the name only.\n\nQuestion:\n{{USER}}\n\nAnswer:\n{{ASSISTANT}}";

export function titleRequest(question: string, answer: string, prompt = ""): string {
  const texts: Record<string, string> = { USER: question, ASSISTANT: answer };
  // In one pass, so that a question with `{{ASSISTANT}}` in it stays as it is.
  return (prompt.trim() ? prompt : TITLE_PROMPT).replace(/\{\{(USER|ASSISTANT)\}\}/g, (_, who: string) =>
    texts[who].slice(0, SHOWN),
  );
}

/** The name in what the model wrote, or `null` when there is none in it. */
export function cleanTitle(written: string): string | null {
  const line = written.replace(/<think>[^]*?(<\/think>|$)/g, "").split("\n").find((one) => one.trim());
  const name = (line ?? "")
    .replace(/^[\s#>*_"'“”«»`-]+|[\s*_"'“”«»`.]+$/g, "")
    .replace(/^(title|name)\s*:\s*["'“*]*/i, "")
    .replace(/\s+/g, " ");
  // A model that went on to answer the question did not name the chat.
  return name && name.length <= LONGEST ? name : null;
}

/** Whether `title` is the one the server made of the first message, and not
 * one a person gave. */
export function isFirstLine(title: string | null, question: string): boolean {
  if (!title?.trim()) return true;
  const start = title.replace(/(…|\.\.\.)$/, "").trim();
  return question.replace(/\s+/g, " ").trim().startsWith(start.replace(/\s+/g, " "));
}
