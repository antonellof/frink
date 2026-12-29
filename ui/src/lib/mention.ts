// What an `@` in a message is the start of. The rule is llama.cpp's.

/** What can stand before an `@`: in the middle of a word it is an address. */
const BOUNDARY = /[\s()[\],;:"']/;

export type Mention = { start: number; end: number; query: string };

/** The `@` name the caret is in. A name may hold single spaces; two in a row
 * or another boundary end it. After the caret it runs to the end of the word. */
export function mentionAt(text: string, caret: number): Mention | null {
  let start = Math.min(caret, text.length) - 1;
  for (; ; start--) {
    if (start < 0) return null;
    const before = text[start - 1];
    if (text[start] === "@") {
      if (before !== undefined && !BOUNDARY.test(before)) return null;
      break;
    }
    if (text[start] === " " ? before === " " || before === "@" : BOUNDARY.test(text[start])) return null;
  }
  let end = Math.min(caret, text.length);
  while (end < text.length && !BOUNDARY.test(text[end])) end++;
  return { start, end, query: text.slice(start + 1, end) };
}

/** `text` with `name` where the mention was, and the caret after it. */
export function withMention(text: string, { start, end }: Mention, name: string) {
  const rest = text.slice(end);
  const put = text.slice(0, start) + name + (/^\s/.test(rest) ? "" : " ");
  return { text: put + rest, caret: put.length };
}

/** The most that a menu shows of a long list. */
const MOST = 50;

/** What `query` finds: a name that starts with it before one that holds it. */
export function found<T extends { name: string; also: string }>(items: readonly T[], query: string): T[] {
  const wanted = query.trim().toLowerCase();
  const rank = ({ name, also }: T) => {
    if (name.toLowerCase().startsWith(wanted)) return 0;
    if (name.toLowerCase().includes(wanted)) return 1;
    return also.toLowerCase().includes(wanted) ? 2 : 3;
  };
  const ranked = items.map((item) => ({ item, rank: rank(item) })).filter((one) => one.rank < 3);
  return ranked.sort((a, b) => a.rank - b.rank).slice(0, MOST).map((one) => one.item);
}
