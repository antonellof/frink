// Math delimiters, normalised to the one dialect remark-math reads.
//
// Models write LaTeX four ways: `$$...$$`, `$...$`, `\[...\]` and
// `\(...\)`. remark-math only knows the dollar forms, and it reads them
// more eagerly than prose can afford: with single-dollar math on, "costs
// $5 and $10" becomes the formula `5 and `. This pass runs on the raw
// markdown before the parser sees it and does four things:
//
// - `\[...\]` becomes `$$...$$` and `\(...\)` becomes `$...$`.
// - A display pair (`$$` or `\[`) that opens a line becomes a block:
//   the fences on their own lines, so it renders centred as display
//   math, and any prose after the closer moves to the next line.
//   Mid-line, a display pair stays inline.
// - A single `$` is math only under Pandoc's rule: the opener is not
//   followed by whitespace, the closer is not preceded by whitespace and
//   not followed by a digit, and the pair does not cross a blank line.
//   Every other `$` is escaped to `\$`, so remark-math cannot pair it.
//   That keeps "$5 and $10" and "$5-$10" as prose while `$x$`,
//   `$E = mc^2$` and `$5$` stay math.
// - An opener with no closer yet (the normal state of a stream) is
//   escaped, so the reader sees the source as typed until the closer
//   arrives, rather than KaTeX's error rendering of half a formula.
//
// Code is never touched: fenced blocks (``` or ~~~, closed or still
// streaming) and inline code spans pass through byte for byte, and so
// does every backslash escape the model wrote (`\$` stays a dollar).
//
// Known heuristic edge: a model that escapes square brackets in prose,
// `\[1\]`, gets the 1 rendered as display math. The same convention is
// what makes `\[ x \]` work, and the bracket-escaping habit is rare.

/** Rewrite `src` so remark-math sees only `$` and `$$` math. Pure. */
export function normaliseMath(src: string): string {
  let out = "";
  for (const seg of splitFences(src)) {
    out += seg.code ? seg.text : normaliseText(seg.text);
  }
  return out;
}

interface Segment {
  text: string;
  code: boolean;
}

const FENCE_OPEN = /^[ \t]*(`{3,}|~{3,})/;

/**
 * Split on fenced code blocks, line by line. A fence still open at the
 * end of the input (mid-stream) runs to the end, as CommonMark has it.
 * Any indentation is accepted on the opener so a fence inside a list
 * item is protected too; protecting a little too much is harmless,
 * rewriting code is not.
 */
function splitFences(src: string): Segment[] {
  const lines = src.split(/(?<=\n)/);
  const segs: Segment[] = [];
  let text = "";
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const m = FENCE_OPEN.exec(line);
    // A backtick fence's info string may not contain a backtick.
    if (!m || (m[1][0] === "`" && line.slice(m[0].length).includes("`"))) {
      text += line;
      i++;
      continue;
    }
    if (text) segs.push({ text, code: false });
    text = "";
    const ch = m[1][0];
    const close = new RegExp(
      `^[ \\t]*\\${ch}{${m[1].length},}[ \\t]*\\r?\\n?$`,
    );
    let code = line;
    i++;
    while (i < lines.length) {
      code += lines[i];
      i++;
      if (close.test(lines[i - 1])) break;
    }
    segs.push({ text: code, code: true });
  }
  if (text) segs.push({ text, code: false });
  return segs;
}

const BLANK_LINE = /\n[ \t]*\n/;

function isSpace(c: string | undefined): boolean {
  return c === undefined || /\s/.test(c);
}

/**
 * Index of the next `closer` in `s` from `from`, skipping backslash
 * pairs so `\\]` inside `\[...\]` is a LaTeX newline plus a bracket, not
 * the closer. -1 if there is none.
 */
function findCloser(s: string, from: number, closer: string): number {
  for (let j = from; j < s.length; j++) {
    if (s.startsWith(closer, j)) return j;
    if (s[j] === "\\") j++;
  }
  return -1;
}

/** Where a single-dollar opener at `i` closes under Pandoc's rule. */
function findSingleCloser(s: string, i: number): number {
  if (isSpace(s[i + 1]) || s[i + 1] === "$") return -1;
  const para = s.slice(i + 1).search(BLANK_LINE);
  const end = para < 0 ? s.length : i + 1 + para;
  for (let j = i + 1; j < end; j++) {
    if (s[j] === "\\") {
      j++;
      continue;
    }
    if (s[j] !== "$") continue;
    if (!isSpace(s[j - 1]) && !/[0-9]/.test(s[j + 1] ?? "")) return j;
  }
  return -1;
}

/** The whitespace a line starts with, if `i` is preceded only by it. */
function lineIndent(s: string, i: number): string | null {
  const start = s.lastIndexOf("\n", i - 1) + 1;
  const before = s.slice(start, i);
  return /^[ \t]*$/.test(before) ? before : null;
}

/** Emit a display formula, as a block when it opens a line. */
function display(s: string, open: number, body: string, after: number) {
  const indent = lineIndent(s, open);
  const tex = body.trim();
  if (indent === null) return { text: `$$${tex}$$`, next: after };
  // The rest of the closer's line, if any, becomes the next line.
  let next = after;
  while (s[next] === " " || s[next] === "\t") next++;
  const rest = s[next] === "\n" || next >= s.length ? "" : `\n${indent}`;
  return { text: `$$\n${indent}${tex}\n${indent}$$${rest}`, next };
}

function normaliseText(s: string): string {
  let out = "";
  let i = 0;
  while (i < s.length) {
    const c = s[i];

    if (c === "\\") {
      const n = s[i + 1];
      if (n === "[" || n === "(") {
        const closer = n === "[" ? "\\]" : "\\)";
        const j = findCloser(s, i + 2, closer);
        if (j < 0) {
          // Unclosed: keep the backslash visible, since `\[` alone is a
          // markdown escape that would render as a bare `[`.
          out += `\\\\${n}`;
          i += 2;
          continue;
        }
        const body = s.slice(i + 2, j);
        if (n === "[") {
          const d = display(s, i, body, j + 2);
          out += d.text;
          i = d.next;
        } else {
          out += `$${body.trim()}$`;
          i = j + 2;
        }
        continue;
      }
      // Any other escape, including `\$` and `\\`, passes through whole.
      out += s.slice(i, i + 2);
      i += 2;
      continue;
    }

    if (c === "`") {
      let run = 1;
      while (s[i + run] === "`") run++;
      const ticks = "`".repeat(run);
      const para = s.slice(i + run).search(BLANK_LINE);
      const end = para < 0 ? s.length : i + run + para;
      let j = s.indexOf(ticks, i + run);
      // The closer is a run of exactly the same length.
      while (j >= 0 && j < end && s[j + run] === "`") {
        let k = j;
        while (s[k] === "`") k++;
        j = s.indexOf(ticks, k);
      }
      if (j >= 0 && j < end) {
        out += s.slice(i, j + run);
        i = j + run;
      } else {
        out += ticks;
        i += run;
      }
      continue;
    }

    if (c === "$") {
      if (s[i + 1] === "$") {
        const j = findCloser(s, i + 2, "$$");
        if (j < 0) {
          out += "\\$\\$";
          i += 2;
          continue;
        }
        const d = display(s, i, s.slice(i + 2, j), j + 2);
        out += d.text;
        i = d.next;
        continue;
      }
      const j = findSingleCloser(s, i);
      if (j < 0) {
        out += "\\$";
        i += 1;
        continue;
      }
      out += s.slice(i, j + 1);
      i = j + 1;
      continue;
    }

    out += c;
    i++;
  }
  return out;
}
