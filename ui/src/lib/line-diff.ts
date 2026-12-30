// Two texts compared by their lines (Myers' algorithm).

export type Row = {
  sign: " " | "-" | "+";
  text: string;
  /** Its number before and after, from 1. */
  was: number | null;
  now: number | null;
  /** The last line of a file that does not end in a line's end. */
  bare: boolean;
};

/** Not in any text of the server's, which writes it as its number. */
const BARE = "\u0000";

/** The lines of a whole file. The last one remembers when it has no end. */
export function fileLines(text: string): string[] {
  const lines = text.split("\n");
  const last = lines.pop();
  return last ? [...lines, last + BARE] : lines;
}

/** Past so many differences the texts are shown one after the other: true
 * as well, and it takes no time. */
const MOST = 1500;

/** The pairs of equal lines, or null past `MOST`. */
function matches(a: string[], b: string[]): [number, number][] | null {
  const most = Math.min(a.length + b.length, MOST);
  const middle = most + 1;
  const reach = new Int32Array(2 * most + 3);
  const trace: Int32Array[] = [];
  const down = (k: number, d: number, v: Int32Array, at: number) =>
    k === -d || (k !== d && v[at + k - 1] < v[at + k + 1]);
  for (let d = 0; d <= most; d++) {
    // Only what this round reads: places -d-1 to d+1.
    trace.push(reach.slice(middle - d - 1, middle + d + 2));
    for (let k = -d; k <= d; k += 2) {
      let x = down(k, d, reach, middle) ? reach[middle + k + 1] : reach[middle + k - 1] + 1;
      let y = x - k;
      while (x < a.length && y < b.length && a[x] === b[y]) {
        x++;
        y++;
      }
      reach[middle + k] = x;
      if (x < a.length || y < b.length) continue;
      const pairs: [number, number][] = [];
      for (let step = d; step >= 0; step--) {
        const v = trace[step];
        const at = step + 1;
        const k = x - y;
        const from = down(k, step, v, at) ? k + 1 : k - 1;
        const fromX = step ? v[at + from] : 0;
        const fromY = step ? fromX - from : 0;
        while (x > fromX && y > fromY) pairs.push([--x, --y]);
        x = fromX;
        y = fromY;
      }
      return pairs.reverse();
    }
  }
  return null;
}

export function diffRows(before: string[], after: string[]): Row[] {
  let start = 0;
  while (start < before.length && start < after.length && before[start] === after[start]) start++;
  let end = 0;
  const room = Math.min(before.length, after.length) - start;
  while (end < room && before.at(-1 - end) === after.at(-1 - end)) end++;

  const rows: Row[] = [];
  let was = 0;
  let now = 0;
  const add = (sign: Row["sign"]) => {
    const line = sign === "+" ? after[now] : before[was];
    const bare = line.endsWith(BARE);
    rows.push({
      sign,
      text: bare ? line.slice(0, -1) : line,
      was: sign === "+" ? null : ++was,
      now: sign === "-" ? null : ++now,
      bare,
    });
  };
  const until = (x: number, y: number) => {
    while (was < x) add("-");
    while (now < y) add("+");
  };
  while (was < start) add(" ");
  const [toWas, toNow] = [before.length - end, after.length - end];
  for (const [x, y] of matches(before.slice(start, toWas), after.slice(start, toNow)) ?? []) {
    until(start + x, start + y);
    add(" ");
  }
  until(toWas, toNow);
  while (was < before.length) add(" ");
  return rows;
}

export type Piece = { rows: Row[]; hidden: boolean };

/** Rows in pieces, the ones far from any change folded. */
export function folded(rows: Row[], around = 3): Piece[] {
  const near = new Uint8Array(rows.length);
  rows.forEach((row, i) => {
    if (row.sign !== " ") near.fill(1, Math.max(0, i - around), i + around + 1);
  });
  const pieces: Piece[] = [];
  rows.forEach((row, i) => {
    const hidden = !near[i];
    const last = pieces.at(-1);
    if (last?.hidden === hidden) last.rows.push(row);
    else pieces.push({ rows: [row], hidden });
  });
  // The line that says what is folded takes as much room as one of them.
  for (const piece of pieces) if (piece.rows.length === 1) piece.hidden = false;
  return pieces;
}

export type Left = { lines: number; added: number; removed: number };

/** What of `pieces` is drawn when `most` rows may be, and what that leaves
 * out beside the rows that a hidden piece counts itself. */
export function drawn(pieces: Piece[], most: number): { pieces: Piece[]; left: Left } {
  const out: Piece[] = [];
  const left = { lines: 0, added: 0, removed: 0 };
  for (const piece of pieces) {
    const rows = piece.hidden && most > 0 ? piece.rows : piece.rows.slice(0, Math.max(0, most));
    if (rows.length) out.push({ ...piece, rows });
    if (!piece.hidden) most -= rows.length;
    for (const row of piece.rows.slice(rows.length)) {
      left.lines++;
      if (row.sign === "+") left.added++;
      if (row.sign === "-") left.removed++;
    }
  }
  return { pieces: out, left };
}
