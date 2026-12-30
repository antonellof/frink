import { useMemo, useState } from "react";
import { Button } from "@/components/ui/button";
import { fmtInt } from "@/lib/format";
import { drawn, folded, type Row } from "@/lib/line-diff";
import { cn } from "@/lib/utils";

const FRAME = "overflow-hidden rounded-lg border border-line bg-sunken text-code";

/** A text as it is, spaces and all. */
export function ExactText({ children, className }: { children: string; className?: string }) {
  return <pre className={cn("exact p-3", FRAME, className)}>{children}</pre>;
}

/** Rows drawn before the reader asks for the others. */
const MOST_ROWS = 400;

const TONE = { " ": "", "-": "bg-err-soft", "+": "bg-ok-soft" };
const SAID = { " ": "", "-": "removed: ", "+": "added: " };

function DiffRow({ row, numbered }: { row: Row; numbered: boolean }) {
  const number = "w-9 shrink-0 pr-2 text-right text-faint select-none max-sm:hidden";
  return (
    <div className={cn("relative flex px-2 font-mono", TONE[row.sign])}>
      {numbered ? (
        <>
          <span aria-hidden className={number}>{row.was}</span>
          <span aria-hidden className={number}>{row.now}</span>
        </>
      ) : null}
      <span aria-hidden className={cn("w-4 shrink-0 select-none", row.sign === "-" ? "text-err" : "text-ok")}>
        {row.sign}
      </span>
      <span className="sr-only">{SAID[row.sign]}</span>
      <span className="min-w-0 flex-1">
        <span className="exact block min-h-[1lh]">{row.text}</span>
        {row.bare ? <span className="block font-sans text-2xs text-faint">no line end after this</span> : null}
      </span>
    </div>
  );
}

function Rest({ children, onShow }: { children: string; onShow: () => void }) {
  return (
    <div className="border-y border-line bg-inset px-2 py-1 font-sans text-xs text-muted">
      {children}{" "}
      <button type="button" className="link" onClick={onShow}>
        Show them
      </button>
    </div>
  );
}

/** What changes. Lines that are left out are counted, and one press away. */
export function Diff({ rows, numbered }: { rows: Row[]; numbered: boolean }) {
  const [opened, setOpened] = useState<ReadonlySet<Row>>(new Set());
  const [all, setAll] = useState(rows.length <= MOST_ROWS);
  const lines = (n: number) => `${fmtInt(n)} ${n === 1 ? "line" : "lines"}`;
  const pieces = useMemo(() => folded(rows), [rows]).map((piece) =>
    opened.has(piece.rows[0]) ? { ...piece, hidden: false } : piece,
  );
  const now = drawn(pieces, all ? Infinity : MOST_ROWS);
  return (
    <div className={cn(FRAME, "py-1")}>
      {rows.length ? null : <p className="px-3 py-1 font-sans text-xs text-muted">Nothing: it is empty.</p>}
      {now.pieces.map(({ rows: [first, ...others], hidden }) =>
        hidden ? (
          <Rest key={`${first.was}-${first.now}`} onShow={() => setOpened(new Set([...opened, first]))}>
            {`${lines(others.length + 1)} without a change, not shown.`}
          </Rest>
        ) : (
          [first, ...others].map((row) => (
            <DiffRow key={`${row.sign}${row.was}-${row.now}`} row={row} numbered={numbered} />
          ))
        ),
      )}
      {now.left.lines ? (
        <Rest onShow={() => setAll(true)}>
          {`${lines(now.left.lines)} more, not shown: ${fmtInt(now.left.added)} added, ${fmtInt(now.left.removed)} removed.`}
        </Rest>
      ) : null}
    </div>
  );
}

const FOLD_LINES = 14;
const FOLD_CHARS = 2000;

/** What a program printed, folded when it is long. */
export function Output({ text, bad }: { text: string; bad: boolean }) {
  const [open, setOpen] = useState(false);
  const lines = text.split("\n");
  const start = lines.slice(0, FOLD_LINES).join("\n").slice(0, FOLD_CHARS);
  const isLong = start.length < text.trimEnd().length;
  if (!text.trim()) return <p className="text-xs text-faint">It printed nothing.</p>;
  return (
    <div className="space-y-1">
      <pre
        dir="ltr"
        className={cn(FRAME, "p-3 font-mono break-words whitespace-pre-wrap", bad && "text-err")}
      >
        {open || !isLong ? text : start}
      </pre>
      {isLong ? (
        <Button size="sm" variant="ghost" aria-expanded={open} onClick={() => setOpen(!open)}>
          {open ? "Show less" : `Show all of it, ${fmtInt(lines.length)} lines`}
        </Button>
      ) : null}
    </div>
  );
}
