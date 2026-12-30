// Whether the end of a box that scrolls has been in view.

export type Reading = {
  /** Pixels to scroll until the end. */
  below: number;
  done: boolean;
  /** Of the content and the box, at the last look. */
  height: number;
  width: number;
};

export const UNREAD: Reading = { below: 0, done: false, height: 0, width: 0 };

/** Half a line and less is no more to read. */
const NEAR = 4;

type Box = Pick<HTMLElement, "scrollHeight" | "clientHeight" | "scrollTop" | "offsetWidth">;

/** Where the lower edge of a box is in the card, which scrolls itself in a
 * low window. */
export type Edge = {
  /** So many pixels under what is in view of the card. */
  under: number;
  /** Scrolled out over it. */
  past: boolean;
};

/** `bottom` is that of the box; what is in view goes from `from` to `to`. */
export const edgeIn = (bottom: number, from: number, to: number): Edge => ({
  under: Math.max(0, bottom - to),
  past: bottom <= from,
});

/** After a look at the box. Content that has grown has another end, and at
 * another width the lines are others. */
export function readOn(was: Reading, box: Box, edge: Edge = { under: 0, past: false }): Reading {
  // It is not drawn yet.
  if (!box.clientHeight) return was;
  const { scrollHeight: height, offsetWidth: width } = box;
  const left = Math.max(0, Math.round(height - box.clientHeight - box.scrollTop + edge.under));
  const below = left <= NEAR ? 0 : left;
  const kept = was.done && height <= was.height && width === was.width;
  return { below, done: kept || (!below && !edge.past), height, width };
}
