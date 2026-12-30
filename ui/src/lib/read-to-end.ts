// Whether the end of a box that scrolls has been in view.

export type Reading = {
  /** Pixels under the lower edge. */
  below: number;
  done: boolean;
  /** How high the content was when its end was in view. */
  height: number;
};

export const UNREAD: Reading = { below: 0, done: false, height: 0 };

/** Half a line and less is no more to read. */
const NEAR = 4;

/** After a look at the box. Content that has grown has another end. */
export function readOn(was: Reading, box: Pick<Element, "scrollHeight" | "clientHeight" | "scrollTop">): Reading {
  // It is not drawn yet.
  if (!box.clientHeight) return was;
  const below = Math.max(0, Math.round(box.scrollHeight - box.clientHeight - box.scrollTop));
  if (below <= NEAR) return { below: 0, done: true, height: box.scrollHeight };
  return { below, done: was.done && box.scrollHeight <= was.height, height: was.height };
}
