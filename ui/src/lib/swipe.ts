// A finger drawn sideways, told apart from a scroll and from a slow drag.

export type Point = { x: number; y: number; at: number };

const LEAST = 60;
const LONGEST_MS = 700;

export function swipeOf(from: Point, to: Point): "left" | "right" | null {
  const across = to.x - from.x;
  if (Math.abs(across) < LEAST || to.at - from.at > LONGEST_MS) return null;
  if (Math.abs(to.y - from.y) > Math.abs(across) / 2) return null;
  return across > 0 ? "right" : "left";
}
