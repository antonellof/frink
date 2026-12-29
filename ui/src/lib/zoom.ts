// Looking closer at an image: how large it is drawn, and how far it is moved
// from the middle, in the page's pixels.

export type Zoom = { scale: number; x: number; y: number };

export const WHOLE: Zoom = { scale: 1, x: 0, y: 0 };
export const MAX_ZOOM = 16;

/** `by` times larger, with what is under the point left where it is. The
 * point counts from the middle, as `x` and `y` do. */
export function zoomed(at: Zoom, by: number, point = { x: 0, y: 0 }): Zoom {
  const scale = Math.min(MAX_ZOOM, Math.max(1, at.scale * by));
  // Whole again, it goes back to the middle, wherever it was moved to.
  if (scale === 1) return WHOLE;
  const grown = scale / at.scale;
  return {
    scale,
    x: point.x - (point.x - at.x) * grown,
    y: point.y - (point.y - at.y) * grown,
  };
}

/** The factor for a turn of the wheel, or a pinch, which comes as one in
 * smaller steps. */
export const wheelFactor = (deltaY: number, pinch: boolean) => Math.exp(-deltaY * (pinch ? 0.01 : 0.002));
