// The small label a command shows under the pointer.

/** What there is to say about a command. */
export type Command = { text: string; hasIcon: boolean; label: string | null; title: string | null };

/**
 * The label of a command, or `null` for one that needs none: an icon is
 * named, and a command that already has words adds only what its title says
 * beyond them.
 */
export function tooltipText({ text, hasIcon, label, title }: Command): string | null {
  const words = text.trim();
  if (!words) return hasIcon ? label || title || null : null;
  return title && title !== words ? title : null;
}

export type Box = { left: number; top: number; width: number; height: number };

const GAP = 6;
const EDGE = 8;

/** Where a label of `size` goes beside `at`: over it, or under it where
 * there is no room, and never past the edge of the window. */
export function tooltipPlace(
  at: Box,
  size: { width: number; height: number },
  window: { width: number },
): { left: number; top: number } {
  const above = at.top - GAP - size.height;
  const middle = at.left + at.width / 2 - size.width / 2;
  return {
    left: Math.max(EDGE, Math.min(middle, window.width - size.width - EDGE)),
    top: above >= EDGE ? above : at.top + at.height + GAP,
  };
}
