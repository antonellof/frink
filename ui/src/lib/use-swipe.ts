import { useEffect } from "react";
import { swipeOf, type Point } from "./swipe.ts";
import { useLatest } from "./use-latest.ts";

/** Whether a sideways drag there already means something: a wide table or
 * code block scrolls, and text is selected. */
function isTaken(target: EventTarget | null): boolean {
  if (!(target instanceof Element)) return true;
  if (target.closest("input, textarea, select, [role=dialog], [role=alertdialog]")) return true;
  for (let at: Element | null = target; at; at = at.parentElement) {
    if (at.scrollWidth > at.clientWidth && /auto|scroll/.test(getComputedStyle(at).overflowX)) return true;
  }
  return false;
}

/** Calls `onSwipe` for a swipe with one finger anywhere on the page. */
export function useSwipe(onSwipe: (direction: "left" | "right") => void) {
  const latest = useLatest(onSwipe);
  useEffect(() => {
    let from: Point | null = null;
    const start = (event: TouchEvent) => {
      const [touch, second] = event.touches;
      from =
        second || isTaken(event.target)
          ? null
          : { x: touch.clientX, y: touch.clientY, at: event.timeStamp };
    };
    const end = (event: TouchEvent) => {
      const touch = event.changedTouches[0];
      const direction =
        from && swipeOf(from, { x: touch.clientX, y: touch.clientY, at: event.timeStamp });
      from = null;
      if (direction && !getSelection()?.toString()) latest.current(direction);
    };
    const cancel = () => (from = null);
    const passive = { passive: true };
    window.addEventListener("touchstart", start, passive);
    window.addEventListener("touchend", end, passive);
    window.addEventListener("touchcancel", cancel, passive);
    return () => {
      window.removeEventListener("touchstart", start);
      window.removeEventListener("touchend", end);
      window.removeEventListener("touchcancel", cancel);
    };
  }, [latest]);
}
