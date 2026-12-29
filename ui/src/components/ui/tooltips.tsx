import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { tooltipPlace, tooltipText } from "@/lib/tooltip";

const DELAY_MS = 350;
/** After one label, the next command's comes at once. */
const WARM_MS = 400;

type Shown = { target: HTMLElement; text: string };

/**
 * The label of whatever command is under the pointer or has the keyboard.
 *
 * One for the whole page, read off the `aria-label` and `title` a command has
 * anyway, so that no command has to remember to have one. While it shows, the
 * `title` is put aside: the browser would draw its own beside it.
 */
export function Tooltips() {
  const [shown, setShown] = useState<Shown | null>(null);
  const label = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let target: HTMLElement | null = null;
    let title: string | null = null;
    let timer = 0;
    let hiddenAt = -Infinity;
    let isShown = false;

    const leave = () => {
      window.clearTimeout(timer);
      if (target && title !== null && !target.title) target.title = title;
      if (isShown) hiddenAt = performance.now();
      target = title = null;
      isShown = false;
      setShown(null);
    };
    const enter = (from: EventTarget | null) => {
      const next = from instanceof Element ? from.closest<HTMLElement>("button, a, [role=button]") : null;
      if (next === target) return;
      leave();
      // Its menu is open: what it does is on the screen.
      if (!next || next.dataset.state === "open") return;
      const text = tooltipText({
        text: next.textContent ?? "",
        hasIcon: !!next.querySelector("svg"),
        label: next.getAttribute("aria-label"),
        title: next.getAttribute("title"),
      });
      if (!text) return;
      target = next;
      title = next.getAttribute("title");
      if (title !== null) next.removeAttribute("title");
      const wait = performance.now() - hiddenAt < WARM_MS ? 0 : DELAY_MS;
      timer = window.setTimeout(() => {
        isShown = next.isConnected;
        if (isShown) setShown({ target: next, text });
      }, wait);
    };

    const over = (e: PointerEvent) => {
      if (e.pointerType !== "touch") enter(e.target);
    };
    const focus = (e: FocusEvent) => {
      if (e.target instanceof Element && e.target.matches(":focus-visible")) enter(e.target);
    };
    const gone = new AbortController();
    const on = { capture: true, passive: true, signal: gone.signal };
    document.addEventListener("pointerover", over, on);
    document.addEventListener("focusin", focus, on);
    for (const event of ["pointerdown", "keydown", "focusout", "scroll"])
      document.addEventListener(event, leave, on);
    document.documentElement.addEventListener("pointerleave", leave, { signal: gone.signal });
    return () => {
      gone.abort();
      leave();
    };
  }, []);

  useLayoutEffect(() => {
    const box = label.current;
    if (!box || !shown) return;
    const { left, top } = tooltipPlace(
      shown.target.getBoundingClientRect(),
      { width: box.offsetWidth, height: box.offsetHeight },
      { width: window.innerWidth },
    );
    box.style.left = `${left}px`;
    box.style.top = `${top}px`;
  }, [shown]);

  if (!shown) return null;
  return createPortal(
    // The command has the same words for a screen reader.
    <div
      ref={label}
      aria-hidden
      className="animate-in fade-in-0 pointer-events-none fixed top-0 left-0 z-[100] w-max max-w-64 rounded-md bg-fg px-2 py-1 text-xs text-bg shadow-pop"
    >
      {shown.text}
    </div>,
    document.body,
  );
}
