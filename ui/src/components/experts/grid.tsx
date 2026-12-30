import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  cellAt,
  cellBox,
  cellText,
  layOut,
  stepCell,
  type Activity,
  type Cell,
  type Span,
} from "@/lib/experts";
import type { ExpertsFeed } from "@/lib/experts-feed";
import { useMedia } from "@/lib/use-experts";
import { coloursOf, isLit, paintLayer, paintNumbers, type Scene } from "./paint";

/** Frames are this far apart at least: a fade needs no more. */
const FRAME_MS = 33;
/** Where nothing is to move, the shades follow at this rate. */
const CALM_MS = 1000;

/**
 * Every expert of the model, a row for each layer that has some.
 *
 * It draws when an event says so and while something fades, and otherwise
 * not at all.
 */
export function ExpertsGrid({
  feed,
  activity,
  span,
}: {
  feed: ExpertsFeed;
  activity: Activity;
  span: Span;
}) {
  const box = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [width, setWidth] = useState(0);
  const [marked, setMarked] = useState<Cell | null>(null);
  const [byKey, setByKey] = useState(false);
  const calm = useMedia("(prefers-reduced-motion: reduce)");
  const grid = useMemo(() => layOut(activity.layers, width), [activity.layers, width]);

  useLayoutEffect(() => {
    const element = box.current;
    if (!element) return;
    const watch = new ResizeObserver(() => setWidth(Math.floor(element.clientWidth)));
    watch.observe(element);
    return () => watch.disconnect();
  }, []);

  useLayoutEffect(() => {
    const element = canvas.current;
    if (!element || !grid.width) return;
    const scale = window.devicePixelRatio || 1;
    element.width = Math.ceil(grid.width * scale);
    element.height = Math.ceil((grid.height + 4) * scale);
  }, [grid]);

  useEffect(() => {
    const element = canvas.current;
    const ctx = element?.getContext("2d");
    if (!element || !ctx || !grid.width) return;
    const scene: Scene = {
      activity,
      grid,
      span,
      colours: coloursOf(element),
      marked,
      lights: !calm,
    };
    let whole = true;
    let frame = 0;
    let timer = 0;
    let drawnAt = -Infinity;
    const draw = (now: number) => {
      frame = 0;
      if (!whole && now - drawnAt < FRAME_MS) return ask();
      drawnAt = now;
      const scale = window.devicePixelRatio || 1;
      // Two pixels of air, for the mark around a cell at the edge.
      ctx.setTransform(scale, 0, 0, scale, 0, 2 * scale);
      if (whole) paintNumbers(ctx, scene);
      let more = false;
      for (let l = 0; l < activity.layers.length; l++) {
        const lit = !calm && isLit(scene, l, now);
        more ||= lit;
        // A little longer than lit, so that the last frame is unlit.
        if (whole || lit || isLit(scene, l, now - 200)) paintLayer(ctx, scene, l, now);
      }
      whole = false;
      if (more || (!calm && activity.layers.some((_, l) => isLit(scene, l, now - 100)))) ask();
    };
    const ask = () => {
      frame ||= requestAnimationFrame(draw);
    };
    ask();
    const stop = feed.onDraw((all) => {
      whole ||= all || calm;
      if (!calm) return ask();
      timer ||= window.setTimeout(() => {
        timer = 0;
        ask();
      }, CALM_MS);
    });
    const theme = new MutationObserver(() => {
      scene.colours = coloursOf(element);
      whole = true;
      ask();
    });
    theme.observe(document.documentElement, { attributeFilter: ["data-theme"] });
    return () => {
      stop();
      theme.disconnect();
      cancelAnimationFrame(frame);
      clearTimeout(timer);
    };
  }, [feed, activity, grid, span, marked, calm]);

  const at = marked && marked.layer < activity.layers.length ? marked : null;
  return (
    <div>
      <div ref={box} className="w-full">
        <canvas
          ref={canvas}
          tabIndex={0}
          role="application"
          aria-roledescription="grid of experts"
          aria-label={
            "Experts by layer. The arrow keys go from expert to expert. The same is in the table below."
          }
          style={{ width: grid.width, height: grid.height + 4 }}
          className="block touch-pan-y"
          onPointerMove={(e) => {
            const place = e.currentTarget.getBoundingClientRect();
            const next = cellAt(grid, activity.layers, e.clientX - place.left, e.clientY - place.top - 2);
            if (next?.layer === marked?.layer && next?.expert === marked?.expert) return;
            setByKey(false);
            setMarked(next);
          }}
          onPointerLeave={() => !byKey && setMarked(null)}
          onFocus={(e) => {
            if (!e.currentTarget.matches(":focus-visible") || marked) return;
            setByKey(true);
            setMarked({ layer: 0, expert: 0 });
          }}
          onBlur={() => setMarked(null)}
          onKeyDown={(e) => {
            const next = stepCell(activity.layers, at ?? { layer: 0, expert: 0 }, e.key);
            if (!next) return;
            e.preventDefault();
            setByKey(true);
            setMarked(next);
            const place = e.currentTarget.getBoundingClientRect();
            const y = place.top + cellBox(grid, next).y;
            if (y < 80 || y > window.innerHeight - 120) window.setTimeout(() => scrollTo(e.target, y));
          }}
        />
      </div>
      <p
        aria-live={byKey ? "polite" : "off"}
        className="sticky bottom-0 mt-2 min-h-9 border-t border-line bg-bg py-1.5 text-xs text-muted"
      >
        {at ? cellText(activity, at, span) : "Point at a square, or use the arrow keys, to see which expert it is."}
      </p>
    </div>
  );
}

/** Brings the marked cell, at `y` in the window, to the middle. */
function scrollTo(target: EventTarget, y: number) {
  let box = target instanceof Element ? target.parentElement : null;
  while (box && !/auto|scroll/.test(getComputedStyle(box).overflowY)) box = box.parentElement;
  const place = box?.getBoundingClientRect();
  if (box && place) box.scrollTop += y - (place.top + place.height / 2);
}
