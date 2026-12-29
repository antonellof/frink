import { useEffect, useRef, useState } from "react";
import { Minus, Plus } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { WHOLE, wheelFactor, zoomed } from "@/lib/zoom";

const STEP = 1.5;

/** An image as large as there is room for. The wheel, a pinch, a press and
 * the buttons look closer; dragging moves it; a press beside it closes. */
export function ZoomPane({ src, name, onClose }: { src: string; name: string; onClose: () => void }) {
  const [zoom, setZoom] = useState(WHOLE);
  const pane = useRef<HTMLDivElement>(null);
  /** Where the pointer went down, until it is let go. */
  const drag = useRef<{ x: number; y: number; from: typeof WHOLE; moved: boolean } | null>(null);
  const dragged = useRef(false);

  const fromMiddle = (event: { clientX: number; clientY: number }) => {
    const box = pane.current!.getBoundingClientRect();
    return {
      x: event.clientX - box.left - box.width / 2,
      y: event.clientY - box.top - box.height / 2,
    };
  };

  useEffect(() => {
    const node = pane.current!;
    // React's own wheel handler cannot keep the page from zooming.
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      const point = fromMiddle(event);
      setZoom((at) => zoomed(at, wheelFactor(event.deltaY, event.ctrlKey), point));
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      if (event.key === "+" || event.key === "=") setZoom((at) => zoomed(at, STEP));
      if (event.key === "-") setZoom((at) => zoomed(at, 1 / STEP));
      if (event.key === "0") setZoom(WHOLE);
    };
    node.addEventListener("wheel", onWheel, { passive: false });
    window.addEventListener("keydown", onKey);
    return () => {
      node.removeEventListener("wheel", onWheel);
      window.removeEventListener("keydown", onKey);
    };
  }, []);

  const closer = zoom.scale > 1;
  return (
    <>
      <div
        ref={pane}
        className="flex min-h-0 flex-1 touch-none items-center justify-center overflow-hidden"
        onPointerDown={(event) => {
          dragged.current = false;
          if (closer && event.button === 0) drag.current = { x: event.clientX, y: event.clientY, from: zoom, moved: false };
        }}
        onPointerMove={(event) => {
          const start = drag.current;
          if (!start) return;
          const [x, y] = [event.clientX - start.x, event.clientY - start.y];
          // A hand shakes a little in a press.
          if (!dragged.current && Math.hypot(x, y) < 4) return;
          if (!dragged.current) pane.current!.setPointerCapture(event.pointerId);
          dragged.current = true;
          setZoom({ ...start.from, x: start.from.x + x, y: start.from.y + y });
        }}
        onPointerUp={() => (drag.current = null)}
        onPointerCancel={() => (drag.current = null)}
        onClick={(event) => {
          if (dragged.current) return;
          if (!(event.target instanceof HTMLImageElement)) onClose();
          else setZoom(closer ? WHOLE : zoomed(zoom, 2.5, fromMiddle(event)));
        }}
      >
        <img
          src={src}
          alt={name}
          draggable={false}
          style={{ transform: `translate(${zoom.x}px, ${zoom.y}px) scale(${zoom.scale})` }}
          className={cn(
            "max-h-full max-w-full rounded-lg object-contain select-none",
            closer ? "cursor-grab active:cursor-grabbing" : "cursor-zoom-in",
            // A drawing is dark lines on nothing.
            src.startsWith("data:image/svg") && "h-full bg-white p-3",
          )}
        />
      </div>
      <div className="flex shrink-0 items-center gap-1 self-center rounded-xl border border-line bg-raised p-1">
        <Button variant="ghost" size="iconSm" aria-label="Smaller" disabled={!closer} onClick={() => setZoom(zoomed(zoom, 1 / STEP))}>
          <Minus />
        </Button>
        <button
          type="button"
          aria-label="Show it whole"
          onClick={() => setZoom(WHOLE)}
          className="w-12 text-center font-mono text-2xs text-muted hover:text-fg"
        >
          {Math.round(zoom.scale * 100)}%
        </button>
        <Button variant="ghost" size="iconSm" aria-label="Larger" onClick={() => setZoom(zoomed(zoom, STEP))}>
          <Plus />
        </Button>
      </div>
    </>
  );
}
