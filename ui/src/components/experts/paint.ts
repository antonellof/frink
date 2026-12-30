import {
  cellBox,
  DARK_MS,
  glow,
  shade,
  usesOf,
  type Activity,
  type Cell,
  type Grid,
  type Span,
} from "@/lib/experts";

export type Colours = { fg: string; faint: string; line: string; live: string; bg: string };

export function coloursOf(element: Element): Colours {
  const style = getComputedStyle(element);
  const read = (name: string) => style.getPropertyValue(name).trim();
  return {
    fg: read("--fg"),
    faint: read("--fg-faint"),
    line: read("--border-strong"),
    live: read("--live"),
    bg: read("--bg"),
  };
}

export type Scene = {
  activity: Activity;
  grid: Grid;
  span: Span;
  colours: Colours;
  marked: Cell | null;
  /** False where the reader asked for less motion: nothing lights up. */
  lights: boolean;
};

/** Whether anything in layer `l` is still lit or fading. */
export function isLit({ activity }: Scene, l: number, now: number): boolean {
  let last = -Infinity;
  for (const at of activity.layers[l].litAt) if (at > last) last = at;
  return now - last <= DARK_MS;
}

/** Draws layer `l` afresh. */
export function paintLayer(ctx: CanvasRenderingContext2D, scene: Scene, l: number, now: number) {
  const { activity, grid, span, colours, marked, lights } = scene;
  const layer = activity.layers[l];
  const row = grid.rows[l];
  const size = grid.cell - 1;
  ctx.globalAlpha = 1;
  ctx.clearRect(grid.left - 2, row.top - 2, grid.width, row.height + 3);
  let most = 0;
  for (let e = 0; e < layer.experts; e++) most = Math.max(most, usesOf(layer, e, span));
  for (let e = 0; e < layer.experts; e++) {
    const { x, y } = cellBox(grid, { layer: l, expert: e });
    const rest = shade(usesOf(layer, e, span), most);
    const light = lights ? glow(layer, e, now) : 0;
    if (layer.held && !layer.held[e]) {
      // On disk only: hollow. Being read: its lower half is there.
      ctx.lineWidth = 1;
      ctx.globalAlpha = 0.45 + 0.55 * rest;
      ctx.strokeStyle = colours.faint;
      ctx.strokeRect(x + 0.5, y + 0.5, size - 1, size - 1);
      if (light > 0) {
        ctx.globalAlpha = light;
        ctx.strokeStyle = colours.live;
        ctx.strokeRect(x + 0.5, y + 0.5, size - 1, size - 1);
      }
      if (layer.reading.has(e)) {
        ctx.globalAlpha = 1;
        ctx.fillStyle = colours.live;
        ctx.fillRect(x, y + Math.ceil(size / 2), size, Math.floor(size / 2));
      }
      continue;
    }
    ctx.globalAlpha = 0.13 + 0.55 * rest;
    ctx.fillStyle = colours.fg;
    ctx.fillRect(x, y, size, size);
    if (light > 0) {
      ctx.globalAlpha = light;
      ctx.fillStyle = colours.live;
      ctx.fillRect(x, y, size, size);
    }
  }
  if (marked?.layer === l) {
    const { x, y } = cellBox(grid, marked);
    ctx.globalAlpha = 1;
    ctx.lineWidth = 2;
    ctx.strokeStyle = colours.fg;
    ctx.strokeRect(x - 1, y - 1, size + 2, size + 2);
  }
  ctx.globalAlpha = 1;
}

/** The layers' numbers, as many as fit under each other. */
export function paintNumbers(ctx: CanvasRenderingContext2D, scene: Scene) {
  const { activity, grid, colours } = scene;
  ctx.clearRect(0, 0, grid.left - 2, grid.height + 8);
  ctx.fillStyle = colours.faint;
  ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  let free = 0;
  for (const row of grid.rows) {
    const y = row.top + Math.min(row.height, Math.max(grid.cell, 10)) / 2;
    if (y - 5 < free) continue;
    ctx.fillText(String(activity.layers[row.layer].block), grid.left - 8, Math.max(5, y));
    free = y + 7;
  }
}
