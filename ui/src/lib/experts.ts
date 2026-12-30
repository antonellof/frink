// What `GET /admin/experts` says about a mixture-of-experts model at work,
// kept up to date from its stream, and how it is laid out and worded. No
// drawing and no React here.
import { fmtBytes, fmtInt, fmtRate } from "./format.ts";

export type Held = { bytes: number; layers: [number, string][]; reading: [number, number][] };
export type Counters = { hits: number; misses: number; evictions: number; bytes_read: number };

export type ExpertsView = {
  model: string;
  load_id: number;
  layers: { block: number; experts: number; used: number; uses: number[]; partial: boolean }[];
  placement: { device: string; on_cpu: string | null; shared_memory: boolean } | null;
  file_bytes: number | null;
  store: {
    budget_bytes: number;
    experts_bytes: number;
    counters: Counters;
    held: Held | null;
  } | null;
};

export type EndReason = "swapped" | "unloaded" | "asleep" | "shutdown";

export type ExpertsEvent =
  | ({ type: "view" } & ExpertsView)
  | {
      type: "change";
      at_ms: number;
      uses: [number, number[]][];
      counters: Counters | null;
      held: Held | null;
    }
  | { type: "idle" }
  | { type: "end"; reason: EndReason };

/** Which uses are shown: those since the answer began (or since looking on
 * began, where there is no answer), or all since the model was loaded. */
export type Span = "answer" | "load";

export type Layer = {
  block: number;
  experts: number;
  used: number;
  partial: boolean;
  uses: Float64Array;
  /** `uses` when the answer began. */
  base: Float64Array;
  /** How lit each was when it was last used, and when that was, on the
   * clock of whoever calls. */
  lit: Float64Array;
  litAt: Float64Array;
  /** 1 for an expert in memory. Null when nothing is streamed or known. */
  held: Uint8Array | null;
  reading: Set<number>;
};

export type Activity = {
  view: ExpertsView;
  layers: Layer[];
  counters: Counters | null;
  heldBytes: number | null;
  /** Bytes read by the time of each recent event, oldest first. */
  reads: { at: number; bytes: number }[];
  /** Whether the base was set by an answer, or by the first look. */
  since: "answer" | "look";
  /** Choices were missed since the base was set: nobody was looking. */
  gap: boolean;
};

/** Expert 0 is the lowest bit of the first two digits. */
export function readBitmap(hex: string, experts: number): Uint8Array {
  const held = new Uint8Array(experts);
  for (let e = 0; e < experts; e++) {
    const byte = parseInt(hex.slice((e >> 3) * 2, (e >> 3) * 2 + 2), 16);
    held[e] = (byte >> (e & 7)) & 1;
  }
  return held;
}

function applyHeld(activity: Activity, held: Held) {
  activity.heldBytes = held.bytes;
  for (const layer of activity.layers) layer.reading.clear();
  for (const [l, hex] of held.layers) {
    const layer = activity.layers[l];
    if (layer) layer.held = readBitmap(hex, layer.experts);
  }
  for (const [l, e] of held.reading) activity.layers[l]?.reading.add(e);
}

/** What a stream begins with. After a break in the same load, the answer
 * that was being followed still is. A server that was started again counts its
 * loads from zero again, but then the uses are fewer than before. */
export function begin(view: ExpertsView, now: number, before: Activity | null = null): Activity {
  const goesOn =
    before?.view.load_id === view.load_id &&
    before.view.model === view.model &&
    before.layers.length === view.layers.length &&
    view.layers.every(({ uses }, l) => before.layers[l].uses.every((n, e) => uses[e] >= n));
  const activity: Activity = {
    view,
    layers: view.layers.map((layer, l) => ({
      block: layer.block,
      experts: layer.uses.length,
      used: layer.used,
      partial: layer.partial,
      uses: Float64Array.from(layer.uses),
      base: goesOn ? before.layers[l].base : Float64Array.from(layer.uses),
      lit: new Float64Array(layer.uses.length),
      litAt: new Float64Array(layer.uses.length).fill(-Infinity),
      held: null,
      reading: new Set(),
    })),
    counters: view.store?.counters ?? null,
    heldBytes: null,
    reads: view.store ? [{ at: now, bytes: view.store.counters.bytes_read }] : [],
    since: goesOn ? before.since : "look",
    gap: goesOn && (before.gap || view.layers.some((layer) => layer.partial)),
  };
  if (view.store?.held) applyHeld(activity, view.store.held);
  return activity;
}

/** Takes a change in. */
export function apply(
  activity: Activity,
  change: Extract<ExpertsEvent, { type: "change" }>,
  now: number,
) {
  for (const [l, pairs] of change.uses) {
    const layer = activity.layers[l];
    if (!layer) continue;
    for (let i = 0; i + 1 < pairs.length; i += 2) {
      const [e, uses] = [pairs[i], pairs[i + 1]];
      if (!(e < layer.experts)) continue;
      layer.uses[e] += uses;
      layer.lit[e] = 1 - (1 - faded(layer, e, now)) * (1 - PER_USE) ** uses;
      layer.litAt[e] = now;
    }
  }
  if (change.counters) {
    activity.counters = change.counters;
    activity.reads.push({ at: now, bytes: change.counters.bytes_read });
    while (activity.reads.length > 2 && activity.reads[1].at < now - RATE_MS) activity.reads.shift();
  }
  if (change.held) applyHeld(activity, change.held);
}

/** From here on "this answer" is the one that begins now. */
export function startAnswer(activity: Activity) {
  for (const layer of activity.layers) layer.base = layer.uses.slice();
  activity.since = "answer";
  activity.gap = false;
}

const RATE_MS = 2000;

/** Bytes a second read from disk over the last two seconds. */
export function readRate({ reads }: Activity, now: number): number {
  const last = reads.at(-1);
  // What was known before the window is where it starts from.
  const before = reads.filter((r) => r.at < now - RATE_MS).at(-1) ?? reads[0];
  return last && before ? ((last.bytes - before.bytes) * 1000) / RATE_MS : 0;
}

export function usesOf(layer: Layer, e: number, span: Span): number {
  return layer.uses[e] - (span === "answer" ? layer.base[e] : 0);
}

export function layerTotal(layer: Layer, span: Span): number {
  let sum = 0;
  for (let e = 0; e < layer.experts; e++) sum += usesOf(layer, e, span);
  return sum;
}

/** What one use adds to the light, as a part of what is missing to full. */
const PER_USE = 0.3;
const FADE_MS = 400;
/** After this long the light of a last use cannot be seen. */
export const DARK_MS = 2000;

function faded(layer: Layer, e: number, now: number): number {
  return layer.lit[e] * Math.exp((layer.litAt[e] - now) / FADE_MS);
}

/**
 * How lit an expert is, 0 to 1. A use adds some light, which fades over about
 * a second. So one that is used all the time is steadily bright, one that is
 * used now and then glows, and nothing goes on and off fast.
 */
export function glow(layer: Layer, e: number, now: number): number {
  if (!(now - layer.litAt[e] < DARK_MS)) return 0;
  return Math.sqrt(Math.min(1, faded(layer, e, now)));
}

/** The resting shade, 0 to 1, against the most used of its layer. The root
 * keeps the rarely used apart from the never used. */
export function shade(uses: number, most: number): number {
  return uses > 0 && most > 0 ? Math.sqrt(uses / most) : 0;
}

// ---- Layout ---------------------------------------------------------

export type Row = { layer: number; top: number; height: number; lines: number };
export type Grid = {
  /** Room for the layers' numbers on the left. */
  left: number;
  /** One cell with the space after it. */
  cell: number;
  perLine: number;
  rows: Row[];
  width: number;
  height: number;
};

const LEFT = 30;
const MIN_CELL = 5;
const MAX_CELL = 20;
const ROW_GAP = 4;

/** A row for each layer. One with more experts than fit goes on in lines
 * below, so that nothing scrolls sideways. */
export function layOut(layers: { experts: number }[], width: number): Grid {
  const most = Math.max(1, ...layers.map((l) => l.experts));
  const room = Math.max(MIN_CELL, width - LEFT);
  // Lines of one length, a multiple of 8 where that fits: a short last line
  // would look like experts that are missing.
  const fits = Math.floor(room / MIN_CELL);
  const even = Math.ceil(most / Math.ceil(most / fits) / 8) * 8;
  const perLine = Math.min(most, even <= fits ? even : fits);
  const cell = Math.min(MAX_CELL, Math.max(MIN_CELL, Math.floor(room / perLine)));
  let top = 0;
  const rows = layers.map(({ experts }, layer) => {
    const lines = Math.ceil(experts / perLine);
    const row = { layer, top, height: lines * cell, lines };
    top += row.height + ROW_GAP;
    return row;
  });
  return { left: LEFT, cell, perLine, rows, width, height: Math.max(0, top - ROW_GAP) };
}

export type Cell = { layer: number; expert: number };

export function cellBox(grid: Grid, { layer, expert }: Cell): { x: number; y: number } {
  return {
    x: grid.left + (expert % grid.perLine) * grid.cell,
    y: grid.rows[layer].top + Math.floor(expert / grid.perLine) * grid.cell,
  };
}

/** The cell at a place in the grid, if there is one. */
export function cellAt(
  grid: Grid,
  layers: { experts: number }[],
  x: number,
  y: number,
): Cell | null {
  const row = grid.rows.find((r) => y >= r.top && y < r.top + r.height);
  const column = Math.floor((x - grid.left) / grid.cell);
  if (!row || column < 0 || column >= grid.perLine) return null;
  const expert = Math.floor((y - row.top) / grid.cell) * grid.perLine + column;
  return expert < layers[row.layer].experts ? { layer: row.layer, expert } : null;
}

/** Where a key takes the marked cell, or null for a key that is not ours. */
export function stepCell(layers: { experts: number }[], at: Cell, key: string): Cell | null {
  const last = layers[at.layer].experts - 1;
  const to = {
    ArrowRight: { layer: at.layer, expert: Math.min(last, at.expert + 1) },
    ArrowLeft: { layer: at.layer, expert: Math.max(0, at.expert - 1) },
    ArrowDown: { layer: Math.min(layers.length - 1, at.layer + 1), expert: at.expert },
    ArrowUp: { layer: Math.max(0, at.layer - 1), expert: at.expert },
    Home: { layer: at.layer, expert: 0 },
    End: { layer: at.layer, expert: last },
    PageUp: { layer: 0, expert: at.expert },
    PageDown: { layer: layers.length - 1, expert: at.expert },
  }[key];
  return to ? { ...to, expert: Math.min(to.expert, layers[to.layer].experts - 1) } : null;
}

// ---- Words ----------------------------------------------------------

const times = (n: number) => (n === 1 ? "once" : `${fmtInt(n)} times`);

function percent(part: number, whole: number): string {
  if (part <= 0 || whole <= 0) return "0 %";
  const share = (part / whole) * 100;
  return share < 1 ? "under 1 %" : `${Math.round(share)} %`;
}

/** "Layer 7, expert 23, used 1,204 times, 4 % of this layer, in memory" */
export function cellText(activity: Activity, { layer: l, expert }: Cell, span: Span): string {
  const layer = activity.layers[l];
  const uses = usesOf(layer, expert, span);
  const used = uses > 0 ? `used ${times(uses)}` : "not used";
  const share = uses > 0 ? `, ${percent(uses, layerTotal(layer, span))} of this layer` : "";
  const where = !layer.held
    ? ""
    : layer.held[expert]
      ? ", in memory"
      : layer.reading.has(expert)
        ? ", being read from disk"
        : ", on disk only";
  return `Layer ${layer.block}, expert ${expert}, ${used}${share}${where}`;
}

export type Summary = {
  /** Experts a token uses in each layer: "4", or "4 to 8" where layers differ. */
  perToken: string;
  used: number;
  all: number;
  busiest: { cell: Cell; uses: number }[];
};

export function summary(activity: Activity, span: Span, top = 5): Summary {
  const each = activity.layers.map((l) => l.used);
  const [least, most] = [Math.min(...each), Math.max(...each)];
  let [used, all] = [0, 0];
  const cells: Summary["busiest"] = [];
  activity.layers.forEach((layer, l) => {
    all += layer.experts;
    for (let e = 0; e < layer.experts; e++) {
      const uses = usesOf(layer, e, span);
      if (uses <= 0) continue;
      used++;
      if (cells.length === top && uses <= cells[top - 1].uses) continue;
      cells.push({ cell: { layer: l, expert: e }, uses });
      cells.sort((a, b) => b.uses - a.uses);
      cells.length = Math.min(cells.length, top);
    }
  });
  return { perToken: least === most ? `${most}` : `${least} to ${most}`, used, all, busiest: cells };
}

/** One layer in the table that says in words what the grid shows. */
export function layerRow(layer: Layer, span: Span) {
  let [used, busiest, most] = [0, -1, 0];
  let held = 0;
  for (let e = 0; e < layer.experts; e++) {
    const uses = usesOf(layer, e, span);
    if (uses > 0) used++;
    if (uses > most) [busiest, most] = [e, uses];
    held += layer.held?.[e] ?? 0;
  }
  return { block: layer.block, experts: layer.experts, used, busiest, most, held: layer.held && held };
}

const sentence = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

export type Places = {
  disk: { amount: string; note: string };
  memory: { title: string; lines: string[]; share: number | null };
  cpu: string;
  gpu: string;
  /** The GPU has memory of its own that the server does not report on. */
  gpuMemory: boolean;
  rate: string | null;
};

const DEVICES: Record<string, string> = { metal: "Metal", cuda: "CUDA", rocm: "ROCm", vulkan: "Vulkan" };

/** Where the model's parts are and which processor works on them. */
export function places(activity: Activity, now: number): Places {
  const { view, layers, counters, heldBytes } = activity;
  const { placement, store, file_bytes } = view;
  const onGpu = !!placement && placement.device !== "cpu";
  const shared = !!placement?.shared_memory;
  const device = placement ? (DEVICES[placement.device] ?? placement.device) : "";
  const lines: string[] = [];
  let share: number | null = null;
  if (store) {
    const known = layers.some((l) => l.held);
    const held = layers.reduce((n, l) => n + (l.held?.reduce((a, b) => a + b, 0) ?? 0), 0);
    const all = layers.reduce((n, l) => n + l.experts, 0);
    if (known && heldBytes !== null) {
      share = store.budget_bytes ? Math.min(1, heldBytes / store.budget_bytes) : null;
      lines.push(
        `${fmtInt(held)} of ${fmtInt(all)} experts: ${fmtBytes(heldBytes)} of the ${fmtBytes(store.budget_bytes)} set aside for them`,
      );
    }
    const rest = file_bytes === null ? null : file_bytes - store.experts_bytes;
    lines.push(
      `The other weights${rest && rest > 0 ? `, about ${fmtBytes(rest)},` : ""} are not streamed`,
    );
  } else {
    lines.push(
      file_bytes === null
        ? "The whole model"
        : "The whole model. Where the file is mapped, the system decides which pages are in memory",
    );
  }
  const reads = counters?.bytes_read ?? 0;
  return {
    disk: {
      amount: file_bytes === null ? "" : fmtBytes(file_bytes),
      note: store
        ? `${fmtBytes(reads)} of experts read for answers so far`
        : layers.length > 0
          ? "Experts are not streamed from it"
          : "The model's file",
    },
    memory: { title: shared ? "Memory, one for CPU and GPU" : "Memory", lines, share },
    cpu: !placement
      ? "Not reported"
      : onGpu
        ? placement.on_cpu
          ? sentence(placement.on_cpu)
          : "Computes no layer"
        : "Computes all layers",
    gpu: !placement
      ? "Not reported"
      : onGpu
        ? `Computes ${placement.on_cpu ? "the rest" : "all layers"}, with ${device}`
        : placement.on_cpu
          ? `Not used: ${placement.on_cpu}`
          : "Not used",
    gpuMemory: onGpu && !shared,
    rate: store ? fmtRate(readRate(activity, now)) : null,
  };
}

// ---- Whether there is anything to show ------------------------------

export type Offer =
  | { state: "unknown" }
  | { state: "ready"; view: ExpertsView }
  | { state: "none"; why: string; view: ExpertsView | null };

/** Why the view cannot be opened, for an error of the server. An older
 * server does not know the address, and says so without a JSON body. */
export function refusal(error: { status: number; body: unknown; message: string }): string {
  const typed = (error.body as { error?: { type?: string } } | null)?.error?.type;
  if (typed === "model_not_loaded") return "No model is loaded";
  if (typed === "server_sleeping") return "The server is asleep";
  if (error.status === 404 || error.status === 405) return "This server is too old to show its experts";
  if (error.status === 401 || error.status === 403) return "The server asks for its API key";
  if (error.status === 0) return "The server does not answer";
  return error.message;
}

export function offerOf(view: ExpertsView): Offer {
  return view.layers.length
    ? { state: "ready", view }
    : { state: "none", why: "This model has no experts", view };
}

export const ENDED: Record<EndReason, string> = {
  swapped: "Another model was loaded.",
  unloaded: "The model was unloaded.",
  asleep: "The server went to sleep.",
  shutdown: "The server stopped.",
};

/** Splits a text of server-sent events that arrives in pieces. */
export function eventReader(onEvent: (event: ExpertsEvent) => void): (text: string) => void {
  let buffer = "";
  return (text) => {
    buffer += text;
    for (let end = buffer.indexOf("\n\n"); end !== -1; end = buffer.indexOf("\n\n")) {
      const frame = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      for (const line of frame.split("\n"))
        if (line.startsWith("data:")) onEvent(JSON.parse(line.slice(5)) as ExpertsEvent);
    }
  };
}
