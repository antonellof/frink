// The think level: which reasoning gear a thinking model runs in.
//
// The gears come from the SERVER, not from a list in this app. At load
// `frink-server` probes each checkpoint's own chat template and states,
// on its `/v1/models` entry, which gears it really has
// (`supported_reasoning_efforts`, least thinking first), which one a
// request with no thinking knob gets (`default_reasoning_effort`), and
// the exact `chat_template_kwargs` that select each one
// (`reasoning_effort_kwargs`). A hardcoded `low`/`medium`/`high` would
// offer gears a Qwen3 does not grade and hide the `off` it does have.
// The CLI's `/think` reads the same three fields (`frink-cli/src/chat.rs`).
//
// The wire form of a gear is the advertised kwargs object, sent verbatim as
// `chat_template_kwargs`. That is the server's client contract: it is
// what the `/v1/models` entry hands out, and no top-level knob is sent
// beside it (a top-level `reasoning_effort` would win over an effort in
// `chat_template_kwargs`, as in llama.cpp). The top-level `reasoning_effort`
// would not do: "off" is two template booleans on Qwen3, and "on" is not
// an effort at all.

/** What `/v1/models` says about one model's thinking. */
export type ThinkGears = {
  /** The gears on offer, least thinking first. Never empty. */
  supported: string[];
  /**
   * The gear a request that says nothing about thinking renders in, or
   * `null` when the server does not name one.
   */
  defaultGear: string | null;
  /** Per gear, the `chat_template_kwargs` object that selects it. */
  kwargs: Record<string, Record<string, unknown>>;
  /**
   * `thinking_off_switch`: whether the template has a switch that
   * renders thinking off. `false` means a `none` gear is only the
   * lowest effort level (Inkling), and the model may still think at it.
   * `null` when the server does not say.
   */
  offSwitch: boolean | null;
};

const isObject = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);

/**
 * Read the gears off one `/v1/models` entry.
 *
 * `null` means "not a reasoning model": the server leaves all three
 * fields off such an entry, and an entry from an older server, or one
 * whose fields do not parse, reads the same way rather than half-built.
 * A gear with no kwargs object is dropped, because there would be
 * nothing to send to select it. An empty kwargs object is kept: an
 * always-thinking family advertises one `on` gear with nothing to send,
 * so the control can name the state it is in.
 */
export function parseThinkGears(entry: unknown): ThinkGears | null {
  if (!isObject(entry)) return null;
  const list = entry.supported_reasoning_efforts;
  const table = entry.reasoning_effort_kwargs;
  if (!Array.isArray(list) || !isObject(table)) return null;
  const kwargs: Record<string, Record<string, unknown>> = {};
  const supported: string[] = [];
  for (const gear of list) {
    if (typeof gear !== "string" || supported.includes(gear)) continue;
    const k = table[gear];
    if (!isObject(k)) continue;
    supported.push(gear);
    kwargs[gear] = k;
  }
  if (!supported.length) return null;
  const d = entry.default_reasoning_effort;
  const defaultGear = typeof d === "string" && supported.includes(d) ? d : null;
  const s = entry.thinking_off_switch;
  const offSwitch = typeof s === "boolean" ? s : null;
  return { supported, defaultGear, kwargs, offSwitch };
}

/** The level that says nothing about thinking. */
export const DEFAULT_LEVEL = "default";

/** One line of the think menu. */
export type ThinkLevel = {
  id: string;
  label: string;
  /** What it amounts to, where that is known. */
  note?: string;
  wire: ThinkWire;
};

/** The request fields a think level contributes. */
export type ThinkWire = {
  chat_template_kwargs?: Record<string, unknown>;
  reasoning_budget_tokens?: number;
};

/**
 * The levels of a template that only knows thinking on: the same tokens of
 * thought llama.cpp's web UI allows under these names. The server ends the
 * thought when they run out.
 */
const BUDGETS = { low: 512, medium: 2048, high: 8192, max: -1 } as const;

const capital = (word: string) => word.charAt(0).toUpperCase() + word.slice(1);

/**
 * What the think menu offers, least thinking first after the default.
 *
 * A template that grades effort has its own levels. One that can only be
 * told to think has levels by budget in place of its `on`.
 */
export function thinkLevels(gears: ThinkGears): ThinkLevel[] {
  const { supported, defaultGear, kwargs, offSwitch } = gears;
  // A copy: the request is edited on its way out.
  const select = (gear: string) =>
    Object.keys(kwargs[gear]).length ? { chat_template_kwargs: { ...kwargs[gear] } } : {};
  const isGraded = supported.some((gear) => !["on", "off", "none"].includes(gear));
  return [
    {
      id: DEFAULT_LEVEL,
      label: "Default",
      note: isGraded && defaultGear ? capital(defaultGear) : "Model default",
      wire: {},
    },
    ...supported.flatMap((gear): ThinkLevel[] =>
      gear === "on" && !isGraded
        ? Object.entries(BUDGETS).map(([id, tokens]) => ({
            id,
            label: capital(id),
            note: tokens < 0 ? "Unlimited" : `Max ${tokens.toLocaleString("en")} tokens`,
            wire: { ...select(gear), reasoning_budget_tokens: tokens },
          }))
        : [
            {
              id: gear,
              label: capital(gear),
              // Inkling's lowest effort is called none, and it still thinks.
              ...(gear === "none" && offSwitch === false ? { note: "May still think" } : {}),
              wire: select(gear),
            },
          ],
    ),
  ];
}

/**
 * The level in force: the saved one while this model still offers it, else
 * the default. A level another checkpoint had under the same id is not sent
 * into a template that does not know it.
 */
export function currentLevel(
  gears: ThinkGears | null,
  saved: string | null | undefined,
): ThinkLevel | null {
  if (!gears) return null;
  const levels = thinkLevels(gears);
  // `on` was a level of its own before there were budgets.
  const id = saved === "on" && !levels.some((level) => level.id === "on") ? "max" : saved;
  return levels.find((level) => level.id === id) ?? levels[0];
}

/** The saved levels by model after `level` is picked for `model`. The
 * default is not saved, so the model follows its server again. */
export function rememberLevel(
  saved: Record<string, string>,
  model: string,
  level: string,
): Record<string, string> {
  const { [model]: _, ...others } = saved;
  return level === DEFAULT_LEVEL ? others : { ...others, [model]: level };
}
