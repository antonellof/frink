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
// The wire form is the advertised kwargs object, sent verbatim as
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

/**
 * The tooltip for one gear. A `none` on a template with no off switch
 * says what it is, the lowest effort, so it is not read as "thinking
 * off" when the model still thinks at it.
 */
export function gearTitle(gears: ThinkGears, gear: string): string {
  const name =
    gear === "none" && gears.offSwitch === false
      ? "none: lowest effort (model may still think)"
      : gear;
  return gear === gears.defaultGear ? `${name} (server default)` : name;
}

/**
 * The gear the control shows: the saved choice while this model still
 * offers it, else the server's default. A saved gear the model no
 * longer has (another checkpoint loaded under the same id) falls back
 * rather than being sent into a template that does not know it.
 */
export function effectiveGear(
  gears: ThinkGears | null,
  saved: string | null | undefined,
): string | null {
  if (!gears) return null;
  if (saved && gears.supported.includes(saved)) return saved;
  return gears.defaultGear;
}

/** The request fields a think level contributes. */
export type ThinkWire = {
  chat_template_kwargs?: Record<string, unknown>;
};

/**
 * What goes on the request for the chosen gear.
 *
 * Nothing at all when no gear is chosen, when the model has no gears,
 * or when the choice IS the server's default. The default is not sent
 * explicitly, so a request from a user who never touched the control is
 * byte-for-byte the request this app sent before it had one, and the
 * server's own default (which an operator sets with `-rea` or
 * `--chat-template-kwargs`) stays the one that applies. A gear the
 * model does not offer is never sent.
 */
export function thinkToWire(
  gears: ThinkGears | null,
  chosen: string | null | undefined,
): ThinkWire {
  if (!gears || !chosen || chosen === gears.defaultGear) return {};
  const kwargs = gears.kwargs[chosen];
  if (!kwargs) return {};
  return { chat_template_kwargs: { ...kwargs } };
}

/**
 * The saved per-model choices after the user picks `gear` for `model`.
 * Picking the default forgets the choice instead of pinning it, so the
 * model follows the server's default again from then on.
 */
export function rememberGear(
  saved: Record<string, string>,
  model: string,
  gear: string,
  gears: ThinkGears,
): Record<string, string> {
  const next = { ...saved };
  if (gear === gears.defaultGear || !gears.supported.includes(gear)) {
    delete next[model];
  } else {
    next[model] = gear;
  }
  return next;
}
