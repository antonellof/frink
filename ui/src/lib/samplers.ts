// The samplers llama.cpp has beyond temperature, top_k, top_p and min_p.
//
// `key` is the request field. frink drops a field it does not know without
// saying so, and two of its names are not llama-server's, so the names are
// written here once. `props` is what `GET /props` calls the same value.

export type Sampler = {
  key: string;
  props: string;
  group: "Samplers" | "Penalties";
  what: string;
  min: number;
  max?: number;
  step: number;
};

export const SAMPLERS: readonly Sampler[] = [
  { key: "typical_p", props: "typical_p", group: "Samplers", what: "Keeps the tokens that are about as likely as expected. 1 is off.", min: 0, max: 1, step: 0.05 },
  { key: "top_n_sigma", props: "top_n_sigma", group: "Samplers", what: "Keeps the tokens within this many standard deviations of the best one. -1 is off.", min: -1, step: 0.1 },
  { key: "dynatemp_range", props: "dynatemp_range", group: "Samplers", what: "Lets the temperature move this far either way with how sure the model is. 0 is off.", min: 0, step: 0.05 },
  { key: "dynatemp_exponent", props: "dynatemp_exponent", group: "Samplers", what: "How the temperature moves inside that range.", min: 0, step: 0.1 },
  { key: "xtc_probability", props: "xtc_probability", group: "Samplers", what: "The chance of dropping the most likely tokens, for less predictable text. 0 is off.", min: 0, max: 1, step: 0.05 },
  { key: "xtc_threshold", props: "xtc_threshold", group: "Samplers", what: "How likely a token has to be for that. Above 0.5 nothing is dropped.", min: 0, max: 1, step: 0.05 },
  { key: "repetition_penalty", props: "repeat_penalty", group: "Penalties", what: "Makes tokens that were just used less likely. 1 is off.", min: 0, step: 0.05 },
  { key: "presence_penalty", props: "presence_penalty", group: "Penalties", what: "Makes a token that was used at all less likely. 0 is off.", min: -2, max: 2, step: 0.1 },
  { key: "frequency_penalty", props: "frequency_penalty", group: "Penalties", what: "Makes a token less likely each time it is used. 0 is off.", min: -2, max: 2, step: 0.1 },
  { key: "dry_multiplier", props: "dry_multiplier", group: "Penalties", what: "How strongly DRY stops whole phrases from repeating. 0 is off.", min: 0, step: 0.1 },
  { key: "dry_base", props: "dry_base", group: "Penalties", what: "How fast that grows with the length of the phrase.", min: 0, step: 0.05 },
  { key: "dry_allowed_length", props: "dry_allowed_length", group: "Penalties", what: "The longest phrase that may repeat freely, in tokens.", min: 0, step: 1 },
  { key: "dry_penalty_last_n", props: "dry_penalty_last_n", group: "Penalties", what: "How far back DRY looks, in tokens. -1 is the whole context.", min: -1, step: 1 },
];

/** The samplers that were set. One left out is the server's own. */
export type Extra = Record<string, number>;

/** Only fields of the table, and only numbers in range. */
export function parseExtra(value: unknown): Extra {
  const given = (value ?? {}) as Record<string, unknown>;
  const out: Extra = {};
  for (const { key, min, max = Infinity } of SAMPLERS) {
    const n = given[key];
    if (typeof n === "number" && n >= min && n <= max) out[key] = n;
  }
  return out;
}

/** The server's own value of each sampler, as `GET /props` reports them. */
export function serverSamplers(props: unknown): Extra {
  const settings = (props as { default_generation_settings?: { params?: unknown } } | null)
    ?.default_generation_settings;
  const params = (settings?.params ?? {}) as Record<string, unknown>;
  const out: Extra = {};
  for (const { key, props: name } of SAMPLERS) {
    const n = params[name];
    // The server's floats are 32-bit: 0.1 comes as 0.10000000149.
    if (typeof n === "number") out[key] = Number(n.toPrecision(6));
  }
  return out;
}
