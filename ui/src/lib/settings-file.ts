// Studio's settings as a file, to carry to another browser.
//
// Server addresses and API keys are not in it: a settings file gets shared.

import { parsePrefs, type Prefs } from "./prefs.ts";
import { parseExtra, type Extra } from "./samplers.ts";

/** The sampling settings, whatever else the chat screen keeps with them. */
type Sampling = {
  model: string | null;
  system: string;
  samplers: string;
  extra: Extra;
} & Record<string, unknown>;

const KIND = "frink-studio-settings";

export function settingsFile(prefs: Prefs, sampling: Sampling): string {
  const { model: _model, ...rest } = sampling;
  return `${JSON.stringify({ kind: KIND, version: 1, prefs, sampling: rest }, null, 2)}\n`;
}

/** The settings in a file, over `defaults`; it throws at anything else. */
export function readSettingsFile<T extends Sampling>(
  text: string,
  defaults: T,
): { prefs: Prefs; sampling: T } {
  let file: { kind?: unknown; prefs?: unknown; sampling?: Record<string, unknown> } | null;
  try {
    file = JSON.parse(text);
  } catch {
    file = null;
  }
  if (file?.kind !== KIND) throw new Error("That is not a file of Studio's settings.");
  const sampling: Record<string, unknown> = { ...defaults };
  for (const [key, fallback] of Object.entries(defaults)) {
    const given = file.sampling?.[key];
    // A `null` default is an unset number.
    const fits = fallback === null ? typeof given === "number" : typeof given === typeof fallback;
    if (key !== "model" && fits) sampling[key] = given;
  }
  sampling.extra = parseExtra(sampling.extra);
  return { prefs: parsePrefs(file.prefs), sampling: sampling as T };
}
