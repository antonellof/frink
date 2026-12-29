// The chat settings this browser remembers.

import {
  DEFAULT_SAMPLING,
  LEGACY_MAX_TOKENS,
  type Sampling,
} from "@/screens/chat/runtime";

const SETTINGS_KEY = "frink.studio.sampling.v2";
/** The shape whose default `maxTokens` was 512. */
const LEGACY_SETTINGS_KEY = "frink.studio.sampling.v1";

function read(): Sampling {
  try {
    const raw = localStorage.getItem(SETTINGS_KEY);
    if (raw) return { ...DEFAULT_SAMPLING, ...JSON.parse(raw) };
    // A v1 blob was written on every change, so nearly every one of
    // them carries the old default of 512 without the user ever having
    // chosen it. That number is the bug this migration exists for: it
    // is dropped, and any other value is kept as the choice it was.
    const legacy = localStorage.getItem(LEGACY_SETTINGS_KEY);
    if (!legacy) return { ...DEFAULT_SAMPLING };
    const parsed = JSON.parse(legacy) as Partial<Sampling>;
    if (parsed.maxTokens === LEGACY_MAX_TOKENS) delete parsed.maxTokens;
    return { ...DEFAULT_SAMPLING, ...parsed };
  } catch {
    return { ...DEFAULT_SAMPLING };
  }
}

let current: Sampling | null = null;
const listeners = new Set<() => void>();

/** What a request carries. The chat and the Settings window over it read
 * the same one. */
export function sampling(): Sampling {
  return (current ??= read());
}

export function onSamplingChange(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function setSampling(value: Sampling) {
  current = value;
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(value));
  } catch {
    /* quota or private browsing — the in-memory settings still apply */
  }
  for (const listener of listeners) listener();
}

/**
 * The think level picked per model id, `{ [model]: gear }`. Only a
 * gear other than the server's default is stored (`rememberGear`), so
 * a model nobody touched follows whatever its server defaults to.
 * Per model rather than one global value, because gears are per
 * checkpoint: Qwen3's `off`/`on` is not a graded family's
 * `low`/`medium`/`high`.
 */
const THINK_KEY = "frink.studio.think.v1";

export function loadThink(): Record<string, string> {
  try {
    const raw = localStorage.getItem(THINK_KEY);
    const parsed: unknown = raw ? JSON.parse(raw) : null;
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
    return Object.fromEntries(
      Object.entries(parsed).filter(([, v]) => typeof v === "string"),
    ) as Record<string, string>;
  } catch {
    return {};
  }
}

export function saveThink(value: Record<string, string>) {
  try {
    localStorage.setItem(THINK_KEY, JSON.stringify(value));
  } catch {
    /* quota or private browsing: the in-memory choice still applies */
  }
}
