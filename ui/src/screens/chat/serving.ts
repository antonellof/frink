// What this server is serving right now, and what that model can do.

import { useCallback, useEffect, useRef, useState } from "react";
import { flushSync } from "react-dom";
import { getJson, routes } from "@/lib/api";
import { servedLabel } from "@/lib/model-files";
import { parseThinkGears, type ThinkGears } from "@/lib/think-gears";

export type Serving = {
  /** What a request names. */
  modelId: string | null;
  /** What the person is shown (`servedLabel`). */
  label: string | null;
  synthetic: boolean;
  /** The served model's thinking gears; `null` for a non-reasoning one. */
  gears: ThinkGears | null;
  /** Whether it can be shown an image: it was loaded with a projector. */
  vision: boolean;
  /** Tokens of context a chat has. */
  context: number | null;
  error: string | null;
};

type Props = {
  modalities?: { vision?: boolean };
  model_path?: string;
  default_generation_settings?: { n_ctx?: number };
};

const NOTHING: Serving = {
  modelId: null,
  label: null,
  synthetic: false,
  gears: null,
  vision: false,
  context: null,
  error: null,
};

/**
 * What `/v1/models` says is serving right now, kept current.
 *
 * Re-read whenever `/health` reports a different model, which the shell
 * already polls every five seconds — so no second poller is added, and
 * a model loaded from the Models screen (or by anything else talking to
 * this server) un-gates the composer on its own. Reading it once at
 * mount was survivable when the id was only a label; now that an empty
 * one blocks Send, a stale "no model loaded" would strand the user on a
 * server that is ready.
 */
export function useServingModel(
  healthModelId: string | null,
): [Serving, () => Promise<void>] {
  const [state, setState] = useState<Serving>(NOTHING);
  // An answer that comes after a later question is dropped.
  const asked = useRef(0);

  const read = useCallback(async () => {
    const mine = ++asked.current;
    let next: Serving;
    try {
      const [body, props] = await Promise.all([
        getJson<{ data?: { id: string; frink_synthetic_weights?: boolean }[] }>(routes.models),
        // llama.cpp's own way of saying what a model takes. A server that
        // does not say is taken not to read images, and Studio says so.
        getJson<Props>(routes.props).catch(() => null),
      ]);
      const first = body?.data?.[0];
      next = {
        modelId: first?.id ?? null,
        label: first ? servedLabel(first.id, props?.model_path) : null,
        synthetic: !!first?.frink_synthetic_weights,
        gears: parseThinkGears(first),
        vision: props?.modalities?.vision === true,
        context: props?.default_generation_settings?.n_ctx ?? null,
        error: null,
      };
    } catch (error) {
      next = { ...NOTHING, error: (error as Error).message };
    }
    // On screen before the promise ends: whoever waited for it may ask the
    // new model at once.
    if (mine === asked.current) flushSync(() => setState(next));
  }, []);

  const drop = useCallback(() => void asked.current++, []);

  useEffect(() => {
    void read();
    return drop;
  }, [read, drop, healthModelId]);

  return [state, read];
}
