// What this server is serving right now, and what that model can do.

import { useCallback, useEffect, useState } from "react";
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
  error: string | null;
};

const NOTHING: Serving = {
  modelId: null,
  label: null,
  synthetic: false,
  gears: null,
  vision: false,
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
export function useServingModel(healthModelId: string | null): [Serving, () => void] {
  const [state, setState] = useState<Serving>(NOTHING);
  const [nonce, setNonce] = useState(0);

  useEffect(() => {
    let cancelled = false;
    Promise.all([
      getJson<{ data?: { id: string; frink_synthetic_weights?: boolean }[] }>(
        routes.models,
      ),
      // llama.cpp's own way of saying what a model takes. A server that
      // does not say is taken not to read images, and Studio says so.
      getJson<{ modalities?: { vision?: boolean }; model_path?: string }>(routes.props).catch(() => null),
    ])
      .then(([body, props]) => {
        if (cancelled) return;
        const first = body?.data?.[0];
        setState({
          modelId: first?.id ?? null,
          label: first ? servedLabel(first.id, props?.model_path) : null,
          synthetic: !!first?.frink_synthetic_weights,
          gears: parseThinkGears(first),
          vision: props?.modalities?.vision === true,
          error: null,
        });
      })
      .catch((error: Error) => {
        if (cancelled) return;
        setState({ ...NOTHING, error: error.message });
      });
    return () => {
      cancelled = true;
    };
  }, [nonce, healthModelId]);

  return [state, useCallback(() => setNonce((n) => n + 1), [])];
}
