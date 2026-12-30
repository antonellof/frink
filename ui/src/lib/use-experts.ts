import { useEffect, useState, useSyncExternalStore } from "react";
import { ApiError, getJson, routes } from "@/lib/api";
import { offerOf, refusal, type ExpertsView, type Offer } from "@/lib/experts";
import { ExpertsFeed } from "@/lib/experts-feed";

const UNKNOWN: Offer = { state: "unknown" };

/** Whether the served model has experts to show. Asked once a model. */
export function useExpertsOffer(modelId: string | null): Offer {
  const [asked, setAsked] = useState<{ modelId: string | null; offer: Offer }>({
    modelId,
    offer: UNKNOWN,
  });
  useEffect(() => {
    const gone = new AbortController();
    let retry: ReturnType<typeof setTimeout> | undefined;
    const ask = () =>
      getJson<ExpertsView>(routes.adminExperts, { signal: gone.signal }).then(
        (view) => setAsked({ modelId, offer: offerOf(view) }),
        (error: unknown) => {
          if (gone.signal.aborted) return;
          const known = error instanceof ApiError;
          const why = known ? refusal(error) : String(error);
          setAsked({ modelId, offer: { state: "none", why, view: null } });
          // There is a model, so this was the moment and not the server.
          if (modelId && known && (error.status === 0 || error.status >= 500))
            retry = setTimeout(ask, 10_000);
        },
      );
    void ask();
    return () => {
      gone.abort();
      clearTimeout(retry);
    };
  }, [modelId]);
  return asked.modelId === modelId ? asked.offer : UNKNOWN;
}

/** The live view, connected while `on` and while the page can be seen. */
export function useExpertsFeed(on: boolean, modelId: string | null) {
  const [feed] = useState(() => new ExpertsFeed());
  useEffect(() => {
    if (!on) return;
    const follow = () =>
      document.visibilityState === "visible" ? feed.connect() : feed.disconnect();
    follow();
    document.addEventListener("visibilitychange", follow);
    return () => {
      document.removeEventListener("visibilitychange", follow);
      feed.disconnect();
    };
  }, [feed, on, modelId]);
  const state = useSyncExternalStore(feed.subscribe, feed.get);
  return { feed, state };
}

/** Whether a media query holds, now and later. */
export function useMedia(query: string): boolean {
  return useSyncExternalStore(
    (listener) => {
      const media = window.matchMedia(query);
      media.addEventListener("change", listener);
      return () => media.removeEventListener("change", listener);
    },
    () => window.matchMedia(query).matches,
  );
}
