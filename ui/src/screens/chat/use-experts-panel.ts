import { useState } from "react";
import type { Offer } from "@/lib/experts";
import { useMedia } from "@/lib/use-experts";

const OPEN_KEY = "frink.studio.experts";

function wasOpen(): boolean {
  try {
    return localStorage.getItem(OPEN_KEY) === "open";
  } catch {
    return false;
  }
}

/** Whether the panel is open. Beside the chat it is remembered; over it, on
 * a narrow window, it opens only when asked to. */
export function useExpertsPanel(offer: Offer) {
  const beside = useMedia("(min-width: 64rem)");
  const [kept, setKept] = useState(wasOpen);
  const [over, setOver] = useState(false);
  const wanted = beside ? kept : over;
  const setOpen = (open: boolean) => {
    if (!beside) return setOver(open);
    setKept(open);
    try {
      if (open) localStorage.setItem(OPEN_KEY, "open");
      else localStorage.removeItem(OPEN_KEY);
    } catch {
      /* private browsing: it applies until the tab closes */
    }
  };
  return { beside, open: wanted && offer.state === "ready", setOpen };
}
