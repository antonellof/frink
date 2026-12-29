import { useState, useSyncExternalStore, type ReactNode } from "react";
import { iconOf, isWide, makerOf } from "@/lib/model-maker";
import { onPrefsChange, prefs } from "@/lib/prefs";
import { cn } from "@/lib/utils";

/** Not asked for again: offline, or an account that is gone. */
const missing = new Set<string>();

/** The picture of a model's maker, or `children` where there is none. */
export function ModelIcon({
  model,
  className,
  children,
}: {
  model: string;
  className?: string;
  children: ReactNode;
}) {
  const { makerIcons } = useSyncExternalStore(onPrefsChange, prefs);
  const [, setFailed] = useState("");
  const maker = makerIcons ? makerOf(model) : null;
  if (!maker || missing.has(maker)) return children;
  return (
    <img
      // Another maker is another picture, not this one until it loads.
      key={maker}
      src={iconOf(maker)}
      alt=""
      loading="lazy"
      referrerPolicy="no-referrer"
      draggable={false}
      onError={() => {
        missing.add(maker);
        setFailed(maker);
      }}
      className={cn("shrink-0 bg-white object-cover", isWide(maker) && "p-0.5", className)}
    />
  );
}
