import { useState, type ReactNode } from "react";
import { Table2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Notice } from "@/components/ui/feedback";
import { layerRow, summary, type Activity, type Span } from "@/lib/experts";
import type { ExpertsFeed, FeedState } from "@/lib/experts-feed";
import { fmtInt } from "@/lib/format";
import { useMedia } from "@/lib/use-experts";
import { cn } from "@/lib/utils";
import { ExpertsGrid } from "./grid";
import { ExpertsPlaces } from "./places";

export const WHAT_EXPERTS_ARE =
  "This model holds many small networks, called experts. For every piece of text, each layer uses a few of them and leaves the others out. What sets one apart from another came out of training, and nothing here shows it.";

/** The experts at work, in the panel and on the page of its own. */
export function Experts({
  feed,
  state,
  wide,
}: {
  feed: ExpertsFeed;
  state: FeedState;
  wide: boolean;
}) {
  const [span, setSpan] = useState<Span>("answer");
  const [table, setTable] = useState(false);
  const { activity, note } = state;
  if (!activity) return <p className="text-sm text-muted">{note ?? "Connecting…"}</p>;
  const { perToken, used, all, busiest } = summary(activity, span);
  const missed = span === "load" ? activity.layers.some((l) => l.partial) : activity.gap;
  const streamed = activity.layers.some((l) => l.held);
  const answer = activity.since === "answer" ? "This answer" : "Since you opened this";
  return (
    <div className="space-y-4">
      {note ? <Notice tone="warn">{note}</Notice> : null}
      <ExpertsPlaces activity={activity} at={state.at} wide={wide} />

      <div role="group" aria-label="What to count" className="inline-flex rounded-lg border border-line bg-raised p-0.5">
        {(
          [
            ["answer", answer],
            ["load", "Since the model was loaded"],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            aria-pressed={span === id}
            onClick={() => setSpan(id)}
            className={cn(
              "rounded-md px-2.5 py-1 text-xs",
              span === id ? "bg-inset font-medium text-fg" : "text-muted hover:text-fg",
            )}
          >
            {label}
          </button>
        ))}
      </div>

      <dl className={cn("grid gap-x-6 gap-y-2 text-xs", wide ? "grid-cols-[auto_auto_1fr]" : "grid-cols-2")}>
        <Fact name="Each token uses">
          {perToken} in each of {fmtInt(activity.layers.length)} layers
        </Fact>
        <Fact name="Used so far">
          {fmtInt(used)} of {fmtInt(all)} experts
        </Fact>
        <Fact name="Busiest" className={wide ? "" : "col-span-2"}>
          {busiest.length
            ? busiest
                .map(
                  ({ cell, uses }) =>
                    `layer ${activity.layers[cell.layer].block} expert ${cell.expert} (${fmtInt(uses)})`,
                )
                .join(", ")
            : "none yet"}
        </Fact>
      </dl>

      <ExpertsGrid feed={feed} activity={activity} span={span} />
      <Legend streamed={streamed} />

      <div>
        <Button size="sm" aria-expanded={table} onClick={() => setTable(!table)}>
          <Table2 />
          {table ? "Hide the table" : "Show as a table"}
        </Button>
        {table ? <LayerTable activity={activity} span={span} /> : null}
      </div>

      <div className="space-y-1 text-xs text-faint">
        <p>The counts are the whole server&apos;s: answers written at the same time are counted together.</p>
        {missed ? (
          <p>
            Some choices are missing. Part of the work, such as reading a long prompt on the GPU, is counted only
            while this is open.
          </p>
        ) : null}
      </div>
    </div>
  );
}

function Fact({ name, className, children }: { name: string; className?: string; children: ReactNode }) {
  return (
    <div className={cn("min-w-0", className)}>
      <dt className="text-faint">{name}</dt>
      <dd className="text-fg">{children}</dd>
    </div>
  );
}

function Legend({ streamed }: { streamed: boolean }) {
  const mark = "inline-block size-3 shrink-0";
  // The grid lights nothing then.
  const calm = useMedia("(prefers-reduced-motion: reduce)");
  return (
    <ul aria-label="Legend" className="flex flex-wrap gap-x-4 gap-y-1.5 text-xs text-muted [&_li]:flex [&_li]:items-center [&_li]:gap-1.5">
      {calm ? null : (
        <li>
          <span className={cn(mark, "bg-live")} /> in use now
        </li>
      )}
      <li>
        <span className={cn(mark, "bg-fg/13")} />
        <span className={cn(mark, "-ml-1 bg-fg/40")} />
        <span className={cn(mark, "-ml-1 bg-fg/68")} /> used never, sometimes, often
      </li>
      {streamed ? (
        <>
          <li>
            <span className={cn(mark, "border border-faint")} /> hollow: on disk only
          </li>
          <li>
            <span className={cn(mark, "border border-faint bg-linear-to-t from-live from-50% to-transparent to-50%")} />{" "}
            half full: being read ahead
          </li>
        </>
      ) : null}
    </ul>
  );
}

/** What the grid shows, in words. */
function LayerTable({ activity, span }: { activity: Activity; span: Span }) {
  const streamed = activity.layers.some((l) => l.held);
  const cell = "px-2 py-1 text-right font-mono first:text-left";
  return (
    <div className="mt-2 max-h-96 overflow-auto rounded-lg border border-line">
      <table className="w-full text-xs">
        <thead className="sticky top-0 bg-raised text-faint">
          <tr className="[&_th]:px-2 [&_th]:py-1.5 [&_th]:text-right [&_th]:font-medium [&_th]:first:text-left">
            <th scope="col">Layer</th>
            <th scope="col">Experts used</th>
            <th scope="col">Busiest</th>
            <th scope="col">Its uses</th>
            {streamed ? <th scope="col">In memory</th> : null}
          </tr>
        </thead>
        <tbody>
          {activity.layers.map((layer) => {
            const row = layerRow(layer, span);
            return (
              <tr key={layer.block} className="border-t border-line">
                <th scope="row" className={cn(cell, "font-normal")}>
                  {row.block}
                </th>
                <td className={cell}>
                  {row.used} of {row.experts}
                </td>
                <td className={cell}>{row.busiest < 0 ? "none" : row.busiest}</td>
                <td className={cell}>{fmtInt(row.most)}</td>
                {streamed ? <td className={cell}>{row.held}</td> : null}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
