// Models: the ones the server has, and the ones it could have.
//
// The chat's model menu loads through the same route: that one is for the
// middle of a conversation, this page for whoever looks after the machine.

import { Link, useSearchParams } from "react-router";
import { Page, PageHeader } from "@/components/page";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Notice } from "@/components/ui/feedback";
import { Progress } from "@/components/ui/progress";
import type { TaskView } from "@/lib/api";
import { fmtBytes, fmtDuration, fmtRate, isNum } from "@/lib/format";
import { machineLine } from "@/lib/machine";
import { useLibrary } from "@/lib/use-library";
import { cn } from "@/lib/utils";
import { ExploreView } from "@/screens/models/explore-view";
import { LibraryView } from "@/screens/models/library-view";

/** A download or a load under way. */
function TaskRow({ task, onCancel }: { task: TaskView; onCancel: () => void }) {
  const p = task.progress ?? {};
  const facts = [
    `${fmtBytes(p.bytes_done ?? 0)}${isNum(p.bytes_total) ? ` of ${fmtBytes(p.bytes_total)}` : ""}`,
    // The server gives a rate once it has measured one, and nothing here
    // works out its own.
    p.state === "stable" ? fmtRate(p.rate_bytes_per_s) : null,
    p.state === "stable" && isNum(p.eta_seconds) ? `${fmtDuration(p.eta_seconds)} left` : null,
  ].filter(Boolean);
  return (
    <li className="space-y-2 px-4 py-3">
      <div className="flex flex-wrap items-center gap-2">
        <span className="min-w-0 flex-1 truncate text-sm font-medium">{task.label}</span>
        {task.status === "queued" ? <Badge>queued</Badge> : null}
        <span className="text-xs text-muted tabular-nums">{facts.join(" · ")}</span>
        <Button size="sm" onClick={onCancel}>
          Cancel
        </Button>
      </div>
      <Progress fraction={isNum(p.fraction) ? p.fraction : null} label={task.label} />
    </li>
  );
}

const VIEWS = { library: "Your models", explore: "Explore" } as const;
type View = keyof typeof VIEWS;

export function ModelsScreen() {
  const library = useLibrary();
  // In the address, so that a link or a reload opens the same half.
  const [params, setParams] = useSearchParams();
  const view: View = params.get("view") === "explore" ? "explore" : "library";
  const asked = params.get("q") ?? "";
  const show = (next: View) => setParams(next === "explore" ? { view: next } : {}, { replace: true });

  if (library.unsupported)
    return (
      <Page>
        <PageHeader title="Models" />
        <Notice tone="warn">
          This server has no <code className="font-mono">/admin</code> routes, so its models cannot
          be managed from here. Chat works as before.
        </Notice>
      </Page>
    );

  const live = library.tasks.filter((t) => t.status === "queued" || t.status === "running");
  // The newest task, when it broke: a download must not just vanish.
  const failed = library.tasks[0]?.status === "error" ? library.tasks[0] : null;
  const machine = machineLine(library.host);

  return (
    <Page>
      <PageHeader
        title="Models"
        description={machine ? <>The server's machine: {machine}</> : null}
        actions={
          <div role="tablist" aria-label="Models" className="flex rounded-xl border border-line bg-sunken p-1">
            {(Object.keys(VIEWS) as View[]).map((key) => (
              <button
                key={key}
                type="button"
                role="tab"
                aria-selected={view === key}
                onClick={() => show(key)}
                className={cn(
                  "rounded-lg px-4 py-1.5 text-sm transition-colors",
                  view === key ? "bg-inset font-medium text-ink" : "text-muted hover:text-fg",
                )}
              >
                {VIEWS[key]}
              </button>
            ))}
          </div>
        }
      />
      {library.error ? <Notice tone="err">{library.error}</Notice> : null}
      {failed ? (
        <Notice tone="err">
          {failed.label} failed: {failed.error ?? "no reason given"}. See{" "}
          <Link to="/ui/activity" className="link">
            Activity
          </Link>
          .
        </Notice>
      ) : null}
      {live.length ? (
        <Card>
          <ul className="divide-y divide-line">
            {live.map((task) => (
              <TaskRow key={task.task_id} task={task} onCancel={() => void library.cancel(task.task_id)} />
            ))}
          </ul>
        </Card>
      ) : null}
      {view === "explore" ? (
        <ExploreView key={asked} library={library} asked={asked} />
      ) : (
        <LibraryView library={library} onExplore={() => show("explore")} />
      )}
    </Page>
  );
}
