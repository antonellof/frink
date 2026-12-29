// Models: the library. What is on disk, how to get more, which one
// answers, and how to give the memory back.
//
// **Loading is done here AND in the chat header's picker**, and both post
// the same `/admin/models/load` to the same server. The picker is for
// the person mid-conversation; this screen is for the person managing a
// box, who should not have to leave for the chat to switch what is
// running. One `Load` per row and one `Unload` on the loaded one, so
// each row carries exactly the verb that applies to it, and the header
// carries neither.
//
// **Downloads take what is on the clipboard.** One box accepts an
// `owner/repo` identifier, `owner/repo:file-or-glob`, a repo URL or a
// file URL (`lib/hf-source.ts` resolves them); the pattern box beside
// it is the default when none of those names a file. Progress shows
// under the box while a task runs and only then: a task list that
// mostly says "done" is a log, and the Activity screen is the log.
//
// Two more rules this screen exists to respect.
//
// **A rate is shown only when the server calls the task `stable`.** The
// backend runs a rolling-window estimator that refuses to divide until
// it has enough samples, and sends `null` for rate and ETA until then.
// Recomputing either from `bytes_done` deltas on this side would put
// back exactly the "123 GB/s" first-tick flash the estimator exists to
// prevent, so nothing here ever divides.
//
// **A missing control surface is a state, not a crash.** `/admin/*` is
// only present in builds that have it; a 404 renders as a plain
// explanation rather than as a broken table.

import { useCallback, useEffect, useMemo, useState, useSyncExternalStore } from "react";
import {
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  Boxes,
  CloudDownload,
  Eye,
  EyeOff,
  Loader2,
  RefreshCw,
  Search,
  Star,
} from "lucide-react";
import { Link } from "react-router";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import {
  Card,
  CardBody,
  CardFooter,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Field, Input } from "@/components/ui/field";
import { EmptyState, Notice, Skeleton } from "@/components/ui/feedback";
import { Progress } from "@/components/ui/progress";
import { Table, TableScroll, Td, Th, Tr } from "@/components/ui/table";
import { ModelDetails } from "@/components/model-details";
import { Page, PageHeader } from "@/components/page";
import {
  ApiError,
  getJson,
  postJson,
  routes,
  type Inventory,
  type ModelEntry,
  type TaskView,
} from "@/lib/api";
import {
  fmtBytes,
  fmtDuration,
  fmtInt,
  fmtParams,
  fmtRate,
  isNum,
} from "@/lib/format";
import { fileKindOf, loadBody, projectorFor } from "@/lib/model-files";
import { marks, onMarksChange, setMarks, toggled } from "@/lib/model-marks";
import { parseHfSource } from "@/lib/hf-source";
import { cn } from "@/lib/utils";

/** Poll fast while something is moving, slowly when nothing is. */
const BUSY_POLL_MS = 1000;
const IDLE_POLL_MS = 5000;

type Banner = { text: string; tone: "info" | "warn" | "err" } | null;

function StateBadge({
  entry,
  activeId,
}: {
  entry: ModelEntry;
  activeId: string | null | undefined;
}) {
  const state = entry.id === activeId ? "loaded" : (entry.state ?? "available");
  const tone =
    state === "loaded"
      ? "ok"
      : state === "loading"
        ? "warn"
        : state === "error"
          ? "err"
          : "neutral";
  return (
    <Badge tone={tone} title={entry.error || undefined}>
      {state}
    </Badge>
  );
}

function TaskCard({
  task,
  onCancel,
}: {
  task: TaskView;
  onCancel: (id: string) => void;
}) {
  const p = task.progress ?? {};
  const fraction = isNum(p.fraction) ? p.fraction : null;
  const terminal = ["done", "error", "cancelled"].includes(task.status);

  const facts: string[] = [
    `${p.bytes_done ? fmtBytes(p.bytes_done) : "0 B"}${
      isNum(p.bytes_total) ? ` / ${fmtBytes(p.bytes_total)}` : ""
    }`,
  ];
  if (p.state === "stable") {
    // Only here. `warming` means the server declined to estimate, and
    // the honest render of that is the word, not a number.
    facts.push(fmtRate(p.rate_bytes_per_s));
    if (isNum(p.eta_seconds)) facts.push(`ETA ${fmtDuration(p.eta_seconds)}`);
  } else if (task.status === "running") {
    facts.push("measuring rate…");
  }
  if (task.error) facts.push(task.error);

  return (
    <li className="space-y-2 rounded-lg border border-line bg-inset/40 p-3">
      <div className="flex flex-wrap items-center gap-2">
        <span className="min-w-0 flex-1 truncate text-sm font-medium">
          {task.label}
        </span>
        <Badge
          tone={
            task.status === "error"
              ? "err"
              : task.status === "done"
                ? "ok"
                : task.status === "cancelled"
                  ? "neutral"
                  : "strong"
          }
        >
          {task.status}
        </Badge>
        {terminal ? null : (
          <Button
            variant="danger"
            size="sm"
            onClick={() => onCancel(task.task_id)}
          >
            Cancel
          </Button>
        )}
      </div>
      {terminal ? null : <Progress fraction={fraction} label={task.label} />}
      <p className="font-mono text-2xs text-faint">
        {facts.join("  ·  ")}
      </p>
    </li>
  );
}

type SortKey =
  | "id"
  | "quant"
  | "arch"
  | "context_length"
  | "param_count"
  | "size_bytes"
  | "state";

/** Column order for one key; nulls sort last either way. */
function compareBy(key: SortKey, a: ModelEntry, b: ModelEntry): number {
  const av = a[key];
  const bv = b[key];
  if (av == null && bv == null) return 0;
  if (av == null) return 1;
  if (bv == null) return -1;
  if (typeof av === "number" && typeof bv === "number") return av - bv;
  return String(av).localeCompare(String(bv), undefined, {
    numeric: true,
    sensitivity: "base",
  });
}

/** A column header that orders the table; click again to flip. */
function SortTh({
  label,
  column,
  sort,
  onSort,
  numeric,
}: {
  label: string;
  column: SortKey;
  sort: { key: SortKey; dir: "asc" | "desc" };
  onSort: (key: SortKey) => void;
  numeric?: boolean;
}) {
  const active = sort.key === column;
  const Icon = !active ? ArrowUpDown : sort.dir === "asc" ? ArrowUp : ArrowDown;
  return (
    <Th numeric={numeric} aria-sort={active ? (sort.dir === "asc" ? "ascending" : "descending") : "none"}>
      <button
        type="button"
        onClick={() => onSort(column)}
        className={cn(
          "inline-flex items-center gap-1 uppercase hover:text-fg",
          numeric && "flex-row-reverse",
          active && "text-fg",
        )}
      >
        {label}
        <Icon className={cn("size-3", active ? "opacity-100" : "opacity-40")} />
      </button>
    </Th>
  );
}

export function ModelsScreen() {
  const [inventory, setInventory] = useState<Inventory | null>(null);
  const [tasks, setTasks] = useState<TaskView[]>([]);
  const [unsupported, setUnsupported] = useState(false);
  const [banner, setBanner] = useState<Banner>(null);
  const [filter, setFilter] = useState("");
  const [quantFilter, setQuantFilter] = useState("");
  const [archFilter, setArchFilter] = useState("");
  const [sort, setSort] = useState<{ key: SortKey; dir: "asc" | "desc" }>({
    key: "id",
    dir: "asc",
  });
  const [source, setSource] = useState("");
  const [file, setFile] = useState("*Q4_K_M.gguf");
  const [queueing, setQueueing] = useState(false);
  const [loadingId, setLoadingId] = useState<string | null>(null);

  const kept = useSyncExternalStore(onMarksChange, marks);
  const [detailsId, setDetailsId] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const [models, taskList] = await Promise.all([
        getJson<Inventory>(routes.adminModels),
        getJson<{ tasks?: TaskView[] }>(routes.adminTasks),
      ]);
      setInventory(models);
      setTasks(taskList.tasks ?? []);
      setUnsupported(false);
    } catch (error) {
      if (error instanceof ApiError && error.isMissingEndpoint) {
        setUnsupported(true);
      } else {
        setBanner({
          text: `Could not read the control surface: ${(error as Error).message}`,
          tone: "err",
        });
      }
    }
  }, []);

  // Poll fast while something is moving, slowly when nothing is. `busy`
  // is derived from what the last answer said, so the effect re-arms at
  // the other rate the moment a download starts or finishes — no timer
  // is threaded through a ref to make that happen.
  const busy =
    tasks.some((t) => t.status === "queued" || t.status === "running") ||
    (inventory?.models ?? []).some((m) => m.state === "loading");

  useEffect(() => {
    // The lint rule below warns that an effect whose deps include state
    // this effect writes can cascade. That is what a poller IS, and the
    // cascade is bounded: `busy` and `unsupported` are booleans, so the
    // effect re-arms at most twice per real change of situation.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void refresh();
    if (unsupported) return;
    const id = setInterval(refresh, busy ? BUSY_POLL_MS : IDLE_POLL_MS);
    return () => clearInterval(id);
  }, [refresh, busy, unsupported]);

  const act = async (label: string, run: () => Promise<unknown>) => {
    try {
      await run();
      setBanner(null);
    } catch (error) {
      setBanner({
        text: `${label} failed: ${(error as Error).message}`,
        tone: "err",
      });
    }
    await refresh();
  };

  const unloadModel = () =>
    act("Unload", () => postJson(routes.adminModelsUnload));
  // `202 Accepted` means queued, not loaded; the row's state column,
  // polled fast while anything moves, is what says when it landed.
  const loadModel = async (id: string) => {
    setLoadingId(id);
    try {
      await act("Load", () =>
        postJson(routes.adminModelsLoad, loadBody(id, inventory?.models ?? [])),
      );
    } finally {
      setLoadingId(null);
    }
  };
  const cancelTask = (taskId: string) =>
    act("Cancel", () => postJson(routes.adminTaskCancel(taskId)));

  const startDownload = async (event: React.FormEvent) => {
    event.preventDefault();
    const parsed = parseHfSource(source, file);
    if ("error" in parsed) {
      setBanner({ text: parsed.error, tone: "err" });
      return;
    }
    setQueueing(true);
    try {
      // The server resolves a `*` glob against the repo's file list and
      // refuses anything that is not a plain `.gguf` child of the model
      // directory, so no validation is duplicated here.
      await postJson(routes.adminDownload, parsed);
      setBanner({
        text: `Download queued: ${parsed.file} from ${parsed.repo}.`,
        tone: "info",
      });
      await refresh();
    } catch (error) {
      setBanner({
        text: `Download refused: ${(error as Error).message}`,
        tone: "err",
      });
    } finally {
      setQueueing(false);
    }
  };

  const quants = useMemo(
    () =>
      [...new Set((inventory?.models ?? []).map((m) => m.quant).filter(Boolean))].sort() as string[],
    [inventory],
  );
  const archs = useMemo(
    () =>
      [...new Set((inventory?.models ?? []).map((m) => m.arch).filter(Boolean))].sort() as string[],
    [inventory],
  );

  if (unsupported) {
    return (
      <Page>
        <PageHeader
          title="Models"
          description="Inventory, load / unload, and Hugging Face downloads."
        />
        <Card>
          <CardBody>
            <Notice tone="warn">
              Not available in this build. This server answered{" "}
              <code className="font-mono">404</code> for the{" "}
              <code className="font-mono">/admin</code> control surface, so
              model inventory, loading and downloads cannot be driven from
              here. Chat and Activity are unaffected.
            </Notice>
          </CardBody>
        </Card>
      </Page>
    );
  }

  const active = inventory?.active ?? null;
  // Only what is moving, plus the most recent failure so a refused or
  // broken download is not silently a task that vanished.
  const liveTasks = tasks.filter(
    (t) => t.status === "queued" || t.status === "running",
  );
  const lastFailed = tasks.find((t) => t.status === "error") ?? null;
  const details = inventory?.models.find((m) => m.id === detailsId);
  const needle = filter.trim().toLowerCase();
  const visible = (inventory?.models ?? [])
    .filter(
      (m) =>
        (!needle ||
          m.id.toLowerCase().includes(needle) ||
          (m.quant ?? "").toLowerCase().includes(needle) ||
          (m.arch ?? "").toLowerCase().includes(needle)) &&
        (!quantFilter || m.quant === quantFilter) &&
        (!archFilter || m.arch === archFilter),
    )
    .sort((a, b) => {
      const c = compareBy(sort.key, a, b);
      return sort.dir === "asc" ? c : -c;
    });
  const onSort = (key: SortKey) =>
    setSort((s) =>
      s.key === key ? { key, dir: s.dir === "asc" ? "desc" : "asc" } : { key, dir: "asc" },
    );

  return (
    <Page>
      <PageHeader
        title="Models"
        description={
          inventory?.model_dir
            ? `Scanning ${inventory.model_dir}`
            : "What is on disk, Hugging Face downloads, and giving the memory back."
        }
        actions={
          <Button variant="ghost" size="sm" onClick={() => void refresh()}>
            <RefreshCw />
            Refresh
          </Button>
        }
      />

      {banner ? <Notice tone={banner.tone}>{banner.text}</Notice> : null}

      <Card>
        <CardHeader>
          <CardTitle>Download a checkpoint</CardTitle>
        </CardHeader>
        <CardBody>
          <form
            onSubmit={startDownload}
            className="flex flex-wrap items-end gap-3"
          >
            <Field
              label="Hugging Face repo, repo:file, or URL"
              className="min-w-72 flex-1"
              htmlFor="source"
            >
              <Input
                id="source"
                required
                value={source}
                onChange={(e) => setSource(e.target.value)}
                placeholder="unsloth/Llama-3.2-3B-Instruct-GGUF  or  https://huggingface.co/…/resolve/main/x.gguf"
              />
            </Field>
            <Field
              label="File, if not named above"
              className="w-56"
              htmlFor="file"
            >
              <Input
                id="file"
                value={file}
                onChange={(e) => setFile(e.target.value)}
                placeholder="*Q4_K_M.gguf"
              />
            </Field>
            <Button type="submit" variant="primary" disabled={queueing}>
              <CloudDownload />
              Download
            </Button>
          </form>
        </CardBody>
        {liveTasks.length ? (
          <CardBody className="border-t border-line">
            <ul className="space-y-2">
              {liveTasks.map((task) => (
                <TaskCard
                  key={task.task_id}
                  task={task}
                  onCancel={cancelTask}
                />
              ))}
            </ul>
          </CardBody>
        ) : null}
        {lastFailed ? (
          <CardBody className="border-t border-line">
            <Notice tone="err">
              {lastFailed.label} failed: {lastFailed.error ?? "no reason given"}
            </Notice>
          </CardBody>
        ) : null}
        <CardFooter>
          A rate appears only once the server's estimator calls it stable;
          until then the progress line says so instead of guessing. Finished
          tasks are in{" "}
          <Link to="/ui/activity" className="link">
            Activity
          </Link>
          .
        </CardFooter>
      </Card>
      <Card>
        <CardHeader>
          <CardTitle>Inventory</CardTitle>
          {/* The `state` column and the row's own button say which
              checkpoint is loaded; only the empty case needs a badge. */}
          {active ? null : <Badge tone="neutral">nothing loaded</Badge>}
          <span className="flex-1" />
          <select
            value={quantFilter}
            onChange={(e) => setQuantFilter(e.target.value)}
            aria-label="Filter by quant"
            className="h-8 rounded-lg border border-line bg-raised px-2 text-xs text-fg focus:border-fg/30 focus:outline-none"
          >
            <option value="">any quant</option>
            {quants.map((q) => (
              <option key={q} value={q}>
                {q}
              </option>
            ))}
          </select>
          <select
            value={archFilter}
            onChange={(e) => setArchFilter(e.target.value)}
            aria-label="Filter by architecture"
            className="h-8 rounded-lg border border-line bg-raised px-2 text-xs text-fg focus:border-fg/30 focus:outline-none"
          >
            <option value="">any arch</option>
            {archs.map((a) => (
              <option key={a} value={a}>
                {a}
              </option>
            ))}
          </select>
          <div className="relative">
            <Search className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-faint" />
            <Input
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              placeholder="Search by id, quant or arch"
              aria-label="Search models"
              className="h-8 w-56 pl-8 text-xs"
            />
          </div>
        </CardHeader>

        {!inventory ? (
          <CardBody className="space-y-2">
            {[0, 1, 2].map((i) => (
              <Skeleton key={i} className="h-9 w-full" />
            ))}
          </CardBody>
        ) : !inventory.models.length ? (
          <EmptyState
            icon={Boxes}
            title={
              inventory.model_dir
                ? "No .gguf checkpoints in the scanned directory"
                : "No model directory is configured"
            }
          >
            {inventory.model_dir ? (
              <>Download one above, or drop a file into that directory.</>
            ) : (
              <>
                Set <code className="font-mono">FRINK_MODEL_PATH</code> or{" "}
                <code className="font-mono">FRINK_MODEL_DIR</code> and restart
                the server.
              </>
            )}
          </EmptyState>
        ) : !visible.length ? (
          <EmptyState
            icon={Search}
            title={
              filter
                ? `Nothing matches “${filter}”`
                : "Nothing matches these filters"
            }
          />
        ) : (
          <TableScroll>
            <Table>
              <thead>
                <Tr className="hover:bg-transparent">
                  <SortTh label="id" column="id" sort={sort} onSort={onSort} />
                  <SortTh label="quant" column="quant" sort={sort} onSort={onSort} />
                  <SortTh label="arch" column="arch" sort={sort} onSort={onSort} />
                  <SortTh label="context" column="context_length" sort={sort} onSort={onSort} numeric />
                  <SortTh label="params" column="param_count" sort={sort} onSort={onSort} numeric />
                  <SortTh label="on disk" column="size_bytes" sort={sort} onSort={onSort} numeric />
                  <Th numeric>resident</Th>
                  <SortTh label="state" column="state" sort={sort} onSort={onSort} />
                  <Th>
                    <span className="sr-only">actions</span>
                  </Th>
                </Tr>
              </thead>
              <tbody>
                {visible.map((entry) => {
                  const kind = fileKindOf(entry);
                  const projector = projectorFor(entry, inventory.models);
                  return (
                    <Tr key={entry.id}>
                      <Td mono className="max-w-[22rem]">
                        <span className="flex items-center gap-1">
                          {kind === "model" ? (
                            <button
                              type="button"
                              aria-pressed={kept.starred.includes(entry.id)}
                              aria-label={`Star ${entry.id}`}
                              title="Starred models come first in the chat's menu"
                              className="shrink-0 rounded p-0.5 text-faint hover:text-fg aria-pressed:text-fg"
                              onClick={() => setMarks(toggled(marks(), "starred", entry.id))}
                            >
                              <Star className={cn("size-3.5", kept.starred.includes(entry.id) && "fill-current")} />
                            </button>
                          ) : null}
                          <button
                            type="button"
                            title={entry.path}
                            className="truncate text-left hover:underline"
                            onClick={() => setDetailsId(entry.id)}
                          >
                            {entry.id}
                          </button>
                        </span>
                        {kind !== "model" || projector ? (
                          <span
                            className="block truncate font-sans text-2xs text-faint"
                            title={projector ? `Loaded with ${projector.id}` : undefined}
                          >
                            {projector
                              ? "reads images"
                              : kind === "projector"
                                ? "image projector, loaded with its model"
                                : "not a text model"}
                          </span>
                        ) : null}
                      </Td>
                      <Td>{entry.quant || "—"}</Td>
                      <Td>{entry.arch || "—"}</Td>
                      <Td numeric>
                        {isNum(entry.context_length)
                          ? fmtInt(entry.context_length)
                          : "—"}
                      </Td>
                      <Td numeric>{fmtParams(entry.param_count)}</Td>
                      <Td numeric>{fmtBytes(entry.size_bytes)}</Td>
                      {/* `resident_bytes` is null for anything the server
                          cannot measure; that is reported as unknown rather
                          than as the file size, which would be a guess
                          dressed as a measurement. */}
                      <Td numeric>
                        {isNum(entry.resident_bytes)
                          ? fmtBytes(entry.resident_bytes)
                          : "—"}
                      </Td>
                      <Td>
                        <StateBadge entry={entry} activeId={active} />
                      </Td>
                      <Td className="text-right whitespace-nowrap">
                        {kind === "model" && entry.id !== active ? (
                          <Button
                            variant="ghost"
                            size="iconSm"
                            aria-pressed={kept.hidden.includes(entry.id)}
                            aria-label={`Hide ${entry.id} from the chat's menu`}
                            title={
                              kept.hidden.includes(entry.id)
                                ? "Hidden from the chat's menu. Press to show it"
                                : "Hide from the chat's menu"
                            }
                            onClick={() => setMarks(toggled(marks(), "hidden", entry.id))}
                          >
                            {kept.hidden.includes(entry.id) ? <EyeOff /> : <Eye className="opacity-40" />}
                          </Button>
                        ) : null}
                        {entry.id === active ? (
                          <Button
                            variant="default"
                            size="sm"
                            onClick={unloadModel}
                            title="Give the memory back without loading another"
                          >
                            Unload
                          </Button>
                        ) : kind !== "model" ? null : (
                          <Button
                            variant="primary"
                            size="sm"
                            disabled={busy || loadingId !== null}
                            onClick={() => void loadModel(entry.id)}
                            title="Load this checkpoint for every client of this server"
                          >
                            {loadingId === entry.id || entry.state === "loading" ? (
                              <Loader2 className="animate-spin" />
                            ) : null}
                            Load
                          </Button>
                        )}
                      </Td>
                    </Tr>
                  );
                })}
              </tbody>
            </Table>
          </TableScroll>
        )}

        <CardFooter>
          Load swaps the checkpoint for every client of this server; an
          in-flight request finishes on the weights it started on. The
          same switch is in the model menu at the top of{" "}
          <Link to="/ui/chat" className="link">
            Chat
          </Link>
          .
        </CardFooter>
      </Card>
      {details ? (
        <ModelDetails
          entry={details}
          models={inventory?.models ?? []}
          isActive={details.id === active}
          onClose={() => setDetailsId(null)}
        />
      ) : null}
    </Page>
  );
}
