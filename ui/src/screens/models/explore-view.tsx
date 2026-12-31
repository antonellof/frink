// Explore: models on Hugging Face, with what each would mean on the
// server's machine. The browser asks Hugging Face itself.

import { useMemo, useState } from "react";
import * as Popover from "@radix-ui/react-popover";
import {
  Check,
  ChevronDown,
  CloudDownload,
  ExternalLink,
  Lock,
  Search,
  Sparkles,
  TrendingUp,
  Zap,
} from "lucide-react";
import { SectionTitle } from "@/components/page";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { EmptyState, Notice, Skeleton } from "@/components/ui/feedback";
import { Input } from "@/components/ui/field";
import type { TaskView } from "@/lib/api";
import { fmtBytes, fmtCount, fmtInt, fmtParams, isNum } from "@/lib/format";
import { parseHfSource } from "@/lib/hf-source";
import { HUB_SORTS, isHere, repoPage, type HubRepo, type HubSort, type Quant, type RepoFiles } from "@/lib/hub";
import { bestQuant, picksFor, runsHere } from "@/lib/machine";
import { useRepoFiles, useHubSearch } from "@/lib/use-hub";
import type { Library } from "@/lib/use-library";
import { cn } from "@/lib/utils";
import { FitBar, ModelTile, Picker, Speed } from "@/screens/models/parts";
import { ReadmeButton } from "@/screens/models/readme";

const FIRST = 12;

/** `owner/repo`, or an address on Hugging Face. Words are neither. */
const isLink = (text: string) => /^(https?:\/\/|(www\.)?(huggingface|hf)\.co\/)|^[^\s/]+\/[^\s/]+$/i.test(text);

type State = "here" | "coming" | null;

/** Whether the server has a build, or is fetching it. */
function stateOf(quant: Quant, repo: string, library: Library): State {
  if (isHere(quant, repo, library.inventory?.models ?? [])) return "here";
  return liveTask(library.tasks, repo, quant.files[0]) ? "coming" : null;
}

const liveTask = (tasks: readonly TaskView[], repo: string, file: string) =>
  tasks.find(
    (t) =>
      (t.status === "queued" || t.status === "running") &&
      t.label === `Downloading ${file} from ${repo}`,
  );

function DownloadButton({
  repo,
  quant,
  library,
  primary,
}: {
  repo: HubRepo;
  quant: Quant;
  library: Library;
  primary?: boolean;
}) {
  const [asked, setAsked] = useState(false);
  const state = stateOf(quant, repo.id, library);
  if (state === "here")
    return (
      <span className="inline-flex items-center gap-1 text-xs text-ok">
        <Check className="size-3.5" />
        Downloaded
      </span>
    );
  const free = library.host?.free_disk_bytes;
  const full = isNum(free) && quant.bytes > free;
  return (
    <Button
      size="sm"
      className="min-w-24"
      variant={primary ? "primary" : "default"}
      disabled={asked || state === "coming" || full}
      title={full ? `The disk has ${fmtBytes(free)} free` : `Download ${quant.files.join(", ")}`}
      onClick={async () => {
        setAsked(true);
        await library.download(repo.id, quant.files[0]);
        setAsked(false);
      }}
    >
      <CloudDownload />
      {state === "coming" ? "Downloading" : full ? "Disk full" : fmtBytes(quant.bytes)}
    </Button>
  );
}

const by = (repo: HubRepo) => (
  <a href={repoPage(repo.id)} target="_blank" rel="noreferrer" className="hover:text-fg hover:underline">
    {repo.owner}
    <ExternalLink className="ml-0.5 inline size-3" />
  </a>
);

/** It comes with a draft model. */
const DraftBadge = ({ kind }: { kind: string | null | undefined }) =>
  kind ? (
    <Badge title="The repo has a small draft model too, which makes answers faster: give it to the server with -md">
      <Zap className="size-3" />
      {kind}
    </Badge>
  ) : null;

function PickCard({
  repo,
  quant,
  draft,
  library,
}: {
  repo: HubRepo;
  quant: Quant;
  draft: string | null;
  library: Library;
}) {
  return (
    <Card className="flex flex-col gap-3 p-4">
      <div className="flex items-start gap-3">
        <ModelTile name={repo.name} />
        <div className="min-w-0 flex-1">
          <p className="truncate text-sm font-semibold" title={repo.name}>
            {repo.name}
          </p>
          <p className="truncate text-xs text-faint">{by(repo)}</p>
        </div>
      </div>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
        <Badge tone="strong">{quant.name}</Badge>
        <DraftBadge kind={draft} />
        {isNum(repo.params) ? <span className="text-xs text-muted">{fmtParams(repo.params)}</span> : null}
        <Speed name={repo.name} bytes={quant.bytes} speeds={library.speeds} />
      </div>
      <div className="mt-auto flex flex-wrap items-center justify-between gap-2">
        <FitBar bytes={quant.bytes} host={library.host} />
        <DownloadButton repo={repo} quant={quant} library={library} primary />
      </div>
    </Card>
  );
}

function RepoRow({
  repo,
  files,
  library,
  startOpen,
}: {
  repo: HubRepo;
  files: RepoFiles | undefined;
  library: Library;
  startOpen: boolean;
}) {
  const [open, setOpen] = useState(startOpen);
  const { host, speeds } = library;
  const quants = files?.quants;
  const best = quants ? bestQuant(quants, host) : null;
  const runs = runsHere(repo.arch, host);
  const facts = [
    isNum(repo.downloads) ? `${fmtCount(repo.downloads)} downloads/month` : null,
    isNum(repo.params) ? fmtParams(repo.params) : null,
    quants?.length ? `${quants.length} ${quants.length === 1 ? "build" : "builds"}` : null,
  ].filter(Boolean);
  return (
    <li className="rounded-xl border border-line bg-raised">
      {/* The arrow is the control, for keys and screen readers; the row is a
          larger place to press it. */}
      <div
        className="flex cursor-pointer items-center gap-4 rounded-xl px-4 py-3 hover:bg-inset/50"
        onClick={(event) => {
          if (!(event.target as Element).closest("a, button")) setOpen(!open);
        }}
      >
        <ModelTile name={repo.name} />
        <div className="flex min-w-0 flex-1 flex-wrap items-center gap-x-4 gap-y-2">
          <div className="min-w-48 flex-1">
            <div className="flex flex-wrap items-center gap-2">
              <span className="min-w-0 truncate text-sm font-medium">{repo.name}</span>
              {runs === false ? (
                <Badge tone="warn" title="This version of Frink has no engine for it">
                  {repo.arch} is not supported
                </Badge>
              ) : null}
              <DraftBadge kind={files?.draft} />
              {repo.gated ? (
                <Badge title="Its owner asks you to accept terms on Hugging Face first">
                  <Lock className="size-3" />
                  asks for access
                </Badge>
              ) : null}
            </div>
            <p className="truncate text-xs text-faint">
              {by(repo)} · {facts.join(" · ")}
            </p>
          </div>
          {best && runs !== false ? (
            <>
              <Speed name={repo.name} bytes={best.bytes} speeds={speeds} />
              <FitBar bytes={best.bytes} host={host} />
              <span className="w-16 text-right text-sm tabular-nums">{fmtBytes(best.bytes)}</span>
              <span className="w-28 truncate text-xs text-muted" title={`Best here: ${best.name}`}>
                Best: <span className="font-medium text-fg">{best.name}</span>
              </span>
            </>
          ) : null}
        </div>
        <Button
          variant="ghost"
          size="iconSm"
          aria-expanded={open}
          aria-label={`Builds of ${repo.name}`}
          onClick={() => setOpen(!open)}
        >
          <ChevronDown className={cn("transition-transform", open && "rotate-180")} />
        </Button>
      </div>
      {open ? (
        <div className="border-t border-line px-4 py-2">
          {!quants ? (
            <Skeleton className="my-1 h-8 w-full" />
          ) : !quants.length ? (
            <p className="py-1 text-xs text-faint">
              No build to download here: this repo has no <code className="font-mono">.gguf</code>{" "}
              model with all its files.
            </p>
          ) : (
            <ul className="divide-y divide-line">
              {quants.map((q) => (
                <li key={q.files[0]} className="flex flex-wrap items-center gap-x-4 gap-y-1 py-2">
                  <span className="min-w-32 flex-1 truncate font-mono text-xs" title={q.files.join("\n")}>
                    {q.name}
                    {q === best ? <span className="ml-2 font-sans text-ink">best here</span> : null}
                    {q.files.length > 1 ? (
                      <span className="ml-2 font-sans text-faint">{q.files.length} files</span>
                    ) : null}
                  </span>
                  <Speed name={repo.name} bytes={q.bytes} speeds={speeds} />
                  <FitBar bytes={q.bytes} host={host} />
                  <DownloadButton repo={repo} quant={q} library={library} />
                </li>
              ))}
            </ul>
          )}
          {files?.unread.length ? (
            <p className="py-1 text-xs text-faint">
              Left out, in a format Frink cannot run: {files.unread.join(", ")}.
            </p>
          ) : null}
          <div className="-mx-2">
            <ReadmeButton repo={repo.id} name={repo.name} />
          </div>
        </div>
      ) : null}
    </li>
  );
}

/** The families this server has an engine for. */
function Families({ names, onPick }: { names: readonly string[]; onPick: (name: string) => void }) {
  const [filter, setFilter] = useState("");
  const [open, setOpen] = useState(false);
  const shown = names.filter((n) => n.includes(filter.trim().toLowerCase()));
  return (
    <Popover.Root open={open} onOpenChange={setOpen}>
      <Popover.Trigger asChild>
        <Button variant="ghost" size="sm">
          Supported families
          <ChevronDown />
        </Button>
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content
          align="end"
          sideOffset={8}
          className="z-50 w-80 space-y-2 rounded-xl border border-line bg-raised p-3 shadow-pop"
        >
          <p className="text-xs text-muted">
            {fmtInt(names.length)} families run on this server. Press one to look for its models.
          </p>
          <Input
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="Filter"
            aria-label="Filter the families"
            className="h-8 text-xs"
          />
          <div className="flex max-h-64 flex-wrap gap-1 overflow-y-auto">
            {shown.map((name) => (
              <button
                key={name}
                type="button"
                className="rounded-md border border-line px-1.5 py-0.5 font-mono text-2xs text-muted hover:border-line-strong hover:text-fg"
                onClick={() => {
                  setOpen(false);
                  onPick(name);
                }}
              >
                {name}
              </button>
            ))}
          </div>
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
}

/** A file by its name or a pattern, for a repo the list cannot show. */
function DirectDownload({ repo, file, library }: { repo: string; file: string; library: Library }) {
  const [name, setName] = useState(file);
  return (
    <form
      className="flex flex-wrap items-center gap-2 text-sm"
      onSubmit={(e) => {
        e.preventDefault();
        void library.download(repo, name.trim());
      }}
    >
      <label htmlFor="direct" className="text-muted">
        Or the file that matches
      </label>
      <Input
        id="direct"
        required
        value={name}
        onChange={(e) => setName(e.target.value)}
        className="w-64 font-mono text-xs"
      />
      <Button type="submit">
        <CloudDownload />
        Download
      </Button>
    </form>
  );
}

/** `asked`: what the search was opened with. */
export function ExploreView({ library, asked }: { library: Library; asked: string }) {
  const [text, setText] = useState(asked);
  const [sort, setSort] = useState<HubSort>("downloads");
  const [onlyHere, setOnlyHere] = useState(true);
  const [limit, setLimit] = useState(FIRST);
  const { host } = library;

  const words = text.trim();
  const source = isLink(words) ? parseHfSource(words, "*Q4_K_M.gguf") : null;
  const link = source && "repo" in source ? source : null;
  const { repos, error } = useHubSearch(link ? "" : words, link?.repo ?? null, sort);

  const listed = useMemo(
    () =>
      (repos ?? []).filter(
        (r) => link || (r.writes !== false && (!onlyHere || runsHere(r.arch, host) !== false)),
      ),
    [repos, link, onlyHere, host],
  );
  // Picks look at more than the first rows, and only on the front page.
  const front = !words && sort === "downloads";
  const files = useRepoFiles(listed.slice(0, front ? Math.max(limit, 30) : limit).map((r) => r.id));
  const picks = front ? picksFor(listed, files, host) : [];

  const search = (next: string) => {
    setText(next);
    setLimit(FIRST);
  };

  return (
    <div className="space-y-6">
      <div className="space-y-2">
        <div className="relative">
          <Search className="pointer-events-none absolute top-1/2 left-4 size-4 -translate-y-1/2 text-faint" />
          <Input
            value={text}
            onChange={(e) => search(e.target.value)}
            placeholder="Search Hugging Face for a model, or paste a link"
            aria-label="Search Hugging Face, or paste a link"
            className={cn("h-12 rounded-xl pl-11 text-base", host?.architectures?.length && "pr-44")}
          />
          {host?.architectures?.length ? (
            <span className="absolute top-1/2 right-2 -translate-y-1/2">
              <Families names={host.architectures} onPick={search} />
            </span>
          ) : null}
        </div>
        {source && "error" in source ? <p className="text-xs text-err">{source.error}</p> : null}
        {link ? <DirectDownload key={`${link.repo} ${link.file}`} {...link} library={library} /> : null}
      </div>

      {picks.length ? (
        <section className="space-y-3">
          <SectionTitle icon={Sparkles}>Picks</SectionTitle>
          <div className="grid gap-3 md:grid-cols-2 lg:grid-cols-3">
            {picks.map((p) => (
              <PickCard
                key={p.repo.id}
                {...p}
                draft={files.get(p.repo.id)?.draft ?? null}
                library={library}
              />
            ))}
          </div>
          <p className="text-xs text-faint">
            The largest of the popular models below that run on this machine and fit in its memory.
          </p>
        </section>
      ) : null}

      <section className="space-y-3">
        <SectionTitle
          icon={TrendingUp}
          actions={
            link ? null : (
              <>
                <label className="flex items-center gap-2 text-xs text-muted">
                  <input
                    type="checkbox"
                    checked={onlyHere}
                    onChange={(e) => setOnlyHere(e.target.checked)}
                    className="size-3.5 accent-ink"
                  />
                  Hide unsupported
                </label>
                <Picker label="Order" value={sort} onChange={setSort}>
                  {Object.entries(HUB_SORTS).map(([key, label]) => (
                    <option key={key} value={key}>
                      {label}
                    </option>
                  ))}
                </Picker>
              </>
            )
          }
        >
          {link ? "From the link" : words ? "Results" : `${HUB_SORTS[sort]} on Hugging Face`}
        </SectionTitle>
        {error ? (
          <Notice tone="warn">
            {error} Models can still be downloaded by pasting <code className="font-mono">owner/repo</code>{" "}
            above.
          </Notice>
        ) : !repos ? (
          <div className="space-y-2">
            {[0, 1, 2, 3].map((i) => (
              <Skeleton key={i} className="h-17 w-full rounded-xl" />
            ))}
          </div>
        ) : !listed.length ? (
          <Card>
            <EmptyState icon={Search} title="No model found">
              {repos.length ? "The matches do not write text, or this server cannot run them." : null}
            </EmptyState>
          </Card>
        ) : (
          <ul className="space-y-2">
            {listed.slice(0, limit).map((repo) => (
              <RepoRow
                key={repo.id}
                repo={repo}
                files={files.get(repo.id)}
                library={library}
                startOpen={!!link}
              />
            ))}
          </ul>
        )}
        {listed.length > limit ? (
          <div className="text-center">
            <Button onClick={() => setLimit(limit + FIRST)}>Show more</Button>
          </div>
        ) : null}
        <p className="text-xs text-faint">
          This list comes from Hugging Face, which sees what you type in the search box and nothing
          of your chats.{" "}
          {library.speeds.length
            ? "Speeds are judged by the answers this machine has given."
            : "Speeds appear once a model has answered on this machine."}
        </p>
      </section>
    </div>
  );
}

