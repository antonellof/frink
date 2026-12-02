import { useCallback, useEffect, useState } from "react";
import { AssistantRuntimeProvider } from "@assistant-ui/react";
import * as Popover from "@radix-ui/react-popover";
import { Link, useNavigate, useOutletContext, useParams } from "react-router";
import {
  Brain,
  Check,
  ChevronDown,
  History,
  Loader2,
  Search,
  SlidersHorizontal,
  SquarePen,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Field, Input, Textarea } from "@/components/ui/field";
import { Notice } from "@/components/ui/feedback";
import { Badge } from "@/components/ui/badge";
import {
  ApiError,
  getJson,
  postJson,
  routes,
  type Inventory,
} from "@/lib/api";
import type { HealthState } from "@/lib/use-health";
import { fmtBytes } from "@/lib/format";
import { useLatest } from "@/lib/use-latest";
import { cn } from "@/lib/utils";
import { Thread } from "@/screens/chat/thread";
import {
  DEFAULT_SAMPLING,
  LEGACY_MAX_TOKENS,
  useFrinkRuntime,
  type Sampling,
} from "@/screens/chat/runtime";
import {
  useTranscript,
  type Transcript,
} from "@/screens/chat/persistence";
import { conversationLabel } from "@/lib/conversations";
import { parseReasoningBudget } from "@/lib/sampling-wire";
import {
  effectiveGear,
  parseThinkGears,
  rememberGear,
  thinkToWire,
  type ThinkGears,
} from "@/lib/think-gears";
import { describeAway, RESUME_WINDOW_MS } from "@/lib/entry-state";
import { useTabActivity } from "@/lib/use-tab-activity";

const SETTINGS_KEY = "frink.studio.sampling.v2";
/** The shape whose default `maxTokens` was 512. */
const LEGACY_SETTINGS_KEY = "frink.studio.sampling.v1";

function loadSampling(): Sampling {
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

function saveSampling(value: Sampling) {
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(value));
  } catch {
    /* quota or private browsing — the in-memory settings still apply */
  }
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

function loadThink(): Record<string, string> {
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

function saveThink(value: Record<string, string>) {
  try {
    localStorage.setItem(THINK_KEY, JSON.stringify(value));
  } catch {
    /* quota or private browsing: the in-memory choice still applies */
  }
}

type Loaded = {
  modelId: string | null;
  synthetic: boolean;
  /** The served model's thinking gears; `null` for a non-reasoning one. */
  gears: ThinkGears | null;
  error: string | null;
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
function useServingModel(healthModelId: string | null): [Loaded, () => void] {
  const [state, setState] = useState<Loaded>({
    modelId: null,
    synthetic: false,
    gears: null,
    error: null,
  });
  const [nonce, setNonce] = useState(0);

  useEffect(() => {
    let cancelled = false;
    getJson<{ data?: { id: string; frink_synthetic_weights?: boolean }[] }>(
      routes.models,
    )
      .then((body) => {
        if (cancelled) return;
        const first = body?.data?.[0];
        setState({
          modelId: first?.id ?? null,
          synthetic: !!first?.frink_synthetic_weights,
          gears: parseThinkGears(first),
          error: null,
        });
      })
      .catch((error: Error) => {
        if (cancelled) return;
        setState({
          modelId: null,
          synthetic: false,
          gears: null,
          error: error.message,
        });
      });
    return () => {
      cancelled = true;
    };
  }, [nonce, healthModelId]);

  return [state, useCallback(() => setNonce((n) => n + 1), [])];
}

/** How often the switcher re-reads the inventory while a load is in flight. */
const LOAD_POLL_MS = 1000;

/**
 * Switch the served model without leaving the conversation.
 *
 * A swap is a real server-side action (`POST /admin/models/load`), not a
 * per-request parameter — this server serves one checkpoint at a time.
 * The menu says so rather than implying the next message could pick a
 * different model on its own.
 *
 * The POST answers `202 Accepted` the moment the load task is QUEUED,
 * not when the weights are in: a checkpoint takes seconds to minutes to
 * mmap and probe. So the request's return is not the swap's end. The
 * switcher polls `GET /admin/models`, whose entry for the target reads
 * `loading` while the worker runs and then `loaded` or `error`, and the
 * header shows a spinner with the target's name for the whole of that
 * window — including after the menu is closed, which is where the old
 * version went silent and the header kept naming the previous model.
 */
function ModelSwitcher({
  active,
  onSwitched,
  onLoadingChange,
}: {
  active: string | null;
  onSwitched: () => void;
  /** The id a load is in flight for, or `null` once it has a verdict. */
  onLoadingChange: (id: string | null) => void;
}) {
  const [inventory, setInventory] = useState<Inventory | null>(null);
  const [unsupported, setUnsupported] = useState(false);
  /** The id a load was accepted for, until the server reports a verdict. */
  const [loading, setLoading] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  // Controlled, so that picking an entry closes the menu: the header
  // trigger carries the spinner from there on, and an error re-opens
  // nothing -- it is shown the next time the menu is opened.
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  // The parent disables the composer for the same window; one state,
  // reported outward, so the two cannot disagree about when it ends.
  useEffect(() => onLoadingChange(loading), [loading, onLoadingChange]);
  const needle = query.trim().toLowerCase();
  const visible = (inventory?.models ?? []).filter(
    (m) =>
      !needle ||
      m.id.toLowerCase().includes(needle) ||
      (m.quant ?? "").toLowerCase().includes(needle) ||
      (m.arch ?? "").toLowerCase().includes(needle),
  );

  const refresh = useCallback(() => {
    return getJson<Inventory>(routes.adminModels)
      .then((inv) => {
        setInventory(inv);
        return inv;
      })
      .catch((e) => {
        if (e instanceof ApiError && e.isMissingEndpoint) setUnsupported(true);
        return null;
      });
  }, []);

  // While a load is in flight, the inventory is the source of truth for
  // its outcome: `loading` -> keep waiting, `loaded` -> done, `error` ->
  // the message the server kept for it. Anything else (the entry gone,
  // another client unloaded it) ends the wait without a claim.
  useEffect(() => {
    if (!loading) return;
    let cancelled = false;
    const tick = async () => {
      const inv = await refresh();
      if (cancelled || !inv) return;
      const entry = inv.models.find((m) => m.id === loading);
      if (entry?.state === "loading") return;
      if (entry?.state === "loaded" || inv.active === loading) {
        onSwitched();
      } else if (entry?.state === "error") {
        setError(entry.error ?? `Loading ${loading} failed.`);
      } else {
        setError(`Loading ${loading} ended without a verdict from the server.`);
      }
      setLoading(null);
    };
    void tick();
    const id = setInterval(tick, LOAD_POLL_MS);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [loading, refresh, onSwitched]);

  const swap = async (id: string) => {
    setError(null);
    try {
      await postJson(routes.adminModelsLoad, { id });
      setLoading(id);
      setOpen(false);
    } catch (e) {
      setError((e as Error).message);
    }
  };

  return (
    <Popover.Root
      open={open}
      onOpenChange={(next) => {
        setOpen(next);
        if (next) void refresh();
      }}
    >
      <Popover.Trigger asChild>
        <Button
          variant="default"
          size="sm"
          className="max-w-[16rem]"
          aria-busy={!!loading}
        >
          {loading ? (
            <Loader2 className="size-3.5 shrink-0 animate-spin" />
          ) : null}
          <span className="truncate font-mono text-2xs">
            {loading ?? active ?? "no model loaded"}
          </span>
          <ChevronDown className="text-faint" />
        </Button>
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content
          align="end"
          sideOffset={6}
          collisionPadding={12}
          className="z-50 w-[min(24rem,calc(100vw-1.5rem))] rounded-xl border border-line bg-raised p-1.5 shadow-pop data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:zoom-in-95"
        >
          {unsupported ? (
            <p className="p-2 text-xs text-faint">
              This build has no <code className="font-mono">/admin</code>{" "}
              control surface, so the model cannot be swapped from here.
            </p>
          ) : !inventory ? (
            <p className="p-2 text-xs text-faint">Reading the inventory…</p>
          ) : !inventory.models.length ? (
            <p className="p-2 text-xs text-faint">
              No checkpoints found.{" "}
              <Link to="/ui/models" className="link">
                Download one
              </Link>
              .
            </p>
          ) : (
            <>
              <div className="relative mb-1">
                <Search className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-faint" />
                <input
                  autoFocus
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Search models"
                  aria-label="Search models"
                  className="h-8 w-full rounded-lg border border-line bg-inset pr-2 pl-8 text-xs text-fg placeholder:text-faint focus:border-fg/30 focus:outline-none"
                />
              </div>
              {!visible.length ? (
                <p className="p-2 text-xs text-faint">Nothing matches “{query}”.</p>
              ) : null}
            <ul className="max-h-72 space-y-0.5 overflow-y-auto">
              {visible.map((entry) => {
                const isActive = entry.id === inventory.active;
                // The server's own view, so a load started by another
                // client shows here too, not only one this menu began.
                const isLoading =
                  entry.id === loading || entry.state === "loading";
                return (
                  <li key={entry.id}>
                    <button
                      type="button"
                      disabled={isActive || !!loading || isLoading}
                      onClick={() => swap(entry.id)}
                      className={cn(
                        "flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-left transition-colors",
                        isActive
                          ? "bg-inset font-medium text-fg"
                          : "hover:bg-inset disabled:opacity-50",
                      )}
                    >
                      {isLoading ? (
                        <Loader2 className="size-3.5 shrink-0 animate-spin" />
                      ) : isActive ? (
                        <Check className="size-3.5 shrink-0" />
                      ) : (
                        <span className="size-3.5 shrink-0" />
                      )}
                      <span className="min-w-0 flex-1">
                        <span className="block truncate font-mono text-xs">
                          {entry.id}
                        </span>
                        <span className="block truncate text-2xs text-faint">
                          {isLoading
                            ? "loading…"
                            : [entry.quant, entry.arch, fmtBytes(entry.size_bytes)]
                                .filter(Boolean)
                                .join(" · ")}
                        </span>
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
            </>
          )}
          {error ? (
            <p className="mt-1 rounded-lg bg-err-soft px-2 py-1.5 text-2xs text-err">
              {error}
            </p>
          ) : null}
          <p className="mt-1 border-t border-line px-2 pt-1.5 text-2xs text-faint">
            Loading a checkpoint swaps it for every client of this server. A
            request already in flight finishes on the weights it started on.
          </p>
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
}

/**
 * The think level, one segment per gear the served model advertises,
 * least thinking first. Not drawn at all for a model with no gears: a
 * control that does nothing is worse than none. The server's default
 * gear is marked, and picking it sends nothing (`thinkToWire`).
 */
function ThinkControl({
  gears,
  value,
  onChange,
}: {
  gears: ThinkGears;
  value: string | null;
  onChange: (gear: string) => void;
}) {
  return (
    <div
      role="radiogroup"
      aria-label="Think level"
      title="How much the model thinks before it answers. The options are the ones this checkpoint's chat template has."
      className="inline-flex h-7 items-center rounded-md border border-line bg-raised p-0.5"
    >
      <Brain className="mx-1 size-3.5 shrink-0 text-faint" aria-hidden />
      {gears.supported.map((gear) => {
        const active = gear === value;
        return (
          <button
            key={gear}
            type="button"
            role="radio"
            aria-checked={active}
            onClick={() => onChange(gear)}
            title={gear === gears.defaultGear ? `${gear} (server default)` : gear}
            className={cn(
              "h-full rounded px-2 text-2xs font-medium transition-colors",
              active
                ? "bg-inset text-fg"
                : "text-muted hover:bg-inset/60 hover:text-fg",
            )}
          >
            {gear}
          </button>
        );
      })}
    </div>
  );
}

function SamplingPanel({
  value,
  onChange,
}: {
  value: Sampling;
  onChange: (next: Sampling) => void;
}) {
  const set = <K extends keyof Sampling>(key: K, next: Sampling[K]) =>
    onChange({ ...value, [key]: next });

  return (
    <Popover.Root>
      <Popover.Trigger asChild>
        <Button variant="default" size="sm">
          <SlidersHorizontal />
          <span className="hidden sm:inline">Sampling</span>
        </Button>
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content
          align="end"
          sideOffset={6}
          collisionPadding={12}
          className="z-50 w-[min(24rem,calc(100vw-1.5rem))] space-y-3 rounded-xl border border-line bg-raised p-3 shadow-pop data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:zoom-in-95"
        >
          <div className="grid grid-cols-3 gap-2">
            <Field label="temperature">
              <Input
                type="number"
                min="0"
                max="2"
                step="0.05"
                value={value.temperature}
                onChange={(e) => set("temperature", Number(e.target.value))}
              />
            </Field>
            <Field label="top_p">
              <Input
                type="number"
                min="0"
                max="1"
                step="0.05"
                value={value.topP}
                onChange={(e) => set("topP", Number(e.target.value))}
              />
            </Field>
            <Field label="max_tokens">
              {/* Empty is a value: no cap, the context is the limit. A
                  reasoning model counts its thinking against this
                  number, and a cap that fits an answer rarely fits the
                  thought that precedes it. */}
              <Input
                type="number"
                min="1"
                step="1"
                placeholder="no cap"
                value={value.maxTokens ?? ""}
                onChange={(e) => {
                  const n = Math.round(Number(e.target.value));
                  set("maxTokens", e.target.value === "" || n < 1 ? null : n);
                }}
              />
            </Field>
          </div>
          <p className="text-2xs text-faint">
            With no cap, an answer runs until the model stops or the context
            fills; Stop cancels it on the server. A cap counts thinking too.
          </p>
          <Field
            label="reasoning_budget_tokens"
            hint="Tokens of thinking allowed before the server closes the thought and the answer begins. Empty is unrestricted; 0 skips thinking."
          >
            {/* Empty is unrestricted (llama.cpp's -1, which the box folds
                onto empty). Unlike max_tokens this never cuts the
                answer: once the budget is spent the server forces the
                closing tag and the model answers with whatever is left. */}
            <Input
              type="number"
              min="0"
              step="1"
              placeholder="unrestricted"
              value={value.reasoningBudget ?? ""}
              onChange={(e) =>
                set(
                  "reasoningBudget",
                  parseReasoningBudget(e.target.value, value.reasoningBudget),
                )
              }
            />
          </Field>
          <Field
            label="system prompt"
            hint="Sent as the first message of every request, not stored on the server."
          >
            <Textarea
              rows={3}
              placeholder="You are a helpful assistant."
              value={value.system}
              onChange={(e) => set("system", e.target.value)}
            />
          </Field>
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
}

function ChatInner({
  sampling,
  setSampling,
  gear,
  setGear,
  serving,
  refreshServing,
  stall,
  transport,
  transcript,
}: {
  sampling: Sampling;
  setSampling: (next: Sampling) => void;
  gear: string | null;
  setGear: (gear: string) => void;
  serving: Loaded;
  refreshServing: () => void;
  stall: string | null;
  transport: string | null;
  transcript: Transcript;
}) {
  const disabledReason = serving.modelId
    ? null
    : serving.error
      ? `Could not read ${routes.models}: ${serving.error}`
      : "No model is loaded — pick one from the model menu above before sending.";
  // A load in flight pauses the composer: a message sent now would be
  // answered by whichever checkpoint happened to be in when it landed.
  const [loadingModel, setLoadingModel] = useState<string | null>(null);
  const composerDisabled = loadingModel
    ? `Loading ${loadingModel}… sending resumes when it is in.`
    : disabledReason;

  return (
    <div className="flex h-full min-h-0 flex-col">
      <header className="flex shrink-0 flex-wrap items-center gap-2 border-b border-line bg-raised/70 px-4 py-2.5 backdrop-blur">
        {/* The conversation's own title, as the sidebar names it; the
            library itself is the sidebar, not a menu up here. */}
        <h1 className="min-w-0 max-w-[40%] truncate text-sm font-semibold tracking-tight">
          {transcript.current ? conversationLabel(transcript.current) : "New chat"}
        </h1>
        {serving.synthetic ? (
          <Badge tone="err">synthetic weights</Badge>
        ) : null}
        {transcript.saving ? (
          <span className="text-2xs text-faint">saving…</span>
        ) : null}
        <span className="flex-1" />
        <ModelSwitcher
          active={serving.modelId}
          onSwitched={refreshServing}
          onLoadingChange={setLoadingModel}
        />
        {serving.gears ? (
          <ThinkControl gears={serving.gears} value={gear} onChange={setGear} />
        ) : null}
        <SamplingPanel value={sampling} onChange={setSampling} />
        <Button
          variant="ghost"
          size="sm"
          onClick={transcript.newChat}
          className="md:hidden"
          title="New chat"
        >
          <SquarePen />
        </Button>
      </header>

      {stall ||
      transport ||
      serving.synthetic ||
      disabledReason ||
      transcript.stale ||
      transcript.error ? (
        <div className="shrink-0 space-y-2 border-b border-line bg-raised/40 px-4 py-2.5">
          {transcript.stale ? (
            <Notice>
              <span className="flex flex-wrap items-center gap-x-2 gap-y-1">
                <span>
                  You were away for {describeAway(transcript.stale.awayMs)}, so
                  this is a new chat. Anything idle for over{" "}
                  {Math.round(RESUME_WINDOW_MS / 60_000)} minutes is not picked
                  back up on its own.
                </span>
                <Button
                  variant="default"
                  size="sm"
                  onClick={transcript.resumeStale}
                >
                  <History />
                  <span className="max-w-[14rem] truncate">
                    Reopen {transcript.stale.label}
                  </span>
                </Button>
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={transcript.dismissStale}
                >
                  Dismiss
                </Button>
              </span>
            </Notice>
          ) : null}
          {transcript.error ? (
            <Notice tone="err">
              This conversation is not being saved: {transcript.error} The
              messages on screen are unaffected, and the next change retries.
            </Notice>
          ) : null}
          {disabledReason ? (
            <Notice tone="warn">
              {disabledReason}{" "}
              <Link to="/ui/models" className="underline underline-offset-2">
                Or download one
              </Link>
            </Notice>
          ) : null}
          {serving.synthetic ? (
            <Notice tone="err">
              <code className="font-mono">{serving.modelId}</code> is running on
              synthetic random weights — the output is noise, not a bad model.
            </Notice>
          ) : null}
          {stall ? <Notice tone="warn">{stall}</Notice> : null}
          {transport ? <Notice>{transport}</Notice> : null}
        </div>
      ) : null}

      <div className="min-h-0 flex-1">
        <Thread
          disabledReason={composerDisabled}
          footer={
            <p className="text-center text-2xs text-faint">
              {transcript.mode === "server"
                ? "Transcript is stored on the server, branches included, and survives this browser."
                : transcript.mode === "local"
                  ? (transcript.reason ??
                    "Transcript is stored in this browser only.")
                  : "Checking where this transcript will be stored…"}
            </p>
          }
        />
      </div>
    </div>
  );
}

export function ChatScreen() {
  const health = useOutletContext<HealthState>();
  const navigate = useNavigate();
  // `/ui/chat` is a new chat and `/ui/chat/<id>` is that conversation.
  // The URL is the only place that says which one is open, so the
  // address bar cannot disagree with the screen — see `lib/entry-state`.
  const { conversationId } = useParams();
  const [sampling, setSamplingState] = useState<Sampling>(loadSampling);
  const [serving, refreshServing] = useServingModel(
    health?.health?.model?.id ?? null,
  );
  const [stall, setStall] = useState<string | null>(null);
  const [transport, setTransport] = useState<string | null>(null);

  const [think, setThinkState] = useState<Record<string, string>>(loadThink);
  const gear = effectiveGear(
    serving.gears,
    serving.modelId ? think[serving.modelId] : null,
  );

  const samplingRef = useLatest(sampling);
  const servingRef = useLatest(serving);
  const gearRef = useLatest(gear);

  const setSampling = useCallback((next: Sampling) => {
    setSamplingState(next);
    saveSampling(next);
  }, []);

  const setGear = useCallback(
    (next: string) => {
      const { modelId, gears } = servingRef.current;
      if (!modelId || !gears) return;
      setThinkState((saved) => {
        const updated = rememberGear(saved, modelId, next, gears);
        saveThink(updated);
        return updated;
      });
    },
    [servingRef],
  );

  const runtime = useFrinkRuntime({
    modelId: () => servingRef.current.modelId,
    sampling: () => samplingRef.current,
    think: () => thinkToWire(servingRef.current.gears, gearRef.current),
    // A stream that has gone quiet is not the same as a slow model — the
    // server sends a keep-alive comment every 15 s, so silence on the
    // wire means the connection, not the decode. Said out loud rather
    // than left as a spinner that never resolves; `null` means it
    // recovered, and the banner comes down.
    onStall: (ms) =>
      setStall(
        ms === null
          ? null
          : `No data for ${Math.round(ms / 1000)}s. The generation may still be running — ` +
              "a proxy between you and the server may be buffering text/event-stream. " +
              "Stop cancels it on the server, not just here.",
      ),
    // Recovery is visible rather than silent. The answer is the same
    // one either way — the server kept generating into its replay
    // buffer — but "this is a reconnect" and "this is still the
    // original connection" are different facts about what just
    // happened, and only one of them explains a pause.
    onTransport: (mode) =>
      setTransport(
        mode === "stream"
          ? null
          : mode === "resumed"
            ? "The connection dropped. Reconnected and resumed from the last event received — no tokens repeated, none lost."
            : "Streaming is not getting through, so the rest of this answer is being polled from the server's replay buffer. The generation itself was never interrupted.",
      ),
  });

  // A push moves you somewhere you asked to go; a replace corrects an
  // address that was never a place. Opening a conversation and starting
  // a new chat are the first kind, so Back undoes them. The URL a
  // just-created conversation gets, and the URL a declined entry is put
  // back to, are the second.
  const onRoute = useCallback(
    (id: string | null, opts?: { replace?: boolean }) => {
      navigate(id ? `/ui/chat/${encodeURIComponent(id)}` : "/ui/chat", {
        replace: opts?.replace ?? false,
      });
    },
    [navigate],
  );

  // Above the provider on purpose: the sync loop needs the runtime
  // object itself (export/import/subscribe), not the React context a
  // component under the provider would read.
  const transcript = useTranscript(runtime, {
    model: () => servingRef.current.modelId,
    routeId: conversationId ?? null,
    onRoute,
  });

  // Coming back to a tab that has been away long enough drops to a new
  // chat — but never over the top of work in progress. A running
  // generation or a half-typed message means the tab was left mid-task,
  // and "you were away" is not a reason to throw that out.
  const transcriptRef = useLatest(transcript);
  useTabActivity(
    useCallback(
      (awayMs: number) => {
        if (runtime.thread.getState().isRunning) return;
        if (runtime.thread.composer.getState().text.trim()) return;
        transcriptRef.current.onReturnedAfterAway(awayMs);
      },
      [runtime, transcriptRef],
    ),
  );

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <ChatInner
        sampling={sampling}
        setSampling={setSampling}
        gear={gear}
        setGear={setGear}
        serving={serving}
        refreshServing={refreshServing}
        stall={stall}
        transport={transport}
        transcript={transcript}
      />
    </AssistantRuntimeProvider>
  );
}
