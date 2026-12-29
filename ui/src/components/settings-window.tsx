// Settings: how Studio behaves here, and what a request carries. A window
// over the page, open while the address ends in `#settings`, so it opens
// over a chat without closing it and Back closes it.
//
// Everything is one list of rows, so the search box, the sections and the
// way back to a default are written once.

import { useEffect, useRef, useState, useSyncExternalStore, type ReactNode } from "react";
import * as Dialog from "@radix-ui/react-dialog";
import {
  BookOpen,
  CodeXml,
  Database,
  Download,
  Funnel,
  Keyboard,
  Monitor,
  RotateCcw,
  Settings,
  SlidersVertical,
  Upload,
  X,
} from "lucide-react";
import { ThemeSelect } from "@/components/theme-controls";
import { Button } from "@/components/ui/button";
import { Notice } from "@/components/ui/feedback";
import { Input, Textarea } from "@/components/ui/field";
import { parseToolsJson } from "@/lib/tools";
import { BUILT_IN } from "@/screens/chat/tool-runs";
import { getJson, routes } from "@/lib/api";
import { saveText } from "@/lib/download";
import { TITLE_PROMPT } from "@/lib/chat-title";
import { SUMMARY_REQUEST } from "@/lib/compact";
import { customFields, DEFAULT_PREFS, onPrefsChange, prefs, RANGES, setPrefs, type Prefs } from "@/lib/prefs";
import { SAMPLERS, serverSamplers, type Extra, type Sampler } from "@/lib/samplers";
import { settingsFor } from "@/lib/sampling-wire";
import { readSettingsFile, settingsFile } from "@/lib/settings-file";
import { DOCS_URL } from "@/lib/screens";
import { cn } from "@/lib/utils";
import { DEFAULT_SAMPLING, type Sampling } from "@/screens/chat/runtime";
import { useServingModel } from "@/screens/chat/serving";
import { onSamplingChange, sampling as storedSampling, setSampling as storeSampling } from "@/screens/chat/settings";

const SECTIONS = [
  { id: "general", title: "General", icon: SlidersVertical },
  { id: "display", title: "Display", icon: Monitor },
  { id: "sampling", title: "Sampling & Penalties", icon: Funnel },
  { id: "files", title: "Import/Export", icon: Database },
  { id: "developer", title: "Developer", icon: CodeXml },
] as const;

type SectionId = (typeof SECTIONS)[number]["id"];

type Row = {
  id: string;
  section: SectionId;
  label: string;
  hint: string;
  /** Said instead of the hint, where the value is one to think about. */
  warning?: string;
  /** Beside its label, as a tick is; the others are under theirs. */
  inline?: boolean;
  control: ReactNode;
  /** Back to the default; absent while it is the default. */
  revert?: () => void;
};

function Tick({ id, on, onChange }: { id: string; on: boolean; onChange: (on: boolean) => void }) {
  return (
    <input
      id={id}
      type="checkbox"
      checked={on}
      onChange={(e) => onChange(e.target.checked)}
      className="mt-0.5 size-4 shrink-0 accent-ink"
    />
  );
}

/** A number, or nothing: empty leaves it to the server. */
function NumberBox({
  id,
  value,
  placeholder,
  onChange,
  ...range
}: {
  id: string;
  value: number | null;
  placeholder?: string;
  onChange: (next: number | null) => void;
  min?: number;
  max?: number;
  step?: number;
}) {
  // What is typed, kept while it is not yet a number in range ("0.").
  const [draft, setDraft] = useState<string | null>(null);
  return (
    <Input
      id={id}
      type="number"
      placeholder={placeholder}
      value={draft ?? value ?? ""}
      onBlur={() => setDraft(null)}
      onChange={(e) => {
        setDraft(e.target.value);
        if (e.target.value === "") return onChange(null);
        const n = Number(e.target.value);
        if (n >= (range.min ?? -Infinity) && n <= (range.max ?? Infinity)) onChange(n);
      }}
      {...range}
    />
  );
}

/** The mark on what is not at its default. */
const Changed = ({ what }: { what: string }) => (
  <span title={what} className="relative ml-2 inline-block size-1.5 rounded-full bg-ink align-middle">
    <span className="sr-only">{what}</span>
  </span>
);

function RowView({ row }: { row: Row }) {
  const revert = row.revert ? (
    <Button
      variant="ghost"
      size="iconSm"
      aria-label={`Set ${row.label} back to the default`}
      title="Back to the default"
      className="-my-1 ml-auto"
      onClick={row.revert}
    >
      <RotateCcw />
    </Button>
  ) : null;
  const label = (
    <label htmlFor={row.id} className="text-sm font-medium">
      {row.label}
      {row.revert ? <Changed what="Changed" /> : null}
    </label>
  );
  const hint = (
    <p className={cn("text-xs", row.warning ? "text-warn" : "text-muted")}>{row.warning ?? row.hint}</p>
  );
  if (row.inline)
    return (
      <div className="flex items-start gap-2.5">
        {row.control}
        <div className="min-w-0 space-y-0.5">
          {label}
          {hint}
        </div>
        {revert}
      </div>
    );
  return (
    <div className="space-y-2">
      <div className="flex items-center">
        {label}
        {revert}
      </div>
      {row.control}
      {hint}
    </div>
  );
}

/** Small models write nonsense when it is set high. */
function hotWarning({ temperature, topK, minP }: Sampling): string | undefined {
  if (temperature <= 1.2) return undefined;
  return `Above about 1.2, small models start to write nonsense${
    topK === 0 && minP === 0 ? ", and with top_k and min_p at 0 nothing holds them back" : ""
  }. Most answers are best between 0 and 1.`;
}

const TAB =
  "flex w-full shrink-0 items-center gap-3 rounded-lg px-3 py-2 text-left text-sm whitespace-nowrap max-md:w-auto [&_svg]:size-4 [&_svg]:shrink-0";

export function SettingsWindow({
  section,
  onSection,
  onClose,
  loadedModel,
  onShortcuts,
}: {
  /** The part that is open; `null` while the window is closed. */
  section: string | null;
  onSection: (id: string) => void;
  onClose: () => void;
  loadedModel: string | null;
  onShortcuts: () => void;
}) {
  return (
    <Dialog.Root open={section !== null} onOpenChange={(open) => !open && onClose()}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/40 backdrop-blur-xs data-[state=open]:animate-in data-[state=open]:fade-in-0" />
        <Dialog.Content
          aria-describedby={undefined}
          // The first field is a choice, not a question to answer.
          onOpenAutoFocus={(event) => event.preventDefault()}
          className="fixed top-1/2 left-1/2 z-50 flex h-[calc(100dvh-2rem)] w-[calc(100vw-2rem)] max-w-5xl -translate-x-1/2 -translate-y-1/2 flex-col overflow-hidden rounded-2xl border border-line bg-bg shadow-pop outline-none md:h-[calc(100dvh-4rem)]"
        >
          <div className="flex shrink-0 items-center gap-2 px-6 pt-5 pb-3">
            <Settings className="size-4.5" aria-hidden />
            <Dialog.Title className="flex-1 text-lg font-semibold">Settings</Dialog.Title>
            <Dialog.Close asChild>
              <Button variant="ghost" size="iconSm" aria-label="Close">
                <X />
              </Button>
            </Dialog.Close>
          </div>
          <SettingsBody
            section={SECTIONS.find(({ id }) => id === section)?.id ?? "general"}
            onSection={onSection}
            loadedModel={loadedModel}
            onShortcuts={onShortcuts}
          />
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

function SettingsBody({
  section: current,
  onSection,
  loadedModel,
  onShortcuts,
}: {
  section: SectionId;
  onSection: (id: SectionId) => void;
  loadedModel: string | null;
  onShortcuts: () => void;
}) {
  const [serving] = useServingModel(loadedModel);
  const chosen = useSyncExternalStore(onPrefsChange, prefs);
  const saved = useSyncExternalStore(onSamplingChange, storedSampling);
  // As the chat reads them: another model starts from the defaults.
  const sampling = settingsFor(saved, serving.modelId, DEFAULT_SAMPLING);
  const [server, setServer] = useState<Extra>({});
  const [query, setQuery] = useState("");
  const [said, setSaid] = useState<{ text: string; bad: boolean } | null>(null);
  const picker = useRef<HTMLInputElement>(null);

  useEffect(() => {
    getJson<unknown>(routes.props).then(
      (props) => setServer(serverSamplers(props)),
      () => setServer({}),
    );
  }, [serving.modelId]);

  const setSampling = (next: Partial<Sampling>) => storeSampling({ ...sampling, ...next });

  const toggle = (
    key: "sendOnEnter" | "followAnswer" | "showStats" | "sendThoughts" | "pdfAsImages" | "modelTitles" | "autoCompact" | "makerIcons",
    section: Row["section"],
    label: string,
    hint: string,
  ): Row => ({
    id: key,
    section,
    label,
    hint,
    inline: true,
    control: <Tick id={key} on={chosen[key]} onChange={(on) => setPrefs({ [key]: on })} />,
    revert:
      chosen[key] === DEFAULT_PREFS[key]
        ? undefined
        : () => setPrefs({ [key]: DEFAULT_PREFS[key] }),
  });

  const text = (
    key: "customJson" | "toolsJson" | "customCss" | "titlePrompt" | "summaryPrompt",
    section: Row["section"],
    label: string,
    hint: string,
    placeholder: string,
    error: string | null = null,
  ): Row => ({
    id: key,
    section,
    label,
    hint,
    control: (
      <>
        <Textarea
          id={key}
          rows={4}
          spellCheck={false}
          className={cn("text-xs", !key.endsWith("Prompt") && "font-mono")}
          placeholder={placeholder}
          aria-invalid={!!error}
          value={chosen[key]}
          onChange={(e) => setPrefs({ [key]: e.target.value } as Partial<Prefs>)}
        />
        {error ? (
          <p role="alert" className="mt-1 text-xs text-err">
            Not sent. {error}
          </p>
        ) : null}
      </>
    ),
    revert: chosen[key] ? () => setPrefs({ [key]: "" }) : undefined,
  });

  const amount = (
    key: keyof typeof RANGES,
    section: Row["section"],
    label: string,
    hint: string,
    step: number,
  ): Row => {
    const reset = () => setPrefs({ [key]: DEFAULT_PREFS[key] });
    return {
      id: key,
      section,
      label,
      hint,
      control: (
        <NumberBox
          id={key}
          value={chosen[key]}
          min={RANGES[key].min}
          max={RANGES[key].max === Infinity ? undefined : RANGES[key].max}
          step={step}
          onChange={(n) => (n === null ? reset() : setPrefs({ [key]: n }))}
        />
      ),
      revert: chosen[key] === DEFAULT_PREFS[key] ? undefined : reset,
    };
  };

  const number = (
    key: "temperature" | "topP" | "topK" | "minP" | "maxTokens" | "reasoningBudget",
    section: Row["section"],
    label: string,
    hint: string,
    range: { min: number; max?: number; step: number; placeholder?: string },
    warning?: string,
  ): Row => ({
    id: key,
    section,
    label,
    hint,
    warning,
    control: (
      <NumberBox
        id={key}
        value={sampling[key]}
        onChange={(n) => setSampling({ [key]: n ?? DEFAULT_SAMPLING[key] })}
        {...range}
      />
    ),
    revert:
      sampling[key] === DEFAULT_SAMPLING[key]
        ? undefined
        : () => setSampling({ [key]: DEFAULT_SAMPLING[key] }),
  });

  const sampler = ({ key, what, min, max, step }: Sampler): Row => {
    const { [key]: value, ...others } = sampling.extra;
    return {
      id: key,
      section: "sampling",
      label: key,
      hint: what,
      control: (
        <NumberBox
          id={key}
          value={value ?? null}
          placeholder={key in server ? `${server[key]} (server)` : "server's"}
          onChange={(n) => setSampling({ extra: n === null ? others : { ...others, [key]: n } })}
          min={min}
          max={max}
          step={step}
        />
      ),
      revert: value === undefined ? undefined : () => setSampling({ extra: others }),
    };
  };

  const rows: Row[] = [
    {
      id: "theme",
      section: "general",
      label: "Theme",
      hint: "System follows what your computer is set to.",
      control: <ThemeSelect id="theme" />,
    },
    {
      id: "system",
      section: "general",
      label: "System prompt",
      hint: "The first message of every request. It stays when the model changes.",
      control: (
        <Textarea
          id="system"
          rows={3}
          placeholder="You are a helpful assistant."
          value={sampling.system}
          onChange={(e) => setSampling({ system: e.target.value })}
        />
      ),
      revert: sampling.system ? () => setSampling({ system: "" }) : undefined,
    },
    toggle("sendOnEnter", "general", "Enter sends", "Off, Enter starts a new line and Ctrl or ⌘ with Enter sends."),
    toggle("followAnswer", "display", "Scroll with the answer", "Off, your question stays at the top and the answer grows under it."),
    toggle("modelTitles", "general", "Titles written by the model", "One more short request after the first answer. Off, a chat is named by its first line."),
    text("titlePrompt", "general", "What asks for a title", "{{USER}} and {{ASSISTANT}} stand for the first question and its answer. Empty, Studio's own words are used.", TITLE_PROMPT),
    toggle("autoCompact", "general", "Summarise a full chat", "When an answer leaves the context four fifths full, the older messages are summarised before you go on."),
    text("summaryPrompt", "general", "What asks for a summary", "Sent after the messages to summarise. Empty, Studio's own words are used.", SUMMARY_REQUEST),
    amount("pasteAsFileChars", "general", "Add a long paste as a file", "Past this many characters. 0 always pastes the text.", 500),
    toggle("showStats", "display", "Timings under an answer", "The server's own numbers: tokens, time to the first one, speed."),
    toggle("makerIcons", "display", "Icons of model makers", "Hugging Face serves them, and is told which makers' models you have, not which models. Off, a model has its first letters."),
    text("customCss", "display", "Your own CSS", "Added to this page, in this browser.", ".aui-md { font-size: 17px; }"),
    number("maxTokens", "general", "max_tokens", "The longest answer, its thinking included. Empty, the context is the limit.", { min: 1, step: 1, placeholder: "no cap" }),
    number("reasoningBudget", "general", "reasoning_budget_tokens", "Thinking allowed before the answer has to begin. 0 skips it.", { min: 0, step: 1, placeholder: "unrestricted" }),
    toggle("pdfAsImages", "general", "PDF pages as images", "For models that read images: tables and drawings are seen, and each page fills more of the context. A scanned PDF is always sent this way."),
    amount("pdfDpi", "general", "Sharpness of PDF pages", "Pixels to the inch, 72 to 216, when pages go as images. More shows small print, and makes the saved chat larger: it holds 8 MB in all.", 12),
    toggle("sendThoughts", "general", "Send earlier thoughts back", "The model then sees how it reached its answers, and the context fills faster."),
    number("temperature", "sampling", "temperature", "Higher is more varied. 0 always takes the likeliest token.", { min: 0, max: 2, step: 0.05 }, hotWarning(sampling)),
    number("topK", "sampling", "top_k", "Keeps the k likeliest tokens. 0 keeps all.", { min: 0, step: 1 }),
    number("topP", "sampling", "top_p", "Keeps the likeliest tokens that add up to this.", { min: 0, max: 1, step: 0.05 }),
    number("minP", "sampling", "min_p", "Drops tokens less likely than this share of the best one.", { min: 0, max: 1, step: 0.01 }),
    ...SAMPLERS.map(sampler),
    {
      id: "samplers",
      section: "sampling",
      label: "samplers",
      hint: "The order they run in, separated by semicolons. One left out does not run.",
      control: (
        <Input
          id="samplers"
          className="font-mono text-xs"
          placeholder="penalties;dry;top_n_sigma;top_k;typ_p;top_p;min_p;xtc;temperature"
          value={sampling.samplers}
          onChange={(e) => setSampling({ samplers: e.target.value })}
        />
      ),
      revert: sampling.samplers ? () => setSampling({ samplers: "" }) : undefined,
    },
    text(
      "customJson",
      "developer",
      "Custom fields",
      "A JSON object added to every request, over the settings above. The server ignores a field it does not know.",
      '{"seed": 1}',
      customFields(chosen.customJson).error,
    ),
    amount("mcpSeconds", "developer", "Time limit of a tool server", "Seconds that one call may take. 0 waits as long as it takes.", 10),
    text(
      "toolsJson",
      "developer",
      "Your own tools",
      "A JSON list of tools, each with a name, a description and parameters. Turn them on in the chat's Tools menu. When the model calls one, you type its result.",
      '[{"name": "find_order", "description": "Looks up an order", "parameters": {"type": "object", "properties": {"id": {"type": "string"}}}}]',
      parseToolsJson(chosen.toolsJson, BUILT_IN.map((t) => t.name)).error,
    ),
  ];

  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  const shown = rows.filter((row) => {
    const about = `${SECTIONS.find(({ id }) => id === row.section)?.title} ${row.label} ${row.hint} ${row.id}`.toLowerCase();
    return words.every((word) => about.includes(word));
  });

  const read = async (file: File) => {
    try {
      const next = readSettingsFile(await file.text(), DEFAULT_SAMPLING);
      setPrefs(next.prefs);
      setSampling({ ...next.sampling, model: sampling.model });
      setSaid({
        text: `Settings read from ${file.name}.${
          next.prefs.customCss || next.prefs.customJson || next.prefs.toolsJson
            ? " It brought its own CSS, request fields or tools: look at them under Display and Developer."
            : ""
        }`,
        bad: false,
      });
    } catch (cause) {
      setSaid({ text: cause instanceof Error ? cause.message : String(cause), bad: true });
    }
  };

  const list = (own: Row[]) => own.map((row) => <RowView key={row.id} row={row} />);

  return (
    <div className="flex min-h-0 flex-1 flex-col md:flex-row">
      <nav
        aria-label="Settings"
        className="flex shrink-0 gap-1 overflow-x-auto px-4 pb-2 md:w-60 md:flex-col md:overflow-y-auto md:pt-2 md:pb-4"
      >
        <Input
          type="search"
          aria-label="Search settings"
          placeholder="Search settings"
          className="mb-1 max-md:w-40 max-md:shrink-0"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        {SECTIONS.map(({ id, title, icon: Icon }) => (
          <button
            key={id}
            type="button"
            aria-current={!words.length && id === current ? "page" : undefined}
            onClick={() => {
              setQuery("");
              onSection(id);
            }}
            className={cn(
              TAB,
              !words.length && id === current ? "bg-inset text-fg" : "text-muted hover:bg-inset/50 hover:text-fg",
            )}
          >
            <Icon aria-hidden />
            {title}
            {rows.some((row) => row.section === id && row.revert) ? <Changed what="Has changes" /> : null}
          </button>
        ))}
        <span className="flex-1 max-md:hidden" />
        <a href={DOCS_URL} target="_blank" rel="noreferrer" className={cn(TAB, "text-muted hover:text-fg")}>
          <BookOpen aria-hidden />
          Documentation
        </a>
        <button type="button" onClick={onShortcuts} className={cn(TAB, "text-muted hover:text-fg max-md:hidden")}>
          <Keyboard aria-hidden />
          Keyboard shortcuts
        </button>
      </nav>

      {/* A section starts at its top, not where the last one was left. */}
      <div key={words.length ? "found" : current} className="min-h-0 flex-1 overflow-y-auto px-6 pt-2 pb-8">
        <div className="mx-auto max-w-xl space-y-6">
          {said ? <Notice tone={said.bad ? "err" : undefined}>{said.text}</Notice> : null}
          {words.length ? (
            shown.length ? (
              list(shown)
            ) : (
              <p className="text-sm text-muted">No setting matches that.</p>
            )
          ) : current === "files" ? (
            <>
              <FileAction
                title="Export settings"
                about="A file with everything set here, without server addresses and API keys."
              >
                <Button
                  onClick={() =>
                    saveText("frink-studio-settings.json", settingsFile(chosen, sampling), "application/json")
                  }
                >
                  <Download />
                  Export
                </Button>
              </FileAction>
              <FileAction title="Import settings" about="From a file exported here. It replaces what is set now.">
                <Button onClick={() => picker.current?.click()}>
                  <Upload />
                  Import
                </Button>
              </FileAction>
              <FileAction title="Reset settings" about="Everything here goes back to its default.">
                <Button
                  disabled={!rows.some((row) => row.revert)}
                  onClick={() => {
                    setPrefs(DEFAULT_PREFS);
                    setSampling({ ...DEFAULT_SAMPLING, model: sampling.model });
                  }}
                >
                  <RotateCcw />
                  Reset all
                </Button>
              </FileAction>
              <p className="text-xs text-muted">
                Chats are exported and imported from the menu beside Recent conversations.
              </p>
            </>
          ) : (
            <>
              {current === "sampling" ? (
                <p className="text-xs text-muted">These start again from the defaults when the model changes.</p>
              ) : null}
              {list(shown.filter((row) => row.section === current))}
            </>
          )}
          <input
            ref={picker}
            type="file"
            accept="application/json,.json"
            hidden
            onChange={(e) => {
              const file = e.target.files?.[0];
              e.target.value = "";
              if (file) void read(file);
            }}
          />
        </div>
      </div>
    </div>
  );
}

function FileAction({ title, about, children }: { title: string; about: string; children: ReactNode }) {
  return (
    <section className="space-y-2">
      <h3 className="text-sm font-medium">{title}</h3>
      <p className="text-xs text-muted">{about}</p>
      {children}
    </section>
  );
}
