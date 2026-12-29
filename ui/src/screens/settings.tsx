// Settings: how Studio behaves here, and what a request carries.
//
// Everything is one list of rows, so the search box, the sections and the
// way back to a default are written once.

import { useEffect, useRef, useState, useSyncExternalStore, type ReactNode } from "react";
import { useOutletContext } from "react-router";
import { Download, RotateCcw, Upload } from "lucide-react";
import { Page, PageHeader } from "@/components/page";
import { ThemeSwitch } from "@/components/theme-switch";
import { Button } from "@/components/ui/button";
import { Card, CardBody, CardHeader, CardTitle } from "@/components/ui/card";
import { Notice } from "@/components/ui/feedback";
import { Input, Textarea } from "@/components/ui/field";
import { parseToolsJson } from "@/lib/tools";
import { BUILT_IN } from "@/screens/chat/tool-runs";
import { getJson, routes } from "@/lib/api";
import { saveText } from "@/lib/download";
import { customFields, DEFAULT_PREFS, onPrefsChange, prefs, setPrefs, type Prefs } from "@/lib/prefs";
import { SAMPLERS, serverSamplers, type Extra, type Sampler } from "@/lib/samplers";
import { settingsFor } from "@/lib/sampling-wire";
import { readSettingsFile, settingsFile } from "@/lib/settings-file";
import type { HealthState } from "@/lib/use-health";
import { DEFAULT_SAMPLING, type Sampling } from "@/screens/chat/runtime";
import { useServingModel } from "@/screens/chat/serving";
import { loadSampling, saveSampling } from "@/screens/chat/settings";

const SECTIONS = ["Chat", "Appearance", "Answers", "Samplers", "Penalties", "Requests"] as const;

type Row = {
  id: string;
  section: (typeof SECTIONS)[number];
  label: string;
  hint: string;
  /** Under the text instead of beside it. */
  wide?: boolean;
  control: ReactNode;
  /** Back to the default; absent while it is the default. */
  revert?: () => void;
};

function Switch({ id, on, onChange }: { id: string; on: boolean; onChange: (on: boolean) => void }) {
  return (
    <input
      id={id}
      type="checkbox"
      role="switch"
      checked={on}
      onChange={(e) => onChange(e.target.checked)}
      className="size-4 accent-ink"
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
      className="w-32"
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

function RowView({ row }: { row: Row }) {
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-t border-line px-4 py-3 first:border-t-0">
      <div className="min-w-48 flex-1">
        <label htmlFor={row.id} className="text-sm">
          {row.label}
        </label>
        <p className="text-xs text-faint">{row.hint}</p>
      </div>
      {row.revert ? (
        <Button
          variant="ghost"
          size="iconSm"
          aria-label={`Set ${row.label} back to the default`}
          title="Back to the default"
          onClick={row.revert}
        >
          <RotateCcw />
        </Button>
      ) : null}
      <div className={row.wide ? "w-full" : undefined}>{row.control}</div>
    </div>
  );
}

export function SettingsScreen() {
  const health = useOutletContext<HealthState>();
  const [serving] = useServingModel(health?.health?.model?.id ?? null);
  const chosen = useSyncExternalStore(onPrefsChange, prefs);
  const [saved, setSaved] = useState<Sampling>(loadSampling);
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

  const setSampling = (next: Partial<Sampling>) => {
    const all = { ...sampling, ...next };
    setSaved(all);
    saveSampling(all);
  };

  const toggle = (
    key: "sendOnEnter" | "followAnswer" | "showStats" | "sendThoughts" | "pdfAsImages" | "modelTitles" | "autoCompact",
    section: Row["section"],
    label: string,
    hint: string,
  ): Row => ({
    id: key,
    section,
    label,
    hint,
    control: <Switch id={key} on={chosen[key]} onChange={(on) => setPrefs({ [key]: on })} />,
    revert:
      chosen[key] === DEFAULT_PREFS[key]
        ? undefined
        : () => setPrefs({ [key]: DEFAULT_PREFS[key] }),
  });

  const text = (
    key: "customJson" | "toolsJson" | "customCss",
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
    wide: true,
    control: (
      <>
        <Textarea
          id={key}
          rows={4}
          spellCheck={false}
          className="font-mono text-xs"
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

  const number = (
    key: "temperature" | "topP" | "topK" | "minP" | "maxTokens" | "reasoningBudget",
    section: Row["section"],
    label: string,
    hint: string,
    range: { min: number; max?: number; step: number; placeholder?: string },
  ): Row => ({
    id: key,
    section,
    label,
    hint,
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

  const sampler = ({ key, group, what, min, max, step }: Sampler): Row => {
    const { [key]: value, ...others } = sampling.extra;
    return {
      id: key,
      section: group,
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
    toggle("sendOnEnter", "Chat", "Enter sends", "Off, Enter starts a new line and Ctrl or ⌘ with Enter sends."),
    toggle("followAnswer", "Chat", "Scroll with the answer", "Off, your question stays at the top and the answer grows under it."),
    toggle("modelTitles", "Chat", "Titles written by the model", "One more short request after the first answer. Off, a chat is named by its first line."),
    toggle("autoCompact", "Chat", "Summarise a full chat", "When an answer leaves the context four fifths full, the older messages are summarised before you go on."),
    {
      id: "pasteAsFileChars",
      section: "Chat",
      label: "Add a long paste as a file",
      hint: "Past this many characters. 0 always pastes the text.",
      control: (
        <NumberBox
          id="pasteAsFileChars"
          value={chosen.pasteAsFileChars}
          min={0}
          step={500}
          onChange={(n) => setPrefs({ pasteAsFileChars: n ?? DEFAULT_PREFS.pasteAsFileChars })}
        />
      ),
      revert:
        chosen.pasteAsFileChars === DEFAULT_PREFS.pasteAsFileChars
          ? undefined
          : () => setPrefs({ pasteAsFileChars: DEFAULT_PREFS.pasteAsFileChars }),
    },
    {
      id: "theme",
      section: "Appearance",
      label: "Theme",
      hint: "Light, dark, or what the system says.",
      control: <ThemeSwitch />,
    },
    toggle("showStats", "Appearance", "Timings under an answer", "The server's own numbers: tokens, time to the first one, speed."),
    text("customCss", "Appearance", "Your own CSS", "Added to this page, in this browser.", ".aui-md { font-size: 17px; }"),
    {
      id: "system",
      section: "Answers",
      label: "System prompt",
      hint: "The first message of every request. It stays when the model changes.",
      wide: true,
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
    number("maxTokens", "Answers", "max_tokens", "The longest answer, its thinking included. Empty, the context is the limit.", { min: 1, step: 1, placeholder: "no cap" }),
    number("reasoningBudget", "Answers", "reasoning_budget_tokens", "Thinking allowed before the answer has to begin. 0 skips it.", { min: 0, step: 1, placeholder: "unrestricted" }),
    toggle("pdfAsImages", "Answers", "PDF pages as images", "For models that read images: tables and drawings are seen, and each page fills more of the context. A scanned PDF is always sent this way."),
    toggle("sendThoughts", "Answers", "Send earlier thoughts back", "The model then sees how it reached its answers, and the context fills faster."),
    number("temperature", "Samplers", "temperature", "Higher is more varied. 0 always takes the likeliest token.", { min: 0, max: 2, step: 0.05 }),
    number("topK", "Samplers", "top_k", "Keeps the k likeliest tokens. 0 keeps all.", { min: 0, step: 1 }),
    number("topP", "Samplers", "top_p", "Keeps the likeliest tokens that add up to this.", { min: 0, max: 1, step: 0.05 }),
    number("minP", "Samplers", "min_p", "Drops tokens less likely than this share of the best one.", { min: 0, max: 1, step: 0.01 }),
    ...SAMPLERS.map(sampler),
    {
      id: "samplers",
      section: "Samplers",
      label: "samplers",
      hint: "The order they run in, separated by semicolons. One left out does not run.",
      wide: true,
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
      "Requests",
      "Custom fields",
      "A JSON object added to every request, over the settings above. The server ignores a field it does not know.",
      '{"seed": 1}',
      customFields(chosen.customJson).error,
    ),
    text(
      "toolsJson",
      "Requests",
      "Your own tools",
      "A JSON list of tools, each with a name, a description and parameters. Turn them on in the chat's Tools menu. When the model calls one, you type its result.",
      '[{"name": "find_order", "description": "Looks up an order", "parameters": {"type": "object", "properties": {"id": {"type": "string"}}}}]',
      parseToolsJson(chosen.toolsJson, BUILT_IN.map((t) => t.name)).error,
    ),
  ];

  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  const shown = rows.filter((row) => {
    const about = `${row.section} ${row.label} ${row.hint} ${row.id}`.toLowerCase();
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
            ? " It brought its own CSS, request fields or tools: look at them below."
            : ""
        }`,
        bad: false,
      });
    } catch (cause) {
      setSaid({ text: cause instanceof Error ? cause.message : String(cause), bad: true });
    }
  };

  return (
    <Page className="max-w-3xl">
      <PageHeader
        title="Settings"
        description="Kept in this browser. Those under Answers, Samplers and Penalties start again when the model changes."
        actions={
          <>
            <Button size="sm" onClick={() => picker.current?.click()}>
              <Upload />
              Import
            </Button>
            <Button
              size="sm"
              title="Without server addresses and API keys"
              onClick={() => saveText("frink-studio-settings.json", settingsFile(chosen, sampling), "application/json")}
            >
              <Download />
              Export
            </Button>
            <Button
              size="sm"
              disabled={!rows.some((row) => row.revert)}
              onClick={() => {
                setPrefs(DEFAULT_PREFS);
                setSampling({ ...DEFAULT_SAMPLING, model: sampling.model });
              }}
            >
              <RotateCcw />
              Reset all
            </Button>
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
          </>
        }
      />
      {said ? <Notice tone={said.bad ? "err" : undefined}>{said.text}</Notice> : null}
      <Input
        type="search"
        aria-label="Search settings"
        placeholder="Search settings"
        value={query}
        onChange={(e) => setQuery(e.target.value)}
      />
      {SECTIONS.map((section) => {
        const own = shown.filter((row) => row.section === section);
        return own.length ? (
          <Card key={section}>
            <CardHeader>
              <CardTitle>{section}</CardTitle>
            </CardHeader>
            <CardBody className="p-0">
              {own.map((row) => (
                <RowView key={row.id} row={row} />
              ))}
            </CardBody>
          </Card>
        ) : null;
      })}
      {shown.length ? null : <p className="text-sm text-muted">No setting matches that.</p>}
    </Page>
  );
}
