// Connect: the snippets that point something else at this server.
//
// Everything here is filled from what is live right now — the model id
// `/v1/models` reports and the base URL this app is configured with —
// rather than from a placeholder the reader has to remember to edit.
// A snippet with `YOUR_MODEL_HERE` in it is a snippet that gets pasted
// with `YOUR_MODEL_HERE` still in it.
//
// One thing NOT taken from the live page: its own origin. Studio is a
// separate app now, so `window.location.origin` is usually a dev server
// or a static host, not the API. See `snippetBase()`.

import { useEffect, useMemo, useState } from "react";
import { ImageIcon, KeyRound } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardBody,
  CardFooter,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { CopyButton } from "@/components/ui/copy-button";
import { Field, Input } from "@/components/ui/field";
import { Page, PageHeader, SectionTitle } from "@/components/page";
import { AgentsCard } from "@/screens/connect/agents-card";
import { McpCard } from "@/screens/connect/mcp-card";
import { StartCard } from "@/screens/connect/start-card";
import {
  apiBase,
  apiKey,
  getJson,
  routes,
  setApiBase,
  setApiKey,
  snippetBase,
} from "@/lib/api";
import {
  imageBase,
  imageServer,
  NO_IMAGE_SERVER,
  setImageServer,
} from "@/lib/image-server";

function Snippet({
  heading,
  note,
  code,
}: {
  heading: string;
  note: string;
  code: string;
}) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>{heading}</CardTitle>
        <span className="flex-1" />
        <CopyButton getText={() => code} label="Copy snippet" showLabel />
      </CardHeader>
      <CardBody className="space-y-2 p-0">
        <p className="px-4 pt-3 text-xs text-faint">{note}</p>
        <pre className="overflow-x-auto px-4 pb-4 font-mono text-code leading-relaxed">
          <code>{code}</code>
        </pre>
      </CardBody>
    </Card>
  );
}

/** The second server Chat's "Create an image" talks to. */
function ImageServerCard() {
  const [saved, setSaved] = useState(imageServer);
  const [draft, setDraft] = useState(saved);
  const [error, setError] = useState<string | null>(null);
  const set = (part: Partial<typeof draft>) => setDraft({ ...draft, ...part });

  return (
    <Card>
      <CardHeader>
        <CardTitle>Image server</CardTitle>
        <span className="flex-1" />
        <span className="font-mono text-2xs text-faint">
          {saved.base ? saved.base : "not set"}
        </span>
      </CardHeader>
      <CardBody>
        <form
          className="flex flex-wrap items-end gap-3"
          onSubmit={(e) => {
            e.preventDefault();
            const base = imageBase(draft.base);
            if (base === null) {
              setError("That is not an http:// or https:// address.");
              return;
            }
            const next = base
              ? { base, key: draft.key.trim(), model: draft.model.trim() }
              : NO_IMAGE_SERVER;
            setImageServer(next);
            setSaved(next);
            setDraft(next);
            setError(null);
          }}
        >
          <Field label="Address" className="min-w-56 flex-1" htmlFor="imagebase">
            <Input
              id="imagebase"
              value={draft.base}
              onChange={(e) => set({ base: e.target.value })}
              placeholder="http://127.0.0.1:8368  (empty = off)"
              className="font-mono text-xs"
            />
          </Field>
          <Field label="API key, if it needs one" className="min-w-40 flex-1" htmlFor="imagekey">
            <Input
              id="imagekey"
              type="password"
              autoComplete="off"
              value={draft.key}
              onChange={(e) => set({ key: e.target.value })}
            />
          </Field>
          <Field label="Model, if it has several" className="min-w-40 flex-1" htmlFor="imagemodel">
            <Input
              id="imagemodel"
              value={draft.model}
              onChange={(e) => set({ model: e.target.value })}
              className="font-mono text-xs"
            />
          </Field>
          <Button type="submit" variant="primary">
            <ImageIcon />
            Save
          </Button>
        </form>
        {error ? (
          <p role="alert" className="mt-2 text-xs text-err">
            {error}
          </p>
        ) : null}
      </CardBody>
      <CardFooter className="space-y-1">
        <p>
          frink generates text, not images. With another server that has OpenAI's{" "}
          <code className="font-mono">/v1/images/generations</code>, Chat's Image button can create
          pictures. For stable-diffusion.cpp:
        </p>
        <pre className="overflow-x-auto font-mono text-2xs">
          <code>
            sd-server -m model.gguf --listen-port 8368 --cors-origins {window.location.origin}
          </code>
        </pre>
        <p>
          Your prompts go straight from this browser to that address. The frink API key is
          never sent there.
        </p>
      </CardFooter>
    </Card>
  );
}

export function ConnectScreen() {
  const [key, setKey] = useState(apiKey);
  const [savedKey, setSavedKey] = useState(apiKey);
  const [origin, setOrigin] = useState(apiBase);
  const [savedOrigin, setSavedOrigin] = useState(apiBase);
  const [modelId, setModelId] = useState<string | null>(null);
  const [status, setStatus] = useState("reading /v1/models…");
  const base = snippetBase();

  useEffect(() => {
    let cancelled = false;
    getJson<{ data?: { id: string }[] }>(routes.models)
      .then((body) => {
        if (cancelled) return;
        const id = body?.data?.[0]?.id ?? null;
        setModelId(id);
        setStatus(
          id
            ? `serving: ${id}`
            : 'no model loaded — snippets use the placeholder id "frink"',
        );
      })
      .catch((error: Error) => {
        if (cancelled) return;
        setStatus(`could not read ${routes.models}: ${error.message}`);
      });
    return () => {
      cancelled = true;
    };
  }, [savedKey, savedOrigin]);

  const snippets = useMemo(() => {
    const model = modelId || "frink";
    const authHeaderCurl = savedKey
      ? ` \\\n  -H "Authorization: Bearer ${savedKey}"`
      : "";
    const pyKey = savedKey
      ? `"${savedKey}"`
      : 'os.environ.get("FRINK_API_KEY", "not-needed")';

    return [
      {
        heading: "curl",
        note: "A streamed answer, from the route that Chat uses.",
        code: `curl ${base}${routes.chatCompletions} \\
  -H "Content-Type: application/json"${authHeaderCurl} \\
  -d '{
    "model": "${model}",
    "messages": [{"role": "user", "content": "Say hello in five words."}],
    "max_tokens": 64,
    "stream": true
  }'`,
      },
      {
        heading: "Python, with the OpenAI SDK",
        note: "Point base_url at /v1; nothing else changes.",
        code: `import os
from openai import OpenAI

client = OpenAI(
    base_url="${base}/v1",
    api_key=${pyKey},
)

stream = client.chat.completions.create(
    model="${model}",
    messages=[{"role": "user", "content": "Say hello in five words."}],
    max_tokens=64,
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)`,
      },
      {
        heading: "Probes",
        note: "Liveness, what is loaded, and the most recent request.",
        code: `curl -s ${base}${routes.health} | jq
curl -s ${base}${routes.models} | jq
curl -s ${base}${routes.adminStats} | jq '.recent[-1]'`,
      },
    ];
  }, [base, modelId, savedKey]);

  return (
    <Page>
      <PageHeader
        title="Connect"
        description="Point an app, an agent or your own code at this server. Everything below is filled in with its address and its model."
      />

      <Card>
        <CardHeader>
          <CardTitle>Connection</CardTitle>
          <span className="flex-1" />
          <span className="font-mono text-2xs text-faint">
            {status}
          </span>
        </CardHeader>
        <CardBody>
          <form
            className="flex flex-col gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              const nextKey = key.trim();
              setApiKey(nextKey);
              setSavedKey(nextKey);
              setApiBase(origin);
              setSavedOrigin(apiBase());
            }}
          >
            {/* The three controls share one row, and the base URL's
                explanation sits UNDER it rather than in the field's own
                hint slot. As a hint it was two lines long, which made its
                column taller than the other two and — with `items-end` —
                staggered the API key field and the Save button down beside
                a gap. A caption is the same words without the layout. */}
            <div className="flex flex-wrap items-end gap-3">
              <Field
                label="API base URL"
                className="min-w-56 flex-1"
                htmlFor="apibase"
              >
                <Input
                  id="apibase"
                  value={origin}
                  onChange={(e) => setOrigin(e.target.value)}
                  placeholder="http://127.0.0.1:8383"
                  className="font-mono text-xs"
                />
              </Field>
              <Field
                label="API key (FRINK_API_KEY)"
                className="min-w-56 flex-1"
                htmlFor="apikey"
              >
                <Input
                  id="apikey"
                  type="password"
                  autoComplete="off"
                  value={key}
                  onChange={(e) => setKey(e.target.value)}
                  placeholder="empty if the server has none"
                />
              </Field>
              <Button type="submit" variant="primary">
                <KeyRound />
                Save
              </Button>
            </div>
            <p className="text-2xs text-faint">
              {origin
                ? `The server must be started with FRINK_CORS_ORIGINS=${window.location.origin}.`
                : `Empty: Studio talks to the server that hosts it. The settings below use ${base}.`}
            </p>
          </form>
        </CardBody>
        <CardFooter>
          The key stays in this browser and is sent only to that address, as a header.
        </CardFooter>
      </Card>

      {modelId ? <StartCard base={base} model={modelId} hasKey={savedKey !== ""} /> : null}

      <AgentsCard base={base} model={modelId || "frink"} apiKey={savedKey} />

      <SectionTitle>From your own code</SectionTitle>
      {snippets.map((snippet) => (
        <Snippet key={snippet.heading} {...snippet} />
      ))}

      <SectionTitle>Tools</SectionTitle>
      <McpCard />

      <SectionTitle>Pictures</SectionTitle>
      <ImageServerCard />
    </Page>
  );
}
