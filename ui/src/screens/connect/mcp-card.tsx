import { useState, useSyncExternalStore } from "react";
import { Plug, RefreshCw, Trash2 } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Confirm } from "@/components/ui/confirm";
import { Button } from "@/components/ui/button";
import { Card, CardBody, CardFooter, CardHeader, CardTitle } from "@/components/ui/card";
import { Field, Input } from "@/components/ui/field";
import {
  addServer,
  changeServer,
  connect,
  inTheClear,
  mcp,
  mcpUrl,
  onMcpChange,
  removeServer,
  type McpServer,
  type McpStatus,
} from "@/lib/mcp-servers";

const EMPTY = { name: "", url: "", key: "" };

/** The tool servers a chat can use. */
export function McpCard() {
  const { servers, status } = useSyncExternalStore(onMcpChange, mcp);
  const [draft, setDraft] = useState(EMPTY);
  const [error, setError] = useState<string | null>(null);
  const set = (part: Partial<typeof EMPTY>) => setDraft({ ...draft, ...part });

  const add = () => {
    const url = mcpUrl(draft.url);
    const key = draft.key.trim();
    if (!url) return setError("That is not an http:// or https:// address without a password in it.");
    if (key && inTheClear(url)) return setError("Over http:// others could read the key. Use https://.");
    if (servers.some((s) => s.url === url)) return setError("That server is here already.");
    addServer({ name: draft.name, url, key });
    setDraft(EMPTY);
    setError(null);
  };

  return (
    <Card>
      <CardHeader>
        <CardTitle>Tool servers (MCP)</CardTitle>
      </CardHeader>
      <CardBody className="space-y-4">
        {servers.length ? (
          <ul className="space-y-2">
            {servers.map((server) => (
              <Row key={server.id} server={server} status={status.get(server.id)} />
            ))}
          </ul>
        ) : null}
        <form
          className="flex flex-wrap items-end gap-3"
          onSubmit={(e) => {
            e.preventDefault();
            add();
          }}
        >
          <Field label="Address" className="min-w-56 flex-1" htmlFor="mcpurl">
            <Input
              id="mcpurl"
              value={draft.url}
              onChange={(e) => set({ url: e.target.value })}
              placeholder="https://example.com/mcp"
              className="font-mono text-xs"
            />
          </Field>
          <Field label="Name, if you like" className="min-w-32 flex-1" htmlFor="mcpname">
            <Input id="mcpname" value={draft.name} onChange={(e) => set({ name: e.target.value })} />
          </Field>
          <Field label="Key, if it needs one" className="min-w-32 flex-1" htmlFor="mcpkey">
            <Input
              id="mcpkey"
              type="password"
              autoComplete="off"
              value={draft.key}
              onChange={(e) => set({ key: e.target.value })}
            />
          </Field>
          <Button type="submit" variant="primary" disabled={!draft.url.trim()}>
            <Plug />
            Add
          </Button>
        </form>
        {error ? (
          <p role="alert" className="text-xs text-err">
            {error}
          </p>
        ) : null}
      </CardBody>
      <CardFooter className="space-y-1">
        <p>
          A model can call the tools of these servers in Chat. You are asked before each call,
          unless you let a tool always run, and what the model writes in it goes to that server. Add only servers you trust: the model
          reads what they answer. Their prompts are under / in the message box, and what they let you
          read is under @.
        </p>
        <p>
          This browser talks to the server itself, so it has to speak MCP over HTTP and allow
          requests from {window.location.origin} (CORS). Keys stay in this browser.
        </p>
      </CardFooter>
    </Card>
  );
}

function Row({ server, status }: { server: McpServer; status: McpStatus | undefined }) {
  const [removing, setRemoving] = useState(false);
  return (
    <li className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-lg border border-line px-3 py-2">
      <label className="flex min-w-0 flex-1 items-center gap-2.5 text-sm">
        <input
          type="checkbox"
          className="size-4 accent-ink"
          checked={server.on}
          aria-label={`Use ${server.name}`}
          onChange={(e) => changeServer(server.id, { on: e.target.checked })}
        />
        <span className="min-w-0">
          <span className="block truncate font-medium">{server.name}</span>
          <span className="block truncate font-mono text-2xs text-faint">{server.url}</span>
        </span>
      </label>
      {status?.state === "connecting" ? <Badge>connecting…</Badge> : null}
      {status?.state === "ready" ? <Badge tone="ok">{status.tools.length} tools</Badge> : null}
      {status?.state === "failed" ? <Badge tone="err">not connected</Badge> : null}
      {server.on ? (
        <Button
          variant="ghost"
          size="iconSm"
          aria-label={`Connect to ${server.name} again`}
          title="Connect again"
          onClick={() => void connect(server.id)}
        >
          <RefreshCw />
        </Button>
      ) : null}
      <Button
        variant="ghost"
        size="iconSm"
        aria-label={`Remove ${server.name}`}
        title="Remove"
        onClick={() => setRemoving(true)}
      >
        <Trash2 />
      </Button>
      <Confirm
        open={removing}
        title="Remove this server?"
        action="Remove"
        onConfirm={() => removeServer(server.id)}
        onClose={() => setRemoving(false)}
      >
        This browser forgets <strong className="font-medium text-fg">{server.name}</strong>, its address and its key.
      </Confirm>
      {status?.state === "failed" ? (
        <p role="alert" className="w-full text-xs text-err">
          {status.error}
        </p>
      ) : null}
    </li>
  );
}
