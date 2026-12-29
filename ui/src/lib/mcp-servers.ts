// The MCP servers the reader added, and what each one offers right now.
//
// They are kept apart from the settings a file can carry, because a key may
// be among them, and because importing a file must not add a server.

import { mcpClient, within, type McpClient, type McpPrompt, type McpResource, type McpTool } from "./mcp.ts";
import { prefs } from "./prefs.ts";

export type McpServer = {
  id: string;
  name: string;
  url: string;
  /** Sent as a bearer token, to this address only. Empty is none. */
  key: string;
  on: boolean;
  /** Its tools that are not offered to the model. */
  off: string[];
};

/** What a server has of one kind, or why that is not known. */
export type Listed<T> = { items: readonly T[]; error?: string };

export type McpStatus =
  | { state: "connecting" }
  | { state: "ready"; tools: McpTool[]; prompts: Listed<McpPrompt>; resources: Listed<McpResource>; client: McpClient }
  | { state: "failed"; error: string };

const KEY = "frink.studio.mcp.v1";

/** A server's address, or null for what is not one. A name and password
 * inside it would be shown on the screen, so they are refused. */
export function mcpUrl(text: string): string | null {
  try {
    const url = new URL(text.trim());
    if (!/^https?:$/.test(url.protocol) || url.username || url.password) return null;
    url.hash = "";
    return url.href;
  } catch {
    return null;
  }
}

/** Whether a key sent there could be read on the way. */
export const inTheClear = (url: string): boolean => {
  const { protocol, hostname } = new URL(url);
  return protocol === "http:" && !/^(localhost|127(\.\d+){3}|\[::1\]|.*\.localhost)$/.test(hostname);
};

export function parseServers(value: unknown): McpServer[] {
  if (!Array.isArray(value)) return [];
  const seen = new Set<string>();
  return value.flatMap((entry): McpServer[] => {
    const text = (key: string) => (typeof entry?.[key] === "string" ? (entry[key] as string) : "");
    const url = mcpUrl(text("url"));
    const id = text("id");
    if (!url || !id || seen.has(id)) return [];
    seen.add(id);
    return [
      {
        id,
        url,
        name: text("name") || new URL(url).host,
        key: text("key"),
        on: entry.on === true,
        off: Array.isArray(entry.off)
          ? entry.off.filter((n: unknown): n is string => typeof n === "string")
          : [],
      },
    ];
  });
}

/** What a tool is allowed under. By address, not by name: another server
 * under the same name does not inherit a yes. */
export const toolKey = (server: Pick<McpServer, "url">, tool: string) => `${server.url} ${tool}`;

/** A name the model can call: its own if it is free, else with the server's
 * in front, else with a number. */
export function wireName(tool: string, server: string, taken: ReadonlySet<string>): string {
  const plain = (text: string) => text.replace(/[^a-zA-Z0-9_-]+/g, "_").replace(/^_+|_+$/g, "");
  const own = (plain(tool) || "tool").slice(0, 64);
  if (!taken.has(own)) return own;
  const long = `${plain(server) || "server"}_${own}`.slice(0, 60);
  let name = long;
  for (let n = 2; taken.has(name); n++) name = `${long}_${n}`;
  return name;
}

export type Snapshot = { servers: readonly McpServer[]; status: ReadonlyMap<string, McpStatus> };

let current: Snapshot | null = null;
const listeners = new Set<() => void>();

export function mcp(): Snapshot {
  if (current) return current;
  let saved: unknown = null;
  try {
    saved = JSON.parse(localStorage.getItem(KEY) ?? "null");
  } catch {
    /* no storage, or not ours */
  }
  current = { servers: parseServers(saved), status: new Map() };
  return current;
}

export function onMcpChange(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

function set(next: Partial<Snapshot>) {
  current = { ...mcp(), ...next };
  for (const listener of listeners) listener();
}

function setStatus(id: string, status: McpStatus | null) {
  const next = new Map(mcp().status);
  if (status) next.set(id, status);
  else next.delete(id);
  set({ status: next });
}

function save(servers: readonly McpServer[]) {
  try {
    localStorage.setItem(KEY, JSON.stringify(servers));
  } catch {
    /* private browsing: they last until the page closes */
  }
  set({ servers });
}

const CONNECT_MS = 20_000;

/** Asks a connected server for one kind of thing more. Its tools are in use
 * by then: a slow list holds up nothing. */
async function fill(id: string, client: McpClient, kind: "prompts" | "resources") {
  type Item = McpPrompt | McpResource;
  let listed: Listed<Item>;
  try {
    const items = await within<Item[]>(prefs().mcpSeconds, new AbortController().signal, (signal) => client[kind]({ signal }));
    listed = { items };
  } catch (cause) {
    listed = { items: [], error: cause instanceof Error ? cause.message : String(cause) };
  }
  const now = mcp().status.get(id);
  if (now?.state === "ready" && now.client === client) setStatus(id, { ...now, [kind]: listed });
}

export type Offer<T> = { server: McpServer; client: McpClient; listed: Listed<T> };

/** The servers that are on and have some of `kind`, or failed to say. */
export function offers<K extends "prompts" | "resources">(
  { servers, status }: Snapshot,
  kind: K,
): Offer<K extends "prompts" ? McpPrompt : McpResource>[] {
  return servers.flatMap((server) => {
    const now = status.get(server.id);
    if (now?.state !== "ready") return [];
    const listed = now[kind] as Listed<K extends "prompts" ? McpPrompt : McpResource>;
    return listed.items.length || listed.error ? [{ server, client: now.client, listed }] : [];
  });
}

/** Asks a server for its tools. The answer of an older try is dropped. */
export async function connect(id: string): Promise<void> {
  const server = mcp().servers.find((s) => s.id === id);
  if (!server?.on) return;
  const trying: McpStatus = { state: "connecting" };
  setStatus(id, trying);
  const client = mcpClient(server.url, server.key ? { Authorization: `Bearer ${server.key}` } : {});
  let status: McpStatus;
  const signal = AbortSignal.timeout(CONNECT_MS);
  try {
    const tools = await client.tools({ signal });
    status = { state: "ready", tools, prompts: { items: [] }, resources: { items: [] }, client };
  } catch (cause) {
    const error = signal.aborted
      ? "The server did not answer in time."
      : cause instanceof Error
        ? cause.message
        : String(cause);
    status = { state: "failed", error };
  }
  if (mcp().status.get(id) !== trying) return;
  setStatus(id, status);
  if (status.state === "ready") await Promise.all([fill(id, client, "prompts"), fill(id, client, "resources")]);
}

/** Connects the servers that are on and were not tried yet. */
export function connectAll() {
  for (const server of mcp().servers) if (server.on && !mcp().status.has(server.id)) void connect(server.id);
}

export function addServer(server: Pick<McpServer, "name" | "url" | "key">) {
  const id = crypto.randomUUID();
  const name = server.name.trim() || new URL(server.url).host;
  save([...mcp().servers, { ...server, id, name, on: true, off: [] }]);
  void connect(id);
}

export function changeServer(id: string, change: Partial<Pick<McpServer, "on" | "off">>) {
  save(mcp().servers.map((s) => (s.id === id ? { ...s, ...change } : s)));
  if (change.on === true) void connect(id);
  if (change.on === false) setStatus(id, null);
}

export function removeServer(id: string) {
  save(mcp().servers.filter((s) => s.id !== id));
  setStatus(id, null);
}
