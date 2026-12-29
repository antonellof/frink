// A client for MCP servers over "Streamable HTTP": JSON-RPC messages in
// POSTs, answered by JSON or by a short event stream.
//
// What a server says is untrusted: names, descriptions and results go to the
// model and to the screen as text, and nothing it asks of the client is done.

const VERSION = "2025-06-18";
const VERSIONS = [VERSION, "2025-03-26"];
/** Pages of a list. A server that never ends one is not followed further. */
const MOST_PAGES = 20;

export type McpTool = {
  name: string;
  title?: string;
  description?: string;
  inputSchema?: Record<string, unknown>;
};

/** What a prompt or a resource template has to be told. */
export type McpArgument = { name: string; title?: string; description?: string; required: boolean };

export type McpPrompt = { name: string; title?: string; description?: string; arguments: McpArgument[] };

/** Something a server can be asked to read. `fields` are the `{names}` to
 * fill in where the address is a template. */
export type McpResource = { uri: string; name: string; title?: string; description?: string; fields: string[] };

/** One thing that was read. `blob` is base64. */
export type McpContent = { uri: string; mimeType: string } & ({ text: string } | { blob: string });

/** A prompt, filled in: its words, and what comes with them. */
export type McpFilled = { text: string; contents: McpContent[] };

export type McpResult = { text: string; failed: boolean };

/** `status` is the HTTP one, where there was one. */
export class McpError extends Error {
  readonly status: number;
  constructor(message: string, status = 0) {
    super(message);
    this.name = "McpError";
    this.status = status;
  }
}

type Message = {
  id?: number | string | null;
  method?: string;
  result?: Record<string, unknown>;
  error?: { message?: string };
};

/** `run`, given up after `seconds`; 0 is no limit. */
export async function within<T>(
  seconds: number,
  signal: AbortSignal,
  run: (signal: AbortSignal) => Promise<T>,
): Promise<T> {
  if (!seconds) return run(signal);
  const limit = AbortSignal.timeout(seconds * 1000);
  try {
    return await run(AbortSignal.any([signal, limit]));
  } catch (cause) {
    if (!limit.aborted || signal.aborted) throw cause;
    throw new McpError(`The server did not answer within ${seconds} ${seconds === 1 ? "second" : "seconds"}.`);
  }
}

type Ask = { signal?: AbortSignal };

export type McpClient = ReturnType<typeof mcpClient>;

/** `headers` go with every request: that is where a server's key is. */
export function mcpClient(url: string, headers: Record<string, string>, send: typeof fetch = fetch) {
  let nextId = 0;
  let session: string | null = null;
  let version: string | null = null;
  let opening: Promise<void> | null = null;
  /** What the server said it has. */
  let has: Record<string, unknown> = {};

  async function post(body: object, signal?: AbortSignal): Promise<Response> {
    let response: Response;
    try {
      response = await send(url, {
        method: "POST",
        headers: {
          ...headers,
          "Content-Type": "application/json",
          Accept: "application/json, text/event-stream",
          ...(session ? { "Mcp-Session-Id": session } : {}),
          ...(version ? { "MCP-Protocol-Version": version } : {}),
        },
        body: JSON.stringify({ jsonrpc: "2.0", ...body }),
        // The key was given for this address and no other.
        redirect: "error",
        credentials: "omit",
        signal,
      });
    } catch (cause) {
      if (signal?.aborted) throw cause;
      throw new McpError(
        "The server cannot be reached from this page. It may be down, or it may not allow requests from browsers (CORS).",
      );
    }
    if (response.ok) return response;
    if (response.status === 401 || response.status === 403)
      throw new McpError("The server asks for a key, or refuses this one.", response.status);
    throw new McpError(`The server answered with an error (${response.status}).`, response.status);
  }

  async function request(method: string, params: object, signal?: AbortSignal) {
    const id = ++nextId;
    const stop = () => {
      void post({ method: "notifications/cancelled", params: { requestId: id } }).catch(() => {});
    };
    signal?.addEventListener("abort", stop, { once: true });
    try {
      const response = await post({ id, method, params }, signal);
      session ??= response.headers.get("Mcp-Session-Id");
      const answer = await answerTo(id, response, (asked) => {
        // A server may ask too. A ping is answered; the rest was not offered.
        const reply =
          asked.method === "ping"
            ? { result: {} }
            : { error: { code: -32601, message: "Method not found" } };
        void post({ id: asked.id, ...reply }).catch(() => {});
      });
      if (answer.error) throw new McpError(answer.error.message || "The server reported an error.");
      return answer.result ?? {};
    } finally {
      signal?.removeEventListener("abort", stop);
    }
  }

  async function open() {
    session = null;
    version = null;
    const hello = await request("initialize", {
      protocolVersion: VERSION,
      capabilities: {},
      clientInfo: { name: "frink-studio", version: "1" },
    });
    const speaks = String(hello.protocolVersion);
    if (!VERSIONS.includes(speaks))
      throw new McpError(`The server speaks MCP ${speaks}, which Studio does not.`);
    version = speaks;
    has = hello.capabilities && typeof hello.capabilities === "object" ? { ...hello.capabilities } : {};
    await post({ method: "notifications/initialized" });
  }

  const opened = () =>
    (opening ??= open().catch((cause) => {
      opening = null;
      throw cause;
    }));

  /** Opens the session first, and again when the server has forgotten it. */
  async function ask(method: string, params: object, { signal }: Ask = {}) {
    await opened();
    const had = session;
    try {
      return await request(method, params, signal);
    } catch (cause) {
      if (!(cause instanceof McpError && cause.status === 404 && had)) throw cause;
      if (session === had) opening = null;
      await opened();
      return request(method, params, signal);
    }
  }

  /** Every page of a list, `read` one entry at a time; null is none. */
  async function list<T>(
    method: string,
    key: string,
    read: (entry: Record<string, unknown>) => T | null,
    options?: Ask,
  ): Promise<T[]> {
    const out: T[] = [];
    let cursor: unknown;
    for (let page = 0; page < MOST_PAGES; page++) {
      const result = await ask(method, cursor ? { cursor } : {}, options);
      const entries = result[key];
      for (const entry of Array.isArray(entries) ? entries : []) {
        const made = entry && typeof entry === "object" ? read(entry) : null;
        if (made) out.push(made);
      }
      cursor = result.nextCursor;
      if (!cursor) break;
    }
    return out;
  }

  return {
    async tools(options?: Ask): Promise<McpTool[]> {
      await opened();
      // One that has other things and no tools would answer with an error.
      if (!has.tools && (has.prompts || has.resources)) return [];
      return list("tools/list", "tools", readTool, options);
    },
    /** None, unasked, of a server that did not say it has them. */
    async prompts(options?: Ask): Promise<McpPrompt[]> {
      await opened();
      return has.prompts ? list("prompts/list", "prompts", readPrompt, options) : [];
    },
    async resources(options?: Ask): Promise<McpResource[]> {
      await opened();
      if (!has.resources) return [];
      const templates = list("resources/templates/list", "resourceTemplates", (entry) => {
        const fields = templateNames(String(entry.uriTemplate));
        // One that is filled in some other way cannot be asked for.
        return fields?.length ? readResource(entry, entry.uriTemplate, fields) : null;
      }, options);
      const [fixed, made] = await Promise.all([
        list("resources/list", "resources", (entry) => readResource(entry, entry.uri), options),
        // Not every server that has resources knows of templates.
        templates.catch((cause) => {
          if (options?.signal?.aborted) throw cause;
          return [];
        }),
      ]);
      return [...fixed, ...made];
    },
    async prompt(name: string, args: Record<string, string>, options?: Ask): Promise<McpFilled> {
      return readFilled(await ask("prompts/get", { name, arguments: args }, options));
    },
    async read(uri: string, options?: Ask): Promise<McpContent[]> {
      const { contents } = await ask("resources/read", { uri }, options);
      return (Array.isArray(contents) ? contents : []).flatMap((one) => readContent(one) ?? []);
    },
    async call(name: string, args: Record<string, unknown>, options?: Ask): Promise<McpResult> {
      return readResult(await ask("tools/call", { name, arguments: args }, options));
    },
  };
}

const text = (value: unknown) => (typeof value === "string" && value ? value : undefined);

function readTool(tool: Record<string, unknown>): McpTool | null {
  if (typeof tool.name !== "string") return null;
  const schema = tool.inputSchema;
  return {
    name: tool.name,
    title: text(tool.title),
    description: text(tool.description),
    inputSchema:
      schema && typeof schema === "object" ? (schema as Record<string, unknown>) : undefined,
  };
}

function readPrompt(prompt: Record<string, unknown>): McpPrompt | null {
  const name = text(prompt.name);
  if (!name) return null;
  const args = Array.isArray(prompt.arguments) ? prompt.arguments : [];
  return {
    name,
    title: text(prompt.title),
    description: text(prompt.description),
    arguments: args.flatMap((arg): McpArgument[] =>
      text(arg?.name)
        ? [{ name: arg.name, title: text(arg.title), description: text(arg.description), required: arg.required === true }]
        : [],
    ),
  };
}

function readResource(entry: Record<string, unknown>, address: unknown, fields: string[] = []): McpResource | null {
  const uri = text(address);
  if (!uri) return null;
  return { uri, name: text(entry.name) ?? uri, title: text(entry.title), description: text(entry.description), fields };
}

type Part = {
  type?: unknown;
  text?: unknown;
  uri?: unknown;
  data?: unknown;
  mimeType?: unknown;
  resource?: Record<string, unknown> | null;
} | null;

function readContent(one: Record<string, unknown> | null | undefined): McpContent | null {
  const about = { uri: text(one?.uri) ?? "", mimeType: text(one?.mimeType) ?? "" };
  if (typeof one?.text === "string") return { ...about, text: one.text };
  return typeof one?.blob === "string" ? { ...about, blob: one.blob } : null;
}

const HOLE = /\{([^{}]*)\}/g;

/** The names a template asks for, each once; null for one that asks in a
 * way that is not `{name}` or `{+name}`. */
export function templateNames(template: string): string[] | null {
  const names = [...template.matchAll(HOLE)].map((hole) => hole[1].replace(/^\+/, ""));
  return names.every((name) => /^[\w.]+$/.test(name)) ? [...new Set(names)] : null;
}

/** The address a template makes. `{+name}` may hold a path. */
export const fillTemplate = (template: string, values: Record<string, string>) =>
  template.replace(HOLE, (_, hole: string) =>
    hole.startsWith("+") ? encodeURI(values[hole.slice(1)] ?? "") : encodeURIComponent(values[hole] ?? ""),
  );

/** A filled prompt. Who says what is written down when it is not all the
 * user, since it becomes one message. */
export function readFilled(result: Record<string, unknown>): McpFilled {
  const messages: { role?: unknown; content?: Part | Part[] }[] = Array.isArray(result.messages) ? result.messages : [];
  const contents: McpContent[] = [];
  const isTalk = messages.some((message) => message?.role === "assistant");
  const said = messages.flatMap((message) => {
    // One part by the letter of MCP, a list from some servers.
    const words = [message?.content ?? []].flat().flatMap((part) => {
      const file =
        part?.type === "image"
          ? readContent({ uri: "image", mimeType: part.mimeType, blob: part.data })
          : part?.type === "resource"
            ? readContent(part.resource)
            : null;
      if (!file) return partText(part);
      contents.push(file);
      return [];
    });
    if (!words.length) return [];
    return `${isTalk ? (message.role === "assistant" ? "Assistant: " : "User: ") : ""}${words.join("\n")}`;
  });
  return { text: said.join("\n\n"), contents };
}

function partText(part: Part): string {
  if (part?.type === "text") return String(part.text ?? "");
  if (part?.type === "resource" && typeof part.resource?.text === "string") return part.resource.text;
  if (part?.type === "resource_link") return String(part.uri ?? "");
  return `[${String(part?.type ?? "unknown")}: not shown]`;
}

/** A result as the text a model reads. */
export function readResult(result: Record<string, unknown>): McpResult {
  const parts: Part[] = Array.isArray(result.content) ? result.content : [];
  const said = parts.map(partText);
  // Structured data is meant to be repeated as text. Not every server does.
  if (!said.length && result.structuredContent) said.push(JSON.stringify(result.structuredContent));
  return { text: said.join("\n") || "(no output)", failed: result.isError === true };
}

/** The message that answers `id`. What comes before it goes to `onAsk`, when
 * it is a question, and is dropped otherwise. */
async function answerTo(id: number, response: Response, onAsk: (message: Message) => void): Promise<Message> {
  const look = (message: Message): Message | null => {
    if (message?.method) {
      if (message.id !== undefined && message.id !== null) onAsk(message);
      return null;
    }
    return message?.id === id ? message : null;
  };
  const nothing = () => new McpError("The server ended its answer without one.");
  if (!response.headers.get("content-type")?.includes("text/event-stream")) {
    const body: unknown = await response.json().catch(() => null);
    for (const message of Array.isArray(body) ? body : [body]) {
      const found = message && look(message as Message);
      if (found) return found;
    }
    throw nothing();
  }
  if (!response.body) throw nothing();
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let rest = "";
  try {
    for (;;) {
      const { value, done } = await reader.read();
      rest += done ? "\n\n" : decoder.decode(value, { stream: true });
      const events = rest.split(/\r?\n\r?\n/);
      rest = events.pop() ?? "";
      for (const event of events) {
        const data = event
          .split(/\r?\n/)
          .filter((line) => line.startsWith("data:"))
          .map((line) => line.slice(5).trimStart())
          .join("\n");
        if (!data) continue;
        let message: Message;
        try {
          message = JSON.parse(data) as Message;
        } catch {
          continue;
        }
        const found = look(message);
        if (found) return found;
      }
      if (done) throw nothing();
    }
  } finally {
    void reader.cancel().catch(() => {});
  }
}
