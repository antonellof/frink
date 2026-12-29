// A client for MCP tool servers over "Streamable HTTP": JSON-RPC messages
// in POSTs, answered by JSON or by a short event stream.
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
    await post({ method: "notifications/initialized" });
  }

  /** Opens the session first, and again when the server has forgotten it. */
  async function ask(method: string, params: object, { signal }: Ask = {}) {
    const opened = () =>
      (opening ??= open().catch((cause) => {
        opening = null;
        throw cause;
      }));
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

  return {
    async tools(options?: Ask): Promise<McpTool[]> {
      const tools: McpTool[] = [];
      let cursor: unknown;
      for (let page = 0; page < MOST_PAGES; page++) {
        const result = await ask("tools/list", cursor ? { cursor } : {}, options);
        for (const tool of Array.isArray(result.tools) ? result.tools : [])
          if (typeof tool?.name === "string") tools.push(readTool(tool));
        cursor = result.nextCursor;
        if (!cursor) break;
      }
      return tools;
    },
    async call(name: string, args: Record<string, unknown>, options?: Ask): Promise<McpResult> {
      return readResult(await ask("tools/call", { name, arguments: args }, options));
    },
  };
}

function readTool(tool: Record<string, unknown>): McpTool {
  const text = (value: unknown) => (typeof value === "string" && value ? value : undefined);
  const schema = tool.inputSchema;
  return {
    name: String(tool.name),
    title: text(tool.title),
    description: text(tool.description),
    inputSchema:
      schema && typeof schema === "object" ? (schema as Record<string, unknown>) : undefined,
  };
}

/** A result as the text a model reads. */
export function readResult(result: Record<string, unknown>): McpResult {
  const parts = Array.isArray(result.content) ? result.content : [];
  const said = parts.map((part) => {
    if (part?.type === "text") return String(part.text ?? "");
    if (part?.type === "resource" && typeof part.resource?.text === "string") return part.resource.text;
    if (part?.type === "resource_link") return String(part.uri ?? "");
    return `[${String(part?.type ?? "unknown")}: not shown]`;
  });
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
