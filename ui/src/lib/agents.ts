// How each app or agent is told to use this server. The same settings are
// in docs/AGENTS_COOKBOOK.md.

export type Target = {
  /** The server's address, without a path. */
  base: string;
  model: string;
  /** Empty when the server wants none. */
  key: string;
  /** The context a chat has. */
  context: number | null;
};

export type Agent = {
  id: string;
  name: string;
  about: string;
  /** Where the text goes: a file, or null for a terminal. */
  file: string | null;
  setup: (t: Target) => string;
};

/** Programs that read these from the environment want a value. */
const keyOf = (t: Target) => t.key || "none";

/** `'` ends a shell word, so it is written as `'\''`. */
export const quoted = (value: string) =>
  /^[\w@%+=:,./-]+$/.test(value) ? value : `'${value.replaceAll("'", `'\\''`)}'`;

export const AGENTS: readonly Agent[] = [
  {
    id: "claude-code",
    name: "Claude Code",
    about: "Coding agent in the terminal",
    file: null,
    setup: (t) =>
      [
        `export ANTHROPIC_BASE_URL=${quoted(t.base)}`,
        `export ANTHROPIC_AUTH_TOKEN=${quoted(keyOf(t))}`,
        `export ANTHROPIC_MODEL=${quoted(t.model)}`,
        ...(t.context ? [`export CLAUDE_CODE_MAX_CONTEXT_TOKENS=${t.context}`] : []),
        "claude",
      ].join("\n"),
  },
  {
    id: "codex",
    name: "Codex",
    about: "Coding agent in the terminal",
    file: "~/.codex/config.toml",
    // A JSON string is a TOML one too.
    setup: (t) => `model = ${JSON.stringify(t.model)}
model_provider = "frink"

[model_providers.frink]
name = "Frink"
base_url = ${JSON.stringify(`${t.base}/v1`)}
wire_api = "responses"${t.key ? '\nenv_key = "FRINK_API_KEY"  # set it to the server\'s key' : ""}`,
  },
  {
    id: "opencode",
    name: "OpenCode",
    about: "Coding agent in the terminal",
    file: "opencode.json, in the project",
    setup: (t) =>
      JSON.stringify(
        {
          $schema: "https://opencode.ai/config.json",
          provider: {
            frink: {
              npm: "@ai-sdk/openai-compatible",
              name: "Frink",
              options: { baseURL: `${t.base}/v1`, ...(t.key ? { apiKey: t.key } : {}) },
              models: { [t.model]: { name: t.model } },
            },
          },
        },
        null,
        2,
      ),
  },
  {
    id: "editor",
    name: "An editor or an app",
    about: "Any with an “OpenAI compatible” provider, such as Cline",
    file: "the app's own settings",
    setup: (t) => `Base URL:  ${t.base}/v1
API key:   ${keyOf(t)}
Model:     ${t.model}`,
  },
  {
    id: "environment",
    name: "Anything else",
    about: "Tools built on an OpenAI library read these",
    file: null,
    setup: (t) => `export OPENAI_BASE_URL=${quoted(`${t.base}/v1`)}
export OPENAI_API_KEY=${quoted(keyOf(t))}`,
  },
];

/** An agent's own instructions are often longer than this. */
export const AGENT_CONTEXT = 24_000;

/** What `frink start` can open: the table in `crates/frink-server/src/agents`. */
export const STARTERS = [
  { id: "claude", name: "Claude Code" },
  { id: "pi", name: "pi" },
  { id: "opencode", name: "OpenCode" },
  { id: "codex", name: "Codex" },
] as const;

/** Where `frink start` looks when no port is named. */
const START_PORT = "8383";

/**
 * The command that opens each agent on the server at `base`. None for a
 * server that is not on this machine: the command only joins one that is.
 */
export function startCommands(base: string): { id: string; name: string; command: string }[] {
  const url = URL.canParse(base) ? new URL(base) : null;
  if (url?.protocol !== "http:" || !["127.0.0.1", "localhost"].includes(url.hostname)) return [];
  const port = url.port || "80";
  const where = port === START_PORT ? "" : ` --port ${port}`;
  return STARTERS.map(({ id, name }) => ({ id, name, command: `frink start ${id}${where}` }));
}
