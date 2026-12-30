import { existsSync, readFileSync, statSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, posix, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig, type DefaultTheme } from "vitepress";

// The pages are `docs/`, read in place: the site and the repository show the
// same files. Only what a reader of the site needs is published; design notes
// and audits stay on GitHub, and a link to one leads there.

const root = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const docs = resolve(root, "docs");
const require = createRequire(import.meta.url);
const GITHUB = "https://github.com/antonellof/frink";
const version = readFileSync(resolve(root, "Cargo.toml"), "utf8").match(
  /^version = "(.+)"$/m,
)![1];

/** Pages under `docs/` that are not part of the site. */
const srcExclude = [
  "plans/!(north-star).md",
  "manifests/**",
  "changelog/**",
  "THIRD_PARTY_NOTICES.md",
];

/** Where a page of `docs/` is on the site, when not under its own name. */
const rewrites: Record<string, string> = {
  "CLI.md": "in-depth/commands.md",
  "API.md": "in-depth/http-api.md",
  "CONFIG.md": "in-depth/environment.md",
  "MODELS.md": "in-depth/models.md",
  "FEATURES.md": "in-depth/features.md",
  "KERNELS.md": "in-depth/kernels.md",
  "AGENTS_COOKBOOK.md": "guide/agents.md",
  "plans/north-star.md": "project/roadmap.md",
  "adr/README.md": "project/decisions.md",
};

function published(path: string): boolean {
  return (
    path.endsWith(".md") &&
    !path.startsWith("..") &&
    !path.startsWith("manifests/") &&
    !path.startsWith("changelog/") &&
    path !== "THIRD_PARTY_NOTICES.md" &&
    (!path.startsWith("plans/") || path === "plans/north-star.md")
  );
}

/**
 * Where a relative link of `page` leads: the page's place on the site, or an
 * address on GitHub for a file that is not published.
 */
function destination(page: string, href: string): string | undefined {
  if (/^([a-z][a-z+.-]*:|#|\/)/i.test(href)) return undefined;
  const [path, fragment] = href.split("#");
  const hash = fragment ? `#${fragment}` : "";
  // The changelog is the repository's own file, shown on a page of the guide.
  const from = page === "guide/changelog.md" ? ".." : posix.dirname(page);
  const target = posix.normalize(posix.join(from, path));
  const file = resolve(docs, target);
  if (!existsSync(file)) {
    throw new Error(`docs/${page} links to ${href}, which does not exist`);
  }
  if (published(target)) {
    return `/${(rewrites[target] ?? target).replace(/\.md$/, "")}${hash}`;
  }
  const kind = statSync(file).isDirectory() ? "tree" : "blob";
  return `${GITHUB}/${kind}/main/${posix.normalize(posix.join("docs", target))}${hash}`;
}

const adrs: DefaultTheme.SidebarItem[] = [
  ...readFileSync(resolve(docs, "adr/README.md"), "utf8").matchAll(
    /^\| \[(\d{4})\]\((.+)\.md\) \| (.+?) \| (.+?) \|$/gm,
  ),
].map(([, no, file, title]) => ({ text: `${no} ${title}`, link: `/adr/${file}` }));

const guides: DefaultTheme.SidebarItem[] = [
  {
    text: "Get started",
    items: [
      { text: "Introduction", link: "/guide/introduction" },
      { text: "Install", link: "/guide/install" },
      { text: "Quickstart", link: "/guide/quickstart" },
      { text: "Choosing a model", link: "/guide/choosing-a-model" },
      { text: "Coming from llama.cpp", link: "/guide/from-llama-cpp" },
    ],
  },
  {
    text: "Run models",
    items: [
      { text: "In the terminal", link: "/guide/terminal" },
      { text: "Images", link: "/guide/images" },
      { text: "Quantize and convert", link: "/guide/quantize" },
      { text: "Benchmark and verify", link: "/guide/benchmark" },
    ],
  },
  {
    text: "Serve models",
    items: [
      { text: "The server", link: "/guide/server" },
      { text: "Structured output", link: "/guide/structured-output" },
      { text: "Tool calls", link: "/guide/tool-calls" },
      { text: "Embeddings and reranking", link: "/guide/embeddings" },
      { text: "Many clients", link: "/guide/many-clients" },
      { text: "Speculative decoding", link: "/guide/speculative-decoding" },
      { text: "Containers and security", link: "/guide/deploy" },
    ],
  },
  {
    text: "Connect",
    items: [
      { text: "Agents and editors", link: "/guide/agents" },
      { text: "Frink Studio", link: "/guide/studio" },
      { text: "Rust library", link: "/guide/library" },
    ],
  },
  {
    text: "Help",
    items: [
      { text: "FAQ", link: "/guide/faq" },
      { text: "Changelog", link: "/guide/changelog" },
    ],
  },
];

const reference: DefaultTheme.SidebarItem[] = [
  { text: "Overview", link: "/reference/" },
  {
    text: "Commands",
    items: [
      { text: "All commands", link: "/reference/commands" },
      { text: "frink run", link: "/reference/run" },
      { text: "frink serve", link: "/reference/serve" },
      { text: "frink start", link: "/reference/start" },
      { text: "Agent sessions", link: "/reference/agent-sessions" },
      { text: "Tools", link: "/reference/tools" },
    ],
  },
  {
    text: "HTTP API",
    items: [
      { text: "All routes", link: "/reference/http" },
      { text: "Chat completions", link: "/reference/chat-completions" },
      { text: "Other text routes", link: "/reference/text-routes" },
      { text: "Embeddings and reranking", link: "/reference/embeddings" },
      { text: "Managing the server", link: "/reference/managing" },
      { text: "Errors", link: "/reference/errors" },
    ],
  },
  {
    text: "Lists",
    items: [
      { text: "Supported models", link: "/reference/models" },
      { text: "Environment variables", link: "/reference/environment" },
    ],
  },
  {
    text: "In depth",
    collapsed: true,
    items: [
      { text: "Commands", link: "/in-depth/commands" },
      { text: "HTTP API", link: "/in-depth/http-api" },
      { text: "Environment", link: "/in-depth/environment" },
      { text: "Model notes", link: "/in-depth/models" },
      { text: "Feature status", link: "/in-depth/features" },
      { text: "Kernel coverage", link: "/in-depth/kernels" },
    ],
  },
  {
    text: "Project",
    collapsed: true,
    items: [
      { text: "Roadmap", link: "/project/roadmap" },
      { text: "Decisions", link: "/project/decisions", collapsed: true, items: adrs },
    ],
  },
];

export default defineConfig({
  title: "Frink",
  titleTemplate: ":title · Frink docs",
  description: "A GGUF inference engine in pure Rust, for CPU, Apple Metal and CUDA.",
  lang: "en",
  base: "/frink/",
  srcDir: "../docs",
  outDir: "./dist",
  cacheDir: "./.vitepress/cache",
  srcExclude,
  rewrites,
  cleanUrls: true,
  lastUpdated: true,
  head: [
    ["link", { rel: "icon", type: "image/svg+xml", href: "/frink/favicon.svg" }],
    ["meta", { name: "theme-color", content: "#026786" }],
  ],
  markdown: {
    // GitHub's names for headings, so that a link works in both places.
    anchor: {
      slugify: (heading) =>
        heading
          .trim()
          .toLowerCase()
          .replace(/[^\p{L}\p{M}\p{N}\p{Pc}\- ]/gu, "")
          .replace(/ /g, "-"),
    },
    config(md) {
      // Before VitePress adds the base and looks for dead links.
      md.core.ruler.push("destinations", (state) => {
        const page = state.env.realPath
          ? posix.relative(docs, state.env.realPath)
          : state.env.relativePath;
        for (const token of state.tokens) {
          for (const child of token.children ?? []) {
            if (child.type !== "link_open") continue;
            const to = destination(page, child.attrGet("href") ?? "");
            if (to) child.attrSet("href", to);
          }
        }
      });
    },
  },
  vite: {
    // Pages outside this folder still need the one copy of Vue in it.
    resolve: {
      alias: {
        "vue/server-renderer": require.resolve("vue/server-renderer"),
        vue: dirname(require.resolve("vue/package.json")),
      },
    },
    // The logo; pages reach their own pictures by relative path.
    publicDir: resolve(docs, "assets"),
    server: { fs: { allow: [root] } },
  },
  themeConfig: {
    nav: [
      { text: "Guides", link: "/guide/introduction", activeMatch: "^/guide/" },
      { text: "Reference", link: "/reference/", activeMatch: "^/(reference|in-depth|project|adr)/" },
      { text: "Benchmarks", link: `${GITHUB}/blob/main/benchmarks/RESULTS.md` },
      {
        text: `v${version}`,
        items: [
          { text: "Changelog", link: "/guide/changelog" },
          { text: "Releases", link: `${GITHUB}/releases` },
          { text: "crates.io", link: "https://crates.io/crates/frink-inference" },
          { text: "docs.rs", link: "https://docs.rs/frink-inference" },
        ],
      },
    ],
    sidebar: {
      "/guide/": guides,
      "/reference/": reference,
      "/in-depth/": reference,
      "/project/": reference,
      "/adr/": reference,
    },
    outline: { level: [2, 3], label: "On this page" },
    search: { provider: "local" },
    socialLinks: [{ icon: "github", link: GITHUB }],
    editLink: {
      // Sent to the browser as text, so it can use nothing from this file.
      pattern: ({ filePath }) =>
        "https://github.com/antonellof/frink/edit/main/" +
        (filePath === "guide/changelog.md" ? "CHANGELOG.md" : `docs/${filePath}`),
      text: "Edit this page on GitHub",
    },
    footer: {
      message: `Released under the <a href="${GITHUB}/blob/main/LICENSE">Apache-2.0 license</a>.`,
    },
  },
});
