// Models on Hugging Face, asked for straight from this browser and only
// while the Explore page is open. Nothing about the chats goes there.

import type { ModelEntry } from "./api.ts";
import { isNum } from "./format.ts";

const HUB = "https://huggingface.co";

export type HubRepo = {
  id: string;
  owner: string;
  name: string;
  downloads: number | null;
  likes: number | null;
  /** `general.architecture` of its files. */
  arch: string | null;
  params: number | null;
  context: number | null;
  /** Its owner decides who may download it. */
  gated: boolean;
  /** Whether it writes text; `null` where its page does not say. */
  writes: boolean | null;
};

/** What a repo has to download. */
export type RepoFiles = {
  quants: Quant[];
  /** The kind of draft model beside it, which makes its answers faster. */
  draft: string | null;
  /** Its builds in a format Frink cannot run, by that format. */
  unread: string[];
};

/** One build of a model: a file, or the parts it is cut into. */
export type Quant = { name: string; files: string[]; bytes: number };

export const HUB_SORTS = {
  downloads: "Popular",
  trendingScore: "Trending",
  createdAt: "New",
} as const;
export type HubSort = keyof typeof HUB_SORTS;

const PAGE = 60;
const FIELDS = ["gguf", "downloads", "likes", "gated", "pipeline_tag"];
/** What Hugging Face calls a model that writes text. */
const WRITES = ["text-generation", "image-text-to-text", "any-to-any"];

export function searchUrl(query: string, sort: HubSort): string {
  const params = new URLSearchParams({
    filter: "gguf",
    sort,
    direction: "-1",
    limit: String(PAGE),
  });
  if (query) params.set("search", query);
  for (const field of FIELDS) params.append("expand[]", field);
  return `${HUB}/api/models?${params}`;
}

/** `Llama-3.2-1B-Instruct-GGUF` without what every name here ends in. */
const plainName = (name: string) => name.replace(/[-_.]?(i1[-_.])?gguf$/i, "").replace(/_/g, " ");

export function parseRepos(answer: unknown): HubRepo[] {
  if (!Array.isArray(answer)) return [];
  return answer.flatMap((m): HubRepo[] => {
    const id = typeof m?.id === "string" ? m.id : "";
    const [owner, name] = id.split("/");
    if (!owner || !name) return [];
    // What is said of a repo is read from one of its files, and that can be
    // the draft: then nothing is known of the model.
    const gguf = DRAFTS[m.gguf?.architecture] ? {} : (m.gguf ?? {});
    return [
      {
        id,
        owner,
        name: plainName(name) || name,
        downloads: isNum(m.downloads) ? m.downloads : null,
        likes: isNum(m.likes) ? m.likes : null,
        arch: typeof gguf.architecture === "string" ? gguf.architecture : null,
        params: isNum(gguf.total) ? gguf.total : null,
        context: isNum(gguf.context_length) ? gguf.context_length : null,
        gated: !!m.gated,
        writes: typeof m.pipeline_tag === "string" ? WRITES.includes(m.pipeline_tag) : null,
      },
    ];
  });
}

const QUANT = /(?:^|[-_.])((?:ud-|i1-)?(?:(?:i|p|t|pt)?q\d[a-z0-9_]*|mxfp\d|nvfp\d|bf16|f16|f32|fp16))(?=[-_.]|$)/gi;
const PART = /-\d{5}-of-(\d{5})\.gguf$/i;

const DRAFTS: Record<string, string> = {
  mtp: "MTP",
  dflash: "DFlash",
  dflash2: "DFlash 2",
  dspark: "DSpark",
  eagle3: "EAGLE-3",
  draft: "Draft",
};

/** Drafts, or the folder they are in, are named by their first word: `mtp-Model-Q8_0.gguf`. A model
 * with `MTP` further on in its name is a whole model; the others are kinds
 * of draft wherever they stand. */
function draftKind(path: string): string | null {
  const kind = path
    .toLowerCase()
    .split("/")
    .reverse()
    .flatMap((name) => {
      const [first, ...rest] = name.split(/[-_.]/);
      return [first, ...rest.filter((word) => word !== "mtp" && word !== "draft")];
    })
    .find((word) => DRAFTS[word]);
  return kind ? DRAFTS[kind] : null;
}

/** The formats `GgmlType` names and has no kernel for. */
const UNREAD = /(?:^|[-_.])((?:p?q2|q1|tq[12])_0|nvfp4)(?=[-_.]|$)/i;

const unreadFormat = (path: string): string | null =>
  path.split("/").flatMap((name) => UNREAD.exec(name)?.[1].toUpperCase() ?? []).at(-1) ?? null;

/** The quantisation a path names, the file before its folder. */
const quantIn = (stem: string): string | undefined =>
  stem.split("/").flatMap((name) => [...name.matchAll(QUANT)].map((m) => m[1].toUpperCase())).at(-1);

export function parseFiles(answer: unknown): RepoFiles {
  const paths: string[] = Array.isArray(answer) ? answer.map((f) => String(f?.path ?? "")) : [];
  const ggufs = paths.filter((p) => /\.gguf$/i.test(p));
  const draft = ggufs.map(draftKind).find(Boolean) ?? null;
  const unread = ggufs.flatMap((p) => unreadFormat(p) ?? []);
  return { quants: parseQuants(answer), draft, unread: [...new Set(unread)] };
}

/** The builds in a repo's file list, smallest first, whatever folders they
 * are in. One with a part missing is left out. */
export function parseQuants(answer: unknown): Quant[] {
  if (!Array.isArray(answer)) return [];
  const builds = new Map<string, Quant & { parts: number }>();
  for (const f of answer) {
    const path = typeof f?.path === "string" ? f.path : "";
    if (!/\.gguf$/i.test(path) || !isNum(f.size)) continue;
    // Its helpers: a projector, an adapter, the data a quantiser reads, a draft.
    if (/mmproj|imatrix|[-_.]lora[-_.]/i.test(path) || draftKind(path) || unreadFormat(path)) continue;
    const stem = path.replace(PART, "").replace(/\.gguf$/i, "");
    const name = quantIn(stem) ?? stem;
    const parts = Number(PART.exec(path)?.[1] ?? 1);
    const key = `${stem} ${parts}`;
    const build = builds.get(key) ?? { name, files: [] as string[], bytes: 0, parts };
    build.files.push(path);
    build.bytes += f.size;
    builds.set(key, build);
  }
  return [...builds.values()]
    .filter((b) => b.files.length === b.parts)
    .map(({ name, files, bytes }) => ({ name, files: files.sort(), bytes }))
    .sort((a, b) => a.bytes - b.bytes);
}

/** Whether one of the server's models is this build. */
export function isHere(quant: Quant, repo: string, models: readonly ModelEntry[]): boolean {
  const [first] = quant.files;
  const alone = quant.files.length === 1 && !first.includes("/");
  return models.some((m) => {
    if (m.source) return m.source.repo === repo && m.source.file === first;
    // A file in the model directory says nothing of where it is from. Its
    // name is enough for one that would be saved under it.
    const name = m.path?.split(/[\\/]/).at(-1);
    return name === first.split("/").at(-1) && (alone || m.size_bytes === quant.bytes);
  });
}

async function answerOf(url: string, signal?: AbortSignal): Promise<Response> {
  const answer = await fetch(url, { signal, credentials: "omit", referrerPolicy: "no-referrer" });
  if (answer.status === 401 || answer.status === 404)
    throw new Error("Hugging Face has no public repo of that name.");
  if (answer.status === 429)
    throw new Error("Hugging Face asks to wait a few minutes before the next search.");
  if (!answer.ok) throw new Error(`Hugging Face answered ${answer.status}.`);
  return answer;
}

const ask = async (url: string, signal?: AbortSignal): Promise<unknown> =>
  (await answerOf(url, signal)).json();

export const searchHub = async (query: string, sort: HubSort, signal?: AbortSignal) =>
  parseRepos(await ask(searchUrl(query, sort), signal));

/** The one repo of that name. */
export async function hubRepo(id: string, signal?: AbortSignal): Promise<HubRepo> {
  const params = new URLSearchParams(FIELDS.map((field): [string, string] => ["expand[]", field]));
  const answer = await ask(`${HUB}/api/models/${id}?${params}`, signal);
  const [repo] = parseRepos([answer]);
  if (!repo) throw new Error("Hugging Face has no public repo of that name.");
  return repo;
}

/** The address of a list's next page, from its `Link` header. */
export function nextPage(link: string | null): string | null {
  const url = /<([^>]+)>\s*;\s*rel="next"/.exec(link ?? "")?.[1];
  return url?.startsWith(`${HUB}/api/`) ? url : null;
}

/** Of a thousand files each. */
const MOST_PAGES = 5;

export async function repoFiles(id: string, signal?: AbortSignal): Promise<RepoFiles> {
  const files: unknown[] = [];
  let url: string | null = `${HUB}/api/models/${id}/tree/main?recursive=true`;
  for (let page = 0; url && page < MOST_PAGES; page++) {
    const answer = await answerOf(url, signal);
    const some: unknown = await answer.json();
    if (Array.isArray(some)) files.push(...some);
    url = nextPage(answer.headers.get("link"));
  }
  return parseFiles(files);
}

/** A model's own description, without the header the Hub reads. */
export async function readme(id: string, signal?: AbortSignal): Promise<string> {
  const answer = await fetch(`${HUB}/${id}/raw/main/README.md`, {
    signal,
    credentials: "omit",
    referrerPolicy: "no-referrer",
  });
  if (answer.status === 401 || answer.status === 403)
    throw new Error("Its owner asks you to accept terms on Hugging Face before reading it.");
  if (answer.status === 404) return "";
  if (!answer.ok) throw new Error(`Hugging Face answered ${answer.status}.`);
  return readmeBody(await answer.text());
}

const README_MOST = 100_000;

/** The text after the header, cut where it would slow the page. */
export function readmeBody(text: string): string {
  const body = text.replace(/^\uFEFF?---\r?\n[^]*?\r?\n---[ \t]*(\r?\n|$)/, "").trim();
  return body.length > README_MOST ? `${body.slice(0, README_MOST)}\n\n…` : body;
}

/** Where a link in a repo's README leads; `null` for one that is no web page. */
export function readmeLink(id: string, href: string): string | null {
  // A heading of the page itself.
  if (href.startsWith("#")) return `${repoPage(id)}${href}`;
  try {
    const url = new URL(href.startsWith("/") ? href : href.replace(/^\.\//, ""), `${HUB}/${href.startsWith("/") ? "" : `${id}/blob/main/`}`);
    return /^https?:$/.test(url.protocol) ? url.href : null;
  } catch {
    return null;
  }
}

export const repoPage = (id: string) => `${HUB}/${id}`;
