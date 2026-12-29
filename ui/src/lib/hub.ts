// Models on Hugging Face, asked for straight from this browser and only
// while the Explore page is open. Nothing about the chats goes there.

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
    const gguf = m.gguf ?? {};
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

const QUANT = /(?:^|[-_.])((?:ud-|i1-)?(?:i?q\d[a-z0-9_]*|tq\d[a-z0-9_]*|mxfp\d|bf16|f16|f32|fp16))(?=[-_.]|$)/gi;
const PART = /-\d{5}-of-(\d{5})\.gguf$/i;

const DRAFTS: Record<string, string> = {
  mtp: "MTP",
  dflash: "DFlash",
  dflash2: "DFlash 2",
  dspark: "DSpark",
  eagle3: "EAGLE-3",
  draft: "Draft",
};

/** Drafts are named by their first word: `mtp-Model-Q8_0.gguf`. A model
 * with `MTP` further on in its name is a whole model. */
const draftKind = (path: string): string | null =>
  DRAFTS[/^([a-z0-9]+)[-_.]/i.exec(path)?.[1].toLowerCase() ?? ""] ?? null;

export function parseFiles(answer: unknown): RepoFiles {
  const paths: string[] = Array.isArray(answer) ? answer.map((f) => String(f?.path ?? "")) : [];
  const draft = paths.filter((p) => /^[^/]+\.gguf$/i.test(p)).map(draftKind).find(Boolean) ?? null;
  return { quants: parseQuants(answer), draft };
}

/** The builds in a repo's file list, smallest first. A folder's files are
 * left out: the server saves by bare name. */
export function parseQuants(answer: unknown): Quant[] {
  if (!Array.isArray(answer)) return [];
  const builds = new Map<string, Quant & { parts: number }>();
  for (const f of answer) {
    const path = typeof f?.path === "string" ? f.path : "";
    if (!/\.gguf$/i.test(path) || path.includes("/") || !isNum(f.size)) continue;
    // Its helpers: a projector, an adapter, the data a quantiser reads, a draft.
    if (/mmproj|imatrix|[-_.]lora[-_.]/i.test(path) || draftKind(path)) continue;
    const stem = path.replace(PART, "").replace(/\.gguf$/i, "");
    const name = [...stem.matchAll(QUANT)].at(-1)?.[1].toUpperCase() ?? stem;
    const parts = Number(PART.exec(path)?.[1] ?? 1);
    const build = builds.get(stem) ?? { name, files: [] as string[], bytes: 0, parts };
    build.files.push(path);
    build.bytes += f.size;
    builds.set(stem, build);
  }
  return [...builds.values()]
    .filter((b) => b.files.length === b.parts)
    .map(({ name, files, bytes }) => ({ name, files: files.sort(), bytes }))
    .sort((a, b) => a.bytes - b.bytes);
}

async function ask(url: string, signal?: AbortSignal): Promise<unknown> {
  const answer = await fetch(url, { signal, credentials: "omit", referrerPolicy: "no-referrer" });
  if (answer.status === 401 || answer.status === 404)
    throw new Error("Hugging Face has no public repo of that name.");
  if (answer.status === 429)
    throw new Error("Hugging Face asks to wait a few minutes before the next search.");
  if (!answer.ok) throw new Error(`Hugging Face answered ${answer.status}.`);
  return answer.json();
}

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

export const repoFiles = async (id: string, signal?: AbortSignal) =>
  parseFiles(await ask(`${HUB}/api/models/${id}/tree/main`, signal));

export const repoPage = (id: string) => `${HUB}/${id}`;
