// What a file in the model directory is for.
//
// `/admin/models` lists every GGUF it finds. Two kinds cannot be chatted
// with: a multimodal projector (`arch: "clip"`), which gives a text model
// its eyes, and a file that states no architecture at all, such as an
// image-generation model.

import type { ModelEntry } from "./api.ts";

export type FileKind = "model" | "projector" | "other";

export function fileKindOf(entry: Pick<ModelEntry, "arch" | "path">): FileKind {
  if (entry.arch === "clip") return "projector";
  // A checkpoint DIRECTORY states no architecture either, and loads.
  if (!entry.arch && /\.gguf$/i.test(entry.path ?? "")) return "other";
  return "model";
}

/** It turns text into vectors and writes none, so it has no speed to show. */
export const isEmbedder = (entry: Pick<ModelEntry, "arch">) =>
  /bert|embed/i.test(entry.arch ?? "");

/** What the chat's menus offer. */
export const canChat = (entry: Pick<ModelEntry, "arch" | "path" | "incomplete">) =>
  fileKindOf(entry) === "model" && !isEmbedder(entry) && !entry.incomplete;

/** An id without its quantisation and without the word mmproj:
 * `mmproj-Qwen2-VL-2B-Q8_0` and `Qwen2-VL-2B-Q4_K_M` are one model. */
export function modelStem(id: string): string {
  let stem = id.toLowerCase().replace(/(^|[-_.])mmproj([-_.]model)?(?=[-_.]|$)/g, "");
  let before;
  do {
    before = stem;
    stem = stem.replace(/[-_.](i?q\d+(_[a-z0-9]+)*|ud|bf16|fp?16|f?p?32|qat)$/i, "");
  } while (stem !== before);
  return stem.replace(/^[-_.]+|[-_.]+$/g, "");
}

/**
 * The projector that belongs to `entry`, by name, or `null`.
 *
 * Names are the only link the two files have before a load. A wrong pair
 * is not silent: the server checks the projector against the model and
 * refuses the load.
 */
export function projectorFor(
  entry: Pick<ModelEntry, "id" | "arch" | "path">,
  models: readonly ModelEntry[],
): ModelEntry | null {
  if (fileKindOf(entry) !== "model") return null;
  const stem = modelStem(entry.id);
  if (!stem) return null;
  return (
    models.find((m) => fileKindOf(m) === "projector" && modelStem(m.id) === stem) ?? null
  );
}

/** The body of `POST /admin/models/load` for `entry`, its projector
 * included when there is one. */
export function loadBody(
  id: string,
  models: readonly ModelEntry[],
): { id: string; mmproj?: string } {
  const entry = models.find((m) => m.id === id);
  const projector = entry && projectorFor(entry, models);
  return projector ? { id, mmproj: projector.id } : { id };
}

/**
 * What to call the model that is serving: its file's name.
 *
 * `/v1/models` answers with the name written INSIDE the file, which is
 * what requests must use and is not always a name: some published
 * files say `4cd563d5a96af9e7c738b76cd89a0a200db7608f`. The file name is
 * also what the model menu lists, so the two agree.
 */
export function servedLabel(id: string, path: unknown): string {
  if (typeof path !== "string") return id;
  const file = path.split(/[\\/]/).filter(Boolean).at(-1) ?? "";
  return file.replace(/\.gguf$/i, "").replace(/-\d{5}-of-\d{5}$/, "") || id;
}
