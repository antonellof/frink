// A model's name, taken apart for its label: "Llama-3.2-1B-Instruct-Q4_K_M"
// is Llama-3.2, 1B, Instruct, in Q4_K_M.

export type ModelName = { name: string; size: string | null; tags: string[]; quant: string | null };

const QUANT = /^(?:UD-)?(?:I?Q\d+(?:_\w+)?|B?F16|F32|TQ\d_\d|MXFP4|NVFP4)$/i;
/** `7B`, `1.5B`, `270M`, `8x7B`, `E2B`, `A1B`. */
const SIZE = /^(?:\d+x)?[AE]?\d+(?:\.\d+)?[KMBT]$/i;

export function modelName(id: string): ModelName {
  const words = id.trim().replace(/\.gguf$/i, "").split(/[\s-]+/).filter(Boolean);
  const last = words.at(-1);
  const quant = words.length > 1 && last && QUANT.test(last) ? (words.pop() ?? null) : null;
  // The first word is the name, whatever it looks like.
  const at = words.findIndex((word, i) => i > 0 && SIZE.test(word));
  if (at < 0) return { name: words.join("-") || id, size: null, tags: [], quant };
  let end = at + 1;
  while (end < words.length && SIZE.test(words[end])) end++;
  return {
    name: words.slice(0, at).join("-"),
    size: words.slice(at, end).join("-"),
    tags: words.slice(end),
    quant,
  };
}
