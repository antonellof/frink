// Who made a model, told from its name: few files say it themselves.

// Meta has two accounts, and the logo of `meta-llama` is not in the middle of
// its picture.
/** The start of a name, and its maker's account on Hugging Face. The first
 * that fits is taken, so a longer start goes before a shorter one. */
const MAKERS: readonly [string, string][] = [
  ["llama", "meta-models"],
  ["meta-llama", "meta-models"],
  ["codellama", "codellama"],
  ["muse", "meta-models"],
  ["gemma", "google"],
  ["t5gemma", "google"],
  ["embeddinggemma", "google"],
  ["medgemma", "google"],
  ["qwen", "Qwen"],
  ["qwq", "Qwen"],
  ["qvq", "Qwen"],
  ["gte", "Alibaba-NLP"],
  ["deepseek", "deepseek-ai"],
  ["gpt-oss", "openai"],
  ["whisper", "openai"],
  ["mistral", "mistralai"],
  ["mixtral", "mistralai"],
  ["ministral", "mistralai"],
  ["magistral", "mistralai"],
  ["devstral", "mistralai"],
  ["codestral", "mistralai"],
  ["pixtral", "mistralai"],
  ["voxtral", "mistralai"],
  ["phi", "microsoft"],
  ["lfm", "LiquidAI"],
  ["minicpm", "openbmb"],
  ["smollm", "HuggingFaceTB"],
  ["smolvlm", "HuggingFaceTB"],
  ["granite", "ibm-granite"],
  ["glm", "zai-org"],
  ["chatglm", "zai-org"],
  ["kimi", "moonshotai"],
  ["minimax", "MiniMaxAI"],
  ["nemotron", "nvidia"],
  ["command", "CohereLabs"],
  ["aya", "CohereLabs"],
  ["cohere", "CohereLabs"],
  ["c4ai", "CohereLabs"],
  ["olmo", "allenai"],
  ["molmo", "allenai"],
  ["falcon", "tiiuae"],
  ["exaone", "LGAI-EXAONE"],
  ["hunyuan", "tencent"],
  ["hy", "tencent"],
  ["ernie", "baidu"],
  ["internlm", "internlm"],
  ["internvl", "OpenGVLab"],
  ["yi", "01-ai"],
  ["jamba", "ai21labs"],
  ["grok", "xai-org"],
  ["seed", "ByteDance-Seed"],
  ["starcoder", "bigcode"],
  ["stablelm", "stabilityai"],
  ["bge", "BAAI"],
  ["nomic", "nomic-ai"],
  ["jina", "jinaai"],
  ["snowflake", "Snowflake"],
  ["hermes", "NousResearch"],
  ["rwkv", "RWKV"],
  ["inkling", "thinkingmachines"],
  ["ling", "inclusionAI"],
  ["plamo", "pfnet"],
];

/** The maker's account, or `null` for a name nobody is known by. */
export function makerOf(model: string): string | null {
  const name = (model.trim().split("/").at(-1) ?? "").toLowerCase().replace(/^mmproj-/, "");
  // A start is a whole word: `phi-4` and `phi4` are Phi, `philosopher` is not.
  const fits = (start: string) => name.startsWith(start) && !/[a-z]/.test(name.charAt(start.length));
  return MAKERS.find(([start]) => fits(start))?.[1] ?? null;
}

/** Logos as wide as their picture, which a round corner would cut. */
const WIDE: ReadonlySet<string> = new Set(["BAAI", "01-ai", "jinaai", "pfnet"]);
export const isWide = (maker: string) => WIDE.has(maker);

/** The picture of an account. The request says which maker, not which model. */
export const iconOf = (maker: string) => `https://huggingface.co/api/avatars/${encodeURIComponent(maker)}`;
