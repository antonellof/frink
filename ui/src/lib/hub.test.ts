import assert from "node:assert/strict";
import { test } from "node:test";
import type { ModelEntry } from "./api.ts";
import { isHere, nextPage, parseFiles, parseQuants, parseRepos, readmeBody, readmeLink, searchUrl } from "./hub.ts";
import { bestQuant, fitOf, machineLine, modelRoom, picksFor, runsHere } from "./machine.ts";
import { activeShare, estimate, parseSamples, withSample } from "./speed.ts";

const GB = 1024 ** 3;
const file = (path: string, gb: number) => ({ path, size: gb * GB, type: "file" });

test("a search asks for GGUF files", () => {
  const all = new URL(searchUrl("", "downloads")).searchParams;
  assert.equal(all.get("filter"), "gguf");
  assert.equal(all.get("search"), null);
  assert.ok(all.getAll("expand[]").includes("gguf"));
  const some = new URL(searchUrl("qwen & co", "createdAt")).searchParams;
  assert.equal(some.get("search"), "qwen & co");
  assert.equal(some.get("sort"), "createdAt");
});

test("a repo is read with what it says, and nothing is made up for the rest", () => {
  const [full, bare, painter] = parseRepos([
    {
      id: "someone/Model-7B-Instruct-GGUF",
      downloads: 5,
      gated: "manual",
      pipeline_tag: "text-generation",
      gguf: { architecture: "llama", total: 7e9, context_length: 4096 },
    },
    { id: "someone/other_model" },
    { id: "someone/painter", pipeline_tag: "text-to-image" },
    { id: "no-owner" },
    null,
  ]);
  assert.equal(full.name, "Model-7B-Instruct");
  assert.equal(full.arch, "llama");
  assert.equal(full.gated, true);
  assert.equal(bare.name, "other model");
  assert.equal(bare.arch, null);
  assert.equal(bare.downloads, null);
  assert.deepEqual([full.writes, bare.writes, painter.writes], [true, null, false]);
  assert.deepEqual(parseRepos({ error: "no" }), []);
});

test("a build is its file or all of its parts, and helpers are not builds", () => {
  const quants = parseQuants([
    file("M-Q8_0.gguf", 8),
    file("M-Q4_K_M.gguf", 4),
    file("M-UD-Q2_K_XL.gguf", 2),
    file("M-BF16-00001-of-00002.gguf", 9),
    file("M-BF16-00002-of-00002.gguf", 7),
    file("M-F32-00001-of-00002.gguf", 30),
    file("mmproj-F16.gguf", 1),
    file("M.imatrix.gguf", 0.1),
    file("M-LoRA.gguf", 0.1),
    file("dspark-M-Q8_0.gguf", 0.5),
    file("sub/M-Q6_K.gguf", 6),
    file("README.md", 1),
  ]);
  assert.deepEqual(
    quants.map((q) => [q.name, q.files.length, q.bytes / GB]),
    [
      ["UD-Q2_K_XL", 1, 2],
      ["Q4_K_M", 1, 4],
      ["Q6_K", 1, 6],
      ["Q8_0", 1, 8],
      ["BF16", 2, 16],
    ],
  );
});

test("builds in folders are listed whole, and helpers in folders are not", () => {
  const files = parseFiles([
    { path: "UD-Q4_K_M", size: 0, type: "directory" },
    file("BF16/M-BF16-00001-of-00002.gguf", 36),
    file("BF16/M-BF16-00002-of-00002.gguf", 35),
    file("UD-Q4_K_M/M-UD-Q4_K_M-00002-of-00002.gguf", 11),
    file("UD-Q4_K_M/M-UD-Q4_K_M-00001-of-00002.gguf", 24),
    file("Q8_0/M-Q8_0-00001-of-00002.gguf", 38),
    file("MTP/mtp-M-Q8_0.gguf", 2),
    file("MTP/M-Q8_0.gguf", 2),
    file("mmproj/M-F16.gguf", 1),
    file("NVFP4/model.gguf", 20),
    file("Q5_K_M/model.gguf", 25),
    file("Q6_K/model.gguf", 28),
    file("plain/other.gguf", 40),
  ]);
  assert.deepEqual(
    files.quants.map((q) => [q.name, q.bytes / GB]),
    [
      ["Q5_K_M", 25],
      ["Q6_K", 28],
      ["UD-Q4_K_M", 35],
      ["plain/other", 40],
      ["BF16", 71],
    ],
  );
  // The server is asked for the first: it stands for all.
  assert.deepEqual(files.quants[2].files, [
    "UD-Q4_K_M/M-UD-Q4_K_M-00001-of-00002.gguf",
    "UD-Q4_K_M/M-UD-Q4_K_M-00002-of-00002.gguf",
  ]);
  assert.deepEqual([files.draft, files.unread], ["MTP", ["NVFP4"]]);
});

test("a build is here by what the server says of it, or by its name", () => {
  const build = (...files: string[]) => ({ name: "", files, bytes: 100 });
  const model = (path: string, size_bytes: number, source?: ModelEntry["source"]): ModelEntry => ({
    id: "m",
    path,
    size_bytes,
    source,
  });
  const q4 = build("Q4/m.gguf");
  const q8 = build("Q8/m.gguf");
  const saved = [model("/models/m-1234/m.gguf", 100, { repo: "a/b", file: "Q4/m.gguf" })];
  assert.equal(isHere(q4, "a/b", saved), true);
  assert.equal(isHere(q8, "a/b", saved), false, "a build of the same file name");
  assert.equal(isHere(q4, "c/b", saved), false, "another repo's");
  // Put there by hand, or by an older server.
  assert.equal(isHere(build("m.gguf"), "a/b", [model("C:\\models\\m.gguf", 7)]), true);
  const split = build("m-00001-of-00002.gguf", "m-00002-of-00002.gguf");
  assert.equal(isHere(split, "a/b", [model("/models/m-00001-of-00002.gguf", 100, null)]), true);
  assert.equal(isHere(split, "a/b", [model("/models/m-00001-of-00002.gguf", 60, null)]), false, "half of it");
  assert.equal(isHere(q8, "a/b", [model("/models/m.gguf", 60)]), false);
  assert.equal(isHere(q4, "a/b", []), false);
});

test("a long file list goes on at the Hub, and nowhere else", () => {
  const next = "https://huggingface.co/api/models/a/b/tree/main?recursive=true&cursor=x";
  assert.equal(nextPage(`<${next}>; rel="next"`), next);
  assert.equal(nextPage('<https://example.com/api/x>; rel="next"'), null);
  assert.equal(nextPage(`<${next}>; rel="prev"`), null);
  assert.equal(nextPage(null), null);
});

test("a draft is told from a whole model with the same word in its name", () => {
  const whole = parseFiles([file("M-MTP-Q8_0.gguf", 8), file("sub/mtp-M.gguf", 1)]);
  assert.deepEqual([whole.quants.length, whole.draft], [1, "MTP"]);
  const both = parseFiles([file("M-Q8_0.gguf", 8), file("dflash-M-Q8_0.gguf", 1)]);
  assert.deepEqual([both.quants.length, both.draft], [1, "DFlash"]);
  assert.deepEqual(parseFiles(null), { quants: [], draft: null, unread: [] });
});

test("a repo that is known by its draft is not judged by it", () => {
  const [repo] = parseRepos([{ id: "a/M-9B-gguf", gguf: { architecture: "dflash", total: 1.4e9 } }]);
  assert.deepEqual([repo.arch, repo.params], [null, null]);
  const files = parseFiles([
    file("M-9B-DFlash2-Q8_0.gguf", 1.5),
    file("M-9B-PQ2_0-MTP-Q8_0.gguf", 2.7),
    file("M-9B-PQ2_0.gguf", 2.4),
    file("M-9B-Q2_0.gguf", 2.6),
    file("M-9B-PTQ1_0.gguf", 2),
    file("M-9B-TQ2_0.gguf", 2.5),
    file("M-9B-Q1_0.gguf", 1.4),
    file("M-9B-NVFP4.gguf", 5),
    file("M-9B-mmproj-Q8_0.gguf", 0.6),
  ]);
  assert.deepEqual(files.quants.map((q) => q.name), ["Q1_0", "PTQ1_0", "TQ2_0", "Q2_0"]);
  assert.deepEqual([files.draft, files.unread], ["DFlash 2", ["PQ2_0", "NVFP4"]]);
});

test("the best build is the finest that fits, up to 8 bits", () => {
  const quants = parseQuants([file("M-Q4_K_M.gguf", 4), file("M-Q8_0.gguf", 8), file("M-F16.gguf", 16)]);
  const name = (gb: number) => bestQuant(quants, { gpu_memory_bytes: gb * GB })?.name;
  assert.equal(name(64), "Q8_0");
  assert.equal(name(8), "Q4_K_M");
  assert.equal(name(1), "Q4_K_M", "the smallest, when none fits");
  assert.equal(bestQuant(quants, null)?.name, "Q4_K_M", "the usual one, on an unknown machine");
  assert.equal(bestQuant([], null), null);
});

test("a model fits by the card's limit, else by a share of the memory", () => {
  assert.equal(modelRoom({ memory_bytes: 64 * GB, gpu_memory_bytes: 48 * GB }), 48 * GB);
  assert.equal(modelRoom({ memory_bytes: 64 * GB }), 48 * GB);
  assert.equal(modelRoom({}), null);
  const host = { gpu_memory_bytes: 10 * GB };
  assert.equal(fitOf(5 * GB, host)?.label, "Fits in memory");
  assert.equal(fitOf(8 * GB, host)?.label, "Just fits");
  assert.equal(fitOf(9 * GB, host)?.fits, false);
  assert.equal(fitOf(null, host), null);
  assert.equal(fitOf(5 * GB, null), null);
});

test("a family is only called unsupported when both sides are known", () => {
  const host = { architectures: ["llama"] };
  assert.equal(runsHere("llama", host), true);
  assert.equal(runsHere("newthing", host), false);
  assert.equal(runsHere(null, host), null);
  assert.equal(runsHere("newthing", {}), null);
});

test("picks are the largest that run and fit, each model once", () => {
  const repo = (id: string, params: number, more = {}) => ({
    ...parseRepos([{ id, gguf: { architecture: "llama", total: params } }])[0],
    ...more,
  });
  const repos = [
    repo("a/Small-GGUF", 1e9),
    repo("a/Good-8B-GGUF", 8e9),
    repo("b/good_8b-GGUF", 8e9),
    repo("b/Good-8B-MTP-GGUF", 8e9),
    repo("a/Good-8B-abliterated-GGUF", 9e9),
    repo("a/Asks-First-GGUF", 9e9, { gated: true }),
    repo("a/Unknown-GGUF", 9e9, { arch: "newthing" }),
    repo("a/Huge-GGUF", 400e9),
    repo("a/No-Files-GGUF", 9e9),
  ];
  const sizes: Record<string, number> = { "a/Small-GGUF": 1, "a/Huge-GGUF": 200 };
  const quants = new Map(
    repos
      .filter((r) => !r.id.includes("No-Files"))
      .map((r) => [r.id, parseFiles([file("M-Q4_K_M.gguf", sizes[r.id] ?? 5)])]),
  );
  const host = { gpu_memory_bytes: 48 * GB, architectures: ["llama"] };
  assert.deepEqual(
    picksFor(repos, quants, host).map((p) => p.repo.id),
    ["a/Good-8B-GGUF", "a/Small-GGUF"],
  );
  assert.deepEqual(picksFor(repos, quants, null), [], "nothing is put forward for an unknown machine");
});

test("a speed is judged by the nearest model that ran, or not at all", () => {
  assert.equal(estimate([], "a", 4 * GB), null);
  const ran = [
    { model: "small", bytes: 1 * GB, rate: 300 },
    { model: "large", bytes: 10 * GB, rate: 50 },
  ];
  assert.deepEqual(estimate(ran, "small", GB), { rate: 300, from: "small", measured: true });
  assert.deepEqual(estimate(ran, "x", 20 * GB), { rate: 25, from: "large", measured: false });
  assert.equal(estimate(ran, "x", GB / 2)?.from, "small");
  assert.equal(activeShare("Qwen-35B-A3.5B-Instruct"), 0.1);
  assert.equal(activeShare("Llama-8B"), 1);
  assert.equal(estimate(ran, "x-100B-A10B", 100 * GB)?.rate, 50);
});

test("a model keeps its best answer, and a broken store is an empty one", () => {
  const one = withSample([], { model: "a", bytes: 1, rate: 10 });
  assert.equal(withSample(one, { model: "a", bytes: 1, rate: 5 })[0].rate, 10);
  assert.equal(withSample(one, { model: "a", bytes: 1, rate: 20 })[0].rate, 20);
  assert.deepEqual(parseSamples([{ model: "a" }, null, 3]), []);
  assert.deepEqual(parseSamples("x"), []);
});

test("the machine is told by what is known of it", () => {
  assert.equal(machineLine(null), "");
  const chip = { processor: "Chip 1", gpu: "Chip 1", memory_bytes: 64 * GB, free_disk_bytes: 90.5 * GB };
  assert.equal(machineLine(chip), "Chip 1 · 64 GB memory · 90.5 GB free disk");
  assert.equal(machineLine({ processor: "CPU", gpu: "Card" }), "CPU · Card");
});

test("a README starts after its header, and a rule further on is not one", () => {
  assert.equal(readmeBody("---\nlicense: mit\ntags:\n- a\n---\n# Name\n\n---\nmore"), "# Name\n\n---\nmore");
  assert.equal(readmeBody("# Name\n---\na\n---\nb"), "# Name\n---\na\n---\nb");
  assert.ok(readmeBody("x".repeat(200_000)).length < 101_000);
});

test("a README's links lead to its repo, and only to web pages", () => {
  const to = (href: string) => readmeLink("a/b", href);
  assert.equal(to("./docs/x.md"), "https://huggingface.co/a/b/blob/main/docs/x.md");
  assert.equal(to("/c/d"), "https://huggingface.co/c/d");
  assert.equal(to("#use"), "https://huggingface.co/a/b#use");
  assert.equal(to("https://example.com/p?q"), "https://example.com/p?q");
  assert.equal(to("javascript:alert(1)"), null);
  assert.equal(to("file:///etc/passwd"), null);
});
