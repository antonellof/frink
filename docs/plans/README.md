# Plans

Every file in this directory is listed here once.

## The roadmap

- **[`north-star.md`](north-star.md)** is the goal, where the project
  stands against it, and the only ranking of the work. Each item is a
  GitHub issue.

Decisions live in [`../adr/`](../adr/README.md). A plan here is the
design of one item in flight. When it lands, its lasting decisions
become ADRs and the plan is deleted; git history is the archive
([ADR 0007](../adr/0007-issues-plans-adrs.md)).

## Design docs, one per item in flight

- **[`repo-review.md`](repo-review.md)**, the review of 2026-12-26: what
  it found in the code, the rules and the docs, what was checked, and
  the order to fix it in.
- **[`faster-serving.md`](faster-serving.md)**, drafters, overlapped
  scheduling, kernels and several GPUs (#533, #537, #928, #27).
- **[`out-of-core-moe.md`](out-of-core-moe.md)**, running a MoE whose
  weights exceed RAM (#406).
- **[`deepseek4.md`](deepseek4.md)**, DeepSeek-V4 and V4.1 on their
  own engine (#538, #406): the graphs, how they are held to libllama, and
  what a real file needs.
- **[`nemochonk.md`](nemochonk.md)**, Mistral 5 on its own engine (#885,
  #538, #406): the graph, how it is held to libllama, and what running
  Flash takes.
- **[`qwen4exp.md`](qwen4exp.md)**, Qwen4 on its own engine (#1086): the
  graph, how it is held to libllama, its MTP block as a drafter, and images.
- **[`mla-dsa.md`](mla-dsa.md)**, the latent attention with an indexer that
  GLM-5.2, GLM-5.4, Kimi Linear, Kimi K3 (GGUF), Kimi K3.1, Ling 3.0, Raon-1 mini, Xing 4.0, Hy4, Hy4 Flash, DeepSeek-V3.2, dots3-note, Mistral Large 4 and
  GLM-5.3-Flash share (#1152).
- **[`glm5-next.md`](glm5-next.md)**, GLM-5.3-Flash on its own engine
  (#1100): the graph, its Metal run, how it is held to libllama, and the MTP
  and image steps left.
- **[`amd.md`](amd.md)**, ROCm on RDNA and CDNA, the Ryzen AI NPU spike,
  and Vulkan for every Radeon (#494).
- **[`multimodal.md`](multimodal.md)**, image input through an mmproj
  (#407): the projector order, the steps, and the mtmd oracle.

## Audits

Each is held to the code by a test, so it stays until it is replaced.

- **[`parity-audit-2026-12-29.md`](parity-audit-2026-12-29.md)**, the
  llama.cpp surface at the pinned commit. `tests/oracle_manifest.rs`
  holds its title to `tools/llama_cpp_pin`; the next pin move replaces
  it with that pin's audit.
- **[`serving-parity-audit.md`](serving-parity-audit.md)**, continuous
  batching, paged KV, prefix caching and cache-aware admission read
  against the code, every claim carrying the line that decides it
  (`documented_serving.rs` holds the citations).

## The rules that keep being re-learned

**A plan's own status field is a claim, not evidence.** Verify against
the code. A merged PR once marked `paged-decode-path` complete while it
returned wrong tokens on Metal.

**One agent owns a file.** Two branches editing the same file produce a
merge nobody can review, and this project has already had one branch
silently revert three others.

**No agent runs benchmarks.** Measurement needs a quiet host, and a
loaded run reads 25-45% low.

**Refusing is not a defect.** llama.cpp will often run something
approximately. This project stops and names what is missing. A refusal
is a gap in coverage, not a bug.
