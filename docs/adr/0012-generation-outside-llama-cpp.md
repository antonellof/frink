# 0012. Generation llama.cpp does not do has no oracle

Status: Proposed
Date: 2026-12-18

## Context

Users ask for image generation (Qwen-Image, FLUX, Stable Diffusion)
next to text, vision and speech. Frink holds every output to libllama
at the pin ([ADR 0001](0001-llama-cpp-is-the-reference.md),
[ADR 0011](0011-the-oracle-runs-in-ci.md)), and at the pin llama.cpp
has no image-generation pipeline. Its `examples/diffusion` is text
diffusion (LLaDA- and Dream-style language models), not images. Speech
is different: llama.cpp generates audio through `libmtmd`
(`llama-tts`, `/tts`, `/v1/audio/speech`), so text-to-speech has an
oracle and is roadmap work (#855).

Qwen-Image is a diffusion transformer (MMDiT) with a Qwen2.5-VL text
encoder and a VAE decoder, driven by a sampler schedule over many
steps. These models are served by stable-diffusion.cpp, a separate
ggml project with its own release cadence, graphs and sampler code.

## Decision

Frink does not generate images while llama.cpp does not. It serves no
image-generation endpoint, and an image-generation GGUF is refused by
its architecture name like any architecture frink does not serve.

Taking it on means accepting a second oracle. That is a new ADR that
names the project (stable-diffusion.cpp is the candidate), how its
commit is pinned and moved, what CI builds and checks against it (the
latents after each sampler step and the decoded pixels, at a stated
tolerance), and which commands and endpoints frink mirrors under
[ADR 0005](0005-same-commands-as-llama-cpp.md). Until that ADR is
accepted, no image-generation code lands.

## Consequences

- The text encoder these pipelines use (Qwen2.5-VL) arrives anyway
  through #407, so a later start is cheaper.
- A second oracle doubles what moving the pin costs: two projects, two
  censuses, two sets of goldens. That cost, not the model code, is what
  the follow-up ADR has to justify.
- If llama.cpp adds image generation, this ADR is superseded by one
  that folds it into ADR 0001's oracle like any other graph.
