# CLAUDE.md

Guidance for agents working in this repo.

## What this is

Frink: a pure-Rust GGUF inference engine (CPU, Metal, CUDA) with an
OpenAI-compatible server. The goal is to be the Rust alternative to
llama.cpp: same models, same commands, same tokens, same or better
speed. Read [`docs/plans/north-star.md`](docs/plans/north-star.md) for
the ranking and [`docs/adr/`](docs/adr/README.md) for the decisions
behind every rule below.

Status: **121** architectures run with evidence
(`capability::AUDITED_GENERIC_GQA`), 34 more have dedicated engines,
and everything else refuses by name. Do not restate the counts
elsewhere; `crates/frink-models/tests/documented_counts.rs` pins this
line.

## Commands

```bash
cargo build --workspace
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings      # also with --release
cargo fmt --all

cargo build --workspace --features cuda
cargo test -p frink-cuda --features cuda -- --ignored      # needs a GPU
cargo build -p frink-cli -p frink-server --features rocm   # AMD, exclusive with cuda
cargo test -p frink-cuda --features rocm -- --ignored census   # needs libhiprtc, no GPU
cargo build -p frink-cli -p frink-server --features metal
cargo test -p frink-metal --features metal -- --ignored    # needs Metal

./target/debug/frink -m model.gguf -p "Hi" -n 64 --temp 0 --no-cnv
./target/debug/frink -m model.gguf -p "Hi" -n 64 -ngl 99   # Metal
./target/debug/frink parity -m model.gguf \
    --dumper target/llama_logits --dumper target/llama_logits_scratch
scripts/oracle.sh     # CI's oracle: libllama at the pin, goldens regenerated, parity on every fixture
./target/debug/frink archs | caps | inspect <gguf>
FRINK_MODEL_PATH=model.gguf ./target/debug/frink-server

./target/release/frink bench -m model.gguf -p 512 -n 128 --compare
./target/release/frink bench --suite --fit-host --skip-missing
```

The llama.cpp reference is a source build at the commit in
`tools/llama_cpp_pin`. Check that a local llama.cpp checkout is at that
commit before reading it; `tools/build_llama_logits.sh` builds the parity
dumper against it. Build it twice (see the script): with one reference,
`frink parity` cannot call a K-quant result wrong.

## Rules

Each rule has an ADR with the reason. Read it before arguing with the
rule.

- **llama.cpp is the oracle** ([0001](docs/adr/0001-llama-cpp-is-the-reference.md)).
  Read the upstream graph, `llama-graph.cpp` and the loader's key reads
  before writing. When frink disagrees, assume frink is wrong.
- **Refuse, never approximate** ([0002](docs/adr/0002-refuse-rather-than-approximate.md)).
  Return `Result` and name what is missing. A refusal is coverage.
- **One file per architecture** ([0003](docs/adr/0003-one-file-per-architecture.md)).
  New architectures go in their own file mirroring
  `src/models/<arch>.cpp`.
- **Parameterise, never copy a code path** ([0004](docs/adr/0004-one-path-per-layer.md)).
  Where two structures must agree, make disagreement fail to compile
  or fail a test.
- **llama.cpp's flags mean the same here** ([0005](docs/adr/0005-same-commands-as-llama-cpp.md)).
  A flag accepted but not honoured is an error.
- **Measure on quiet, rented hardware** ([0006](docs/adr/0006-measurement.md)).
  Agents never benchmark.
- **Numerics follow ggml** ([0009](docs/adr/0009-numerics-follow-ggml.md)).
  Quant layouts, f16 KV, the sampler order and tokenisation match
  llama.cpp. An unlisted deviation is a bug.
- **Coverage before speed** ([0010](docs/adr/0010-coverage-before-speed.md)).
  Check the kernel matrix before profiling; close a missing kernel
  before tuning an existing one.
- **Goldens come from the oracle** ([0011](docs/adr/0011-the-oracle-runs-in-ci.md)).
  A model-level golden is a cache of libllama's answer, never a value
  frink produced.
- **Small files, few crates** ([0008](docs/adr/0008-small-files-few-crates.md)).
  Split a file before it passes ~1000 lines. No new crate for one user.
  Delete dead code. `crates/frink-models/tests/file_sizes.rs` holds the
  list of files already past the limit; it only shrinks.
- **Issues track work, plans are short-lived** ([0007](docs/adr/0007-issues-plans-adrs.md)).
  The north star is the only ranking. A plan is deleted when its work
  lands, and its lasting decisions go into an ADR.

Rust specifics:

- Clippy with `-D warnings` is a gate, in debug and release.
- `unsafe` needs a `// SAFETY:` comment and a scalar twin it is tested
  against.
- A trait whose implementors must hold an invariant for memory safety is
  an `unsafe trait` whose `# Safety` section names the invariant, so an
  implementation that has not read it cannot be written in safe code.
  A runtime check is not always available: nothing portable can ask an
  allocation how big it is, so `unsafe` is the check (ADR 0004).
- Borrow on per-token paths; hoist feature probes out of loops.
- Tests live in `#[cfg(test)]` beside the code. Sabotage a new test
  once, grep that the mutation landed, and see it go red.
- Never un-ignore a CUDA or Metal hardware test without the hardware.

## Adding an architecture

1. Grep llama.cpp's `src/models/*.cpp` for every op the new graph uses
   and note which other graphs share it.
2. Read the converter's base class and the loader's key reads; keys
   that are dead upstream stay dead here.
3. Write a synthetic fixture that can tell the candidate forms apart (a
   clamp that binds, a permutation that is not the identity).
4. Build a libllama golden; check first-token logits and a greedy
   multi-step decode.
5. Add the row, update the triage, and keep `cargo test --workspace`
   green.

## Docs match the code

The docs (README, `docs/`, plans, ADRs, the roadmap, this file) describe
the code as it is, one to one. A change to behaviour, a flag, an env
var, a kernel selection rule, a known gap or an issue's state updates
every doc that states it in the same PR. What was learned while doing
the work (a cause found, a limit measured) goes into the doc that owns
the topic, not only into the commit message. A doc that disagrees with
the code is a bug in the doc.

## Before opening a PR

- It closes or advances a named issue, and says which.
- `cargo fmt --all`, clippy with `-D warnings` in debug and `--release`,
  and `cargo test --workspace` are green.
- Anything that changes tokens has `frink parity` evidence; anything
  that needs hardware lists the exact commands still to run.
- New tests were sabotaged once and went red.
- Docs that state what changed are updated in the same PR, and no
  count is restated outside the one place a test pins it.

## Picking work

See [the end of the north star](docs/plans/north-star.md#picking-the-next-task).
Issues, branches, pull requests and releases are in
[`CONTRIBUTING.md`](CONTRIBUTING.md).

## Working with agents

- One worktree per agent (`isolation: "worktree"`).
- Do not redo an agent's task while it runs.
- Agents implement and open a PR. They do not tag, publish,
  force-push, rent hardware or benchmark. A kernel merges only after
  its hardware tests ran on real hardware.
- Clean cargo output often. Each `target/` is 10 to 40 GB and the
  laptop disk is shared by every worktree. Run `df -h .` before a full
  build and delete `target/` dirs of finished worktrees when under
  30 GB free. Delete your own worktree's `target/` once your PR is
  green or merged. Only ever delete `target/`, never source.

## Layout

```
frink-gguf + frink-quant → frink-core → frink-moe → frink-models
                                                  → frink-cli / frink-server
frink-api        wire DTOs, serde only
frink-cuda / frink-metal / frink-vulkan   kernels, below frink-core
                    (frink-cuda's `rocm` feature: the same stack over HIP, AMD)
frink-safetensors   beside frink-gguf
frink-inference     published library: `Model`, and the crates re-exported
ui/                 Frink Studio, a standalone web app (`npm run check`)
scripts/            fixture generators (`make_<arch>_fixture.py`), oracle.sh
tools/              the llama.cpp pin and the oracle's dumpers
```

The FreeToken port (Apache-2.0) lives in `frink-core` (expert
residency) and `frink-server::policy` (serving).
[`docs/THIRD_PARTY_NOTICES.md`](docs/THIRD_PARTY_NOTICES.md) is a
licence obligation and must stay accurate.

The site at https://antonellof.github.io/frink/ is `docs/` built by
[`website/`](website/README.md): guides in `docs/guide/`, the files below as
the reference.

Docs: [`docs/reference/`](docs/reference/index.md) and `docs/guide/` for
users, in plain short pages; in depth, [`docs/FEATURES.md`](docs/FEATURES.md),
[`docs/CLI.md`](docs/CLI.md), [`docs/MODELS.md`](docs/MODELS.md),
[`docs/API.md`](docs/API.md), [`docs/CONFIG.md`](docs/CONFIG.md),
[`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

Never add Co-Authored-By, Claude-Session, or Generated with Claude Code
lines to commit messages or PR bodies.
