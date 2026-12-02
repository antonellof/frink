# AMD: ROCm GPUs, Ryzen AI NPUs, and every Radeon

What this page is: the plan for running frink on AMD hardware, the
research it rests on, and what each phase can and cannot be verified
with. Dated 2026-11-07. Tracked as #494.

**Status, 2026-11-29.** R1 landed (the census); R2 and R3 are compiled
but have not run on an AMD GPU. `--features rocm` builds `frink-cuda`'s
whole stack over HIP; CI's `rocm-hiprtc-census` job builds and lints it,
compiles every kernel for every RDNA (wave32) and CDNA (wave64) target
and checks the seam's HIP ABI constants against ROCm 6.4's headers (no
GPU). Phase V: Vulkan serves a decode and prefill stack, held to the
CPU and llama.cpp's decode goldens on lavapipe. The `frink verify`
evidence #409 closed on (Q8_0 and Q4_K_M) is void, because the verify
children never set `FRINK_VULKAN` (#651); with that fixed, Qwen3-1.7B
Q8_0 is token-identical to the CPU for 128 tokens on MoltenVK, and the
Q4_K_M run must be re-taken. MoltenVK and lavapipe only; the rest is
#651. N has not
started.

**R2, step 1: the vendor seam (#653).** `frink_cuda::drv` is the only module in
the workspace that names `cudarc`: it re-exports cudarc's device, slice,
function and launch types and wraps every raw driver call (attribute
queries, page-locked host memory, the async download, graph capture and
replay, the NVRTC compile) in a named function. `frink-cuda`'s other
modules and `frink-core`'s expert pool go through it, and `frink-core`
no longer depends on `cudarc`. A test in `drv` fails if any source or
manifest outside it names the crate. This is `ggml-hip`'s
`vendors/hip.h` position: step 2 gives the same names over HIP behind a
`rocm` feature, so the kernels and host code are shared, not copied.

**R2, step 2: HIP behind the seam.** What landed:

- `frink-cuda`'s `rocm` feature (plumbed as `rocm` through `frink-core`,
  `frink-moe`, `frink-models`, `frink-server`, `frink-cli` and
  `frink-inference`, as `cuda` is). `cuda` and `rocm` together is a
  `compile_error!`: one vendor a binary, as llama.cpp builds.
- `drv/hip/`: cudarc's shape over a `dlopen`ed `libamdhip64` (device,
  stream, module table, slices freed on the stream with
  `hipFreeAsync` where the device has the stream-ordered allocator,
  views, a tuple launch through `hipModuleLaunchKernel`) and `libhiprtc`
  with the prelude. The R1 beachhead crate is folded in (`src/rocm/`:
  prelude, targets, census) and deleted. Each ROCm library is opened
  once and held for the process: both carry LLVM, and closing one and
  opening it again aborts in LLVM's option registry (`Option
  'disassemble' registered more than once`, found by CI's ROCm job).
- Kernel selection names the vendor:
  `capability::nvidia_only_body_runs` never selects the f16 tensor-core
  GEMM, the tensor-core prefill attention or the int8 GEMM (`mmq`) on
  AMD, whatever compute capability HIP reports (gfx1100 reports 11).
  The generic `mul_mm`, the SIMT prefill attention and the dp4a
  kernels' portable integer path serve there.
- Any `gfx` not in `targets.rs` is refused when the device opens, by
  name; so is a device whose reported wavefront is not the table's.
  (R2 refused CDNA here too; R3 serves it, below.)
- Graph replay does not map yet: `FRINK_CUDA_GRAPH=1` on a `rocm` build
  is refused by name.
- `-dev rocm` and `-ngl` select it. `--list-devices` prints each visible
  AMD GPU as `ROCm<i>` with its `gfx` and verdict, llama.cpp's
  `GGML_CUDA_NAME` naming; `HIP_VISIBLE_DEVICES` is the runtime's, as in
  llama.cpp. `/health` reports a `rocm` capability. `FRINK_CUDA` is the
  switch, because it is the CUDA backend's code.

Hardware commands still to run, on an RDNA GPU with ROCm 6.x:

```bash
cargo test -p frink-cuda --features rocm -- --ignored hip_gpu --nocapture
FRINK_TEST_SMOLLM2_GGUF=/path/SmolLM2-135M-Instruct-Q8_0.gguf \
  cargo test -p frink-models --features rocm --test rocm_dense_decode -- --ignored --nocapture
cargo build --release -p frink-cli --features rocm
./target/release/frink --list-devices
./target/release/frink -m model.gguf -p "Hi" -n 64 --temp 0 --no-cnv -dev rocm -ngl 99
./target/release/frink verify -m model.gguf --backend rocm --prompt-tokens 300
FRINK_CUDA=1 ./target/release/frink parity -m model.gguf \
    --dumper target/llama_logits --dumper target/llama_logits_scratch
```

What is left for R2: those runs; then a WMMA (RDNA3+) body for the
prefill GEMM against llama.cpp's, and graph replay over `hipGraph`.

**R3: CDNA (wave64).** What landed:

- The audit, recounted on the R2 tree rather than taken from R1's
  figure of 37: the lane and warp arithmetic (`tid & 31`, `tid >> 5`,
  `blockDim.x / 32`), the shared arrays sized by warps and the launch
  geometry are all in 32-lane warps, and they are correct on wave64 as
  written once a warp is a LOGICAL warp, which is what llama.cpp does:
  its `WARP_SIZE` is 32 on every target (`common.cuh:46` at the pin),
  and every `warp_reduce_sum<width>` passes the width to the shuffle,
  so on CDNA two logical warps share a wavefront. What does not hold
  on wave64 is a shuffle that leaves its width to HIP's default, the
  wavefront. Of the 17 shuffles in kernels compiled for AMD, 13 are xor
  butterflies at offsets up to 16 (correct at either width, the partner
  stays in its half), 2 are shuffle-down trees whose lane 0 is right at
  either width, and 2 are real bugs at wave64: the broadcasts
  `__shfl_sync(mask, v, 0)` in `gqa_decode` and `__shfl_sync(mask, p, j)`
  in the SIMT prefill attention read lane 0 or `j` of the WAVEFRONT, so
  the upper logical warp would have taken the lower one's value.
- `src/warp.rs`: `FRINK_WARP_SIZE` (32, the same number as the Rust
  launch code's `warp::WARP_SIZE`, tested) and `frink_warp_sum`,
  `frink_warp_max`, `frink_shfl`, `frink_shfl_xor`, each passing the
  width. Every kernel compiled for AMD reduces through them, lane
  arithmetic reads `FRINK_WARP_SIZE`, and the census fails on any
  kernel that names a raw `__shfl` (the NVIDIA-only bodies are not in
  it). One body per kernel serves both widths (ADR 0004). On CUDA the
  numbers are the ones before: the xor sums are the same loops, and a
  shuffle-down tree's lane 0 (the only lane stored) is bit for bit the
  xor butterfly's lane 0, which the coalesced twin's test checks.
- The target table serves gfx90a, gfx942 and gfx950 at wave 64. The
  HIP prelude now opens with the target's `FRINK_WAVE_SIZE` and fails
  the compile when the compiler's target disagrees (llama.cpp's
  `ggml_cuda_get_physical_warp_size` rule: 64 on `__GFX9__`); the
  census compiles every kernel for every target in the table, wave64
  included, and a test shows the check fires both ways.
- The census gained the five device kernels R2's list missed (`axpy`,
  `moe_combine`, `moe_combine_rows`, `router_f32`, `gelu_mul`); the
  list now lives in `rocm::census::gated_kernels`.
- The host checks run every decode matvec (coalesced, generated and
  dp4a, every width and geometry), the q8_1 quantizer and the one-row
  attention twice: on a 32-lane warp and on a 64-lane wavefront under
  HIP's shuffle index rules (`FRINK_SHIM_WAVE`), bit for bit against
  the same twins. A broadcast without the width, put back into the
  one-row attention, goes red at 64 and stays green at 32.
- Unchanged and not needed for correctness: the dp4a matvecs run on
  CDNA at the logical-warp geometry (llama.cpp's `mmvq` uses the
  physical 64 there), and no kernel has an MFMA body yet; the generic
  `mul_mm` serves prefill on CDNA as on RDNA.

Hardware commands still to run, on an MI300 (gfx942) with ROCm 6.x,
the same as R2's list above plus the census on that host:

```bash
cargo test -p frink-cuda --features rocm -- --ignored census --nocapture
cargo test -p frink-cuda --features rocm -- --ignored hip_gpu --nocapture
FRINK_TEST_SMOLLM2_GGUF=/path/SmolLM2-135M-Instruct-Q8_0.gguf \
  cargo test -p frink-models --features rocm --test rocm_dense_decode -- --ignored --nocapture
cargo build --release -p frink-cli --features rocm
./target/release/frink --list-devices        # ROCm0: AMD Instinct MI300X (gfx942, wave64, used)
./target/release/frink verify -m model.gguf --backend rocm --prompt-tokens 300
FRINK_CUDA=1 ./target/release/frink parity -m model.gguf \
    --dumper target/llama_logits --dumper target/llama_logits_scratch
```

## Three kinds of AMD silicon, three different answers

| Silicon | Examples | Path | Why |
|---|---|---|---|
| RDNA GPUs (wave32) | RX 6000/7000/9000, Radeon 890M, Strix Halo's 8060S (gfx1030, gfx1100-1102, gfx1150/1151, gfx1200/1201) | **HIP/ROCm**, reusing `frink-cuda`'s kernel text | llama.cpp's own answer: `ggml-hip` compiles `ggml-cuda`'s sources through a 332-line `vendors/hip.h` shim, adding no AMD kernels of its own. frink's CUDA kernels are runtime-compiled text, so `hiprtc` takes the same text behind a prelude |
| CDNA GPUs (wave64) | MI210, MI300X, MI355X (gfx90a, gfx942, gfx950) | HIP/ROCm, the same kernel text | Every kernel reduces over a 32-lane logical warp and passes that width to each shuffle, as llama.cpp's `WARP_SIZE` does, so on wave64 two logical warps share a wavefront (R3, above) |
| Any AMD GPU without ROCm | APUs on Windows, older Radeons, any Linux box with RADV | **Vulkan** (#651) | ROCm's supported-GPU list is short; Vulkan reaches every Radeon. `frink-vulkan` runs on any driver, including MoltenVK on a Mac |
| Ryzen AI NPU (XDNA2) | Strix, Strix Halo, Kraken, Gorgon Point | **Research spike first** (below) | No GGUF-capable NPU kernel exists in the open |

## The NPU, read against FastFlowLM

[FastFlowLM](https://github.com/ROCm/FastFlowLM) (now under AMD's ROCm
organization) runs LLMs on XDNA2 NPUs through `amdxdna` (Linux 7.0+ or
`amdxdna-dkms`) and AMD's XRT stack. Three facts decide what frink can
take from it:

1. **Its NPU kernels are closed binaries.** The orchestration and CLI
   are MIT (`LICENSE_RUNTIME.txt`); the kernels are free to
   redistribute unmodified but not open (`LICENSE_BINARY.txt`), and
   their interfaces are not documented.
2. **It runs its own model packages**, pulled from Hugging Face as
   pre-built kernel and weight sets per model tag (`flm run
   llama3.2:1b`), not GGUF.
3. The open route is **`mlir-aie` / IRON** (Xilinx, MLIR-based,
   Python front end) compiling AIE kernels to an `xclbin` plus
   instruction stream, loaded through XRT.

So a native frink NPU backend means writing AIE kernels (a quantized
GEMV first) in IRON and loading them through XRT from Rust: a research
project, and one that needs XDNA hardware to verify. Phase N below
scopes it. Driving FastFlowLM's server from frink would not be a
backend at all: it would serve FastFlowLM's models, not the user's
GGUF, and frink's parity guarantee would not cover a single token.

## Phases

| Phase | Deliverable | Verified by | Hardware needed |
|---|---|---|---|
| R1 | `frink-rocm` (folded into `frink-cuda` in R2): HIP prelude, served-target table, `hiprtc` compile of **every** `frink-cuda` kernel for every RDNA target, `dlopen`ed HIP runtime, a Q8_0 matvec launch against its scalar twin | A CI job compiles the whole census in a ROCm container (no GPU); the launch test is `#[ignore]`d | none for the census; an RDNA GPU for the launch |
| R2 | ROCm as a backend: `frink-cuda`'s stack over HIP behind the vendor seam, dense decode and prefill through the shared dispatch (the kernel matrix's `cuda` column serves both builds) | CI: the `rocm` build, the census and the ABI check; `frink parity` and the ignored hardware tests on hardware | RDNA GPU (rental: AMD Developer Cloud, or a Radeon host) |
| R3 | CDNA: every shuffle width-aware, gfx90a/gfx942/gfx950 served, the `cuda` matrix column for them | The census for every CDNA target and the wave64 host checks (landed); hardware tests on an MI300 | MI300 |
| V | Vulkan backend (#409, then #651), the path for every AMD GPU without ROCm | MoltenVK here; RADV in CI | any Vulkan driver |
| N | NPU spike: detect `amdxdna`, an IRON quantized GEMV, loaded via XRT from Rust, against its scalar twin | A written GO/NO-GO, as the Vulkan beachhead had | an XDNA2 laptop |

The tensor-core `mul_mm` body (`mma.sync`, `ldmatrix`), the tensor-core
prefill attention and the int8 GEMM are NVIDIA-only and are never
selected on AMD (`capability::nvidia_only_body_runs`, tested); the
generic `mul_mm` serves prefill there until a WMMA (RDNA3+) or MFMA
(CDNA) body is written against llama.cpp's.

Agents do not rent hardware (CLAUDE.md), so every phase lands with its
hardware tests ignored and the exact commands to run them listed, as
the CUDA kernels did.
