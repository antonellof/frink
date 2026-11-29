# AMD: ROCm GPUs, Ryzen AI NPUs, and every Radeon

What this page is: the plan for running frink on AMD hardware, the
research it rests on, and what each phase can and cannot be verified
with. Dated 2026-11-07. Tracked as #494.

**Status, 2026-11-29.** R1 landed (the census) and R2 is compiled but
has not run on an AMD GPU. `--features rocm` builds `frink-cuda`'s whole
stack over HIP; CI's `rocm-hiprtc-census` job builds and lints it,
compiles every kernel for every RDNA target and checks the seam's HIP
ABI constants against ROCm 6.4's headers (no GPU). Phase V met #409's
bar: Vulkan serves a decode and prefill stack, token-identical to the
CPU under `frink verify` on Q8_0 and Q4_K_M, verified on MoltenVK and
lavapipe only; the rest is #651. R3 and N have not started.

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
- CDNA (wave64) and any `gfx` not in `targets.rs` are refused when the
  device opens, by name; so is a device whose reported wavefront is not
  the table's.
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

## Three kinds of AMD silicon, three different answers

| Silicon | Examples | Path | Why |
|---|---|---|---|
| RDNA GPUs (wave32) | RX 6000/7000/9000, Radeon 890M, Strix Halo's 8060S (gfx1030, gfx1100-1102, gfx1150/1151, gfx1200/1201) | **HIP/ROCm**, reusing `frink-cuda`'s kernel text | llama.cpp's own answer: `ggml-hip` compiles `ggml-cuda`'s sources through a 332-line `vendors/hip.h` shim, adding no AMD kernels of its own. frink's CUDA kernels are runtime-compiled text, so `hiprtc` takes the same text behind a prelude |
| CDNA GPUs (wave64) | MI210, MI300X, MI355X (gfx90a, gfx942, gfx950) | HIP/ROCm, **after a wave64 audit** | 37 sites in `frink-cuda` assume a 32-lane warp (`% 32`, `& 31`, `lane = tid % 32`). RDNA runs them as written; CDNA is wave64 only, so those kernels are refused there by name until each is made width-aware (llama.cpp's `WARP_SIZE` / `ggml_cuda_get_physical_warp_size`) |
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
| R3 | CDNA: each 32-lane assumption made width-aware, the matrix column for gfx942 | The census for gfx942; hardware tests on an MI300 | MI300 |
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
