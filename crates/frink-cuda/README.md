# frink-cuda

CUDA/NVRTC kernels for Frink.

Capability detection always builds. Real CUDA dispatch sits behind
`--features cuda`. Loading is dynamic, through `cudarc`, so no toolkit
is needed to compile; the driver and NVRTC libraries are opened at run
time. Run the hardware tests only on a machine with a
GPU.

`--features rocm` builds the same kernels and host code for AMD RDNA
(wave32) and CDNA (wave64) GPUs over HIP, as llama.cpp's `ggml-hip`
builds `ggml-cuda`: the vendor seam `src/drv/` is the only module that
names a runtime (`cudarc`, or `libamdhip64` and `libhiprtc` opened with
`dlopen`), and the two features are exclusive. `src/rocm/` holds the
HIP prelude, the target table and the kernel census. `src/warp.rs` is
the warp every kernel reduces over: 32 lanes on every target, as
llama.cpp's `WARP_SIZE`, with every shuffle passing that width, so on
a wave64 GPU two logical warps share a wavefront and one kernel body
serves both widths.

```bash
cargo test -p frink-cuda --features rocm                        # host tests
cargo test -p frink-cuda --features rocm -- --ignored census    # needs libhiprtc and ROCm headers, no GPU
cargo test -p frink-cuda --features rocm -- --ignored hip_gpu   # needs an RDNA or CDNA GPU
```

`mul_mm`, the batched quantized GEMM, is wired into batched prefill:
`frink-core`'s `weight_matrix.rs` calls
`mul_mm_launch::launch_mul_mm` when the batch is wide enough. On
`sm_80` and newer it runs the tensor-core body (`mul_mm_tc`), and on
older devices or with `FRINK_CUDA_MUL_MM=simt` the SIMT body.
The CHANGELOG entry for 0.22.0 records it running on an RTX 3090. It ships with a scalar twin (`mul_mm_ref`) that the default
`cargo test -p frink-cuda` exercises, and with
`tools/mul_mm_host_check/run.sh`, which compiles the emitted CUDA C
against a barrier shim and runs it on this CPU to check it against that
twin. Decode runs the integer-dot matvecs by default (the q8_1
quantizer and Q4_K, Q6_K, Q8_0 and MXFP4 against it, llama.cpp's
`mmvq`; `matvec_kinds/dp4a.rs`), with twins in `dp4a_twin.rs`. The
other kinds, and every kind under `FRINK_CUDA_MATVEC=wide` or `narrow`
(see `docs/CONFIG.md`), run the f32 coalesced matvecs
(`matvec_kinds/coalesced.rs`), with twins in `coalesced_twin.rs`.
`tools/matvec_host_check/run.sh` runs both families, at every width
and launch geometry, against their twins, and
`tools/decode_attn_host_check/run.sh` the one-row attention; both run
every unit on a 32-lane warp and again on a 64-lane wavefront under
HIP's shuffle rules (`FRINK_SHIM_WAVE` in `tools/mul_mm_host_check/shim.h`).
Neither of those is a measurement. A kernel change merges only
after `cargo test -p frink-cuda --features cuda -- --ignored` has run
on a real device.
