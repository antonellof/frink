#!/usr/bin/env bash
# libggml's answers for the quantized CPU matmuls
# (tools/ggml_mul_mat_vectors.c) on every ISA this host can build the
# oracle's libggml for, written over the set frink-quant's and
# frink-core's tests read (crates/frink-quant/src/ggml_vectors/, #895).
# Run by scripts/oracle.sh after tools/oracle/kv_q8_vectors.sh, whose
# SSE4.2-only libggml this one reuses:
#
#   tools/oracle/mul_mat_vectors.sh <work-dir>
#
# aarch64 (Apple silicon)    -> aarch64.txt, aarch64_i8mm.txt
# x86_64 (CI's oracle job)   -> x86_avx2.txt, x86_generic.txt
#
# aarch64.txt comes from the default build, with Accelerate.
# aarch64_i8mm.txt comes from a build with GGML_ACCELERATE=OFF: never
# regenerate it with Accelerate, or its ggml_norm cases stop being the
# NEON form's and every_norm_is_its_builds_answer goes red.
#
# The files are the harness's stdout, unedited (ADR 0011).
set -euo pipefail

WORK="$1"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="$ROOT/crates/frink-quant/src/ggml_vectors"

# harness <libggml build dir> <binary>
harness() {
  cc -O2 -std=c11 "$ROOT/tools/ggml_mul_mat_vectors.c" -I"$WORK/src/ggml/include" \
    -L"$1/bin" -lggml -lggml-base -lggml-cpu -lm -Wl,-rpath,"$1/bin" -o "$2"
}

case "$(uname -m)" in
  arm64 | aarch64)
    harness "$WORK/build" "$WORK/mul_mat_vectors"
    "$WORK/mul_mat_vectors" > "$OUT/aarch64.txt"
    # With i8mm ggml repacks into 8x8 and not 8x4, which adds in another
    # order, so a host that has it is held to a build that does. Without
    # Accelerate, so that its ggml_norm is the NEON one an ARM Linux
    # build runs; nothing else in the file depends on it.
    I8MM="$WORK/build-arm-i8mm-neon"
    if ! ls "$I8MM"/bin/libggml-cpu.* >/dev/null 2>&1; then
      cmake -S "$WORK/src" -B "$I8MM" -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF \
        -DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_NATIVE=OFF \
        -DGGML_ACCELERATE=OFF \
        -DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm >/dev/null
      cmake --build "$I8MM" --target ggml ggml-base ggml-cpu \
        -j "$(getconf _NPROCESSORS_ONLN)" >/dev/null
    fi
    harness "$I8MM" "$WORK/mul_mat_vectors_i8mm"
    "$WORK/mul_mat_vectors_i8mm" > "$OUT/aarch64_i8mm.txt"
    ;;
  x86_64)
    harness "$WORK/build" "$WORK/mul_mat_vectors_avx2"
    "$WORK/mul_mat_vectors_avx2" > "$OUT/x86_avx2.txt"
    GEN="$WORK/build-x86-generic"
    ls "$GEN"/bin/libggml-cpu.* >/dev/null # kv_q8_vectors.sh builds it
    harness "$GEN" "$WORK/mul_mat_vectors_generic"
    run=()
    if command -v qemu-x86_64 >/dev/null; then run=(qemu-x86_64 -cpu Nehalem); fi
    ${run[@]+"${run[@]}"} "$WORK/mul_mat_vectors_generic" > "$OUT/x86_generic.txt"
    ;;
  *)
    echo "mul_mat_vectors: no vector set for $(uname -m); skipped" >&2
    ;;
esac
