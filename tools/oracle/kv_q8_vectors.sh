#!/usr/bin/env bash
# libggml's q8_0 KV answers (tools/ggml_kv_q8_vectors.c) for every ISA
# this host can build the oracle's libggml for, written over the set
# frink_core::kv_q8's tests read (crates/frink-core/src/kv_q8/ggml_vectors/,
# #786). Run by scripts/oracle.sh after tools/oracle/llama_build.sh:
#
#   tools/oracle/kv_q8_vectors.sh <work-dir>
#
# aarch64 (Apple silicon): the oracle's build    -> aarch64.txt
# x86_64 (CI's oracle job): the oracle's build    -> x86_avx2.txt
#   (AVX2, FMA, F16C: tools/oracle/llama_build.sh), and a second libggml
#   at SSE4.2 only, a Nehalem, every AVX option off -> x86_generic.txt.
#   That one is ggml's generic C, the forms a host without AVX runs and
#   the CI job `test-x86-64-no-avx2` holds frink to; it runs under
#   `qemu-x86_64 -cpu Nehalem` when qemu is installed (CI installs it),
#   so an AVX instruction in it would fault rather than answer.
#
# The files are the harness's stdout, unedited (ADR 0011).
set -euo pipefail

WORK="$1"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SRC="$WORK/src"
OUT="$ROOT/crates/frink-core/src/kv_q8/ggml_vectors"
HARNESS="$ROOT/tools/ggml_kv_q8_vectors.c"

# harness <libggml build dir> <binary>
harness() {
  cc -O2 -std=c11 "$HARNESS" -I"$SRC/ggml/include" \
    -L"$1/bin" -lggml -lggml-base -lggml-cpu -lm -Wl,-rpath,"$1/bin" -o "$2"
}

case "$(uname -m)" in
  arm64 | aarch64)
    harness "$WORK/build" "$WORK/kv_q8_vectors"
    "$WORK/kv_q8_vectors" > "$OUT/aarch64.txt"
    ;;
  x86_64)
    harness "$WORK/build" "$WORK/kv_q8_vectors_avx2"
    "$WORK/kv_q8_vectors_avx2" > "$OUT/x86_avx2.txt"

    GEN="$WORK/build-x86-generic"
    flags=(-DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_BACKEND_DL=OFF
      -DGGML_SSE42=ON -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_BMI2=OFF
      -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_AVX_VNNI=OFF -DGGML_AVX512=OFF
      -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_VNNI=OFF -DGGML_AVX512_BF16=OFF
      -DGGML_AMX_TILE=OFF -DGGML_AMX_INT8=OFF -DGGML_AMX_BF16=OFF)
    STAMP="$GEN/oracle-cmake-flags"
    if [[ "$(cat "$STAMP" 2>/dev/null || true)" != "${flags[*]}" ]] ||
      ! ls "$GEN"/bin/libggml-cpu.* >/dev/null 2>&1; then
      rm -rf "$GEN"
      # llama.cpp's tree, as llama_build.sh configures it, for the
      # ggml targets only (ggml/ alone does not configure in that tree).
      cmake -S "$SRC" -B "$GEN" -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF \
        -DGGML_METAL=OFF -DGGML_BLAS=OFF "${flags[@]}" >/dev/null
      cmake --build "$GEN" --target ggml ggml-base ggml-cpu -j "$(getconf _NPROCESSORS_ONLN)" >/dev/null
      printf '%s\n' "${flags[*]}" > "$STAMP"
    fi
    harness "$GEN" "$WORK/kv_q8_vectors_generic"
    run=()
    if command -v qemu-x86_64 >/dev/null; then run=(qemu-x86_64 -cpu Nehalem); fi
    ${run[@]+"${run[@]}"} "$WORK/kv_q8_vectors_generic" > "$OUT/x86_generic.txt"
    ;;
  *)
    echo "kv_q8_vectors: no vector set for $(uname -m); skipped" >&2
    ;;
esac
