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
# aarch64 (Apple silicon)    -> aarch64.txt
# x86_64 (CI's oracle job)   -> x86_avx2.txt, x86_generic.txt
#
# The files are the harness's stdout, unedited (ADR 0011).
set -euo pipefail

WORK="$1"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="$ROOT/crates/frink-quant/src/ggml_vectors"

# harness <libggml build dir> <binary>
harness() {
  cc -O2 -std=c11 "$ROOT/tools/ggml_mul_mat_vectors.c" -I"$WORK/src/ggml/include" \
    -L"$1/bin" -lggml -lggml-base -lggml-cpu -Wl,-rpath,"$1/bin" -o "$2"
}

case "$(uname -m)" in
  arm64 | aarch64)
    harness "$WORK/build" "$WORK/mul_mat_vectors"
    "$WORK/mul_mat_vectors" > "$OUT/aarch64.txt"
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
