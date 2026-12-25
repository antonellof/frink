#!/usr/bin/env bash
# libggml's GELU over every f16 input (tools/ggml_gelu_vectors.c) for each
# ISA this host can build the oracle's libggml for, written over the set
# frink_core::ggml_gelu's tests read (crates/frink-core/src/ggml_gelu/,
# #969). Run by scripts/oracle.sh after tools/oracle/kv_q8_vectors.sh,
# whose SSE4.2-only libggml this one reuses:
#
#   tools/oracle/gelu_vectors.sh <work-dir>
#
# aarch64 (Apple silicon)    -> aarch64.txt
# x86_64 (CI's oracle job)   -> x86_avx2.txt, x86_generic.txt
#
# The files are the harness's stdout, unedited (ADR 0011).
set -euo pipefail

WORK="$1"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${2:-$ROOT/crates/frink-core/src/ggml_gelu}"
BIN="${3:-$WORK}"

# harness <libggml build dir> <binary>
harness() {
  cc -O2 -std=c11 "$ROOT/tools/ggml_gelu_vectors.c" -I"$WORK/src/ggml/include" \
    -L"$1/bin" -lggml -lggml-base -lggml-cpu -lm -Wl,-rpath,"$1/bin" -o "$2"
}

case "$(uname -m)" in
  arm64 | aarch64)
    harness "$WORK/build" "$BIN/gelu_vectors"
    "$BIN/gelu_vectors" > "$OUT/aarch64.txt"
    ;;
  x86_64)
    harness "$WORK/build" "$BIN/gelu_vectors_avx2"
    "$BIN/gelu_vectors_avx2" > "$OUT/x86_avx2.txt"
    GEN="$WORK/build-x86-generic"
    ls "$GEN"/bin/libggml-cpu.* >/dev/null # kv_q8_vectors.sh builds it
    harness "$GEN" "$BIN/gelu_vectors_generic"
    run=()
    if command -v qemu-x86_64 >/dev/null; then run=(qemu-x86_64 -cpu Nehalem); fi
    ${run[@]+"${run[@]}"} "$BIN/gelu_vectors_generic" > "$OUT/x86_generic.txt"
    ;;
  *)
    echo "gelu_vectors: no vector set for $(uname -m); skipped" >&2
    ;;
esac
