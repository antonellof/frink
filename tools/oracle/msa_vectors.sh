#!/usr/bin/env bash
# libggml's answers for the attention of MiniMax-M3 that no other graph has
# (tools/ggml_msa_vectors.c), written over the file the tests of
# crates/frink-models/src/mla_dsa/grouped.rs read (#1212):
#
#   tools/oracle/msa_vectors.sh <work-dir> [<out-file>]
#
# One file, from the default Apple silicon build. The test holds a host whose
# ggml takes the same kernels to its bits, and another to 2e-5.
# The file is the harness's stdout, unedited (ADR 0011).
set -euo pipefail

WORK="$1"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${2:-$ROOT/crates/frink-models/src/mla_dsa/grouped_vectors.txt}"

if [[ "$(uname -sm)" != "Darwin arm64" ]]; then
  echo "msa_vectors: the file is Apple silicon's; skipped" >&2
  exit 0
fi
BIN="$(mktemp -d)"
trap 'rm -rf "$BIN"' EXIT
cc -O2 -std=c11 "$ROOT/tools/ggml_msa_vectors.c" -I"$WORK/src/ggml/include" \
  -L"$WORK/build/bin" -lggml -lggml-base -lggml-cpu -lm \
  -Wl,-rpath,"$WORK/build/bin" -o "$BIN/msa_vectors"
"$BIN/msa_vectors" > "$OUT"
