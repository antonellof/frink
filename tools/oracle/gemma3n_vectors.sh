#!/usr/bin/env bash
# libggml's answers for the parts of Gemma 3n no other graph has
# (tools/ggml_gemma3n_vectors.c), written over the file the tests of
# crates/frink-models/src/models/gemma3n.rs read (#1212):
#
#   tools/oracle/gemma3n_vectors.sh <work-dir> [<out-file>]
#
# One file, from the default Apple silicon build. The test holds a host whose
# ggml takes the same kernels to its bits, and another to 2e-5.
# The file is the harness's stdout, unedited (ADR 0011).
set -euo pipefail

WORK="$1"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${2:-$ROOT/crates/frink-models/src/models/gemma3n_vectors.txt}"

if [[ "$(uname -sm)" != "Darwin arm64" ]]; then
  echo "gemma3n_vectors: the file is Apple silicon's; skipped" >&2
  exit 0
fi
BIN="$(mktemp -d)"
trap 'rm -rf "$BIN"' EXIT
cc -O2 -std=c11 "$ROOT/tools/ggml_gemma3n_vectors.c" -I"$WORK/src/ggml/include" \
  -L"$WORK/build/bin" -lggml -lggml-base -lggml-cpu -lm \
  -Wl,-rpath,"$WORK/build/bin" -o "$BIN/gemma3n_vectors"
"$BIN/gemma3n_vectors" > "$OUT"
