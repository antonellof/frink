#!/usr/bin/env bash
# The bits of ggml-metal's attention with fewer than 20 queries, which
# frink-metal's kernel is held to on a GPU of the same family.
#
#   tools/oracle/fa_vec_bits.sh LLAMA_CPP_SRC METAL_BUILD \
#     > crates/frink-metal/src/attn/tests/fa_batch_bits.txt
#
# LLAMA_CPP_SRC is a checkout at tools/llama_cpp_pin, METAL_BUILD a cmake build
# of it with GGML_METAL=ON. No CI host has one (ADR 0011), so the file is made by
# hand, on a real GPU, and names the GPU family.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SRC="$1" LIB="$2/bin" WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
c++ -std=c++17 -O2 -I"$SRC/ggml/include" "$ROOT/tools/oracle/fa_vec_bits.cpp" \
  -L"$LIB" -lggml -lggml-base -Wl,-rpath,"$LIB" -o "$WORK/bits"
"$WORK/bits" > "$WORK/out"
commit="$(sed -n 's/^# ggml //p' "$WORK/out")"
case "$(cat "$ROOT/tools/llama_cpp_pin")" in
  "${commit:?no commit}"*) cat "$WORK/out" ;;
  *) echo "ggml at $LIB is $commit, not the pin" >&2; exit 1 ;;
esac
