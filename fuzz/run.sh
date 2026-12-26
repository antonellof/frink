#!/usr/bin/env bash
# One fuzz target for a number of seconds, seeded from the repo's small
# fixtures: fuzz/run.sh <target> [seconds]
set -euo pipefail
cd "$(dirname "$0")/.."
target=$1
seconds=${2:-300}
corpus=fuzz/corpus/$target
mkdir -p "$corpus"
seed() { find crates docs -name "$1" -size -60k -exec cp {} "$corpus/" \;; }
case $target in
  gguf) seed '*.gguf' ;;
  image) seed '*.png'; seed '*.jpg' ;;
  gbnf) printf 'root ::= "a" [b-c]* (x | "y")?\nx ::= "1"{2,4}\n' > "$corpus/seed" ;;
  json_schema)
    printf '{"type":"object","properties":{"a":{"type":"integer","minimum":3},"b":{"type":"array","items":{"type":"string","pattern":"^a+$"}}},"required":["a"]}' > "$corpus/seed" ;;
  safetensors)
    printf '\066\0\0\0\0\0\0\0{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}\0\0\0\0' > "$corpus/seed" ;;
esac
# The address sanitizer keeps freed memory, so the limit is well over
# what a parser uses.
cargo fuzz run "$target" -- -max_total_time="$seconds" -timeout=30 -rss_limit_mb=12000 -max_len=65536
