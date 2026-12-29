#!/usr/bin/env bash
# The llama.cpp oracle (ADR 0001, ADR 0011), the same script on CI and a laptop.
#
#   scripts/oracle.sh [--llama-ref <sha|master>] [--report-only] [--summary FILE]
#                     [--golden-tol T]
#
# 1. builds libllama at the pin (tools/llama_cpp_pin) or --llama-ref, CPU
#    only, under target/oracle/<sha>/, and the two reference dumpers;
# 2. regenerates every synthetic fixture with that commit's gguf-py;
# 3. regenerates every checked-in llama.cpp golden from that libllama;
# 4. runs `frink parity` on every fixture (first-token logits and a
#    32-step greedy decode, on token ids) and holds each to the outcome
#    tools/oracle/fixtures.tsv expects;
# 5. renders every chat template llama.cpp bundles through frink and
#    through llama.cpp's own chat code (tools/oracle/chat_render.cpp):
#    regenerates the checked-in renders under
#    crates/frink-server/tests/llama_renders, and runs the census over
#    all of them. Regenerates llama.cpp's reading of the replies in
#    crates/frink-server/tests/llama_replies (tools/oracle/chat_parse.cpp),
#    and the grammars it samples tool calls with, under
#    crates/frink-server/tests/llama_grammars. Regenerates libllama's
#    draws under a grammar, crates/frink-models/tests/llama_draws, its
#    scores after a bias and the penalties, tests/llama_bias, its
#    decode of a file that suppresses tokens, tests/llama_suppress, and
#    its stop set for a vocabulary per rule, tests/llama_stops;
# 6. regenerates libggml's q8_0 KV vectors for this host's ISAs
#    (tools/oracle/kv_q8_vectors.sh: on x86 the AVX2 build and an
#    SSE4.2-only one) under crates/frink-core/src/kv_q8/ggml_vectors,
#    and runs frink_core::kv_q8's tests against them on this host; and
#    the same for its quantized matmuls (tools/oracle/mul_mat_vectors.sh,
#    crates/frink-quant/src/ggml_vectors) and its GELU
#    (tools/oracle/gelu_vectors.sh, crates/frink-core/src/ggml_gelu);
# 7. fails if 2, 3, 5 or 6 changed a tracked file or 4, 5 or 6 found an
#    unexpected outcome. A golden is a cache of the oracle's answer: when this
#    fails on a diff, the diff IS the new answer, and committing it is
#    the fix only after reading why it moved.
#
# --report-only (the scheduled run against master) does all of it and
# exits 0, leaving the diff and the summary as the report.
#
# ONLY CI'S ANSWER IS COMMITTED. libllama is built portable at a fixed
# ISA (tools/oracle/llama_build.sh), so every GitHub runner gives the
# same answer, but another host (an arm64 laptop, an AVX-512 box) gives
# its own, up to ~4e-4 away on these fixtures. Run locally, a golden
# rewrite at the default --golden-tol (3e-6) is that host's last bits,
# not a finding: pass `--golden-tol 1e-3` to see only moves bigger
# than the ISA spread, and when CI's oracle job rewrites goldens, take
# its `oracle-rewritten-goldens` artifact rather than a local rewrite.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
REF=""
REPORT_ONLY=0
SUMMARY="${GITHUB_STEP_SUMMARY:-}"
GOLDEN_TOL=3e-6
while [[ $# -gt 0 ]]; do
  case "$1" in
    --llama-ref) REF="$2"; shift 2 ;;
    --report-only) REPORT_ONLY=1; shift ;;
    --summary) SUMMARY="$2"; shift 2 ;;
    --golden-tol) GOLDEN_TOL="$2"; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
PIN="$(tr -d '[:space:]' < tools/llama_cpp_pin)"
REF="${REF:-$PIN}"
if [[ ! "$REF" =~ ^[0-9a-f]{40}$ ]]; then
  REF="$(git ls-remote https://github.com/ggml-org/llama.cpp "$REF" | awk 'NR==1{print $1}')"
  [[ "$REF" =~ ^[0-9a-f]{40}$ ]] || { echo "cannot resolve the llama.cpp ref" >&2; exit 2; }
fi
WORK="$ROOT/target/oracle/$REF"
mkdir -p "$WORK"
: > "$WORK/summary.md"

note() { printf '%s\n' "$@" | tee -a "$WORK/summary.md"; }

note "## llama.cpp oracle at \`$REF\`"
if [[ "$REF" == "$PIN" ]]; then
  note "" "The pin (\`tools/llama_cpp_pin\`)."
else
  note "" "NOT the pin (\`$PIN\`): a drift report, not a verdict on any PR."
fi
note ""

bash tools/oracle/llama_build.sh "$REF" "$WORK"
# TEMPORARY (#1086): every intermediate of two prefills against libllama's.
c++ -std=c++17 -O2 tools/oracle/zz_dump.cpp -I"$WORK/src/include" -I"$WORK/src/ggml/include" \
  -L"$WORK/build/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$WORK/build/bin" -o "$WORK/zz_dump"
cat > "$WORK/zz_t.py" <<'PY'
import sys
a,b=[[l.rstrip().split("|") for l in open(f)] for f in sys.argv[1:3]]
n=0
for i,(x,y) in enumerate(zip(a,b)):
    if x[3]!=y[3]:
        d=[j for j,(p,q) in enumerate(zip(x[3].split(),y[3].split())) if p!=q]; n+=1
        if n<8: print("ZZT node",i,x[0],x[1],x[2],"differs in",len(d),"first",d[:12])
print("ZZT nodes",len(a),len(b),"differ",n)
PY
grep -m1 "model name" /proc/cpuinfo | sed 's/^/ZZT /'; grep -c avx512f /proc/cpuinfo | sed 's/^/ZZT avx512f /' || true
for f in qwen4exp_dense qwen4exp; do
  G=crates/frink-models/tests/fixtures/${f}_tiny.gguf
  for t in 1 2 4; do T=$t "$WORK/zz_dump" $G 3 7 11 19 23 5 > "$WORK/ref$t.txt"; done
  echo "ZZT == $f 1 vs 2"; python3 "$WORK/zz_t.py" "$WORK/ref1.txt" "$WORK/ref2.txt"
  echo "ZZT == $f 1 vs 4"; python3 "$WORK/zz_t.py" "$WORK/ref1.txt" "$WORK/ref4.txt"
  for c in "" 1; do
    echo "ZZ == $f conv$c"
    env ${c:+ZZ_CONV=1} ZZ_DUMP=$f cargo test -p frink-models --test qwen4exp_graphs zz_dump -- --nocapture 2>&1 | grep '@.*|' > "$WORK/frink.txt"
    python3 tools/oracle/zz_cmp.py "$WORK/ref1.txt" "$WORK/frink.txt" | sed 's/^/ZZ /'
  done
done
cargo test -p frink-models --test qwen4exp_graphs zz_diag 2>&1 | grep DIAG || true
nm -C "$WORK"/build/bin/libggml-cpu.so | grep -iE "hc_post|dw_whcn" | sed 's/^/ZZN /' || true
exit 1
PYTHONPATH="$WORK/src/gguf-py" python3 tools/oracle/check_quant.py
cargo build --release -p frink-cli

status=0
python3 tools/oracle/fixtures.py "$WORK/src" || status=1
if [[ -z "${CI:-}" && "$GOLDEN_TOL" == 3e-6 ]]; then
  note "Not CI: a golden rewrite at tol 3e-6 may be this host's ISA, not llama.cpp." \
    "Commit only CI's answer; see the header of scripts/oracle.sh." ""
fi
python3 tools/oracle/goldens.py "$WORK" --tol "$GOLDEN_TOL" --summary "$WORK/summary.md" || status=1
python3 tools/oracle/parity.py target/release/frink "$WORK/llama_logits" \
  --summary "$WORK/summary.md" || status=1
FRINK_LLAMA_TEMPLATES="$WORK/src/models/templates" \
  cargo test --release -p frink-models --test upstream_template_census -- --ignored || status=1
python3 tools/oracle/chat_renders.py "$WORK/chat_render" "$WORK/src/models/templates" \
  crates/frink-server/tests/llama_renders || status=1
rm -rf "$WORK/chat_renders"
python3 tools/oracle/chat_renders.py "$WORK/chat_render" "$WORK/src/models/templates" \
  "$WORK/chat_renders" --all || status=1
FRINK_LLAMA_RENDERS="$WORK/chat_renders" \
  cargo test --release -p frink-server --lib llama_renders::census -- --ignored --nocapture || status=1
REPLIES=crates/frink-server/tests/llama_replies
# The end token a template is read with. llama.cpp derives a wrong rule for
# Mistral Small 3.2 when it has one (`policy/parser/mistral_small.rs`).
eos_of() {
  case "$1" in
    Mistral-Small-3.2-24B-Instruct-2506) ;;
    *) printf '</s>' ;;
  esac
}
for template in mistralai-NemoChonk; do
  "$WORK/chat_parse" "$WORK/src/models/templates/$template.jinja" '<s>' "$(eos_of "$template")" \
    < "$REPLIES/cases.json" > "$WORK/replies.json" 2> "$WORK/chat_parse.log" &&
    cp "$WORK/replies.json" "$REPLIES/$template.json" ||
    { tail -3 "$WORK/chat_parse.log" >&2; status=1; }
done
for template in Qwen3-Coder Qwen3.5-4B; do
  "$WORK/chat_parse" "$WORK/src/models/templates/$template.jinja" '<s>' "$(eos_of "$template")" \
    < "$REPLIES/coder_cases.json" > "$WORK/replies.json" 2> "$WORK/chat_parse.log" &&
    cp "$WORK/replies.json" "$REPLIES/$template.json" ||
    { tail -3 "$WORK/chat_parse.log" >&2; status=1; }
done
for pair in openai-gpt-oss-120b:harmony google-gemma-4-31B-it:gemma \
  Qwen-Qwen3-0.6B:think GLM-4.6:think MiniMax-M3:minimax_m3 \
  meta-llama-Llama-3.1-8B-Instruct:llama GLM-4.7-Flash:glm47 \
  mistralai-Mistral-Nemo-Instruct-2407:mistral inclusionai-ling-3.0-flash:ling3 Kimi-K2-Thinking:kimi \
  Mistral-Small-3.2-24B-Instruct-2506:mistral_small \
  LFM2.5-8B-A1B:lfm2 LFM2-8B-A1B:lfm2 \
  unsloth-Apriel-1.5:apriel Apriel-1.6-15b-Thinker-fixed:apriel_1_6 NVIDIA-Nemotron-Nano-v2:nemotron MiniMax-M1:minimax_m1 \
  meetkai-functionary-medium-v3.1:functionary upstage-Solar-Open-100B:solar openbmb-MiniCPM5-1B:minicpm5 \
  GigaChat3-10B-A1.8B:gigachat3 GigaChat3.1-10B-A1.8B:gigachat3_1 \
  Apertus-8B-Instruct:apertus swiss-ai-Apertus-v1.5:apertus1_5 \
  Cohere2MoE:cohere2 CohereForAI-c4ai-command-r7b-12-2024-tool_use:command_r7b \
  ByteDance-Seed-OSS:seed_oss IFM-K2-Horizon:k2_horizon \
  OVHaiLLM-Olala-v1.0-mini:olala muse-glimmer-1.5:muse \
  meetkai-functionary-medium-v3.2:functionary_v32 \
  poolside-Laguna-XS.2:laguna MiniMax-M2:minimax deepseek-ai-DeepSeek-V4:dsml; do
  template="${pair%:*}"
  "$WORK/chat_parse" "$WORK/src/models/templates/$template.jinja" '<s>' "$(eos_of "$template")" \
    < "$REPLIES/${pair#*:}_cases.json" > "$WORK/replies.json" 2> "$WORK/chat_parse.log" &&
    cp "$WORK/replies.json" "$REPLIES/$template.json" ||
    { tail -3 "$WORK/chat_parse.log" >&2; status=1; }
done
# Every cut of a call in each format.
for path in "$REPLIES"/cuts/*.json; do
  template="$(basename "$path" .json)"
  "$WORK/chat_parse" --cuts "$WORK/src/models/templates/$template.jinja" '<s>' "$(eos_of "$template")" \
    < "$REPLIES/cuts.json" > "$WORK/replies.json" 2> "$WORK/chat_parse.log" &&
    cp "$WORK/replies.json" "$path" ||
    { tail -3 "$WORK/chat_parse.log" >&2; status=1; }
done
# A continued message, stopped at every character.
for path in "$REPLIES"/continued/*.json; do
  template="$(basename "$path" .json)"
  "$WORK/chat_parse" --continued "$WORK/src/models/templates/$template.jinja" '<s>' "$(eos_of "$template")" \
    < "$REPLIES/continued.json" > "$WORK/replies.json" 2> "$WORK/chat_parse.log" &&
    cp "$WORK/replies.json" "$path" ||
    { tail -3 "$WORK/chat_parse.log" >&2; status=1; }
done
# The grammar llama-server samples a turn with tools with: every bundled
# template's for the census, some of them checked in.
GRAMMARS=crates/frink-server/tests/llama_grammars
rm -rf "$WORK/chat_grammars" && mkdir "$WORK/chat_grammars"
for path in "$WORK"/src/models/templates/*.jinja; do
  template="$(basename "$path" .jinja)"
  cp "$path" "$WORK/chat_grammars/"
  "$WORK/chat_parse" --grammars "$path" '<s>' "$(eos_of "$template")" < "$GRAMMARS/requests.json" \
    > "$WORK/chat_grammars/$template.json" 2> "$WORK/chat_parse.log" ||
    { tail -3 "$WORK/chat_parse.log" >&2; status=1; }
done
cp "$WORK"/chat_grammars/{Qwen-Qwen3-0.6B,Qwen3-Coder,Qwen3.5-4B,openai-gpt-oss-120b,google-gemma-4-31B-it,meta-llama-Llama-3.1-8B-Instruct,poolside-Laguna-XS.2,mistralai-Mistral-Nemo-Instruct-2407,inclusionai-ling-3.0-flash,Kimi-K2-Thinking,Mistral-Small-3.2-24B-Instruct-2506,LFM2.5-8B-A1B,LFM2-8B-A1B,unsloth-Apriel-1.5,Apriel-1.6-15b-Thinker-fixed,NVIDIA-Nemotron-Nano-v2,MiniMax-M1,meetkai-functionary-medium-v3.1,upstage-Solar-Open-100B,openbmb-MiniCPM5-1B,GigaChat3-10B-A1.8B,GigaChat3.1-10B-A1.8B,Apertus-8B-Instruct,swiss-ai-Apertus-v1.5,OVHaiLLM-Olala-v1.0-mini,ByteDance-Seed-OSS,IFM-K2-Horizon,muse-glimmer-1.5,Cohere2MoE,CohereForAI-c4ai-command-r7b-12-2024-tool_use,meetkai-functionary-medium-v3.2}.{json,jinja} \
  "$WORK"/chat_grammars/{GLM-4.6,GLM-4.7-Flash,MiniMax-M2,MiniMax-M3,deepseek-ai-DeepSeek-V4}.json \
  "$WORK/chat_grammars/mistralai-NemoChonk.json" \
  "$GRAMMARS/" || status=1
FRINK_LLAMA_GRAMMARS="$WORK/chat_grammars" \
  cargo test --release -p frink-server --lib llama_grammars::census -- --ignored --nocapture || status=1
# Which tokens end a generation, one vocabulary per rule.
PYTHONPATH="$WORK/src/gguf-py" python3 tools/oracle/stop_ids.py "$WORK/stop_ids" \
  "$WORK/stop_vocabs" crates/frink-models/tests/llama_stops || status=1
# The draw under a grammar (tools/oracle/grammar_draw.cpp), on a fixture's
# vocabulary and fixed logits.
DRAWS=crates/frink-models/tests/llama_draws
"$WORK/grammar_draw" crates/frink-models/tests/fixtures/llama_q3k_tiny.gguf \
  < "$DRAWS/cases.json" > "$WORK/draws.json" 2> "$WORK/grammar_draw.log" &&
  cp "$WORK/draws.json" "$DRAWS/golden.json" ||
  { tail -3 "$WORK/grammar_draw.log" >&2; status=1; }
# A logit bias beside the penalties (tools/oracle/bias_penalties.cpp).
BIAS=crates/frink-models/tests/llama_bias
"$WORK/bias_penalties" crates/frink-models/tests/fixtures/llama_q3k_tiny.gguf \
  < "$BIAS/cases.json" > "$WORK/bias.json" 2> "$WORK/bias_penalties.log" &&
  cp "$WORK/bias.json" "$BIAS/golden.json" ||
  { tail -3 "$WORK/bias_penalties.log" >&2; status=1; }
# A checkpoint that bans tokens of its own (tools/oracle/suppress_decode.cpp).
SUPPRESS=crates/frink-models/tests/llama_suppress
"$WORK/suppress_decode" crates/frink-models/tests/fixtures/llama_suppress_tiny.gguf \
  < "$SUPPRESS/cases.json" > "$WORK/suppress.json" 2> "$WORK/suppress_decode.log" &&
  cp "$WORK/suppress.json" "$SUPPRESS/golden.json" ||
  { tail -3 "$WORK/suppress_decode.log" >&2; status=1; }
# What the n-gram drafters propose (tools/oracle/ngram_drafts.cpp).
NGRAM=crates/frink-models/tests/llama_ngram_drafts
"$WORK/ngram_drafts" < "$NGRAM/cases.json" > "$WORK/ngram.json" 2> "$WORK/ngram_drafts.log" &&
  cp "$WORK/ngram.json" "$NGRAM/golden.json" ||
  { tail -3 "$WORK/ngram_drafts.log" >&2; status=1; }
bash tools/oracle/kv_q8_vectors.sh "$WORK" || status=1
# frink against them on this image: the softcapped case also needs the
# harness's libm (its tanhf), which only this host is sure to have.
cargo test --release -p frink-core --lib kv_q8 -- --nocapture || status=1
bash tools/oracle/mul_mat_vectors.sh "$WORK" || status=1
bash tools/oracle/gelu_vectors.sh "$WORK" || status=1
cargo test --release -p frink-quant -p frink-core --lib -- --nocapture libggml || status=1

GOLDEN_DIRS=(crates/frink-models/tests crates/frink-server/tests/llama_renders
  crates/frink-server/tests/llama_replies crates/frink-server/tests/llama_grammars
  crates/frink-core/src/kv_q8/ggml_vectors crates/frink-quant/src/ggml_vectors
  crates/frink-core/src/ggml_gelu)

changed="$(git status --porcelain -- "${GOLDEN_DIRS[@]}" | awk '{print $2}')"
if [[ -n "$changed" ]]; then
  status=1
  note "### Tracked files the oracle rewrote"
  note ""
  while read -r f; do note "- \`$f\`"; done <<< "$changed"
  note ""
  git --no-pager diff --stat -- "${GOLDEN_DIRS[@]}"
fi

if [[ "$REPORT_ONLY" == 1 && -n "$changed" ]]; then
  # Against master, what the rewritten goldens mean for frink is the
  # report: each failing test binary is an architecture that drifts.
  note "### frink against the regenerated goldens"
  note ""
  { cargo test --release -p frink-models --no-fail-fast 2>&1
    cargo test --release -p frink-server --lib -- llama_renders llama_replies 2>&1; } | tee "$WORK/test.log" >/dev/null || true
  grep -E "^test .* FAILED$" "$WORK/test.log" | sed 's/^/- /' | tee -a "$WORK/summary.md" || true
  note ""
fi

if [[ -n "$SUMMARY" ]]; then cat "$WORK/summary.md" >> "$SUMMARY"; fi
echo "summary: $WORK/summary.md"
if [[ "$REPORT_ONLY" == 1 ]]; then exit 0; fi
exit "$status"
