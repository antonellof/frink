#!/usr/bin/env python3
"""Runs `frink parity` on every synthetic fixture and holds each to the
outcome `tools/oracle/fixtures.tsv` expects for it.

    tools/oracle/parity.py <frink> <llama_logits> [--summary FILE] [--observe]

Each fixture is compared on the token ids every golden uses
(`GRAPH_PROMPT`), first-token logits and a 32-step greedy decode. The
tokenizer half is skipped by `--tokens`: libllama's tokenizer cannot
load the fixtures' synthetic vocabularies, and the real-checkpoint
tokenizer sweep is where that half is held (`docs/MODELS.md`).

An outcome is one of:
  match       prefill MATCH and decode MATCH
  refused     frink refuses the file by name (the refusal is the row)
  ref-fails   libllama cannot load or run the file
  both-fail   neither engine runs it (a vocab or adapter file)
  timeout     no answer within a minute (a hang, killed with its group)
  skip        not run: the row's comment says why
  <verdict>   anything else, e.g. `prefill=DRIFT,decode=MATCH`

libllama's own x86 and arm64 answers part on `nemochonk_mxfp4_tiny` here
(ADR 0009), so no golden can hold that row: every row is compared with the
libllama of the host this runs on.

The fixtures of `LONG` run a second time, 100 tokens in llama.cpp's own
default configuration (an f16 cache, flash attention) on one thread, whose
count llama.cpp's split-KV kernel follows, and that run must match too: from 64 tokens on ggml's CPU attention is another kernel, and
a batch's grouped products take another one than a single token's.

Those fixtures, and the ones of `F32_FLASH` on the short prompt, run again
over an f32 cache with flash attention on, which is what `-ctk f32 -ctv f32` alone gives in llama.cpp.

A fixture whose observed outcome differs from its expected one fails
the run, in either direction: a `refused` row that starts matching is
as much news as a `match` row that stops. `--observe` prints the
observed column instead, for writing the table the first time.
"""

import argparse
import os
import re
import signal
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIXTURES = os.path.join(ROOT, "crates/frink-models/tests/fixtures")
MANIFEST = os.path.join(ROOT, "tools/oracle/fixtures.tsv")
GRAPH_PROMPT = "3,7,11,19,23,5"
STEPS = "32"
# Served by an engine whose Q8_0 and MXFP4 fixtures were WRONG from 64
# tokens in this configuration and exact in the goldens'.
LONG = ("deepseek4_q8_tiny", "deepseek4_mxfp4_tiny", "deepseek4_tiny",
        "deepseek41_q8_tiny", "deepseek41_mxfp4_tiny", "deepseek41_tiny",
        "nemochonk_tiny", "nemochonk_logit_tiny", "nemochonk_mxfp4_tiny",
        "qwen4exp_tiny", "qwen4exp_merged_tiny", "qwen4exp_dense_tiny",
        "qwen4exp_q8_tiny",
        "glm5_next_tiny", "glm5_next_dense_tiny", "glm5_next_q8_tiny",
        "glm_dsa_topk_tiny", "deepseek32_tiny", "dots3note_tiny",
        "mistral_large4_tiny", "mistral_large4_wide_tiny",
        "glm_loop_tiny", "kimi_linear_tiny", "kimi_linear_q8_tiny",
        "kimi_k3_tiny", "kimi_k3_mxfp4_tiny", "kimi_k31_tiny", "bailingmoe3_tiny",
        "bailingmoe3_open_tiny", "bailingmoe3_q8_tiny", "raon1_tiny",
        "raon1_open_tiny", "xing4_0_tiny", "xing4_0_tied_tiny",
        "hy_v4_tiny", "hy_v4_full_tiny",
        "hy_v4_flash_tiny", "hy_v4_flash_plain_tiny", "hy_v4_flash_engram_tiny",
        "minimax_m3_tiny")
# Not here: `kimi_k31_shared_tiny`. This prompt repeats itself after 45 tokens,
# and which of two equal tokens a layer keeps moves with the last bits of the
# weights in libllama itself: other answers for 3 of 12 such files over an f16
# cache and 11 of 12 over an f32 one. `kimi_k31_graphs.rs` holds it on a prompt
# that repeats nothing.
# Nor `kimi_k31_mxfp4_tiny`: libllama's CPU rounds activations for MXFP4, and
# last-bit changes of the F32 weights give it other answers to this prompt for
# 11 of 12 files over an f16 cache and 6 of 12 over an f32 one. Of 80 other
# prompts of 100 the steadiest moves by a KL of 3.2e-3. Frink is equal on ARM
# and 3.2e-3 away on x86 (#901). `kimi_k31_int_dot.rs` holds the file.
# Nor `raon1_q8_tiny`: libllama's CPU rounds activations for Q8_0, and last-bit
# changes of the F32 weights move its answer to this prompt for 32 of 32 files,
# to other tokens for 29. The same file from three other seeds: 31, 32 and 32.
# Such a run cannot tell a bug from a last bit. `raon1_int_dot.rs` holds the file.
# Nor `xing4_0_q8_tiny`, for the same reason: 11 of 12 such files answer this
# prompt otherwise, 9 with other tokens. `xing4_0_int_dot.rs` holds the file.
# Nor `hy_v4_q8_tiny`: 11 of 12 such files move this prompt's KL by 2e-3 to 7e-3,
# with the same tokens. `hy_v4_int_dot.rs` holds the file.
# Nor `hy_v4_flash_q8_tiny`: 8 of 12 such files move this prompt's KL by 5e-4 to
# 1e-3, 4 of them to other tokens. `hy_v4_flash_int_dot.rs` holds the file, and
# `hy_v4_flash_engram_int_dot.rs` the Q8_0 one with Engram, whose seed was not
# chosen on this prompt.
# Nor `minimax_m3_q8_tiny`: such changes move this prompt's KL by up to 5e-5.
# `minimax_m3_int_dot.rs` holds the file.
#
# If a row of `kimi_k3_mxfp4_tiny` turns red here, suspect the prompt first: the
# same changes give libllama other answers to it for 9 of 12 files, over either
# cache. It is in the list because Frink matches it on ARM and x86.
LONG_PROMPT = ",".join(str(3 + (i * 7919 + 13) % 45) for i in range(100))
# What a run sets on both sides: FRINK_CTK is K's type and FRINK_CTV V's,
# and frink and the dumper read both. LLAMA_LOGITS_FLASH_ATTN=0 is -fa off.
F32 = {"FRINK_CTK": "f32", "FRINK_CTV": "f32"}
GOLDENS = dict(F32, LLAMA_LOGITS_FLASH_ATTN="0")
ONE_THREAD = {"LLAMA_LOGITS_THREADS": "1"}
# An f32 cache with flash attention on, which casts it to f16: one fixture
# per body that could forget to (#908). `grok_tiny` is here because
# llama.cpp turns flash attention off for it whatever it is asked.
F32_FLASH = ("llama_q4k_tiny", "smallthinker_swa2_tiny",
             "muse_glimmer_tiny", "baichuan13b_tiny", "grok_tiny")
# The fixtures of LONG run over both types here and not as a unit test that
# f32 answers as f16, because libllama's own answers differ: these engines
# also keep an index of keys in the cache's type, which flash attention does
# not cast. NemoChonk's differ at 100 tokens, DeepSeek-V4's at 230.
# Read by llama.cpp without its CPU repacking: the repacked mul_mat_id at
# the pin keeps one row per token and expert (`repack.cpp`,
# forward_mul_mat_id), and two experts of one GroveMoE group send two to
# their chunk expert, which overwrites its neighbour's. Only an ARM build
# repacks Q8_0; the generic product, which has the room, agrees with frink.
NO_REPACK = {"grovemoe_q8_tiny"}
# (fixture, prompt, configuration, label)
EXTRA = [(name, LONG_PROMPT, ONE_THREAD, "100 tokens, f16") for name in LONG] + [
    (name, LONG_PROMPT, dict(F32, **ONE_THREAD), "100 tokens, f32, flash attention")
    for name in LONG
] + [
    (name, GRAPH_PROMPT, dict(F32, **ONE_THREAD), "f32, flash attention")
    for name in F32_FLASH
]


def expectations():
    rows = {}
    with open(MANIFEST) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line:
                name, expect = line.split()[:2]
                rows[name] = expect
    return rows


def observe(frink, dumper, path, prompt=GRAPH_PROMPT, config=GOLDENS):
    cmd = [frink, "parity", "-m", path, "--dumper", dumper, "--tokens", prompt,
           "--decode-steps", STEPS]
    # The goldens' configuration unless the row names another: f32 K/V
    # without flash attention. Either alone moves llama.cpp's own answer on
    # these fixtures by more than the MATCH line.
    env = dict(os.environ, FRINK_METAL="0", FRINK_CUDA="0", **config)
    if os.path.basename(path).removesuffix(".gguf") in NO_REPACK:
        env["LLAMA_LOGITS_REPACK"] = "0"
    # Its own process group, so a reference that never returns (libllama
    # 604cc430 spun in `ggml_compute_forward_rope_flt` on `plamo2_tiny`)
    # is killed with frink rather than orphaned. Every fixture
    # finishes in seconds; a minute is a hang, not a slow file.
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         errors="replace",
                         env=env, start_new_session=True)
    try:
        out, _ = p.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        return "timeout", "no answer within 60 s"

    prefill = re.search(r"^parity \S+: (\S+)", out, re.M)
    decode = re.search(r"^decode: (\S+)", out, re.M)
    if prefill and decode and prefill.group(1) == "MATCH" and decode.group(1) == "MATCH":
        # How far a match is, first token and worst step: under the noise
        # line is not the same as equal, and only the number says which.
        first = re.search(r"^ *KL\(llama\|\|frink\) (\S+) nats", out, re.M)
        worst = re.search(r"worst KL\S* ([^\s;]+)", out)
        kl = [m.group(1) if m else "?" for m in (first, worst)]
        return "match", f"KL first token {kl[0]}, worst step {kl[1]}"
    if prefill:
        steps = [" ".join(s.split()) for s in re.findall(r"^ *(step +\d+ .*)$", out, re.M)]
        worst = re.findall(r"worst KL\S* \S+", out)
        return (f"prefill={prefill.group(1)},decode={decode.group(1) if decode else 'none'}",
                "; ".join(worst + steps[:6]))
    last = out.strip().splitlines()[-1] if out.strip() else f"exit {p.returncode}"
    ref_failed = "reference dumper failed" in out or "reference decode failed" in out
    frink_failed = "frink prefill" in out or "frink teacher-forced" in out
    if ref_failed:
        # The reference runs second, so frink got through its own load.
        return "ref-fails", last
    if frink_failed:
        try:
            probe = subprocess.run([dumper, path, os.devnull] + prompt.split(","),
                                   capture_output=True, text=True, timeout=60,
                                   # The log cuts a long token list by bytes.
                                   errors="replace")
            ref_ok = probe.returncode == 0
        except subprocess.TimeoutExpired:
            ref_ok = False
        if not ref_ok:
            return "both-fail", last
        # A refusal BY NAME is coverage; any other frink error where
        # libllama answers is a failure to load a file it should run.
        named = "requires unimplemented feature" in out
        return ("refused" if named else "frink-fails"), last
    return "error", last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frink")
    ap.add_argument("dumper")
    ap.add_argument("--summary")
    ap.add_argument("--observe", action="store_true")
    a = ap.parse_args()
    expect = {} if a.observe else expectations()
    names = sorted(f[:-5] for f in os.listdir(FIXTURES) if f.endswith(".gguf"))
    missing = sorted(set(names) - set(expect)) if not a.observe else []
    stale = sorted(set(expect) - set(names))
    rows, bad = [], 0
    for name in names:
        if expect.get(name) == "skip":
            rows.append(f"| `{name}` | skip | skip | |")
            print(f"fixture skip {name}", flush=True)
            continue
        got, why = observe(a.frink, a.dumper, os.path.join(FIXTURES, name + ".gguf"))
        if a.observe:
            note = why if got != "match" else ""
            print(f"{name}\t{got}\t# {note}" if note else f"{name}\t{got}", flush=True)
            continue
        want = expect.get(name, "(not listed)")
        ok = got == want
        bad += not ok
        rows.append(f"| `{name}` | {got} | {want} | {'' if ok else 'DIFFERS'} {why} |")
        print(f"fixture {'ok  ' if ok else 'FAIL'} {name}: {got} (expected {want}) {why}", flush=True)
    for name, prompt, config, label in () if a.observe else EXTRA:
        got, why = observe(a.frink, a.dumper, os.path.join(FIXTURES, name + ".gguf"), prompt,
                           config)
        ok = got == "match"
        bad += not ok
        rows.append(f"| `{name}`, {label} | {got} | match | {'' if ok else 'DIFFERS'} {why} |")
        print(f"fixture {'ok  ' if ok else 'FAIL'} {name} ({label}): {got} (expected match) {why}", flush=True)
    for name in stale:
        bad += 1
        print(f"fixture FAIL {name}: listed in {MANIFEST} but no such fixture")
    if a.summary and not a.observe:
        with open(a.summary, "a") as f:
            f.write(f"### Fixtures through `frink parity` ({bad} not as expected)\n\n")
            f.write("| fixture | observed | expected | |\n|---|---|---|---|\n")
            f.write("\n".join(rows) + "\n\n")
    if missing:
        print(f"{len(missing)} fixture(s) not listed in {MANIFEST}: {' '.join(missing)}")
    return 1 if bad or missing else 0


if __name__ == "__main__":
    sys.exit(main())
