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

`nemochonk_mxfp4_tiny` runs once more on `ULP_PROMPT`, where libllama's
own x86 and arm64 answers part (ADR 0009), so no golden can hold it: it is
compared with the libllama of the host this runs on.

The fixtures of `LONG` run a second time, 100 tokens in llama.cpp's own
default configuration (an f16 cache, flash attention) on one thread, whose
count llama.cpp's split-KV kernel follows, and that run must match too: from 64 tokens on ggml's CPU attention is another kernel, and
a batch's grouped products take another one than a single token's.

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
        "nemochonk_tiny", "nemochonk_logit_tiny", "nemochonk_mxfp4_tiny")
LONG_PROMPT = ",".join(str(3 + (i * 7919 + 13) % 45) for i in range(100))
ULP_PROMPT = ("28,24,42,40,47,7,34,18,43,44,21,43,4,29,43,12,43,28,20,14,7,41,3,25,19,29,"
              "46,37,22,12")
# (fixture, prompt, llama.cpp's default configuration, label)
EXTRA = [(name, LONG_PROMPT, True, "100 tokens, f16") for name in LONG]
EXTRA.append(("nemochonk_mxfp4_tiny", ULP_PROMPT, False, "30 tokens"))


def expectations():
    rows = {}
    with open(MANIFEST) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line:
                name, expect = line.split()[:2]
                rows[name] = expect
    return rows


def observe(frink, dumper, path, prompt=GRAPH_PROMPT, default_config=False):
    cmd = [frink, "parity", "-m", path, "--dumper", dumper, "--tokens", prompt,
           "--decode-steps", STEPS]
    # The goldens' configuration on both sides: f32 K/V (FRINK_CTK sets
    # K and FRINK_CTV V, and frink AND the dumper read both) and
    # llama.cpp off its flash-attention path, which accumulates V in
    # f16. Either alone moves llama.cpp's own answer on these fixtures by
    # more than the MATCH line.
    env = dict(os.environ, FRINK_METAL="0", FRINK_CUDA="0")
    if default_config:
        env.update(LLAMA_LOGITS_THREADS="1")
    else:
        env.update(FRINK_CTK="f32", FRINK_CTV="f32", LLAMA_LOGITS_FLASH_ATTN="0")
    # Its own process group, so a reference that never returns (libllama
    # 604cc430 spun in `ggml_compute_forward_rope_flt` on `plamo2_tiny`)
    # is killed with frink rather than orphaned. Every fixture
    # finishes in seconds; a minute is a hang, not a slow file.
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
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
        return "match", ""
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
                                   capture_output=True, text=True, timeout=60)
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
            print(f"{name}\t{got}\t# {why}" if why else f"{name}\t{got}", flush=True)
            continue
        want = expect.get(name, "(not listed)")
        ok = got == want
        bad += not ok
        rows.append(f"| `{name}` | {got} | {want} | {'' if ok else 'DIFFERS'} {why} |")
        print(f"fixture {'ok  ' if ok else 'FAIL'} {name}: {got} (expected {want}) {why}", flush=True)
    for name, prompt, default_config, label in () if a.observe else EXTRA:
        got, why = observe(a.frink, a.dumper, os.path.join(FIXTURES, name + ".gguf"), prompt,
                           default_config)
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
