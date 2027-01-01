#!/usr/bin/env python3
"""Whether libllama's own choices on a prompt have a margin, where a layer
chooses: the experts of a router, the positions or blocks of an indexer.

    tools/oracle/choice_margin.py --metal REF_LOGITS --gaps CHOICE_GAPS
        --experts 2 [--steps 32] [--answers] FILE.gguf PROMPT...

A PROMPT is one of `prompt_margin.py`, or `SEED:LENGTH` for that many tokens
of its sequence from that seed. CHOICE_GAPS is `choice_gaps.cpp`, built.

`prompt_margin.py` moves the last bits of the weights, and that can leave a
near tie standing: two experts 1e-3 apart, whose scores the copies move by
less and tensor units by more. Another GPU, or Frink, then takes the other,
and both are right (#1201). So libllama's Metal is run on its own greedy
tokens with tensor units and without, and a prompt passes where

  every choice is the same in both, and
  the last one kept leads the first one left out by at least twice what any
  score of that choice moves between the two.

With `--answers` only the prompt's last token and the steps are judged: of
hundreds of tokens one is always near a tie, and is one row of the many that
the answer reads. What such a one moves is then `prompt_margin.py`'s to show.

Frink is not asked here. Exit status is 1 unless every prompt passes. Needs
what `prompt_margin.py` needs.
"""

import argparse
import os
import subprocess
import sys

from goldens import aperiodic_prompt
from prompt_margin import answer, tokens_of


def prompt_of(name):
    seed, colon, length = name.partition(":")
    if colon and seed.isdigit():
        return aperiodic_prompt(int(seed), int(length)).split()
    return tokens_of(name)


def choices(binary, path, n_prompt, tokens, experts, simd):
    """{(tensor, nth, position): (ids kept, scores)}"""
    env = dict(os.environ)
    env.pop("CPU", None)
    env.pop("GGML_METAL_TENSOR_DISABLE", None)
    if simd:
        env["GGML_METAL_TENSOR_DISABLE"] = "1"
    out = subprocess.run([binary, path, str(n_prompt), " ".join(tokens), str(experts)],
                         env=env, stdin=subprocess.DEVNULL, capture_output=True,
                         text=True, errors="replace")
    if out.returncode or "is not read" in out.stderr:
        sys.exit(f"{binary} {path}: exit {out.returncode}\n{out.stderr[-600:]}")
    made = {}
    for line in out.stdout.splitlines():
        of, kept, scores = line.split("|")
        made[tuple(of.split())] = (set(map(int, kept.split())),
                                   [float(s) for s in scores.split()])
    if not made:
        sys.exit(f"{path}: no layer of it chooses")
    return made


def lead(kept, scores):
    """Of the last one kept over the first left out; None where none is."""
    out = [s for i, s in enumerate(scores) if i not in kept and s > -1e30]
    return min(scores[i] for i in kept) - max(out) if out else None


def judge(units, simd, first=0):
    """(whether it passes, what was found), from position `first` on"""
    if units.keys() != simd.keys():
        return False, "other choices are made"
    least = None
    for key, (kept, scores) in units.items():
        if int(key[2]) < first:
            continue
        where = f"{key[0]} at position {key[2]}"
        kept_simd, scores_simd = simd[key]
        if kept != kept_simd:
            return False, f"{where}: {sorted(kept)} and {sorted(kept_simd)}"
        leads = [lead(kept, scores), lead(kept, scores_simd)]
        if None in leads:
            continue
        moved = max(abs(a - b) for a, b in zip(scores, scores_simd)
                    if a > -1e30 and b > -1e30)
        if min(leads) < 2 * moved:
            return False, f"{where}: leads by {min(leads):.1e}, its scores move {moved:.1e}"
        least = min(leads) if least is None else min(least, *leads)
    return True, "nothing is left out" if least is None else f"the least lead is {least:.1e}"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metal", required=True)
    ap.add_argument("--gaps", required=True)
    ap.add_argument("--experts", type=int, required=True)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--answers", action="store_true")
    ap.add_argument("file")
    ap.add_argument("prompts", nargs="+")
    a = ap.parse_args()
    failed = 0
    for name in a.prompts:
        prompt = prompt_of(name)
        told = [answer(a.metal, a.file, prompt, a.steps, simd=s)[0] for s in (False, True)]
        if told[0] != told[1]:
            good, why = False, "tensor units change a token"
        else:
            tokens = prompt + told[0].split()[1:a.steps]
            good, why = judge(*(choices(a.gaps, a.file, len(prompt), tokens, a.experts, s)
                                for s in (False, True)),
                              first=len(prompt) - 1 if a.answers else 0)
        failed += not good
        print(f"{'ok  ' if good else 'TIE '} {name[:40]:40} {why}", flush=True)
    sys.exit(failed > 0)


if __name__ == "__main__":
    main()
