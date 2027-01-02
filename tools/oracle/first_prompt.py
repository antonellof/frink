#!/usr/bin/env python3
"""The first prompts of a list on which no GPU should have to toss a coin, for
Metal goldens of whole greedy answers.

    tools/oracle/first_prompt.py --metal REF_LOGITS FILE.gguf LENGTH[:CUT] ...

LENGTH is a prompt's tokens, CUT the sizes of the batches it is given in as
well ("12:5,5,2"). For each LENGTH the candidates are the first LENGTH tokens
of `aperiodic_prompt(seed, 600)`, seeds 1 to 64, in that order. The first is
taken which, on libllama's Metal with an f16 cache and flash attention on auto,
with tensor units and without, whole and cut,

  * has at least 8 different tokens in its 32 steps, the same in every form;
  * keeps them in 64 copies of the file with the last bit of every F32 weight
    moved (`moved` in `prompt_margin.py`);
  * never has its two best tokens closer than GAP, nor closer than ten times
    the furthest any copy is from the answer.

GAP is 6e-2: GitHub's virtual GPU was up to 2.8e-2 from libllama's answer on
an M5 (`llama_gpu_q8_bias`, #1259), and two logits can move towards each other.

Frink is not asked. Exit status is 1 where a LENGTH has no such prompt: the
file is then not used.
"""

import argparse
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from goldens import aperiodic_prompt
from prompt_margin import moved

GAP, SEEDS, COPIES, STEPS = 6e-2, range(1, 65), 64, 32


def answer(binary, path, prompt, cut, simd):
    """(tokens, logits a step)."""
    import os
    import subprocess

    env = {**os.environ, "REF_DECODE_STEPS": str(STEPS), "REF_LAST_ONLY": "1",
           "REF_KV_F16": "1", "REF_FLASH_ATTN": "auto", "REF_NGL": "99",
           "REF_N_CTX": str(max(512, len(prompt) + STEPS + 1))}
    if cut:
        env["REF_BATCHES"] = cut
    if simd:
        env["GGML_METAL_TENSOR_DISABLE"] = "1"
    out = subprocess.run([binary, path, *prompt], env=env, stdin=subprocess.DEVNULL,
                         capture_output=True, text=True, errors="replace")
    if out.returncode or "MTL0" not in out.stderr:
        sys.exit(f"{path}: exit {out.returncode}, or nothing on MTL0\n{out.stderr[-600:]}")
    lines = [line.split() for line in out.stdout.splitlines()]
    tokens = next(line[1:] for line in lines if line and line[0] == "tokens")
    return tokens, np.array([line[1:] for line in lines if line and line[0] == "logits"], float)


def judge(binary, path, copies, prompt, cuts, jobs):
    """Why the prompt is not taken, or None, and a line for each form."""
    forms = [(cut, simd) for simd in (False, True) for cut in cuts]
    bases = [answer(binary, path, prompt, *form) for form in forms]
    if len(set(bases[0][0])) < 8:
        return "fewer than 8 different tokens", []
    if any(b[0] != bases[0][0] for b in bases):
        return "the forms part", []
    gaps = []
    for _, logits in bases:
        best = np.sort(logits, axis=1)
        gaps.append((best[:, -1] - best[:, -2]).min())
    if min(gaps) < GAP:
        return f"a gap of {min(gaps):.1e}", []
    shown = []
    for (cut, simd), base, gap in zip(forms, bases, gaps):
        with ThreadPoolExecutor(jobs) as pool:
            runs = list(pool.map(lambda c: answer(binary, c, prompt, cut, simd), copies))
        if any(r[0] != base[0] for r in runs):
            return "a copy parts", []
        rows = np.array([np.abs(r[1] - base[1]).max(axis=1) for r in runs])
        if gap < 10 * rows.max():
            return f"a gap of {gap:.1e} and a spread of {rows.max():.1e}", []
        spread = rows[:, 0].max(), rows.max(), np.median(rows, axis=1).max()
        shown.append(f"  {cut or 'whole'}{' simd' * simd}: gap {gap:.1e}, spread of the prompt, "
                     f"worst and median row {' '.join(f'{x:.2e}' for x in spread)}")
    return None, shown


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metal", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("file")
    ap.add_argument("lengths", nargs="+")
    a = ap.parse_args()
    found = True
    with tempfile.TemporaryDirectory() as d:
        copies = [moved(a.file, f"{d}/{i}.gguf", i) for i in range(COPIES)]
        for want in a.lengths:
            n, _, cut = want.partition(":")
            for seed in SEEDS:
                prompt = aperiodic_prompt(seed, 600).split()[: int(n)]
                why, shown = judge(a.metal, a.file, copies, prompt, [None] + [cut] * bool(cut), a.jobs)
                print(f"{want} seed {seed}: {why or 'TAKEN'}", *shown, sep="\n", flush=True)
                if why is None:
                    break
            else:
                found = False
    sys.exit(not found)


if __name__ == "__main__":
    main()
