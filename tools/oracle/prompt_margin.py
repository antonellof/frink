#!/usr/bin/env python3
"""Whether libllama's own answer to a prompt has a margin, before it becomes a
Metal golden.

    tools/oracle/prompt_margin.py --metal REF_LOGITS [--cpu REF_LOGITS]
        [--batches 1,2,3,4,5,6,7,8] [--seeds 12] [--steps 32] [--limit 5e-2]
        FILE.gguf PROMPT...

A PROMPT is a macro of `goldens.py` (`@APERIODIC`), `@SEED:9` for that
sequence from another seed, or token ids in quotes ("3 7 11").

Where a layer chooses (an indexer's positions, a router's experts), two
candidates can be so close that rounding decides between them. A golden of such
a prompt is one of two right answers, and another GPU gives the other. Frink is
not asked here: a prompt is chosen by what libllama says, never by where frink
passes. libllama's Metal, with an f16 cache and flash attention on auto, as a
default run has both, is compared with itself and with its CPU:

  batches  the prompt in batches of each size, tensor units on and off. A size
           of 9 or more takes ggml-metal's GEMM, which rounds to half and
           differently on tensor units: ask for that size alone.
  bits     the last bit of every F32 weight up or down, at random, `--seeds`
           files, in the smallest and the largest of the sizes.
  cpu      libllama's CPU build, the prompt whole and in the smallest of the
           sizes. Counted for files that are F32 throughout:
           beside other weights its CPU rounds the activations (to Q8_0 for a
           Q8_0 matrix) and Metal does not.

Each column is the worst logit difference over all steps, and `!3/12` that 3 of
12 answers flipped: other tokens, or a difference above `--limit`, because a
choice can turn without a token turning. A prompt passes without a flip.
Agreement in one column is not enough; prompts have passed the first and failed
the others. Twice the `bits` figure is what the golden's limit may state.

Exit status is 1 unless every prompt passes. Needs numpy and the pin's
gguf-py on PYTHONPATH.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import gguf
import numpy as np

from goldens import aperiodic_prompt, expand


def tokens_of(prompt):
    if prompt.startswith("@SEED:"):
        return aperiodic_prompt(int(prompt[len("@SEED:"):])).split()
    return [t for word in prompt.split() for t in expand(word)]


def answer(binary, path, prompt, steps, batch=None, simd=False, metal=True):
    """(tokens, logits a step), the prompt whole where `batch` is None."""
    env = {
        **os.environ,
        "REF_DECODE_STEPS": str(steps),
        "REF_LAST_ONLY": "1",
        "REF_KV_F16": "1",
        "REF_FLASH_ATTN": "auto",
        "REF_N_CTX": str(max(128, len(prompt) + steps + 1)),
    }
    if metal:
        env["REF_NGL"] = "99"
    if batch:
        whole, rest = divmod(len(prompt), batch)
        cut = [batch] * whole + [rest] * bool(rest)
        env["REF_BATCHES"] = ",".join(map(str, cut))
    if simd:
        env["GGML_METAL_TENSOR_DISABLE"] = "1"
    out = subprocess.run([binary, path, *prompt], env=env, stdin=subprocess.DEVNULL,
                         capture_output=True, text=True, errors="replace")
    if out.returncode:
        sys.exit(f"{binary} {path}: exit {out.returncode}\n{out.stderr[-600:]}")
    if metal and "MTL0" not in out.stderr:
        sys.exit(f"{binary} put nothing on MTL0: not a Metal build")
    lines = out.stdout.splitlines()
    tokens = [line for line in lines if line.startswith("tokens")]
    logits = [line.split()[1:] for line in lines if line.startswith("logits")]
    if len(tokens) != 1 or not logits:
        sys.exit(f"{binary} {path}: no answer\n{out.stderr[-600:]}")
    return tokens[0], np.array(logits, dtype=np.float64)


def moved(path, to, seed):
    """`path` with every F32 weight one representable step up or down."""
    shutil.copyfile(path, to)
    reader = gguf.GGUFReader(to, "r+")
    rng = np.random.default_rng(seed)
    for t in reader.tensors:
        if t.tensor_type == gguf.GGMLQuantizationType.F32:
            up = rng.integers(0, 2, t.data.shape).astype(bool)
            towards = np.where(up, np.float32(np.inf), np.float32(-np.inf))
            t.data[...] = np.nextafter(t.data, towards)
    reader.data.flush()
    return to


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metal", required=True)
    ap.add_argument("--cpu")
    ap.add_argument("--batches", default="1,2,3,4,5,6,7,8")
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--limit", type=float, default=5e-2)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("file")
    ap.add_argument("prompts", nargs="+")
    a = ap.parse_args()
    sizes = sorted({int(b) for b in a.batches.split(",")})
    kinds = {t.tensor_type.name for t in gguf.GGUFReader(a.file).tensors}
    cpu = a.cpu if kinds == {"F32"} else None
    if a.cpu and not cpu:
        print(f"cpu not counted: the file has {', '.join(sorted(kinds - {'F32'}))}")

    failed = 0
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(a.jobs) as pool:
        files = [moved(a.file, os.path.join(tmp, f"{s}.gguf"), s) for s in range(a.seeds)]
        for name in a.prompts:
            prompt = tokens_of(name)

            def ask(run):
                path, batch, simd = run
                return answer(a.metal, path, prompt, a.steps, batch, simd)

            ways = [(a.file, b, simd) for simd in (False, True) for b in sizes]
            base = dict(zip(ways, pool.map(ask, ways)))
            first = base[ways[0]]
            pairs = {"batches": [(first, got) for got in base.values()], "bits": []}
            # On tensor units and off only where the GEMM is taken.
            ends = [(b, s) for b in sorted({sizes[0], sizes[-1]})
                    for s in ((False, True) if b > 8 else (False,))]
            runs = [(f, b, s) for b, s in ends for f in files]
            for (_, b, s), got in zip(runs, pool.map(ask, runs)):
                pairs["bits"].append((base[(a.file, b, s)], got))
            if cpu:
                pairs["cpu"] = [(first, answer(cpu, a.file, prompt, a.steps, b, metal=False))
                                for b in (None, sizes[0])]
            line, good = [], True
            for what, of in pairs.items():
                far = [np.abs(x[1] - y[1]).max() for x, y in of]
                flips = sum(d > a.limit or x[0] != y[0] for d, (x, y) in zip(far, of))
                good &= flips == 0
                mark = f" !{flips}/{len(of)}" if flips else ""
                line.append(f"{what} {max(far, default=0.0):.1e}{mark}")
            failed += not good
            print(f"{'ok  ' if good else 'TIE '} {name[:40]:40} {'  '.join(line)}", flush=True)
    sys.exit(failed > 0)


if __name__ == "__main__":
    main()
