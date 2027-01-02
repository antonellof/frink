#!/usr/bin/env python3
"""The limit of each prompt in the tests that hold Frink's batch of 48 tokens
to its batches of 7 with the GEMM's half tiles taken out (`deepseek4` and
`xing4_0`, `*_metal_f32_tiles.rs`), from libllama alone.

    tools/oracle/sevens_limits.py --metal REF_LOGITS FILE.gguf...
        > crates/frink-models/tests/fixtures/sevens_limits.tsv

The files are the tests', `deepseek4_tiny.gguf` and so on. The prompts are 40
pieces of 48 tokens of `aperiodic_prompt()`. Each goes through
libllama's Metal in sevens, for the file and for 64 copies of it with the last
bit of every F32 weight up or down (`prompt_margin.py`). `moved` is how far the
farthest copy's last logits are from the file's own, and the limit is twice that
(ADR 0011).

Where a layer chooses, a near tie can turn in a copy and move the logits by far
more than rounding does. `jumped` counts the copies that are over 0.1. Where one
copy alone jumps, the limit is twice the largest move of the other 63, and the
last column names the seed of that one. Where more do, the limit stays twice the
largest, which catches little more than garbage.

libllama's own batch of 48 gives no limit: it goes through the half tiles that
the tests take out, and is farther from its sevens for it. Needs what
`prompt_margin.py` needs.

REF_LOGITS is `scripts/gptoss_reference_logits.cpp` over a Metal build of the
pin's libllama. The library it links is asked for its commit first, and any
other than `tools/llama_cpp_pin`, or a changed tree, ends the run.
"""

import argparse
import ctypes
import os
import pathlib
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from goldens import aperiodic_prompt
from prompt_margin import answer, moved

PROMPTS, LENGTH, COPIES, JUMP = 40, 48, 64, 0.1


def stop_unless_at_the_pin(binary):
    """By `ggml_commit()` of the library that `binary` loads; cmake adds
    "-dirty" to it where the tree was changed."""
    pin = (pathlib.Path(__file__).parents[1] / "llama_cpp_pin").read_text().strip()
    load = subprocess.run(["otool", "-l", binary], check=True, capture_output=True,
                          text=True).stdout
    paths = re.findall(r"cmd LC_RPATH\n.*\n\s+path (.+) \(offset", load)
    found = [lib for p in paths if (lib := pathlib.Path(p) / "libggml-base.dylib").exists()]
    if not found:
        sys.exit(f"{binary}: no libggml-base.dylib on its rpath")
    commit = ctypes.CDLL(str(found[0])).ggml_commit
    commit.restype = ctypes.c_char_p
    commit = commit().decode()
    if len(commit) < 7 or not pin.startswith(commit):
        sys.exit(f"{found[0]} is llama.cpp {commit}, not the pin {pin}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metal", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    stop_unless_at_the_pin(a.metal)
    tokens = aperiodic_prompt(n=PROMPTS * LENGTH).split()
    prompts = [tokens[i:i + LENGTH] for i in range(0, len(tokens), LENGTH)]
    print("# Made by tools/oracle/sevens_limits.py from libllama's Metal. Not by hand.")
    print("# file\tprompt\tmoved\tjumped\tlimit\talone")
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(a.jobs) as pool:
        for path in a.files:
            name = os.path.basename(path).removesuffix("_tiny.gguf")
            files = [path] + [moved(path, os.path.join(tmp, f"{s}.gguf"), s)
                              for s in range(COPIES)]
            for i, prompt in enumerate(prompts):
                own, *rows = pool.map(lambda f: answer(a.metal, f, prompt, 1, 7)[1], files)
                far = np.array([np.abs(r - own).max() for r in rows])
                if not np.isfinite(far).all():
                    sys.exit(f"{name}, prompt {i}: not finite")
                jumped = np.flatnonzero(far > JUMP)
                alone = len(jumped) == 1
                spread = np.delete(far, jumped).max() if alone else far.max()
                print(f"{name}\t{i}\t{far.max():.3e}\t{len(jumped)}\t{2 * spread:.3e}"
                      f"\t{jumped[0] if alone else '-'}", flush=True)
            print(f"{name}: done", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
