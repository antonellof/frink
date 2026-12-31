#!/usr/bin/env python3
"""How far libmtmd's own Metal answer for an image moves with the last bit of
the projector's F32 weights: what a Metal image golden's limit may be set from.

    tools/oracle/image_margin.py --metal MTMD_EMBD [--seeds 12]
        MMPROJ.gguf TEXT.gguf IMAGE.ppm...

The image form of `prompt_margin.py`'s `bits`, over the same moved files, with
tensor units on and off. Frink is not asked here. Each figure is the worst
difference (max, and mean over the image) of `--seeds` files from the file as
it is; twice it is what the golden's limit may state. The dumper's own
variables pass through: `MTMD_EMBD_FLASH=1` for a golden taken with it.

Needs numpy and the pin's gguf-py on PYTHONPATH.
"""

import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

from prompt_margin import moved


def answer(binary, mmproj, text, image, simd):
    env = {k: v for k, v in os.environ.items() if k != "GGML_METAL_TENSOR_DISABLE"}
    env["MTMD_EMBD_GPU"] = "1"
    if simd:
        env["GGML_METAL_TENSOR_DISABLE"] = "1"
    out = subprocess.run([binary, mmproj, text, image], env=env, stdin=subprocess.DEVNULL,
                         capture_output=True, text=True, errors="replace")
    if out.returncode:
        sys.exit(f"{binary} {mmproj}: exit {out.returncode}\n{out.stderr[-600:]}")
    return np.array(out.stdout.split(), dtype=np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metal", required=True)
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("mmproj")
    ap.add_argument("text")
    ap.add_argument("images", nargs="+")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        files = [moved(a.mmproj, os.path.join(tmp, f"{s}.gguf"), s) for s in range(a.seeds)]
        for image in a.images:
            for simd in (False, True):
                base = answer(a.metal, a.mmproj, a.text, image, simd)
                far = [np.abs(answer(a.metal, f, a.text, image, simd) - base) for f in files]
                print(f"{os.path.basename(image)} tensor units {'off' if simd else 'on '}"
                      f" bits max {max(d.max() for d in far):.3e}"
                      f" mean {max(d.mean() for d in far):.3e}", flush=True)


if __name__ == "__main__":
    main()
