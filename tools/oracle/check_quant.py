#!/usr/bin/env python3
"""Fails if any fixture holds a tensor type the one-libllama oracle cannot judge.

    tools/oracle/check_quant.py   (with llama.cpp's gguf-py on PYTHONPATH)

`tools/oracle/llama_build.sh` builds ONE libllama, where
`tools/build_llama_logits.sh` asks for two. The second build exists to
measure how far two libllama builds disagree on a K-quant file, where
llama.cpp quantizes the activation to Q8_K and builds differ by up to
3.5e-2 in KL (#111). On F32, F16, BF16 and Q8_0 two builds agree, and so
on MXFP4, whose activation is Q8_0 (`vec_dot_type`) and whose dot sums
integers per block; one reference is the whole experiment there. I32
and I64 hold ids (DeepSeek-V4's token-to-expert table, a drafter's
table from its own tokens to the target's), which no kernel rounds.

Q2_K to Q6_K, Q4_1, Q5_1, Q1_0, Q2_0, TQ2_0 and NVFP4 are here for
`make_kquant_fixture.py` alone (#895, #1093). frink adds their dots in the f32 order of the one libllama CI
builds (ADR 0009), so the row asks for MATCH against that build and needs
no line for how far another build would be. A host whose build adds in
an order frink does not follow (ADR 0009 lists them) may read DRIFT
there; that is the host, not a finding.

This check is what keeps that true: a fixture in any other type stops the run instead of being judged
against a line nobody measured.
"""

import glob
import os
import sys

from gguf import GGUFReader

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ALLOWED = {"F32", "F16", "BF16", "Q8_0", "MXFP4", "I32", "I64"} | {
    "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q4_1", "Q5_1", "Q1_0", "Q2_0", "TQ2_0", "NVFP4"}


def main():
    bad = []
    for path in sorted(glob.glob(os.path.join(ROOT, "crates/frink-models/tests/fixtures/*.gguf"))):
        kinds = {t.tensor_type.name for t in GGUFReader(path).tensors}
        if kinds - ALLOWED:
            bad.append(f"{os.path.basename(path)}: {sorted(kinds - ALLOWED)}")
    for b in bad:
        print(f"fixture type outside {sorted(ALLOWED)}: {b}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
