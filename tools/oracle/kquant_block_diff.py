#!/usr/bin/env python3
"""Counts the K-quant, Q8_0 and Q4_0 blocks that differ between two GGUFs of
the same source, per type, and reports any tensor whose TYPE differs.

    PYTHONPATH=$LLAMA/gguf-py python3 tools/oracle/kquant_block_diff.py a.gguf b.gguf

What `docs/CLI.md` (Quantize) quotes for frink against several builds of
`llama-quantize` (#750). The two files must hold the same tensors.
"""

import sys

from gguf import GGUFReader
from gguf.constants import GGML_QUANT_SIZES


def main():
    a = GGUFReader(sys.argv[1])
    b = {t.name: t for t in GGUFReader(sys.argv[2]).tensors}
    total, diff = {}, {}
    for t in a.tensors:
        u = b[t.name]
        if t.tensor_type != u.tensor_type:
            print(f"type {t.name}: {t.tensor_type.name} vs {u.tensor_type.name}")
            continue
        kind = t.tensor_type.name
        if kind not in ("Q4_0", "Q4_K", "Q5_K", "Q6_K", "Q8_0"):
            continue
        size = GGML_QUANT_SIZES[t.tensor_type][1]
        x, y = bytes(t.data.tobytes()), bytes(u.data.tobytes())
        n = len(x) // size
        total[kind] = total.get(kind, 0) + n
        diff[kind] = diff.get(kind, 0) + sum(
            x[i * size:(i + 1) * size] != y[i * size:(i + 1) * size] for i in range(n)
        )
    for kind in sorted(total):
        print(f"{kind}: {diff[kind]} of {total[kind]} blocks differ")


if __name__ == "__main__":
    main()
