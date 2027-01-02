#!/usr/bin/env python3
"""ggml-metal's table of simdgroup widths for its vector attention, as Rust.

    tools/oracle/fa_vec_table.py LLAMA_CPP_SRC \\
        > crates/frink-metal/src/attn/fa_batch_table.rs

Reads `fa_vec_tuned_table` and the checks around it in
`ggml/src/ggml-metal/ggml-metal-tuning.{cpp,h}`, of a checkout that is at
`tools/llama_cpp_pin`. Kept are the rows of the cache types Frink has on Metal
and of heads whose keys and values are one of its widths.
"""

import pathlib
import re
import subprocess
import sys

TYPES = {"F16": "F16", "Q8_0": "Q8_0", "Q4_0": "Q4_0"}
WIDTHS = (32, 64, 96, 128, 256, 512)

src = pathlib.Path(sys.argv[1])
pin = (pathlib.Path(__file__).parents[1] / "llama_cpp_pin").read_text().strip()
head = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], check=True,
                      capture_output=True, text=True).stdout.strip()
if head != pin:
    sys.exit(f"{src} is llama.cpp {head}, not the pin {pin}")
metal = src / "ggml/src/ggml-metal"
header = (metal / "ggml-metal-tuning.h").read_text()
table = (metal / "ggml-metal-tuning.cpp").read_text()
for line in ("FA_VEC_NE11_BUCKETS[] = { 1024, 4096, 16384 };",
             "FA_VEC_NE01_BUCKETS[] = { 2, 3, 4, 5 };"):
    if line not in header:
        sys.exit(f"upstream's buckets are others: no `{line}`")
table = table[table.index("fa_vec_tuned_table[] = {"):]
table = table[:table.index("\n};")]
rows = re.findall(r"\{ \{ (\d+), GGML_TYPE_(\w+), (\d+), (\d+), (-?\d+), (\d+) \}, "
                  r"\{ (\d+), (\d+) \} \},", table)
if len(rows) != len(re.findall(r"^    \{ \{", table, re.M)):
    sys.exit("a row of the table does not read")
print("""//! Made by `tools/oracle/fa_vec_table.py` from `fa_vec_tuned_table`
//! (`ggml-metal-tuning.cpp`). Not by hand.

use crate::kv_wire::MetalKvDtype::{self, F16, Q4_0, Q8_0};

/// `(GPU family, cache type, head width, cells, queries, (Q, NE))`. `cells` and
/// `queries` are upstream's buckets, and `cells` is -1 in the row that holds
/// for every length without one of its own.
pub(super) type Row = (u8, MetalKvDtype, u16, i8, u8, (u8, u8));

#[rustfmt::skip]
pub(super) const TUNED: &[Row] = &[""")
for family, kind, dk, dv, cells, queries, q, ne in rows:
    if kind in TYPES and dk == dv and int(dk) in WIDTHS:
        print(f"    ({family}, {TYPES[kind]}, {dk}, {cells}, {queries}, ({q}, {ne})),")
print("];")
