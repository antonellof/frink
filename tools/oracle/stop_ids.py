#!/usr/bin/env python3
"""libllama's stop set for each vocabulary in tests/llama_stops/cases.json.

    PYTHONPATH=<llama.cpp>/gguf-py python3 tools/oracle/stop_ids.py \
        <stop_ids binary> <work dir> crates/frink-models/tests/llama_stops

Writes every case as a vocab-only GGUF under <work dir>, asks
tools/oracle/stop_ids.cpp which of its ids end a generation, and writes
the answers to golden.json.
"""

import json
import pathlib
import subprocess
import sys

import gguf

binary, work, cases_dir = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
work.mkdir(parents=True, exist_ok=True)
cases = json.loads((cases_dir / "cases.json").read_text(encoding="utf-8"))
paths = []
for n, case in enumerate(cases):
    path = work / f"{n}.gguf"
    writer = gguf.GGUFWriter(path, "llama")
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre(case.get("pre", "gpt-2"))
    writer.add_token_list(case["tokens"])
    writer.add_token_types([gguf.TokenType.CONTROL] * len(case["tokens"]))
    writer.add_token_merges(["a b"])
    for key, value in case.get("ids", {}).items():
        writer.add_uint32(f"tokenizer.ggml.{key}_token_id", value)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.close()
    paths.append(str(path))
out = subprocess.run([binary, *paths], check=True, capture_output=True, text=True).stdout
answers = out.splitlines()
assert len(answers) == len(cases), f"{len(answers)} answers for {len(cases)} cases"
golden = {
    case["name"]: [int(id) for id in line.split()] for case, line in zip(cases, answers)
}
lines = ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in golden.items())
(cases_dir / "golden.json").write_text("{\n" + lines + "\n}\n", encoding="utf-8")
