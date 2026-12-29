#!/usr/bin/env python3
"""`unigram-test-vocab.gguf` with the 256 BYTE entries `<0x00>`..`<0xFF>`
appended: the vocabulary for which llama.cpp spells an unmatched span byte
by byte instead of as one unknown token (`llama-vocab.cpp:1360,1488`).

Usage:
    PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_unigram_bytes_fixture.py \\
        crates/frink-models/tests/fixtures/unigram-test-vocab.gguf \\
        crates/frink-models/tests/fixtures/unigram-bytes-test-vocab.gguf
"""

import sys

import gguf


def main(src: str, out: str) -> None:
    r = gguf.GGUFReader(src)
    get = lambda k: r.fields["tokenizer.ggml." + k].contents()
    byte = [f"<0x{b:02X}>" for b in range(256)]
    w = gguf.GGUFWriter(out, r.fields["general.architecture"].contents())
    for key, field in r.fields.items():
        if key.startswith("tokenizer.ggml.") or key.startswith("GGUF.") or key == "general.architecture":
            continue
        w.add_key_value(key, field.contents(), field.types[0])
    w.add_tokenizer_model("t5")
    w.add_token_list(get("tokens") + byte)
    w.add_token_scores(get("scores") + [0.0] * 256)
    # The source file has no types, which llama.cpp reads as all NORMAL.
    normal = [int(gguf.TokenType.NORMAL)] * len(get("tokens"))
    w.add_token_types(normal + [int(gguf.TokenType.BYTE)] * 256)
    w.add_unk_token_id(get("unknown_token_id"))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
