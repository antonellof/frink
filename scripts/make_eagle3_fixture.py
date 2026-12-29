#!/usr/bin/env python3
"""Generate the tiny synthetic EAGLE-3 drafts for `dflash_target_tiny`
(`make_dflash_fixture.py --target`), a `qwen3` of 4 layers.

    PYTHONPATH=/path/to/llama.cpp/gguf-py \\
        python3 scripts/make_eagle3_fixture.py OUT.gguf [--own | --residual]

What the drafts are built to tell apart (`src/models/eagle3.cpp`):

  * The ORDER of the three target layers in `fc`, and of the two halves of
    the attention input: neither matrix is symmetric in them, and the two
    norms are different.
  * The pair's POSITION: a token stands where the row it is read beside
    does, one before its own.
  * The row a drafted token is read beside: before the output norm.

The three files:

  * plain: the token table and the output head are the target's.
  * `--own`: narrower than the target, with a table and a head of its own,
    a vocabulary of 20 tokens mapped out of order (`d2t`), a norm over the
    three layers (`norm_before_fc`) and Llama 3's rope factors.
  * `--residual`: the normed row in the residual (`norm_before_residual`)
    and a head of its own over the whole vocabulary.

Weights are pseudo-random from fixed seeds, so the files are byte-stable.
The goldens come from libllama (`tools/oracle/eagle3_reference.cpp`), never
from frink.
"""

import argparse

import numpy as np

import gguf
from make_dflash_fixture import CTX, HEAD_DIM, N_EMBD, N_VOCAB, RMS_EPS, vocab, write

EXTRACT = [1, 2, 3]
N_HEAD = 4
N_HEAD_KV = 2
N_FF = 40
OWN_EMBD = 24
DRAFT_VOCAB = 20


def draft(out, own, residual):
    rng = np.random.default_rng(0xEA62 if own else 0xEA63 if residual else 0xEA61)

    def rnd(*shape):
        return (rng.standard_normal(shape) * 0.3).astype(np.float32)

    def norm(n):
        return (rnd(n) + 1.0).astype(np.float32)

    e = OWN_EMBD if own else N_EMBD
    w = gguf.GGUFWriter(out, "eagle3")
    w.add_name("frink-eagle3-draft-fixture")
    w.add_block_count(1)
    w.add_context_length(CTX)
    w.add_embedding_length(e)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_key_length(HEAD_DIM)
    w.add_value_length(HEAD_DIM)
    w.add_layer_norm_rms_eps(RMS_EPS)
    w.add_rope_freq_base(10000.0)
    w.add_rope_dimension_count(HEAD_DIM)
    w.add_file_type(gguf.LlamaFileType.ALL_F32)
    w.add_target_layers(EXTRACT)
    w.add_target_hidden_size(N_EMBD)
    w.add_norm_before_residual(residual)
    w.add_norm_before_fc(own)
    vocab(w)

    features = len(EXTRACT) * N_EMBD
    w.add_tensor("fc.weight", rnd(e, features))
    if own:
        w.add_tensor("enc.output_norm.weight", norm(features))
        w.add_tensor("token_embd.weight", rnd(N_VOCAB, e))
        w.add_tensor("output.weight", rnd(DRAFT_VOCAB, e))
        d2t = rng.permutation(N_VOCAB)[:DRAFT_VOCAB].astype(np.int64)
        w.add_tensor("d2t", d2t, raw_dtype=gguf.GGMLQuantizationType.I64)
        w.add_tensor("rope_freqs.weight", np.array([1.0, 1.5, 4.0, 8.0], dtype=np.float32))
    if residual:
        w.add_tensor("output.weight", rnd(N_VOCAB, e))
    w.add_tensor("output_norm.weight", norm(e))
    p = "blk.0."
    w.add_tensor(p + "attn_norm.weight", norm(e))
    w.add_tensor(p + "attn_norm_2.weight", norm(e))
    w.add_tensor(p + "attn_q.weight", rnd(N_HEAD * HEAD_DIM, 2 * e))
    w.add_tensor(p + "attn_k.weight", rnd(N_HEAD_KV * HEAD_DIM, 2 * e))
    w.add_tensor(p + "attn_v.weight", rnd(N_HEAD_KV * HEAD_DIM, 2 * e))
    w.add_tensor(p + "attn_output.weight", rnd(e, N_HEAD * HEAD_DIM))
    w.add_tensor(p + "ffn_norm.weight", norm(e))
    w.add_tensor(p + "ffn_gate.weight", rnd(N_FF, e))
    w.add_tensor(p + "ffn_up.weight", rnd(N_FF, e))
    w.add_tensor(p + "ffn_down.weight", rnd(e, N_FF))
    write(w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    kind = ap.add_mutually_exclusive_group()
    kind.add_argument("--own", action="store_true")
    kind.add_argument("--residual", action="store_true")
    a = ap.parse_args()
    draft(a.out, a.own, a.residual)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
