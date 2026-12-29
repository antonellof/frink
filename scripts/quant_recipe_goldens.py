#!/usr/bin/env python3
"""Ask the pin's `llama-quantize` which type it gives every tensor of a set
of synthetic checkpoints, one per architecture-specific rule in
`src/llama-quant.cpp`, and write the answers as the golden tables in
`crates/frink-cli/src/quantize/goldens/` that
`crates/frink-cli/src/quantize/recipe_golden_arch.rs` reads (#750).

    PYTHONPATH=$LLAMA/gguf-py python3 scripts/quant_recipe_goldens.py \
        $LLAMA_BUILD/bin/llama-quantize WORK_DIR crates/frink-cli/src/quantize/goldens

with `llama-quantize` built from the commit in `tools/llama_cpp_pin`.

Each checkpoint is written to WORK_DIR as an F32 GGUF whose header carries
what the architecture's `load_arch_hparams` reads (quantization reads the
header and never builds the graph, so the tensors only need the names and
shapes the rules look at). Keys a case does not set are added as the
loader asks for them (`fill_header`). Then, for each of the seven targets
frink writes, `llama-quantize --dry-run` prints the type it chose per
tensor, and that printout is the golden: nothing in the tables comes from
reading the C.

A golden starts with `# arch <name>` and the header's integer keys as
`# <key> <value>` (an array key as `# <key> array`). A row is the tensor
name, its shape, then the type under Q4_K_S, Q4_K_M, Q5_K_S, Q5_K_M, Q6_K,
Q8_0 and Q4_0. `-` is a tensor no mix converts (the keep-list); `F32` is a
tensor some mix converts and this one leaves at source precision
(RAON1_MINI's MLA latents under Q6_K and Q8_0). A checkpoint
`llama-quantize` refuses is `# refused <its message>` and no rows.
"""

import os
import re
import subprocess
import sys

import numpy as np
from gguf import GGUFWriter

MIXES = ["Q4_K_S", "Q4_K_M", "Q5_K_S", "Q5_K_M", "Q6_K", "Q8_0", "Q4_0"]
E = 256  # every matmul input a multiple of 256, so no row-length fallback


def base_kv(arch, n_layer, extra=None):
    kv = {
        f"{arch}.block_count": n_layer,
        f"{arch}.context_length": 4096,
        f"{arch}.embedding_length": E,
        f"{arch}.feed_forward_length": 512,
        f"{arch}.attention.head_count": 4,
        f"{arch}.attention.head_count_kv": 2,
        f"{arch}.attention.layer_norm_rms_epsilon": 1e-6,
        f"{arch}.attention.layer_norm_epsilon": 1e-6,
        f"{arch}.rope.dimension_count": 64,
    }
    kv.update(extra or {})
    return kv


def dense_layer(i, extra=()):
    t = [f"blk.{i}.attn_norm.weight:{E}"]
    for n in ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up"]:
        t.append(f"blk.{i}.{n}.weight:{E}x32")
    t.append(f"blk.{i}.ffn_down.weight:512x32")
    return t + [x.format(i=i) for x in extra]


def model(n_layer, per_layer=(), top=(), output=True):
    t = [f"token_embd.weight:{E}x64", f"output_norm.weight:{E}"]
    if output:
        t.append(f"output.weight:{E}x64")
    t += list(top)
    for i in range(n_layer):
        t += dense_layer(i, per_layer)
    return t


def thin(n_layer, moe=False):
    """Only the tensors whose type depends on the layer count."""
    down = "ffn_down_exps" if moe else "ffn_down"
    shape = "512x32x8" if moe else "512x32"
    t = [f"token_embd.weight:{E}x64", f"output_norm.weight:{E}", f"output.weight:{E}x64"]
    for i in range(n_layer):
        t += [f"blk.{i}.attn_k.weight:{E}x32", f"blk.{i}.attn_v.weight:{E}x32",
              f"blk.{i}.{down}.weight:{shape}"]
    return t


# name -> (arch, header, tensors)
CASES = {
    # The arch-independent keep-list entries new since b7650, on a plain llama.
    "keep_list": ("llama", base_kv("llama", 2), model(2, top=[
        f"engram_gate.weight:{E}x32", f"v.conv2d_spatial.weight:{E}x32",
        f"a.conv1d.0.weight:{E}x32", f"a.blk.0.conv_dw.weight:{E}x32",
        f"a.gen.wav.quant.proj.weight:{E}x32", f"v.blk.0.attn_gate.weight:{E}x32",
        f"x.token_types.weight:{E}x32",
    ])),
    "glm5_next": ("glm5-next", base_kv("glm5-next", 4, {"glm5-next.attention.indexer.kpool": 2, "glm5-next.attention.indexer.top_k": 2, "glm5-next.hyper_connection.count": 4, "glm5-next.rope.dimension_count": 0}), model(4, per_layer=[
        "blk.{i}.attn_q_a.weight:256x32", "blk.{i}.attn_q_b.weight:256x32",
        "blk.{i}.nextn.eh_proj.weight:256x32", "blk.{i}.hc_attn_fn.weight:256x32",
        "blk.{i}.indexer.attn_q_b.weight:256x32", "blk.{i}.indexer.attn_k.weight:256x32",
        "blk.{i}.indexer.proj.weight:256x32", "blk.{i}.indexer_compressor_gate.weight:256x32",
        "blk.{i}.indexer_compressor_ape.weight:256x32", "blk.{i}.ssm_f_a.weight:256x32",
        "blk.{i}.ssm_f_b.weight:256x32", "blk.{i}.ssm_g_a.weight:256x32",
        "blk.{i}.ssm_g_b.weight:256x32", "blk.{i}.ssm_beta.weight:256x32",
        "blk.{i}.attn_kv_a_mqa.weight:256x32", "blk.{i}.attn_k_b.weight:256x32",
        "blk.{i}.attn_v_b.weight:256x32",
    ])),
    "raon1": ("raon1", base_kv("raon1", 8, {"raon1.attention.head_count_kv": [0, 1, 0, 1, 0, 1, 0, 1], "raon1.hyper_connection.count": 4, "raon1.ssm.conv_kernel": 4, "raon1.attention.kv_lora_rank": 64, "raon1.attention.value_length": 64, "raon1.attention.key_length_mla": 128, "raon1.kda.head_dim": 64, "raon1.leading_dense_block_count": 0}), model(8, per_layer=[
        "blk.{i}.attn_kv_a_mqa.weight:256x32", "blk.{i}.attn_k_b.weight:256x32",
        "blk.{i}.attn_v_b.weight:256x32", "blk.{i}.attn_q_a.weight:256x32",
        "blk.{i}.attn_q_b.weight:256x32", "blk.{i}.ffn_down_shexp.weight:512x32",
        "blk.{i}.ffn_up_shexp.weight:256x32", "blk.{i}.ssm_g.weight:256x32",
        "blk.{i}.attn_gate.weight:256x32", "blk.{i}.hc_attn_fn.weight:256x32",
        "blk.{i}.ssm_f_a.weight:256x32", "blk.{i}.ssm_f_b.weight:256x32",
        "blk.{i}.ssm_beta.weight:256x32", "blk.{i}.ssm_rda.weight:256x32",
    ])),
    "muse_spark": ("muse-spark", base_kv("muse-spark", 4), model(4, per_layer=[
        "blk.{i}.ffn_latent_down.weight:256x32", "blk.{i}.ffn_latent_up.weight:256x32",
        "blk.{i}.attn_gate.weight:256x32",
    ])),
    "limite": ("limite", base_kv("limite", 2), model(2, per_layer=[
        "blk.{i}.attn_gate.weight:256x32", "blk.{i}.attn_ve_gate.weight:256x32",
        "blk.{i}.mudd_q.weight:256x32",
    ])),
    "inkling2": ("inkling2", base_kv("inkling2", 2, {"inkling2.shortconv.l_cache": 4, "inkling2.vocab_size": 64, "inkling2.vocab_size_unpadded": 64, "inkling2.attention.sliding_window_pattern": [True, False], "inkling2.expert_count": 2, "inkling2.expert_used_count": 1}), model(2, per_layer=[
        "blk.{i}.attn_q_conv.weight:256x32", "blk.{i}.attn_k_clip.weight:256x32",
        "blk.{i}.attn_res_query.weight:256x32", "blk.{i}.attn_rel_bias.weight:256x32",
        "blk.{i}.loop_gate.weight:256x32",
    ], top=["x.loop_proj.weight:256x32"])),
    "zaya1": ("zaya1", base_kv("zaya1", 2, {"zaya1.ssm.conv_kernel": 2, "zaya1.attention.head_count_kv": 2, "zaya1.expert_used_count": 1, "zaya1.expert_count": 2}), model(2, per_layer=[
        "blk.{i}.ffn_router_proj.weight:256x32", "blk.{i}.cca_conv_grp.weight:256x32",
    ])),
    "hy_v4_flash": ("hy_v4_flash", base_kv("hy_v4_flash", 2, {"hy_v4_flash.attention.indexer.types": [0, 1], "hy_v4_flash.attention.indexer.kpool": 2, "hy_v4_flash.attention.indexer.top_k": 4, "hy_v4_flash.attention.indexer.key_length": 128, "hy_v4_flash.attention.head_count_kv": 1, "hy_v4_flash.attention.sliding_window_pattern": [True, False]}), model(2, per_layer=[
        "blk.{i}.engram_kv_b.weight:256x32", "blk.{i}.engram_hc_scale.weight:256x32",
        "blk.{i}.indexer_compressor_ape.weight:256x32", "blk.{i}.engram_gate.weight:256x32",
    ])),
    "metis16": ("metis16", base_kv("metis16", 2), model(2, per_layer=[
        "blk.{i}.stream_embd.weight:256x32", "blk.{i}.attn_pass_lora.weight:256x32",
        "blk.{i}.ffn_exp_embd.weight:256x32", "blk.{i}.hc_post.weight:256x32",
    ], top=["depth_mem_k.weight:256x32", "cont_proj.weight:256x32"])),
    "kimi_k31": ("kimi-k31", base_kv("kimi-k31", 2, {"kimi-k31.attention.q_lora_rank": 1}), model(2, per_layer=[
        "blk.{i}.indexer.attn_q_b.weight:256x32", "blk.{i}.indexer.attn_k.weight:256x32",
        "blk.{i}.indexer.proj.weight:256x32",
    ])),
    "xing4_0": ("xing4_0", base_kv("xing4_0", 2, {"xing4_0.hyper_connection.count": 4}), model(2, per_layer=[
        "blk.{i}.hc_attn_fn.weight:256x32",
    ])),
    "glm_loop": ("glm-loop", base_kv("glm-loop", 4, {
        "glm-loop.loop.start": 1, "glm-loop.loop.end": 3, "glm-loop.loop.count": 2,
        "glm-loop.attention.sliding_window": 128,
    }), model(4, top=["loop_gate_0.weight:256x32", "loop_gate_1.weight:256x32"])),
    "quark": ("quark", base_kv("quark", 4, {"quark.attention.sliding_window": 128}), model(4, per_layer=[
        "blk.{i}.attn_value_res_z.weight:256x32",
        "blk.{i}.shortconv.in_proj.weight:256x32",
    ])),
    "plamo2": ("plamo2", base_kv("plamo2", 2), model(2, per_layer=[
        "blk.{i}.ssm_in.weight:256x32",
        "blk.{i}.ssm_out.weight:256x32",
    ])),
    "vllm_decision2": ("vllm-decision2", base_kv("vllm-decision2", 4, {"vllm-decision2.expert_count": 4, "vllm-decision2.expert_used_count": 2}),
                       model(4, top=[
                           "decision.proj.weight:256x32",
                           "dec.blk.0.ffn_down.weight:512x32", "dec.blk.1.ffn_down.weight:512x32",
                       ])),
    "falcon": ("falcon", base_kv("falcon", 16), model(16)),
    # `n_ffn_down` is `hparams.n_layer_all`, which three architectures
    # widen past `block_count` in `load_arch_hparams`.
    "graniteswitch": ("graniteswitch", base_kv("graniteswitch", 15, {
        "graniteswitch.adapters.count": 1, "graniteswitch.adapters.lora_rank": 1,
        "graniteswitch.adapters.token_ids_activate": [3], "graniteswitch.adapters.token_ids_substitute": [4],
    }), thin(15)),
    "nanbeige": ("nanbeige", base_kv("nanbeige", 8, {"nanbeige.num_loops": 2}), thin(8)),
    "inkling2_loop": ("inkling2_loop", base_kv("inkling2_loop", 8, {
        "inkling2_loop.shortconv.l_cache": 4, "inkling2_loop.vocab_size": 64,
        "inkling2_loop.vocab_size_unpadded": 64, "inkling2_loop.expert_count": 2,
        "inkling2_loop.expert_used_count": 1, "inkling2_loop.attn_res.block_size": 2,
        "inkling2_loop.attention.sliding_window_pattern": [True, False] * 4,
        "inkling2_loop.loop.start": 2, "inkling2_loop.loop.end": 6, "inkling2_loop.loop.count": 3,
    }), thin(8)),
    # `LLM_TYPE_70B`, which bumps a Q4_K `attn_v` to Q5_K.
    "llama_70b": ("llama", base_kv("llama", 80), thin(80)),
    "llama_65b": ("llama", base_kv("llama", 80, {"llama.attention.head_count_kv": 4}), thin(80)),
    "llama_8x80": ("llama", base_kv("llama", 80, {"llama.expert_count": 8, "llama.expert_used_count": 2}),
                   thin(80, moe=True)),
    "apertus_70b": ("apertus", base_kv("apertus", 80), thin(80)),
    "jais2_70b": ("jais2", base_kv("jais2", 68), thin(68)),
    # `layer_info` on a MoE file: a `blk.N` past `n_layer` throws.
    "moe_bad_layer": ("llama", base_kv("llama", 2, {"llama.expert_count": 4, "llama.expert_used_count": 2}),
                      model(2, top=["blk.5.ffn_down.weight:512x32"])),
    # `attention.shared_kv_layers`: the last two layers' attn_k / attn_v go to Q4_0.
    "shared_kv": ("llama", base_kv("llama", 4, {"llama.attention.shared_kv_layers": 2}), model(4)),
    # The architectures that write the key (#768): Gemma 3n with its
    # per-layer and AltUp tensors, and Gemma 4 with tied embeddings.
    "gemma3n": ("gemma3n", base_kv("gemma3n", 4, {"gemma3n.attention.shared_kv_layers": 2}), model(4, per_layer=[
        "blk.{i}.inp_gate.weight:256x32", "blk.{i}.proj.weight:256x32",
        "blk.{i}.altup_router.weight:256x32", "blk.{i}.laurel_l.weight:256x32",
        "blk.{i}.laurel_r.weight:256x32",
    ], top=["per_layer_token_embd.weight:256x64", "per_layer_model_proj.weight:256x32",
            "altup_proj.weight:256x256x3", "altup_unembd_proj.weight:256x256x3"])),
    "gemma4": ("gemma4", base_kv("gemma4", 4, {
        "gemma4.attention.shared_kv_layers": 2,
        "gemma4.attention.sliding_window_pattern": [True, False, True, False],
    }), model(4, per_layer=["blk.{i}.inp_gate.weight:256x32", "blk.{i}.proj.weight:256x32"],
              top=["per_layer_token_embd.weight:256x64", "per_layer_model_proj.weight:256x32"],
              output=False)),
}


def write(path, arch, kv, tensors):
    w = GGUFWriter(path, arch)
    for k, v in kv.items():
        if isinstance(v, bool):
            w.add_bool(k, v)
        elif isinstance(v, int):
            w.add_uint32(k, v)
        elif isinstance(v, float):
            w.add_float32(k, v)
        elif isinstance(v, list):
            w.add_array(k, v)
        else:
            w.add_string(k, v)
    rng = np.random.default_rng(750)
    for spec in tensors:
        name, shape = spec.rsplit(":", 1)
        dims = [int(d) for d in shape.split("x")]
        data = rng.standard_normal(list(reversed(dims))).astype(np.float32)
        w.add_tensor(name, data)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


LINE = re.compile(r"^\[\s*\d+/\s*\d+\]\s+(\S+)\s+- \[([^\]]*)\], type =\s*(\S+), size = .*?(?:\((\S+)\))?$")


def dry_run(quantize, path, mix):
    p = subprocess.run([quantize, "--dry-run", path, mix], capture_output=True, text=True)
    out = p.stdout + p.stderr
    rows = {}
    for line in out.splitlines():
        m = LINE.match(line.strip())
        if m:
            dims = [int(d) for d in m.group(2).split(",")]
            while len(dims) > 1 and dims[-1] == 1:
                dims.pop()
            rows[m.group(1)] = ("x".join(map(str, dims)), m.group(3), m.group(4))
    if not rows:
        err = [l for l in out.splitlines() if "error" in l.lower() or "failed" in l.lower() or "exception" in l.lower()]
        raise RuntimeError("\n".join(err[-5:]) or out[-2000:])
    return rows


FLOATY = ("eps", "scale", "factor", "clip", "base", "logit", "softcap", "alpha", "beta", "magnitude", "limit")


def fill_header(quantize, path, arch, kv, tensors):
    """Adds each key the loader asks for, as 1 (1.0 for a float, an array of
    1s for an array), until `llama-quantize --dry-run` gets past the header.
    The keys a case sets itself are the values the architecture validates;
    the rest are read and never looked at by the quantizer."""
    kv = dict(kv)
    n_layer = next(v for k, v in kv.items() if k.endswith(".block_count"))
    for _ in range(80):
        write(path, arch, kv, tensors)
        p = subprocess.run([quantize, "--dry-run", path, "Q8_0"], capture_output=True, text=True)
        out = p.stdout + p.stderr
        m = re.search(r"array key not found in model: (\S+)", out)
        if m:
            kv[m.group(1)] = [1] * n_layer
            continue
        m = re.search(r"key not found in model: (\S+)", out)
        if m:
            k = m.group(1)
            kv[k] = 1.0 if any(f in k for f in FLOATY) else 1
            continue
        m = re.search(r"key (\S+) has wrong type \S+ but expected type (\S+)", out)
        if m:
            k, want = m.group(1), m.group(2).lower()
            kv[k] = 1.0 if want.startswith("f") else (True if "bool" in want else 1)
            continue
        return kv
    raise RuntimeError("header did not converge")


def spell(t):
    return {"q4_K": "Q4K", "q5_K": "Q5K", "q6_K": "Q6K", "q8_0": "Q8_0", "q4_0": "Q4_0", "f16": "F16"}.get(t, t)


def main():
    quantize, work, out = sys.argv[1], sys.argv[2], sys.argv[3]
    only = sys.argv[4:]
    os.makedirs(work, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    for case, (arch, kv, tensors) in CASES.items():
        if only and case not in only:
            continue
        path = os.path.join(work, f"{case}.gguf")
        kv = fill_header(quantize, path, arch, kv, tensors)
        write(path, arch, kv, tensors)
        lines = [f"# arch {arch}"]
        for k in sorted(kv):
            v = kv[k]
            if isinstance(v, list):
                lines.append(f"# {k} array")
            elif isinstance(v, int) and not isinstance(v, bool):
                lines.append(f"# {k} {v}")
        try:
            cols = [dry_run(quantize, path, m) for m in MIXES]
        except RuntimeError as e:
            msg = next((l.split("failed to quantize: ", 1)[1] for l in str(e).splitlines()
                        if "failed to quantize: " in l), str(e).splitlines()[0])
            lines.append(f"# refused {msg}")
            cols = None
        if cols:
            names = list(cols[0].keys())
            width = max(len(n) for n in names)
            for n in names:
                shape = cols[0][n][0]
                conv = [c[n][2] for c in cols]
                if all(t is None for t in conv):
                    ty = ["-"] * len(MIXES)
                else:
                    ty = [spell(t) if t else c[n][1].upper() for t, c in zip(conv, cols)]
                lines.append((f"{n:<{width}} {shape:<8} " + " ".join(f"{t:<4}" for t in ty)).rstrip())
        with open(os.path.join(out, f"{case}.golden"), "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"{case}: {'refused' if cols is None else len(lines)}")


if __name__ == "__main__":
    main()
