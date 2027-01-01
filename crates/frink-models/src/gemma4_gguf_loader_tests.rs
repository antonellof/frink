use super::*;
use crate::engine::Engine;
use crate::gemma4_engine::Gemma4Hparams;
use byteorder::{LittleEndian, WriteBytesExt};
use frink_gguf::GgufFile;
use std::io::Write;

struct FixtureTensor {
    name: String,
    shape: Vec<u64>,
    bytes: Vec<u8>,
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 4);
    for x in v {
        b.write_f32::<LittleEndian>(*x).unwrap();
    }
    b
}

fn f32_tensor(name: &str, shape: Vec<u64>, values: Vec<f32>) -> FixtureTensor {
    FixtureTensor {
        name: name.into(),
        shape,
        bytes: f32_bytes(&values),
    }
}

fn build_gguf(
    arch: &str,
    kv: &[(&str, u64)],
    fkv: &[(&str, f32)],
    bool_arr: Option<(&str, &[bool])>,
    tensors: &[FixtureTensor],
) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.write_u32::<LittleEndian>(frink_gguf::GGUF_MAGIC)
        .unwrap();
    buf.write_u32::<LittleEndian>(3).unwrap();
    buf.write_u64::<LittleEndian>(tensors.len() as u64).unwrap();
    let kv_count = 1 + kv.len() + fkv.len() + usize::from(bool_arr.is_some());
    buf.write_u64::<LittleEndian>(kv_count as u64).unwrap();
    let write_string = |buf: &mut Vec<u8>, s: &str| {
        buf.write_u64::<LittleEndian>(s.len() as u64).unwrap();
        buf.write_all(s.as_bytes()).unwrap();
    };
    write_string(&mut buf, "general.architecture");
    buf.write_u32::<LittleEndian>(8).unwrap();
    write_string(&mut buf, arch);
    for &(k, v) in kv {
        write_string(&mut buf, k);
        buf.write_u32::<LittleEndian>(10).unwrap();
        buf.write_u64::<LittleEndian>(v).unwrap();
    }
    for &(k, v) in fkv {
        write_string(&mut buf, k);
        buf.write_u32::<LittleEndian>(6).unwrap();
        buf.write_f32::<LittleEndian>(v).unwrap();
    }
    if let Some((k, arr)) = bool_arr {
        write_string(&mut buf, k);
        buf.write_u32::<LittleEndian>(9).unwrap(); // ARRAY
        buf.write_u32::<LittleEndian>(7).unwrap(); // BOOL
        buf.write_u64::<LittleEndian>(arr.len() as u64).unwrap();
        for &b in arr {
            buf.write_u8(u8::from(b)).unwrap();
        }
    }
    let mut offset = 0u64;
    let mut offsets = Vec::with_capacity(tensors.len());
    for t in tensors {
        write_string(&mut buf, &t.name);
        buf.write_u32::<LittleEndian>(t.shape.len() as u32).unwrap();
        for &d in t.shape.iter().rev() {
            buf.write_u64::<LittleEndian>(d).unwrap();
        }
        buf.write_u32::<LittleEndian>(0).unwrap();
        offsets.push(offset);
        buf.write_u64::<LittleEndian>(offset).unwrap();
        offset += (t.bytes.len().div_ceil(32) * 32) as u64;
    }
    while buf.len() % 32 != 0 {
        buf.push(0);
    }
    let data_start = buf.len();
    for (t, &off) in tensors.iter().zip(offsets.iter()) {
        while buf.len() < data_start + off as usize {
            buf.push(0);
        }
        buf.extend_from_slice(&t.bytes);
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
    }
    buf
}

const HP_SWA: [bool; 5] = [true, true, false, true, false];

/// `read_gemma4_hparams` on a tiny file with a 16-wide full head and
/// an 8-wide sliding one, plus `rope` keys (`dimension_count` and
/// its `_swa` twin, by suffix).
fn hparams_with_rope(rope: &[(&str, u64)]) -> Result<Gemma4Hparams, LoadError> {
    hparams_without(&[], rope)
}

/// [`hparams_with_rope`] of a file that leaves out the keys of `absent`.
fn hparams_without(absent: &[&str], rope: &[(&str, u64)]) -> Result<Gemma4Hparams, LoadError> {
    let n_layer = HP_SWA.len();
    let h = 32usize;
    let tensors = vec![
        f32_tensor("token_embd.weight", vec![4u64, h as u64], vec![0.01; 4 * h]),
        f32_tensor("output_norm.weight", vec![h as u64], vec![1.0; h]),
    ];
    // Minimal tensors — only testing hparam parse via read_gemma4_hparams
    // through a tiny file that still opens.
    let keys: Vec<String> = rope
        .iter()
        .map(|(k, _)| format!("gemma4.rope.{k}"))
        .collect();
    let mut kv = vec![
        ("gemma4.block_count", n_layer as u64),
        ("gemma4.embedding_length", h as u64),
        ("gemma4.feed_forward_length", 64u64),
        ("gemma4.attention.head_count", 4u64),
        ("gemma4.attention.head_count_kv", 1u64),
        ("gemma4.attention.key_length", 16u64),
        ("gemma4.attention.key_length_swa", 8u64),
        ("gemma4.attention.sliding_window", 4u64),
        ("gemma4.attention.shared_kv_layers", 2u64),
        ("gemma4.embedding_length_per_layer_input", 4u64),
    ];
    kv.extend(keys.iter().zip(rope).map(|(k, &(_, v))| (k.as_str(), v)));
    let mut fkv = vec![
        ("gemma4.attention.layer_norm_rms_epsilon", 1e-6f32),
        ("gemma4.rope.freq_base", 1e6f32),
        ("gemma4.rope.freq_base_swa", 1e4f32),
        ("gemma4.final_logit_softcapping", 30.0f32),
    ];
    kv.retain(|(k, _)| !absent.contains(k));
    fkv.retain(|(k, _)| !absent.contains(k));
    let bytes = build_gguf(
        "gemma4",
        &kv,
        &fkv,
        Some(("gemma4.attention.sliding_window_pattern", &HP_SWA)),
        &tensors,
    );
    let tag: String = rope.iter().map(|(k, v)| format!("_{k}{v}")).collect();
    let tag = format!("{tag}_{}", absent.len());
    let path =
        std::env::temp_dir().join(format!("frink_gemma4_hp_{}{tag}.gguf", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let file = GgufFile::open(&path).unwrap();
    let hp = read_gemma4_hparams(&file);
    let _ = std::fs::remove_file(&path);
    hp
}

#[test]
fn parse_hparams_routing_from_synthetic_gguf() {
    let hp =
        hparams_with_rope(&[("dimension_count", 16), ("dimension_count_swa", 8)]).expect("hparams");
    assert_eq!(hp.n_layer, 5);
    assert_eq!(hp.n_layer_kv_from_start, 3);
    assert_eq!(hp.head_dim_full, 16);
    assert_eq!(hp.head_dim_swa, 8);
    assert_eq!((hp.rot_dim(4), hp.rot_dim(0)), (16, 8), "whole heads");
    assert_eq!(hp.is_swa, HP_SWA.to_vec());
    assert!(hp.has_kv(2));
    assert!(!hp.has_kv(3));
    assert_eq!(hp.kv_reuse_layer(3), 1); // SWA → 3-2? n_kv=3, swa → 3-2=1
    assert_eq!(hp.kv_reuse_layer(4), 2); // full → 3-1=2
    let _ = Gemma4Hparams { ..hp };
}

/// Two keys llama.cpp's common loader has a default for
/// (`llama-model.cpp:1734-1736,1746-1747`): as many K/V heads as heads, and
/// a RoPE base of 10000.
#[test]
fn an_absent_key_reads_llama_cpps_default() {
    let absent = ["gemma4.rope.freq_base", "gemma4.attention.head_count_kv"];
    let whole = [("dimension_count", 16), ("dimension_count_swa", 8)];
    let hp = hparams_without(&absent, &whole).expect("hparams");
    assert_eq!((hp.rope_theta, hp.kv_heads(4)), (10_000.0, 4));
}

/// #635: the RoPE widths as llama.cpp's `load_hparams` reads them.
/// `dimension_count` defaults to the full head and `_swa` to
/// `dimension_count`, NOT to the sliding head; a partial width is
/// honoured per layer kind.
#[test]
fn rope_widths_follow_llama_defaults() {
    let hp = hparams_with_rope(&[("dimension_count", 4)]).expect("partial");
    assert_eq!(
        (hp.rot_dim(4), hp.rot_dim(0)),
        (4, 4),
        "_swa defaults to n_rot_full"
    );
    let hp = hparams_with_rope(&[("dimension_count", 8), ("dimension_count_swa", 4)])
        .expect("two partial widths");
    assert_eq!((hp.rot_dim(4), hp.rot_dim(0)), (8, 4));
}

/// A width ggml aborts on (`n_dims <= ne0`, even), or zero, is
/// refused at load, naming the key that set it. With no RoPE keys at
/// all the sliding width defaults to the 16-wide full head, wider
/// than the 8-wide sliding one: llama.cpp aborts in
/// `ggml_compute_forward_rope_flt` on that file, and frink refuses it.
#[test]
fn a_rope_width_ggml_cannot_take_is_refused_by_key() {
    let refused = |rope: &[(&str, u64)], key: &str, val: u64| match hparams_with_rope(rope) {
        Err(LoadError::ImplausibleHparam(k, v, _)) => {
            assert_eq!((k.as_str(), v), (key, val), "{rope:?}")
        }
        other => panic!("{rope:?}: expected a refusal, got {other:?}"),
    };
    refused(&[], "gemma4.rope.dimension_count", 16);
    refused(
        &[("dimension_count", 32), ("dimension_count_swa", 8)],
        "gemma4.rope.dimension_count",
        32,
    );
    refused(
        &[("dimension_count", 16), ("dimension_count_swa", 10)],
        "gemma4.rope.dimension_count_swa",
        10,
    );
    refused(
        &[("dimension_count", 6), ("dimension_count_swa", 5)],
        "gemma4.rope.dimension_count_swa",
        5,
    );
    refused(&[("dimension_count", 0)], "gemma4.rope.dimension_count", 0);
}

/// The tiny dense Gemma-4 below, written to a temp file named by `tag`:
/// two layers sliding as `swa`, with `rope_freqs.weight` (`{hd_full/2}`)
/// when `rope_freqs`. Returns the path and the vocabulary size.
fn tiny_gemma4(tag: &str, swa: [bool; 2], rope_freqs: bool) -> (std::path::PathBuf, usize) {
    let n_layer = 2usize;
    let h = 16usize;
    let n_heads = 2usize;
    let n_kv = 1usize;
    let hd_swa = 8usize;
    let hd_full = 8usize; // same dim so shared-KV reuse is safe in tiny fixture
    let ffn = 32usize;
    let n_pl = 4usize;
    let vocab = 4usize;

    let mut tensors = vec![
        f32_tensor(
            "token_embd.weight",
            vec![vocab as u64, h as u64],
            vec![0.01; vocab * h],
        ),
        f32_tensor("output_norm.weight", vec![h as u64], vec![1.0; h]),
        f32_tensor(
            "per_layer_token_embd.weight",
            vec![vocab as u64, (n_pl * n_layer) as u64],
            vec![0.01; vocab * n_pl * n_layer],
        ),
        f32_tensor(
            "per_layer_model_proj.weight",
            vec![(n_pl * n_layer) as u64, h as u64],
            vec![0.01; n_pl * n_layer * h],
        ),
        f32_tensor(
            "per_layer_proj_norm.weight",
            vec![n_pl as u64],
            vec![1.0; n_pl],
        ),
    ];
    if rope_freqs {
        tensors.push(f32_tensor(
            "rope_freqs.weight",
            vec![(hd_full / 2) as u64],
            vec![1.0; hd_full / 2],
        ));
    }
    for (il, &is_swa) in swa.iter().enumerate().take(n_layer) {
        let hd = if is_swa { hd_swa } else { hd_full };
        tensors.push(f32_tensor(
            &format!("blk.{il}.attn_norm.weight"),
            vec![h as u64],
            vec![1.0; h],
        ));
        tensors.push(f32_tensor(
            &format!("blk.{il}.attn_q.weight"),
            vec![(n_heads * hd) as u64, h as u64],
            vec![0.01; n_heads * hd * h],
        ));
        tensors.push(f32_tensor(
            &format!("blk.{il}.attn_k.weight"),
            vec![(n_kv * hd) as u64, h as u64],
            vec![0.01; n_kv * hd * h],
        ));
        tensors.push(f32_tensor(
            &format!("blk.{il}.attn_v.weight"),
            vec![(n_kv * hd) as u64, h as u64],
            vec![0.01; n_kv * hd * h],
        ));
        tensors.push(f32_tensor(
            &format!("blk.{il}.attn_output.weight"),
            vec![h as u64, (n_heads * hd) as u64],
            vec![0.01; h * n_heads * hd],
        ));
        tensors.push(f32_tensor(
            &format!("blk.{il}.attn_q_norm.weight"),
            vec![hd as u64],
            vec![1.0; hd],
        ));
        tensors.push(f32_tensor(
            &format!("blk.{il}.attn_k_norm.weight"),
            vec![hd as u64],
            vec![1.0; hd],
        ));
        tensors.push(f32_tensor(
            &format!("blk.{il}.post_attention_norm.weight"),
            vec![h as u64],
            vec![1.0; h],
        ));
        tensors.push(f32_tensor(
            &format!("blk.{il}.ffn_norm.weight"),
            vec![h as u64],
            vec![1.0; h],
        ));
        tensors.push(f32_tensor(
            &format!("blk.{il}.ffn_gate.weight"),
            vec![ffn as u64, h as u64],
            vec![0.01; ffn * h],
        ));
        tensors.push(f32_tensor(
            &format!("blk.{il}.ffn_up.weight"),
            vec![ffn as u64, h as u64],
            vec![0.01; ffn * h],
        ));
        tensors.push(f32_tensor(
            &format!("blk.{il}.ffn_down.weight"),
            vec![h as u64, ffn as u64],
            vec![0.01; h * ffn],
        ));
        tensors.push(f32_tensor(
            &format!("blk.{il}.post_ffw_norm.weight"),
            vec![h as u64],
            vec![1.0; h],
        ));
        tensors.push(f32_tensor(
            &format!("blk.{il}.inp_gate.weight"),
            vec![n_pl as u64, h as u64],
            vec![0.01; n_pl * h],
        ));
        tensors.push(f32_tensor(
            &format!("blk.{il}.proj.weight"),
            vec![h as u64, n_pl as u64],
            vec![0.01; h * n_pl],
        ));
        tensors.push(f32_tensor(
            &format!("blk.{il}.post_norm.weight"),
            vec![h as u64],
            vec![1.0; h],
        ));
        tensors.push(f32_tensor(
            &format!("blk.{il}.layer_output_scale.weight"),
            vec![1u64],
            vec![1.0],
        ));
    }
    let kv = [
        ("gemma4.block_count", n_layer as u64),
        ("gemma4.embedding_length", h as u64),
        ("gemma4.feed_forward_length", ffn as u64),
        ("gemma4.attention.head_count", n_heads as u64),
        ("gemma4.attention.head_count_kv", n_kv as u64),
        ("gemma4.attention.key_length", hd_full as u64),
        ("gemma4.attention.key_length_swa", hd_swa as u64),
        ("gemma4.attention.sliding_window", 4u64),
        ("gemma4.attention.shared_kv_layers", 0u64),
        ("gemma4.embedding_length_per_layer_input", n_pl as u64),
    ];
    let fkv = [
        ("gemma4.attention.layer_norm_rms_epsilon", 1e-5f32),
        ("gemma4.rope.freq_base", 10000.0f32),
        ("gemma4.rope.freq_base_swa", 10000.0f32),
        ("gemma4.final_logit_softcapping", 30.0f32),
    ];
    let bytes = build_gguf(
        "gemma4",
        &kv,
        &fkv,
        Some(("gemma4.attention.sliding_window_pattern", &swa)),
        &tensors,
    );
    let path = std::env::temp_dir().join(format!("frink_gemma4_{tag}_{}.gguf", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    (path, vocab)
}

#[test]
fn load_tiny_gemma4_and_forward() {
    let (path, vocab) = tiny_gemma4("fwd", [true, false], true);
    let file = GgufFile::open(&path).unwrap();
    let engine = load_gemma4_engine(&file).expect("load");
    assert_eq!(engine.hp.n_layer, 2);
    assert_eq!(engine.vocab_size(), vocab);
    let mut state = engine.new_state();
    let logits = engine.forward_token(0, 0, &mut state);
    assert_eq!(logits.len(), vocab);
    assert!(logits.iter().all(|x| x.is_finite()));
    // The host caches store what `kv_dtype` says: llama.cpp's f16
    // from the loader, and whatever a run's `--ctk` sets over it
    // (#634: they were f32 whatever `--ctk` said).
    use frink_core::kv_store::KvDtype;
    let dtypes = |s: &crate::gemma4_engine::Gemma4DecodeState| -> Vec<KvDtype> {
        s.kv.iter().flatten().map(|c| c.types().k).collect()
    };
    assert_eq!(engine.kv_dtype, KvDtype::F16);
    assert_eq!(dtypes(&state), vec![KvDtype::F16; 2]);
    let mut engine = engine;
    engine.kv_dtype = KvDtype::F32;
    assert_eq!(dtypes(&engine.new_state()), vec![KvDtype::F32; 2]);
    let _ = std::fs::remove_file(&path);
}
/// #729: `gemma4.cpp:73,101-104` create `rope_freqs.weight` with flag
/// `0` on the first full-attention layer, so libllama refuses a file
/// with one and no `rope_freqs.weight` (`check_tensor_dims: tensor
/// 'rope_freqs.weight' not found`); frink loaded it and rotated that
/// layer by no factors. A file whose layers all slide never creates
/// it, and loads without it.
///
/// Sabotage to confirm: pass `None` for `first_full` in
/// `load_gemma4_engine` and the first file loads.
#[test]
fn a_full_attention_layer_without_rope_freqs_is_refused_by_name() {
    let (path, _) = tiny_gemma4("norope", [true, false], false);
    let file = GgufFile::open(&path).unwrap();
    let err = match load_gemma4_engine(&file) {
        Err(e) => e,
        Ok(_) => panic!("a Gemma-4 file without the REQUIRED rope_freqs.weight loaded"),
    };
    let _ = std::fs::remove_file(&path);
    let msg = err.to_string();
    assert!(
        matches!(err, LoadError::UnsupportedFeature(ref a, _) if a == "gemma4"),
        "{msg}"
    );
    assert!(msg.contains("rope_freqs.weight is absent"), "{msg}");
    assert!(msg.contains("gemma4.cpp:73,101-104"), "{msg}");
    assert!(msg.contains("layer 1"), "{msg}");

    let (path, _) = tiny_gemma4("allswa", [true, true], false);
    let file = GgufFile::open(&path).unwrap();
    let loaded = load_gemma4_engine(&file);
    let _ = std::fs::remove_file(&path);
    assert!(
        loaded.is_ok(),
        "no full layer, no rope_freqs: {:?}",
        loaded.err()
    );
}

/// Each Gemma-4 graph cites its own file for the `rope_freqs.weight`
/// refusal, so a new one cannot borrow another's.
#[test]
fn each_gemma4_graph_cites_its_own_rope_freqs_lines() {
    for arch in [
        "gemma4",
        crate::models::gemma4_assistant::GEMMA4_ASSISTANT_ARCH,
    ] {
        let lines = rope_freqs_lines(arch);
        assert!(
            lines.starts_with(&format!("{arch}.cpp:")),
            "{arch}: {lines}"
        );
    }
}

/// The checked-in fixture `gemma4_norope_freqs_tiny` (registered
/// `both-fail` in `tools/oracle/fixtures.tsv`: libllama at the pin
/// refuses it too) is refused by name.
#[test]
fn the_norope_freqs_fixture_is_refused_by_name() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gemma4_norope_freqs_tiny.gguf");
    let file = GgufFile::open(&path).unwrap();
    let msg = match load_gemma4_engine(&file) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("gemma4_norope_freqs_tiny loaded"),
    };
    assert!(msg.contains("rope_freqs.weight is absent"), "{msg}");
    assert!(msg.contains("layer 2"), "{msg}");
}

/// A MoE Gemma-4 checkpoint is refused by NAME, not by a missing
/// dense tensor.
///
/// The reported symptom was a bare
/// `TensorNotFound(blk.0.ffn_gate.weight)`, which reads like a
/// corrupt file. A MoE layer simply has no `ffn_gate.weight`: its
/// feed-forward is `ffn_gate_exps` and friends. The error now says
/// what the file is, how many experts it has, and what frink still
/// needs -- and crucially it REFUSES rather than falling back to the
/// dense path, because dropping Gemma-4's per-expert scale and
/// collapsing its three feed-forward norms changes no shape at all
/// and yields fluent, wrong output.
#[test]
fn a_moe_gemma4_checkpoint_is_refused_by_name_not_by_a_missing_dense_tensor() {
    let (h, n_experts, ffn, vocab) = (16usize, 4usize, 32usize, 4usize);
    let swa = [false];
    let mut tensors = vec![
        f32_tensor(
            "token_embd.weight",
            vec![vocab as u64, h as u64],
            vec![0.01; vocab * h],
        ),
        f32_tensor("output_norm.weight", vec![h as u64], vec![1.0; h]),
    ];
    // Only the attention side plus the MoE feed-forward: exactly the
    // tensor set that made the dense loader report a missing gate.
    for name in [
        "attn_norm.weight",
        "post_attention_norm.weight",
        "ffn_norm.weight",
        "post_ffw_norm.weight",
    ] {
        tensors.push(f32_tensor(
            &format!("blk.0.{name}"),
            vec![h as u64],
            vec![1.0; h],
        ));
    }
    // A real MoE checkpoint carries its attention side unchanged;
    // included so the refusal is proven to be about the FEED-FORWARD
    // rather than about a fixture that is merely incomplete.
    let (n_heads, n_kv, hd) = (2usize, 1usize, 8usize);
    for (name, rows, cols) in [
        ("attn_q", n_heads * hd, h),
        ("attn_k", n_kv * hd, h),
        ("attn_v", n_kv * hd, h),
        ("attn_output", h, n_heads * hd),
    ] {
        tensors.push(f32_tensor(
            &format!("blk.0.{name}.weight"),
            vec![rows as u64, cols as u64],
            vec![0.01; rows * cols],
        ));
    }
    for name in ["attn_q_norm", "attn_k_norm"] {
        tensors.push(f32_tensor(
            &format!("blk.0.{name}.weight"),
            vec![hd as u64],
            vec![1.0; hd],
        ));
    }
    // Its one layer is full attention, which creates `rope_freqs`
    // REQUIRED (#729).
    tensors.push(f32_tensor(
        "rope_freqs.weight",
        vec![(hd / 2) as u64],
        vec![1.0; hd / 2],
    ));
    tensors.push(f32_tensor(
        "blk.0.ffn_gate_inp.weight",
        vec![n_experts as u64, h as u64],
        vec![0.01; n_experts * h],
    ));
    for name in ["ffn_gate_exps", "ffn_up_exps"] {
        tensors.push(f32_tensor(
            &format!("blk.0.{name}.weight"),
            vec![n_experts as u64, ffn as u64, h as u64],
            vec![0.01; n_experts * ffn * h],
        ));
    }

    let kv = [
        ("gemma4.block_count", 1u64),
        ("gemma4.embedding_length", h as u64),
        ("gemma4.feed_forward_length", ffn as u64),
        ("gemma4.attention.head_count", 2u64),
        ("gemma4.attention.head_count_kv", 1u64),
        ("gemma4.attention.key_length", 8u64),
        ("gemma4.attention.key_length_swa", 8u64),
        ("gemma4.attention.sliding_window", 4u64),
        ("gemma4.attention.shared_kv_layers", 0u64),
        ("gemma4.embedding_length_per_layer_input", 0u64),
        ("gemma4.expert_count", n_experts as u64),
        ("gemma4.expert_used_count", 2u64),
    ];
    let fkv = [
        ("gemma4.attention.layer_norm_rms_epsilon", 1e-5f32),
        ("gemma4.rope.freq_base", 10000.0f32),
        ("gemma4.rope.freq_base_swa", 10000.0f32),
    ];
    let bytes = build_gguf(
        "gemma4",
        &kv,
        &fkv,
        Some(("gemma4.attention.sliding_window_pattern", &swa)),
        &tensors,
    );
    let path = std::env::temp_dir().join(format!("frink_gemma4_moe_{}.gguf", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let file = GgufFile::open(&path).unwrap();

    let err = match load_gemma4_engine(&file) {
        Err(e) => e,
        Ok(_) => panic!("a MoE Gemma-4 must not load as dense"),
    };
    let msg = err.to_string();
    assert!(
        matches!(err, LoadError::UnsupportedFeature(ref a, _) if a == "gemma4"),
        "wrong error kind: {msg}"
    );
    assert!(msg.contains("MoE Gemma-4"), "{msg}");
    assert!(msg.contains("4 experts"), "the count it found: {msg}");
    assert!(msg.contains("2 active"), "the top-k it found: {msg}");
    assert!(
        msg.contains("route_gemma4_moe"),
        "point at the routing that IS implemented: {msg}"
    );
    assert!(
        !msg.contains("ffn_gate.weight'"),
        "must not report the dense tensor a MoE layer never has: {msg}"
    );
    let _ = std::fs::remove_file(&path);
}

/// And the detection must not fire on a dense checkpoint, which has
/// neither the metadata nor the expert tensors.
#[test]
fn a_dense_gemma4_checkpoint_is_untouched_by_the_moe_check() {
    // `load_tiny_gemma4_and_forward` is the positive case in full;
    // this pins the predicate itself, so a future edit that made the
    // check fire on `expert_count == 0` would fail here rather than
    // by breaking every dense load.
    let (h, ffn) = (16usize, 32usize);
    let tensors = vec![f32_tensor(
        "token_embd.weight",
        vec![4u64, h as u64],
        vec![0.01; 4 * h],
    )];
    let kv = [
        ("gemma4.block_count", 1u64),
        ("gemma4.embedding_length", h as u64),
        ("gemma4.feed_forward_length", ffn as u64),
        ("gemma4.attention.head_count", 2u64),
        ("gemma4.attention.head_count_kv", 1u64),
        ("gemma4.attention.key_length", 8u64),
        ("gemma4.attention.key_length_swa", 8u64),
        ("gemma4.attention.sliding_window", 4u64),
        ("gemma4.attention.shared_kv_layers", 0u64),
        ("gemma4.embedding_length_per_layer_input", 0u64),
    ];
    let fkv = [
        ("gemma4.attention.layer_norm_rms_epsilon", 1e-5f32),
        ("gemma4.rope.freq_base", 10000.0f32),
        ("gemma4.rope.freq_base_swa", 10000.0f32),
    ];
    let bytes = build_gguf(
        "gemma4",
        &kv,
        &fkv,
        Some(("gemma4.attention.sliding_window_pattern", &[false])),
        &tensors,
    );
    let path = std::env::temp_dir().join(format!("frink_gemma4_dense_{}.gguf", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let file = GgufFile::open(&path).unwrap();
    let hp = read_gemma4_hparams(&file).expect("hparams");
    assert!(
        refuse_moe_layer(&file, &hp, 0).is_ok(),
        "a dense checkpoint must pass the MoE check untouched"
    );
    let _ = std::fs::remove_file(&path);
}
