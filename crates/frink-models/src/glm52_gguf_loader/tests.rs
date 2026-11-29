use super::*;
use byteorder::{LittleEndian, WriteBytesExt};
use std::io::Write;

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

struct FixtureTensor {
    name: String,
    shape: Vec<u64>,
    bytes: Vec<u8>,
}

fn f32_tensor(name: impl Into<String>, shape: Vec<u64>, values: Vec<f32>) -> FixtureTensor {
    FixtureTensor {
        name: name.into(),
        shape,
        bytes: f32_bytes(&values),
    }
}

/// Builds a real, parseable on-disk GGUF file from a flat list of
/// tensors -- same builder pattern as
/// `kimi_gguf_loader::tests::build_gguf` (duplicated, not shared,
/// matching that module's own precedent), F32-only since none of
/// the hparams under test here are quantized-format-sensitive.
fn build_gguf(arch: &str, tensors: &[FixtureTensor]) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.write_u32::<LittleEndian>(frink_gguf::GGUF_MAGIC)
        .unwrap();
    buf.write_u32::<LittleEndian>(3).unwrap(); // version
    buf.write_u64::<LittleEndian>(tensors.len() as u64).unwrap();
    buf.write_u64::<LittleEndian>(1).unwrap(); // kv_count: just general.architecture

    let write_string = |buf: &mut Vec<u8>, s: &str| {
        buf.write_u64::<LittleEndian>(s.len() as u64).unwrap();
        buf.write_all(s.as_bytes()).unwrap();
    };
    write_string(&mut buf, "general.architecture");
    buf.write_u32::<LittleEndian>(8).unwrap(); // type = string
    write_string(&mut buf, arch);

    let mut offset = 0u64;
    let mut offsets = Vec::with_capacity(tensors.len());
    for t in tensors {
        write_string(&mut buf, &t.name);
        buf.write_u32::<LittleEndian>(t.shape.len() as u32).unwrap();
        for &d in t.shape.iter().rev() {
            buf.write_u64::<LittleEndian>(d).unwrap();
        }
        buf.write_u32::<LittleEndian>(0).unwrap(); // dtype tag: F32
        offsets.push(offset);
        buf.write_u64::<LittleEndian>(offset).unwrap();
        let padded = t.bytes.len().div_ceil(32) * 32;
        offset += padded as u64;
    }

    while buf.len() % 32 != 0 {
        buf.push(0);
    }
    let data_start = buf.len();
    for (t, &off) in tensors.iter().zip(offsets.iter()) {
        let want_len = data_start + off as usize;
        while buf.len() < want_len {
            buf.push(0);
        }
        buf.extend_from_slice(&t.bytes);
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
    }
    buf
}

struct Dims {
    hidden_dim: usize,
    num_heads: usize,
    q_lora_rank: usize,
    kv_lora_rank: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    indexer_n_heads: usize,
    indexer_head_dim: usize,
    dense_ffn_dim: usize,
    moe_ffn_dim: usize,
    n_experts: usize,
    n_shared_experts: usize,
}

fn push_layer_tensors(
    tensors: &mut Vec<FixtureTensor>,
    l: usize,
    is_full: bool,
    is_dense: bool,
    d: &Dims,
) {
    let h = d.hidden_dim;
    let q_head_dim = d.qk_nope_head_dim + d.qk_rope_head_dim;

    tensors.push(f32_tensor(
        format!("blk.{l}.attn_norm.weight"),
        vec![h as u64],
        vec![1.0; h],
    ));
    tensors.push(f32_tensor(
        format!("blk.{l}.ffn_norm.weight"),
        vec![h as u64],
        vec![1.0; h],
    ));
    tensors.push(f32_tensor(
        format!("blk.{l}.attn_q_a_norm.weight"),
        vec![d.q_lora_rank as u64],
        vec![1.0; d.q_lora_rank],
    ));
    tensors.push(f32_tensor(
        format!("blk.{l}.attn_kv_a_norm.weight"),
        vec![d.kv_lora_rank as u64],
        vec![1.0; d.kv_lora_rank],
    ));
    tensors.push(f32_tensor(
        format!("blk.{l}.attn_q_a.weight"),
        vec![d.q_lora_rank as u64, h as u64],
        vec![0.02; d.q_lora_rank * h],
    ));
    tensors.push(f32_tensor(
        format!("blk.{l}.attn_q_b.weight"),
        vec![(d.num_heads * q_head_dim) as u64, d.q_lora_rank as u64],
        vec![0.02; d.num_heads * q_head_dim * d.q_lora_rank],
    ));
    tensors.push(f32_tensor(
        format!("blk.{l}.attn_kv_a_mqa.weight"),
        vec![(d.kv_lora_rank + d.qk_rope_head_dim) as u64, h as u64],
        vec![0.02; (d.kv_lora_rank + d.qk_rope_head_dim) * h],
    ));
    // Real ne = [qk_nope_head_dim, kv_lora_rank, n_head]; this
    // builder reverses its `shape` arg once to produce the written
    // raw ne, so the argument here must be the REVERSE of that.
    tensors.push(f32_tensor(
        format!("blk.{l}.attn_k_b.weight"),
        vec![
            d.num_heads as u64,
            d.kv_lora_rank as u64,
            d.qk_nope_head_dim as u64,
        ],
        vec![0.02; d.num_heads * d.kv_lora_rank * d.qk_nope_head_dim],
    ));
    tensors.push(f32_tensor(
        format!("blk.{l}.attn_v_b.weight"),
        vec![
            d.num_heads as u64,
            d.v_head_dim as u64,
            d.kv_lora_rank as u64,
        ],
        vec![0.02; d.num_heads * d.v_head_dim * d.kv_lora_rank],
    ));
    tensors.push(f32_tensor(
        format!("blk.{l}.attn_output.weight"),
        vec![h as u64, (d.num_heads * d.v_head_dim) as u64],
        vec![0.02; h * d.num_heads * d.v_head_dim],
    ));

    if is_full {
        tensors.push(f32_tensor(
            format!("blk.{l}.indexer.k_norm.weight"),
            vec![d.indexer_head_dim as u64],
            vec![1.0; d.indexer_head_dim],
        ));
        tensors.push(f32_tensor(
            format!("blk.{l}.indexer.k_norm.bias"),
            vec![d.indexer_head_dim as u64],
            vec![0.0; d.indexer_head_dim],
        ));
        tensors.push(f32_tensor(
            format!("blk.{l}.indexer.proj.weight"),
            vec![d.indexer_n_heads as u64, h as u64],
            vec![0.02; d.indexer_n_heads * h],
        ));
        tensors.push(f32_tensor(
            format!("blk.{l}.indexer.attn_k.weight"),
            vec![d.indexer_head_dim as u64, h as u64],
            vec![0.02; d.indexer_head_dim * h],
        ));
        tensors.push(f32_tensor(
            format!("blk.{l}.indexer.attn_q_b.weight"),
            vec![
                (d.indexer_n_heads * d.indexer_head_dim) as u64,
                d.q_lora_rank as u64,
            ],
            vec![0.02; d.indexer_n_heads * d.indexer_head_dim * d.q_lora_rank],
        ));
    }

    if is_dense {
        for name in ["ffn_gate", "ffn_up"] {
            tensors.push(f32_tensor(
                format!("blk.{l}.{name}.weight"),
                vec![d.dense_ffn_dim as u64, h as u64],
                vec![0.02; d.dense_ffn_dim * h],
            ));
        }
        tensors.push(f32_tensor(
            format!("blk.{l}.ffn_down.weight"),
            vec![h as u64, d.dense_ffn_dim as u64],
            vec![0.02; h * d.dense_ffn_dim],
        ));
    } else {
        let ff = d.moe_ffn_dim;
        let n = d.n_experts;
        tensors.push(f32_tensor(
            format!("blk.{l}.ffn_gate_inp.weight"),
            vec![n as u64, h as u64],
            vec![0.02; n * h],
        ));
        tensors.push(f32_tensor(
            format!("blk.{l}.exp_probs_b.bias"),
            vec![n as u64],
            vec![0.0; n],
        ));
        tensors.push(f32_tensor(
            format!("blk.{l}.ffn_gate_exps.weight"),
            vec![n as u64, ff as u64, h as u64],
            vec![0.02; h * ff * n],
        ));
        tensors.push(f32_tensor(
            format!("blk.{l}.ffn_down_exps.weight"),
            vec![n as u64, h as u64, ff as u64],
            vec![0.02; ff * h * n],
        ));
        tensors.push(f32_tensor(
            format!("blk.{l}.ffn_up_exps.weight"),
            vec![n as u64, ff as u64, h as u64],
            vec![0.02; h * ff * n],
        ));
        let shexp_dim = ff * d.n_shared_experts;
        tensors.push(f32_tensor(
            format!("blk.{l}.ffn_gate_shexp.weight"),
            vec![shexp_dim as u64, h as u64],
            vec![0.02; shexp_dim * h],
        ));
        tensors.push(f32_tensor(
            format!("blk.{l}.ffn_down_shexp.weight"),
            vec![h as u64, shexp_dim as u64],
            vec![0.02; h * shexp_dim],
        ));
        tensors.push(f32_tensor(
            format!("blk.{l}.ffn_up_shexp.weight"),
            vec![shexp_dim as u64, h as u64],
            vec![0.02; shexp_dim * h],
        ));
    }
}

fn dims() -> Dims {
    Dims {
        hidden_dim: 8,
        num_heads: 2,
        q_lora_rank: 6,
        kv_lora_rank: 4,
        qk_nope_head_dim: 4,
        qk_rope_head_dim: 4,
        v_head_dim: 3,
        indexer_n_heads: 2,
        indexer_head_dim: 4,
        dense_ffn_dim: 5,
        moe_ffn_dim: 4,
        n_experts: 3,
        n_shared_experts: 1,
    }
}

fn hp_from(d: &Dims) -> Glm52GgufHparams {
    Glm52GgufHparams {
        hidden_dim: d.hidden_dim,
        num_heads: d.num_heads,
        q_lora_rank: d.q_lora_rank,
        kv_lora_rank: d.kv_lora_rank,
        qk_nope_head_dim: d.qk_nope_head_dim,
        qk_rope_head_dim: d.qk_rope_head_dim,
        v_head_dim: d.v_head_dim,
        rope_theta: 8_000_000.0,
        indexer_n_heads: d.indexer_n_heads,
        indexer_head_dim: d.indexer_head_dim,
        indexer_rope_dim: d.qk_rope_head_dim,
        indexer_top_k: 2,
        dense_ffn_dim: d.dense_ffn_dim,
        moe_ffn_dim: d.moe_ffn_dim,
        n_experts: d.n_experts,
        n_shared_experts: d.n_shared_experts,
    }
}

#[test]
fn loads_a_full_indexer_dense_layer_and_a_shared_indexer_moe_layer() {
    let d = dims();
    let mut tensors: Vec<FixtureTensor> = Vec::new();
    push_layer_tensors(&mut tensors, 0, true, true, &d);
    push_layer_tensors(&mut tensors, 1, false, false, &d);

    let bytes = build_gguf("glm-dsa", &tensors);
    let path =
        std::env::temp_dir().join(format!("frink_glm52_gguf_test_{}.gguf", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let file = frink_gguf::GgufFile::open(&path).expect("synthetic GGUF must parse");

    let hp = hp_from(&d);

    let layer0 = load_glm52_attn(&file, &hp, 0, true).expect("full-indexer layer must load");
    assert!(layer0.indexer.is_some());
    assert_eq!(layer0.wk_b.len(), d.num_heads);
    assert_eq!(layer0.wk_b[0].rows(), d.qk_nope_head_dim);
    assert_eq!(layer0.wk_b[0].cols(), d.kv_lora_rank);
    assert_eq!(layer0.wv_b[0].rows(), d.v_head_dim);
    assert_eq!(layer0.wv_b[0].cols(), d.kv_lora_rank);
    let dense0 = load_glm52_dense_ffn(&file, 0).expect("dense FFN must load");
    assert_eq!(dense0.gate_proj.rows(), d.dense_ffn_dim);

    let layer1 = load_glm52_attn(&file, &hp, 1, false).expect("shared-indexer layer must load");
    assert!(
        layer1.indexer.is_none(),
        "a \"shared\" layer must not load its own indexer weights"
    );
    let moe1 = load_glm52_moe_ffn(&file, &hp, 1).expect("MoE FFN must load");
    assert_eq!(moe1.experts.len(), d.n_experts);
    assert_eq!(
        moe1.e_score_correction_bias.map(|b| b.len()),
        Some(d.n_experts)
    );

    std::fs::remove_file(&path).ok();
}

#[test]
fn wk_b_transpose_matches_hand_computed_values() {
    // n_head=1, qk_nope_head_dim=2, kv_lora_rank=3. Real on-disk
    // layout (ne=[2,3,1], i.e. 3 rows of 2 floats): row0=[1,2],
    // row1=[3,4], row2=[5,6]. Transposed [2,3] result must be
    // row0=[1,3,5], row1=[2,4,6].
    let tensors = vec![f32_tensor(
        "blk.0.attn_k_b.weight",
        vec![1, 3, 2], // reversed real ne=[2,3,1]
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    )];
    let bytes = build_gguf("glm-dsa", &tensors);
    let path =
        std::env::temp_dir().join(format!("frink_glm52_wk_b_test_{}.gguf", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let file = frink_gguf::GgufFile::open(&path).expect("synthetic GGUF must parse");

    let heads = load_wk_b_transposed(&file, "blk.0.attn_k_b.weight", 1, 2, 3)
        .expect("must load and transpose");
    std::fs::remove_file(&path).ok();

    assert_eq!(heads.len(), 1);
    let applied_e0 = heads[0].apply(&[1.0, 0.0, 0.0]);
    let applied_e1 = heads[0].apply(&[0.0, 1.0, 0.0]);
    let applied_e2 = heads[0].apply(&[0.0, 0.0, 1.0]);
    // Column c of the transposed [2,3] matrix (applying basis
    // vector e_c) must equal row c of the original [3,2] input.
    assert_eq!(applied_e0, vec![1.0, 2.0]);
    assert_eq!(applied_e1, vec![3.0, 4.0]);
    assert_eq!(applied_e2, vec![5.0, 6.0]);
}

/// This loader defaulted an absent `expert_used_count` to 8, routing
/// a GLM-5.2 file libllama aborts on (`llama-model.cpp:1446`) top-8.
#[test]
fn a_moe_file_without_a_used_count_is_refused_not_routed_top_8() {
    use crate::test_source::StubSource;
    use frink_gguf::GgufValue;
    let file = StubSource::with_tensors(&[])
        .with_key("general.architecture", GgufValue::String("glm-dsa".into()))
        .with_key("glm-dsa.block_count", GgufValue::U32(2))
        .with_key("glm-dsa.expert_count", GgufValue::U32(4));
    let err = read_glm52_hparams(&file)
        .err()
        .expect("refused")
        .to_string();
    assert!(
        err.contains("'glm-dsa.expert_used_count' = 0") && err.contains("llama-model.cpp:1446"),
        "{err}"
    );
}
