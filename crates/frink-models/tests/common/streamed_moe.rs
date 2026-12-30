//! The checkpoint the expert-streaming suites write for themselves: a
//! Mixtral-shaped `llama` with no shared expert, every matrix Q4_0,
//! because the committed MoE fixture's shared expert keeps it off the
//! Metal top-k launch. The FFN width is the caller's, since it sets how
//! many pages an expert fills.

use std::collections::BTreeMap;
use std::path::PathBuf;

use frink_gguf::{GgmlType, GgufValue, GgufWriter, ShardedGguf, TensorPlan};
use frink_models::config::ModelConfig;

const N_EMBD: usize = 128;
const N_HEAD: usize = 4;
const N_HEAD_KV: usize = 2;
const HEAD_DIM: usize = N_EMBD / N_HEAD;
pub const N_LAYER: usize = 4;
pub const N_EXPERT: usize = 8;
pub const TOP_K: usize = 2;
pub const N_VOCAB: usize = 96;

/// A deterministic, sign-balanced fill.
fn fill(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = ((x >> 40) as f32) / ((1u64 << 24) as f32);
            (unit * 2.0 - 1.0) * scale
        })
        .collect()
}

/// ggml's `quantize_row_q4_0_ref`: per 32-value block, `d = max / -8`
/// where `max` is the signed value of largest magnitude, then nibbles
/// `min(15, x / d + 8.5)`, low halves first. Q4_0 because it is the
/// format the Metal launches batch, and frink-quant has no encoder for
/// it (nothing in the engine writes Q4_0).
fn q4_0(cols: usize, w: &[f32]) -> Vec<u8> {
    assert_eq!(cols % 32, 0);
    let mut out = Vec::with_capacity(w.len() / 32 * 18);
    for block in w.chunks(32) {
        let max = block
            .iter()
            .copied()
            .fold(0f32, |m, v| if v.abs() > m.abs() { v } else { m });
        let d = max / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        let q = |v: f32| ((v * id + 8.5) as u8).min(15);
        for j in 0..16 {
            out.push(q(block[j]) | (q(block[j + 16]) << 4));
        }
    }
    out
}

fn metadata(n_ff: usize) -> BTreeMap<String, GgufValue> {
    let u = |n: usize| GgufValue::U32(n as u32);
    [
        (
            "general.architecture",
            GgufValue::String("llama".to_string()),
        ),
        ("llama.block_count", u(N_LAYER)),
        ("llama.embedding_length", u(N_EMBD)),
        ("llama.feed_forward_length", u(n_ff)),
        ("llama.attention.head_count", u(N_HEAD)),
        ("llama.attention.head_count_kv", u(N_HEAD_KV)),
        ("llama.attention.key_length", u(HEAD_DIM)),
        ("llama.vocab_size", u(N_VOCAB)),
        ("llama.expert_count", u(N_EXPERT)),
        ("llama.expert_used_count", u(TOP_K)),
        ("llama.rope.freq_base", GgufValue::F32(10_000.0)),
        (
            "llama.attention.layer_norm_rms_epsilon",
            GgufValue::F32(1e-5),
        ),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect()
}

/// `(name, GGUF shape fastest-first, bytes, dtype)`.
type FixtureTensor = (String, Vec<u64>, Vec<u8>, GgmlType);

fn tensors(n_ff: usize) -> Vec<FixtureTensor> {
    let mut seed = 0u64;
    let mut next = || {
        seed += 1;
        seed
    };
    let f32_bytes = |v: Vec<f32>| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let norm = |seed: u64| -> Vec<u8> {
        f32_bytes(
            fill(1000 + seed, N_EMBD, 0.2)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect(),
        )
    };
    let mut out = Vec::new();
    let emb = fill(next(), N_VOCAB * N_EMBD, 1.0);
    out.push((
        "token_embd.weight".to_string(),
        vec![N_EMBD as u64, N_VOCAB as u64],
        f32_bytes(emb),
        GgmlType::F32,
    ));
    let kv = N_HEAD_KV * HEAD_DIM;
    for l in 0..N_LAYER {
        out.push((
            format!("blk.{l}.attn_norm.weight"),
            vec![N_EMBD as u64],
            norm(2 * l as u64),
            GgmlType::F32,
        ));
        for (name, rows, cols) in [
            ("attn_q", N_EMBD, N_EMBD),
            ("attn_k", kv, N_EMBD),
            ("attn_v", kv, N_EMBD),
            ("attn_output", N_EMBD, N_EMBD),
        ] {
            let w = fill(next(), rows * cols, 1.0 / (cols as f32).sqrt());
            out.push((
                format!("blk.{l}.{name}.weight"),
                vec![cols as u64, rows as u64],
                q4_0(cols, &w),
                GgmlType::Q4_0,
            ));
        }
        out.push((
            format!("blk.{l}.ffn_norm.weight"),
            vec![N_EMBD as u64],
            norm(2 * l as u64 + 1),
            GgmlType::F32,
        ));
        // A router with a real spread, so routing is not uniform and
        // some experts are hotter than others.
        let router = fill(next(), N_EXPERT * N_EMBD, 3.0 / (N_EMBD as f32).sqrt());
        out.push((
            format!("blk.{l}.ffn_gate_inp.weight"),
            vec![N_EMBD as u64, N_EXPERT as u64],
            f32_bytes(router),
            GgmlType::F32,
        ));
        for (name, rows, cols) in [
            ("ffn_gate_exps", n_ff, N_EMBD),
            ("ffn_up_exps", n_ff, N_EMBD),
            ("ffn_down_exps", N_EMBD, n_ff),
        ] {
            let w = fill(next(), N_EXPERT * rows * cols, 1.0 / (cols as f32).sqrt());
            out.push((
                format!("blk.{l}.{name}.weight"),
                vec![cols as u64, rows as u64, N_EXPERT as u64],
                q4_0(cols, &w),
                GgmlType::Q4_0,
            ));
        }
    }
    out.push((
        "output_norm.weight".to_string(),
        vec![N_EMBD as u64],
        norm(99),
        GgmlType::F32,
    ));
    let head = fill(next(), N_VOCAB * N_EMBD, 1.0 / (N_EMBD as f32).sqrt());
    out.push((
        "output.weight".to_string(),
        vec![N_EMBD as u64, N_VOCAB as u64],
        q4_0(N_EMBD, &head),
        GgmlType::Q4_0,
    ));
    out
}

/// The checkpoint with FFN width `n_ff`, under `target/`.
pub fn write_fixture(tag: &str, n_ff: usize) -> PathBuf {
    let tensors = tensors(n_ff);
    let path = fixture_path(tag);
    write_shard(&path, &metadata(n_ff), &tensors);
    path
}

/// The checkpoint with attention outputs and experts that add nothing to
/// the stream, so what a layer routes is the token's embedding and its
/// choice can be worked out from the file alone.
#[allow(dead_code)]
pub struct StillStream {
    pub path: PathBuf,
    embd: Vec<f32>,
    /// Per layer, `ffn_norm` and the router.
    layers: Vec<(Vec<f32>, Vec<f32>)>,
}

#[allow(dead_code)]
impl StillStream {
    pub fn write(tag: &str) -> Self {
        let n_ff = 256;
        let mut tensors = tensors(n_ff);
        for (name, _, bytes, _) in &mut tensors {
            if name.ends_with("attn_output.weight") || name.ends_with("ffn_down_exps.weight") {
                // A scale of zero in every block.
                bytes.fill(0);
            }
        }
        let floats = |name: String| -> Vec<f32> {
            let t = tensors.iter().find(|t| t.0 == name).expect("a tensor");
            let words = t.2.as_chunks::<4>().0.iter();
            words.map(|w| f32::from_le_bytes(*w)).collect()
        };
        let still = StillStream {
            path: fixture_path(tag),
            embd: floats("token_embd.weight".into()),
            layers: (0..N_LAYER)
                .map(|l| {
                    let of = |t: &str| floats(format!("blk.{l}.{t}.weight"));
                    (of("ffn_norm"), of("ffn_gate_inp"))
                })
                .collect(),
        };
        write_shard(&still.path, &metadata(n_ff), &tensors);
        still
    }

    /// The experts layer `l` uses for a token whose embedding is `x`, best
    /// first.
    fn choice(&self, l: usize, x: &[f32]) -> Vec<usize> {
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / N_EMBD as f32 + 1e-5).sqrt();
        let (norm, router) = &self.layers[l];
        let score = |e: usize| -> f32 {
            let row = &router[e * N_EMBD..][..N_EMBD];
            (0..N_EMBD).map(|i| x[i] / rms * norm[i] * row[i]).sum()
        };
        let mut order: Vec<usize> = (0..N_EXPERT).collect();
        order.sort_by(|&a, &b| score(b).total_cmp(&score(a)));
        order.truncate(TOP_K);
        order
    }

    /// Per layer, how often tokens with these embeddings use each expert.
    pub fn uses_of(&self, rows: &[Vec<f32>]) -> Vec<Vec<u64>> {
        (0..N_LAYER)
            .map(|l| {
                let mut uses = vec![0; N_EXPERT];
                for x in rows {
                    self.choice(l, x).into_iter().for_each(|e| uses[e] += 1);
                }
                uses
            })
            .collect()
    }

    /// [`Self::uses_of`] the file's own embeddings of `tokens`.
    pub fn uses(&self, tokens: &[usize]) -> Vec<Vec<u64>> {
        let row = |&t: &usize| self.embd[t * N_EMBD..][..N_EMBD].to_vec();
        self.uses_of(&tokens.iter().map(row).collect::<Vec<_>>())
    }
}

/// The same checkpoint as two shards, cut inside a layer so that each
/// holds resident tensors and expert tensors. Returns both paths; the
/// first is the one to load.
#[allow(dead_code)]
pub fn write_split_fixture(tag: &str, n_ff: usize) -> [PathBuf; 2] {
    let tensors = tensors(n_ff);
    let cut = tensors
        .iter()
        .position(|(name, ..)| name == "blk.2.ffn_up_exps.weight")
        .expect("the fixture has a third layer");
    let stem = fixture_path(tag);
    let stem = stem.to_str().expect("utf-8").trim_end_matches(".gguf");
    let paths = [1, 2].map(|n| PathBuf::from(format!("{stem}-{n:05}-of-00002.gguf")));
    for (no, (path, part)) in paths
        .iter()
        .zip([&tensors[..cut], &tensors[cut..]])
        .enumerate()
    {
        let mut meta = if no == 0 {
            metadata(n_ff)
        } else {
            BTreeMap::new()
        };
        meta.insert("split.no".to_string(), GgufValue::U16(no as u16));
        meta.insert("split.count".to_string(), GgufValue::U16(2));
        meta.insert(
            "split.tensors.count".to_string(),
            GgufValue::I32(tensors.len() as i32),
        );
        write_shard(path, &meta, part);
    }
    paths
}

/// In a hidden directory, which Spotlight does not index: on macOS it
/// reads the first and last MiB of a new file through the page cache,
/// and `metal_expert_pages.rs` counts cached pages (#893).
fn fixture_path(tag: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(".unindexed");
    std::fs::create_dir_all(&dir).expect("create the fixture directory");
    dir.join(format!("out_of_core_moe_{tag}-{}.gguf", std::process::id()))
}

fn write_shard(path: &PathBuf, meta: &BTreeMap<String, GgufValue>, tensors: &[FixtureTensor]) {
    let plan: Vec<TensorPlan> = tensors
        .iter()
        .map(|(name, shape, bytes, dtype)| TensorPlan {
            name: name.clone(),
            shape: shape.clone(),
            dtype: *dtype,
            byte_len: bytes.len(),
        })
        .collect();
    let file = std::fs::File::create(path).expect("create the fixture");
    let mut w = GgufWriter::create(file, meta, plan).expect("write the header");
    for (name, _, bytes, _) in tensors {
        w.write_tensor(name, bytes).expect("write a tensor");
    }
    w.finish().expect("finish the fixture");
}

pub fn config(path: &PathBuf) -> ModelConfig {
    ModelConfig::from_gguf(&ShardedGguf::open(path).expect("open")).expect("config")
}
