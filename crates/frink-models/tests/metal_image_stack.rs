//! An image's rows through the fused Metal prefill arms, against the
//! host (docs/plans/multimodal.md, step 6a).
//!
//! The libmtmd goldens (`tests/mtmd_decode_graphs.rs`) are F32 towers 24
//! wide, which no Metal GEMM takes (`mul_mm_sg` wants 32-wide blocks):
//! on Metal their image rows reach the per-layer attention arm only. This
//! suite writes a Qwen3-VL text tower 64 wide with Q8_0 projections, so a
//! batch of at least four rows takes the one-command-buffer dense layer
//! and the dense stack, with two deepstack layers whose adds split the
//! runs (`BatchRows::run_end`) and interleaved M-RoPE sections that put a
//! band on every stream. The same prompt (text, a 4 by 3 image at
//! `p0 = 3`, text, then [`REPLAY`] through the row body) runs on Metal in
//! batches of 16 (the fused arms) and of 3 (the per-layer arm), and on
//! the host in a child process, which is held to libmtmd by the goldens;
//! every step's logits must agree within [`TOL`].
//!
//! `FRINK_GOLDEN_BACKEND` aside, a process is pinned to one backend
//! (`common::backend`), hence the child.

#![cfg(feature = "metal")]

mod common;

use frink_core::cache::KvCache;
use frink_gguf::{GgmlType, GgufFile, GgufValue, GgufWriter, TensorPlan};
use frink_models::mmproj::decode::{eval_chunks, Chunk, ImageRows};
use frink_models::{Decoder, ModelConfig};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Set on the CPU child.
const CHILD: &str = "FRINK_IMAGE_STACK_CHILD";

const N_EMBD: usize = 64;
const N_FF: usize = 128;
const N_LAYER: usize = 4;
const N_HEAD: usize = 2;
const HEAD_DIM: usize = N_EMBD / N_HEAD;
const N_DEEPSTACK: usize = 2;
/// The grid, and where it starts: after three text tokens.
const NX: usize = 4;
const NY: usize = 3;
const BEFORE: [usize; 3] = [1, 5, 7];
const AFTER: [usize; 2] = [9, 11];
/// The tokens decoded after the prompt, the same on both engines, so a
/// near tie at one step cannot part the sequences.
const REPLAY: [usize; 8] = [13, 17, 19, 23, 29, 31, 37, 41];

/// The worst |Metal - CPU| logit. Measured on the M5 Max (2026-12-19):
/// 3.2e-4 through the fused arms and 2.1e-4 through the per-layer arm,
/// the prefill GEMM's `half` staging and the f16 KV store
/// (`decode_step_graphs`' `METAL_DECODE_TOL`). With a fused run stepping
/// over the deepstack adds the first steps miss by 0.52, and with the
/// fused arms rotating every image row at its `t` by 0.27.
const TOL: f32 = 1e-2;

fn fill(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    common::synthetic_llama::fill(seed, n, scale)
}

/// The tower: `qwen3vl_text_tiny`'s metadata and vocabulary, at the
/// shape above.
fn write_fixture() -> PathBuf {
    let src = GgufFile::open(common::graph_fixture_path("qwen3vl_text")).unwrap();
    let mut md: BTreeMap<String, GgufValue> = src
        .metadata
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let u = |n: usize| GgufValue::U32(n as u32);
    for (k, v) in [
        ("qwen3vl.block_count", u(N_LAYER)),
        ("qwen3vl.embedding_length", u(N_EMBD)),
        ("qwen3vl.feed_forward_length", u(N_FF)),
        ("qwen3vl.attention.head_count", u(N_HEAD)),
        ("qwen3vl.attention.head_count_kv", u(N_HEAD)),
        ("qwen3vl.n_deepstack_layers", u(N_DEEPSTACK)),
        // 16 bands over `t h w`: IMROPE interleaves them, so every
        // stream turns some band.
        (
            "qwen3vl.rope.dimension_sections",
            GgufValue::Array(vec![u(6), u(5), u(5), u(0)]),
        ),
    ] {
        md.insert(k.to_string(), v);
    }
    let n_vocab = match &md["tokenizer.ggml.tokens"] {
        GgufValue::Array(tokens) => tokens.len(),
        other => panic!("tokenizer.ggml.tokens is {other:?}"),
    };
    let mut seed = 0u64;
    let mut tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)> = Vec::new();
    let f32_tensor = |name: String, values: Vec<f32>| {
        let shape = vec![values.len() as u64];
        let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        (name, shape, GgmlType::F32, bytes)
    };
    let mut q8 = |name: String, rows: usize, cols: usize| {
        seed += 1;
        let w = fill(seed, rows * cols, 1.0 / (cols as f32).sqrt());
        let mut bytes = Vec::new();
        for row in w.chunks(cols) {
            frink_quant::encode::encode_row_q8_0(row, &mut bytes).unwrap();
        }
        (name, vec![cols as u64, rows as u64], GgmlType::Q8_0, bytes)
    };
    let norm = |seed: u64, n: usize| {
        fill(1000 + seed, n, 0.2)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect()
    };
    let mut embd = f32_tensor("token_embd.weight".into(), fill(7, n_vocab * N_EMBD, 1.0));
    embd.1 = vec![N_EMBD as u64, n_vocab as u64];
    tensors.push(embd);
    for l in 0..N_LAYER {
        let s = 10 * l as u64;
        tensors.push(f32_tensor(
            format!("blk.{l}.attn_norm.weight"),
            norm(s, N_EMBD),
        ));
        for name in ["attn_q", "attn_k", "attn_v", "attn_output"] {
            tensors.push(q8(format!("blk.{l}.{name}.weight"), N_EMBD, N_EMBD));
        }
        tensors.push(f32_tensor(
            format!("blk.{l}.attn_q_norm.weight"),
            norm(s + 1, HEAD_DIM),
        ));
        tensors.push(f32_tensor(
            format!("blk.{l}.attn_k_norm.weight"),
            norm(s + 2, HEAD_DIM),
        ));
        tensors.push(f32_tensor(
            format!("blk.{l}.ffn_norm.weight"),
            norm(s + 3, N_EMBD),
        ));
        tensors.push(q8(format!("blk.{l}.ffn_gate.weight"), N_FF, N_EMBD));
        tensors.push(q8(format!("blk.{l}.ffn_up.weight"), N_FF, N_EMBD));
        tensors.push(q8(format!("blk.{l}.ffn_down.weight"), N_EMBD, N_FF));
    }
    tensors.push(f32_tensor("output_norm.weight".into(), norm(99, N_EMBD)));
    tensors.push(q8("output.weight".into(), n_vocab, N_EMBD));

    let plan = tensors
        .iter()
        .map(|(name, shape, dtype, bytes)| TensorPlan {
            name: name.clone(),
            shape: shape.clone(),
            dtype: *dtype,
            byte_len: bytes.len(),
        })
        .collect();
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("qwen3vl_wide_q8-{}.gguf", std::process::id()));
    let mut w = GgufWriter::create(std::fs::File::create(&path).unwrap(), &md, plan).unwrap();
    for (name, _, _, bytes) in &tensors {
        w.write_tensor(name, bytes).unwrap();
    }
    w.finish().unwrap();
    path
}

/// The prompt at `n_batch`, then [`REPLAY`] through the row body: every
/// step's logits, and the caches.
fn decode(d: &Decoder, n_batch: usize) -> (Vec<Vec<f32>>, Vec<KvCache>) {
    let width = d.embedding_row_width().unwrap();
    let image = ImageRows {
        data: fill(4242, NX * NY * width, 1.0),
        width,
        nx: NX,
        ny: NY,
    };
    let chunks = [
        Chunk::Text(BEFORE.to_vec()),
        Chunk::Image(image),
        Chunk::Text(AFTER.to_vec()),
    ];
    let mut kv = d.config.new_kv_caches();
    let evaluated = eval_chunks(d, &chunks, 0, n_batch, &mut kv).unwrap();
    assert_eq!(evaluated.n_past, BEFORE.len() + NX.max(NY) + AFTER.len());
    let mut logits = vec![evaluated.logits];
    for (i, &t) in REPLAY.iter().enumerate() {
        logits.push(d.forward_token(t, evaluated.n_past + i, &mut kv));
    }
    (logits, kv)
}

fn load(path: &PathBuf) -> Decoder {
    let file = GgufFile::open(path).unwrap();
    common::load_decoder(path, ModelConfig::from_gguf(&file).unwrap())
}

/// The host's rows, from a child pinned to the CPU.
fn cpu_rows() -> Vec<Vec<f32>> {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--include-ignored",
            "--exact",
            "--nocapture",
            "metal_image_rows_through_the_fused_arms_match_the_host",
        ])
        .env(CHILD, "1")
        .env("FRINK_GOLDEN_BACKEND", "cpu")
        .env("FRINK_METAL", "0")
        .env("FRINK_METAL_ATTN", "0")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "CPU child:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.strip_prefix("FRINK-ROWS "))
        .map(|l| l.split(' ').map(|v| v.parse().unwrap()).collect())
        .collect()
}

/// The fused arms (batches of 16) and the per-layer arm (batches of 3)
/// on Metal, each against the host, step by step. And that the device
/// served the image in both: a Metal prefill leaves placeholder rows
/// (zeros) in the host cache where the host body pushes real ones.
///
/// Sabotage: let a fused run step over a deepstack add (`rows.run_end`
/// in `forward_hidden_batch_tapped` replaced by `taps.run_end` alone);
/// the batches of 16 go red.
#[test]
#[ignore = "needs Apple Metal GPU"]
fn metal_image_rows_through_the_fused_arms_match_the_host() {
    let path = write_fixture();
    if std::env::var(CHILD).is_ok() {
        common::pin_backend(common::Backend::Cpu);
        let (rows, _) = decode(&load(&path), 16);
        for row in rows {
            let v: Vec<String> = row.iter().map(|x| format!("{x:e}")).collect();
            println!("FRINK-ROWS {}", v.join(" "));
        }
        let _ = std::fs::remove_file(&path);
        return;
    }
    if frink_metal::gpu::probe().is_none() {
        eprintln!("skip: no Metal GPU detected");
        return;
    }
    common::pin_backend(common::Backend::Metal);
    frink_models::set_metal_greedy_argmax(false);
    let cpu = cpu_rows();
    assert_eq!(cpu.len(), REPLAY.len() + 1);
    let d = load(&path);
    for n_batch in [16, 3] {
        let (gpu, kv) = decode(&d, n_batch);
        let worst = gpu
            .iter()
            .zip(&cpu)
            .map(|(g, c)| common::worst_vs(g, c))
            .fold(0f32, f32::max);
        eprintln!("metal-image-stack: n_batch {n_batch}, worst |metal - cpu| {worst:.3e}");
        assert!(
            worst <= TOL,
            "n_batch {n_batch}: Metal misses the host by {worst}"
        );
        for (l, cache) in kv.iter().enumerate() {
            let w = cache.k_width();
            let k = cache.k_rows().to_f32_cow_read_as(cache.types().k);
            let image = &k[BEFORE.len() * w..(BEFORE.len() + NX * NY) * w];
            assert!(
                image.iter().all(|&v| v == 0.0),
                "n_batch {n_batch}: layer {l}'s image rows are real on the host, so the \
                     host body served them and not the Metal arms"
            );
        }
    }
    let _ = std::fs::remove_file(&path);
}
