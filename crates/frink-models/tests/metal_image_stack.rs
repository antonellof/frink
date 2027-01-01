//! Image rows through the fused Metal prefill arms, against the host
//! (docs/plans/multimodal.md, steps 6a and 8).
//!
//! The libmtmd goldens (`tests/mtmd_decode_graphs.rs`) are F32 towers 24
//! wide, which no Metal GEMM takes (`mul_mm_sg` wants 32-wide blocks):
//! on Metal their image rows reach the per-layer attention arm only. This
//! suite writes a Qwen3-VL text tower 64 wide with Q8_0 projections, so a
//! batch of at least four rows takes the one-command-buffer dense layer
//! and the dense stack, with two deepstack layers whose adds split the
//! runs (`BatchRows::run_end`) and interleaved M-RoPE sections that put a
//! band on every stream. Each [`Layout`] (one image: text, a 4 by 3 image
//! at `p0 = 3`, text; three: the same, then a 2 by 5 image and a 5 by 2
//! one with no text between them; then [`REPLAY`] through the row body)
//! runs on Metal in batches of 16 (the fused arms) and of 3 (the
//! per-layer arm), and on the host in a child process, which is held to
//! libmtmd by the goldens; every step's logits must agree within
//! [`TOL`].
//!
//! `FRINK_GOLDEN_BACKEND` aside, a process is pinned to one backend
//! (`common::backend`), hence the child.

#![cfg(feature = "metal")]

mod common;

use frink_core::cache::KvCache;
use frink_gguf::{GgmlType, GgufFile, GgufValue, GgufWriter, TensorPlan};
use frink_models::decoder::RowAttention;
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
/// `qwen3vlmoe_text_tiny`'s count; it picks two of them.
const N_EXPERT: usize = 5;

/// A prompt: text chunks and image grids (`nx`, `ny`), in order.
#[derive(Clone, Copy)]
enum Piece {
    Text(&'static [usize]),
    Image(usize, usize),
}

/// One prompt layout, and the test that runs it (the child process is
/// started on the same test).
struct Layout {
    test: &'static str,
    /// `qwen3vlmoe`'s routed FFN in place of the dense one.
    moe: bool,
    pieces: &'static [Piece],
}

/// One 4 by 3 image after three text tokens.
const ONE: Layout = Layout {
    test: "metal_image_rows_through_the_fused_arms_match_the_host",
    moe: false,
    pieces: &[
        Piece::Text(&[1, 5, 7]),
        Piece::Image(4, 3),
        Piece::Text(&[9, 11]),
    ],
};

/// Three: the 4 by 3 image, one token, then a tall 2 by 5 and a wide 5
/// by 2 with nothing between them, so an image batch follows an image
/// batch with the lag already moved, and the lag after the prompt is
/// the sum of three (8 + 5 + 5).
const THREE: Layout = Layout {
    test: "metal_rows_of_several_images_through_the_fused_arms_match_the_host",
    moe: false,
    pieces: &[
        Piece::Text(&[1, 5, 7]),
        Piece::Image(4, 3),
        Piece::Text(&[9]),
        Piece::Image(2, 5),
        Piece::Image(5, 2),
        Piece::Text(&[11, 13]),
    ],
};

/// [`THREE`]'s prompt through `qwen3vlmoe`: the image rows route.
const ROUTED: Layout = Layout {
    test: "metal_image_rows_through_routed_layers_match_the_host",
    moe: true,
    pieces: THREE.pieces,
};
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

/// The tower: `qwen3vl_text_tiny`'s metadata and vocabulary
/// (`qwen3vlmoe_text_tiny`'s for a routed one), at the shape above.
fn write_fixture(layout: &Layout) -> PathBuf {
    let moe = layout.moe;
    let arch = if moe { "qwen3vlmoe" } else { "qwen3vl" };
    let src = GgufFile::open(common::graph_fixture_path(&format!("{arch}_text"))).unwrap();
    let mut md: BTreeMap<String, GgufValue> = src
        .metadata
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let u = |n: usize| GgufValue::U32(n as u32);
    for (k, v) in [
        ("block_count", u(N_LAYER)),
        ("embedding_length", u(N_EMBD)),
        ("feed_forward_length", u(N_FF)),
        ("attention.head_count", u(N_HEAD)),
        ("attention.head_count_kv", u(N_HEAD)),
        ("n_deepstack_layers", u(N_DEEPSTACK)),
        // 16 bands over `t h w`: IMROPE interleaves them, so every
        // stream turns some band.
        (
            "rope.dimension_sections",
            GgufValue::Array(vec![u(6), u(5), u(5), u(0)]),
        ),
    ] {
        md.insert(format!("{arch}.{k}"), v);
    }
    let n_vocab = match &md["tokenizer.ggml.tokens"] {
        GgufValue::Array(tokens) => tokens.len(),
        other => panic!("tokenizer.ggml.tokens is {other:?}"),
    };
    if moe {
        md.insert(format!("{arch}.expert_feed_forward_length"), u(N_FF));
    }
    let mut seed = 0u64;
    let mut tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)> = Vec::new();
    let f32_tensor = |name: String, values: Vec<f32>| {
        let shape = vec![values.len() as u64];
        let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        (name, shape, GgmlType::F32, bytes)
    };
    // `experts` matrices of `rows` by `cols`; 0 is one, not an expert's.
    let mut q8 = |name: String, rows: usize, cols: usize, experts: usize| {
        let all = rows * experts.max(1);
        seed += 1;
        let w = fill(seed, all * cols, 1.0 / (cols as f32).sqrt());
        let mut bytes = Vec::new();
        for row in w.chunks(cols) {
            frink_quant::encode::encode_row_q8_0(row, &mut bytes).unwrap();
        }
        let mut shape = vec![cols as u64, rows as u64];
        shape.extend((experts > 0).then_some(experts as u64));
        (name, shape, GgmlType::Q8_0, bytes)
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
            tensors.push(q8(format!("blk.{l}.{name}.weight"), N_EMBD, N_EMBD, 0));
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
        let (kind, experts) = if moe { ("_exps", N_EXPERT) } else { ("", 0) };
        for (name, rows, cols) in [
            ("ffn_gate", N_FF, N_EMBD),
            ("ffn_up", N_FF, N_EMBD),
            ("ffn_down", N_EMBD, N_FF),
        ] {
            let name = format!("blk.{l}.{name}{kind}.weight");
            tensors.push(q8(name, rows, cols, experts));
        }
        if moe {
            let router = fill(500 + s, N_EXPERT * N_EMBD, 1.0);
            let mut t = f32_tensor(format!("blk.{l}.ffn_gate_inp.weight"), router);
            t.1 = vec![N_EMBD as u64, N_EXPERT as u64];
            tensors.push(t);
        }
    }
    tensors.push(f32_tensor("output_norm.weight".into(), norm(99, N_EMBD)));
    tensors.push(q8("output.weight".into(), n_vocab, N_EMBD, 0));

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
    // A file a test: each removes its own when it is done, and two of them
    // have the same tower.
    let path = dir.join(format!("{}-{}.gguf", layout.test, std::process::id()));
    let mut w = GgufWriter::create(std::fs::File::create(&path).unwrap(), &md, plan).unwrap();
    for (name, _, _, bytes) in &tensors {
        w.write_tensor(name, bytes).unwrap();
    }
    w.finish().unwrap();
    path
}

/// The cache rows each image of `layout` lands at.
fn image_rows(layout: &Layout) -> Vec<std::ops::Range<usize>> {
    let mut at = Vec::new();
    let mut row = 0;
    for piece in layout.pieces {
        match *piece {
            Piece::Text(ids) => row += ids.len(),
            Piece::Image(nx, ny) => {
                at.push(row..row + nx * ny);
                row += nx * ny;
            }
        }
    }
    at
}

/// `layout`'s prompt at `n_batch`, then [`REPLAY`] through the row body:
/// every step's logits, and the caches. The position after the prompt
/// advances by each image's longer side, and every cache's lag is the
/// sum of what each image's rows ran ahead of it.
fn decode(d: &Decoder, layout: &Layout, n_batch: usize) -> (Vec<Vec<f32>>, Vec<KvCache>) {
    let width = d.embedding_row_width().unwrap();
    let (mut n_pos, mut n_rows, mut seed) = (0, 0, 4242);
    let chunks: Vec<Chunk> = layout
        .pieces
        .iter()
        .map(|piece| match *piece {
            Piece::Text(ids) => {
                n_pos += ids.len();
                n_rows += ids.len();
                Chunk::Text(ids.to_vec())
            }
            Piece::Image(nx, ny) => {
                n_pos += nx.max(ny);
                n_rows += nx * ny;
                seed += 1;
                Chunk::Image(ImageRows {
                    data: fill(seed - 1, nx * ny * width, 1.0),
                    width,
                    nx,
                    ny,
                    attention: RowAttention::Causal,
                })
            }
        })
        .collect();
    let mut kv = d.config.new_kv_caches();
    let evaluated = eval_chunks(d, &chunks, 0, n_batch, &mut kv).unwrap();
    assert_eq!(evaluated.n_past, n_pos);
    for cache in &kv {
        assert_eq!(cache.position_lag(), n_rows - n_pos);
    }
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

/// The host's rows, from a child pinned to the CPU, running `test`.
fn cpu_rows(test: &str) -> Vec<Vec<f32>> {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--include-ignored", "--exact", "--nocapture", test])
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
    against_the_host(&ONE);
}

/// [`THREE`]: several images, two adjacent, through the same arms. Each
/// image's rows land after every row before them while its streams
/// start at the running position, so the device must take the rows and
/// the positions apart again after every image, not once.
///
/// Sabotage: call `resume_at` after the first image only in
/// `eval_chunks`; the lag assertion goes red, and with it removed every
/// device check declines the text after the second image, the host body
/// pulls the later images' rows down, and the placeholder check goes
/// red.
#[test]
#[ignore = "needs Apple Metal GPU"]
fn metal_rows_of_several_images_through_the_fused_arms_match_the_host() {
    against_the_host(&THREE);
}

/// [`ROUTED`]: `qwen3vlmoe`, whose layers route on the device between the
/// deepstack adds.
///
/// Sabotage: the same as for [`ONE`]; red.
#[test]
#[ignore = "needs Apple Metal GPU"]
fn metal_image_rows_through_routed_layers_match_the_host() {
    against_the_host(&ROUTED);
}

fn against_the_host(layout: &Layout) {
    let path = write_fixture(layout);
    if std::env::var(CHILD).is_ok() {
        common::pin_backend(common::Backend::Cpu);
        let (rows, _) = decode(&load(&path), layout, 16);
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
    let cpu = cpu_rows(layout.test);
    assert_eq!(cpu.len(), REPLAY.len() + 1);
    let d = load(&path);
    for n_batch in [16, 3] {
        let (gpu, kv) = decode(&d, layout, n_batch);
        let worst = gpu
            .iter()
            .zip(&cpu)
            .map(|(g, c)| common::worst_vs(g, c))
            .fold(0f32, common::nan_max);
        eprintln!(
            "metal-image-stack ({}): n_batch {n_batch}, worst |metal - cpu| {worst:.3e}",
            layout.test
        );
        assert!(
            worst <= TOL,
            "n_batch {n_batch}: Metal misses the host by {worst}"
        );
        for (l, cache) in kv.iter().enumerate() {
            let device = cache.device_rows_from();
            for (i, at) in image_rows(layout).into_iter().enumerate() {
                assert!(
                    device.is_some_and(|from| from <= at.start),
                    "n_batch {n_batch}: layer {l}'s rows for image {i} are real on the host, \
                     so the host body served them and not the Metal arms"
                );
            }
        }
    }
    let _ = std::fs::remove_file(&path);
}
