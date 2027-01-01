//! What Gemma 3n has of its own, in F32, against libggml's answers
//! (`gemma3n_vectors.txt`, written by `tools/oracle/gemma3n_vectors.sh`).
//! The inputs are drawn as `tools/ggml_gemma3n_vectors.c` draws them, in
//! the same order, so the parts are checked in one test.

use super::*;
use crate::gemma4_gguf_loader::read_gemma4_hparams;
use crate::test_source::StubSource;
use frink_core::ggml_f32::takes_sgemm;
use frink_core::tensor::Tensor;
use frink_gguf::GgufValue as V;

const D: usize = 32;
const EPS: f32 = 1e-5;
/// Where the host's ggml takes another kernel than the file's.
const OTHER_KERNEL_TOL: f32 = 2e-5;

/// Whether the host's ggml computes `part` as the one that wrote the file, an
/// Apple silicon build without i8mm: another system has other sums and another
/// `tanhf`, and a build with i8mm mixes the streams without `tinyBLAS` (#918).
fn same_kernels(part: &str) -> bool {
    cfg!(all(target_os = "macos", target_arch = "aarch64"))
        && (part != "predict" || takes_sgemm(D, N_STREAMS, N_STREAMS))
}

struct Draw(u32);

impl Draw {
    fn next(&mut self) -> f32 {
        self.0 = (self.0.wrapping_mul(1_664_525)).wrapping_add(1_013_904_223);
        ((self.0 >> 16) as i32) as f32 / 32768.0 - 1.0
    }

    fn input(&mut self, n: usize, by: f32, centre: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * by + centre).collect()
    }

    fn matrix(&mut self, rows: usize, cols: usize, by: f32) -> WeightMatrix {
        let data = self.input(rows * cols, by, 0.0);
        WeightMatrix::F32(Tensor::new(data, vec![rows, cols]))
    }

    fn square(&mut self) -> Vec<WeightMatrix> {
        (1..N_STREAMS).map(|_| self.matrix(D, D, 0.5)).collect()
    }
}

fn golden(part: &str) -> Vec<f32> {
    let line = include_str!("gemma3n_vectors.txt")
        .lines()
        .find_map(|l| l.strip_prefix(part)?.strip_prefix(' '))
        .unwrap_or_else(|| panic!("no {part} in the file"));
    line.split(' ')
        .map(|x| f32::from_bits(u32::from_str_radix(x, 16).expect("hex")))
        .collect()
}

fn check(part: &str, got: &[f32]) {
    let want = golden(part);
    assert_eq!(got.len(), want.len(), "{part}");
    let worst = (got.iter().zip(&want))
        .map(|(g, w)| (g - w).abs())
        .fold(0.0, f32::max);
    println!("{part}: worst {worst:e}");
    if same_kernels(part) {
        let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(got), bits(&want), "{part}: worst {worst:e}");
    } else {
        assert!(worst <= OTHER_KERNEL_TOL, "{part}: worst {worst:e}");
    }
}

#[test]
fn every_part_of_its_own_is_ggmls() {
    let mut draw = Draw(0x3E00);

    let x = draw.input(D, 3.0, 0.0);
    let enter = draw.square();
    let mut ends = Streams {
        enter,
        leave: Vec::new(),
        length: magnitude,
    };
    check("open", &ends.open(&x));

    let streams = draw.input(D * N_STREAMS, 3.0, 0.0);
    ends.leave = draw.square();
    check("close", &ends.close(&streams));

    let streams = draw.input(D * N_STREAMS, 3.0, 0.0);
    let active = draw.input(D, 3.0, 0.0);
    let router = draw.matrix(N_STREAMS, D, 6.0);
    let router_norm = draw.input(D, 0.2, 1.0).into();
    let predict = draw.matrix(N_STREAMS * N_STREAMS, N_STREAMS, 0.5);
    let correct = draw.matrix(N_STREAMS, N_STREAMS, 0.5);
    let x = draw.input(D, 3.0, 0.0);
    let layer = LayerStreams {
        router,
        router_norm,
        predict,
        correct,
        correct_scale: Vec::new().into(),
        laurel_l: draw.matrix(LAUREL_RANK, D, 0.5),
        laurel_r: draw.matrix(D, LAUREL_RANK, 0.5),
        laurel_norm: draw.input(D, 0.2, 1.0).into(),
        sparse: None,
    };
    check("predict", &layer.predict(&streams, EPS));
    check("correct", &layer.correct(&streams, &active, EPS));
    check("laurel", &layer.laurel(&x, EPS));

    let mut gate = draw.input(64, 1.0, 0.3);
    for raised in [7, 27, 47] {
        gate[raised] += 2.5;
    }
    sparsify(&mut gate, SPARSE_DEVIATIONS);
    assert_eq!(gate.iter().filter(|v| **v > 0.0).count(), 3);
    check("sparse", &gate);
}

/// A header of `slides.len()` layers, without the key `absent`.
fn header(slides: &[bool], absent: &str) -> Result<Gemma4Hparams, LoadError> {
    let n_layer = slides.len() as u32;
    let slides = slides.iter().map(|s| V::Bool(*s)).collect();
    let keys = [
        ("block_count", V::U32(n_layer)),
        ("embedding_length", V::U32(32)),
        ("feed_forward_length", V::U32(64)),
        ("attention.head_count", V::U32(2)),
        ("attention.head_count_kv", V::U32(1)),
        ("attention.key_length", V::U32(32)),
        ("attention.layer_norm_rms_epsilon", V::F32(1e-5)),
        ("attention.sliding_window", V::U32(4)),
        ("attention.sliding_window_pattern", V::Array(slides)),
        // What the graph fixes, said otherwise.
        ("attention.shared_kv_layers", V::U32(5)),
        ("embedding_length_per_layer_input", V::U32(8)),
        ("final_logit_softcapping", V::F32(20.0)),
    ];
    let file = StubSource::with_tensors(&[])
        .with_key("general.architecture", V::String(GEMMA3N_ARCH.into()));
    let file = (keys.into_iter().filter(|(k, _)| *k != absent)).fold(file, |f, (k, v)| {
        f.with_key(&format!("{GEMMA3N_ARCH}.{k}"), v)
    });
    read_gemma4_hparams(&file)
}

/// Every fifth layer full, as a file without the array has it.
fn period_of_5(n_layer: usize) -> Vec<bool> {
    (0..n_layer).map(|il| il % 5 != 4).collect()
}

#[test]
fn what_the_graph_fixes_no_key_changes() {
    let hp = header(&period_of_5(30), "").expect("the header of an E2B");
    assert_eq!(hp.n_layer_kv_from_start, 20);
    assert_eq!(hp.embd_per_layer, 256);
    assert_eq!(hp.final_logit_softcap, Some(30.0));
    assert_eq!(hp.family(), "Gemma 3n");
    // A sliding layer reads the cache of the last sliding one of the 20, a
    // full layer that of the last full one.
    assert_eq!((hp.kv_slot(23), hp.kv_slot(24)), (18, 19));

    // No more layers than have K and V of their own.
    let hp = header(&period_of_5(10), "").expect("loads");
    assert_eq!(hp.n_layer_kv_from_start, 10);

    // Without the array the period is 5 (`gemma3n.cpp:4`).
    let hp = header(&period_of_5(30), "attention.sliding_window_pattern").expect("loads");
    assert_eq!(hp.is_swa, period_of_5(30));
}

/// llama.cpp aborts on the first two, and its loader throws for the keys.
#[test]
fn what_llama_cpp_does_not_load_is_refused_by_name() {
    let mut slides = period_of_5(30);
    slides[19] = true;
    let err = header(&slides, "").expect_err("19 slides").to_string();
    assert!(err.contains("layer 24 has no K and V of its own"), "{err}");
    let mut slides = period_of_5(30);
    slides[18] = false;
    let err = header(&slides, "").expect_err("18 is full").to_string();
    assert!(err.contains("layer 20 has no K and V of its own"), "{err}");

    for key in [
        "attention.sliding_window",
        "attention.layer_norm_rms_epsilon",
    ] {
        let err = header(&period_of_5(30), key).expect_err(key).to_string();
        assert!(err.contains(key), "{err}");
    }
}
