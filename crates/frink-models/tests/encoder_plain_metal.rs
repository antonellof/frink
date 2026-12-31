//! The encoders' F32 files on Metal against libllama's own Metal build at the
//! pin with every layer on the GPU (`tools/llama_logits.c --embed`,
//! `LLAMA_LOGITS_NGL=99`): one file of each engine that multiplies plain
//! matrices in batches (#1181). The Q8_0 ones are in `encoder_metal.rs`,
//! `gemma_embedding_metal.rs`, `gemma_embedding2_metal.rs` and `t5_metal.rs`.
//!
//! Each text is long enough for every matrix to take the GEMM, and no text is
//! a near tie: 64 copies of each file, the last bit of every F32 weight moved
//! (`moved` in `tools/oracle/prompt_margin.py`), leave libllama's answer where
//! it was to 5.9e-4, with no copy apart from the others.
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;
use common::{graph_fixture_path, pin_backend, worst_vs, Backend};
use frink_models::EmbeddingModel;

/// A file, and what holds its answer.
struct Case {
    name: &'static str,
    text: &'static str,
    /// libllama's Metal with tensor units and without.
    goldens: [&'static [f32]; 2],
    /// How far an element may be from each. Frink's products run on the GPU
    /// and its attention, activations and norms on the CPU, and a file's
    /// limit is from libllama alone: twice its spread over the 64 copies
    /// (5.3e-4, 5.9e-4 and 4.8e-4), or where that split shows more than
    /// that, its spread plus how far libllama is from its own Metal with the
    /// same operations left to its CPU (T5 2.2e-3 and 1.1e-3, whose attention
    /// multiplies in the GEMM upstream; nomic 1.1e-3 and 5.2e-4). From
    /// libllama split like that, frink's T5 is 4e-8.
    ///
    /// To measure the split again: `tools/oracle/host_ops.patch` on a copy of
    /// the pin's sources makes ggml-metal refuse the ops in `HOST_OPS`, so
    /// that ggml's CPU runs them. Here `DYN` (a product of two computed
    /// tensors, the attention's own), `GELU`, `RELU`, `NORM`, `RMS_NORM`,
    /// `SOFT_MAX`, `ADD` and `MUL`, and flash attention, as frink runs it, by
    /// `LLAMA_LOGITS_FLASH_ATTN=1` for all but T5. The patch has the command.
    /// That these run on the host in frink is #1188.
    ///
    /// The same products in f32 on the host are past every limit: 1.1e-3 to
    /// 3.3e-3.
    tols: [f32; 2],
    /// The products sent. nomic's experts are not in it: they are
    /// `ggml_mul_mat_id`'s, 32 wide, which ggml-metal multiplies in f32
    /// whatever the batch.
    sent: u64,
}

const LETTERS: &str = "q a b c ab  i k s k m a b c q a b c ab  i k s k m a b c q a b c ab  i k s k m a b c q a b c ab  i k s k m a b c q a b c ab  i k s k m a b c q a b c ab  i k s k m a b c";
const GEMMA_LETTERS: &str = "a q q a m i k s k i m a q q a m i k s k i a q q a m i k s k i m a q q a m i k s k i a q q a m i k s k i m a q q a m i k s k i";

const GEMMA_GOLDEN: [f32; 32] = [
    0.065727144,
    0.2010948,
    -0.019197049,
    -1.4629594,
    0.74201334,
    -0.32300368,
    0.0078077763,
    -0.1543377,
    0.46049452,
    0.42950845,
    1.626218,
    -0.6581392,
    -0.21320102,
    -0.061180785,
    0.60449994,
    -1.1949456,
    0.5898907,
    1.0499811,
    0.73296976,
    0.68645746,
    0.95680887,
    -0.82043886,
    -0.21841037,
    -1.3722848,
    0.6388898,
    0.26896942,
    -0.14970428,
    -0.457927,
    0.43308818,
    0.9374739,
    0.11710115,
    0.6296028,
];

const GEMMA_SIMD_GOLDEN: [f32; 32] = [
    0.0661591,
    0.20067856,
    -0.019361753,
    -1.4631678,
    0.7420894,
    -0.3232365,
    0.007964082,
    -0.15404758,
    0.4604166,
    0.42911792,
    1.6261992,
    -0.6587385,
    -0.21253966,
    -0.060982704,
    0.6043657,
    -1.1946696,
    0.59017754,
    1.0497628,
    0.73305815,
    0.6856952,
    0.956715,
    -0.82117486,
    -0.21857092,
    -1.3718458,
    0.6389116,
    0.269275,
    -0.15043464,
    -0.45729893,
    0.43319124,
    0.9373274,
    0.117146686,
    0.62963927,
];

const GEMMA2_GOLDEN: [f32; 20] = [
    1.3257073,
    -0.07283976,
    -1.138514,
    0.071419045,
    0.36467427,
    0.77972436,
    0.5002173,
    0.17515312,
    0.85843444,
    0.35719192,
    0.14583713,
    0.12149452,
    -0.15980548,
    -0.29148036,
    -0.0027158707,
    -0.79786146,
    -1.6074227,
    0.74152386,
    -0.2053473,
    0.90332043,
];

const GEMMA2_SIMD_GOLDEN: [f32; 20] = [
    1.3264997,
    -0.072429754,
    -1.1412195,
    0.07137774,
    0.36715445,
    0.77920794,
    0.49992874,
    0.17404771,
    0.8600309,
    0.35739845,
    0.14720526,
    0.122427925,
    -0.1590845,
    -0.28966668,
    -0.0030660331,
    -0.79880023,
    -1.6065081,
    0.74055684,
    -0.20457777,
    0.901314,
];

const MODERN_GOLDEN: [f32; 32] = [
    -0.4734836,
    0.7418699,
    0.88238025,
    -1.3362658,
    -0.13755995,
    0.68257743,
    0.306849,
    1.3996665,
    0.3608903,
    -0.0398459,
    -1.106964,
    0.12711766,
    -0.14841744,
    -0.46211597,
    0.5364922,
    -0.10874285,
    -0.4518735,
    -0.68304706,
    -0.5599847,
    0.2967558,
    -0.118864484,
    0.073869675,
    -0.33258882,
    0.7776573,
    -0.66050994,
    -0.4553938,
    1.2558088,
    0.11557473,
    -0.04650137,
    -0.20283803,
    -0.43025538,
    0.0956304,
];

const MODERN_SIMD_GOLDEN: [f32; 32] = [
    -0.4754913,
    0.74133563,
    0.883636,
    -1.3346732,
    -0.13771856,
    0.6808432,
    0.3070759,
    1.4003348,
    0.36116743,
    -0.041685708,
    -1.1053848,
    0.12555559,
    -0.14960313,
    -0.46068043,
    0.53590846,
    -0.108321205,
    -0.45094693,
    -0.6847838,
    -0.5579549,
    0.29596913,
    -0.11938826,
    0.07472658,
    -0.33084637,
    0.77671087,
    -0.660292,
    -0.45654777,
    1.258004,
    0.11572224,
    -0.047066994,
    -0.20234191,
    -0.42793784,
    0.09378135,
];

const NOMIC_MOE_GOLDEN: [f32; 32] = [
    -0.45402429,
    0.83351845,
    -0.37147605,
    0.36552665,
    0.1905956,
    1.0552537,
    -0.17721349,
    -1.5088966,
    -0.5050219,
    0.20098852,
    1.7731142,
    -1.2399681,
    1.2304735,
    -1.150903,
    -0.018136317,
    0.22757107,
    -0.36899865,
    -0.5157523,
    0.49269277,
    0.79764456,
    -1.0515865,
    -1.1298877,
    -1.2816938,
    0.59854156,
    -0.25147516,
    1.1794848,
    0.52629054,
    -0.9050891,
    0.37497252,
    0.22842246,
    1.0500915,
    -0.5024286,
];

const NOMIC_MOE_SIMD_GOLDEN: [f32; 32] = [
    -0.4529443,
    0.8344765,
    -0.3721016,
    0.36610925,
    0.18949151,
    1.0552111,
    -0.17637143,
    -1.5074568,
    -0.5043842,
    0.20160237,
    1.7742494,
    -1.240432,
    1.2293994,
    -1.1513181,
    -0.017562134,
    0.22693585,
    -0.36900166,
    -0.51586825,
    0.4924914,
    0.7973945,
    -1.0504577,
    -1.1311203,
    -1.2829266,
    0.5981816,
    -0.25144008,
    1.1799241,
    0.5265804,
    -0.9047413,
    0.37382537,
    0.22898312,
    1.0492493,
    -0.5029869,
];

const T5_GOLDEN: [f32; 32] = [
    -0.1431981,
    0.19486359,
    -0.6216588,
    0.5042409,
    0.29619065,
    1.4664173,
    0.47705963,
    0.09894862,
    -0.33788,
    0.40882418,
    -0.22746469,
    -0.43192926,
    1.8142635,
    -1.2770481,
    0.15285648,
    -0.5854476,
    -0.059114456,
    -0.035929307,
    0.36708534,
    0.28765696,
    -0.94651467,
    -0.398407,
    -1.4234328,
    0.7664119,
    0.025588674,
    0.09136664,
    0.20835295,
    0.5739206,
    0.2966999,
    -0.16936743,
    0.16153395,
    -0.029529259,
];

const T5_SIMD_GOLDEN: [f32; 32] = [
    -0.14150877,
    0.19238934,
    -0.62112945,
    0.50260377,
    0.29517102,
    1.4645696,
    0.4784267,
    0.09869254,
    -0.33914533,
    0.40828234,
    -0.22626099,
    -0.430525,
    1.8149894,
    -1.2781575,
    0.15281554,
    -0.58406204,
    -0.058270738,
    -0.035299335,
    0.36602968,
    0.29036406,
    -0.94544286,
    -0.3974504,
    -1.4266351,
    0.76952,
    0.023331748,
    0.09415847,
    0.20869099,
    0.57327753,
    0.29536593,
    -0.16932264,
    0.16230118,
    -0.02800813,
];

#[test]
#[ignore = "needs Apple Metal GPU"]
fn the_encoders_plain_matrices_on_metal_are_llama_cpps_metal() {
    pin_backend(Backend::Metal);
    // libllama's answers with and without tensor units are up to 3.2e-3
    // apart, so each kind of GPU has its own.
    let units = frink_metal::gemm_on_tensor_units();
    let mode = usize::from(!units);
    let mut bad = Vec::new();
    for case in [
        Case {
            name: "gemma_embedding_mean",
            text: GEMMA_LETTERS,
            goldens: [&GEMMA_GOLDEN, &GEMMA_SIMD_GOLDEN],
            tols: [1.05e-3; 2],
            sent: 66,
        },
        Case {
            name: "gemma_embedding2_mean",
            text: GEMMA_LETTERS,
            goldens: [&GEMMA2_GOLDEN, &GEMMA2_SIMD_GOLDEN],
            tols: [1.18e-3; 2],
            sent: 34,
        },
        Case {
            name: "modern_bert_mean",
            text: LETTERS,
            goldens: [&MODERN_GOLDEN, &MODERN_SIMD_GOLDEN],
            tols: [9.7e-4; 2],
            sent: 30,
        },
        Case {
            name: "nomic_bert_moe_mean",
            text: LETTERS,
            goldens: [&NOMIC_MOE_GOLDEN, &NOMIC_MOE_SIMD_GOLDEN],
            tols: [1.55e-3, 8e-4],
            sent: 22,
        },
        Case {
            name: "t5encoder_mean",
            text: LETTERS,
            goldens: [&T5_GOLDEN, &T5_SIMD_GOLDEN],
            tols: [2.7e-3, 1.37e-3],
            sent: 18,
        },
    ] {
        let model = EmbeddingModel::from_gguf_path(graph_fixture_path(case.name)).unwrap();
        let before = frink_metal::metal_encode_stats().dispatches;
        let ours = model.embed(case.text, false).expect("embeds");
        let sent = frink_metal::metal_encode_stats().dispatches - before;
        let golden = case.goldens[mode];
        assert_eq!(ours.len(), golden.len());
        let worst = worst_vs(&ours, golden);
        let line = format!("{}: {sent} dispatches, max |delta| {worst:.3e}", case.name);
        println!("{line}");
        if sent != case.sent || worst >= case.tols[mode] {
            bad.push(line);
        }
    }
    assert!(bad.is_empty(), "{bad:?}");
}
