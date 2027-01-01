//! A launch the device gives up on leaves the K/V rows and the convolution's
//! history as they were, so the host can answer, or the same launch again.

use std::sync::Arc;

use crate::attn::{
    launch_decode_dense_stack, AttnExtras, AttnMixer, Beside, DenseFfnMetal, DenseLayerMetal,
    LayerKv, LayerRope, MetalKvBuffers, MetalRope, MetalRopeLayout, ShortConvMixer, TokenMixer,
};
use crate::gdn_prefill::{PrefillFfn, PrefillFfnBlock, RunOptions, RunResidual};
use crate::gdn_prefill_attn::{PrefillAttnBlock, PrefillAttnLayer};
use crate::glu::GluMetal;
use crate::gpu::{f32_mul_mm_sg_launch, MatvecLaunch, MetalError, MulMmSgLaunch};
use crate::prefill_run::{launch_prefill_run, PrefillRunLayer};
use crate::residual::ResidualScales;
use crate::shortconv::ConvWindows;
use crate::ssm_prefill::{PrefillBeside, PrefillConvBlock, PrefillConvState};
use crate::timing::FAIL_NEXT;

const N: usize = 64;
const HEADS: usize = 2;
const HEAD_DIM: usize = 32;
const TAPS: usize = 3;
const EPS: f32 = 1e-5;

fn wave(n: usize, seed: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32 + seed) * 0.37).sin() * 0.3)
        .collect()
}

/// One layer: attention over every head's own K/V, a convolution beside it,
/// and an FFN. Every matrix is `[N][N]` but the convolution's input.
struct Layer {
    norm: Arc<[f32]>,
    square: [Vec<f32>; 7],
    conv_in: Vec<f32>,
    conv_out: Vec<f32>,
    taps: Arc<[f32]>,
    mix: Arc<[f32]>,
}

impl Layer {
    fn new() -> Self {
        Self {
            norm: wave(N, 1.0).iter().map(|x| 1.0 + x).collect(),
            square: std::array::from_fn(|i| wave(N * N, 10.0 * i as f32)),
            conv_in: wave(3 * N * N, 80.0),
            conv_out: wave(N * N, 90.0),
            taps: wave(N * TAPS, 100.0).into(),
            mix: wave(N, 110.0).into(),
        }
    }
}

fn gemm(m: &[f32]) -> MulMmSgLaunch<'_> {
    f32_mul_mm_sg_launch(m, m.len() / N, N, false).expect("an f32 GEMM")
}

fn matvec(m: &[f32]) -> MatvecLaunch<'_> {
    let (kernel_src, fn_name, block_bytes, block_elems, rows_per_tg) =
        crate::gpu::matvec_launch_meta("F32").expect("an f32 matvec");
    MatvecLaunch {
        kernel_src,
        fn_name,
        block_bytes,
        block_elems,
        weights: crate::host_copy::bytes_of(m),
        rows: m.len() / N,
        row_bytes: N * 4,
        rows_per_tg,
        scale: None,
    }
}

fn rope() -> (MetalRope, Option<LayerRope<'static>>) {
    let layer = LayerRope {
        theta: 10_000.0,
        freq_factors: None,
        attn_factor: None,
    };
    (MetalRope::new(MetalRopeLayout::Neox), Some(layer))
}

fn kv() -> MetalKvBuffers {
    MetalKvBuffers::with_capacity(HEADS, HEAD_DIM, 16).expect("a cache")
}

fn is_failure<T>(r: &Result<T, MetalError>) -> bool {
    matches!(r, Err(MetalError::CommandFailed))
}

/// The batch's answer, and the history rows it handed back.
fn prefill(w: &Layer, kv: &mut MetalKvBuffers) -> (Result<Vec<f32>, MetalError>, Vec<f32>) {
    let (rope, layer_rope) = rope();
    let [q, k, v, o, gate, up, down] = w.square.each_ref().map(|m| gemm(m));
    let window = wave((TAPS - 1) * N, 120.0);
    let mut rows_out = Vec::new();
    let layer = PrefillRunLayer::Parallel(
        PrefillAttnLayer {
            attn_norm: &w.norm,
            block: PrefillAttnBlock {
                eps: EPS,
                fold_x: None,
                q,
                k,
                v,
                n_heads: HEADS,
                q_gate: false,
                value_anchor: None,
                window: None,
                extras: AttnExtras::default(),
                rope,
                layer_rope,
                o_proj: o,
                fold_branch: None,
            },
            ffn: PrefillFfn {
                norm: &w.norm,
                post: Default::default(),
                block: PrefillFfnBlock {
                    gate,
                    up,
                    down,
                    fold_x: None,
                    fold_act: None,
                    act: GluMetal::Swiglu,
                    routed: None,
                },
            },
        },
        PrefillBeside::ShortConv(
            PrefillConvBlock {
                in_proj: gemm(&w.conv_in),
                taps: &w.taps,
                l_cache: TAPS,
                out_proj: gemm(&w.conv_out),
            },
            &w.mix,
            PrefillConvState {
                window: &window,
                bx_out: Box::new(|bx: &[f32]| rows_out.extend_from_slice(bx)),
            },
        ),
        kv,
    );
    // SAFETY: no recurrent state is handed over by pointer.
    let out = unsafe {
        launch_prefill_run(
            &wave(5 * N, 130.0),
            5,
            0,
            None,
            &mut [layer],
            RunOptions {
                residual: RunResidual::Every(ResidualScales::default()),
            },
        )
    };
    (out, rows_out)
}

#[test]
#[ignore = "needs a real Metal GPU"]
fn a_batch_the_device_gave_up_on_leaves_rows_and_history() {
    let w = Layer::new();
    let (mut kv, mut clean) = (kv(), kv());
    FAIL_NEXT.set(true);
    let (failed, rows) = prefill(&w, &mut kv);
    assert!(is_failure(&failed), "{failed:?}");
    assert!(rows.is_empty(), "history was handed back");
    assert_eq!(kv.seq_len, 0);
    let (again, want) = (prefill(&w, &mut kv), prefill(&w, &mut clean));
    assert_eq!((kv.seq_len, again.1.len()), (5, 5 * N));
    assert_eq!(again.0.unwrap(), want.0.unwrap());
    assert_eq!(again.1, want.1);
}

fn token(
    w: &Layer,
    kv: &mut [MetalKvBuffers],
    windows: &ConvWindows,
    pos: usize,
) -> Result<Vec<f32>, MetalError> {
    let (rope, layer_rope) = rope();
    let [q, k, v, o, gate, up, down] = w.square.each_ref().map(|m| matvec(m));
    let layer = DenseLayerMetal {
        attn_norm_w: &w.norm,
        mixer: TokenMixer::Parallel(
            AttnMixer {
                q,
                kv: LayerKv::Own { k, v, slot: 0 },
                o,
                extras: AttnExtras::default(),
                rope: layer_rope,
                window: None,
                value_anchor: None,
            },
            Beside::ShortConv(
                ShortConvMixer {
                    in_proj: matvec(&w.conv_in),
                    taps: &w.taps,
                    out_proj: matvec(&w.conv_out),
                    windows,
                    window: 0,
                },
                &w.mix,
            ),
        ),
        ffn: Some(DenseFfnMetal {
            norm_w: &w.norm,
            gate,
            up,
            down,
        }),
        post_attn_norm: None,
        post_ffn_norm: None,
        per_layer: None,
        out_scale: None,
        streams: None,
        residual: Default::default(),
    };
    launch_decode_dense_stack(
        &wave(N, 140.0 + pos as f32),
        &[layer],
        kv,
        HEADS,
        rope,
        pos,
        EPS,
        None,
        None,
        false,
        None,
        GluMetal::Swiglu,
        None,
        None,
    )
}

#[test]
#[ignore = "needs a real Metal GPU"]
fn a_token_the_device_gave_up_on_leaves_rows_and_history() {
    let w = Layer::new();
    let run = |fail: bool| {
        let mut windows = ConvWindows::new(1, N, TAPS).expect("a window");
        let mut kv = [kv()];
        let mut history = wave((TAPS - 1) * N, 120.0);
        let mut out = Vec::new();
        for pos in 0..4 {
            windows.history_mut(0).copy_from_slice(&history);
            if fail {
                FAIL_NEXT.set(true);
                let failed = token(&w, &mut kv, &windows, pos);
                assert!(is_failure(&failed), "{failed:?}");
                assert_eq!(kv[0].seq_len, pos);
                assert_eq!(windows.history_mut(0), &history[..]);
            }
            out.extend(token(&w, &mut kv, &windows, pos).expect("the token"));
            assert_eq!(kv[0].seq_len, pos + 1);
            history.drain(..N);
            history.extend_from_slice(windows.newest(0));
        }
        out
    };
    assert_eq!(run(true), run(false));
}
