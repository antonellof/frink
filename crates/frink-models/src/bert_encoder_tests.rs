//! [`super`]'s graph against an f64 transcription, and its inputs.

use super::*;
use frink_core::tensor::Tensor;

/// Deterministic pseudo-random weights: a small LCG, so the fixture
/// is reproducible without pulling in a dependency.
struct Lcg(u64);
impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((self.0 >> 33) as f32 / (1u64 << 31) as f32) - 0.5
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next_f32()).collect()
    }
    fn matrix(&mut self, rows: usize, cols: usize) -> WeightMatrix {
        WeightMatrix::F32(Tensor::new(self.vec(rows * cols), vec![rows, cols]))
    }
}

const D: usize = 8;
const FF: usize = 16;
const HEADS: usize = 2;
const VOCAB: usize = 20;
const CTX: usize = 12;
const EPS: f32 = 1e-12;

fn fixture(n_layer: usize) -> BertEncoder {
    let mut r = Lcg(0x5EED);
    let tok_embd = r.matrix(VOCAB, D);
    let pos_embd = r.matrix(CTX, D);
    // Two rows, like every real BERT: "Sentence A" and "Sentence B".
    let type_embd = Some(vec![r.vec(D), r.vec(D)]);
    let tok_norm_w = r.vec(D);
    let tok_norm_b = r.vec(D);
    let layers = (0..n_layer)
        .map(|_| BertLayer {
            qk_norm: None,
            attn_norm_2: None,
            pre_attn_norm: None,
            pre_ffn_norm: None,
            wq: r.matrix(D, D),
            bq: Some(r.vec(D)),
            wk: r.matrix(D, D),
            bk: Some(r.vec(D)),
            wv: r.matrix(D, D),
            bv: Some(r.vec(D)),
            wo: r.matrix(D, D),
            bo: Some(r.vec(D)),
            attn_out_norm_w: Some(r.vec(D)),
            attn_out_norm_b: Some(r.vec(D)),
            ffn: LayerFfn::Dense(DenseFfn {
                up: r.matrix(FF, D),
                up_b: Some(r.vec(FF)),
                gate: None,
                down: r.matrix(D, FF),
                down_b: Some(r.vec(D)),
            }),
            layer_out_norm_w: Some(r.vec(D)),
            layer_out_norm_b: Some(r.vec(D)),
        })
        .collect();
    BertEncoder {
        hp: BertHparams {
            topology: BertTopology::PostNormLayerNorm,
            rope_interleaved: false,
            alibi_slopes: None,
            rope_theta: None,
            rope_dim: 0,
            ffn: BertFfn::GeluSeq,
            arch: "bert".into(),
            n_layer,
            n_embd: D,
            n_ff: FF,
            n_head: HEADS,
            n_head_kv: HEADS,
            n_ctx_train: CTX,
            n_token_types: 2,
            layer_norm_eps: EPS,
            pooling: PoolingType::Cls,
            sliding: None,
            expert_layers: None,
            specials: TextSpecials::WordPiece { cls: 1, sep: 2 },
        },
        tok_embd,
        type_embd,
        pos_embd: Some(pos_embd),
        tok_norm_w: Some(tok_norm_w),
        tok_norm_b: Some(tok_norm_b),
        final_norm: None,
        layers,
    }
}

/// An f64 transcription of the graph in the module docs, written
/// the slowest possible way: no `apply_batch`, no shared buffers,
/// one scalar loop per matrix element. It exists to disagree with
/// [`BertEncoder::encode`] if the fast path transposes a matrix,
/// drops a bias, norms the wrong residual, reuses a buffer it
/// should not, or reads the wrong row of the token-type table.
fn reference_forward(m: &BertEncoder, tokens: &[u32], segments: &[u32]) -> Vec<f64> {
    let d = m.hp.n_embd;
    let n = tokens.len();
    let hd = m.hp.head_dim();

    let dense = |w: &WeightMatrix| -> Vec<Vec<f64>> {
        (0..w.rows())
            .map(|r| w.dequant_row(r).iter().map(|&v| v as f64).collect())
            .collect()
    };
    // The graph's cast of K and V before its flash attention (#974).
    let half = |x: Vec<f64>| -> Vec<f64> {
        let cast = |v: f64| half::f16::from_f32(v as f32).to_f64();
        x.into_iter().map(cast).collect()
    };
    let matvec = |w: &Vec<Vec<f64>>, x: &[f64]| -> Vec<f64> {
        w.iter()
            .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    };
    let ln = |x: &[f64], wt: &[f32], b: &[f32]| -> Vec<f64> {
        let mean = x.iter().sum::<f64>() / x.len() as f64;
        let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / x.len() as f64;
        let inv = 1.0 / (var + m.hp.layer_norm_eps as f64).sqrt();
        x.iter()
            .zip(wt)
            .zip(b)
            .map(|((v, w), bb)| (v - mean) * inv * (*w as f64) + (*bb as f64))
            .collect()
    };

    let mut h: Vec<Vec<f64>> = tokens
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            let tok = m.tok_embd.dequant_row(t as usize);
            let pos = m
                .pos_embd
                .as_ref()
                .expect("the reference model has a table")
                .dequant_row(i);
            let ty = m
                .type_embd
                .as_ref()
                .map(|t| t[segments[i] as usize].clone())
                .unwrap_or_else(|| vec![0.0; d]);
            let row: Vec<f64> = (0..d)
                .map(|j| tok[j] as f64 + pos[j] as f64 + ty[j] as f64)
                .collect();
            // The naive reference covers the POST-norm topology,
            // which is the one it was written for; a pre-norm
            // model has no embedding norm at all.
            let (tw, tb) = (
                m.tok_norm_w.as_ref().expect("post-norm reference"),
                m.tok_norm_b.as_ref().expect("post-norm reference"),
            );
            ln(&row, tw, tb)
        })
        .collect();

    for layer in &m.layers {
        let (wq, wk, wv, wo) = (
            dense(&layer.wq),
            dense(&layer.wk),
            dense(&layer.wv),
            dense(&layer.wo),
        );
        let LayerFfn::Dense(ffn) = &layer.ffn else {
            unreachable!()
        };
        let (wu, wd) = (dense(&ffn.up), dense(&ffn.down));
        let bias = |v: &mut Vec<f64>, b: &Option<Vec<f32>>| {
            if let Some(b) = b {
                for (x, bb) in v.iter_mut().zip(b) {
                    *x += *bb as f64;
                }
            }
        };
        let mut q = Vec::new();
        let mut k = Vec::new();
        let mut v = Vec::new();
        for row in &h {
            let mut a = matvec(&wq, row);
            bias(&mut a, &layer.bq);
            q.push(a);
            let mut a = matvec(&wk, row);
            bias(&mut a, &layer.bk);
            k.push(half(a));
            let mut a = matvec(&wv, row);
            bias(&mut a, &layer.bv);
            v.push(half(a));
        }
        let mut attn = vec![vec![0.0f64; d]; n];
        for head in 0..m.hp.n_head {
            let off = head * hd;
            for i in 0..n {
                let raw: Vec<f64> = (0..n)
                    .map(|j| {
                        (0..hd).map(|c| q[i][off + c] * k[j][off + c]).sum::<f64>()
                            / (hd as f64).sqrt()
                    })
                    .collect();
                let mx = raw.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let ex: Vec<f64> = raw.iter().map(|s| (s - mx).exp()).collect();
                let sum: f64 = ex.iter().sum();
                for j in 0..n {
                    let p = ex[j] / sum;
                    for c in 0..hd {
                        attn[i][off + c] += p * v[j][off + c];
                    }
                }
            }
        }
        let mut next = Vec::new();
        for i in 0..n {
            let mut o = matvec(&wo, &attn[i]);
            bias(&mut o, &layer.bo);
            for (x, hv) in o.iter_mut().zip(&h[i]) {
                *x += hv;
            }
            let x = ln(
                &o,
                layer.attn_out_norm_w.as_ref().expect("post-norm reference"),
                layer.attn_out_norm_b.as_ref().expect("post-norm reference"),
            );
            let mut up = matvec(&wu, &x);
            bias(&mut up, &ffn.up_b);
            let act: Vec<f64> = up
                .iter()
                .map(|&u| {
                    // ggml's table, held to libggml on its own.
                    f64::from(frink_core::ggml_gelu::GeluTable::host().at(u as f32))
                })
                .collect();
            let mut down = matvec(&wd, &act);
            bias(&mut down, &ffn.down_b);
            for (dv, xv) in down.iter_mut().zip(&x) {
                *dv += xv;
            }
            next.push(ln(
                &down,
                layer
                    .layer_out_norm_w
                    .as_ref()
                    .expect("post-norm reference"),
                layer
                    .layer_out_norm_b
                    .as_ref()
                    .expect("post-norm reference"),
            ));
        }
        h = next;
    }
    h.into_iter().flatten().collect()
}

#[test]
fn matches_an_independent_f64_transcription_of_the_graph() {
    let m = fixture(3);
    let tokens = [1u32, 7, 13, 4, 9, 2];
    let got = m.encode_tokens(&tokens).unwrap();
    let want = reference_forward(&m, &tokens, &[0; 6]);
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (*g as f64 - w).abs() < 2e-4,
            "element {i}: {g} vs reference {w}"
        );
    }
}

/// The same transcription, driven with a real `0 0 0 1 1 1` split.
/// The point is not that segments *do something* — it is that the
/// fast path reads the SAME row the reference does at every
/// position, so an off-by-one on the boundary or a table indexed
/// with the token id would show up here.
#[test]
fn the_segment_id_selects_the_token_type_row_at_every_position() {
    let m = fixture(3);
    let tokens = [1u32, 7, 13, 4, 9, 2];
    let segments = [0u32, 0, 0, 1, 1, 1];
    let got = m.encode(&tokens, Some(&segments)).unwrap();
    let want = reference_forward(&m, &tokens, &segments);
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (*g as f64 - w).abs() < 2e-4,
            "element {i}: {g} vs reference {w}"
        );
    }
    // And it is genuinely a different graph from the all-zeros one,
    // which is the whole of issue #44: scoring the second half as
    // "Sentence A" is not a rounding difference.
    let all_zero = m.encode_tokens(&tokens).unwrap();
    let moved: f32 = all_zero
        .iter()
        .zip(&got)
        .map(|(x, y)| (x - y).abs())
        .sum::<f32>();
    assert!(moved > 1e-3, "segment 1 changed nothing ({moved})");
}

/// A segment id with no row, and a segment list that is not one per
/// token, are refusals rather than a panic or a silently wrong row.
#[test]
fn a_segment_id_off_the_table_and_a_ragged_segment_list_are_refused() {
    let m = fixture(1);
    assert!(matches!(
        m.encode(&[1, 7, 2], Some(&[0, 2, 0])),
        Err(EncodeError::SegmentOutOfRange { id: 2, pos: 1, .. })
    ));
    assert!(matches!(
        m.encode(&[1, 7, 2], Some(&[0, 0])),
        Err(EncodeError::RaggedSegments {
            tokens: 3,
            segments: 2
        })
    ));
}

/// The property that makes this an encoder. Row 0's output must
/// change when the *last* token changes; under a causal mask it
/// could not, because position 0 would attend only to itself.
#[test]
fn attention_is_bidirectional_not_causal() {
    let m = fixture(2);
    let a = m.encode_tokens(&[5u32, 6, 7, 8]).unwrap();
    let b = m.encode_tokens(&[5u32, 6, 7, 19]).unwrap();
    let moved: f32 = a[..D].iter().zip(&b[..D]).map(|(x, y)| (x - y).abs()).sum();
    assert!(
        moved > 1e-3,
        "row 0 barely moved ({moved}) when the last token changed — \
         attention is behaving causally"
    );
}

/// Position is a learned table lookup, so the same token at a
/// different index must land somewhere else.
#[test]
fn position_embeddings_make_the_same_token_differ_by_index() {
    let m = fixture(1);
    let out = m.encode_tokens(&[11u32, 11]).unwrap();
    let delta: f32 = out[..D]
        .iter()
        .zip(&out[D..2 * D])
        .map(|(x, y)| (x - y).abs())
        .sum();
    assert!(
        delta > 1e-3,
        "identical tokens gave identical rows: {delta}"
    );
}

/// The graph ends on a LayerNorm: with unit weight and zero bias
/// each output row is mean-zero and unit-variance. An RMSNorm in
/// that slot would leave the mean wherever it was.
#[test]
fn the_last_op_is_a_mean_subtracting_layer_norm() {
    let mut m = fixture(2);
    let last = m.layers.last_mut().unwrap();
    last.layer_out_norm_w = Some(vec![1.0; D]);
    last.layer_out_norm_b = Some(vec![0.0; D]);
    let out = m.encode_tokens(&[3u32, 4, 5]).unwrap();
    for row in out.as_chunks::<D>().0 {
        let mean: f32 = row.iter().sum::<f32>() / D as f32;
        let var: f32 = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / D as f32;
        assert!(mean.abs() < 1e-4, "row mean {mean} is not zero");
        assert!((var - 1.0).abs() < 1e-3, "row variance {var} is not one");
    }
}

#[test]
fn refuses_an_empty_sequence_and_one_past_the_position_table() {
    let m = fixture(1);
    assert!(matches!(
        m.encode_tokens(&[]),
        Err(EncodeError::EmptySequence)
    ));
    let long: Vec<u32> = (0..CTX as u32 + 1).map(|i| i % VOCAB as u32).collect();
    let err = m.encode_tokens(&long).unwrap_err();
    assert!(matches!(err, EncodeError::TooLong { got, max, .. } if got == CTX + 1 && max == CTX));
    assert!(matches!(
        m.encode_tokens(&[VOCAB as u32]),
        Err(EncodeError::TokenOutOfRange { .. })
    ));
}

#[test]
fn wrap_special_brackets_the_pieces_with_cls_and_sep() {
    let m = fixture(1);
    assert_eq!(m.wrap_special(&[7, 8]), vec![1, 7, 8, 2]);
    assert_eq!(m.wrap_special(&[]), vec![1, 2]);
}

/// The cross-encoder input is `[CLS] a [SEP] b [SEP]` with segments
/// `0 0 0 0 1 1` — the boundary between the two halves is the whole
/// reason a reranker scores differently from an embedding model.
/// Concatenating without it, dropping the trailing `[SEP]`, or
/// leaving every segment at 0, produces a perfectly plausible
/// ranking that is not the model's, so both vectors are asserted
/// exactly rather than by length.
///
/// The first `[SEP]` belongs to segment 0, which is what
/// HuggingFace's `tokenizer(query, document)` emits: an off-by-one
/// there is a one-position difference that no shape check catches.
#[test]
fn the_pair_form_separates_the_two_halves_and_labels_each_one() {
    let m = fixture(1);
    let pair = m.wrap_special_pair(&[7, 8], &[9]).unwrap();
    assert_eq!(pair.tokens, vec![1, 7, 8, 2, 9, 2]);
    assert_eq!(pair.segments, vec![0, 0, 0, 0, 1, 1]);
    // An empty half is still a half: the boundary stays.
    let empty = m.wrap_special_pair(&[], &[]).unwrap();
    assert_eq!(empty.tokens, vec![1, 2, 2]);
    assert_eq!(empty.segments, vec![0, 0, 1]);
    // And it is NOT the single-sequence form of the two texts run
    // together, which is what a defaulted implementation would give.
    assert_ne!(pair.tokens, m.wrap_special(&[7, 8, 9]));
}

/// A checkpoint with no "Sentence B" row cannot express a pair, and
/// [`crate::EmbeddingModel`] refuses one at load. This is the value
/// that refusal reads.
#[test]
fn n_segments_is_the_height_of_the_token_type_table() {
    let mut m = fixture(1);
    assert_eq!(m.n_segments(), 2);
    m.type_embd = Some(vec![vec![0.0; D]]);
    assert_eq!(m.n_segments(), 1);
    m.type_embd = None;
    assert_eq!(m.n_segments(), 1);
}

/// `embed_tokens` must return the CLS row of the hidden states this
/// checkpoint's `pooling_type` names, not the mean and not the last.
#[test]
fn embed_tokens_pools_the_way_the_hparams_say() {
    let m = fixture(2);
    let tokens = [1u32, 9, 4, 2];
    let hidden = m.encode_tokens(&tokens).unwrap();
    assert_eq!(m.embed_tokens(&tokens).unwrap(), hidden[..D].to_vec());
}
