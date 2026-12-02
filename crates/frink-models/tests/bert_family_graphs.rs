//! The BERT-family encoders against llama.cpp's own pooled embedding,
//! on synthetic fixtures: `nomic-bert` and `jina-bert-v3`.
//!
//! # What these rows are
//!
//! `src/models/bert.cpp`'s graph serves several architectures, and the
//! ones frink builds differ from `bert` in two lines of it and
//! nothing else. `bert_gguf_loader::ENCODER_ARCHS` is the table:
//!
//! | arch | rotation | FFN |
//! |---|---|---|
//! | `bert` | learned position table | ungated GELU, both biases |
//! | `nomic-bert` | NEOX RoPE on Q/K | gated SiLU, no biases |
//! | `jina-bert-v3` | NEOX RoPE on Q/K | ungated GELU, both biases |
//!
//! `nomic-bert` differs from `bert` in exactly two lines:
//!
//!   * **RoPE on Q and K** (`:126-133`, NEOX by
//!     `llama_model_rope_type`), where `bert` adds a learned position
//!     table to the embeddings instead (`:90`, gated on
//!     `arch == LLM_ARCH_BERT`). A rotating file carries NO
//!     `position_embd`: measured, libllama's load log never names it
//!     for this architecture, and `bert_gguf_loader` refuses a
//!     rotating file that carries one rather than ignoring it.
//!   * **A gated SiLU FFN** (`:195-201`, the final `else`): `ffn_up`
//!     and `ffn_gate` with no biases, where `bert`'s is an ungated
//!     GELU with both.
//!
//! `bert_encoder::BertFfn` and `BertHparams::rope_theta` are those two
//! facts, read from the architecture at load through
//! `bert_gguf_loader::ENCODER_ARCHS` -- not from tensor presence,
//! because a `bert` file that happens to carry a gate would then run
//! gated here and ungated in llama.cpp.
//!
//! # Why a synthetic fixture and a committed golden
//!
//! `tests/bert_llama_cpp_parity.rs` is the same comparison against a
//! real 36 MB checkpoint and is `#[ignore]`d for that reason. This one
//! runs everywhere: the fixture is 200 KB of F32 in the repo and the
//! golden is what `tools/llama_logits.c --embed` printed for it,
//! through llama.cpp's own MEAN pooling.
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_nomic_bert_fixture.py \\
//!     crates/frink-models/tests/fixtures/nomic_bert_tiny.gguf
//! ./target/llama_logits --embed \\
//!     crates/frink-models/tests/fixtures/nomic_bert_tiny.gguf "hello world"
//! ```

use frink_models::EmbeddingModel;

/// llama.cpp's MEAN-pooled embedding for `"hello world"` on
/// `nomic_bert_tiny.gguf`, un-normalized.
const NOMIC_GOLDEN: [f32; 32] = [
    0.32203496,
    0.094738856,
    0.15048908,
    -2.599473,
    -0.01965915,
    0.050284006,
    -0.07553243,
    1.1371236,
    -0.49276054,
    2.3785453,
    -1.7580574,
    -1.7808867,
    -0.22742526,
    0.95305824,
    0.96586704,
    0.9628772,
    -1.3328176,
    -7.613376e-5,
    -0.2391939,
    -0.17906013,
    -0.021874283,
    0.053159736,
    1.3740788,
    0.74673474,
    0.09698177,
    -1.1268926,
    -0.6944245,
    0.31918457,
    0.4826784,
    0.8343228,
    2.8364878,
    -0.012536718,
];

/// llama.cpp's MEAN-pooled embedding for `"hello world"` on
/// `jina_bert_v3_tiny.gguf`, un-normalized.
const JINA_V3_GOLDEN: [f32; 32] = [
    -0.6757778,
    0.19491184,
    0.4746096,
    -2.4179258,
    -0.30152744,
    -0.31222665,
    0.12259121,
    -1.6278546,
    -0.6010872,
    0.21153238,
    2.518484,
    -1.4892426,
    -0.47877762,
    -0.28582966,
    0.9464592,
    1.0431132,
    -0.37875903,
    0.18415874,
    1.6076775,
    -2.4963226,
    -0.4424119,
    1.1081722,
    1.0131339,
    0.43423635,
    -0.16888338,
    0.31938046,
    -1.0034088,
    -0.060278386,
    1.110779,
    -0.7712584,
    -0.3838712,
    0.9604591,
];

/// llama.cpp's MEAN-pooled embedding for `"hello world"` on
/// `jina_bert_v2_tiny.gguf`, un-normalized.
const JINA_V2_GOLDEN: [f32; 32] = [
    0.2737626,
    -0.38324243,
    -0.8785163,
    1.4699984,
    1.116117,
    -0.31844926,
    -1.5792696,
    1.2065179,
    -0.8350591,
    -0.76631624,
    -0.24392352,
    -0.34792593,
    -0.010819614,
    -1.1325374,
    0.9683931,
    0.6345728,
    0.6993835,
    0.16513628,
    -1.0536662,
    0.7068303,
    -1.1807624,
    -1.0211216,
    -0.10050044,
    0.23026213,
    -2.387025,
    -0.0015956126,
    0.24642825,
    -0.28317115,
    -0.8053228,
    0.2152343,
    -0.81839234,
    -1.3327249,
];

/// llama.cpp's MEAN-pooled embedding for `"hello world"` on
/// `neo_bert_tiny.gguf`, un-normalized.
const NEO_BERT_GOLDEN: [f32; 32] = [
    -0.13763225,
    -0.30992135,
    0.57493836,
    0.48283783,
    -0.53193235,
    -0.3339786,
    0.38779753,
    -0.17767811,
    -0.22935882,
    -0.0018537045,
    -0.96299326,
    -0.66331613,
    0.49507675,
    0.3041772,
    -0.41868064,
    1.6480185,
    1.1931285,
    0.42389822,
    0.56558764,
    0.086868405,
    -0.18806025,
    -2.3326383,
    -0.22744644,
    -0.6069453,
    0.46352845,
    0.08802642,
    -0.789212,
    -0.40623206,
    -0.6168984,
    -1.0149221,
    -0.9339074,
    -0.33076647,
];

/// llama.cpp's MEAN-pooled embedding for `"hello world"` on
/// `eurobert_tiny.gguf`, un-normalized.
const EUROBERT_GOLDEN: [f32; 32] = [
    0.12993792,
    -0.18465121,
    0.07257344,
    0.90046215,
    -1.0929272,
    0.985735,
    0.17521207,
    -0.32577732,
    0.79398084,
    0.37338284,
    -1.8756309,
    -1.0205126,
    0.10238249,
    0.31509605,
    -0.1421409,
    1.3125892,
    0.24648683,
    0.54415256,
    -0.18921043,
    0.18059912,
    -0.52158296,
    -0.854462,
    1.733508,
    2.7180464,
    0.06803941,
    -0.53386545,
    -0.7434306,
    0.21014395,
    0.12039894,
    0.53113854,
    -0.82408154,
    0.41565123,
];

fn fixture_named(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn fixture() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/nomic_bert_tiny.gguf")
}

/// The whole row: RoPE on Q/K, the gated FFN, no position table, and
/// llama.cpp's pooling.
#[test]
fn nomic_bert_matches_llama_cpp_pooled_embedding() {
    let model = EmbeddingModel::from_gguf_path(fixture()).expect("load the nomic fixture");
    let ours = model.embed("hello world", false).expect("embed");
    assert_eq!(ours.len(), NOMIC_GOLDEN.len());
    let mut worst = 0.0f32;
    for (a, b) in ours.iter().zip(&NOMIC_GOLDEN) {
        worst = worst.max((a - b).abs());
    }
    // 5e-3, and the number comes from a bisection rather than from
    // widening until it passed. On this f32 fixture the two engines
    // agree EXACTLY (to six decimals, every element) when the
    // attention output is switched off -- `attn_output.weight = 0`,
    // which leaves the embedding path, both LayerNorms and the gated
    // FFN -- and differ by about 3e-4 per element when it is on. The
    // residual is therefore inside the attention block and not in
    // anything this row added; it survives setting `attn_q.weight = 0`
    // (a uniform softmax, so no Q.K product at all) and is unchanged
    // by rounding K and V to f16 the way a reference that casts them
    // would, so the two obvious explanations are measured and
    // eliminated rather than assumed. `tests/bert_llama_cpp_parity.rs`
    // sees the same magnitude on a real checkpoint and attributes it
    // to Q8_0 activation quantization; this fixture is f32, so that
    // explanation does not cover it and the question is recorded here
    // rather than answered.
    assert!(worst < 5e-3, "max |frink - llama.cpp| = {worst}");
}

/// `jina-bert-v3` is the third architecture on this graph, and it is
/// the OTHER combination: `nomic-bert`'s rotation with `bert`'s
/// ungated GELU FFN.
///
/// Its own tensor loader (`jina-bert-v3.cpp:25-43`) creates no
/// position table and no QK-norm tensors, so the two branches of the
/// shared graph that could have differed are settled by what the file
/// holds -- which is why the row cost one line of
/// `bert_gguf_loader::ENCODER_ARCHS` and a fixture.
#[test]
fn jina_bert_v3_matches_llama_cpp_pooled_embedding() {
    let model = EmbeddingModel::from_gguf_path(fixture_named("jina_bert_v3_tiny.gguf"))
        .expect("load the jina-bert-v3 fixture");
    let hp = model.hparams().expect("a BERT-family encoder");
    assert_eq!(hp.arch, "jina-bert-v3");
    assert_eq!(hp.rope_theta, Some(1000.0), "it rotates");
    assert_eq!(
        hp.ffn,
        frink_models::bert_encoder::BertFfn::GeluSeq,
        "bert.cpp:179-187 includes JINA_BERT_V3 in the ungated GELU arm"
    );
    let ours = model.embed("hello world", false).expect("embed");
    let mut worst = 0.0f32;
    for (a, b) in ours.iter().zip(&JINA_V3_GOLDEN) {
        worst = worst.max((a - b).abs());
    }
    // Wider than the gated row's line for a reason that is measured
    // elsewhere in this tree: this FFN is GELU, and llama.cpp computes
    // GELU from a 65536-entry f16 table
    // (`tests/proj_bias_graphs.rs` carries the same class at 1e-2).
    assert!(worst < 1e-2, "max |frink - llama.cpp| = {worst}");
}

/// `jina-bert-v2` is the row on this graph whose position is neither a
/// table nor a rotation.
///
/// `jina-bert-v2.cpp:5` sets `f_max_alibi_bias = 8.0f` as a LITERAL
/// and `bert.cpp:78-80` builds no `inp_pos` for it, so ALiBi is the
/// only place position enters -- and it is SYMMETRIC here, because
/// `llama-graph.cpp:442` fills a non-causal model's mask with
/// `-|p0 - p1|` where the decoder's is `p_key - p_query`.
///
/// The fixture also carries the two optional norms upstream creates
/// for this architecture and no other on the graph (the whole-
/// projection QK LayerNorm at `bert.cpp:109-123` and the second
/// attention norm at `:156-159`), and the FUSED GEGLU spelling: one
/// `2 * n_ff`-wide `ffn_up` whose first half is the gate.
#[test]
fn jina_bert_v2_matches_llama_cpp_pooled_embedding() {
    let model = EmbeddingModel::from_gguf_path(fixture_named("jina_bert_v2_tiny.gguf"))
        .expect("load the jina-bert-v2 fixture");
    let hp = model.hparams().expect("a BERT-family encoder");
    assert_eq!(hp.arch, "jina-bert-v2");
    assert_eq!(hp.rope_theta, None, "no rotation");
    assert_eq!(
        hp.ffn,
        frink_models::bert_encoder::BertFfn::GegluFusedUp,
        "no ffn_gate tensor, so the gate is fused into ffn_up"
    );
    let slopes = hp.alibi_slopes.as_ref().expect("alibi at a literal 8.0");
    assert_eq!(slopes.len(), 4);
    assert!(slopes[0] > slopes[3], "the slopes decrease per head");

    let ours = model.embed("hello world", false).expect("embed");
    let mut worst = 0.0f32;
    for (a, b) in ours.iter().zip(&JINA_V2_GOLDEN) {
        worst = worst.max((a - b).abs());
    }
    // GELU again, so the GELU-table line rather than the gated row's.
    assert!(worst < 1e-2, "max |frink - llama.cpp| = {worst}");
}

/// The PRE-NORM pair: `neo-bert` and `eurobert` are one topology with
/// three columns between them.
///
/// `neo-bert.cpp:59-118` and `eurobert.cpp:55-114` are the same shape
/// -- RMSNorm BEFORE each block, a bare residual after it, and one
/// final norm where the post-norm rows have one after every add. What
/// differs is the QKV spelling (fused for `neo-bert`, split for
/// `eurobert`), the FFN's (a `2 * n_ff`-wide `ffn_up` against a
/// separate `ffn_gate`), the rotation (NORM against NEOX) and the
/// tensor the final norm is stored under (`enc.output_norm` against
/// `output_norm`). `bert_gguf_loader::EncoderSpec` is those columns.
#[test]
fn the_pre_norm_encoders_match_llama_cpp() {
    for (file, arch, golden) in [
        ("neo_bert_tiny.gguf", "neo-bert", &NEO_BERT_GOLDEN),
        ("eurobert_tiny.gguf", "eurobert", &EUROBERT_GOLDEN),
    ] {
        let model = EmbeddingModel::from_gguf_path(fixture_named(file))
            .unwrap_or_else(|e| panic!("load {arch}: {e}"));
        let hp = model.hparams().expect("a BERT-family encoder");
        assert_eq!(hp.arch, arch);
        assert_eq!(
            hp.topology,
            frink_models::bert_encoder::BertTopology::PreNormRms
        );
        assert_eq!(
            hp.rope_interleaved,
            arch == "neo-bert",
            "llama_model_rope_type answers NORM for neo-bert and NEOX for eurobert"
        );
        let ours = model.embed("hello world", false).expect("embed");
        let mut worst = 0.0f32;
        for (a, b) in ours.iter().zip(golden.iter()) {
            worst = worst.max((a - b).abs());
        }
        assert!(worst < 5e-3, "{arch}: max |frink - llama.cpp| = {worst}");
    }
}

/// The two facts reached the encoder, and they came from the
/// ARCHITECTURE rather than from which tensors happen to be present.
#[test]
fn the_rotation_and_the_gate_are_read_from_the_architecture() {
    let model = EmbeddingModel::from_gguf_path(fixture()).expect("load the nomic fixture");
    let hp = model.hparams().expect("a BERT-family encoder");
    assert_eq!(hp.arch, "nomic-bert");
    assert_eq!(hp.rope_theta, Some(1000.0), "bert.cpp:126-133 rotates");
    assert_eq!(hp.rope_dim, 8, "the whole head");
    assert_eq!(
        hp.ffn,
        frink_models::bert_encoder::BertFfn::SwigluPar,
        "bert.cpp:195-201 is the gated SiLU"
    );
}
