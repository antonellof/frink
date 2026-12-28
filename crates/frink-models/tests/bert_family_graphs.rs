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
//!     crates/frink-models/tests/fixtures/nomic_bert_tiny.gguf "[MASK] [PAD] [MASK] [SEP]"
//! ```

use frink_models::EmbeddingModel;

/// The suite's line for a graph against its golden (`common::GRAPH_TOL`).
///
/// libllama rounds to f16 in two places on these graphs: K and V before
/// its flash attention, and the input of the GELU table (`jina-bert-v2`
/// and `v3`). A value next to the middle of two f16 values becomes the
/// other one when its last bit differs. On "hello world" that parts
/// libllama's own arm64 builds by 1.5e-4 (`nomic`), 1.0e-4 (`jina-v3`) and
/// 5.4e-5 (`neo-bert`), so those three take another text, on which the
/// native and the portable arm64 build and CI's x86 one agree within
/// 1e-6. For `jina-v3` one GELU input decided it: 0.941162 is a tie on
/// "[MASK] [SEP] [PAD]", where x86 parts from both arm64 builds by 2.6e-4.
/// frink has a native arm64 libllama's bits on all five fixtures (#974).
const GRAPH_TOL: f32 = 3e-5;

/// Embeds `text` and holds every element to libllama's.
fn assert_matches(model: &EmbeddingModel, text: &str, golden: &[f32]) {
    let ours = model.embed(text, false).expect("embed");
    assert_eq!(ours.len(), golden.len());
    let worst = ours
        .iter()
        .zip(golden)
        .fold(0.0f32, |w, (a, b)| w.max((a - b).abs()));
    assert!(
        worst < GRAPH_TOL,
        "{}: max |frink - llama.cpp| = {worst}",
        model.architecture()
    );
}

/// llama.cpp's MEAN-pooled embedding for `"[MASK] [PAD] [MASK] [SEP]"` on
/// `nomic_bert_tiny.gguf`, un-normalized.
const NOMIC_GOLDEN: [f32; 32] = [
    -0.36880794,
    0.10030414,
    0.20596962,
    -1.2354345,
    -0.39897618,
    0.8816718,
    -0.86577386,
    1.7334951,
    -0.63126445,
    2.2215636,
    -0.38015243,
    -1.8709334,
    -0.6182347,
    2.3178153,
    -0.048064347,
    0.5662574,
    -0.6785047,
    0.15259166,
    -0.3738704,
    -0.7670348,
    -0.19346133,
    -0.3691295,
    1.8454697,
    0.79343534,
    0.75845546,
    -2.0952213,
    -0.36670142,
    -0.3150783,
    0.23358232,
    1.4648986,
    1.3804672,
    0.16136414,
];

/// llama.cpp's MEAN-pooled embedding for `"[CLS] [PAD] [PAD]"` on
/// `jina_bert_v3_tiny.gguf`, un-normalized.
const JINA_V3_GOLDEN: [f32; 32] = [
    -0.9989797,
    0.0115849115,
    1.027568,
    -2.0330136,
    -1.2705748,
    -0.6639246,
    0.6482739,
    -2.065219,
    -0.41617003,
    0.6895279,
    1.8398246,
    -0.4924878,
    -0.54907024,
    -0.9747873,
    0.37040412,
    1.8660762,
    0.09076576,
    0.23934427,
    0.5838298,
    -2.8107972,
    0.570212,
    2.168852,
    0.36203638,
    0.477716,
    0.122165516,
    -0.19916582,
    -0.34076798,
    -0.7343874,
    0.24314024,
    -0.3577256,
    -0.16947366,
    1.5980852,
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

/// llama.cpp's MEAN-pooled embedding for `"hello hello [PAD]"` on
/// `neo_bert_tiny.gguf`, un-normalized.
const NEO_BERT_GOLDEN: [f32; 32] = [
    -0.4334421,
    -0.43806392,
    0.5730997,
    0.7391077,
    0.020133361,
    0.09328494,
    0.29201037,
    -0.37920398,
    -0.25845304,
    0.56929874,
    -1.1100215,
    -0.12932506,
    0.80039346,
    0.41507807,
    -0.40805876,
    1.2482945,
    1.4120915,
    0.29326254,
    0.5783835,
    -0.32111192,
    -0.22701739,
    -2.8884861,
    -0.09490758,
    -0.5017764,
    -0.3003557,
    -0.087410435,
    -0.94226813,
    -0.04025056,
    -0.79279345,
    -0.84465677,
    -0.39650145,
    0.15737459,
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
    assert_matches(&model, "[MASK] [PAD] [MASK] [SEP]", &NOMIC_GOLDEN);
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
    assert_matches(&model, "[CLS] [PAD] [PAD]", &JINA_V3_GOLDEN);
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

    assert_matches(&model, "hello world", &JINA_V2_GOLDEN);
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
    for (file, arch, text, golden) in [
        (
            "neo_bert_tiny.gguf",
            "neo-bert",
            "hello hello [PAD]",
            &NEO_BERT_GOLDEN,
        ),
        (
            "eurobert_tiny.gguf",
            "eurobert",
            "hello world",
            &EUROBERT_GOLDEN,
        ),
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
        assert_matches(&model, text, golden);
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
