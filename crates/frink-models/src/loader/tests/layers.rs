//! Per-layer facts the config resolves: which layers slide, the MTP
//! trunk, a per-layer expert count, and the window-with-scaling refusal.

use super::*;

/// An ARRAY-valued `sliding_window_pattern` is the layout on a graph
/// that calls `load_swa_pattern` (`llama-model.cpp:3952-3959`: the
/// array first, then the scalar, then the seed). `plamo3.cpp:9` is one
/// of them, so a file whose array disagrees with the seeded 8 runs the
/// array (#420), and the scalar spelling of the same key overrides the
/// seed as a period.
#[test]
fn an_array_valued_sliding_window_pattern_is_honoured_where_llama_cpp_honours_it() {
    // Disagrees with plamo3's seeded last-dense 8 on layers 0..3,
    // so honouring it is visible.
    let pattern: [u32; 4] = [0, 0, 0, 0];
    let kvs: Vec<(&str, Kv)> = vec![
        ("general.architecture", Kv::Str("plamo3")),
        ("plamo3.block_count", Kv::U32(4)),
        ("plamo3.embedding_length", Kv::U32(64)),
        ("plamo3.attention.head_count", Kv::U32(1)),
        ("plamo3.attention.head_count_kv", Kv::U32(1)),
        ("plamo3.attention.key_length", Kv::U32(64)),
        ("plamo3.rope.freq_base", Kv::F32(10_000.0)),
        ("plamo3.attention.sliding_window", Kv::U32(3)),
        (
            "plamo3.attention.sliding_window_pattern",
            Kv::Arr32(&pattern),
        ),
    ];
    let file = open_metadata_gguf("swa_pattern_array", &kvs);
    let config = ModelConfig::from_gguf(&file).expect("the array loads");
    assert_eq!(
        config.swa_layers,
        crate::swa_layers::SwaLayers::PerLayer(vec![false; 4].into()),
        "load_swa_pattern takes the array over plamo3.cpp:9's seed"
    );
    assert_eq!(config.layer_sliding_window(0), None);

    // And the scalar spelling of the same key overrides the seed.
    let mut scalar = kvs;
    scalar.pop();
    scalar.push(("plamo3.attention.sliding_window_pattern", Kv::U32(2)));
    let file = open_metadata_gguf("swa_pattern_scalar", &scalar);
    let config = ModelConfig::from_gguf(&file).expect("a scalar period must load");
    assert_eq!(
        config.swa_layers,
        crate::swa_layers::SwaLayers::period(2, false)
    );
    assert_eq!(config.layer_sliding_window(0), Some(3));
    assert_eq!(config.layer_sliding_window(1), None);
}

/// EXAONE-4 was ONE architecture string over TWO graphs picked by the
/// LAYER COUNT (`exaone4.cpp:4-9` wrapped the SWA setup in
/// `if (hparams.n_layer() == 64)` until llama.cpp `752103e9`). Since,
/// the window is the file's at every size (`:4-18`): a declared window
/// slides three layers in four and rotates only those, on the 1.2B
/// shape as on the 32B. Both sizes are here so a leftover layer-count
/// gate on either side fails.
#[test]
fn both_exaone4_sizes_honour_a_declared_window() {
    // `Kv` is not `Clone`, so the shared header is a builder rather
    // than a value; both sizes must read from one list or the test
    // compares two transcriptions.
    let base = |n_layers: u32| -> Vec<(&str, Kv)> {
        vec![
            ("general.architecture", Kv::Str("exaone4")),
            ("exaone4.block_count", Kv::U32(n_layers)),
            ("exaone4.embedding_length", Kv::U32(32)),
            ("exaone4.attention.head_count", Kv::U32(4)),
            ("exaone4.attention.head_count_kv", Kv::U32(2)),
            ("exaone4.attention.key_length", Kv::U32(8)),
            ("exaone4.attention.value_length", Kv::U32(8)),
            ("exaone4.rope.freq_base", Kv::F32(10_000.0)),
            // `exaone4.cpp:16` reads it, and `:79-87` hand every
            // layer the model's base anyway: dead metadata.
            ("exaone4.rope.freq_base_swa", Kv::F32(50.0)),
            // The SAME declared window for both sizes: since
            // `752103e9` the layer count no longer changes the answer.
            ("exaone4.attention.sliding_window", Kv::U32(4096)),
        ]
    };

    for (name, n_layers) in [("exaone4_32b", 64u32), ("exaone4_1_2b", 30)] {
        let file = open_metadata_gguf(name, &base(n_layers));
        let cfg = ModelConfig::from_gguf(&file).expect("EXAONE-4 loads");
        assert_eq!(cfg.sliding_window, Some(4096), "{name}");
        assert_eq!(
            cfg.swa_layers,
            crate::swa_layers::SwaLayers::period(4, false),
            "{name}: exaone4.cpp:6, and set_swa_pattern's default phase"
        );
        for il in 0..n_layers as usize {
            assert_eq!(
                cfg.layer_rotates(il),
                il % 4 != 3,
                "layer {il} of {name}: only the sliding layers rotate"
            );
            if cfg.layer_rotates(il) {
                assert_eq!(
                    cfg.layer_rope_theta(il),
                    Some(10_000.0),
                    "layer {il} of {name}: the model's base (exaone4.cpp:79-87)"
                );
            }
        }
    }
}

/// NextN/MTP blocks are inside `block_count` and llama.cpp skips
/// them (`n_layer = n_layer_all - n_layer_nextn`, llama-hparams.cpp
/// :348-350). For a graph whose tensor loader creates them
/// (`exaone-moe.cpp:47`) the trunk is what loads; the key is written as
/// `0` by `conversion/exaone.py:146` for every EXAONE-MoE export without
/// an MTP head, so zero must be the whole file. A nonzero value on a
/// graph whose loader does NOT create them stays refused
/// (`mtp_blocks::tests`).
///
/// The second half pins the trunk `exaone4` loads: the common loader
/// has read the key before `load_arch_hparams` (`llama-model.cpp:1411,
/// 1571`), so 64 trunk layers plus one MTP block load as 64 (#441).
#[test]
fn nextn_predict_layers_subtracts_the_trunk_for_a_reader_and_zero_is_the_whole_file() {
    let base = |nextn: u32| -> Vec<(&str, Kv)> {
        vec![
            ("general.architecture", Kv::Str("exaone-moe")),
            ("exaone-moe.block_count", Kv::U32(5)),
            ("exaone-moe.nextn_predict_layers", Kv::U32(nextn)),
            ("exaone-moe.embedding_length", Kv::U32(32)),
            ("exaone-moe.attention.head_count", Kv::U32(4)),
            ("exaone-moe.attention.head_count_kv", Kv::U32(2)),
            ("exaone-moe.attention.key_length", Kv::U32(8)),
            ("exaone-moe.attention.value_length", Kv::U32(8)),
            ("exaone-moe.rope.freq_base", Kv::F32(10_000.0)),
            ("exaone-moe.attention.sliding_window", Kv::U32(128)),
            ("exaone-moe.expert_count", Kv::U32(4)),
            ("exaone-moe.expert_used_count", Kv::U32(2)),
            ("exaone-moe.expert_gating_func", Kv::U32(2)),
        ]
    };
    let cfg = ModelConfig::from_gguf(&open_metadata_gguf_with_head("exaone_moe_mtp", &base(1)))
        .expect("a reader with an MTP block loads its trunk");
    assert_eq!((cfg.n_layers, cfg.n_mtp_blocks), (4, 1));
    let cfg = ModelConfig::from_gguf(&open_metadata_gguf_with_head("exaone_moe_no_mtp", &base(0)))
        .expect("zero is the whole file");
    assert_eq!((cfg.n_layers, cfg.n_mtp_blocks), (5, 0));

    // The trunk is what loads: 64 layers plus one MTP block. Since
    // `752103e9` no layer count gates the window, so a 65-layer trunk
    // slides too (it did not while `exaone4.cpp:4` tested `== 64`).
    let exaone4 = |block_count: u32, nextn: u32| -> Vec<(&str, Kv)> {
        vec![
            ("general.architecture", Kv::Str("exaone4")),
            ("exaone4.block_count", Kv::U32(block_count)),
            ("exaone4.nextn_predict_layers", Kv::U32(nextn)),
            ("exaone4.embedding_length", Kv::U32(32)),
            ("exaone4.attention.head_count", Kv::U32(4)),
            ("exaone4.attention.head_count_kv", Kv::U32(2)),
            ("exaone4.attention.key_length", Kv::U32(8)),
            ("exaone4.attention.value_length", Kv::U32(8)),
            ("exaone4.rope.freq_base", Kv::F32(10_000.0)),
            ("exaone4.attention.sliding_window", Kv::U32(128)),
        ]
    };
    let with_mtp =
        ModelConfig::from_gguf(&open_metadata_gguf("exaone4_65", &exaone4(65, 1))).unwrap();
    assert_eq!((with_mtp.n_layers, with_mtp.n_mtp_blocks), (64, 1));
    assert_eq!(
        with_mtp.sliding_window,
        Some(128),
        "the trunk slides at the declared window"
    );
    let deeper =
        ModelConfig::from_gguf(&open_metadata_gguf("exaone4_65_trunk", &exaone4(65, 0))).unwrap();
    assert_eq!(
        deeper.sliding_window,
        Some(128),
        "no layer count drops the window"
    );
}

/// EXAONE-4 with NO window key attends densely and rotates every layer
/// at any size (`exaone4.cpp:4-18` at `752103e9`), and so does a
/// declared ZERO (`:5` tests `n_swa > 0`). Before, the 64-layer file
/// slid at a seeded 4096 and a declared zero was refused (#440).
#[test]
fn exaone4_without_a_window_is_dense_and_rotates_every_layer() {
    let base = |n_layers: u32, window: Option<u32>| -> Vec<(&str, Kv)> {
        let mut v = vec![
            ("general.architecture", Kv::Str("exaone4")),
            ("exaone4.block_count", Kv::U32(n_layers)),
            ("exaone4.embedding_length", Kv::U32(32)),
            ("exaone4.attention.head_count", Kv::U32(4)),
            ("exaone4.attention.head_count_kv", Kv::U32(2)),
            ("exaone4.attention.key_length", Kv::U32(8)),
            ("exaone4.attention.value_length", Kv::U32(8)),
            ("exaone4.rope.freq_base", Kv::F32(10_000.0)),
        ];
        if let Some(w) = window {
            v.push(("exaone4.attention.sliding_window", Kv::U32(w)));
        }
        v
    };
    for (name, n_layers, window) in [
        ("exaone4_64_nowin", 64, None),
        ("exaone4_30_nowin", 30, None),
        ("exaone4_64_zero", 64, Some(0)),
    ] {
        let cfg = ModelConfig::from_gguf(&open_metadata_gguf(name, &base(n_layers, window)))
            .expect("loads");
        assert_eq!(cfg.sliding_window, None, "{name}");
        for il in 0..n_layers as usize {
            assert!(cfg.layer_rotates(il), "{name} layer {il}");
        }
    }
}

/// `expert_used_count` is scalar-or-array upstream, and the array
/// spelling used to fall through to a DEFAULT of 2 here.
///
/// `llama-model.cpp:1266` reads the key with `get_key_or_arr` in
/// the common loader -- every architecture, `n_layer_all` entries
/// -- and `conversion/nemotron.py:574` writes a list for
/// Nemotron-H Puzzle, whose architecture (`nemotron_h`) frink
/// serves. Before this test, `metadata_u64` answered `None` for an
/// array value, the `unwrap_or_else` below it pushed a best-effort
/// note, and the model routed top-2 on every layer whatever the
/// file declared: the silent-wrong class, not a refusal.
///
/// Both arms are pinned, because a reader that honoured the
/// uniform case and silently averaged the varying one would pass
/// half of this.
#[test]
fn a_per_layer_expert_used_count_is_honoured_when_uniform_and_refused_when_not() {
    fn file(used: Kv<'_>) -> Vec<(&'static str, Kv<'_>)> {
        vec![
            ("general.architecture", Kv::Str("llama")),
            ("llama.block_count", Kv::U32(2)),
            ("llama.embedding_length", Kv::U32(32)),
            ("llama.attention.head_count", Kv::U32(4)),
            ("llama.attention.head_count_kv", Kv::U32(2)),
            ("llama.attention.key_length", Kv::U32(8)),
            ("llama.attention.value_length", Kv::U32(8)),
            ("llama.rope.freq_base", Kv::F32(10_000.0)),
            ("llama.expert_count", Kv::U32(8)),
            ("llama.expert_used_count", used),
        ]
    }
    let scalar = ModelConfig::from_gguf(&open_metadata_gguf(
        "experts_used_scalar",
        &file(Kv::U32(3)),
    ))
    .expect("the scalar spelling loads");
    assert_eq!(scalar.moe.n_experts_active, 3);

    let uniform = ModelConfig::from_gguf(&open_metadata_gguf(
        "experts_used_uniform",
        &file(Kv::Arr32(&[3, 3])),
    ))
    .expect("a uniform array is that one value");
    assert_eq!(
        uniform.moe.n_experts_active, 3,
        "an array of one repeated value is the scalar, not the default of 2"
    );

    let err = ModelConfig::from_gguf(&open_metadata_gguf(
        "experts_used_varying",
        &file(Kv::Arr32(&[3, 5])),
    ))
    .expect_err("a varying array has no single top-k and must stop");
    let msg = format!("{err}");
    assert!(
        msg.contains("expert_used_count") && msg.contains("PER-LAYER"),
        "the refusal must name the key and what is wrong with it: {msg}"
    );
}

/// An `olmo2` file carrying BOTH a sliding window and a RoPE
/// scaling ropes its two kinds of layer differently, and frink
/// carries one scaling for the whole model.
///
/// `olmo2.cpp:120-134` runs the sliding layers with the scaling
/// switched off -- `freq_scale = 1`, `ext_factor = 0`,
/// `attn_factor = 1`, and the comment above it says so in as many
/// words -- while :136-146 gives the full-attention layers the
/// model's own. Rotating half the layers at a magnitude the
/// checkpoint never trained at is the ALiBi class of divergence and
/// runs fluently.
///
/// Both negative halves are here because the gate is a CONJUNCTION
/// and a gate that fires on either half alone would refuse every
/// OLMo-2 checkpoint ever published.
#[test]
fn olmo2_is_refused_only_when_it_has_a_window_and_a_rope_scaling_together() {
    // `Kv` is not `Clone`, so the shared header is a builder
    // rather than a value -- which also keeps the three cases
    // reading from one list instead of three transcriptions.
    let base = || -> Vec<(&str, Kv)> {
        vec![
            ("general.architecture", Kv::Str("olmo2")),
            ("olmo2.block_count", Kv::U32(2)),
            ("olmo2.embedding_length", Kv::U32(24)),
            ("olmo2.attention.head_count", Kv::U32(4)),
            ("olmo2.attention.head_count_kv", Kv::U32(2)),
            ("olmo2.attention.key_length", Kv::U32(6)),
            ("olmo2.attention.value_length", Kv::U32(6)),
            ("olmo2.rope.freq_base", Kv::F32(10_000.0)),
        ]
    };

    let mut both = base();
    both.push(("olmo2.attention.sliding_window", Kv::U32(3)));
    both.push(("olmo2.rope.scaling.type", Kv::Str("yarn")));
    both.push(("olmo2.rope.scaling.factor", Kv::F32(4.0)));
    let file = open_metadata_gguf("olmo2_swa_yarn", &both);
    match ModelConfig::from_gguf(&file) {
        Err(LoadError::UnsupportedFeature(arch, msg)) => {
            assert_eq!(arch, "olmo2");
            assert!(msg.contains("sliding window"), "{msg}");
            assert!(msg.contains("yarn"), "{msg}");
        }
        other => panic!("olmo2 with a window AND yarn must refuse, got {other:?}"),
    }

    // A window with no scaling: both of llama.cpp's RoPE branches
    // reduce to the same plain rotation, and the difference is
    // masking alone, which frink implements.
    let mut window_only = base();
    window_only.push(("olmo2.attention.sliding_window", Kv::U32(3)));
    let file = open_metadata_gguf_with_head("olmo2_swa_only", &window_only);
    let config = ModelConfig::from_gguf(&file).expect("a window with no scaling must load");
    assert_eq!(config.sliding_window, Some(3));
    // olmo2.cpp:9-11: the period defaults to 4 and `set_swa_pattern`
    // leaves `dense_first` false.
    assert_eq!(
        config.swa_layers,
        crate::swa_layers::SwaLayers::period(4, false)
    );

    // Scaling with no window: one RoPE for the whole model, which is
    // what frink carries.
    let mut scaling_only = base();
    scaling_only.push(("olmo2.rope.scaling.type", Kv::Str("yarn")));
    scaling_only.push(("olmo2.rope.scaling.factor", Kv::F32(4.0)));
    // The trained context the ramp is measured against (#712).
    scaling_only.push(("olmo2.context_length", Kv::U32(4096)));
    let file = open_metadata_gguf_with_head("olmo2_yarn_only", &scaling_only);
    let config = ModelConfig::from_gguf(&file).expect("scaling with no window must load");
    assert_eq!(config.sliding_window, None);
}
