//! The q8_0 host K/V store (`frink_core::kv_q8`, `--ctk q8_0` on the
//! CPU, #535), end to end.
//!
//! The fixture is `qwen3_kv_q8_tiny` (`scripts/make_kv_q8_fixture.py`):
//! 128-wide heads, so a q8_0 cache runs at all (llama.cpp refuses a head
//! that is not whole 32-element blocks) and llama.cpp's attention
//! rotation is on at its widest (`n_rot_k` 128, `n_rot_v` 64); Q8_0
//! projections, so with `FRINK_CPU_INT_DOT` the two engines' matmuls are
//! the same integer dots and what is left to differ is the cache.
//!
//! - Bit for bit against libllama with the same cache:
//!   `tests/q8_0_host_kv_exact.rs`, its own binary because it turns on
//!   `FRINK_CPU_INT_DOT`, which is read once per process.
//! - On every host: every path (prefill, decode, multi-seq, paged) reads
//!   one q8_0 store the same way, and the store is not the f16 one.
//! - A head the store cannot hold is refused at load, in llama.cpp's
//!   words.

mod common;

use common::{graph_caches, graph_fixture_path, load_graph_fixture, worst_vs, GRAPH_PROMPT};
use frink_core::kv_store::{KvDtype, KvTypes};
use frink_models::config::ModelConfig;
use frink_models::Decoder;

const FIXTURE: &str = "qwen3_kv_q8";

/// Every path reads the same rounded store; what may differ is only the
/// order of each path's f32 sums.
const PATHS_AGREE: f32 = 1e-4;

fn every_path(d: &Decoder) -> [(&'static str, Vec<f32>); 4] {
    let prefill = d.forward_batch_last(&GRAPH_PROMPT, 0, &mut graph_caches(d));

    let mut kv = graph_caches(d);
    let mut decode = Vec::new();
    for (pos, &tok) in GRAPH_PROMPT.iter().enumerate() {
        decode = d.forward_token(tok, pos, &mut kv);
    }

    let mut kv = vec![graph_caches(d)];
    let mut multi = Vec::new();
    for (pos, &tok) in GRAPH_PROMPT.iter().enumerate() {
        multi = d.forward_multi_seq(&[tok], &[pos], &mut kv).remove(0);
    }

    let store = std::sync::Arc::new(d.config.new_paged_kv(4, 8));
    let mut paged_kv: Vec<frink_core::cache::PagedKvCache> = (0..d.config.n_layers)
        .map(|_| frink_core::cache::PagedKvCache::new())
        .collect();
    let mut paged = Vec::new();
    for (pos, &tok) in GRAPH_PROMPT.iter().enumerate() {
        paged = d
            .forward_token_paged(tok, pos, &mut paged_kv, &store)
            .expect("8 blocks of 4 hold the prompt");
    }

    [
        ("prefill", prefill),
        ("decode", decode),
        ("multi-seq", multi),
        ("paged", paged),
    ]
}

#[test]
fn every_path_reads_one_q8_0_store_and_it_is_not_the_f16_one() {
    let mut d = load_graph_fixture(FIXTURE);
    d.config
        .set_run_attention(KvDtype::F16.into(), Default::default());
    let f16_decode = every_path(&d)[1].1.clone();

    d.config
        .set_run_attention(KvDtype::Q8_0.into(), Default::default());
    let caches = graph_caches(&d);
    assert!(caches.iter().all(|c| c.types() == KvDtype::Q8_0.into()));
    // llama.cpp's widths for 128-wide heads (`n_rot_k`, `n_rot_v`).
    assert_eq!((caches[0].k.rotation(), caches[0].v.rotation()), (128, 64));

    let paths = every_path(&d);
    let (_, reference) = &paths[1];
    for (path, got) in &paths {
        let worst = worst_vs(got, reference);
        assert!(
            worst < PATHS_AGREE,
            "{path} disagrees with decode at q8_0 by {worst}"
        );
    }
    let off = worst_vs(reference, &f16_decode);
    assert!(
        off > 1e-3,
        "q8_0 is {off} from f16: the store did not quantize what it holds"
    );
}

/// A prompt of 64 or more rows is where an f16 store leaves the one-chunk
/// kernel for ggml's tiled one; a q8_0 store never does (ggml has no
/// tiled path for a quantized K), so a long prefill must still agree with
/// the token-by-token decode over the same store.
#[test]
fn a_long_prefill_reads_the_q8_0_store_as_decode_does() {
    let mut d = load_graph_fixture(FIXTURE);
    d.config
        .set_run_attention(KvDtype::Q8_0.into(), Default::default());
    let prompt: Vec<usize> = (0..80).map(|i| 3 + (i * 7) % 60).collect();
    let prefill = d.forward_batch_last(&prompt, 0, &mut graph_caches(&d));
    let mut kv = graph_caches(&d);
    let mut decode = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        decode = d.forward_token(tok, pos, &mut kv);
    }
    let worst = worst_vs(&prefill, &decode);
    assert!(worst < PATHS_AGREE, "80-row prefill vs decode: {worst}");
}

/// `-ctk` and `-ctv` apart (#788): each half is its own store, rotated
/// only when it is q8_0 (llama.cpp's `attn_rot_k` and `attn_rot_v` each
/// ask their own type), and every path reads the pair the same way, a
/// long prefill included (ggml has no tiled path for K and V of
/// different types). Each pair is neither uniform store.
#[test]
fn every_path_reads_a_mixed_pair_and_it_is_neither_uniform_store() {
    let mut d = load_graph_fixture(FIXTURE);
    let mut decode_at = |types: KvTypes| {
        d.config.set_run_attention(types, Default::default());
        every_path(&d)[1].1.clone()
    };
    let f16 = decode_at(KvDtype::F16.into());
    let q8 = decode_at(KvDtype::Q8_0.into());
    let long_prompt: Vec<usize> = (0..80).map(|i| 3 + (i * 7) % 60).collect();
    for (types, rot) in [
        (
            KvTypes {
                k: KvDtype::Q8_0,
                v: KvDtype::F16,
            },
            (128, 0),
        ),
        (
            KvTypes {
                k: KvDtype::F16,
                v: KvDtype::Q8_0,
            },
            (0, 64),
        ),
    ] {
        d.config.set_run_attention(types, Default::default());
        let caches = graph_caches(&d);
        assert!(caches.iter().all(|c| c.types() == types), "{types:?}");
        assert_eq!(
            (caches[0].k.rotation(), caches[0].v.rotation()),
            rot,
            "{types:?}"
        );
        let paths = every_path(&d);
        let (_, reference) = &paths[1];
        for (path, got) in &paths {
            let worst = worst_vs(got, reference);
            assert!(worst < PATHS_AGREE, "{types:?}: {path} vs decode {worst}");
        }
        for (name, other) in [("f16", &f16), ("q8_0", &q8)] {
            let off = worst_vs(reference, other);
            assert!(off > 1e-4, "{types:?} is {off} from all-{name}");
        }
        let prefill = d.forward_batch_last(&long_prompt, 0, &mut graph_caches(&d));
        let mut kv = graph_caches(&d);
        let mut decode = Vec::new();
        for (pos, &tok) in long_prompt.iter().enumerate() {
            decode = d.forward_token(tok, pos, &mut kv);
        }
        let worst = worst_vs(&prefill, &decode);
        assert!(
            worst < PATHS_AGREE,
            "{types:?}: 80-row prefill vs decode {worst}"
        );
    }
}

/// llama.cpp refuses a q8_0 cache whose heads are not whole blocks
/// (`llama_init_from_model`); so does the loader, before any weight.
#[test]
fn a_head_narrower_than_a_block_is_refused_by_name() {
    let path = graph_fixture_path("refact");
    let file = frink_gguf::GgufFile::open(&path).expect("fixture");
    let mut config = ModelConfig::from_gguf(&file).expect("config");
    config.set_run_attention(KvDtype::Q8_0.into(), Default::default());
    common::backend();
    let err = Decoder::from_gguf(&path, config)
        .err()
        .expect("an 8-wide head cannot be a q8_0 cache")
        .to_string();
    assert!(
        err.contains("K cache type q8_0 with block size 32 does not divide n_embd_head_k=8"),
        "{err}"
    );
    // Each half is checked on its own, as upstream does: a q8_0 V
    // under an f16 K is refused for V, and names `-ctv`.
    let mut config = ModelConfig::from_gguf(&file).expect("config");
    config.set_run_attention(
        KvTypes {
            k: KvDtype::F16,
            v: KvDtype::Q8_0,
        },
        Default::default(),
    );
    let err = Decoder::from_gguf(&path, config)
        .err()
        .expect("an 8-wide V head cannot be a q8_0 cache")
        .to_string();
    assert!(
        err.contains("V cache type q8_0 with block size 32 does not divide n_embd_head_v=8")
            && err.contains("-ctv f16"),
        "{err}"
    );
    // And a q8_0 K over it is not checked against V's width.
    let mut config = ModelConfig::from_gguf(&file).expect("config");
    config.set_run_attention(
        KvTypes {
            k: KvDtype::Q8_0,
            v: KvDtype::F16,
        },
        Default::default(),
    );
    let err = Decoder::from_gguf(&path, config)
        .err()
        .expect("an 8-wide K head cannot be a q8_0 cache")
        .to_string();
    assert!(
        err.contains("n_embd_head_k=8") && err.contains("-ctk f16"),
        "{err}"
    );
}
