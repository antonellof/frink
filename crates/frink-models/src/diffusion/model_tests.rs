//! The masked-diffusion models against libllama (`src/models/dream.cpp`,
//! `llada.cpp`, `llada-moe.cpp` and `rnd1.cpp` at `447c7e64`): every row of one pass, and whole runs of the loop.
//!
//! The goldens are `tools/oracle/diffusion_ref.cpp`'s, which CI regenerates.
//! The fixtures (`scripts/make_diffusion_text_fixture.py`) hold large values
//! in every tensor that llama.cpp loads here and never reads.

use frink_gguf::{GgufValue, ShardedGguf};

use super::tests::{ids, run_line};
use super::*;

fn file(name: &str) -> ShardedGguf {
    let fixtures = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    ShardedGguf::open(format!("{fixtures}/{name}_tiny.gguf")).expect("a fixture")
}

fn model(name: &str) -> DiffusionModel {
    DiffusionModel::from_gguf(&file(name)).expect(name)
}

/// `aperiodic_prompt(1, 300)` of `tools/oracle/goldens.py`: past 256 keys,
/// where llama.cpp pads the keys to the next 256, and the tiled attention.
fn aperiodic() -> Vec<usize> {
    let next = |x: &mut u64| {
        *x = (*x * 1_103_515_245 + 12_345) % (1 << 31);
        Some(3 + (*x >> 16) as usize % 45)
    };
    std::iter::repeat_n((), 300)
        .scan(1u64, |x, ()| next(x))
        .collect()
}

/// The limits are libllama's own spread over 64 copies of a file with the
/// last bit of every weight moved (`tools/oracle/goldens.tsv`, with the
/// distances). `dream` over 24 tokens comes near its limit on an arm64 Mac:
/// 5.14e-4 from the golden, where libllama built on that Mac is 5.15e-4 from
/// it, and Frink 5.17e-5 from that build.
#[test]
fn every_row_of_a_pass_is_libllamas() {
    let masked = [vec![3, 7, 11, 19, 23, 5], vec![47; 18]].concat();
    let long = aperiodic();
    macro_rules! golden {
        ($name:literal) => {
            include_str!(concat!("../../tests/fixtures/diffusion/", $name, ".txt"))
        };
    }
    for (name, ids, every, golden, limit) in [
        ("dream", &masked, 1, golden!("dream_24"), 5.4e-4),
        ("dream", &long, 7, golden!("dream_300"), 3.4e-3),
        ("dream_tied", &masked, 1, golden!("dream_tied_24"), 1.9e-3),
        ("llada", &masked, 1, golden!("llada_24"), 2.3e-4),
        ("llada", &long, 7, golden!("llada_300"), 1.4e-2),
        ("llada_moe", &masked, 1, golden!("llada_moe_24"), 8.0e-5),
        ("llada_moe", &long, 7, golden!("llada_moe_300"), 2.8e-4),
        ("rnd1", &masked, 1, golden!("rnd1_24"), 1.4e-4),
        ("rnd1", &long, 7, golden!("rnd1_300"), 8.1e-4),
        ("rnd1_tied", &masked, 1, golden!("rnd1_tied_24"), 6.7e-4),
    ] {
        let model = model(name);
        let mut rows = Vec::new();
        model.logits(ids, &mut rows).expect("a pass");
        let rows = rows.chunks(model.vocab_size()).step_by(every);
        let got: Vec<f32> = rows.flatten().copied().collect();
        let want: Vec<f32> = golden
            .split_whitespace()
            .map(|v| v.parse().expect("a logit"))
            .collect();
        assert_eq!(got.len(), want.len(), "{name} over {} tokens", ids.len());
        // `total_cmp` puts a NaN over every limit, where `f32::max` drops it.
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .max_by(f32::total_cmp)
            .expect("a row");
        println!(
            "{name} over {} tokens: {worst:.2e} of {limit:.1e}",
            ids.len()
        );
        assert!(
            worst <= limit,
            "{name} over {} tokens: {worst:.3e} from libllama, limit {limit:.1e}",
            ids.len()
        );
    }
}

/// The head runs over parts of a long text, and its rows are to the bit
/// those of the whole text at once. 300 rows are four parts, the last of 108.
#[test]
fn a_long_text_s_logits_are_one_product_s_in_one_buffer() {
    for name in ["dream", "dream_tied", "llada", "llada_moe", "rnd1"] {
        let model = model(name);
        let mut rows = Vec::new();
        model.logits(&aperiodic(), &mut rows).expect("a pass");
        let whole = model.whole_logits(&aperiodic());
        assert_eq!(rows.len(), 300 * model.vocab_size(), "{name}");
        assert!(rows
            .iter()
            .map(|v| v.to_bits())
            .eq(whole.iter().map(|v| v.to_bits())));
        let kept = (rows.as_ptr(), rows.capacity());
        model
            .logits(&aperiodic(), &mut rows)
            .expect("a second pass");
        assert_eq!((rows.as_ptr(), rows.capacity()), kept, "{name}");
    }
}

/// Every step's state and the answer, for both schedules, every algorithm,
/// greedy and drawn.
#[test]
fn whole_runs_over_a_model_are_llama_cpps() {
    for (name, golden) in [
        (
            "dream",
            include_str!("../../tests/fixtures/diffusion/dream_runs.txt"),
        ),
        (
            "llada",
            include_str!("../../tests/fixtures/diffusion/llada_runs.txt"),
        ),
        (
            "llada_moe",
            include_str!("../../tests/fixtures/diffusion/llada_moe_runs.txt"),
        ),
        (
            "rnd1",
            include_str!("../../tests/fixtures/diffusion/rnd1_runs.txt"),
        ),
    ] {
        let model = model(name);
        assert_eq!(golden.lines().count(), 20, "{name}");
        for line in golden.lines() {
            let run = run_line(line, |tokens, out| {
                model.logits(tokens, out).map_err(|e| panic!("{name}: {e}"))
            });
            assert_eq!(run.params.shift_logits, model.shift_logits(), "{line}");
            assert_eq!(run.params.mask, model.mask(), "{line}");
            assert!(run.agrees, "{name}: {line}\n  got {:?}", run.answer);
        }
    }
    assert_eq!(ids("47"), [model("llada").mask()]);
}

#[test]
fn a_file_llama_cpp_does_not_run_is_refused_by_name() {
    for (name, key, value, why) in [
        ("dream", "tokenizer.ggml.mask_token_id", 48, "mask_token_id"),
        (
            "dream",
            "dream.rope.dimension_count",
            8,
            "turns 8 of a head's 16",
        ),
        (
            "llada",
            "llada.rope.dimension_count",
            8,
            "turns 8 of a head's 24",
        ),
        (
            "dream",
            "dream.attention.head_count",
            2,
            "heads are 32 wide",
        ),
        (
            "llada_moe",
            "llada-moe.attention.head_count",
            2,
            "heads are 32 wide",
        ),
        (
            "llada_moe",
            "llada-moe.expert_count",
            0,
            "expert_count is 0",
        ),
        (
            "llada_moe",
            "llada-moe.expert_used_count",
            0,
            "expert_used_count is 0",
        ),
        (
            "rnd1",
            "rnd1.expert_used_count",
            0,
            "expert_used_count is 0",
        ),
        (
            "rnd1",
            "rnd1.rope.dimension_count",
            8,
            "turns 8 of a head's 24",
        ),
    ] {
        let keys = [(key.to_string(), GgufValue::U32(value))];
        let changed = file(name)
            .view(|n| vec![n.to_string()], &keys)
            .expect("a view");
        let refused = DiffusionModel::from_gguf(&changed).err().expect(why);
        assert!(refused.to_string().contains(why), "{refused}");
    }
    // A generating graph of the same layers does without these norms. Of the
    // heads, `llada-moe.cpp:23` requires its own and `rnd1.cpp` does not.
    for (name, norm) in [
        ("llada_moe", "blk.1.attn_q_norm.weight"),
        ("rnd1", "blk.0.attn_k_norm.weight"),
        ("llada_moe", "output.weight"),
    ] {
        let changed = DiffusionModel::without(&file(name), |n| n == norm).expect("a view");
        let refused = DiffusionModel::from_gguf(&changed).err().expect(norm);
        assert!(refused.to_string().contains(norm), "{refused}");
    }
    let refused = DiffusionModel::from_gguf(&file("qwen2moe"));
    assert!(refused.err().unwrap().to_string().contains("dream, llada"));
    assert!(model("dream").logits(&[48], &mut Vec::new()).is_err());
}

/// Nothing but `frink diffusion` runs them: the catalog defers each name, and
/// its reason says where to go.
#[test]
fn every_other_command_is_told_where_these_models_run() {
    for arch in ["dream", "llada", "llada-moe", "rnd1"] {
        assert!(is_diffusion_arch(arch));
        let refused = crate::engine_factory::select_engine_kind(arch).unwrap_err();
        assert!(refused.to_string().contains("frink diffusion"), "{refused}");
    }
    assert!(!is_diffusion_arch("qwen2"));
}
