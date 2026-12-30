//! The catalog and triage audits (`crate::arch`).

use super::*;
use crate::capability::*;

/// Every audited name must actually be on the generic path.
///
/// A name here that resolves to a dedicated engine, or to nothing,
/// is a stale entry claiming evidence for a path it does not use.
#[test]
fn every_audited_name_is_actually_on_the_generic_path() {
    for name in AUDITED_GENERIC_GQA {
        let profile = resolve_profile(name)
            .unwrap_or_else(|| panic!("audited arch `{name}` is not in the catalog"));
        assert!(
            matches!(profile.path, ArchPath::GenericGqa { .. }),
            "`{name}` is listed as an audited GENERIC-path arch but resolves to {:?}",
            profile.path
        );
    }
}

/// The five architectures that were caught computing the wrong
/// thing must never appear here.
///
/// They are refused outright now, but this pins the intent: the
/// audited list is evidence of correctness, and these are the
/// counter-examples that motivated it.
#[test]
fn the_architectures_that_were_wrong_are_not_claimed_as_audited() {
    // `gpt2` left this list on 2026-09-14: it IS audited now, on a
    // rule that rotates nothing (`rope_layers::RopeLayers::Never`)
    // with its table added (`crate::position_embd`), which is what
    // the finding asked for.
    assert!(is_audited_generic("gpt2"));
    assert_eq!(
        crate::rope_layers::rope_layers("gpt2", 12, false, 0),
        crate::rope_layers::RopeLayers::Never
    );
    // The four ALiBi rows followed `gpt2` the same way
    // (`crate::alibi`, tests/alibi_graphs.rs): audited, and under
    // `Never`.
    for name in ["mpt", "refact", "bloom", "jais"] {
        assert!(is_audited_generic(name));
        assert_eq!(
            crate::rope_layers::rope_layers(name, 24, false, 0),
            crate::rope_layers::RopeLayers::Never,
            "`{name}` positions by ALiBi and must rotate nothing"
        );
    }
}

/// Every unaudited generic-path architecture either carries a
/// triage verdict or is named on [`TRIAGE_PENDING`] -- never both,
/// never neither.
///
/// This is the anti-drift gate. Adding a new architecture to the
/// generic catalog without either reading it against llama.cpp or
/// admitting on the pending list that nobody has, fails here.
#[test]
fn every_unaudited_generic_architecture_is_triaged_or_listed_as_pending() {
    for p in architecture_catalog() {
        if !matches!(p.path, ArchPath::GenericGqa { .. }) || is_audited_generic(p.gguf_name) {
            continue;
        }
        let pending = TRIAGE_PENDING.contains(&p.gguf_name);
        match (p.triage, pending) {
            (Some(_), false) | (None, true) => {}
            (Some(t), true) => panic!(
                "`{}` carries a {:?} verdict AND is still on TRIAGE_PENDING; remove it \
                 from the pending list",
                p.gguf_name, t.class
            ),
            (None, false) => panic!(
                "`{}` is on the generic path, is not audited, has no triage verdict and \
                 is not on TRIAGE_PENDING. Read \
                 .scratch/llama.cpp/src/models/ for it, or say so on the pending list",
                p.gguf_name
            ),
        }
    }
}

/// A name on [`TRIAGE_PENDING`] that is not an unaudited generic row
/// is a stale to-do: it would keep claiming work that no longer
/// exists, or point at an architecture the loader never asks about.
#[test]
fn nothing_on_the_pending_list_is_stale() {
    for name in TRIAGE_PENDING {
        let p = resolve_profile(name)
            .unwrap_or_else(|| panic!("TRIAGE_PENDING names `{name}`, not in the catalog"));
        assert!(
            matches!(p.path, ArchPath::GenericGqa { .. }),
            "`{name}` is on TRIAGE_PENDING but resolves to {:?}, which never reaches the \
             unaudited refusal",
            p.path
        );
        assert!(
            !is_audited_generic(name),
            "`{name}` is audited and runs; it does not need a triage verdict"
        );
    }
    // The list is empty because the triage finished, not because it
    // was never populated. If a future architecture lands on the
    // generic path with no verdict, it belongs here and
    // `every_unaudited_generic_architecture_is_triaged_or_listed_as_pending`
    // will say so; until then, empty is the completed state.
    assert!(
        TRIAGE_PENDING.is_empty(),
        "TRIAGE_PENDING regrew to {:?}; that is fine, but say so in docs/MODELS.md too",
        TRIAGE_PENDING
    );
}

/// An audited architecture runs. A triage verdict on one would be a
/// refusal class attached to something that never refuses.
#[test]
fn an_audited_architecture_carries_no_triage_verdict() {
    for name in AUDITED_GENERIC_GQA {
        assert!(
            unaudited_triage(name).is_none(),
            "`{name}` is audited and runs, so it must not carry a triage verdict"
        );
    }
}

/// A verdict has to say something. An empty blocker, or one that
/// cites no llama.cpp source line, is the failure mode this whole
/// item exists to prevent: a refusal that names a blocker nobody
/// checked.
#[test]
fn every_triage_verdict_cites_the_llama_cpp_line_that_decides_it() {
    let mut seen = 0;
    for p in architecture_catalog() {
        let Some(t) = p.triage else { continue };
        seen += 1;
        assert!(
            t.blocker.len() > 80,
            "`{}`'s blocker is too short to name anything: {:?}",
            p.gguf_name,
            t.blocker
        );
        let cites_llama_cpp =
            t.blocker.contains("src/models/") || t.blocker.contains("src/llama-arch.cpp");
        assert!(
            cites_llama_cpp,
            "`{}`'s blocker cites no llama.cpp source: {}",
            p.gguf_name, t.blocker
        );
        if t.class == TriageClass::Unknown {
            assert!(
                t.blocker.contains("WOULD SETTLE IT"),
                "`{}` is UNKNOWN but does not say what would settle it",
                p.gguf_name
            );
        }
    }
    assert!(
        seen == 2,
        "every unaudited generic architecture is triaged; found {seen}. It was 3 until \
         `qwen4exp` went to its own engine (`crate::models::qwen4exp`). \
         It was 47 until the triage found `minicpm3` was an MLA model on the \
         generic-GQA row and it moved to DedicatedOnly, 46 until five ONE MATCH ARM \
         rows -- deepseek, bailingmoe, seed_oss, maincoder, hunyuan-moe -- were admitted \
         with libllama-golden fixtures, 41 until seven FIXTURE-AWAY rows -- \
         internlm2, xverse, ernie4_5, baichuan, exaone, bailingmoe2, plamo3 -- got \
         theirs (tests/fixture_away_graphs.rs), 34 until `gemma`, `hunyuan-dense` \
         and `ernie4_5-moe` got theirs, 31 until `olmo2` and `exaone4` -- the \
         POST-NORM-ONLY pair, ONE topology and one implementation \
         (`crate::norm`) -- got theirs (tests/post_norm_only_graphs.rs), 29 until \
         `chatglm` -- the LAST ONE MATCH ARM row -- got its fused-QKV-bias arm and \
         its fixture, 28 until `mistral`, `mixtral` and `yi` turned out not to be \
         architectures at all (libllama refuses all three strings) and moved to \
         DedicatedOnly, and 25 until the three Granite rows -- granite, granitemoe \
         and the granite-moe alias -- closed together on ONE implementation of their \
         four scalar multipliers (tests/granite_family_graphs.rs), and 22 until \
         `olmo` closed on the non-parametric LayerNorm (`crate::norm`, \
         tests/olmo_graphs.rs). `olmo` is the FIRST NEW CODE row to close on its own, \
         and it says something the other closures do not: its cause is not shared. \
         Every `build_norm` call in llama.cpp's 155 graphs was scanned for a null \
         weight and all three hits are `olmo.cpp`, so this variant was never going to \
         take a second row with it -- see `NON_PARAMETRIC_LAYER_NORM`. `gemma` was the \
         last fixture-away row and `chatglm` the last one-match-arm row, so BOTH \
         classes are empty, and 21 until `exaone-moe` closed on the per-layer RoPE \
         gate (`crate::rope_layers`, tests/no_rope_layer_graphs.rs) -- which is ONE \
         cause behind three refusals, and the count moved by one only because the \
         other two were not in it: EXAONE-4 32B was refused BY NAME in loader.rs \
         and `smollm3` sat in the \"No RoPE at all\" DedicatedOnly group, so both \
         raise the audited number without lowering this one, and 20 until `grok` \
         and `dbrx` closed together on seams that had landed the day before -- the \
         defaults hook and the norm-site table for `grok`, the LayerNorm variant, \
         the QKV clamp and the same table for `dbrx` (tests/grok_graphs.rs, \
         tests/dbrx_graphs.rs) -- with the clamp also closing `olmo`'s clip_qkv \
         refusal by name, and 18 until `arcee` closed on the ungated ReLU-squared FFN \
         (`FfnActivation::ReluSqr`, tests/ungated_ffn_graphs.rs) -- ALONE, because the \
         constant it shared with `plm` had named the FFN and missed `plm`'s MLA \
         attention -- and `deci` and `openelm` closed together on the per-layer shape \
         seam (`crate::layer_shapes`, tests/per_layer_shape_graphs.rs), which the scan \
         that sized it says reaches `laguna`, `mimo2` and `step35` too, each of which \
         still needed something else, and 15 until `afmoe` and `laguna` closed together \
         on the gated attention (`crate::attn_gate`, tests/gated_attention_graphs.rs) \
         -- one op with two free parameters behind three verdicts, read side by side \
         before being called one cause; `step35` keeps its clamp arrays and window \
         array and says the gate is done, and `mimo2`'s sinks moved off the gpt-oss \
         name onto the tensor without closing it, and 13 until `mellum` closed on the \
         per-layer sliding-window ARRAY (`crate::swa_layers`, \
         tests/window_array_graphs.rs) -- the seam three verdicts named, and `mellum` \
         is the one generic-path graph that HONOURS the array; the same seam lifted the \
         over-refusal of every real EXAONE-4 32B / EXAONE-MoE / Olmo-3 export, whose \
         array llama.cpp IGNORES (measured: libllama's logits do not move when it is \
         inverted), and `crate::mtp_blocks` landed beside it and skips the NextN \
         blocks `mimo2` and `step35` named, so both lead with what is left, and 12 \
         until `apertus` and `step35` closed together on the per-layer ACTIVATION \
         PARAMETER seam (`crate::act_layers`, tests/per_layer_activation_graphs.rs, \
         tests/clamped_swiglu_graphs.rs) -- one plumbing question, `layer il runs its \
         FFN activation with these scalars`, and two bodies, xIELU and the clamped \
         SwiGLU, read side by side before being called one cause; `step35`'s \
         half-width rotary landed on `crate::swa_geometry` as a two-valued width and \
         lifted Laguna-XS.2's `rope.dimension_count_swa` refusal by name with it, and \
         10 until `mistral3` closed on the per-position attention temperature \
         (`crate::attn_temperature`, tests/attn_temperature_graphs.rs) -- the reach \
         measured first: three graphs of 155 build the input, `llama4` from literals \
         on its own engine and `deepseek2` / `mistral4` on the MLA engine, which \
         REFUSES the key by name now where it dropped it; and its `yarn_log_multiplier` \
         half found YaRN's magnitude term missing for EVERY architecture \
         (`crate::yarn_magnitude`), and 9 until `smallthinker` closed on the router \
         operand (`crate::router_input`, tests/router_input_graphs.rs) -- the reach \
         measured first over every `build_moe_ffn` call site: four graphs pass a \
         precomputed `probs_in`, and it is the only one on the generic path whose \
         operand is not the normed FFN input; its gated ReLU experts split \
         `GluAct::ReluSqr` from `GluAct::Reglu`, because the one variant that had \
         served `arcee` by aliasing would have skipped a real gate, and 8 until \
         `bitnet` closed on the two norms INSIDE the blocks (`crate::sub_norms`, \
         tests/sub_norm_graphs.rs) -- the reach measured first: one graph of 155 \
         creates either tensor, so the seam is a `bool` and it closed alone, and 7 \
         until `mimo2` closed on the split K/V head width (`crate::kv_head_dims`, \
         tests/split_kv_head_dim_graphs.rs) -- the reach measured over the fourteen \
         converters that write `value_length`: three write it apart from \
         `key_length`, two on the MLA engine, one here, and 6 until `nanbeige` closed \
         on the layer loop (`crate::layer_loops`, tests/layer_loop_graphs.rs) -- one \
         graph of 155 reads `num_loops`, and the seam is a mapping from logical to \
         physical layer rather than a copy of the weights, and 5 until `talkie` closed \
         on four things at once (`crate::skip_stream`, `NormOp::RmsNoParams`, \
         `QkNormStyle::PerHeadScalar`, the two served `.scale` companions; \
         tests/skip_stream_graphs.rs), each one graph of 155, and 4 until `plm` closed \
         on the MLA engine (`crate::mla_arch`, `crate::mla_q_proj`, tests/plm_graphs.rs) \
         -- the reach measured first: six graphs of 155 create `attn_kv_a_mqa`, three \
         have a direct `attn_q` beside it, and on this engine that is `plm` and every \
         lite `deepseek2`, which the loader had refused for a key llama.cpp does not \
         read; the fixture is the engine's FIRST libllama golden, and 3 until `arctic` \
         closed on the parallel dense + MoE layer (`crate::parallel_dense_ffn`, \
         `RouterInput::NormedLayerInput`, tests/parallel_dense_ffn_graphs.rs) -- the reach \
         measured first: two graphs of 155 sum a dense FFN with their routed output, and \
         the other, Grok-2, had been refused by name from a fixture that now has a golden; \
         the branch operand is one graph of 155 and a third variant of the seam \
         `smallthinker` opened. \
         What is left is 1 NEW CODE (`grovemoe`) and one UNKNOWN (`phi4`). The NEW CODE rows \
         that have closed are `olmo2`, `exaone4`, the three Granite rows, `exaone-moe`, \
         `grok`, `dbrx`, `arcee`, `deci`, `openelm`, `afmoe`, `laguna`, `mellum`, `apertus`, \
         `step35`, `mistral3`, `smallthinker`, `bitnet`, `mimo2`, `nanbeige`, `talkie`, \
         `plm` and `arctic`, and each closure but `olmo`'s, `arcee`'s, `mellum`'s, \
         `mistral3`'s, `smallthinker`'s, `bitnet`'s, `mimo2`'s, `nanbeige`'s, `talkie`'s \
         and `plm`'s took more than one row at a time because each found ONE cause \
         behind several refusals; `mellum`'s cause IS shared and moved three verdicts, \
         but only one of them was closable by it, `mistral3`'s is shared with two rows \
         on other engines, `smallthinker`'s mechanism (a precomputed `probs`) is shared \
         with three rows whose CAUSE it is not, `bitnet`'s is shared with nothing, and \
         `mimo2`'s is shared with the MLA engine, which has carried the two widths \
         since it existed, `nanbeige`'s and `talkie`'s with nothing, `plm`'s with \
         the lite DeepSeek-V2 checkpoints on the same engine, and `arctic`'s with \
         Grok-2, whose refusal by name lifted with it. \
         THEN THE COUNT WENT BACK UP, 2 to 10, and that is the honest shape of \
         parity with a moving target: the pinned llama.cpp was six weeks and 792 \
         commits old on 2026-09-19, and moving the pin to `5b59b83` added fifteen \
         graphs. Eight of them are generic-path candidates and are triaged here \
         (`granite_swa`, `graniteswitch`, `muse-glimmer`, `maple`, `spark2_5`, \
         `hrm_text`, `minimax-01`, `qwen4exp`); four need an attention this engine \
         does not have and are `dedicated` refusals (`bailingmoe3`, `dots3note`, \
         `hy_v4`, `kimi-k3`); two are text-to-speech and are deferred with the audio \
         scope. TWO of the eight were ONE MATCH ARM -- `maple` needs one \
         `crate::rope_layers` row and `spark2_5` needed one `crate::attn_gate` row -- \
         and BOTH closed the same day, `spark2_5` on exactly the row its \
         verdict named and `maple` on that row PLUS one thing no reading of \
         `maple.cpp` alone could have found: `llama-graph.cpp:2228` sends four \
         architectures, `maple` among them, to `ggml_swiglu_clamp`, which clamps the \
         gate BEFORE the SiLU where every other graph clamps the SiLU's output \
         (`frink_moe::ClampForm`). `granite_swa` and `muse-glimmer` closed the same day too, the \
         first on \
         `RopeLayers::FileMask` -- `attention.rope_pattern`, one line of 155 and the \
         FIRST upstream graph that lets the FILE say which layers rotate -- so the \
         count is 6, and the second on two norm facts nothing else upstream has (a \
         WEIGHTLESS RMS on the embeddings and a post-norm epsilon written as a \
         literal in the graph). Four of the eight rows the pin brought in closed the \
         day it moved, `hrm_text` made it five the day after, and `minimax-01` six the \
         day after that, which is what leaves 4: its lightning-attention block is \
         `crate::lightning` on the `AttnShape` seam the Qwen3.5 rows built, its \
         recurrent mask is the same two keys `crate::gdn::recurrent_layers` already \
         read, and the one thing neither reached is the residual topology \
         (`crate::normed_residual`: each sublayer's PRE-NORM output, scaled by a \
         REQUIRED `residual_scale`, REPLACES the stream its branch joins), which is ONE \
         graph of the 155. THEN IT WENT UP AGAIN, 4 to 11, on 2026-10-28, when the pin \
         moved from `5b59b83` to `604cc430` (913 commits, 155 graphs to 169, 13 new \
         names): seven of the thirteen are generic-path candidates and are triaged \
         here -- `kolibri1` and `lfm3` ONE MATCH ARM (table rows on served seams), \
         `flint` NEW CODE on its tokenizer, `beam`, `maion-coder`, `k2-horizon` and \
         `muse-spark` NEW CODE on a scaled residual, a latent MoE, a grouped RMS norm \
         with value experts, and a norm-preserving residual -- two are `dedicated` \
         (`deepseek41`, `glm5-next`) and four are deferred (`gemma-embedding2`, \
         `clef`, `vllm-decision2`, `sensenova_u1`). And 10 the same day: `lfm3` \
         closed on exactly the rows its verdict named (tests/lfm3_graphs.rs), and \
         `kolibri1` moved to NEW CODE when wiring it showed its router ranks \
         `logits + exp_probs_b` BEFORE the sigmoid (`kolibri1.cpp:138`), where every \
         router here adds the bias after it. And 9 on 2026-10-29, when that became \
         `frink_moe::SelectionRule::BiasBeforeGating` and `kolibri1` closed on it \
         (tests/kolibri1_graphs.rs). And 15 on 2026-12-02, when the pin moved from \
         `604cc430` to `ee467158` (985 commits, 169 graphs to 192, 20 new names): \
         six are generic-path candidates and triaged here -- `minicpm5_moe` ONE MATCH \
         ARM, `ergo`, `limite`, `domynedge`, `ricursive` and `clover_moe` NEW CODE \
         (docs/plans/parity-audit-2026-12-02.md at e5b5b25e). And 14 on 2026-12-04, when `flint` \
         closed on the five rows its verdict named (`crate::models::flint`, \
         tests/flint_graphs.rs). And 13 the same day, when `beam` closed on its depth-scaled \
         residual, power-form temperature and biased gate (`crate::models::beam`, \
         tests/beam_graphs.rs), and 12 when `maion-coder` closed on its latent MoE \
         (`crate::models::maion_coder`, tests/maion_coder_graphs.rs), and 11 when `muse-spark` \
         closed on its per-channel residual and the norms around its latent experts \
         (`crate::models::muse_spark`, tests/muse_spark_graphs.rs), and 10 when `k2-horizon` \
         closed on its grouped RMS norm, base-2 softplus gate and value experts \
         (`crate::models::k2_horizon`, tests/k2_horizon_graphs.rs), and 9 when \
         `graniteswitch` closed on its per-token adapter selection \
         (`crate::models::granite_switch`, tests/granite_switch_graphs.rs), and 8 when \
         `minicpm5_moe` closed on the one match arm its verdict named, a required sigmoid \
         gate on the normed input (`crate::models::minicpm5_moe`, \
         tests/minicpm5_moe_graphs.rs), and 7 when `ricursive` closed on its value \
         residual, each layer's V projected from a lerp of its normed input toward the \
         scaled embeddings (`crate::value_residual`, `crate::models::ricursive`, \
         tests/ricursive_graphs.rs), and 6 when `clover_moe` closed on its per-layer \
         expert width (`crate::expert_widths`, `crate::models::clover_moe`, \
         tests/clover_moe_graphs.rs), and 5 when `ergo` closed on its stream-scaled \
         residual and the norm on each expert's output (`crate::residual_form`, \
         `crate::expert_norms`, `crate::models::ergo`, tests/ergo_graphs.rs), and 4 when \
         `limite` closed on its dense cross-layer connections, value embedding, exclusive \
         self-attention and sigmoid logit cap (`crate::mudd`, `crate::value_embd`, \
         `crate::xsa`, `crate::logit_cap`, `crate::models::limite`, tests/limite_graphs.rs), and 3 \
         when `domynedge` closed on its second head width, the sliding layers' heads sized \
         by `attention.key_length_swa` (`crate::swa_head_dims`, `crate::models::domynedge`, \
         tests/domynedge_graphs.rs)"
    );
}

/// The class reaches the message. Two architectures in different
/// classes must not read the same, which is the defect being fixed.
#[test]
fn the_refusal_detail_distinguishes_the_classes() {
    // TWO of the four classes have no rows left. `gemma` was the
    // last FIXTURE-AWAY row and `chatglm` the last ONE MATCH ARM
    // one, and both are audited now, so neither renders a detail at
    // all -- `every_triage_verdict_cites_the_llama_cpp_line...`
    // pins the count that says so. The two live classes are sampled
    // from the catalog; the two empty ones are sampled from
    // `headline()` below, because a class with no rows still has to
    // render distinctly the day something lands in it again.
    //
    // `grovemoe`, which used to be `arctic`, `talkie`, `bitnet`,
    // `smallthinker`, `dbrx`, `olmo`: the sample keeps moving because
    // the rows keep closing. `olmo`'s non-parametric LayerNorm,
    // `dbrx`'s weighted one plus its clamp and its `attn_output_norm`
    // slot, `smallthinker`'s router operand and gated ReLU experts,
    // `bitnet`'s two inner norms, `talkie`'s weightless norms,
    // per-head scalar gain, skip stream and projection gains, and
    // `arctic`'s parallel dense + MoE layer are all implemented now.
    // `grovemoe`'s second expert bank has no single graph to match
    // (its verdict says why).
    let new_code = unaudited_refusal_detail("grovemoe");
    // `phi4` is the only UNKNOWN row left: `mistral`, `mixtral` and
    // `yi` used to be the other three and are refused as strings
    // now (see `NO_UPSTREAM_ARCH`).
    let unknown = unaudited_refusal_detail("phi4");
    // TRIAGE_PENDING is empty now that all 47 are read, so the
    // untriaged branch is exercised through a name the catalog does
    // not carry. The branch has to keep working: it is what a NEW
    // architecture added to the catalog would render until somebody
    // reads it.
    let untriaged = unaudited_refusal_detail("an-arch-nobody-has-read");
    assert!(new_code.contains("NEW CODE"), "{new_code}");
    assert!(unknown.contains("UNKNOWN"), "{unknown}");
    assert!(
        untriaged.contains("not done for `an-arch-nobody-has-read` yet"),
        "{untriaged}"
    );
    for a in [&new_code, &unknown, &untriaged] {
        for b in [&new_code, &unknown, &untriaged] {
            if !std::ptr::eq(a, b) {
                assert_ne!(a, b, "two refusal details are identical");
            }
        }
    }
    // The blocker itself, not only the class label, has to be in the
    // message -- a class with no specifics is the old refusal with a
    // new adjective.
    assert!(new_code.contains("grovemoe.cpp"), "{new_code}");
    assert!(unknown.contains("LLM_ARCH_NAMES"), "{unknown}");
    // The two empty classes still have to be distinguishable.
    let labels = [
        TriageClass::FixtureAway,
        TriageClass::OneMatchArm,
        TriageClass::NewCode,
        TriageClass::Unknown,
    ];
    for (i, a) in labels.iter().enumerate() {
        for b in &labels[i + 1..] {
            assert_ne!(a.label(), b.label());
            assert_ne!(a.headline(), b.headline());
        }
    }
}

/// An architecture nobody has checked is not audited, which is the
/// whole point of the inversion.
#[test]
fn an_unchecked_architecture_is_not_audited() {
    assert!(!is_audited_generic("grovemoe"));
    assert!(!is_audited_generic("phi4"));
    assert!(!is_audited_generic("an-arch-that-does-not-exist"));
}
