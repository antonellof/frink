//! Where the expert-selection bias (`exp_probs_b`) enters the top-k.
//!
//! llama.cpp has two rules, and they pick different experts whenever the
//! bias is not the same for every expert:
//!
//! - `build_moe_ffn` adds the bias to the GATED scores,
//!   `selection_probs = probs + exp_probs_b` (`src/llama-graph.cpp:2276-2280`,
//!   the add at `:2279`), DeepSeek-V3's aux-loss-free rule. Every graph
//!   that hands `build_moe_ffn` its bias takes it.
//! - `src/models/bienenelfe1.cpp:135-141` (`kolibri1.cpp` before
//!   llama.cpp `752103e9`) adds it to the RAW logits,
//!   `selection = logits + exp_probs_b`, ranks that with
//!   `ggml_argsort_top_k`, and hands the ids to `build_moe_ffn` as
//!   `selected_experts_in` with `exp_probs_b = nullptr` (`:149,155`).
//!   `build_moe_ffn` then skips its own selection
//!   (`llama-graph.cpp:2320-2324`), group mask included, and gathers the
//!   weights from `gating(logits)` at those ids (`:2336`).
//!
//! In both the weights are the UNBIASED gated scores; only the ranking
//! differs. Under sigmoid gating `sigmoid` squashes the logits into
//! `(0, 1)`, so a bias of a given size reorders far more experts after
//! the gating than before it.

pub use frink_quant::tie_order::{descending, TieOrder};

use crate::GatingFunction;

/// Where a run's routers rank, which decides the order of equal scores.
/// Experts kept on the host change nothing: llama.cpp's argsort stays with
/// the router, on Metal (seen in its scheduler's log for a file with every
/// `_exps` tensor on the CPU).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RankedOn {
    /// A CPU run, and one on a device whose kernels are not ggml-metal's.
    Host,
    /// A Metal run, with the most threads a threadgroup of the GPU has.
    Metal { threads: usize },
}

/// What a router ranks, as far as ggml-metal tells it apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ranked {
    /// `build_moe_ffn`'s own selection: the gated scores, or those plus
    /// `exp_probs_b`.
    Gated {
        gating: GatingFunction,
        biased: bool,
    },
    /// Anything else: the logits, with a bias or without one, a second
    /// gating of them, scores some groups of which are masked, and a
    /// selection whose graph asks for the ids before the scores.
    Other,
}

impl RankedOn {
    /// This process's.
    pub fn this_run() -> Self {
        #[cfg(feature = "metal")]
        if frink_core::metal_dense_enabled() {
            return Self::Metal {
                threads: frink_core::metal_group_threads(),
            };
        }
        Self::Host
    }

    /// [`Self::ties`] for a router of `n_expert` that ranks by `rule`,
    /// where a kernel and not a route function of this crate takes them.
    pub fn router(
        self,
        rule: SelectionRule,
        gating: GatingFunction,
        biased: bool,
        n_expert: usize,
    ) -> TieOrder {
        self.ties(rule.ranked(gating, biased), n_expert)
    }

    /// The order of `ggml_top_k` over `columns` scores, which chooses what
    /// an indexer reads.
    pub fn top_k(self, columns: usize) -> TieOrder {
        match self {
            Self::Host => TieOrder::LowestIndex,
            Self::Metal { threads } => TieOrder::of_metal_top_k(columns, threads),
        }
    }

    /// The order of `n_expert` of them. ggml-metal fuses a router where
    /// `ggml_metal_fusion_check_topk_moe` matches it, and ranks any other
    /// with its argsort (#1193).
    pub fn ties(self, ranked: Ranked, n_expert: usize) -> TieOrder {
        /// `GGML_METAL_TOPK_MOE_MAX_EXPERTS`.
        const MOST_FUSED: usize = 1024;
        let Self::Metal { threads } = self else {
            return TieOrder::LowestIndex;
        };
        let fused = match ranked {
            Ranked::Gated { gating, biased } => match gating {
                GatingFunction::Softmax => !biased,
                GatingFunction::Sigmoid | GatingFunction::SqrtSoftplus => biased,
            },
            Ranked::Other => false,
        };
        if fused && n_expert <= MOST_FUSED {
            TieOrder::LowestIndex
        } else {
            TieOrder::MetalSort { threads }
        }
    }
}

/// Which ranking a biased router's top-k reads. An enum rather than a
/// `bool`, so a call site names the rule it means and a new rule is a
/// compile error at every `match`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectionRule {
    /// `top_k(gating(logits) + bias)`: `llama-graph.cpp:2279`, the rule
    /// `build_moe_ffn` applies when it is handed `exp_probs_b`.
    BiasAfterGating,
    /// `top_k(logits + bias)`: `bienenelfe1.cpp:138`. The group filter is
    /// not applied, because the ids bypass `build_moe_ffn`'s selection.
    BiasBeforeGating,
    /// `top_k(logits)`, whatever the gating: `llama4`, in `build_moe_ffn`.
    /// Two logits may round to one sigmoid, so ranking that is not the same.
    Logits,
    /// `top_k(sigmoid(logits))`, whatever the gating: `grovemoe`, which
    /// weighs by the softmax, in `build_moe_ffn`.
    SecondSigmoid,
    /// [`Self::BiasAfterGating`] in `k2-horizon.cpp`'s own value router.
    ValueRouter,
}

impl SelectionRule {
    /// The scores the top-k ranks. `probs` is `gating(logits)`; with no
    /// bias both rules rank `probs`, which orders the experts as the raw
    /// logits do for every gating function (each is monotonic, and
    /// softmax shares one denominator).
    pub(crate) fn selection_scores(
        self,
        logits: &[f32],
        probs: &[f32],
        bias: Option<&[f32]>,
    ) -> Vec<f32> {
        match self {
            Self::Logits => return logits.to_vec(),
            Self::SecondSigmoid => return logits.iter().map(|&l| crate::sigmoid(l)).collect(),
            Self::BiasAfterGating | Self::BiasBeforeGating | Self::ValueRouter => {}
        }
        let Some(bias) = bias else {
            return probs.to_vec();
        };
        assert_eq!(
            bias.len(),
            probs.len(),
            "exp_probs_b must have one entry per expert"
        );
        let ranked = match self {
            Self::BiasBeforeGating => logits,
            _ => probs,
        };
        ranked.iter().zip(bias).map(|(s, b)| s + b).collect()
    }

    /// Whether the expert-group filter runs on the selection scores
    /// (`llama-graph.cpp:2289-2316`). Under `BiasBeforeGating` the graph
    /// supplies the ids, and the masked scores are never read.
    pub(crate) fn masks_groups(self) -> bool {
        match self {
            Self::BiasAfterGating | Self::Logits | Self::SecondSigmoid => true,
            Self::BiasBeforeGating | Self::ValueRouter => false,
        }
    }

    /// What ggml-metal is asked to rank.
    pub(crate) fn ranked(self, gating: GatingFunction, biased: bool) -> Ranked {
        match self {
            Self::BiasBeforeGating if biased => Ranked::Other,
            Self::BiasAfterGating | Self::BiasBeforeGating => Ranked::Gated { gating, biased },
            Self::Logits | Self::SecondSigmoid | Self::ValueRouter => Ranked::Other,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::descending;
    use super::SelectionRule::{BiasAfterGating, BiasBeforeGating};
    use super::{Ranked, SelectionRule, TieOrder};
    use crate::{route_top_k_biased, route_top_k_grouped_biased, GatingFunction, RankedOn};

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    /// Expert 0 has the largest logit; expert 2 the largest bias. After
    /// the sigmoid the logit gap 3.0 vs -0.5 shrinks to 0.95 vs 0.38,
    /// so a bias of 2 lifts expert 2 to the top; on the raw logits the
    /// same bias leaves it at 1.5, under expert 0's 3.0.
    const LOGITS: [f32; 4] = [3.0, 0.0, -0.5, 0.5];
    const BIAS: [f32; 4] = [0.0, 0.0, 2.0, 0.25];

    /// Sabotage: compare with `total_cmp`; red for the NaN with a sign.
    #[test]
    fn a_nan_is_ranked_first_and_all_else_by_size() {
        let s = [0.5, -f32::NAN, f32::INFINITY, -0.0, 0.0, f32::NAN, -1.0];
        let mut ids: Vec<usize> = (0..s.len()).collect();
        ids.sort_unstable_by(|&a, &b| descending(s[a], s[b]).then(a.cmp(&b)));
        assert_eq!(ids, [1, 5, 2, 0, 3, 4, 6]);
    }

    #[test]
    fn the_two_rules_pick_different_experts() {
        let route = |rule| {
            route_top_k_biased(
                &LOGITS,
                Some(&BIAS),
                rule,
                1,
                GatingFunction::Sigmoid,
                false,
                1.0,
                RankedOn::Host,
            )
        };
        let after = route(BiasAfterGating);
        let before = route(BiasBeforeGating);
        assert_eq!(after.expert_ids, vec![2], "sigmoid(l) + b");
        assert_eq!(before.expert_ids, vec![0], "l + b");
        // Both weigh by the UNBIASED sigmoid at the chosen id.
        assert_eq!(after.weights, vec![sigmoid(LOGITS[2])]);
        assert_eq!(before.weights, vec![sigmoid(LOGITS[0])]);
    }

    /// k = 2 with renormalisation, the shape `bienenelfe1` runs: the sets
    /// differ, and each set's weights sum to one over its own members.
    #[test]
    fn the_rules_disagree_on_a_top_two_and_both_renormalise() {
        let route = |rule| {
            route_top_k_biased(
                &LOGITS,
                Some(&BIAS),
                rule,
                2,
                GatingFunction::Sigmoid,
                true,
                1.0,
                RankedOn::Host,
            )
        };
        let after = route(BiasAfterGating);
        let before = route(BiasBeforeGating);
        assert_eq!(after.expert_ids, vec![2, 0]);
        assert_eq!(before.expert_ids, vec![0, 2]);
        let mut a = after.expert_ids.clone();
        let mut b = before.expert_ids.clone();
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b, "this pair agrees as a SET; the next one does not");
        let after3 = route_top_k_biased(
            &LOGITS,
            Some(&[0.0, 0.0, 2.0, 0.9]),
            BiasAfterGating,
            2,
            GatingFunction::Sigmoid,
            true,
            1.0,
            RankedOn::Host,
        );
        let before3 = route_top_k_biased(
            &LOGITS,
            Some(&[0.0, 0.0, 2.0, 0.9]),
            BiasBeforeGating,
            2,
            GatingFunction::Sigmoid,
            true,
            1.0,
            RankedOn::Host,
        );
        // sigmoid + b: [0.95, 0.5, 2.38, 1.52] -> {2, 3};
        // l + b:       [3.0, 0.0, 1.5, 1.4]    -> {0, 2}.
        assert_eq!(after3.expert_ids, vec![2, 3]);
        assert_eq!(before3.expert_ids, vec![0, 2]);
        for d in [&after, &before, &after3, &before3] {
            let sum: f32 = d.weights.iter().sum();
            assert!((sum - 1.0).abs() < 1e-6, "{d:?}");
        }
    }

    /// Without a bias there is nothing for the rules to disagree about.
    #[test]
    fn without_a_bias_the_rules_agree() {
        for gating in [
            GatingFunction::Softmax,
            GatingFunction::Sigmoid,
            GatingFunction::SqrtSoftplus,
        ] {
            let a = route_top_k_biased(
                &LOGITS,
                None,
                BiasAfterGating,
                2,
                gating,
                true,
                1.0,
                RankedOn::Host,
            );
            let b = route_top_k_biased(
                &LOGITS,
                None,
                BiasBeforeGating,
                2,
                gating,
                true,
                1.0,
                RankedOn::Host,
            );
            assert_eq!(a.expert_ids, b.expert_ids, "{gating:?}");
            assert_eq!(a.weights, b.weights, "{gating:?}");
        }
    }

    /// `bienenelfe1`'s ids bypass the group block, so two groups of two
    /// with one group kept must not confine a `BiasBeforeGating` pick.
    #[test]
    fn bias_before_gating_ignores_the_group_filter() {
        let route = |rule| {
            route_top_k_grouped_biased(
                &LOGITS,
                Some(&[0.0; 4]),
                rule,
                2,
                1,
                2,
                GatingFunction::Sigmoid,
                false,
                1.0,
                RankedOn::Host,
            )
        };
        // Groups {0, 1} and {2, 3}; the first wins on its top two, so
        // the grouped rule takes both of its experts.
        assert_eq!(route(BiasAfterGating).expert_ids, vec![0, 1]);
        assert_eq!(route(BiasBeforeGating).expert_ids, vec![0, 3]);
    }

    /// Which routers ggml-metal fuses, as its log showed them for the
    /// fixtures of each graph (#1193).
    ///
    /// Sabotage: fuse a softmax with a bias, or a sigmoid without; red.
    #[test]
    fn a_router_ggml_metal_does_not_fuse_is_ranked_by_its_argsort() {
        use GatingFunction::{Sigmoid, Softmax, SqrtSoftplus};
        let metal = RankedOn::Metal { threads: 1024 };
        let sort = TieOrder::MetalSort { threads: 1024 };
        let gated = |gating, biased| Ranked::Gated { gating, biased };
        for (ranked, fused) in [
            (gated(Softmax, false), true),       // qwen3moe
            (gated(Softmax, true), false),       // ernie4_5-moe
            (gated(Sigmoid, false), false),      // smallthinker
            (gated(Sigmoid, true), true),        // glm4moe
            (gated(SqrtSoftplus, true), true),   // deepseek4
            (gated(SqrtSoftplus, false), false), // by the rule alone
            (Ranked::Other, false),              // gpt-oss
        ] {
            let want = if fused { TieOrder::LowestIndex } else { sort };
            assert_eq!(metal.ties(ranked, 6), want, "{ranked:?}");
            assert_eq!(metal.ties(ranked, 1025), sort, "{ranked:?}");
            assert_eq!(RankedOn::Host.ties(ranked, 6), TieOrder::LowestIndex);
        }
    }

    /// On the CPU as on Metal: `llama4` ranks its logits, which differ where
    /// their sigmoids are both 1, and `grovemoe` a sigmoid, which is equal
    /// where its softmax is not (`llama-graph.cpp:2592-2600`).
    ///
    /// Sabotage: rank `probs` under either rule; red.
    #[test]
    fn two_graphs_rank_something_other_than_they_weigh_by() {
        let logits = [30.0, 40.0, 1.0];
        let pick = |rule, gating| {
            let on = RankedOn::Host;
            route_top_k_biased(&logits, None, rule, 1, gating, false, 1.0, on).expert_ids
        };
        assert_eq!(sigmoid(30.0), sigmoid(40.0));
        assert_eq!(pick(SelectionRule::Logits, GatingFunction::Sigmoid), [1]);
        assert_eq!(pick(BiasAfterGating, GatingFunction::Sigmoid), [0]);
        assert_eq!(
            pick(SelectionRule::SecondSigmoid, GatingFunction::Softmax),
            [0]
        );
        assert_eq!(pick(BiasAfterGating, GatingFunction::Softmax), [1]);
    }

    /// Five saturated sigmoids of six: what each route takes of equal scores.
    ///
    /// Sabotage: hand any of the routes the other order; red.
    #[test]
    fn a_route_takes_equal_scores_in_its_graphs_order() {
        use GatingFunction::{Sigmoid, Softmax};
        let logits = [-1.0, 50.0, 60.0, 41.0, 51.0, 61.0];
        let on = RankedOn::Metal { threads: 1024 };
        let sorted =
            TieOrder::MetalSort { threads: 1024 }.top_k(&[0.0, 1.0, 1.0, 1.0, 1.0, 1.0], 2);
        assert_eq!(sorted, [1, 3]);
        let plain = |on| crate::route_top_k(&logits, 2, Sigmoid, false, on).expert_ids;
        assert_eq!(plain(on), sorted);
        assert_eq!(plain(RankedOn::Host), [1, 2]);
        let by = |rule, gating, bias: Option<&[f32]>, groups| {
            route_top_k_grouped_biased(&logits, bias, rule, groups, 1, 2, gating, false, 1.0, on)
                .expert_ids
        };
        let none = [0.0; 6];
        assert_eq!(by(BiasAfterGating, Sigmoid, Some(&none), 1), [1, 2]);
        assert_eq!(
            by(SelectionRule::ValueRouter, Sigmoid, Some(&none), 1),
            sorted
        );
        // The two graphs that rank something other than they weigh by.
        assert_eq!(by(SelectionRule::Logits, Sigmoid, None, 1), [5, 2]);
        assert_eq!(by(SelectionRule::SecondSigmoid, Softmax, None, 1), sorted);
        assert_eq!(by(BiasAfterGating, Softmax, None, 1), [5, 2]);
        // Two groups of equal sums, then the survivors of one.
        let group = TieOrder::MetalSort { threads: 1024 }.top_k(&[2.0; 2], 1)[0];
        let in_group = by(BiasAfterGating, Sigmoid, None, 2);
        assert!(in_group.iter().all(|e| e / 3 == group), "{in_group:?}");
        // gpt-oss ranks the logits: two that differ are never equal.
        let near = [1.0, 30.0, 30.000002, 2.0];
        assert_eq!(
            crate::route_top_k_softmax_weight(&near, 1, on).expert_ids,
            [2]
        );
    }
}
