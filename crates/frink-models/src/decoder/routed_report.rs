//! The experts a batched Metal launch chose, handed to whoever watches
//! (`crate::routing_watch`, `frink_metal::routed_log`).

use frink_metal::routed_log::{Routed, RoutedLog, RoutedSlot};

use super::Decoder;

impl Decoder {
    /// Where layer `l` writes its choices in a launch that reports to
    /// `log`, `None` while nobody watches it.
    pub(super) fn report_to<'a>(&self, l: usize, log: &'a RoutedLog) -> Option<RoutedSlot<'a>> {
        let counts = &self.layer_for(l).moe.activation_counts;
        counts.is_watched().then(|| log.slot(l))
    }

    /// What a launch that finished chose, each layer under its index.
    pub(super) fn observe_routed(&self, routed: Vec<Routed>) {
        for (l, experts) in routed {
            self.layer_for(l).moe.activation_counts.observe(experts);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::decoder::ExpertBacking;
    use crate::routing_watch::Watching;
    use crate::ssm_block::SsmBlock;
    use crate::{Decoder, Engine};
    use frink_core::weight_matrix::{HostScope, QuantKind, WeightBytes, WeightMatrix};

    /// `m`, f32, as Q8_0 with zeros up to `rows` and to a whole block of
    /// columns.
    fn as_q8_0(m: &mut WeightMatrix, rows: usize) {
        let Some(t) = m.f32_rows().filter(|_| m.cols() > 0) else {
            return;
        };
        let cols = m.cols().next_multiple_of(32);
        let mut data = Vec::new();
        for r in 0..rows {
            let mut row = vec![0f32; cols];
            if r < m.rows() {
                row[..m.cols()].copy_from_slice(&t.data[r * m.cols()..][..m.cols()]);
            }
            data.extend(frink_quant::quantize_q8_0(&row));
        }
        *m = WeightMatrix::Quantized {
            data: WeightBytes::Owned(data),
            rows,
            cols,
            kind: QuantKind::Q8_0,
        };
    }

    /// A gated delta-net model with routed layers, of kinds the run has
    /// kernels for.
    fn hybrid() -> Decoder {
        let path = format!(
            "{}/tests/fixtures/qwen35moe_fused_tiny.gguf",
            env!("CARGO_MANIFEST_DIR")
        );
        let file = frink_gguf::ShardedGguf::open(&path).unwrap();
        let config = crate::ModelConfig::from_gguf(&file).unwrap();
        let mut d = Decoder::from_gguf(&path, config).unwrap();
        for layer in &mut d.layers {
            let a = &mut layer.attn;
            let mut all = vec![&mut a.q_proj, &mut a.k_proj, &mut a.v_proj, &mut a.o_proj];
            if let Some(SsmBlock::Gdn(g)) = &mut a.ssm {
                all.extend([&mut g.qkv, &mut g.z_proj, &mut g.out_proj]);
                all.extend([&mut g.beta_alpha.beta, &mut g.beta_alpha.alpha]);
            }
            for m in all {
                let rows = m.rows();
                as_q8_0(m, rows);
            }
            for e in &mut layer.moe.shared_experts {
                let (units, out) = (e.gate.rows().next_multiple_of(32), e.down.rows());
                as_q8_0(&mut e.gate, units);
                as_q8_0(&mut e.up, units);
                as_q8_0(&mut e.down, out);
            }
            if let ExpertBacking::Resident(experts) = &layer.moe.experts {
                layer.moe.packed_q4 = crate::loader::pack_experts(experts);
            }
        }
        d
    }

    /// A prompt through the run of recurrent layers, and on through the
    /// attention layer after it: an onlooker is told what the host body
    /// chooses for the same rows, layer by layer.
    #[test]
    #[ignore = "needs an Apple Metal GPU"]
    fn a_hybrid_prompt_reports_what_the_host_chooses() {
        if frink_metal::gpu::probe().is_none() {
            return;
        }
        let d = hybrid();
        let (n, rows) = (d.config.n_layers, 40);
        let mut hidden = vec![0.1; rows * d.config.hidden_dim];
        let mut kv = d.config.new_kv_caches();
        let end = d.metal_prefill_run_from(0, n, 0, &mut hidden, rows, &mut kv, None);
        assert_eq!(end, Some(3), "the device runs the recurrent layers");

        let layers = d.expert_map().layers;
        assert_eq!(layers.len(), n);
        let _watching = Watching::start(layers.iter().map(|l| l.counts.clone()).collect());
        let known = || -> Vec<Vec<u64>> {
            let mut all = vec![Vec::new(); n];
            for (l, out) in layers.iter().zip(&mut all) {
                l.counts.known_into(out);
            }
            all
        };
        // Of the simple prompts one without a near tie, which the device's
        // half-precision tiles may settle the other way.
        let tokens: Vec<usize> = (0..rows).map(|i| (i * 11 + 3) % 40).collect();
        let chosen = || {
            let before = known();
            d.forward_batch(&tokens, 0, &mut d.config.new_kv_caches());
            let after = known().into_iter().zip(before);
            after
                .map(|(a, b)| a.iter().zip(b).map(|(a, b)| a - b).collect())
                .collect::<Vec<Vec<u64>>>()
        };
        let device = chosen();
        let _host = HostScope::new();
        assert_eq!(device, chosen());
    }
}
