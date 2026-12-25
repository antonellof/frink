//! Per-token adapter selection: `src/models/granite-switch.cpp` at the
//! pin.
//!
//! The file carries `n_adapters` LoRA adapters stacked over a slot
//! dimension, slot 0 being the zero adapter the converter writes
//! (`conversion/granite.py`, `_lora_a` / `_lora_b`), and an activation
//! token per adapter. Three things happen per token that no other graph
//! does:
//!
//! 1. **Substitution** (`:176-179,250`): an activation token
//!    is EMBEDDED as its substitute id ([`AdapterSwitch::substitute`],
//!    applied in `Decoder::embed_token`, the one embedding site). The
//!    router below still reads the token itself.
//! 2. **The router layer** (`:56-71,262-286`): one extra KV layer past
//!    the last block (`n_layer_all = n_real + 1`, so libllama's KV cache
//!    holds it like any other, `llama-kv-cache.cpp:102`): one head of
//!    `n_embd_head` lanes, no RoPE (`llama-hparams.cpp:349-353`),
//!    `kq_scale = 1`. Only lane 0 carries anything: `Q = 1`,
//!    `K = +gain` on an activation token and `-gain` otherwise,
//!    `V = slot` or `0`. Row 0 of its causal output, clamped to
//!    `[0, n_adapters]` and rounded, is the token's slot: one visible
//!    activation token dominates the softmax and its slot comes back.
//!    [`Decoder::route_row`] is that layer, on the cache at index
//!    `n_layers` (`ModelConfig::kv_layer_count`), through the same
//!    [`KvStep`] backings the layers use; every host body calls it row
//!    by row, in order, before the layer loop.
//! 3. **The switched deltas** (`:194-220,355-357,378,401-405`): all seven
//!    projections add `B[slot] (A[slot] x)` from `{in, rank, n_slots}` /
//!    `{rank, out, n_slots}` tensors ([`SwitchedLora`]). Q, K and V take
//!    theirs on the fused projection's slices before RoPE; O, gate, up
//!    and down right after their base matmul. Each bank is a pair of
//!    [`SlotBank`]s, the stacked-tensor type the value experts use.
//!
//! No fused kernel does any of this: `Decoder::metal_can_serve_scaled_layers`
//! refuses a model whose `ModelConfig::adapter_switch` is set, which keeps
//! every Metal, CUDA and Vulkan stack off it, and the device embedding
//! gathers refuse it too (they would gather the unsubstituted token).

use std::collections::BTreeMap;

use frink_core::attention::causal_gqa_attention_row;
use frink_core::weight_matrix::WeightMatrix;
use frink_gguf::{GgufValue, TensorSource};

use crate::decoder::{Decoder, KvStep, LayerWeights};
use crate::loader::LoadError;
use crate::slot_bank::SlotBank;

/// `llama_model_granite_switch::router_gain`'s default
/// (`models.h:2065`), for a file without `adapters.router_gain`.
pub const DEFAULT_ROUTER_GAIN: f32 = 15.0;

/// `:29-35`: the bound on the two counts that size tensors.
const MAX_COUNT: u64 = 4096;

/// `LLAMA_MAX_LAYERS` (`llama-hparams.h`), which `:61-64` holds the block
/// count under so the router layer has an index.
const LLAMA_MAX_LAYERS: usize = 512;

/// Every row's adapter slot, in row order, or `None` on a model without
/// an adapter switch. Handed to every projection site of the host bodies.
pub type AdapterSlots<'a> = Option<&'a [usize]>;

/// One activation token's slot and substitute (`:48-54`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdapterToken {
    /// Adapter `i` is stacked slot `i + 1`; slot 0 is the zero adapter.
    pub slot: usize,
    /// The id embedded in its place.
    pub substitute: usize,
}

/// The `{arch}.adapters.*` keys, as `load_arch_hparams` reads them.
#[derive(Debug, Clone, PartialEq)]
pub struct AdapterSwitch {
    /// `adapters.count`, REQUIRED (`:25`). The stacked tensors hold one
    /// more slot than this.
    pub n_adapters: usize,
    /// `adapters.lora_rank`, REQUIRED (`:26`).
    pub lora_rank: usize,
    /// `adapters.router_gain`, optional (`:27`).
    pub router_gain: f32,
    /// Activation token to its slot and substitute. A later adapter
    /// naming the same token overwrites the earlier one, as the two
    /// `unordered_map` assignments at `:52-53` do.
    pub tokens: BTreeMap<usize, AdapterToken>,
}

impl AdapterSwitch {
    /// The keys of `file` under `arch`, checked as `:25-71` and
    /// `load_arch_tensors` (`:84-91`) check them; `n_vocab` bounds the
    /// substitutes, which index the embedding.
    pub fn from_file(
        file: &dyn TensorSource,
        arch: &str,
        n_vocab: usize,
        n_layers: usize,
    ) -> Result<Self, String> {
        let key = |s: &str| format!("{arch}.adapters.{s}");
        let required = |s: &str| {
            file.metadata_u64(&key(s)).ok_or_else(|| {
                format!(
                    "`{}` is absent; granite-switch.cpp:25-26 read it REQUIRED",
                    key(s)
                )
            })
        };
        let n_adapters = required("count")?;
        let lora_rank = required("lora_rank")?;
        if n_adapters > MAX_COUNT {
            return Err(format!(
                "graniteswitch: invalid adapter count {n_adapters} (granite-switch.cpp:30-32)"
            ));
        }
        if lora_rank > MAX_COUNT {
            return Err(format!(
                "graniteswitch: invalid lora rank {lora_rank} (granite-switch.cpp:33-35)"
            ));
        }
        let router_gain = file
            .metadata(&key("router_gain"))
            .and_then(GgufValue::as_f32)
            .unwrap_or(DEFAULT_ROUTER_GAIN);
        let ids = |s: &str| -> Result<Vec<i64>, String> {
            let missing = || {
                format!(
                    "`{}` is absent or not an integer array; granite-switch.cpp:39-40 read it \
                     REQUIRED",
                    key(s)
                )
            };
            match file.metadata(&key(s)) {
                Some(GgufValue::Array(items)) => items.iter().map(as_i64).collect::<Option<_>>(),
                _ => None,
            }
            .ok_or_else(missing)
        };
        let activate = ids("token_ids_activate")?;
        let substitute = ids("token_ids_substitute")?;
        if activate.len() as u64 != n_adapters || substitute.len() as u64 != n_adapters {
            return Err(format!(
                "graniteswitch: adapter token id arrays ({} activate, {} substitute) do not \
                 match adapter count {n_adapters} (granite-switch.cpp:42-46)",
                activate.len(),
                substitute.len()
            ));
        }
        // `:84-91`: the substitutes index `token_embd` rows directly.
        if let Some(&sub) = substitute
            .iter()
            .find(|&&s| s < 0 || s as u64 >= n_vocab as u64)
        {
            return Err(format!(
                "graniteswitch: substitute token id {sub} out of range [0, {n_vocab}) \
                 (granite-switch.cpp:84-91)"
            ));
        }
        if n_layers >= LLAMA_MAX_LAYERS {
            return Err(format!(
                "graniteswitch: block count {n_layers} exceeds LLAMA_MAX_LAYERS \
                 (granite-switch.cpp:61-64)"
            ));
        }
        let mut tokens = BTreeMap::new();
        for (i, (&act, &sub)) in activate.iter().zip(&substitute).enumerate() {
            // A negative activation id is no token at all: it never
            // matches `ubatch->token[i]` upstream either.
            if act >= 0 {
                tokens.insert(
                    act as usize,
                    AdapterToken {
                        slot: i + 1,
                        substitute: sub as usize,
                    },
                );
            }
        }
        Ok(Self {
            n_adapters: n_adapters as usize,
            lora_rank: lora_rank as usize,
            router_gain,
            tokens,
        })
    }

    /// The id `token` is embedded as (`:176-179,250`).
    pub fn substitute(&self, token: usize) -> usize {
        self.tokens.get(&token).map_or(token, |t| t.substitute)
    }

    /// Lane 0 of the router's K and V for `token` (`:164-174`).
    pub fn router_lanes(&self, token: usize) -> (f32, f32) {
        match self.tokens.get(&token) {
            Some(t) => (self.router_gain, t.slot as f32),
            None => (-self.router_gain, 0.0),
        }
    }

    /// The slot lane 0 of the router's output names (`:280-285`):
    /// clamped to `[0, n_adapters]`, rounded half away from zero
    /// (`ggml_round` is `roundf`).
    pub fn slot_of(&self, attended: f32) -> usize {
        attended.clamp(0.0, self.n_adapters as f32).round() as usize
    }
}

fn as_i64(v: &GgufValue) -> Option<i64> {
    match v {
        GgufValue::I8(x) => Some(*x as i64),
        GgufValue::I16(x) => Some(*x as i64),
        GgufValue::I32(x) => Some(*x as i64),
        GgufValue::I64(x) => Some(*x),
        other => other.as_u64().and_then(|x| i64::try_from(x).ok()),
    }
}

/// One projection's stacked LoRA: `A` is `{in, rank, n_slots}` and `B`
/// `{rank, out, n_slots}` on disk (`:113-130`).
#[derive(Debug)]
pub struct LoraBank {
    pub a: SlotBank,
    pub b: SlotBank,
}

impl LoraBank {
    /// `blk.{l}.{base}.lora_a` / `.lora_b`, both REQUIRED (`:113-130`).
    fn load(
        file: &impl TensorSource,
        l: usize,
        base: &str,
        switch: &AdapterSwitch,
        cols: usize,
        rows: usize,
    ) -> Result<Self, LoadError> {
        let n = switch.n_adapters + 1;
        let rank = switch.lora_rank;
        Ok(Self {
            a: SlotBank::load(
                file,
                &format!("blk.{l}.{base}.lora_a"),
                n,
                rank,
                cols,
                "granite-switch.cpp:113-130 {in, rank, n_adapters + 1}",
            )?,
            b: SlotBank::load(
                file,
                &format!("blk.{l}.{base}.lora_b"),
                n,
                rows,
                rank,
                "granite-switch.cpp:113-130 {rank, out, n_adapters + 1}",
            )?,
        })
    }

    /// `out[r] += B[slots[r]] (A[slots[r]] x[r])` for every row of
    /// `x`, which is `slots.len()` rows back to back
    /// (`build_switched_lora_delta`, `:194-209`).
    pub fn add_rows(&self, x: &[f32], slots: &[usize], out: &mut [f32]) {
        let rows = slots.len();
        if rows == 0 {
            return;
        }
        let (cols, width) = (x.len() / rows, out.len() / rows);
        for ((xr, or), &s) in x
            .chunks_exact(cols)
            .zip(out.chunks_exact_mut(width))
            .zip(slots)
        {
            let d = self.b.apply(s, &self.a.apply(s, xr));
            for (o, d) in or.iter_mut().zip(d) {
                *o += d;
            }
        }
    }
}

/// One layer's seven banks (`switch_lora`, `:113-130`).
#[derive(Debug)]
pub struct SwitchedLora {
    pub q: LoraBank,
    pub k: LoraBank,
    pub v: LoraBank,
    pub o: LoraBank,
    pub gate: LoraBank,
    pub up: LoraBank,
    pub down: LoraBank,
}

impl SwitchedLora {
    /// Layer `l`'s banks, each at the width of the projection it
    /// decorates.
    pub fn load(
        file: &impl TensorSource,
        l: usize,
        switch: &AdapterSwitch,
        layer: &LayerWeights,
    ) -> Result<Self, LoadError> {
        let attn = &layer.attn;
        let (n_embd, q_width, kv_width) =
            (attn.q_proj.cols(), attn.q_proj.rows(), attn.k_proj.rows());
        let n_ff = layer.moe.with_expert(0, |ex| ex.gate.rows());
        let bank = |base: &str, cols: usize, rows: usize| {
            LoraBank::load(file, l, base, switch, cols, rows)
        };
        Ok(Self {
            q: bank("attn_q", n_embd, q_width)?,
            k: bank("attn_k", n_embd, kv_width)?,
            v: bank("attn_v", n_embd, kv_width)?,
            o: bank("attn_output", q_width, n_embd)?,
            gate: bank("ffn_gate", n_embd, n_ff)?,
            up: bank("ffn_up", n_embd, n_ff)?,
            down: bank("ffn_down", n_ff, n_embd)?,
        })
    }
}

/// The slots a layer with banks must be handed.
fn slots_for<'a>(slots: AdapterSlots<'a>, rows: usize) -> &'a [usize] {
    let slots = slots.expect("a layer with switched LoRA banks was run without its adapter slots");
    assert_eq!(slots.len(), rows, "one adapter slot per row");
    slots
}

impl Decoder {
    /// The slots the router layer picks for `tokens` as one fresh
    /// sequence, or `None` on a model without an adapter switch: what
    /// every body computes before its layer loop, on a cache of its own
    /// here so a caller can see the routing without running the layers.
    pub fn route_tokens(&self, tokens: &[usize]) -> Option<Vec<usize>> {
        let switch = self.config.adapter_switch.as_ref()?;
        let router = self.config.n_layers;
        let (n_kv_heads, head_dim, v_head_dim) = self.config.layer_cache_geometry(router);
        let mut cache = frink_core::cache::KvCache::new_split(n_kv_heads, head_dim, v_head_dim)
            .with_types(self.config.layer_kv_types(router));
        Some(
            tokens
                .iter()
                .map(|&t| self.route_row(switch, t, KvStep::Batched(&mut cache)))
                .collect(),
        )
    }

    /// The router layer for one row (`:262-286`): pushes the row's lanes
    /// into the router's cache through `kv`, attends over everything that
    /// sequence holds, and answers the row's adapter slot.
    ///
    /// Called row by row, in order, by every host body, so a later row
    /// of a batch sees the earlier ones: the causal mask, with no second
    /// attention body.
    pub(crate) fn route_row(&self, switch: &AdapterSwitch, token: usize, kv: KvStep<'_>) -> usize {
        let head_dim = self.config.head_dim;
        let (k0, v0) = switch.router_lanes(token);
        let lane = |x: f32| {
            let mut row = vec![0f32; head_dim];
            row[0] = x;
            row
        };
        let (k, v) = (lane(k0), lane(v0));
        // `Q = 1` at `kq_scale = 1` (`:162,276`), through a kernel that
        // scales by `1/sqrt(head_dim)`: the compensation
        // `Decoder::apply_attention_scale` makes for every other scale.
        let q = lane((head_dim as f32).sqrt());
        let out = match kv {
            KvStep::Decode(cache) | KvStep::Batched(cache) => {
                cache
                    .push(&k, &v)
                    .expect("unbounded/planned KvCache growth is infallible");
                causal_gqa_attention_row(
                    &q,
                    cache.k_rows(),
                    cache.v_rows(),
                    1,
                    1,
                    head_dim,
                    head_dim,
                    cache.rows(),
                    None,
                    None,
                    None,
                    None,
                    self.config.attn_graph(1),
                )
            }
            KvStep::Paged { cache, stores } => {
                let router = self.config.n_layers;
                {
                    let mut store = stores.write(router);
                    cache
                        .push(&mut store, &k, &v)
                        .expect("every caller reserves this row's pages before the stack runs");
                }
                let store = stores.read(router);
                frink_core::causal_gqa_attention_paged_sinks(
                    &q,
                    &store,
                    cache.block_table(),
                    1,
                    1,
                    head_dim,
                    cache.seq_len(),
                    None,
                    None,
                    None,
                    None,
                    self.config.attn_graph(1),
                )
            }
        };
        switch.slot_of(out[0])
    }

    /// Q, K and V's switched deltas for `rows` rows of `normed`, on the
    /// projections' outputs before anything else touches them
    /// (`:355-357`). Nothing on a layer without banks.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_switched_qkv(
        layer: &LayerWeights,
        normed: &[f32],
        slots: AdapterSlots<'_>,
        rows: usize,
        q: &mut [f32],
        k: &mut [f32],
        v: &mut [f32],
    ) {
        if let Some(sw) = &layer.switch {
            let slots = slots_for(slots, rows);
            sw.q.add_rows(normed, slots, q);
            sw.k.add_rows(normed, slots, k);
            sw.v.add_rows(normed, slots, v);
        }
    }

    /// `wo`'s switched delta (`:378`, `build_switched_lora_mm`).
    pub(crate) fn add_switched_o(
        layer: &LayerWeights,
        attn_out: &[f32],
        slots: AdapterSlots<'_>,
        rows: usize,
        projected: &mut [f32],
    ) {
        if let Some(sw) = &layer.switch {
            sw.o.add_rows(attn_out, slots_for(slots, rows), projected);
        }
    }

    /// The switched FFN (`:401-405`) for `rows` rows of `normed`, or
    /// `None` on a layer without banks: `silu(gate x + dg) * (up x + du)`,
    /// then `down` plus its own delta on that product.
    pub(crate) fn switched_ffn_rows(
        &self,
        layer_idx: usize,
        layer: &LayerWeights,
        normed: &[f32],
        slots: AdapterSlots<'_>,
        rows: usize,
    ) -> Option<Vec<f32>> {
        let sw = layer.switch.as_ref()?;
        let slots = slots_for(slots, rows);
        let act = self.config.layer_ffn_acts(layer_idx).dense;
        let apply = |m: &WeightMatrix, x: &[f32]| {
            if rows == 1 {
                m.apply(x)
            } else {
                m.apply_batch(x, rows)
            }
        };
        Some(layer.moe.with_expert(0, |ex| {
            let mut gate = apply(&ex.gate, normed);
            let mut up = apply(&ex.up, normed);
            sw.gate.add_rows(normed, slots, &mut gate);
            sw.up.add_rows(normed, slots, &mut up);
            let activated = act.apply(&gate, &up);
            let mut down = apply(&ex.down, &activated);
            sw.down.add_rows(&activated, slots, &mut down);
            down
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frink_core::tensor::Tensor;

    fn m(rows: usize, cols: usize, seed: f32) -> WeightMatrix {
        let data = (0..rows * cols)
            .map(|i| ((i as f32 * 0.61 + seed).sin()) * 0.5)
            .collect();
        WeightMatrix::F32(Tensor::new(data, vec![rows, cols]))
    }

    fn switch() -> AdapterSwitch {
        let mut tokens = BTreeMap::new();
        tokens.insert(
            7,
            AdapterToken {
                slot: 1,
                substitute: 4,
            },
        );
        tokens.insert(
            19,
            AdapterToken {
                slot: 3,
                substitute: 6,
            },
        );
        AdapterSwitch {
            n_adapters: 3,
            lora_rank: 2,
            router_gain: 15.0,
            tokens,
        }
    }

    /// `:164-179`: the lanes and the substitution, by token.
    #[test]
    fn the_lanes_and_substitutes_are_the_graphs() {
        let s = switch();
        assert_eq!(s.router_lanes(7), (15.0, 1.0));
        assert_eq!(s.router_lanes(19), (15.0, 3.0));
        assert_eq!(s.router_lanes(8), (-15.0, 0.0));
        assert_eq!(
            (s.substitute(7), s.substitute(19), s.substitute(8)),
            (4, 6, 8)
        );
    }

    /// `:283-284`: clamp to the adapter count, then round half away
    /// from zero.
    #[test]
    fn the_slot_is_clamped_then_rounded() {
        let s = switch();
        for (x, want) in [
            (-0.7, 0),
            (0.49, 0),
            (0.5, 1),
            (1.5, 2),
            (2.4999, 2),
            (2.5, 3),
            (7.0, 3),
        ] {
            assert_eq!(s.slot_of(x), want, "{x}");
        }
    }

    /// A file's `adapters.*` keys, with `set` replacing, adding or
    /// (`None`) dropping keys.
    fn keys(set: &[(&str, Option<GgufValue>)]) -> crate::test_source::StubSource {
        let ids = |v: &[i32]| GgufValue::Array(v.iter().map(|&x| GgufValue::I32(x)).collect());
        let mut keys = vec![
            ("count", Some(GgufValue::U32(3))),
            ("lora_rank", Some(GgufValue::U32(4))),
            ("token_ids_activate", Some(ids(&[7, 41, 19]))),
            ("token_ids_substitute", Some(ids(&[44, 45, 46]))),
        ];
        for (k, v) in set {
            match keys.iter_mut().find(|(have, _)| have == k) {
                Some(slot) => slot.1 = v.clone(),
                None => keys.push((k, v.clone())),
            }
        }
        let mut src = crate::test_source::StubSource::with_tensors(&[]);
        for (k, v) in keys {
            if let Some(v) = v {
                src = src.with_key(&format!("graniteswitch.adapters.{k}"), v);
            }
        }
        src
    }

    #[test]
    fn a_complete_file_reads_as_the_graph_reads_it() {
        let got = AdapterSwitch::from_file(&keys(&[]), "graniteswitch", 48, 2).unwrap();
        assert_eq!(got.router_gain, DEFAULT_ROUTER_GAIN, "models.h:2065");
        assert_eq!((got.n_adapters, got.lora_rank), (3, 4));
        assert_eq!(
            got.tokens[&41],
            AdapterToken {
                slot: 2,
                substitute: 45
            }
        );
        let gained = keys(&[("router_gain", Some(GgufValue::F32(0.5)))]);
        let got = AdapterSwitch::from_file(&gained, "graniteswitch", 48, 2).unwrap();
        assert_eq!(got.router_gain, 0.5);
        // `:52-53`: a later adapter naming the same token wins.
        let ids = GgufValue::Array(vec![
            GgufValue::I32(7),
            GgufValue::I32(9),
            GgufValue::I32(7),
        ]);
        let twice = keys(&[("token_ids_activate", Some(ids))]);
        let got = AdapterSwitch::from_file(&twice, "graniteswitch", 48, 2).unwrap();
        assert_eq!(
            got.tokens[&7],
            AdapterToken {
                slot: 3,
                substitute: 46
            }
        );
    }

    #[test]
    fn each_throw_upstream_is_a_refusal_here() {
        let ids = |v: &[i32]| {
            Some(GgufValue::Array(
                v.iter().map(|&x| GgufValue::I32(x)).collect(),
            ))
        };
        // Keys to set, the vocabulary, the block count, what the refusal names.
        type Case<'a> = (Vec<(&'a str, Option<GgufValue>)>, usize, usize, &'a str);
        let cases: Vec<Case> = vec![
            (vec![("count", None)], 48, 2, "granite-switch.cpp:25-26"),
            (vec![("lora_rank", None)], 48, 2, "granite-switch.cpp:25-26"),
            (
                vec![("count", Some(GgufValue::U32(4097)))],
                48,
                2,
                "granite-switch.cpp:30-32",
            ),
            (
                vec![("lora_rank", Some(GgufValue::U32(4097)))],
                48,
                2,
                "granite-switch.cpp:33-35",
            ),
            (
                vec![("token_ids_activate", None)],
                48,
                2,
                "granite-switch.cpp:39-40",
            ),
            (
                vec![("token_ids_substitute", ids(&[44, 45]))],
                48,
                2,
                "(3 activate, 2 substitute)",
            ),
            (
                vec![("token_ids_substitute", ids(&[44, 45, 48]))],
                48,
                2,
                "out of range [0, 48)",
            ),
            (
                vec![("token_ids_substitute", ids(&[44, -1, 46]))],
                48,
                2,
                "out of range [0, 48)",
            ),
            (vec![], 48, 512, "granite-switch.cpp:61-64"),
        ];
        for (i, (set, n_vocab, n_layers, want)) in cases.into_iter().enumerate() {
            let got = AdapterSwitch::from_file(&keys(&set), "graniteswitch", n_vocab, n_layers);
            assert!(
                got.as_ref().is_err_and(|e| e.contains(want)),
                "case {i}: {got:?} should name {want:?}"
            );
        }
    }

    /// Each row takes its own slot's pair, `B (A x)`, added to what is
    /// there.
    #[test]
    fn each_row_reads_its_own_slot() {
        let (cols, rank, rows_out, n) = (5, 2, 3, 4);
        let bank = LoraBank {
            a: SlotBank {
                slices: (0..n).map(|s| m(rank, cols, s as f32)).collect(),
            },
            b: SlotBank {
                slices: (0..n).map(|s| m(rows_out, rank, 10.0 + s as f32)).collect(),
            },
        };
        let x: Vec<f32> = (0..2 * cols).map(|i| 0.3 * i as f32 - 1.0).collect();
        let slots = [2, 0];
        let mut out = vec![1.0f32; 2 * rows_out];
        bank.add_rows(&x, &slots, &mut out);
        for (r, &s) in slots.iter().enumerate() {
            let a = bank.a.slices[s].apply(&x[r * cols..(r + 1) * cols]);
            let d = bank.b.slices[s].apply(&a);
            for (j, d) in d.iter().enumerate() {
                let got = out[r * rows_out + j];
                assert!(
                    (got - (1.0 + d)).abs() < 1e-6,
                    "row {r} slot {s}: {got} vs {d}"
                );
            }
        }
    }
}
