//! The contiguous-KV batched prefill body,
//! `Decoder::forward_hidden_batch_inner`, and its last-row wrapper.
//!
//! One function, kept whole: its labelled blocks share locals, and
//! splitting it would be a rewrite rather than a move.

use crate::skip_stream::SkipStream;
use frink_core::attention::ggml_fa::tiled;
use frink_core::attention::{causal_gqa_attention_row, AttnGraph};
use frink_core::cache::KvCache;
use frink_core::kv_store::{KvDtype, KvRows, KvTypes};
#[cfg(feature = "metal")]
use frink_moe::GluAct;
use rayon::prelude::*;

use super::embd_rows::BatchRows;
use super::ffn_block;
use super::layer_taps::LayerTaps;
#[cfg(feature = "metal")]
use super::metal_kv::ArenaNeed;
use super::metal_kv::MetalArena;
use super::{Decoder, KvStep};

impl Decoder {
    /// [`Self::forward_batch_last`], plus the choice of whether the host
    /// caches have to hold the real K/V when it returns. See
    /// [`Self::advance_host_kv_after_metal_prefill`] for why that is a
    /// choice at all.
    pub(super) fn forward_batch_last_inner(
        &self,
        tokens: &[usize],
        start_pos: usize,
        kv_caches: &mut [KvCache],
        host_kv_authoritative: bool,
    ) -> Vec<f32> {
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        let step = frink_cuda::phases::phase("step");
        if self.config.keeps_every_row.is_some() {
            let rows = tokens.len();
            let hiddens = self.forward_hidden_batch_inner(
                tokens,
                start_pos,
                kv_caches,
                host_kv_authoritative,
            );
            return (rows > 0)
                .then(|| self.logits_from_flat_hidden(hiddens.concat(), rows).pop())
                .flatten()
                .unwrap_or_default();
        }
        let mut device_logits = None;
        let hiddens = {
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            let _t = frink_cuda::phases::phase("layers+norm");
            self.forward_hidden_batch_tapped(
                BatchRows::Tokens {
                    ids: tokens,
                    start_pos,
                },
                kv_caches,
                host_kv_authoritative,
                &mut LayerTaps::new(&[]),
                Some(&mut device_logits),
            )
        };
        let logits = match device_logits {
            Some(logits) => logits,
            None => {
                let Some(last) = hiddens.last() else {
                    return Vec::new();
                };
                #[cfg(any(feature = "cuda", feature = "rocm"))]
                let _t = frink_cuda::phases::phase("logits");
                self.logits_from_normed(last)
            }
        };
        // `FRINK_CUDA_COUNT=1`: this step's syncs and copies;
        // `FRINK_CUDA_TIME=1`: where its wall time went.
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        {
            drop(step);
            frink_cuda::counters::step_end(frink_cuda::counters::StepKind::Prefill);
            frink_cuda::phases::step_end(frink_cuda::counters::StepKind::Prefill);
        }
        logits
    }

    /// [`Self::forward_hidden_batch`] with one extra promise the public
    /// signature cannot express.
    ///
    /// `host_kv_authoritative` says whether the caller will READ
    /// `kv_caches` afterwards. Metal prefill normally leaves K/V on the
    /// device and fills the host rows with a `advance_len` placeholder,
    /// which is correct only because the contiguous decode path then
    /// reads the device buffers too. `forward_batch_last_paged` reads
    /// the host rows -- it copies them into the page store -- so it
    /// passes `true` and pays for the download.
    pub(super) fn forward_hidden_batch_inner(
        &self,
        tokens: &[usize],
        start_pos: usize,
        kv_caches: &mut [KvCache],
        host_kv_authoritative: bool,
    ) -> Vec<Vec<f32>> {
        let mut no_taps = LayerTaps::new(&[]);
        self.forward_hidden_batch_tapped(
            BatchRows::Tokens {
                ids: tokens,
                start_pos,
            },
            kv_caches,
            host_kv_authoritative,
            &mut no_taps,
            None,
        )
    }

    /// [`Self::forward_hidden_batch_inner`] that records the residual
    /// entering each layer `taps` names (`super::layer_taps`). The ONE
    /// batch body: with no taps it is the forward every caller runs.
    ///
    /// `last_logits` is for a caller that wants only the last row's
    /// logits (`forward_batch_last`): the body then norms only that row,
    /// and when a Metal prefill run ends the stack it computes the
    /// logits in the run's own command buffer, fills the slot and
    /// returns no rows at all.
    ///
    /// `rows` is token ids or embedding rows (`super::embd_rows`). Either
    /// lands after the cache's rows and rotates at its own positions; the
    /// Metal arms take both, the CUDA, ROCm and Vulkan arms and the Metal
    /// hybrid runs token ids only (`BatchRows::carries_streams`).
    pub(super) fn forward_hidden_batch_tapped(
        &self,
        rows: BatchRows<'_>,
        kv_caches: &mut [KvCache],
        host_kv_authoritative: bool,
        taps: &mut LayerTaps,
        last_logits: Option<&mut Option<Vec<f32>>>,
    ) -> Vec<Vec<f32>> {
        Self::with_metal_arena(kv_caches, |kv_caches, arena| {
            self.forward_hidden_batch_with_arena(
                rows,
                kv_caches,
                arena,
                host_kv_authoritative,
                taps,
                last_logits,
            )
        })
    }

    fn forward_hidden_batch_with_arena(
        &self,
        rows: BatchRows<'_>,
        kv_caches: &mut [KvCache],
        #[cfg_attr(not(feature = "metal"), allow(unused_variables))] arena: &mut MetalArena,
        host_kv_authoritative: bool,
        taps: &mut LayerTaps,
        last_logits: Option<&mut Option<Vec<f32>>>,
    ) -> Vec<Vec<f32>> {
        // Read only by the Metal arms below; a CPU-only build fills the
        // host cache with real rows on every path and has nothing to
        // choose between.
        let _ = host_kv_authoritative;
        // Reborrowed by the Metal prefill run below, read after the loop.
        #[cfg(feature = "metal")]
        let mut last_logits = last_logits;
        assert_eq!(kv_caches.len(), self.config.kv_layer_count());
        let batch_size = rows.len();
        let tokens = rows.ids();
        let start_pos = rows.start_pos();
        // Read only by the device arms below, none of which a CPU-only
        // build compiles: rows a token-only device run declines (M-RoPE
        // streams, or a non-causal batch).
        let carries_streams = rows.carries_streams();
        let _ = carries_streams;
        if batch_size == 0 {
            return Vec::new();
        }
        // The layers' caches, and the adapter switch's router cache past
        // them: every row's slot, routed in order so each sees the rows
        // before it (`crate::adapter_switch`).
        let (kv_caches, router_kv) = kv_caches.split_at_mut(self.config.n_layers);
        let slots: Option<Vec<usize>> = self.config.adapter_switch.as_ref().map(|switch| {
            tokens
                .iter()
                .map(|&t| self.route_row(switch, t, KvStep::Batched(&mut router_kv[0])))
                .collect()
        });
        let slots = slots.as_deref();

        let hidden_dim = self.config.hidden_dim;
        // The Metal KV plane holds ONE geometry, and `use_metal_attn`
        // below is false for a per-layer-shape or per-layer-width model
        // (`metal_can_serve_model`), so the widest layer's count and the
        // model's width are every layer's wherever these are read.
        #[cfg(feature = "metal")]
        let n_kv_heads = self.config.n_kv_heads;
        #[cfg(feature = "metal")]
        let head_dim = self.config.head_dim;

        // [batch, hidden], flattened row-major.
        let mut hidden_batch: Vec<f32> = match &rows {
            BatchRows::Tokens { ids, start_pos } => self.embed_tokens(ids, |b| start_pos + b),
            BatchRows::Embd(e) => self.normed_rows(e.leading(hidden_dim)),
        };
        let skip_rows = self.config.skip_stream.then(|| hidden_batch.clone());
        let vin = self.value_inputs(&hidden_batch, tokens);
        let mut mudd_hist = self.mudd_history();

        #[cfg(feature = "metal")]
        let use_metal_attn = crate::decoder::metal_eligibility::metal_attn_switched_on()
            && self
                .layers
                .iter()
                .all(|l| self.layer_supports_metal_stack_attn(l));

        #[cfg(not(feature = "metal"))]
        let use_metal_attn = false;

        let residency = self.expert_residency_plan(use_metal_attn);

        #[cfg(feature = "metal")]
        let mut metal_kv: Option<&mut MetalArena> = use_metal_attn.then_some(arena);

        #[cfg(feature = "metal")]
        if let Some(arena) = metal_kv.as_mut() {
            // Decode steps came before this batch and only the device has
            // their rows. Not when `start_pos` is short of them: that
            // caller cut the host's rows and not the device's.
            Self::count_device_rows(arena, kv_caches, |m, c| {
                m.seq_len == Self::device_row(start_pos, c)
            });
            // SLOTS: the batch lands after the cache's rows, which run
            // past `start_pos` after an image.
            let slots = kv_caches.iter().map(KvCache::positions).max().unwrap_or(0);
            let need = ArenaNeed {
                layers: self.layers.len(),
                n_kv_heads,
                head_dim,
                rows: start_pos.max(slots).saturating_add(batch_size),
            };
            // ROWS: Metal holds rows, and this asks whether the host
            // buffer matches them.
            Self::ensure_metal_arena(arena, kv_caches, need, |m, c| m.seq_len != c.rows());
        }

        let n_layers = self.config.n_layers;
        // `frink parity --dump-tensors`: read once, not per layer.
        let dump = crate::tensor_dump::active();
        let mut hrm = self.hrm_streams(&hidden_batch);
        let trim = super::output_rows::OutputRowTrim::new(
            last_logits.is_some() && dump.is_none() && hrm.is_none(),
            skip_rows.is_none() && slots.is_none() && !taps.past_the_stack(n_layers),
        );
        let mut l = 0usize;
        // Labelled for the Metal arm inside the `'attention` block below,
        // whose `continue` must name the loop it leaves.
        #[allow(unused_labels)]
        'layers: while l < n_layers {
            // `qwen3vl.cpp:150-154`: the end of layer `l - 1`, whichever
            // arm ran it.
            if let BatchRows::Embd(e) = &rows {
                e.add_deepstack(l, &mut hidden_batch, hidden_dim);
            }
            self.hrm_stack_input(hrm.as_ref(), l, &mut hidden_batch);
            taps.capture(l, &hidden_batch);
            // A fused multi-layer run below may not step over the next
            // tap: the stream entering it has to exist on the host.
            // Nor over the next deepstack add (`BatchRows::run_end`).
            #[cfg(feature = "metal")]
            let run_end = rows.run_end(l, taps.run_end(l, n_layers));
            #[cfg(all(not(feature = "metal"), any(feature = "cuda", feature = "rocm")))]
            let run_end = taps.run_end(l, n_layers);
            let layer = self.layer_for(l);
            // THIS layer's head counts. Zero for the two attention-less
            // shapes, which leave the loop below before a width is used;
            // the Metal arms only run on a uniform model
            // (`metal_can_serve_model`), where every layer's counts are
            // the config's.
            let shape = self.config.layer_shape(l);
            let (n_heads, n_kv_heads) = (shape.attention.n_heads(), shape.attention.n_kv_heads());
            // ...and THIS layer's head widths (`crate::swa_head_dims`).
            let crate::swa_head_dims::HeadDims {
                k: head_dim,
                v: v_head_dim,
            } = self.config.layer_head_dims(l);
            let q_width = n_heads * head_dim;
            let kv_width = n_kv_heads * head_dim;
            let v_width = n_kv_heads * v_head_dim;
            let out_width = n_heads * v_head_dim;

            // Multi-layer dense prefill: one CB, activations stay on GPU.
            // One row too: llama.cpp's graph has one set of kernels for a
            // chunk of any length, so where a prompt is cut moves no bit
            // that the choice by row count does not (#1260).
            #[cfg(feature = "metal")]
            if use_metal_attn {
                if let Some(arena) = metal_kv.as_mut() {
                    if let Some(metal_kvs) = arena.as_mut() {
                        if let Some(run_len) = self
                            .metal_prefill_dense_stack_run_len(
                                l,
                                &rows,
                                batch_size,
                                kv_caches,
                                Some(metal_kvs.as_slice()),
                            )
                            .map(|run| run.min(run_end - l))
                            .filter(|&run| run >= 2)
                        {
                            if let Some(h_out) = self.try_metal_prefill_dense_stack(
                                l,
                                run_len,
                                &hidden_batch,
                                &rows,
                                batch_size,
                                metal_kvs,
                                kv_caches,
                                host_kv_authoritative,
                                trim.outputs(l + run_len == n_layers),
                            ) {
                                hidden_batch = h_out;
                                l += run_len;
                                continue;
                            }
                        }
                    }
                }
            }

            // A run of dense layers on the device, the hidden batch
            // resident across them, instead of seven round trips per
            // layer (#259). Declines before touching any cache; the
            // host body below then runs the layer.
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            if let Some((h_out, run_len)) = (!carries_streams)
                .then(|| {
                    self.try_cuda_dense_stack(
                        l,
                        frink_cuda::prefill::StackInput::Hidden(&hidden_batch),
                        start_pos,
                        batch_size,
                        // The run walks the slice it is given, so a shorter
                        // one ends it at the next tap.
                        &mut kv_caches[..run_end],
                    )
                })
                .flatten()
            {
                hidden_batch = h_out;
                l += run_len;
                continue;
            }

            // The same on Vulkan: a run of dense layers for the whole
            // batch in one submission (#409). It declines before touching
            // any cache.
            #[cfg(feature = "vulkan")]
            if let Some((h_out, run_len)) = (!carries_streams)
                .then(|| {
                    self.try_vulkan_dense_stack(
                        l,
                        super::vulkan_stack::StackInput::Hidden(&hidden_batch),
                        start_pos,
                        batch_size,
                        kv_caches,
                    )
                })
                .flatten()
            {
                hidden_batch = h_out;
                l += run_len;
                continue;
            }

            // A hybrid's run of recurrent layers, and the attention
            // layers between them, whole on the device with the batch
            // resident across it (#540). Not under a tensor dump, which
            // wants every layer's intermediates on the host, nor with
            // HRM streams, which re-enter the stack between layers.
            #[cfg(feature = "metal")]
            if dump.is_none() && hrm.is_none() && !carries_streams {
                if let Some(end) = self.metal_prefill_run_from(
                    l,
                    run_end,
                    start_pos,
                    &mut hidden_batch,
                    batch_size,
                    kv_caches,
                    last_logits.as_deref_mut(),
                ) {
                    l = end;
                    continue;
                }
            }

            let cache = &mut kv_caches[l];

            // One-CB dense prefill (RMSNorm→QKV GEMM→attn→O→FFN) when every
            // projection has mul_mm_sg and the layer has no QKV bias / QK-norm.
            #[cfg(feature = "metal")]
            // It attends causally: a non-causal batch is the per-layer
            // arm's below.
            if use_metal_attn
                && !rows.non_causal()
                && Self::metal_prefill_dense_layer_eligible(
                    layer,
                    &self.config,
                    self.lora_attached(),
                )
            {
                if let Some(window) = self.metal_prefill_window(l, start_pos, batch_size) {
                    if let Some(arena) = metal_kv.as_mut() {
                        if let Some(metal_kvs) = arena.as_mut() {
                            // SLOTS: Metal holds this cache's, and the
                            // batch continues them (`BatchRows::continues`).
                            if metal_kvs[l].seq_len == cache.positions() && rows.continues(cache) {
                                layer.moe.record_activations(&[0]);
                                let fused = layer.moe.with_expert(0, |ex| {
                                    use crate::metal_launch::gemm;
                                    let (q, k, v, o) = (
                                        gemm(&layer.attn.q_proj)?,
                                        gemm(&layer.attn.k_proj)?,
                                        gemm(&layer.attn.v_proj)?,
                                        gemm(&layer.attn.o_proj)?,
                                    );
                                    let ffn = frink_metal::attn::PrefillFfnMetal::Dense {
                                        gate: gemm(&ex.gate)?,
                                        up: gemm(&ex.up)?,
                                        down: gemm(&ex.down)?,
                                    };
                                    let gelu = self
                                        .config
                                        .model_ffn_act()
                                        .and_then(GluAct::fused_kernel_gelu_flag)?;
                                    let prefill_layer = frink_metal::attn::PrefillDenseLayerMetal {
                                        // See `try_metal_prefill_dense_stack`:
                                        // no weight, no fused launch.
                                        attn_norm_w: layer.attn.norm_weight.rms_weights()?,
                                        ffn_norm_w: layer.moe.norm_weight.rms_weights()?,
                                        q,
                                        // One layer, one cache: slot 0.
                                        kv: frink_metal::attn::LayerKv::Own { k, v, slot: 0 },
                                        o,
                                        ffn,
                                        post_attn_norm: layer.attn.post_attn_norm.as_ref(),
                                        post_ffn_norm: layer.attn.post_ffn_norm.as_ref(),
                                        extras: self.metal_attn_extras(layer),
                                        rope: self.metal_layer_rope(l),
                                        layer_idx: l as u32,
                                        window,
                                        per_layer: None,
                                        out_scale: None,
                                        streams: None,
                                    };
                                    frink_metal::attn::launch_prefill_dense_layer(
                                        &hidden_batch,
                                        &prefill_layer,
                                        &mut metal_kvs[l],
                                        n_heads,
                                        batch_size,
                                        self.metal_rope(),
                                        rows.metal_positions(),
                                        self.config.rms_norm_eps,
                                        gelu,
                                        self.metal_score(),
                                        trim.outputs(l + 1 == n_layers),
                                    )
                                    .ok()
                                });
                                if let Some(h_out) = fused {
                                    Self::advance_host_kv_after_metal_prefill(
                                        &mut metal_kvs[l],
                                        cache,
                                        batch_size,
                                        host_kv_authoritative,
                                    );
                                    hidden_batch = h_out;
                                    l += 1;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }

            // --- attention block ---
            let mut inputs = self.branch_inputs(layer, &hidden_batch, batch_size);
            let normed_batch: Vec<f32> =
                self.attn_pre_norm(l, layer, &mut hidden_batch, batch_size, &mut mudd_hist);
            if let Some(d) = dump {
                d.write("attn_norm", Some(l), 1, hidden_dim, &normed_batch);
            }
            let oai = self
                .gpt_oss
                .as_ref()
                .map(|g| &g.layers[self.physical_index(l)]);

            // The GQA body, or the two shapes that have none of it
            // (`crate::layer_shapes::AttnShape`): a labelled block so the
            // FFN half below is reached by all three without a copy of
            // it, and so the Metal arms inside keep their `continue`s.
            'attention: {
                match shape.attention {
                    // deci.cpp:107-109: the residual passes straight through.
                    crate::layer_shapes::AttnShape::Absent => break 'attention,
                    // deci.cpp:115-118: `attn_norm` then `wo`, nothing else.
                    crate::layer_shapes::AttnShape::Linear => {
                        let projected = layer.attn.o_proj.apply_batch(&normed_batch, batch_size);
                        self.add_attention(l, layer, &mut hidden_batch, projected, &mut inputs);
                        break 'attention;
                    }
                    // lfm2.cpp:197 / granite-hybrid.cpp:163: the rows are
                    // consecutive positions of one sequence, on this
                    // layer's cache.
                    crate::layer_shapes::AttnShape::ShortConv
                    | crate::layer_shapes::AttnShape::Mamba2
                    | crate::layer_shapes::AttnShape::Mamba1
                    | crate::layer_shapes::AttnShape::Plamo2Ssm
                    | crate::layer_shapes::AttnShape::Gdn
                    | crate::layer_shapes::AttnShape::Lightning => {
                        let out = self.recurrent_block(
                            l,
                            layer,
                            &normed_batch,
                            batch_size,
                            KvStep::Batched(cache),
                        );
                        self.add_attention(l, layer, &mut hidden_batch, out, &mut inputs);
                        break 'attention;
                    }
                    crate::layer_shapes::AttnShape::Gqa { .. } => {}
                }

                // falcon-h1.cpp:156-160, quark.cpp:207-213: the block beside
                // attention over the same normed rows, before the push.
                let parallel_ssm = self.parallel_ssm_rows(
                    l,
                    layer,
                    &normed_batch,
                    batch_size,
                    &mut cache.recurrent,
                );
                // One shared activation-quant pass for q/k/v (plan 1e): the
                // three projections read the same normed batch, so quantize it
                // once instead of once per projection. A kind mismatch inside
                // the group just re-quantizes locally.
                let qkv_acts = layer
                    .attn
                    .q_proj
                    .quantize_batch_acts(&normed_batch, batch_size);
                let mut q_batch = layer.attn.q_proj.apply_batch_with_acts(
                    &normed_batch,
                    batch_size,
                    qkv_acts.as_ref(),
                );
                // qwen35.cpp:191-199: the gate rides in `wq`; split it
                // off before anything reads a Q width.
                let q_gate = layer.attn.q_gate_interleaved.then(|| {
                    let (q, gate) = crate::attn_gate::split_interleaved_q_gate(
                        &q_batch, batch_size, n_heads, head_dim,
                    );
                    q_batch = q;
                    gate
                });
                let mut k_batch = layer.attn.k_proj.apply_batch_with_acts(
                    &normed_batch,
                    batch_size,
                    qkv_acts.as_ref(),
                );
                let mut v_batch = crate::value_experts::project_v_rows(
                    &layer.attn,
                    &self.config.moe,
                    &normed_batch,
                    batch_size,
                    qkv_acts.as_ref(),
                    vin.view(),
                );
                drop(qkv_acts);
                // `granite-switch.cpp:355-357`: each row's slot's deltas on
                // the projections, before anything else touches them.
                debug_assert!(q_gate.is_none() || layer.switch.is_none());
                Self::add_switched_qkv(
                    layer,
                    &normed_batch,
                    slots,
                    batch_size,
                    &mut q_batch,
                    &mut k_batch,
                    &mut v_batch,
                );
                if let Some(d) = dump {
                    d.write("Qcur", Some(l), 1, q_width, &q_batch);
                    d.write("Kcur", Some(l), 1, kv_width, &k_batch);
                    d.write("Vcur", Some(l), 1, v_width, &v_batch);
                }

                self.apply_qkv_bias_and_clamp(
                    layer,
                    &mut q_batch,
                    &mut k_batch,
                    &mut v_batch,
                    (q_width, kv_width, v_width),
                    &normed_batch,
                    vin.view().table,
                );
                // `build_qkv` names the biased projection `Qcur` again
                // (llama-graph.cpp), so where there is a bias the roped
                // tensor below is the third `Qcur`, not the second.
                let (q_biased, k_biased) =
                    (layer.attn.q_bias.is_some(), layer.attn.k_bias.is_some());
                if let Some(d) = dump {
                    if q_biased {
                        d.write("Qcur", Some(l), 2, q_width, &q_batch);
                    }
                    if k_biased {
                        d.write("Kcur", Some(l), 2, kv_width, &k_batch);
                    }
                    if layer.attn.v_bias.is_some() {
                        d.write("Vcur", Some(l), 2, v_width, &v_batch);
                    }
                }

                self.apply_qk_norms_pre_rope(
                    layer,
                    l,
                    &mut q_batch,
                    &mut k_batch,
                    q_width,
                    kv_width,
                );
                // Host-side `mscale`, applied before either backend ropes.
                // The Metal branch below therefore hands its kernels
                // `attn_factor_applied_by_caller()` — folding it into cos/sin
                // there as well would square it.
                self.apply_rope_attn_factor(&mut q_batch, &mut k_batch, l);

                #[cfg(feature = "metal")]
                {
                    let mut did_metal_prefill = false;
                    // The Metal prefill kernels take one window per batch;
                    // a chunked layer straddling a chunk boundary falls
                    // back to CPU attention.
                    let window = self.metal_prefill_window(l, start_pos, batch_size);
                    // Metal prefill applies attn softcap in FA-vec / legacy GQA.
                    if let Some(arena) = metal_kv.as_mut() {
                        if let Some(metal_kvs) = arena.as_mut() {
                            // SLOTS: Metal holds this cache's, and the
                            // batch continues them (`BatchRows::continues`).
                            // `layer_rope` is `None` where llama.cpp does
                            // not rotate this layer at all
                            // (`crate::rope_layers`); the Metal prefill
                            // block always ropes, so such a layer takes the
                            // CPU body below rather than a rotation the
                            // checkpoint never trained.
                            // A per-layer launch: it attends without
                            // sinks and projects `wo` on the host without
                            // its bias, so a layer carrying either (or
                            // gpt-oss's FFN after it) is the host body's
                            // when no stack took it.
                            if let (true, Some(window), Some(layer_rope)) = (
                                metal_kvs[l].seq_len == cache.positions()
                                    && rows.continues(cache)
                                    && self.layer_supports_metal_attn(layer),
                                window,
                                self.metal_layer_rope(l),
                            ) {
                                let ranges = rows.metal_ranges(metal_kvs[l].seq_len, window);
                                let attention = if rows.non_causal() {
                                    frink_metal::attn::BatchAttention::Visible(&ranges)
                                } else {
                                    frink_metal::attn::BatchAttention::Causal
                                };
                                let prefill_res = {
                                    frink_metal::attn::launch_prefill_attn_block(
                                        &q_batch,
                                        &k_batch,
                                        &v_batch,
                                        &mut metal_kvs[l],
                                        n_heads,
                                        batch_size,
                                        self.metal_rope().attn_factor_applied_by_caller(),
                                        frink_metal::attn::LayerRope {
                                            attn_factor: None,
                                            ..layer_rope
                                        },
                                        rows.metal_positions(),
                                        self.metal_score(),
                                        window,
                                        attention,
                                        false,
                                    )
                                    .map(
                                        |(attn_out_batch, _, _)| {
                                            Self::advance_host_kv_after_metal_prefill(
                                                &mut metal_kvs[l],
                                                cache,
                                                batch_size,
                                                host_kv_authoritative,
                                            );
                                            let projected_batch = layer
                                                .attn
                                                .o_proj
                                                .apply_batch(&attn_out_batch, batch_size);
                                            // `metal_can_serve_scaled_layers`
                                            // holds the two epsilons equal here.
                                            let projected_batch =
                                                self.config.block_norms.post_attn.apply(
                                                    layer.attn.post_attn_norm.as_deref(),
                                                    projected_batch,
                                                    hidden_dim,
                                                    self.config.post_norm_eps(),
                                                );
                                            self.add_attention(
                                                l,
                                                layer,
                                                &mut hidden_batch,
                                                projected_batch,
                                                &mut inputs,
                                            );
                                            true
                                        },
                                    )
                                };
                                match prefill_res {
                                    Ok(true) => {
                                        did_metal_prefill = true;
                                    }
                                    Ok(false) => {}
                                    Err(e) => {
                                        eprintln!(
                                            "frink: Metal prefill attn failed, CPU fallback: {e}"
                                        );
                                        **arena = None;
                                    }
                                }
                            }
                        }
                    }
                    if did_metal_prefill {
                        let batch_size =
                            trim.apply(l, n_layers, &inputs, &mut hidden_batch, batch_size);
                        self.ffn_block_batch(
                            l,
                            layer,
                            &mut hidden_batch,
                            batch_size,
                            oai,
                            residency
                                .as_ref()
                                .map(|p| p.layer_plan(self.physical_index(l))),
                            inputs,
                            ffn_block::BatchedFfnKernels::Prefill,
                            skip_rows.as_deref().map(|rows| SkipStream { rows }),
                            // The attention half above never reached a hook.
                            None,
                            slots,
                        );
                        l += 1;
                        continue 'layers;
                    }
                }

                // RoPE per token is independent; parallelize for CPU pp512.
                q_batch
                    .par_chunks_mut(q_width)
                    .zip(k_batch.par_chunks_mut(kv_width))
                    .enumerate()
                    .for_each(|(b, (q_row, k_row))| {
                        let pos = rows.rope_pos(b);
                        for h in 0..n_heads {
                            self.apply_rope_head_row(
                                &mut q_row[h * head_dim..(h + 1) * head_dim],
                                pos,
                                l,
                            );
                        }
                        for h in 0..n_kv_heads {
                            self.apply_rope_head_row(
                                &mut k_row[h * head_dim..(h + 1) * head_dim],
                                pos,
                                l,
                            );
                        }
                    });
                // `maincoder` / `hunyuan-moe` norm HERE instead. Reachable
                // only on the host path, which is why
                // `layer_supports_metal_attn` refuses the layer outright
                // rather than letting the Metal arms above consume a batch
                // that has not been normed yet.
                self.apply_qk_norms_post_rope(
                    layer,
                    l,
                    &mut q_batch,
                    &mut k_batch,
                    q_width,
                    kv_width,
                );
                // llama.cpp names the roped tensors `Qcur`/`Kcur` again,
                // per head: `[head_dim, n_heads, n_tokens]`.
                if let Some(d) = dump {
                    d.write("Qcur", Some(l), 2 + q_biased as usize, head_dim, &q_batch);
                    d.write("Kcur", Some(l), 2 + k_biased as usize, head_dim, &k_batch);
                }
                // Elementwise, so the whole Q batch in one call. Like the
                // multi-sequence path, this body did not apply it at all
                // until the decoration audit. It is placed AFTER the Metal
                // arms above deliberately: none of the seven fused launches
                // has an `attention_scale` uniform, and Q never returns to
                // the host inside `launch_prefill_dense_layer` /
                // `launch_prefill_dense_stack` for it to be scaled. The
                // refusal that keeps those arms out of reach when
                // `attention_scale` is set is in `layer_supports_metal_attn`.
                self.apply_attention_scale(&mut q_batch, l);
                // Same placement and same fence, per row: row `b` of this
                // batch is position `start_pos + b`, which is what the
                // RoPE loop above used for it.
                self.apply_attn_temperature(l, &mut q_batch, q_width, |b| start_pos + b);

                // The host body reads this layer's earlier rows, which an
                // earlier Metal chunk may have left as placeholders. The
                // device rows it pushes below are re-uploaded at the next
                // entry (`resync_stale_metal_layers`).
                #[cfg(feature = "metal")]
                if let Some(Some(metal_kvs)) = metal_kv.as_mut().map(|a| a.as_mut()) {
                    Self::catch_up_host_kv_from_metal(&mut metal_kvs[l], cache);
                }

                // ROWS, not positions: it is added to `b + 1` below to give
                // each query in the batch the length of the KV it attends
                // over, which is a count of resident rows.
                let base_seq_len = cache.rows();
                for b in 0..batch_size {
                    cache
                        .push(
                            &k_batch[b * kv_width..(b + 1) * kv_width],
                            &v_batch[b * v_width..(b + 1) * v_width],
                        )
                        .expect("unbounded/planned KvCache growth is infallible");
                }

                // Prefill attention over the just-written KV prefix. Parallel
                // over query positions — the serial loop was a dominant CPU
                // pp512 bottleneck (each query still attends only its causal
                // prefix; K/V slices are immutable after the pushes above).
                // f32 for the blocked kernel's many reads of each row;
                // borrowed for an f32 store, widened once for f16.
                //
                // Under 64 query rows an f16 store is read as f16 instead,
                // and a q8_0 store is read as q8_0 at every width: that is
                // ggml's one-chunk flash attention, the arithmetic
                // llama.cpp runs for this batch (#584, #535,
                // `frink_core::attention::ggml_fa`).
                //
                // `-fa off`: the per-query path below, each query on the
                // graph a decode step runs, over the rows as stored.
                let graph = self
                    .config
                    .attn_graph(batch_size)
                    .from_cell(cache.first_cell());
                let mul_mat = graph != AttnGraph::Flash;
                // Flash attention reads an f32 half as f16, as llama.cpp's
                // cast before it does (`KvTypes::attention`, #788, #908).
                let attend = if mul_mat {
                    cache.types()
                } else {
                    cache.types().attention()
                };
                let one_chunk = !mul_mat
                    && self.prefill_takes_one_chunk(batch_size, attend, head_dim, v_head_dim);
                let (cache_k_wide, cache_v_wide) = if one_chunk {
                    (Default::default(), Default::default())
                } else {
                    (
                        cache.k_rows().to_f32_cow_read_as(attend.k),
                        cache.v_rows().to_f32_cow_read_as(attend.v),
                    )
                };
                let (cache_k, cache_v) = (&*cache_k_wide, &*cache_v_wide);
                let (rows_k, rows_v): (KvRows<'_>, KvRows<'_>) = if one_chunk {
                    (cache.k_rows(), cache.v_rows())
                } else {
                    (cache_k.into(), cache_v.into())
                };
                let sinks = layer.attn.sinks.as_deref();
                let score = self.attn_score(sinks.is_some());
                let batch_window = self
                    .config
                    .layer_spec(l)
                    .batch_window(start_pos, batch_size);
                // A layer with sinks takes the per-query path, windowed
                // or not: the blocked kernel has no sink term. So does a
                // chunked layer whose queries straddle a chunk boundary
                // (`crate::chunked_swa`): the blocked kernel takes ONE
                // window. Everything
                // else goes through the blocked kernel, which is Rayon over
                // `[query-block x head]` against one shared KV buffer,
                // windowed or not. SWA layers used to take a per-query
                // `causal_gqa_attention_windowed_softcap` instead, which is
                // `online_attn_accumulate`: two scalar `exp` and a
                // head_dim-wide rescale per KV position, with the head axis
                // serial inside each task. On Gemma-3-1B (22 of 26 layers
                // are SWA) that arm was 19.6% of non-idle CPU `pp512`
                // samples while doing the *same* KV work as this one - at
                // `pp512` the 512-wide window covers the whole prompt.
                // A non-causal batch (`BatchRows::keys_for_query`) takes
                // the per-query path too, the blocked kernel attending
                // causally, unless ggml runs it tiled.
                let tiled_whole = rows.non_causal()
                    && !mul_mat
                    && sinks.is_none()
                    && batch_window == crate::config::BatchWindow::Uniform(None)
                    && attend == KvTypes::same(KvDtype::F16)
                    && tiled::takes_tiled(batch_size, v_head_dim);
                let blocked = match (batch_window, sinks) {
                    _ if one_chunk || mul_mat || rows.non_causal() => None,
                    (crate::config::BatchWindow::Uniform(window), None) => Some(window),
                    (crate::config::BatchWindow::Uniform(_), Some(_))
                    | (crate::config::BatchWindow::PerQuery, _) => None,
                };
                let mut attn_out_batch = match blocked {
                    None if tiled_whole => tiled::non_causal_gqa_attention_tiled(
                        &q_batch,
                        cache_k,
                        cache_v,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        v_head_dim,
                        batch_size,
                        base_seq_len + batch_size,
                        score,
                    ),
                    Some(window) => self.prefill_attention_blocked(
                        &q_batch,
                        cache_k,
                        cache_v,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        v_head_dim,
                        batch_size,
                        base_seq_len,
                        score,
                        window,
                        attend,
                    ),
                    None => {
                        let mut out = vec![0f32; batch_size * out_width];
                        out.par_chunks_mut(out_width)
                            .enumerate()
                            .for_each(|(b, dest)| {
                                // Row `b` is position `start_pos + b`,
                                // as the RoPE loop above had it.
                                let (seq_len_b, window_b) = rows.keys_for_query(
                                    b,
                                    base_seq_len,
                                    self.config.layer_spec(l).window_for_query(start_pos + b),
                                );
                                let attn_out = causal_gqa_attention_row(
                                    &q_batch[b * q_width..(b + 1) * q_width],
                                    rows_k.slice(0..seq_len_b * kv_width),
                                    rows_v.slice(0..seq_len_b * v_width),
                                    n_heads,
                                    n_kv_heads,
                                    head_dim,
                                    v_head_dim,
                                    seq_len_b,
                                    window_b,
                                    sinks,
                                    score,
                                    self.alibi_slopes.as_deref(),
                                    graph,
                                );
                                dest.copy_from_slice(&attn_out);
                            });
                        out
                    }
                };

                // Every query in this batch has now been answered, so the
                // rows behind the window are rows nothing will read again
                // (#61). This is why eviction is not inside `KvCache::push`:
                // `base_seq_len` above was captured BEFORE the batch's
                // pushes and every query's KV length is derived from it, so
                // a drop between the push loop and here would attend the
                // whole prompt over shifted keys.
                //
                // Per layer rather than after the stack, and that is where
                // most of the prefill saving is: a windowed layer hands its
                // prompt rows back before the next layer allocates its own,
                // so a 32k prompt holds ONE layer's full history at a time
                // instead of every windowed layer's at once.
                self.evict_layer_kv(l, cache);
                if let Some(d) = dump {
                    d.write("kqv_out", Some(l), 1, out_width, &attn_out_batch);
                }

                let branch = self.attn_branch_rows(
                    l,
                    layer,
                    &normed_batch,
                    &mut attn_out_batch,
                    batch_size,
                    q_gate.as_deref(),
                    &v_batch,
                );
                // `wo`, the residual and the FFN on the device, with the
                // recurrent layers after it in the same submission
                // (#540), under the same fences as the recurrent run.
                #[cfg(feature = "metal")]
                if dump.is_none() && hrm.is_none() && parallel_ssm.is_none() && !carries_streams {
                    if let Some(end) = self.metal_attn_tail_prefill_run(
                        l,
                        layer,
                        &branch,
                        run_end,
                        start_pos,
                        &mut hidden_batch,
                        batch_size,
                        kv_caches,
                    ) {
                        l = end;
                        continue 'layers;
                    }
                }
                let projected_batch = self.project_attn_rows(
                    layer,
                    &branch,
                    batch_size,
                    slots,
                    parallel_ssm.as_deref(),
                );
                if let Some(d) = dump {
                    d.write("attn_out", Some(l), 1, hidden_dim, &projected_batch);
                }
                self.add_attention(l, layer, &mut hidden_batch, projected_batch, &mut inputs);
            } // 'attention
            let batch_size = trim.apply(l, n_layers, &inputs, &mut hidden_batch, batch_size);
            // A layer that adds attention last has no such node.
            if let Some(d) = dump.filter(|_| !inputs.holds_attention()) {
                d.write("ffn_inp", Some(l), 1, hidden_dim, &hidden_batch);
            }

            // --- FFN block ---
            self.ffn_block_batch(
                l,
                layer,
                &mut hidden_batch,
                batch_size,
                oai,
                residency
                    .as_ref()
                    .map(|p| p.layer_plan(self.physical_index(l))),
                inputs,
                ffn_block::BatchedFfnKernels::Prefill,
                skip_rows.as_deref().map(|rows| SkipStream { rows }),
                dump,
                slots,
            );
            if let Some(d) = dump {
                d.write("l_out", Some(l), 1, hidden_dim, &hidden_batch);
            }
            self.hrm_store(hrm.as_mut(), l, &hidden_batch);
            l += 1;
        }
        // `nemotron-h.cpp:252`: index `n_layers` is the stream after
        // the stack, before the final norm.
        taps.capture(n_layers, &hidden_batch);

        if let Some(slot) = last_logits {
            if slot.is_some() {
                return Vec::new();
            }
            if dump.is_none() {
                let last = &hidden_batch[hidden_batch.len() - hidden_dim..];
                return vec![self.final_norm.apply(last, self.config.rms_norm_eps)];
            }
        }
        let normed: Vec<Vec<f32>> = hidden_batch
            .par_chunks(hidden_dim)
            .map(|h| self.final_norm.apply(h, self.config.rms_norm_eps))
            .collect();
        taps.capture_normed(|| normed.concat());
        if let Some(d) = dump {
            d.write("result_norm", None, 1, hidden_dim, &normed.concat());
        }
        normed
    }
}
