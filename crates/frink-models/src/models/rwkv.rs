//! RWKV's engine: `rwkv7` ([`super::rwkv7`]) and `arwkv7` ([`super::arwkv7`])
//! over the time mix they share ([`super::rwkv7_base`]), on the host CPU or
//! whole on Metal (`rwkv/metal.rs`); `rwkv6` ([`super::rwkv6`]) and
//! `rwkv6qwen2` ([`super::rwkv6qwen2`]) over theirs ([`super::rwkv6_base`]), on
//! the host alone (#1242).
//!
//! No attention and no K/V rows. What a sequence carries is, for every layer,
//! the last token's normed rows that the next one is mixed with
//! (`llama_hparams::n_embd_r`: one for the time mix and, where the FFN sees
//! the token before too, one for that) and a square matrix a head
//! (`n_embd_s`), all F32 whatever the cache types say. It is a reduction over
//! the whole prefix: it is never cut back to an earlier position, and nothing
//! but [`forward`] writes one. Where it is, on the host or on the device, is
//! settled when the sequence starts.

#[cfg(feature = "metal")]
mod metal;

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;

use frink_core::ggml_f32::{silu_row, WKV_STEP};
use frink_core::kernel_registry as reg;
use frink_core::recurrent_state::RecurrentState;
use frink_core::weight_matrix::{HostScope, WeightMatrix};
use frink_gguf::{ShardedGguf, TensorSource};

use super::arwkv7::{self, ARWKV7_ARCH};
use super::rwkv6::{self, RWKV6_ARCH};
use super::rwkv6_base;
use super::rwkv6qwen2::{self, RWKV6QWEN2_ARCH};
use super::rwkv7::{self, RWKV7_ARCH};
use super::rwkv7_base::{self, mixed};
use crate::decoder::StepFailed;
use crate::engine::{Engine, ExpertMap, Placement};
use crate::gdn::sigmoid;
use crate::loader::required::{refuse, req_f32, req_u64};
use crate::loader::LoadError;
use crate::models::deepseek4::graph::{mul_mat, N_UBATCH};
use crate::models::deepseek4::load::Reader;
use crate::norm::NormOp;

/// The architectures this engine serves.
pub const RWKV_ARCHES: [&str; 4] = [RWKV6_ARCH, RWKV6QWEN2_ARCH, RWKV7_ARCH, ARWKV7_ARCH];

/// What the time mix reads of the header, by its version.
#[derive(Debug, Clone, PartialEq)]
pub enum Ranks {
    Rwkv6(rwkv6_base::Ranks),
    Rwkv7(rwkv7_base::Ranks),
}

/// What `load_arch_hparams` and the common loader read of an architecture and
/// its graph uses.
#[derive(Debug, Clone, PartialEq)]
pub struct RwkvHparams {
    pub arch: &'static str,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_ff: usize,
    /// `wkv.head_size`, a head's width and the side of its matrix.
    pub head_size: usize,
    pub ranks: Ranks,
    /// Rows of the token before that a layer keeps.
    pub n_shift: usize,
    /// Of every norm but the time mix's group norm.
    pub eps: f32,
    /// Layers after which `rwkv6` halves the stream; 0 is never.
    pub rescale_every: usize,
}

/// What follows the time mix in a layer.
pub enum Ffn {
    /// `value @ relu(key @ mixed)^2`, `mixed` with the token before, and on
    /// `rwkv6` times `sigmoid(receptance @ mixed)`, mixed by its own weights.
    ChannelMix {
        lerp: Arc<[f32]>,
        key: WeightMatrix,
        value: WeightMatrix,
        receptance: Option<(Arc<[f32]>, WeightMatrix)>,
    },
    /// `down @ (silu(gate @ x) * (up @ x))`.
    Gated {
        gate: WeightMatrix,
        up: WeightMatrix,
        down: WeightMatrix,
    },
}

pub enum Time {
    Rwkv6(rwkv6_base::TimeMix),
    Rwkv7(rwkv7_base::TimeMix),
}

pub struct Layer {
    pub time_norm: NormOp,
    pub time: Time,
    pub ffn_norm: NormOp,
    pub ffn: Ffn,
}

impl Layer {
    fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        let mut all = match &self.time {
            Time::Rwkv6(time) => time.matrices(),
            Time::Rwkv7(time) => time.matrices(),
        };
        match &self.ffn {
            Ffn::ChannelMix {
                key,
                value,
                receptance,
                ..
            } => {
                all.extend([(key, "channel_mix_key"), (value, "channel_mix_value")]);
                let receptance = receptance.iter();
                all.extend(receptance.map(|(_, m)| (m, "channel_mix_receptance")));
            }
            Ffn::Gated { gate, up, down } => {
                all.extend([(gate, "ffn_gate"), (up, "ffn_up"), (down, "ffn_down")])
            }
        }
        all
    }
}

/// The RWKV engine.
pub struct RwkvEngine {
    pub hp: RwkvHparams,
    tok_embd: WeightMatrix,
    /// `token_embd_norm`, on `rwkv6` and `rwkv7`.
    tok_norm: Option<NormOp>,
    layers: Vec<Layer>,
    output_norm: NormOp,
    output: WeightMatrix,
    /// What the device run reads beside the weights, or why it cannot take
    /// this file; built on first use.
    #[cfg(feature = "metal")]
    device_plan: std::sync::OnceLock<Result<metal::DevicePlan, &'static str>>,
    /// For tests: the batch, counted from 1 over every sequence, that is
    /// reported as failed by the device. 0 is none.
    #[doc(hidden)]
    pub fail_batch: AtomicUsize,
}

/// One sequence's history: a state a layer, its `conv` the rows of the token
/// before and its `ssm` the heads' matrices. With `device` set the layers' is
/// there, and `layers` is empty.
pub struct RwkvState {
    n_past: usize,
    layers: Vec<RecurrentState>,
    #[cfg(feature = "metal")]
    device: Option<frink_metal::rwkv7::Rwkv7Device>,
    /// Set by the batch the device did not finish, and by a device with no
    /// room for the sequence. No batch runs after it, here or on the host.
    failed: Option<StepFailed>,
}

impl RwkvState {
    /// Whether the sequence runs on the device.
    pub fn on_device(&self) -> bool {
        #[cfg(feature = "metal")]
        return self.device.is_some();
        #[cfg(not(feature = "metal"))]
        false
    }
}

/// `{arch}.{name}`, which is not 0.
pub(super) fn count(file: &impl TensorSource, arch: &str, name: &str) -> Result<usize, LoadError> {
    match req_u64(file, &format!("{arch}.{name}"))? {
        0 => Err(refuse(arch, format!("`{name}` is 0"))),
        v => Ok(v as usize),
    }
}

/// `rwkv7.cpp:3-11` and `arwkv7.cpp:3-11`, which read the same keys, as
/// `rwkv6.cpp:3-10` and `rwkv6qwen2.cpp:3-10` do.
fn read_hparams(file: &impl TensorSource) -> Result<RwkvHparams, LoadError> {
    // `LLAMA_MAX_LAYERS`.
    const MAX_LAYERS: usize = 512;
    let arch = file.metadata_str("general.architecture").unwrap_or("");
    let Some(arch) = RWKV_ARCHES.into_iter().find(|a| *a == arch) else {
        return Err(LoadError::UnsupportedArchitecture(arch.to_string()));
    };
    let no = |why: String| refuse(arch, why);
    let key = |name: &str| format!("{arch}.{name}");
    let count = |name: &str| count(file, arch, name);
    let v7 = matches!(arch, RWKV7_ARCH | ARWKV7_ARCH);
    if file.metadata("prism.hadamard.version").is_some() {
        return Err(no("folded weights (`prism.hadamard`) are not served".into()));
    }
    let n_layer = count("block_count")?;
    if n_layer > MAX_LAYERS {
        return Err(no(format!(
            "`block_count` = {n_layer}: llama.cpp has room for {MAX_LAYERS} layers"
        )));
    }
    let n_embd = count("embedding_length")?;
    let head_size = count("wkv.head_size")?;
    if v7 && !head_size.is_multiple_of(WKV_STEP) {
        return Err(no(format!(
            "`wkv.head_size` = {head_size} is not a multiple of {WKV_STEP}: llama.cpp's kernel \
             steps by up to that many values and reads past the head (ops.cpp:12202)"
        )));
    }
    if !n_embd.is_multiple_of(head_size) {
        return Err(no(format!(
            "`embedding_length` = {n_embd} is not a multiple of `wkv.head_size` = {head_size}"
        )));
    }
    // Absent, it is 2, and each graph asserts its own.
    let n_shift = file
        .metadata_u64(&key("token_shift_count"))
        .map_or(2, |v| v as usize);
    let (want, line, eps) = match arch {
        RWKV7_ARCH => (2, "rwkv7.cpp:124", "attention.layer_norm_epsilon"),
        RWKV6_ARCH => (2, "rwkv6.cpp:101", "attention.layer_norm_epsilon"),
        ARWKV7_ARCH => (1, "arwkv7.cpp:118", "attention.layer_norm_rms_epsilon"),
        _ => (1, "rwkv6qwen2.cpp:92", "attention.layer_norm_rms_epsilon"),
    };
    if n_shift != want {
        return Err(no(format!(
            "`token_shift_count` is {n_shift} and the graph keeps {want} ({line})"
        )));
    }
    Ok(RwkvHparams {
        arch,
        n_layer,
        n_embd,
        n_vocab: file
            .find_tensor("token_embd.weight")
            .and_then(|t| t.shape.get(1).copied())
            .unwrap_or(0) as usize,
        n_ff: count("feed_forward_length")?,
        head_size,
        ranks: match v7 {
            true => Ranks::Rwkv7(rwkv7_base::Ranks::read(file, arch)?),
            false => Ranks::Rwkv6(rwkv6_base::Ranks::read(file, arch, n_embd / head_size)?),
        },
        n_shift,
        eps: req_f32(file, &key(eps))?,
        rescale_every: match arch {
            RWKV6_ARCH => file
                .metadata_u64(&key("rescale_every_n_layers"))
                .unwrap_or(0) as usize,
            _ => 0,
        },
    })
}

/// Reads a file of one of [`RWKV_ARCHES`] into its engine.
pub fn load_rwkv_engine(file: &ShardedGguf) -> Result<RwkvEngine, LoadError> {
    // The matrices are the host's; the device run reads them where they are.
    let _host = HostScope::new();
    let hp = read_hparams(file)?;
    let (d, top) = (hp.n_embd, Reader::top(file));
    type LoadNorm = fn(&Reader<'_>, &str, usize) -> Result<NormOp, LoadError>;
    let own = matches!(hp.arch, RWKV6_ARCH | RWKV7_ARCH);
    let norm: LoadNorm = match hp.arch {
        RWKV6QWEN2_ARCH => rwkv6qwen2::output_norm,
        ARWKV7_ARCH => arwkv7::norm,
        _ => rwkv7::norm,
    };
    let load_layer = |il: usize| {
        let r = Reader::block(file, il);
        match &hp.ranks {
            Ranks::Rwkv6(ranks) if own => rwkv6::load_layer(&r, il, &hp, ranks),
            Ranks::Rwkv6(ranks) => rwkv6qwen2::load_layer(&r, il, &hp, ranks),
            Ranks::Rwkv7(ranks) if own => rwkv7::load_layer(&r, il, &hp, ranks),
            Ranks::Rwkv7(ranks) => arwkv7::load_layer(&r, il, &hp, ranks),
        }
    };
    let engine = RwkvEngine {
        tok_embd: top.mat("token_embd", &[d, hp.n_vocab])?,
        tok_norm: match own {
            true => Some(norm(&top, "token_embd_norm", d)?),
            false => None,
        },
        layers: (0..hp.n_layer).map(load_layer).collect::<Result<_, _>>()?,
        output_norm: norm(&top, "output_norm", d)?,
        output: top.mat("output", &[d, hp.n_vocab])?,
        #[cfg(feature = "metal")]
        device_plan: Default::default(),
        fail_batch: AtomicUsize::new(0),
        hp,
    };
    crate::loader::assert_every_tensor_consumed(file)?;
    engine.probe_kernels();
    #[cfg(feature = "metal")]
    engine.probe_device_run();
    reg::seal_or_error().map_err(|e| LoadError::StrictKernels(e.to_string()))?;
    Ok(engine)
}

/// The row ahead of each of `rows`: `kept`, the last of the batch before,
/// and then `rows` without its last, which `kept` holds after.
fn shifted(kept: &mut [f32], rows: &[f32]) -> Vec<f32> {
    let (ahead, last) = rows.split_at(rows.len() - kept.len());
    let before = [&*kept, ahead].concat();
    kept.copy_from_slice(last);
    before
}

fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
}

/// Runs `tokens` as one ubatch after what `state` holds, and returns the last
/// one's logits when `want_logits` (`rwkv7.cpp:120-213`, `arwkv7.cpp:117-206`,
/// `rwkv6.cpp:99-194`, `rwkv6qwen2.cpp:91-172`).
fn forward(
    engine: &RwkvEngine,
    tokens: &[usize],
    start_pos: usize,
    state: &mut RwkvState,
    want_logits: bool,
) -> Vec<f32> {
    if state.failed.is_none() && engine.batch_fails() {
        state.failed = Some(StepFailed::Device("a test said so".to_string()));
    }
    if state.failed.is_some() {
        return Vec::new();
    }
    let hp = &engine.hp;
    assert_eq!(start_pos, state.n_past, "a state is fed in order");
    let (n, d) = (tokens.len(), hp.n_embd);
    let normed = |norm: &NormOp, x: &[f32]| -> Vec<f32> {
        x.chunks_exact(d)
            .flat_map(|row| norm.apply(row, hp.eps))
            .collect()
    };
    let mut x = Vec::with_capacity(n * d);
    for &t in tokens {
        assert!(
            t < hp.n_vocab,
            "token {t} is outside the {}-token vocabulary",
            hp.n_vocab
        );
        x.extend(engine.tok_embd.dequant_row(t));
    }
    state.n_past += n;
    #[cfg(feature = "metal")]
    if let Some(device) = &mut state.device {
        let logits = metal::forward(engine, device, &x, want_logits);
        return logits.unwrap_or_else(|why| {
            state.failed = Some(StepFailed::Device(why));
            Vec::new()
        });
    }
    if let Some(norm) = &engine.tok_norm {
        x = normed(norm, &x);
    }
    let mut first_value = None;
    for (il, (layer, kept)) in engine.layers.iter().zip(&mut state.layers).enumerate() {
        let (time_kept, ffn_kept) = kept.conv.split_at_mut(d);
        let cur = normed(&layer.time_norm, &x);
        let before = shifted(time_kept, &cur);
        let matrices = &mut kept.ssm;
        let out = match &layer.time {
            Time::Rwkv6(time) => time.forward(&cur, &before, matrices, hp.head_size),
            Time::Rwkv7(time) => {
                time.forward(&cur, &before, &mut first_value, matrices, hp.head_size)
            }
        };
        add(&mut x, &out);

        // Only the last token of the last layer goes on, and it only where
        // logits are asked for; what the layer keeps is of every token.
        let from = match (il + 1 == hp.n_layer, want_logits) {
            (false, _) => 0,
            (true, true) => (n - 1) * d,
            (true, false) => n * d,
        };
        let out = match &layer.ffn {
            Ffn::ChannelMix {
                lerp,
                key,
                value,
                receptance,
            } => {
                let cur = normed(&layer.ffn_norm, &x);
                let before = shifted(ffn_kept, &cur);
                let mixed_by = |lerp: &[f32]| mixed(&cur[from..], &before[from..], lerp);
                let mixed = mixed_by(lerp);
                let rows = mixed.len() / d;
                let mut k = mul_mat(key, &mixed, rows);
                k.iter_mut().for_each(|k| {
                    *k = k.max(0.0);
                    *k *= *k;
                });
                let mut out = mul_mat(value, &k, rows);
                if let Some((lerp, receptance)) = receptance {
                    let mixed = mixed_by(lerp);
                    let r = mul_mat(receptance, &mixed, rows);
                    out.iter_mut().zip(r).for_each(|(o, r)| *o *= sigmoid(r));
                }
                out
            }
            Ffn::Gated { gate, up, down } => {
                let cur = normed(&layer.ffn_norm, &x[from..]);
                let rows = cur.len() / d;
                let mut up = mul_mat(up, &cur, rows);
                let gate = mul_mat(gate, &cur, rows);
                for (up, gate) in up.chunks_exact_mut(hp.n_ff).zip(gate.chunks_exact(hp.n_ff)) {
                    up.iter_mut().zip(silu_row(gate)).for_each(|(u, g)| *u *= g);
                }
                mul_mat(down, &up, rows)
            }
        };
        x.drain(..from);
        add(&mut x, &out);
        if hp.rescale_every > 0 && (il + 1).is_multiple_of(hp.rescale_every) {
            x.iter_mut().for_each(|x| *x *= 0.5);
        }
    }
    if !want_logits {
        return Vec::new();
    }
    mul_mat(&engine.output, &normed(&engine.output_norm, &x), 1)
}

impl RwkvEngine {
    /// Why a sequence would not run on the device this build has.
    fn refused(&self) -> Option<&'static str> {
        #[cfg(feature = "metal")]
        return self.device_refusal();
        #[cfg(not(feature = "metal"))]
        None
    }

    /// Refuses, by what is missing, an offload that was asked for and that a
    /// sequence would not get.
    pub fn require_device(&self) -> Result<(), String> {
        crate::offload::whole_on_metal("RWKV", || self.refused())
    }

    /// For tests: the same weights cut into heads of another width.
    #[doc(hidden)]
    pub fn with_head_size(mut self, head_size: usize) -> Self {
        self.hp.head_size = head_size;
        #[cfg(feature = "metal")]
        {
            self.device_plan = Default::default();
        }
        self
    }

    /// Counts a batch towards `fail_batch`, and whether this is the one.
    fn batch_fails(&self) -> bool {
        self.fail_batch.load(Relaxed) > 0 && self.fail_batch.fetch_sub(1, Relaxed) == 1
    }

    /// Resolves every kernel the engine takes on the host, before the registry is
    /// sealed. Call under a [`HostScope`].
    fn probe_kernels(&self) {
        if !reg::enabled() {
            return;
        }
        let ends = [(&self.tok_embd, "token_embd"), (&self.output, "output")];
        let inner = self.layers.iter().flat_map(Layer::matrices);
        for (m, role) in ends.into_iter().chain(inner) {
            m.probe_kernels(role);
        }
    }
}

impl Engine for RwkvEngine {
    type State = RwkvState;

    fn new_state(&self) -> RwkvState {
        let hp = &self.hp;
        #[cfg(feature = "metal")]
        let (device, failed) = match metal::new_device(self) {
            Ok(device) => (device, None),
            Err(why) => (None, Some(StepFailed::Device(why))),
        };
        #[cfg(not(feature = "metal"))]
        let failed = None;
        let mut state = RwkvState {
            n_past: 0,
            layers: Vec::new(),
            #[cfg(feature = "metal")]
            device,
            failed,
        };
        if !state.on_device() {
            let zeros = |_| RecurrentState::zeros(hp.n_shift * hp.n_embd, hp.n_embd * hp.head_size);
            state.layers = (0..hp.n_layer).map(zeros).collect();
        }
        state
    }

    fn vocab_size(&self) -> usize {
        self.hp.n_vocab
    }

    fn expert_map(&self) -> ExpertMap {
        ExpertMap::none(Placement::whole_or_host(|| self.refused()))
    }

    fn failure<'s>(&self, state: &'s RwkvState) -> Option<&'s StepFailed> {
        state.failed.as_ref()
    }

    fn widest_layer_macs(&self) -> Option<usize> {
        let layers = self.layers.iter().flat_map(Layer::matrices);
        layers.map(|(m, _)| m.rows() * m.cols()).max()
    }

    fn forward_token_on_worker(
        &self,
        token_id: usize,
        pos: usize,
        state: &mut RwkvState,
    ) -> Vec<f32> {
        let _host = HostScope::new();
        forward(self, &[token_id], pos, state, true)
    }

    /// The prompt in llama.cpp's ubatches.
    fn prefill(&self, tokens: &[usize], start_pos: usize, state: &mut RwkvState) -> Vec<f32> {
        let _host = HostScope::new();
        let n_chunks = tokens.len().div_ceil(N_UBATCH);
        let mut last = Vec::new();
        for (i, chunk) in tokens.chunks(N_UBATCH).enumerate() {
            let pos = start_pos + i * N_UBATCH;
            last = frink_core::par::decode_step(self.widest_layer_macs(), || {
                forward(self, chunk, pos, state, i + 1 == n_chunks)
            });
            if state.failed.is_some() {
                return Vec::new();
            }
        }
        last
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::scored_vocab::MetadataOnlyGguf;
    use frink_gguf::GgufValue;

    fn own(arch: &str) -> bool {
        matches!(arch, RWKV6_ARCH | RWKV7_ARCH)
    }

    fn header(arch: &str, with: &[(&str, u32)]) -> MetadataOnlyGguf {
        let keys = [
            ("block_count", 2),
            ("embedding_length", 128),
            ("feed_forward_length", 160),
            ("wkv.head_size", 64),
            ("token_shift_count", if own(arch) { 2 } else { 1 }),
            ("attention.decay_lora_rank", 8),
            ("attention.iclr_lora_rank", 8),
            ("attention.value_residual_mix_lora_rank", 8),
            ("time_mix_extra_dim", 8),
            ("time_decay_extra_dim", 8),
        ];
        let mut file =
            MetadataOnlyGguf::new().with("general.architecture", GgufValue::String(arch.into()));
        for (key, value) in keys.iter().chain(with) {
            file = file.with(&format!("{arch}.{key}"), GgufValue::U32(*value));
        }
        file
    }

    fn eps(arch: &str) -> String {
        let rms = if own(arch) { "" } else { "rms_" };
        format!("{arch}.attention.layer_norm_{rms}epsilon")
    }

    /// Sabotage: take the head-size check out of `read_hparams`, or give both
    /// architectures two shifts.
    #[test]
    fn what_the_graph_cannot_run_is_refused_by_name() {
        for arch in RWKV_ARCHES {
            let read = |with: &[(&str, u32)]| {
                read_hparams(&header(arch, with).with(&eps(arch), GgufValue::F32(1e-3)))
            };
            let hp = read(&[]).unwrap();
            assert_eq!((hp.n_embd, hp.head_size, hp.eps), (128, 64, 1e-3));
            let narrow = read(&[("wkv.head_size", 32)]);
            let own = match &hp.ranks {
                Ranks::Rwkv7(ranks) => {
                    assert_eq!((ranks.decay, ranks.gate), (8, 0));
                    let why = narrow.unwrap_err().to_string();
                    assert!(why.contains("reads past the head"), "{arch}: {why}");
                    ("attention.decay_lora_rank", 0, "decay_lora_rank")
                }
                // Its kernels have a loop for what is left of a head.
                Ranks::Rwkv6(ranks) => {
                    assert_eq!((ranks.mix, ranks.n_head_kv), (8, 2));
                    assert_eq!(narrow.unwrap().head_size, 32);
                    ("time_mix_extra_dim", 0, "time_mix_extra_dim")
                }
            };
            for (key, value, says) in [
                own,
                ("wkv.head_size", 0, "`wkv.head_size` is 0"),
                ("embedding_length", 96, "not a multiple of `wkv.head_size`"),
                ("token_shift_count", 3, "`token_shift_count` is 3"),
                ("block_count", 513, "512 layers"),
            ] {
                let why = read(&[(key, value)]).unwrap_err().to_string();
                assert!(why.contains(says), "{arch} {key} = {value}: {why}");
            }
        }
    }

    /// Fewer heads of keys and values are `rwkv6qwen2`'s alone, and each is
    /// read by a whole number of heads.
    ///
    /// Sabotage: take the check out of `rwkv6_base::Ranks::read`.
    #[test]
    fn heads_of_keys_and_values_the_graph_cannot_repeat_are_refused() {
        let read = |arch: &str, kv: u32| {
            let wide = [
                ("embedding_length", 256),
                ("attention.head_count", 0),
                ("attention.head_count_kv", kv),
            ];
            read_hparams(&header(arch, &wide).with(&eps(arch), GgufValue::F32(1e-3)))
        };
        for (arch, kv, takes) in [
            (RWKV6QWEN2_ARCH, 0, Some(4)),
            (RWKV6QWEN2_ARCH, 2, Some(2)),
            (RWKV6QWEN2_ARCH, 3, None),
            (RWKV6QWEN2_ARCH, 8, None),
            (RWKV6_ARCH, 4, Some(4)),
            (RWKV6_ARCH, 2, None),
        ] {
            match (read(arch, kv), takes) {
                (Ok(hp), Some(n)) => {
                    assert!(matches!(hp.ranks, Ranks::Rwkv6(r) if r.n_head_kv == n))
                }
                (Err(why), None) => {
                    let why = why.to_string();
                    assert!(why.contains(&format!("{kv} heads of keys")), "{why}");
                }
                (got, _) => panic!("{arch} with {kv}: {got:?}"),
            }
        }
    }

    /// Upstream reads neither as required, and its value is then whatever
    /// was in memory.
    ///
    /// Sabotage: read the other architecture's key.
    #[test]
    fn a_file_without_its_epsilon_is_refused_by_name() {
        for arch in RWKV_ARCHES {
            let why = read_hparams(&header(arch, &[])).unwrap_err().to_string();
            assert!(why.contains(&eps(arch)), "{arch}: {why}");
        }
    }

    /// Why `fixture` does not load once `edit` has had its bytes and where the
    /// header's `tensor` ends in them, its name being what goes before.
    fn refused(fixture: &str, tensor: &str, edit: impl Fn(&mut [u8], usize)) -> String {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
        let mut bytes = std::fs::read(format!("{dir}/{fixture}.gguf")).unwrap();
        let name = tensor.as_bytes();
        let at = bytes.windows(name.len()).position(|w| w == name).unwrap();
        edit(&mut bytes, at + name.len());
        let file = format!("frink_{tensor}_{}.gguf", std::process::id());
        let path = std::env::temp_dir().join(file);
        std::fs::write(&path, bytes).unwrap();
        let loaded = ShardedGguf::open(&path)
            .map_err(LoadError::from)
            .and_then(|file| load_rwkv_engine(&file));
        std::fs::remove_file(&path).unwrap();
        loaded.err().expect("refused").to_string()
    }

    /// The gate reads a sixth mix (`rwkv7-base.cpp:61-63`), which the loader
    /// of `arwkv7` does not ask for. The file is `arwkv7_wide`, its first
    /// layer said to have five.
    ///
    /// Sabotage: drop the `gated` check in `TimeMix::load`.
    #[test]
    fn a_gate_with_five_mixes_is_refused_by_name() {
        let name = "blk.0.time_mix_lerp_fused.weight";
        let why = refused("arwkv7_wide_tiny", name, |bytes, dims| {
            // The count of dimensions, and then the fourth of them.
            assert_eq!(bytes[dims..dims + 4], 4u32.to_le_bytes());
            let last = dims + 4 + 3 * 8;
            assert_eq!(bytes[last..last + 8], 6u64.to_le_bytes());
            bytes[last..last + 8].copy_from_slice(&5u64.to_le_bytes());
        });
        assert!(why.contains("5 mixes") && why.contains("gate"), "{why}");
    }

    /// A value matrix renamed to `rwkv6`'s `time_mix_first`, and the low-rank
    /// terms said to be F16, in which ggml would round the other factor too.
    ///
    /// Sabotage: drop the check in `rwkv6_base::TimeMix::load`; read
    /// `time_mix_w2` with `Reader::vec`.
    #[test]
    fn what_rwkv6s_time_mix_cannot_take_is_refused_by_name() {
        let name = "blk.0.time_mix_value.weight";
        let why = refused("rwkv6qwen2_tiny", name, |bytes, end| {
            let at = end - "value.weight".len();
            bytes[at..at + 5].copy_from_slice(b"first");
        });
        assert!(why.contains("`rwkv6`'s"), "{why}");
        for file in ["rwkv6_tiny", "rwkv6qwen2_tiny"] {
            let why = refused(file, "blk.1.time_mix_w2.weight", |bytes, dims| {
                assert_eq!(bytes[dims..dims + 4], 3u32.to_le_bytes());
                let dtype = dims + 4 + 3 * 8;
                assert_eq!(bytes[dtype..dtype + 4], 0u32.to_le_bytes());
                bytes[dtype] = 1;
            });
            assert!(why.contains("time_mix_w2") && why.contains("F16"), "{why}");
        }
    }
}
