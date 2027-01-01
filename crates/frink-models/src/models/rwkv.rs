//! RWKV's engine, on the host CPU or whole on Metal (`rwkv/metal.rs`): `rwkv7`
//! ([`super::rwkv7`]) and `arwkv7` ([`super::arwkv7`]) over the time mix they
//! share ([`super::rwkv7_base`]).
//! `rwkv6` and `rwkv6qwen2` have another time mix and are refused (#1242).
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
use super::rwkv7::{self, RWKV7_ARCH};
use super::rwkv7_base::{mixed, TimeMix};
use crate::decoder::StepFailed;
use crate::engine::{Engine, ExpertMap, Placement};
use crate::loader::required::{refuse, req_f32, req_u64};
use crate::loader::LoadError;
use crate::models::deepseek4::graph::{mul_mat, N_UBATCH};
use crate::models::deepseek4::load::Reader;
use crate::norm::NormOp;

/// The architectures this engine serves.
pub const RWKV_ARCHES: [&str; 2] = [RWKV7_ARCH, ARWKV7_ARCH];

/// What `load_arch_hparams` and the common loader read of either
/// architecture and its graph uses.
#[derive(Debug, Clone, PartialEq)]
pub struct RwkvHparams {
    pub arch: &'static str,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_ff: usize,
    /// `wkv.head_size`, a head's width and the side of its matrix.
    pub head_size: usize,
    /// Ranks of the time mix's low-rank terms.
    pub decay: usize,
    pub iclr: usize,
    pub value_mix: usize,
    pub gate: usize,
    /// Rows of the token before that a layer keeps.
    pub n_shift: usize,
    /// Of every norm but the time mix's group norm.
    pub eps: f32,
}

/// What follows the time mix in a layer.
pub enum Ffn {
    /// `value @ relu(key @ mixed)^2`, `mixed` with the token before.
    ChannelMix {
        lerp: Arc<[f32]>,
        key: WeightMatrix,
        value: WeightMatrix,
    },
    /// `down @ (silu(gate @ x) * (up @ x))`.
    Gated {
        gate: WeightMatrix,
        up: WeightMatrix,
        down: WeightMatrix,
    },
}

pub struct Layer {
    pub time_norm: NormOp,
    pub time: TimeMix,
    pub ffn_norm: NormOp,
    pub ffn: Ffn,
}

impl Layer {
    fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        let mut all = self.time.matrices();
        match &self.ffn {
            Ffn::ChannelMix { key, value, .. } => {
                all.extend([(key, "channel_mix_key"), (value, "channel_mix_value")])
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
    /// `token_embd_norm`, on `rwkv7` alone.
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

/// `rwkv7.cpp:3-11` and `arwkv7.cpp:3-11`, which read the same keys.
fn read_hparams(file: &impl TensorSource) -> Result<RwkvHparams, LoadError> {
    // `LLAMA_MAX_LAYERS`.
    const MAX_LAYERS: usize = 512;
    let arch = file.metadata_str("general.architecture").unwrap_or("");
    let Some(arch) = RWKV_ARCHES.into_iter().find(|a| *a == arch) else {
        return Err(LoadError::UnsupportedArchitecture(arch.to_string()));
    };
    let no = |why: String| refuse(arch, why);
    let key = |name: &str| format!("{arch}.{name}");
    let count = |name: &str| match req_u64(file, &key(name))? {
        0 => Err(no(format!("`{name}` is 0"))),
        v => Ok(v as usize),
    };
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
    if !head_size.is_multiple_of(WKV_STEP) {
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
        _ => (1, "arwkv7.cpp:118", "attention.layer_norm_rms_epsilon"),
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
        decay: count("attention.decay_lora_rank")?,
        iclr: count("attention.iclr_lora_rank")?,
        value_mix: count("attention.value_residual_mix_lora_rank")?,
        gate: file
            .metadata_u64(&key("attention.gate_lora_rank"))
            .unwrap_or(0) as usize,
        n_shift,
        eps: req_f32(file, &key(eps))?,
    })
}

/// Reads an `rwkv7` or `arwkv7` file into its engine.
pub fn load_rwkv_engine(file: &ShardedGguf) -> Result<RwkvEngine, LoadError> {
    // The matrices are the host's; the device run reads them where they are.
    let _host = HostScope::new();
    let hp = read_hparams(file)?;
    let (d, top) = (hp.n_embd, Reader::top(file));
    type LoadNorm = fn(&Reader<'_>, &str, usize) -> Result<NormOp, LoadError>;
    type LoadLayer = fn(&Reader<'_>, usize, &RwkvHparams) -> Result<Layer, LoadError>;
    let (norm, load_layer): (LoadNorm, LoadLayer) = match hp.arch {
        RWKV7_ARCH => (rwkv7::norm, rwkv7::load_layer),
        _ => (arwkv7::norm, arwkv7::load_layer),
    };
    let engine = RwkvEngine {
        tok_embd: top.mat("token_embd", &[d, hp.n_vocab])?,
        tok_norm: match hp.arch {
            RWKV7_ARCH => Some(norm(&top, "token_embd_norm", d)?),
            _ => None,
        },
        layers: (0..hp.n_layer)
            .map(|il| load_layer(&Reader::block(file, il), il, &hp))
            .collect::<Result<_, _>>()?,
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
/// one's logits when `want_logits` (`rwkv7.cpp:120-213`, `arwkv7.cpp:117-206`).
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
        let out = layer
            .time
            .forward(&cur, &before, &mut first_value, matrices, hp.head_size);
        add(&mut x, &out);

        // Only the last token of the last layer goes on, and it only where
        // logits are asked for; what the layer keeps is of every token.
        let from = match (il + 1 == hp.n_layer, want_logits) {
            (false, _) => 0,
            (true, true) => (n - 1) * d,
            (true, false) => n * d,
        };
        let out = match &layer.ffn {
            Ffn::ChannelMix { lerp, key, value } => {
                let cur = normed(&layer.ffn_norm, &x);
                let before = shifted(ffn_kept, &cur);
                let mixed = mixed(&cur[from..], &before[from..], lerp);
                let rows = mixed.len() / d;
                let mut k = mul_mat(key, &mixed, rows);
                k.iter_mut().for_each(|k| {
                    *k = k.max(0.0);
                    *k *= *k;
                });
                mul_mat(value, &k, rows)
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

    fn header(arch: &str, with: &[(&str, u32)]) -> MetadataOnlyGguf {
        let keys = [
            ("block_count", 2),
            ("embedding_length", 128),
            ("feed_forward_length", 160),
            ("wkv.head_size", 64),
            ("token_shift_count", if arch == RWKV7_ARCH { 2 } else { 1 }),
            ("attention.decay_lora_rank", 8),
            ("attention.iclr_lora_rank", 8),
            ("attention.value_residual_mix_lora_rank", 8),
        ];
        let mut file =
            MetadataOnlyGguf::new().with("general.architecture", GgufValue::String(arch.into()));
        for (key, value) in keys.iter().chain(with) {
            file = file.with(&format!("{arch}.{key}"), GgufValue::U32(*value));
        }
        file
    }

    fn eps(arch: &str) -> String {
        let rms = if arch == RWKV7_ARCH { "" } else { "rms_" };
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
            assert_eq!(
                (hp.n_embd, hp.head_size, hp.gate, hp.eps),
                (128, 64, 0, 1e-3)
            );
            for (key, value, says) in [
                ("wkv.head_size", 32, "reads past the head"),
                ("wkv.head_size", 0, "`wkv.head_size` is 0"),
                ("embedding_length", 96, "not a multiple of `wkv.head_size`"),
                ("token_shift_count", 3, "`token_shift_count` is 3"),
                ("attention.decay_lora_rank", 0, "decay_lora_rank"),
                ("block_count", 513, "512 layers"),
            ] {
                let why = read(&[(key, value)]).unwrap_err().to_string();
                assert!(why.contains(says), "{arch} {key} = {value}: {why}");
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

    /// The gate reads a sixth mix (`rwkv7-base.cpp:61-63`), which the loader
    /// of `arwkv7` does not ask for. The file is `arwkv7_wide`, its first
    /// layer said to have five.
    ///
    /// Sabotage: drop the `gated` check in `TimeMix::load`.
    #[test]
    fn a_gate_with_five_mixes_is_refused_by_name() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
        let mut bytes = std::fs::read(format!("{dir}/arwkv7_wide_tiny.gguf")).unwrap();
        let name = b"blk.0.time_mix_lerp_fused.weight";
        let at = bytes.windows(name.len()).position(|w| w == name).unwrap();
        // The count of dimensions, and then the fourth of them.
        let dims = at + name.len();
        assert_eq!(bytes[dims..dims + 4], 4u32.to_le_bytes());
        let last = dims + 4 + 3 * 8;
        assert_eq!(bytes[last..last + 8], 6u64.to_le_bytes());
        bytes[last..last + 8].copy_from_slice(&5u64.to_le_bytes());
        let path = std::env::temp_dir().join(format!("frink_arwkv7_{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let loaded = ShardedGguf::open(&path)
            .map_err(LoadError::from)
            .and_then(|file| load_rwkv_engine(&file));
        std::fs::remove_file(&path).unwrap();
        let why = loaded.err().expect("refused").to_string();
        assert!(why.contains("5 mixes") && why.contains("gate"), "{why}");
    }
}
