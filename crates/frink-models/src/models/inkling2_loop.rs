//! `inkling2_loop`: `src/models/inkling2-loop.cpp` at the pinned commit
//! (`ee467158`). Inkling-2-Mini is this architecture.
//!
//! Everything `inkling2` is ([`super::inkling2`]), with a LOOPED core:
//!
//! - **Hparams** (`:7-41`): `loop.start`, `loop.end`, `loop.count`,
//!   `loop.gate_rank` REQUIRED, `loop.varying` optional. The core is
//!   `[start, end)` on block boundaries, after a non-empty prelude, at
//!   least two passes (one when `varying`), no NextN layers. Each pass
//!   after the first has cache slots of its own, `n_phys + (count - 1) *
//!   (end - start)` in all, each with its own KV and conv state over the
//!   SHARED weights (`:65-70`).
//! - **Tensors** (`:43-63`): per core layer `loop_msg_query` (`{n_embd,
//!   4}`) and, for each of the Q, K, V and FFN inputs, a low-rank
//!   controller `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}`.
//! - **The walk** (`:76-123`): the prelude, then every pass restarting
//!   from the prelude's output and blocks; a pass after the first mixes
//!   a message per input out of the previous pass's bank (its blocks
//!   after the first core block, and its output) and runs each core
//!   layer under its controllers (`inkling2.cpp:262-273,330-335,410-412`).
//!   Then the epilogue and the output.
//!
//! `loop.varying` only relaxes the pass count check: upstream runs the
//! `loop.count` the file states either way.

use frink_core::weight_matrix::WeightMatrix;
use frink_gguf::TensorSource;

use super::inkling2::graph::{layer, mix, Step};
use super::inkling2::{Inkling2Engine, Inkling2Hparams, SlotState};
use crate::loader::LoadError;

/// The controller slots (`LOOP_CTRL_*`, `models.h`): the Q, K and V
/// inputs, then the FFN's.
pub const CTRL_Q: usize = 0;
pub const CTRL_FFN: usize = 3;
const N_CTRL: usize = 4;
const CTRL_NAMES: [&str; N_CTRL] = ["q", "k", "v", "ffn"];

/// One core layer's message query and controllers.
pub struct LoopLayer {
    /// `[4, n_embd]`.
    pub msg_query: Vec<f32>,
    pub down: [WeightMatrix; N_CTRL],
    pub gain: [WeightMatrix; N_CTRL],
    pub forget: [WeightMatrix; N_CTRL],
}

/// The looped core of an `inkling2_loop` file.
pub struct LoopCore {
    pub start: usize,
    pub end: usize,
    pub passes: usize,
    pub gate_rank: usize,
    pub varying: bool,
    /// Indexed by physical layer minus `start`.
    pub layers: Vec<LoopLayer>,
}

impl LoopCore {
    /// The core's layer count.
    pub fn len(&self) -> usize {
        self.end - self.start
    }

    pub fn is_empty(&self) -> bool {
        self.end == self.start
    }

    /// The cache slots past the physical layers (`:24`).
    pub fn extra_slots(&self) -> usize {
        (self.passes - 1) * self.len()
    }

    /// The layer walk of `:76-123`. `slots` are every cache slot, the
    /// physical layers first.
    pub(crate) fn walk(
        &self,
        engine: &Inkling2Engine,
        slots: &mut [SlotState],
        cur: Vec<f32>,
        blocks: &mut Vec<Vec<f32>>,
        step: Step,
    ) -> Vec<f32> {
        let n_phys = engine.hp.n_layer;
        let mut cur = cur;
        for (il, slot) in slots.iter_mut().enumerate().take(self.start) {
            cur = layer(engine, slot, il, cur, blocks, step, None);
        }
        let prelude = cur.clone();
        let prelude_blocks = blocks.clone();
        for pass in 0..self.passes {
            // The previous pass's bank: its blocks after the first core
            // block, and its output; the pass itself restarts from the
            // prelude.
            let (bank, bank_out) = if pass > 0 {
                let prev = std::mem::replace(blocks, prelude_blocks.clone());
                let out = std::mem::replace(&mut cur, prelude.clone());
                (prev[prelude_blocks.len() + 1..].to_vec(), out)
            } else {
                (Vec::new(), Vec::new())
            };
            for ip in self.start..self.end {
                let il = if pass == 0 {
                    ip
                } else {
                    n_phys + (pass - 1) * self.len() + (ip - self.start)
                };
                let slot = &mut slots[il];
                if pass == 0 {
                    cur = layer(engine, slot, ip, cur, blocks, step, None);
                    continue;
                }
                let lp = &self.layers[ip - self.start];
                let messages = mix(&bank, &bank_out, &lp.msg_query, engine.hp.n_embd);
                cur = layer(engine, slot, ip, cur, blocks, step, Some((&messages, lp)));
            }
        }
        for (il, slot) in slots.iter_mut().enumerate().take(n_phys).skip(self.end) {
            cur = layer(engine, slot, il, cur, blocks, step, None);
        }
        cur
    }
}

/// Reads and validates the loop keys (`:7-41`).
pub(crate) fn read_core_keys(
    file: &impl TensorSource,
    hp: &Inkling2Hparams,
) -> Result<(usize, usize, usize, usize, bool), LoadError> {
    let key = |s: &str| format!("{}.loop.{s}", hp.arch);
    let req = |s: &str| {
        file.metadata_u64(&key(s))
            .map(|v| v as usize)
            .ok_or_else(|| LoadError::MissingHparam(key(s)))
    };
    let (start, end, passes, rank) = (req("start")?, req("end")?, req("count")?, req("gate_rank")?);
    let varying = match file.metadata(&key("varying")) {
        None => false,
        Some(v) => file.metadata_bool(&key("varying")).ok_or_else(|| {
            LoadError::UnsupportedFeature(key("varying"), format!("not a bool: {v:?}"))
        })?,
    };
    let block = hp.attn_res_block;
    let min_passes = if varying { 1 } else { 2 };
    if passes < min_passes
        || rank == 0
        || start == 0
        || start >= end
        || end > hp.n_layer
        || !start.is_multiple_of(block)
        || !end.is_multiple_of(block)
    {
        return Err(LoadError::UnsupportedFeature(
            hp.arch.clone(),
            format!(
                "invalid loop core [{start}, {end}) with block size {block}, {passes} passes \
                 or gate rank {rank} for {} layers (inkling2-loop.cpp:19-23)",
                hp.n_layer
            ),
        ));
    }
    // `LLAMA_MAX_LAYERS` (`llama-hparams.h`).
    const LLAMA_MAX_LAYERS: usize = 512;
    let n_slot = hp.n_layer + (passes - 1) * (end - start);
    if n_slot > LLAMA_MAX_LAYERS {
        return Err(LoadError::ImplausibleHparam(
            key("count"),
            passes as u64,
            format!("{n_slot} cache slots exceed the maximum of {LLAMA_MAX_LAYERS} (:24-27)"),
        ));
    }
    Ok((start, end, passes, rank, varying))
}

/// The loop core's keys and tensors (`:43-63`).
pub(crate) fn load_core(
    file: &impl TensorSource,
    hp: &Inkling2Hparams,
    shape: &impl Fn(&str, &[usize]) -> Result<(), LoadError>,
) -> Result<LoopCore, LoadError> {
    let (start, end, passes, gate_rank, varying) = read_core_keys(file, hp)?;
    let n_embd = hp.n_embd;
    let mut layers = Vec::with_capacity(end - start);
    for il in start..end {
        let name = |t: &str| format!("blk.{il}.loop_{t}.weight");
        shape(&name("msg_query"), &[n_embd, N_CTRL])?;
        let msg_query = crate::loader::load_f32_vec(file, &name("msg_query"))?;
        let mats = |part: &str, dims: [usize; 2]| -> Result<[WeightMatrix; N_CTRL], LoadError> {
            let mut out = Vec::with_capacity(N_CTRL);
            for c in CTRL_NAMES {
                let n = name(&format!("{c}_ctrl_{part}"));
                shape(&n, &dims)?;
                out.push(crate::loader::load_weight_matrix(file, &n)?);
            }
            Ok(out.try_into().unwrap_or_else(|_| unreachable!()))
        };
        let down = mats("down", [2 * n_embd, gate_rank])?;
        let gain = mats("gain", [gate_rank, n_embd])?;
        let forget = mats("forget", [gate_rank, n_embd])?;
        layers.push(LoopLayer {
            msg_query,
            down,
            gain,
            forget,
        });
    }
    Ok(LoopCore {
        start,
        end,
        passes,
        gate_rank,
        varying,
        layers,
    })
}
