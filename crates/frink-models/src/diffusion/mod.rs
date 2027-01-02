//! Masked-diffusion text generation: `diffusion_generate` of llama.cpp's
//! `examples/diffusion/diffusion.cpp`.
//!
//! The answer starts as masks. Every step decodes the whole sequence, without
//! a causal mask, draws a token for each position that is still masked, and
//! keeps some of them. Which ones is the [`Algorithm`], how many the
//! [`Schedule`].
//!
//! The loop knows no model: it is given a function from tokens to the logits
//! of every position ([`DiffusionModel::logits`] is one). Two of upstream's
//! settings have no field here, because its command never hands them on: the
//! classifier-free guidance scale and the algorithm temperature.

mod candidates;
mod model;
#[cfg(test)]
mod model_tests;
mod random;
#[cfg(test)]
mod tests;

pub use model::{is_diffusion_arch, DiffusionModel};

use candidates::Candidates;
use random::Mt19937;

/// How sure a position is, which decides the ones that are kept first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Algorithm {
    /// No order: each position is kept or not by a draw of its own.
    Origin,
    /// The entropy of its candidates, the largest first, as upstream has it.
    Entropy,
    /// The first candidate's probability less the second's.
    Margin,
    Random,
    /// The probability of the token drawn.
    Confidence,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Schedule {
    /// Over the whole answer at once, by a time that falls from 1 to `eps`.
    Timestep { eps: f32 },
    /// Block by block, each with its share of the steps.
    Block { length: usize },
}

#[derive(Clone, Debug)]
pub struct DiffusionParams {
    pub steps: usize,
    pub schedule: Schedule,
    pub algorithm: Algorithm,
    /// No division by it at 0 or below. The draw stays.
    pub temperature: f32,
    /// Off at 0 and below.
    pub top_k: i32,
    /// Off from 1.
    pub top_p: f32,
    pub seed: u32,
    pub gumbel_noise: bool,
    /// A position's logits are the row before it.
    pub shift_logits: bool,
    pub mask: usize,
    /// Of prompt and answer together.
    pub length: usize,
}

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum DiffusionError {
    #[error("diffusion needs a prompt")]
    NoPrompt,
    #[error("a prompt of {prompt} tokens leaves no room for an answer in a length of {length}")]
    NoRoom { prompt: usize, length: usize },
    #[error("diffusion needs at least one step")]
    NoSteps,
    #[error("a length of {length} is not a multiple of the block length {block}")]
    Blocks { length: usize, block: usize },
    #[error("{steps} steps cannot be shared equally among {blocks} blocks")]
    Steps { steps: usize, blocks: usize },
    #[error("the model gave {values} logits, which {length} tokens cannot share")]
    Logits { values: usize, length: usize },
    #[error("the model's logits are not finite")]
    NotFinite,
}

impl DiffusionParams {
    /// The number of blocks. Upstream aborts on lengths and steps that do not
    /// divide.
    fn blocks(&self, prompt: usize) -> Result<usize, DiffusionError> {
        let Self { length, steps, .. } = *self;
        if prompt == 0 {
            return Err(DiffusionError::NoPrompt);
        }
        if length <= prompt {
            return Err(DiffusionError::NoRoom { prompt, length });
        }
        if steps == 0 {
            return Err(DiffusionError::NoSteps);
        }
        let Schedule::Block { length: block } = self.schedule else {
            return Ok(1);
        };
        if block == 0 || length % block != 0 {
            return Err(DiffusionError::Blocks { length, block });
        }
        let blocks = length / block;
        if steps % blocks != 0 {
            return Err(DiffusionError::Steps { steps, blocks });
        }
        Ok(blocks)
    }
}

/// How many of `left` masks the timestep schedule fills in at `step`.
///
/// Every operation is rounded to `f32`, the product in `1 - q * (1 - eps)`
/// too: the reference is GCC 13 for baseline x86-64, which has no fused
/// instruction to put there. A compiler with one rounds that product and its
/// subtraction once, and the truncation below can make a token of the last
/// bit: clang on arm64 does, and so does a GCC that targets x86-64-v3.
fn timestep_count(step: usize, steps: usize, left: usize, eps: f32) -> usize {
    let time = |step: usize| 1.0 - step as f32 / steps as f32 * (1.0 - eps);
    let share = if step + 1 < steps {
        1.0 - time(step + 1) / time(step)
    } else {
        1.0
    };
    (left as f32 * share) as usize
}

fn add_gumbel_noise(logits: &mut [f32], temperature: f32, rng: &mut Mt19937) {
    for l in logits {
        let noise = rng.uniform_f64().max(1e-20);
        let gumbel = (-noise.ln()).powf(f64::from(temperature));
        *l = (f64::from(l.exp()) / gumbel) as f32;
    }
}

/// Runs the loop and returns the whole sequence, prompt included.
///
/// `decode` writes the logits of every position of a sequence, end to end,
/// over what the step before left in its buffer. There is one for the run:
/// 512 rows of a vocabulary of 150 000 are some 300 MB. `on_step` sees
/// each step's number and the tokens it starts from.
pub fn generate<E: From<DiffusionError>>(
    params: &DiffusionParams,
    prompt: &[usize],
    mut decode: impl FnMut(&[usize], &mut Vec<f32>) -> Result<(), E>,
    mut on_step: impl FnMut(usize, &[usize]),
) -> Result<Vec<usize>, E> {
    let blocks = params.blocks(prompt.len())?;
    let steps = params.steps / blocks;
    let mut tokens = prompt.to_vec();
    tokens.resize(params.length, params.mask);

    // Two generators from one seed: the chain's own, and the loop's.
    let mut chain_rng = Mt19937::new(params.seed);
    let mut rng = Mt19937::new(params.seed);
    let mut candidates = Candidates::default();
    let mut logits = Vec::new();

    for block in 0..blocks {
        // The prompt pushes the blocks along, so the last is cut off.
        let range = match params.schedule {
            Schedule::Timestep { .. } => 0..params.length,
            Schedule::Block { length } => {
                let start = prompt.len() + block * length;
                start..(start + length).min(params.length)
            }
        };
        let masks = |tokens: &[usize]| -> Vec<usize> {
            range
                .clone()
                .filter(|&i| tokens[i] == params.mask)
                .collect()
        };
        let in_block = masks(&tokens).len();

        for step in 0..steps {
            on_step(block * steps + step, &tokens);
            decode(&tokens, &mut logits)?;
            let (values, length) = (logits.len(), params.length);
            if values == 0 || values % length != 0 {
                return Err(DiffusionError::Logits { values, length }.into());
            }
            let vocab = values / length;
            let masked = masks(&tokens);
            if masked.is_empty() {
                break;
            }
            // Upstream's noise goes on the first row and no other.
            if params.gumbel_noise && params.temperature > 0.0 {
                add_gumbel_noise(&mut logits[..vocab], params.temperature, &mut rng);
            }
            let row = |pos: usize| {
                let from = pos.saturating_sub(usize::from(params.shift_logits));
                &logits[from * vocab..][..vocab]
            };
            let count = match params.schedule {
                Schedule::Timestep { eps } => timestep_count(step, steps, masked.len(), eps),
                Schedule::Block { .. } => in_block / steps + usize::from(step < in_block % steps),
            };

            if params.algorithm == Algorithm::Origin {
                let share = count as f32 / masked.len() as f32;
                for pos in masked {
                    if rng.uniform_f32() < share {
                        tokens[pos] = candidates.draw(row(pos), params, &mut chain_rng)?.id;
                    }
                }
                continue;
            }
            let mut drawn = Vec::with_capacity(masked.len());
            for pos in masked {
                let c = candidates.draw(row(pos), params, &mut chain_rng)?;
                let sure = match params.algorithm {
                    Algorithm::Entropy => c.entropy(),
                    Algorithm::Margin => c.margin(),
                    Algorithm::Random => rng.uniform_f32(),
                    Algorithm::Origin | Algorithm::Confidence => c.p,
                };
                // `+ 0.0`: an entropy of -0 is equal to one of 0.
                drawn.push((sure + 0.0, pos, c.id));
            }
            drawn.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            for &(_, pos, id) in drawn.iter().take(count) {
                tokens[pos] = id;
            }
        }
    }
    Ok(tokens)
}
