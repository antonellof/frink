//! The candidates of one masked position, and llama.cpp's sampler chain over
//! them: top-k, top-p, temperature, and the draw.
//!
//! `sampler_chain::Candidates` keeps its list sorted from the start. Here the
//! order is part of the answer: without a top-k or top-p llama.cpp leaves the
//! list in the vocabulary's order, the draw walks it in that order, and the
//! margin is that of its first two entries.

use super::random::Mt19937;
use super::{DiffusionError, DiffusionParams};

#[derive(Clone, Copy)]
struct Candidate {
    id: usize,
    logit: f32,
    p: f32,
}

#[derive(Default)]
pub(super) struct Candidates {
    list: Vec<Candidate>,
    sorted: bool,
}

/// What the chain leaves of a position: the token it drew, and the
/// probabilities of the ones it drew from.
pub(super) struct Drawn<'a> {
    pub(super) id: usize,
    pub(super) p: f32,
    list: &'a [Candidate],
}

impl Drawn<'_> {
    /// `-sum(p * log(p))`, over the candidates that are left.
    pub(super) fn entropy(&self) -> f32 {
        let sum = self
            .list
            .iter()
            .fold(0.0f32, |sum, c| sum + c.p * (c.p + 1e-10f32).ln());
        -sum
    }

    pub(super) fn margin(&self) -> f32 {
        match self.list {
            [a, b, ..] => a.p - b.p,
            [a] => a.p,
            [] => 0.0,
        }
    }
}

impl Candidates {
    pub(super) fn draw(
        &mut self,
        logits: &[f32],
        params: &DiffusionParams,
        rng: &mut Mt19937,
    ) -> Result<Drawn<'_>, DiffusionError> {
        // Here and not after top-k, which can cut a NaN off or leave one
        // candidate, whose probability is 1 whatever its logit.
        if logits.iter().any(|l| l.is_nan()) {
            return Err(DiffusionError::NotFinite);
        }
        self.sorted = false;
        self.list.clear();
        self.list
            .extend(
                logits
                    .iter()
                    .enumerate()
                    .map(|(id, &logit)| Candidate { id, logit, p: 0.0 }),
            );
        if params.top_k > 0 {
            self.top_k(params.top_k as usize);
        }
        if params.top_p < 1.0 {
            self.top_p(params.top_p);
        }
        if params.temperature > 0.0 {
            for c in &mut self.list {
                c.logit /= params.temperature;
            }
        }
        let at = self.select(rng)?;
        let Candidate { id, p, .. } = self.list[at];
        let list = &self.list;
        Ok(Drawn { id, p, list })
    }

    /// Equal logits stay in the vocabulary's order. `std::partial_sort`
    /// promises none for them.
    fn top_k(&mut self, k: usize) {
        let order =
            |a: &Candidate, b: &Candidate| b.logit.total_cmp(&a.logit).then(a.id.cmp(&b.id));
        if k < self.list.len() {
            self.list.select_nth_unstable_by(k, order);
            self.list.truncate(k);
        }
        self.list.sort_unstable_by(order);
        self.sorted = true;
    }

    fn largest(&self) -> f32 {
        let over = if self.sorted { 1 } else { self.list.len() };
        self.list[..over]
            .iter()
            .fold(f32::NEG_INFINITY, |max, c| max.max(c.logit))
    }

    /// The probabilities are added up before the list is sorted, as upstream.
    fn top_p(&mut self, p: f32) {
        let max = self.largest();
        let mut sum = 0.0f32;
        for c in &mut self.list {
            c.p = (c.logit - max).exp();
            sum += c.p;
        }
        for c in &mut self.list {
            c.p /= sum;
        }
        if !self.sorted {
            self.top_k(self.list.len());
        }
        let mut reached = 0.0f32;
        let last = self.list.iter().position(|c| {
            reached += c.p;
            reached >= p
        });
        if let Some(last) = last {
            self.list.truncate(last + 1);
        }
    }

    /// llama.cpp's `dist` sampler. A single candidate still takes its draw.
    fn select(&mut self, rng: &mut Mt19937) -> Result<usize, DiffusionError> {
        let drawn = rng.uniform_f64();
        if let [only] = self.list.as_mut_slice() {
            only.p = 1.0;
            return Ok(0);
        }
        let max = self.largest();
        let mut sum = 0.0f64;
        for c in &mut self.list {
            c.p = (c.logit - max).exp();
            sum += f64::from(c.p);
        }
        // Upstream draws from these all the same, and gets the last token.
        if !sum.is_finite() || sum <= 0.0 {
            return Err(DiffusionError::NotFinite);
        }
        let target = sum * drawn;
        let mut run = 0.0f64;
        let at = self.list.iter().position(|c| {
            run += f64::from(c.p);
            run >= target
        });
        for c in &mut self.list {
            c.p = (f64::from(c.p) / sum) as f32;
        }
        Ok(at.unwrap_or(self.list.len() - 1))
    }
}
