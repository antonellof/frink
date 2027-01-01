//! RWKV-6's time mix (`rwkv6-base.cpp:38-175`) in a batch's encoder.

use super::super::kernels6::{self, Heads, Mix};
use super::super::{LinearMetal, Recurrence, TimeMix6Metal};
use super::*;

impl Batch<'_> {
    /// `slot::XN` into `slot::OUT`, and what the next batch reads of this one.
    pub(super) fn time_mix6(&mut self, w: &TimeMix6Metal<'_>, il: usize) -> Result<(), MetalError> {
        let (n, d) = (self.n, self.d);
        let (len, heads) = (n * d, d / HEAD_SIZE);
        let dev = self.device.clone();
        let linear = matches!(w.recurrence, Recurrence::GatedLinear);

        self.mixed(il, (w.lerp_x, 0), 0, (0, n))?;
        {
            let (x, terms) = (self.sc.buf(slot::MIXED), self.sc.buf(slot::TERMS));
            let encoder = self.enc.span("rwkv_low_rank")?;
            encode_gemm(encoder, &dev, &w.mix_down, x, terms, n)?;
        }
        let rows = w.mix_down.rows;
        self.act(slot::TERMS, Act::Tanh, (n * rows, rows))?;

        self.mix6(w, il, 0)?;
        self.low_rank(&w.decay, Some(Act::Tanh), slot::W)?;
        let Some(decay) = w.decay.bias else {
            return Err(MetalError::Unsupported("a decay without its own weight"));
        };
        let decay = resident_f32_shared(&dev, decay)?;
        self.act(slot::W, Act::DoubleExp(At::of(&decay.buffer)), (len, d))?;

        // Where a head has its keys as they come, they are in place already.
        let (key, value) = match (linear, w.kv_repeat(d)) {
            (false, _) => (slot::K, slot::V),
            (true, 1) => (slot::KV_KEY, slot::V),
            (true, _) => (slot::KV_KEY, slot::KV_VALUE),
        };
        self.mix6(w, il, 1)?;
        self.linear(&w.key, key)?;
        self.mix6(w, il, 2)?;
        self.linear(&w.value, value)?;
        self.mix6(w, il, 3)?;
        self.linear(&w.receptance, slot::R)?;
        self.mix6(w, il, 4)?;
        self.product(&w.gate, slot::GATE)?;
        let open = if linear { Act::Sigmoid } else { Act::Silu };
        self.act(slot::GATE, open, (len, d))?;
        self.keep(il, 0)?;

        let (sc, held) = (&self.sc, &self.layers[il]);
        let at = |s: usize| At::of(sc.buf(s));
        for (from, to, less) in [(key, slot::K, Some(at(slot::W))), (value, slot::V, None)] {
            if from != to {
                let encoder = self.enc.span("rwkv_heads")?;
                let shape = (n, heads, w.kv_repeat(d));
                kernels6::encode_heads(encoder, &dev, [at(from), at(to)], less, shape)?;
            }
        }

        let (first, norm) = match &w.recurrence {
            Recurrence::GatedLinear => (None, None),
            Recurrence::Wkv6 { first, group_norm } => {
                let [weight, bias] = group_norm;
                let norm = [
                    resident_f32_shared(&dev, weight)?,
                    resident_f32_shared(&dev, bias)?,
                ];
                (Some(resident_f32_shared(&dev, first)?), Some(norm))
            }
        };
        let recurrence = Heads {
            rows: [slot::K, slot::V, slot::R, slot::W].map(at),
            first: first.as_ref().map(|f| At::of(&f.buffer)),
            state: [self.side, self.side ^ 1].map(|s| At::of(&held.matrices[s])),
            out: at(slot::Y),
        };
        let encoder = self.enc.span("rwkv_wkv")?;
        kernels6::encode_wkv(encoder, &dev, recurrence, (n, heads))?;

        let norm = norm.as_ref();
        let join = Join {
            x: at(slot::Y),
            own: None,
            norm: norm.map(|[w, b]| ([&w.buffer, &b.buffer].map(|b| At::of(b)), GROUP_EPS)),
            gate: Some(at(slot::GATE)),
        };
        let encoder = self.enc.span("rwkv_join")?;
        kernels::encode_join(encoder, &dev, join, (n, heads))?;
        let (y, out) = (sc.buf(slot::Y), sc.buf(slot::OUT));
        let encoder = self.enc.span("rwkv_product")?;
        encode_gemm(encoder, &dev, &w.output, y, out, n)
    }

    /// Mix `mix` of the five into `slot::MIXED`.
    fn mix6(&mut self, w: &TimeMix6Metal<'_>, il: usize, mix: usize) -> Result<(), MetalError> {
        let (d, rank) = (self.d, w.rank());
        let up = resident_f32_shared(&self.device, w.mix_up)?;
        let lerp = resident_f32_shared(&self.device, w.lerp)?;
        let bufs = Mix {
            terms: At::of(self.sc.buf(slot::TERMS)),
            up: At::row(&up.buffer, mix, d * rank),
            lerp: At::row(&lerp.buffer, mix, d),
            x: At::of(self.sc.buf(slot::XN)),
            kept: At::row(&self.layers[il].kept[self.side], 0, d),
            out: At::of(self.sc.buf(slot::MIXED)),
        };
        let encoder = self.enc.span("rwkv_mix")?;
        kernels6::encode_mix(encoder, &self.device, bufs, mix, (self.n, d, rank))
    }

    /// `slot::MIXED` through a projection and its bias.
    fn linear(&mut self, l: &LinearMetal<'_>, out: usize) -> Result<(), MetalError> {
        self.product(&l.weight, out)?;
        let Some(bias) = l.bias else {
            return Ok(());
        };
        let bias = resident_f32_shared(&self.device, bias)?;
        let width = l.weight.rows;
        let plus = Act::Plus(At::of(&bias.buffer));
        self.act(out, plus, (self.n * width, width))
    }
}
