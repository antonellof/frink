//! `std::mt19937` and the two distributions llama.cpp's masked-diffusion loop
//! draws from, as libstdc++ computes them: the answers CI's oracle gives.
//!
//! The generator is fixed by the C++ standard, the distributions are not.
//! libc++ agrees with libstdc++ on both but for a draw that rounds to 1,
//! which libstdc++ replaces by the number below it and libc++ returns. For
//! `f32` that is one draw in 2^25, so llama.cpp built on a Mac may leave a
//! token masked there that the same build on Linux fills in.

const N: usize = 624;
const M: usize = 397;

pub(super) struct Mt19937 {
    state: [u32; N],
    at: usize,
}

impl Mt19937 {
    pub(super) fn new(seed: u32) -> Self {
        let mut state = [seed; N];
        for i in 1..N {
            let before = state[i - 1];
            state[i] = (before ^ (before >> 30))
                .wrapping_mul(1_812_433_253)
                .wrapping_add(i as u32);
        }
        Self { state, at: N }
    }

    fn refill(&mut self) {
        for i in 0..N {
            let y = (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % N] & 0x7fff_ffff);
            let odd = if y & 1 == 1 { 0x9908_b0df } else { 0 };
            self.state[i] = self.state[(i + M) % N] ^ (y >> 1) ^ odd;
        }
        self.at = 0;
    }

    pub(super) fn draw(&mut self) -> u32 {
        if self.at == N {
            self.refill();
        }
        let mut y = self.state[self.at];
        self.at += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// `std::uniform_real_distribution<float>(0, 1)`: one draw.
    pub(super) fn uniform_f32(&mut self) -> f32 {
        let x = self.draw() as f32 / 4_294_967_296.0;
        x.min(1.0f32.next_down())
    }

    /// `std::uniform_real_distribution<double>(0, 1)`: two, the low one first.
    pub(super) fn uniform_f64(&mut self) -> f64 {
        const WORD: f64 = 4_294_967_296.0;
        let low = f64::from(self.draw());
        let sum = low + f64::from(self.draw()) * WORD;
        (sum / (WORD * WORD)).min(1.0f64.next_down())
    }
}
