use super::*;
use crate::lightning::{lightning_step, slope_scale, slopes};

struct Input {
    parts: [Vec<f32>; 3],
    slopes: Vec<f32>,
    n: usize,
    d: usize,
}

/// Q, K and V of about 0.5, no two rows alike.
fn input(heads: usize, n: usize, d: usize) -> Input {
    let part = |p: usize| {
        (0..heads * n * d)
            .map(|i| (((i * 7919 + p * 104_729) % 65_521) as f32 * 0.37).sin() * 0.7)
            .collect()
    };
    Input {
        parts: [part(0), part(1), part(2)],
        slopes: slopes(heads),
        n,
        d,
    }
}

const SCALE_OF: (usize, usize) = (1, 4);

impl Input {
    /// Tokens `from..to` in one chunk.
    fn chunk(
        &self,
        from: usize,
        to: usize,
        state: &mut [f32],
        product: impl Fn(&Product<'_>) -> Vec<f32>,
    ) -> Vec<f32> {
        let cut = |m: &[f32]| -> Vec<f32> {
            m.chunks(self.n * self.d)
                .flat_map(|h| h[from * self.d..to * self.d].to_vec())
                .collect()
        };
        let [q, k, v] = self.parts.each_ref().map(|m| cut(m));
        Chunk {
            q: &q,
            k: &k,
            v: &v,
            n: to - from,
            head_dim: self.d,
            slopes: &self.slopes,
            scale: slope_scale(SCALE_OF.0, SCALE_OF.1),
        }
        .run(state, product)
    }

    /// The recurrence over the tokens `from..to`, laid out as a chunk's.
    fn steps(&self, from: usize, to: usize, state: &mut [f32]) -> Vec<f32> {
        let d = self.d;
        let mut out = Vec::new();
        for (h, state) in state.chunks_mut(d * d).enumerate() {
            let decay = (-slope_scale(SCALE_OF.0, SCALE_OF.1) * self.slopes[h]).exp();
            for t in from..to {
                let at = (h * self.n + t) * d;
                let [q, k, v] = self.parts.each_ref().map(|m| &m[at..at + d]);
                out.extend(lightning_step(q, k, v, state, decay));
            }
        }
        out
    }
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0.0, |m, (a, b)| m.max((a - b).abs() / b.abs().max(1.0)))
}

/// In f32 the graph's form and the recurrence are one function, from an
/// empty state and from a full one, whatever the cuts. 2.1e-6 at most
/// here, relative above 1.
#[test]
fn in_f32_a_chunk_is_the_recurrence() {
    let (heads, n, d) = (3, 40, 8);
    let input = input(heads, n, d);
    let mut stepped = vec![0.0; heads * d * d];
    let first = input.steps(0, 25, &mut stepped);
    let after_first = stepped.clone();
    let second = input.steps(25, n, &mut stepped);

    let mut state = vec![0.0; heads * d * d];
    let far = worst(&input.chunk(0, 25, &mut state, |p| p.exact()), &first);
    assert!(far < 1e-5, "{far:e}");
    assert!(worst(&state, &after_first) < 1e-5);
    let far = worst(&input.chunk(25, n, &mut state, |p| p.exact()), &second);
    assert!(far < 1e-5, "{far:e}");
    let far = worst(&state, &stepped);
    assert!(far < 1e-5, "{far:e}");
}

/// The four products, by the shape ggml's rule reads: `ne00` and `ne11`.
#[test]
fn the_products_are_the_graphs_four() {
    let (heads, n, d) = (2, 5, 3);
    let seen = std::cell::RefCell::new(Vec::new());
    input(heads, n, d).chunk(0, n, &mut vec![0.0; heads * d * d], |p| {
        seen.borrow_mut().push((p.cols, p.rows, p.batch));
        p.exact()
    });
    assert_eq!(
        seen.into_inner(),
        [(d, d, n), (d, n, n), (n, d, n), (n, d, d)]
    );
}

#[cfg(feature = "metal")]
mod on_metal {
    use super::*;

    /// 8 wide heads round from 32 tokens on, and from 32 wide on also
    /// shorter batches; whole steps of 64 stay in f32 up to 16 rows.
    #[test]
    #[ignore = "needs Metal"]
    fn a_chunk_is_needed_where_a_product_takes_the_gemm() {
        for (d, n, want) in [
            (8, 1, false),
            (8, 31, false),
            (8, 32, true),
            (32, 8, false),
            (32, 9, true),
            (128, 1, false),
            (128, 16, false),
            (128, 17, true),
        ] {
            assert_eq!(rounds(d, n), want, "{d} wide, {n} tokens");
        }
    }

    /// Each slice is multiplied by its own matrix, and the product is the
    /// one a loaded matrix of the same values has.
    #[test]
    #[ignore = "needs Metal"]
    fn a_computed_product_is_the_plain_matrixs() {
        let (slices, rows, cols, batch) = (3, 40, 48, 20);
        let values = |seed: usize, n: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 7919 + seed) % 65_521) as f32 * 0.37).sin())
                .collect()
        };
        let (w, x) = (
            values(1, slices * rows * cols),
            values(2, slices * batch * cols),
        );
        let p = Product {
            w: &w,
            x: &x,
            slices,
            rows,
            cols,
            batch,
        };
        let got = p.run();
        assert_ne!(got, p.exact(), "the GEMM rounded nothing");
        for s in 0..slices {
            let w = w[s * rows * cols..(s + 1) * rows * cols].to_vec();
            let x = &x[s * batch * cols..(s + 1) * batch * cols];
            let want = frink_metal::gpu::launch_plain_gemm(&w, rows, cols, false, x, batch);
            assert_eq!(
                got[s * batch * rows..(s + 1) * batch * rows],
                want.unwrap().expect("the GEMM's"),
                "slice {s}"
            );
        }
    }

    /// One buffer, other values: nothing is kept by address.
    #[test]
    #[ignore = "needs Metal"]
    fn a_computed_matrix_is_read_again() {
        let (rows, cols, batch) = (32, 32, 9);
        let x = vec![1.0; batch * cols];
        let mut w = vec![1.0; rows * cols];
        for value in [1.0f32, 2.0, 3.0] {
            // The cache of loaded matrices samples 64 words; none of
            // them sees this one.
            w[5] = value;
            let p = Product {
                w: &w,
                x: &x,
                slices: 1,
                rows,
                cols,
                batch,
            };
            assert_eq!(p.run()[0], 31.0 + value);
        }
    }
}
