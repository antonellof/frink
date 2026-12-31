//! The Walsh-Hadamard rotation of an indexer's queries and keys, as the
//! graphs of GLM-5.2's family write it: `ggml_mul_mat` with the matrix
//! (`glm-dsa.cpp`, `deepseek32.cpp`, `mistral-large4.cpp`,
//! `dots3note.cpp`), not `llama_mul_mat_hadamard`, which ggml-metal runs
//! as a butterfly (`crate::hadamard`).
//!
//! The kernel goes by the heads of one token (`ne11`): a key is one row
//! and takes the matvec, and more than 16 query heads take the GEMM, whose
//! rounding can choose other positions than the butterfly's (#1164).

use std::sync::Mutex;

use crate::bind::{Dev, Enc};
use crate::gpu::{resident_weight_buffer, MetalError, MulMmSgLaunch};
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLBuffer;

type Buffer = ProtocolObject<dyn MTLBuffer>;

/// `ggml_gen_hadamard`'s matrix of `dim`, a power of two, in the bytes of
/// its f32. One a width, kept for the process as the GPU's copy is.
fn matrix(dim: usize) -> &'static [u8] {
    static MADE: Mutex<Vec<(usize, &'static [u8])>> = Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, m)) = made.iter().find(|(d, _)| *d == dim) {
        return m;
    }
    let one = 1.0 / (dim as f32).sqrt();
    let bytes: Vec<u8> = (0..dim * dim)
        .flat_map(|at| {
            let odd = ((at / dim) & (at % dim)).count_ones() % 2 == 1;
            (if odd { -one } else { one }).to_le_bytes()
        })
        .collect();
    let bytes: &'static [u8] = bytes.leak();
    made.push((dim, bytes));
    bytes
}

/// `out = H x` for `n` tokens of `heads` rows of `dim`.
pub(crate) fn encode_index_rotation(
    enc: &Enc,
    dev: &Dev,
    [x, out]: [&Buffer; 2],
    dim: usize,
    heads: usize,
    n: usize,
) -> Result<(), MetalError> {
    let weights = matrix(dim);
    let l = MulMmSgLaunch {
        weights,
        rows: dim,
        row_bytes: dim * 4,
        fn_name: "f32_mul_mm_sg",
        block_bytes: 4,
        block_elems: 1,
        scale: None,
    };
    let w = resident_weight_buffer(dev, weights)?;
    crate::few_row::encode_in_groups(enc, dev, &l, &w, x, out, n * heads, heads)
}

#[cfg(test)]
mod tests {
    use super::{encode_index_rotation, matrix};
    use crate::bind::testing::{buf, read, run};

    /// `1 + 2^-12` is 1 in half, and the first channel is eight times it.
    /// Only the GEMM rounds, which ggml-metal takes above 16 heads of one
    /// token, however many tokens there are.
    #[test]
    #[ignore = "needs Metal"]
    fn a_query_is_rounded_above_16_heads_of_one_token() {
        let (x, dim) = (1.0 + 1.0 / 4096.0, 64);
        for (heads, n, each) in [(1, 40, x), (10, 4, x), (16, 2, x), (20, 2, 1.0)] {
            let mut got = Vec::new();
            run(|enc, dev| {
                let rows = heads * n * dim;
                let (q, out) = (buf(dev, &vec![x; rows]), buf(dev, &vec![0.0; rows]));
                encode_index_rotation(enc, dev, [&q, &out], dim, heads, n).unwrap();
                got = vec![out];
            });
            let got = read(&got[0], heads * n * dim);
            for row in got.chunks_exact(dim) {
                assert_eq!(row[0], 8.0 * each, "{heads} heads, {n} tokens");
            }
        }
    }

    /// Against the recursion `ggml_gen_hadamard` fills it by.
    #[test]
    fn the_matrix_is_ggmls() {
        let n = 8;
        let mut want = vec![0f32; n * n];
        want[0] = 1.0 / (n as f32).sqrt();
        let mut s = 1;
        while s < n {
            for i in 0..s {
                for j in 0..s {
                    let v = want[i * n + j];
                    want[(i + s) * n + j] = v;
                    want[i * n + j + s] = v;
                    want[(i + s) * n + j + s] = -v;
                }
            }
            s *= 2;
        }
        let got: Vec<f32> = matrix(n)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert_eq!(got, want);
    }
}
