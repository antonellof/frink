//! libggml's own answers at the pin for quantized and F32 CPU matmuls
//! and for `ggml_soft_max`, `ggml_norm`, `ggml_silu` and
//! `ggml_ssm_scan`, as f32 bits (#895, #918, #927, #945).
//! `tools/ggml_mul_mat_vectors.c` draws each weight and its
//! activations from one LCG and runs `ggml_mul_mat` or
//! `ggml_mul_mat_id` on one thread, the weight in the buffer llama.cpp
//! would put it in, so a case takes the kernel llama.cpp takes.
//!
//! The files under `ggml_vectors/` are its stdout, one per ISA
//! (`tools/oracle/mul_mat_vectors.sh`, run by `scripts/oracle.sh`;
//! ADR 0011: regenerated, never edited):
//!
//! | file | libggml build |
//! |---|---|
//! | `x86_avx2.txt` | the oracle's x86-64 build (AVX2, FMA, F16C), CI |
//! | `x86_generic.txt` | SSE4.2 only (a Nehalem), CI |
//! | `aarch64.txt` | the oracle's build on Apple silicon (NEON, DotProd: the `8x4` repack; `ggml_norm` through Accelerate) |
//! | `aarch64_i8mm.txt` | the same with i8mm (the `8x8` repack, and two-row `vec_dot`s) and no Accelerate (`ggml_norm` in NEON) |
//!
//! frink-core's matmul tests compile this file too, by path.

pub(crate) const X86_AVX2: &str = include_str!("ggml_vectors/x86_avx2.txt");
pub(crate) const X86_GENERIC: &str = include_str!("ggml_vectors/x86_generic.txt");
#[allow(dead_code)] // read where the host is aarch64
pub(crate) const AARCH64: &str = include_str!("ggml_vectors/aarch64.txt");
#[allow(dead_code)] // as above
pub(crate) const AARCH64_I8MM: &str = include_str!("ggml_vectors/aarch64_i8mm.txt");

/// The kinds the harness draws: name, block bytes, elements, and the
/// offsets of the block's f16 fields, in its own table's order.
const KINDS: [(&str, u32, usize, usize, &[usize]); 13] = [
    ("q2_K", 10, 84, 256, &[80, 82]),
    ("q3_K", 11, 110, 256, &[108]),
    ("q4_K", 12, 144, 256, &[0, 2]),
    ("q5_K", 13, 176, 256, &[0, 2]),
    ("q6_K", 14, 210, 256, &[208]),
    ("q4_1", 3, 20, 32, &[0, 2]),
    ("q5_0", 6, 22, 32, &[0]),
    ("q5_1", 7, 24, 32, &[0, 2]),
    ("q1_0", 41, 18, 128, &[0]),
    ("q2_0", 42, 18, 64, &[0]),
    ("tq2_0", 35, 66, 256, &[64]),
    ("nvfp4", 40, 36, 64, &[]),
    ("f32", 0, 4, 1, &[]),
];

/// The most columns any case has; the harness draws this many always.
const MAX_N: usize = 6;

/// One case: its inputs, redrawn, and libggml's output.
pub(crate) struct Case {
    pub(crate) kind: &'static str,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) n: usize,
    /// What `ggml_mul_mat_ext` multiplies the product by: the harness's
    /// `WEIGHT_SCALE` for `nvfp4`, whose files always hold one, else 1.
    pub(crate) scale: f32,
    /// `ggml_mul_mat_id` over one expert, rather than `ggml_mul_mat`.
    pub(crate) routed: bool,
    /// `rows` quantized rows.
    pub(crate) weight: Vec<u8>,
    /// `n` activations of `cols`.
    pub(crate) x: Vec<f32>,
    /// `[n][rows]`, as f32 bits.
    pub(crate) out: Vec<u32>,
}

#[allow(dead_code)] // frink-core's tests take whole weights and batches
impl Case {
    pub(crate) fn row(&self, r: usize) -> &[u8] {
        let bytes = self.weight.len() / self.rows;
        &self.weight[r * bytes..(r + 1) * bytes]
    }

    pub(crate) fn act(&self, a: usize) -> &[f32] {
        &self.x[a * self.cols..(a + 1) * self.cols]
    }
}

impl std::fmt::Display for Case {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let op = if self.routed { "mul_mat_id" } else { "mul_mat" };
        let Case {
            kind,
            rows,
            cols,
            n,
            ..
        } = self;
        write!(f, "{kind} rows={rows} cols={cols} n={n} {op}")
    }
}

/// One draw of the LCG as the harness's `rnd`: in [-2, 2).
fn unit(draw: u32) -> f32 {
    (draw as f32 / 16777216.0 - 0.5) * 4.0
}

/// One op's one-row cases in a file: the inputs, redrawn, and
/// libggml's outputs as f32 bits.
fn row_cases(text: &str, op: &str, scale: f32, shift: f32) -> Vec<(Vec<f32>, Vec<u32>)> {
    let mut cases: Vec<(Vec<f32>, Vec<u32>)> = Vec::new();
    for group in text.split(&format!("\n{op} n=")).skip(1) {
        let mut lines = group.lines();
        let n: usize = lines.next().unwrap().parse().unwrap();
        let mut st = 777 + n as u32;
        let values = (0..n).map(|_| {
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            unit(st >> 8) * scale + shift
        });
        let values = values.collect();
        let bits: Vec<u32> = lines
            .take_while(|l| l.starts_with("0x"))
            .flat_map(|l| l.split(' '))
            .map(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).unwrap())
            .collect();
        assert_eq!(bits.len(), n, "{op} n={n}");
        cases.push((values, bits));
    }
    assert!(!cases.is_empty(), "no {op} case in the file");
    cases
}

/// `ggml_soft_max`'s cases: scores and probabilities.
#[allow(dead_code)] // read by frink-core's tests
pub(crate) fn soft_max_cases(text: &str) -> Vec<(Vec<f32>, Vec<u32>)> {
    row_cases(text, "soft_max", 4.0, 0.0)
}

/// `ggml_norm`'s cases, with an epsilon of 1e-5.
#[allow(dead_code)] // as above
pub(crate) fn norm_cases(text: &str) -> Vec<(Vec<f32>, Vec<u32>)> {
    row_cases(text, "norm", 4.0, 1.0)
}

/// `ggml_silu`'s cases, in [-100, 100): an argument past 87 leaves the
/// normal range of `exp`.
#[allow(dead_code)] // as above
pub(crate) fn silu_cases(text: &str) -> Vec<(Vec<f32>, Vec<u32>)> {
    row_cases(text, "silu", 50.0, 0.0)
}

/// One `ggml_ssm_scan` case: [`ScanCase::HEADS`] heads, one group of B
/// and C, [`ScanCase::ROWS`] tokens.
#[allow(dead_code)] // read by frink-core's tests
pub(crate) struct ScanCase {
    pub(crate) d_state: usize,
    /// Channels a head: two for Mamba-2, one for Mamba-1.
    pub(crate) head_dim: usize,
    /// Mamba-1's decay, one A a state rather than one a head.
    pub(crate) per_state: bool,
    pub(crate) state: Vec<f32>,
    pub(crate) x: Vec<f32>,
    /// `[ROWS][HEADS]`: the softplus of each `dt`, as the C library the
    /// file was made with rounds it.
    pub(crate) softplus: Vec<f32>,
    /// `[ROWS][HEADS]`, and one a state where [`Self::per_state`]:
    /// `exp(softplus * A)`, by the same library.
    pub(crate) decay: Vec<f32>,
    pub(crate) b: Vec<f32>,
    pub(crate) c: Vec<f32>,
    /// `[ROWS][HEADS][head_dim]` outputs, then the states left.
    pub(crate) out: Vec<u32>,
}

#[allow(dead_code)] // as above
impl ScanCase {
    pub(crate) const HEADS: usize = 2;
    pub(crate) const ROWS: usize = 3;
}

impl std::fmt::Display for ScanCase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let decay = if self.per_state { "state" } else { "head" };
        write!(f, "ssm_scan n={} decay={decay}", self.d_state)
    }
}

/// `ggml_ssm_scan`'s cases of one file.
#[allow(dead_code)] // as above
pub(crate) fn ssm_scan_cases(text: &str) -> Vec<ScanCase> {
    let mut cases = Vec::new();
    for group in text.split("\nssm_scan n=").skip(1) {
        let mut lines = group.lines();
        let (n, decay) = lines.next().unwrap().split_once(" decay=").unwrap();
        let (n, per_state): (usize, bool) = (n.parse().unwrap(), decay == "state");
        let (heads, rows) = (ScanCase::HEADS, ScanCase::ROWS);
        let head_dim = if per_state { 1 } else { 2 };
        let mut st = 4242 + n as u32 + 1000 * u32::from(per_state);
        let mut draws = |len: usize| -> Vec<f32> {
            let next = |_| {
                st = st.wrapping_mul(1664525).wrapping_add(1013904223);
                unit(st >> 8)
            };
            (0..len).map(next).collect()
        };
        let state = draws(n * head_dim * heads);
        let x = draws(head_dim * heads * rows);
        // `dt` and `A`, drawn here and read below as the softplus and
        // the decays the harness took from them.
        let per_head = if per_state { n } else { 1 };
        draws(heads * rows + heads * per_head);
        let (b, c) = (draws(n * rows), draws(n * rows));
        let hex = |v: &str| u32::from_str_radix(v.trim_start_matches("0x"), 16).unwrap();
        let bits = lines.take_while(|l| l.starts_with("0x"));
        let mut bits = bits.flat_map(|l| l.split(' ')).map(hex);
        let mut floats = |len| bits.by_ref().take(len).map(f32::from_bits).collect();
        let softplus: Vec<f32> = floats(rows * heads);
        let decay: Vec<f32> = floats(rows * heads * per_head);
        let out: Vec<u32> = bits.collect();
        assert_eq!(out.len(), x.len() + state.len(), "ssm_scan n={n}");
        cases.push(ScanCase {
            d_state: n,
            head_dim,
            per_state,
            state,
            x,
            softplus,
            decay,
            b,
            c,
            out,
        });
    }
    cases
}

/// The harness's inputs for one weight shape, and the parsed header.
fn draw(header: &str) -> Case {
    let words: Vec<&str> = header.split(' ').collect();
    let [name, rows, cols, n, op] = words[..] else {
        panic!("bad case header: {header}")
    };
    let num = |s: &str| -> usize { s.split_once('=').unwrap().1.parse().unwrap() };
    let (rows, cols, n) = (num(rows), num(cols), num(n));
    let &(kind, id, bytes, elems, scales) = KINDS
        .iter()
        .find(|k| k.0 == name)
        .unwrap_or_else(|| panic!("unknown kind in {header}"));
    let mut st = 12345 + 7 * id + 1000 * rows as u32 + cols as u32;
    let mut next = || {
        st = st.wrapping_mul(1664525).wrapping_add(1013904223);
        st >> 8
    };
    let mut weight = Vec::new();
    for _ in 0..rows * cols / elems {
        if kind == "f32" {
            weight.extend_from_slice(&unit(next()).to_le_bytes());
            continue;
        }
        let mut block: Vec<u8> = (0..bytes).map(|_| next() as u8).collect();
        for (f, &o) in scales.iter().enumerate() {
            let mut h = (0x1c00 + next() % 0x0800) as u16;
            if f == 1 && next() & 1 == 1 {
                h |= 0x8000;
            }
            block[o..o + 2].copy_from_slice(&h.to_le_bytes());
        }
        if kind == "nvfp4" {
            block[..4].fill_with(|| 0x20 + (next() % 0x20) as u8);
        }
        weight.extend_from_slice(&block);
    }
    let mut x: Vec<f32> = (0..MAX_N * cols).map(|_| unit(next())).collect();
    x.truncate(n * cols);
    Case {
        kind,
        rows,
        cols,
        n,
        scale: if kind == "nvfp4" { 0.7 } else { 1.0 },
        routed: op == "mul_mat_id",
        weight,
        x,
        out: Vec::new(),
    }
}

/// Every case of one file.
pub(crate) fn cases(text: &str) -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    // The one-row ops come last ([`row_cases`]).
    for line in text.lines().take_while(|l| !l.starts_with("soft_max")) {
        if line.starts_with("0x") {
            let hex = |v: &str| u32::from_str_radix(v.trim_start_matches("0x"), 16).unwrap();
            let case = cases.last_mut().expect("a header before its values");
            case.out.extend(line.split(' ').map(hex));
        } else {
            cases.push(draw(line));
        }
    }
    assert!(!cases.is_empty(), "an empty vector file pins nothing");
    for c in &cases {
        assert_eq!(c.out.len(), c.rows * c.n, "{c}");
    }
    cases
}
