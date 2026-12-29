//! Reading an mmproj's keys and tensors: the `clip.*` key getters
//! `load_hparams` uses, and [`Reader`], which takes the `v.*` / `mm.*`
//! tensors in the types the encoders run and remembers which, so a
//! tensor no graph reads is refused by name. Shared by every tower's
//! loader ([`super::config`], [`super::gemma3`]).

use half::f16;

use frink_gguf::{GgmlType, GgufFile, GgufValue, TensorSource};

use super::config::{
    invalid, refused, BlockFfn, FfnOp, MergerMlp, MmprojError, Qkv, VisionHparams, VisionLayer,
};
use super::ops::{Linear, Matrix, Norm};

pub(super) fn u32_key(file: &impl TensorSource, key: &str) -> Result<Option<usize>, MmprojError> {
    match file.metadata(key) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .map(|n| Some(n as usize))
            .ok_or_else(|| invalid(format!("{key} is not an integer"))),
    }
}

pub(super) fn required_u32(file: &impl TensorSource, key: &str) -> Result<usize, MmprojError> {
    u32_key(file, key)?.ok_or_else(|| invalid(format!("missing key {key}")))
}

pub(super) fn f32_array(file: &impl TensorSource, key: &str) -> Result<Vec<f32>, MmprojError> {
    match file.metadata(key) {
        None => Ok(Vec::new()),
        Some(GgufValue::Array(items)) => items
            .iter()
            .map(|v| {
                v.as_f32()
                    .ok_or_else(|| invalid(format!("{key} holds a non-float")))
            })
            .collect(),
        Some(_) => Err(invalid(format!("{key} is not an array"))),
    }
}

/// How a tower's graph reads its blocks, where the towers differ.
#[derive(Debug, Clone, Copy)]
pub(super) struct BlockShape {
    /// `attn_qkv` (Qwen3-VL) rather than `attn_q`, `attn_k`, `attn_v`.
    pub(super) fused_qkv: bool,
    /// Whether the graph adds the Q, K and V biases with no null check
    /// (the Qwen-VL graphs) or only when present (`build_vit`, LLaVA's).
    pub(super) qkv_bias_required: bool,
    /// Whether the projector is in the legacy `ffn_up` / `ffn_down`
    /// swap's list (`is_ffn_swapped`, `mtmd-model.cpp:1836-1853`).
    pub(super) legacy_ffn_swap: bool,
    /// Whether `attn_q_norm`, `attn_k_norm`, `ls1` and `ls2` are read
    /// where the file has them (InternVL). `build_vit` applies them for
    /// any projector; no other converter served here writes them, and a
    /// file that has one is refused as a tensor nothing reads.
    pub(super) qk_norm_and_layer_scale: bool,
}

/// Reads tensors and remembers which, so the ones nobody read can be
/// refused by name.
pub(super) struct Reader<'a> {
    file: &'a GgufFile,
    taken: std::collections::BTreeSet<String>,
}

/// A tensor as stored: its ggml shape (`ne`), type and bytes.
pub(super) type RawTensor<'a> = (Vec<usize>, GgmlType, &'a [u8]);

impl<'a> Reader<'a> {
    pub(super) fn new(file: &'a GgufFile) -> Self {
        Self {
            file,
            taken: Default::default(),
        }
    }

    pub(super) fn has(&self, name: &str) -> bool {
        self.file.find_tensor(name).is_some()
    }

    /// A tensor's ggml shape (`ne`) and raw bytes, if present.
    pub(super) fn raw(&mut self, name: &str) -> Result<Option<RawTensor<'a>>, MmprojError> {
        let Some(info) = self.file.find_tensor(name) else {
            return Ok(None);
        };
        self.taken.insert(name.to_string());
        let shape = info.shape.iter().map(|&d| d as usize).collect();
        Ok(Some((shape, info.dtype, self.file.tensor_bytes(name)?)))
    }

    pub(super) fn vector(
        &mut self,
        name: &str,
        len: usize,
    ) -> Result<Option<Vec<f32>>, MmprojError> {
        let Some((shape, dtype, raw)) = self.raw(name)? else {
            return Ok(None);
        };
        if shape.iter().product::<usize>() != len {
            return Err(invalid(format!(
                "{name} has shape {shape:?}, expected {len} elements"
            )));
        }
        match dtype {
            GgmlType::F32 => Ok(Some(
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect(),
            )),
            other => Err(refused(format!("mmproj vector {name} stored as {other:?}"))),
        }
    }

    pub(super) fn required_vector(
        &mut self,
        name: &str,
        len: usize,
    ) -> Result<Vec<f32>, MmprojError> {
        self.vector(name, len)?
            .ok_or_else(|| invalid(format!("missing tensor {name}")))
    }

    /// A `[rows, cols]` matrix (ggml `ne = [cols, rows, ...]`, the
    /// trailing dims folded into the rows' width when `cols` asks).
    pub(super) fn matrix(
        &mut self,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Option<Matrix>, MmprojError> {
        let Some((shape, dtype, raw)) = self.raw(name)? else {
            return Ok(None);
        };
        let n: usize = shape.iter().product();
        // One row may come without its dimension of 1.
        if n != rows * cols || (rows != 1 && shape.last() != Some(&rows)) {
            return Err(invalid(format!(
                "{name} has shape {shape:?}, expected {rows} rows of {cols}"
            )));
        }
        match dtype {
            GgmlType::F32 => Ok(Some(Matrix::F32 {
                rows,
                cols,
                data: raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect(),
            })),
            GgmlType::F16 => Ok(Some(Matrix::F16 {
                rows,
                cols,
                data: raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16::from_le_bytes(*c))
                    .collect(),
            })),
            // A bf16 is an f32's top sixteen bits: widened exactly.
            GgmlType::BF16 => Ok(Some(Matrix::Bf16 {
                rows,
                cols,
                data: raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
                    .collect(),
            })),
            GgmlType::Q8_0 => {
                let blocks = cols / frink_quant::Q8_0_BLOCK_ELEMS;
                if !cols.is_multiple_of(frink_quant::Q8_0_BLOCK_ELEMS)
                    || raw.len() != rows * blocks * frink_quant::Q8_0_BLOCK_BYTES
                {
                    return Err(invalid(format!(
                        "{name} is Q8_0 with rows of {cols}, not whole 32-value blocks"
                    )));
                }
                Ok(Some(Matrix::Q8_0 {
                    rows,
                    cols,
                    data: raw.to_vec(),
                }))
            }
            GgmlType::Q4_1 => {
                let blocks = cols / frink_quant::Q4_1_BLOCK_ELEMS;
                if !cols.is_multiple_of(frink_quant::Q4_1_BLOCK_ELEMS)
                    || raw.len() != rows * blocks * frink_quant::Q4_1_BLOCK_BYTES
                {
                    return Err(invalid(format!(
                        "{name} is Q4_1 with rows of {cols}, not whole 32-value blocks"
                    )));
                }
                Ok(Some(Matrix::Q4_1 {
                    rows,
                    cols,
                    data: raw.to_vec(),
                }))
            }
            other => Err(refused(format!("mmproj weight {name} stored as {other:?}"))),
        }
    }

    /// A patch kernel: `ggml_conv_2d`'s im2col is F16 for an F16 or F32
    /// kernel and F32 for a BF16 one, and nothing multiplies an F16
    /// im2col by a Q8_0 kernel. The converter writes F32 or F16 whatever
    /// the `--outtype` (`MmprojModel.tensor_force_quant`), so those two
    /// are what is built; a BF16 kernel is a graph not built, refused by
    /// name, and so is a Q8_0 one (only a patch of 32 even has whole
    /// Q8_0 rows; any other is an invalid file before this).
    pub(super) fn patch_kernel(
        &mut self,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Matrix, MmprojError> {
        let m = self.required_matrix(name, rows, cols)?;
        match m {
            Matrix::F32 { .. } | Matrix::F16 { .. } => Ok(m),
            Matrix::Bf16 { .. } | Matrix::Q8_0 { .. } | Matrix::Q4_1 { .. } => Err(refused(format!(
                "mmproj patch kernel {name} stored as {}",
                m.type_name()
            ))),
        }
    }

    pub(super) fn required_matrix(
        &mut self,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Matrix, MmprojError> {
        self.matrix(name, rows, cols)?
            .ok_or_else(|| invalid(format!("missing tensor {name}")))
    }

    pub(super) fn norm(&mut self, prefix: &str, n: usize) -> Result<Norm, MmprojError> {
        Ok(Norm {
            w: self.vector(&format!("{prefix}.weight"), n)?,
            b: self.vector(&format!("{prefix}.bias"), n)?,
        })
    }
}

impl Reader<'_> {
    /// A norm whose weight and bias the loader both requires.
    pub(super) fn required_norm(&mut self, prefix: &str, n: usize) -> Result<Norm, MmprojError> {
        Ok(Norm {
            w: Some(self.required_vector(&format!("{prefix}.weight"), n)?),
            b: Some(self.required_vector(&format!("{prefix}.bias"), n)?),
        })
    }

    /// A table the graph takes rows of with `ggml_get_rows`, which
    /// widens an F16 or BF16 one to f32 exactly: `rows` of `width`.
    pub(super) fn row_table(
        &mut self,
        name: &str,
        rows: usize,
        width: usize,
    ) -> Result<Vec<f32>, MmprojError> {
        match self.required_matrix(name, rows, width)? {
            Matrix::F32 { data, .. } | Matrix::Bf16 { data, .. } => Ok(data),
            Matrix::F16 { data, .. } => Ok(data.iter().map(|v| v.to_f32()).collect()),
            m @ (Matrix::Q8_0 { .. } | Matrix::Q4_1 { .. }) => Err(refused(format!(
                "mmproj table {name} stored as {}",
                m.type_name()
            ))),
        }
    }

    /// `name` with an optional bias of `rows`, required when `bias_required`
    /// (`ggml_add(build_mm(w, cur), b)` with no null check).
    pub(super) fn linear(
        &mut self,
        name: &str,
        rows: usize,
        cols: usize,
        bias_required: bool,
    ) -> Result<Linear, MmprojError> {
        let w = self.required_matrix(&format!("{name}.weight"), rows, cols)?;
        let bias = format!("{name}.bias");
        let b = if bias_required {
            Some(self.required_vector(&bias, rows)?)
        } else {
            self.vector(&bias, rows)?
        };
        Ok(Linear { w, b })
    }

    /// A tensor's `ne[dim]`, for a width the file decides.
    pub(super) fn dim(&self, name: &str, dim: usize) -> Result<usize, MmprojError> {
        self.file
            .find_tensor(name)
            .and_then(|t| t.shape.get(dim).copied())
            .map(|d| d as usize)
            .ok_or_else(|| invalid(format!("missing tensor {name}")))
    }

    /// A GELU merger MLP (`build_ffn(.., FFN_GELU)` with both biases)
    /// from `in_w` wide to whatever `fc2` writes.
    pub(super) fn merger(
        &mut self,
        fc1: &str,
        fc2: &str,
        in_w: usize,
    ) -> Result<MergerMlp, MmprojError> {
        let hidden = self.dim(&format!("{fc1}.weight"), 1)?;
        let out = self.dim(&format!("{fc2}.weight"), 1)?;
        Ok(MergerMlp {
            fc1: self.linear(fc1, hidden, in_w, true)?,
            fc2: self.linear(fc2, out, hidden, true)?,
        })
    }

    /// InternVL's norm over a whole row of Q or K. `build_vit` also takes
    /// one as long as a head, applied to each; no InternVL has that, and
    /// it is refused.
    fn qk_norm(&mut self, name: &str, hp: &VisionHparams) -> Result<Option<Norm>, MmprojError> {
        if hp.n_head > 1 && self.dim(name, 0).ok() == Some(hp.d_head) {
            return Err(refused(format!(
                "{} with a norm per attention head ({name})",
                hp.projector.name()
            )));
        }
        let w = self.vector(name, hp.n_head * hp.d_head)?;
        Ok(w.map(|w| Norm {
            w: Some(w),
            b: None,
        }))
    }

    /// Every ViT block the file declares (`v.blk.<il>.*`), as
    /// `load_tensors` reads them for any tower, with the graph's own
    /// requirements ([`BlockShape`], the FFN `hparams` admitted) made
    /// load-time errors.
    pub(super) fn vit_blocks(
        &mut self,
        hp: &VisionHparams,
        shape: BlockShape,
    ) -> Result<Vec<VisionLayer>, MmprojError> {
        let name = hp.projector.name();
        let (e, attn) = (hp.n_embd, hp.n_head * hp.d_head);
        let BlockShape {
            fused_qkv,
            qkv_bias_required: bias,
            legacy_ffn_swap,
            qk_norm_and_layer_scale: extras,
        } = shape;
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let b = format!("v.blk.{il}");
            let fused = format!("{b}.attn_qkv.weight");
            if !fused_qkv && self.has(&fused) {
                return Err(refused(format!(
                    "{name} with a fused QKV projection ({fused})"
                )));
            }
            let gate = format!("{b}.ffn_gate.weight");
            match (hp.ffn_op, self.has(&gate)) {
                (FfnOp::GeluQuick | FfnOp::Gelu | FfnOp::GeluErf, true) => {
                    return Err(refused(format!("{name} with a gated FFN ({gate})")));
                }
                (FfnOp::Silu, false) => {
                    return Err(refused(format!(
                        "{name} without {gate} (an ungated FFN_SILU)"
                    )));
                }
                (FfnOp::GeluQuick | FfnOp::Gelu | FfnOp::GeluErf, false) | (FfnOp::Silu, true) => {}
            }
            let ln1 = self.norm(&format!("{b}.ln1"), e)?;
            let qkv = if fused_qkv {
                Qkv::Fused(self.linear(&format!("{b}.attn_qkv"), 3 * attn, e, bias)?)
            } else {
                Qkv::Split {
                    q: self.linear(&format!("{b}.attn_q"), attn, e, bias)?,
                    k: self.linear(&format!("{b}.attn_k"), attn, e, bias)?,
                    v: self.linear(&format!("{b}.attn_v"), attn, e, bias)?,
                }
            };
            let (mut q_norm, mut k_norm, mut ls1, mut ls2) = (None, None, None, None);
            if extras {
                q_norm = self.qk_norm(&format!("{b}.attn_q_norm.weight"), hp)?;
                k_norm = self.qk_norm(&format!("{b}.attn_k_norm.weight"), hp)?;
                ls1 = self.vector(&format!("{b}.ls1.weight"), e)?;
                ls2 = self.vector(&format!("{b}.ls2.weight"), e)?;
            }
            let o = self.linear(&format!("{b}.attn_out"), e, attn, false)?;
            let ln2 = self.norm(&format!("{b}.ln2"), e)?;
            // Up and down (and their biases) trade places when
            // `ffn_down`'s `ne[0]` is `n_embd`.
            let swapped = legacy_ffn_swap
                && self.dim(&format!("{b}.ffn_down.weight"), 0).ok() == Some(e)
                && self.has(&format!("{b}.ffn_up.weight"));
            let (up_name, down_name) = if swapped {
                ("ffn_down", "ffn_up")
            } else {
                ("ffn_up", "ffn_down")
            };
            let up = self.linear(&format!("{b}.{up_name}"), hp.n_ff, e, false)?;
            let down = self.linear(&format!("{b}.{down_name}"), e, hp.n_ff, false)?;
            let ffn = match hp.ffn_op {
                FfnOp::GeluQuick => BlockFfn::GeluQuick,
                FfnOp::Gelu => BlockFfn::Gelu,
                FfnOp::GeluErf => BlockFfn::GeluErf,
                FfnOp::Silu => BlockFfn::SwiGlu {
                    gate: self.linear(&format!("{b}.ffn_gate"), hp.n_ff, e, false)?,
                },
            };
            layers.push(VisionLayer {
                ln1,
                qkv,
                q_norm,
                k_norm,
                o,
                ls1,
                ls2,
                ln2,
                up,
                ffn,
                down,
            });
        }
        Ok(layers)
    }

    /// Marks a tensor the pin's graph does not use as accounted for,
    /// present or not.
    pub(super) fn ignore(&mut self, name: &str) {
        self.taken.insert(name.to_string());
    }

    /// Every tensor nobody read is a weight this graph would not place:
    /// refused by name. Upstream ignores most of them; a weight we
    /// cannot place is a model we do not know.
    pub(super) fn refuse_unread(&self, name: &str) -> Result<(), MmprojError> {
        match self
            .file
            .tensors
            .iter()
            .map(|t| t.name.as_str())
            .find(|n| !self.taken.contains(*n))
        {
            Some(extra) => Err(refused(format!("{name} with tensor {extra}"))),
            None => Ok(()),
        }
    }
}
