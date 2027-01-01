//! The hashed n-gram table of DeepSeek-V4.1 and Hy4 Flash (Engram) and of Qwen4 (PLE):
//! `per_layer_token_embd.weight`, of which a token reads a handful of
//! rows.
//!
//! The table of a real file is tens to hundreds of gigabytes, so it is
//! never loaded and never mapped into core: [`RowTable`] reads the rows
//! the hashes name, and nothing else, through the expert store's
//! [`RangeFile`].

use std::sync::atomic::{AtomicU64, Ordering};

use frink_core::expert_store::{expert_io_from_env, ExpertIo, RangeFile};
use frink_core::par;
use frink_gguf::{GgmlType, ShardedGguf};

use crate::loader::required::refuse;
use crate::loader::{dequant_bytes, note_streamed, LoadError};
use crate::models::deepseek4::DEEPSEEK41_ARCH;
use crate::models::hy_v4_flash::HY_V4_FLASH_ARCH;
use crate::models::qwen4exp::QWEN4EXP_ARCH;

/// The table's tensor.
pub const TABLE: &str = "per_layer_token_embd.weight";

/// Whether `arch` reads `tensor` from disk row by row, so that it is
/// never in memory and no budget should count it.
pub fn is_read_by_row(arch: &str, tensor: &str) -> bool {
    [DEEPSEEK41_ARCH, HY_V4_FLASH_ARCH, QWEN4EXP_ARCH].contains(&arch) && tensor == TABLE
}

/// The table on disk, read by the row.
pub struct RowTable {
    file: RangeFile,
    /// Where row 0 starts in `file`.
    start: u64,
    row_bytes: usize,
    dtype: GgmlType,
    pub width: usize,
    rows_read: AtomicU64,
}

impl RowTable {
    /// Finds [`TABLE`] in `file` without reading any of it.
    pub fn open(
        file: &ShardedGguf,
        arch: &str,
        width: usize,
        n_rows: usize,
    ) -> Result<Self, LoadError> {
        let no = |why: String| refuse(arch, why);
        let info = file.find_tensor(TABLE).ok_or_else(|| {
            no(format!(
                "`{TABLE}` is absent, and `ple.layers` names a layer that reads it"
            ))
        })?;
        let (dtype, shape) = (info.dtype, info.shape.clone());
        let (_, range) = file.tensor_mapped_range(TABLE)?;
        let stored = match shape[..] {
            [w, rows] if w == width as u64 => rows as usize,
            _ => {
                return Err(no(format!(
                    "`{TABLE}` is {shape:?}, not rows of \
                     `embedding_length_per_layer_input` = {width}"
                )))
            }
        };
        if stored < n_rows {
            return Err(no(format!(
                "`{TABLE}` has {stored} rows, too few for `ple.head_offsets` and \
                 `ple.head_vocab_sizes` ({n_rows})"
            )));
        }
        let (block_bytes, block) = dtype.block_layout();
        if block_bytes == 0 || !width.is_multiple_of(block) {
            return Err(no(format!(
                "`{TABLE}` is {dtype:?}, which has no rows of {width}"
            )));
        }
        let row_bytes = width / block * block_bytes;
        if stored.checked_mul(row_bytes) != Some(range.len()) {
            return Err(no(format!(
                "`{TABLE}`: {stored} rows of {row_bytes} bytes are not the {} in the file",
                range.len()
            )));
        }
        // A type this cannot widen is refused now, not at the first token.
        dequant_bytes(dtype, &vec![0; row_bytes], TABLE)?;
        let shard = file.tensor_shard_index(TABLE).expect("found above");
        let io: ExpertIo = expert_io_from_env().map_err(no)?;
        let path = &file.shard_paths()[shard];
        let opened = RangeFile::open(path, io)
            .map_err(|e| no(format!("opening {} for `{TABLE}`: {e}", path.display())))?;
        note_streamed(file, &[TABLE])?;
        file.note_consumed(TABLE);
        Ok(Self {
            file: opened,
            start: range.start as u64,
            row_bytes,
            dtype,
            width,
            rows_read: AtomicU64::new(0),
        })
    }

    /// Rows read from disk so far.
    pub fn rows_read(&self) -> u64 {
        self.rows_read.load(Ordering::Relaxed)
    }

    /// The rows `ids`, in their order. Each distinct one is one read.
    pub fn gather(&self, ids: &[u32]) -> Vec<f32> {
        let mut distinct = ids.to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        let mut rows = vec![0f32; distinct.len() * self.width];
        par::chunks_mut(&mut rows, self.width, 1, |i, out| {
            let mut raw = vec![0u8; self.row_bytes];
            let at = self.start + u64::from(distinct[i]) * self.row_bytes as u64;
            // As a failed expert read: a decode step has no way to answer
            // without the row, and a guess would be a wrong token.
            self.file
                .read_exact_at(&mut raw, at)
                .unwrap_or_else(|e| panic!("reading row {} of `{TABLE}`: {e}", distinct[i]));
            let row = dequant_bytes(self.dtype, &raw, TABLE);
            out.copy_from_slice(&row.expect("the type was widened at load"));
        });
        self.rows_read
            .fetch_add(distinct.len() as u64, Ordering::Relaxed);
        ids.iter()
            .flat_map(|id| {
                let i = distinct.binary_search(id).expect("gathered above");
                rows[i * self.width..(i + 1) * self.width].iter().copied()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only the n-gram table stays on disk, and only in the two graphs
    /// that hash into it: Gemma-4 has a tensor of the same name and holds
    /// it in memory.
    #[test]
    fn only_the_n_gram_table_is_read_by_row() {
        for arch in [DEEPSEEK41_ARCH, QWEN4EXP_ARCH] {
            assert!(is_read_by_row(arch, TABLE));
            assert!(!is_read_by_row(arch, "token_embd.weight"));
        }
        assert!(!is_read_by_row("gemma4", TABLE));
    }
}
