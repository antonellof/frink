//! [`FileRangeSource`]: one file, one contiguous byte range per expert.

use std::collections::HashMap;
use std::io;

use super::{ExpertKey, ExpertSource, RangeFile};

/// A file-backed [`ExpertSource`]: each expert is one contiguous
/// `(offset, len)` byte range in a single [`RangeFile`].
pub struct FileRangeSource {
    file: RangeFile,
    ranges: HashMap<ExpertKey, (u64, usize)>,
}

impl FileRangeSource {
    pub fn new(file: RangeFile, ranges: HashMap<ExpertKey, (u64, usize)>) -> Self {
        FileRangeSource { file, ranges }
    }
}

impl ExpertSource for FileRangeSource {
    fn expert_len(&self, key: ExpertKey) -> Option<usize> {
        self.ranges.get(&key).map(|&(_, len)| len)
    }

    fn read_expert(&self, key: ExpertKey) -> io::Result<Vec<u8>> {
        let &(offset, len) = self
            .ranges
            .get(&key)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("{key:?}")))?;
        let mut buf = vec![0u8; len];
        self.file.read_exact_at(&mut buf, offset)?;
        Ok(buf)
    }
}
