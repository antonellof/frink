//! Where a sequence's rows are for the rotation, apart from which rows
//! they are.
//!
//! A token takes the next position. An image's rows share one (`t`), have
//! their place in its grid as `y` and `x`, and the text after it resumes
//! past the grid's longer side. So a row's number and its position part at
//! the first image. K, V, the blocks of the indexer, the delta nets and the
//! convolution go by rows; the rotations go by positions, and so does
//! the n-gram hash when it looks back ([`super::ple`]).

/// `[t, y, x, z]` of every row so far, and where the next token goes.
#[derive(Default)]
pub(super) struct Placed {
    rows: Vec<[usize; 4]>,
    next: usize,
}

impl Placed {
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// The position of the next token.
    pub fn next(&self) -> usize {
        self.next
    }

    /// `n` tokens.
    pub fn tokens(&mut self, n: usize) {
        self.rows
            .extend((self.next..self.next + n).map(|p| [p, p, p, 0]));
        self.next += n;
    }

    /// Rows of an image, which starts at the next position. That one does
    /// not move until the image is whole ([`Self::resume_at`]).
    pub fn image(&mut self, rows: &[[usize; 4]]) {
        self.rows.extend_from_slice(rows);
    }

    pub fn resume_at(&mut self, pos: usize) {
        self.next = pos;
    }

    /// Leaves the first `len` rows, the ones after them being tokens.
    pub fn cut(&mut self, len: usize) {
        if let Some(first) = self.rows.get(len) {
            self.next = first[0];
        }
        self.rows.truncate(len);
    }

    /// The rows from `start` on, as a batch rotates them. `block` is the
    /// indexer's block size, `None` where no layer has one.
    pub fn span(&self, start: usize, block: Option<usize>) -> Span {
        let finished = block.map_or(0..0, |b| start / b..self.len() / b);
        let first = |i: usize| {
            // The first member's, with its `t` for the fourth stream too,
            // where a row has 0 (`llama_memory_hybrid_idx_context::set_input_kpool`).
            let [t, y, x, _] = self.rows[i * block.unwrap_or(1)];
            [t, y, x, t]
        };
        Span {
            start,
            rows: self.rows[start..].to_vec(),
            blocks: finished.map(first).collect(),
        }
    }
}

/// A batch's rows.
pub struct Span {
    /// The number of its first row.
    pub start: usize,
    /// The position of each.
    pub rows: Vec<[usize; 4]>,
    /// What the key of each block it finishes is rotated to.
    pub blocks: Vec<[usize; 4]>,
}

impl Span {
    pub fn len(&self) -> usize {
        self.rows.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two tokens, a 3 by 2 image at 2, and a token that resumes at 5.
    /// Blocks of three rows: the second is cut out of the image, and the
    /// third holds the token.
    #[test]
    fn blocks_go_by_rows_and_are_rotated_to_a_position() {
        let mut p = Placed::default();
        p.tokens(2);
        p.image(&std::array::from_fn::<_, 6, _>(|i| {
            [2, 2 + i / 3, 2 + i % 3, 0]
        }));
        assert_eq!(p.next(), 2, "the image may go on");
        p.resume_at(5);
        p.tokens(1);
        assert_eq!((p.len(), p.next()), (9, 6));
        let span = p.span(1, Some(3));
        assert_eq!(span.rows[0], [1, 1, 1, 0]);
        assert_eq!((span.start, span.len()), (1, 8));
        assert_eq!(span.blocks, [[0, 0, 0, 0], [2, 2, 3, 2], [2, 3, 3, 2]]);
        assert!(p.span(1, None).blocks.is_empty());
        // Cut back to the image, the next token goes where one was.
        p.cut(8);
        assert_eq!((p.len(), p.next()), (8, 5));
        p.cut(8);
        assert_eq!(p.next(), 5);
    }
}
