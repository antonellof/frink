//! What a stored prefix is compared by: the prompt's tokens, and for an
//! image the file it came from rather than the rows it became, so a
//! prompt can be looked up before any image is encoded.
//!
//! As `server_tokens::get_common_prefix` compares
//! (`tools/server/server-common.cpp:846`): tokens one by one, an image
//! whole or not at all, by its id and its row count. The id is what
//! upstream hashes, SHA-256 of the file's bytes
//! (`mtmd_helper_bitmap_init_impl`). Upstream gives every tile of one
//! image the same id; here the tile's place is in the key too.

use crate::decoder::RowLayout;
use crate::mmproj::cursor::{CacheRows, Cursor};
use crate::mmproj::decode::grid_positions;

/// An image file: SHA-256 of its bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageId(pub [u8; 32]);

/// One image chunk of a prompt: a whole image, a tile of one or its
/// overview. The projector and its resize limits are not here: a process
/// loads one projector, and an entry is only ever offered to the weights
/// it was computed with ([`super::Scope`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageKey {
    pub id: ImageId,
    /// Its place among the image's parts.
    pub part: usize,
    pub nx: usize,
    pub ny: usize,
}

impl ImageKey {
    pub fn rows(&self) -> usize {
        self.nx * self.ny
    }
}

/// A stretch of a [`PromptKey`] of one kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Span {
    Text(Vec<usize>),
    Image(ImageKey),
}

impl Span {
    fn rows(&self) -> usize {
        match self {
            Span::Text(ids) => ids.len(),
            Span::Image(image) => image.rows(),
        }
    }
}

/// A sequence's cache rows, by what each was computed from.
///
/// Neighbouring text is one span, so two equal sequences have equal
/// spans however they were put together.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PromptKey(Vec<Span>);

impl From<Vec<usize>> for PromptKey {
    fn from(tokens: Vec<usize>) -> Self {
        let mut key = PromptKey::default();
        key.push_tokens(tokens);
        key
    }
}

impl From<&Vec<usize>> for PromptKey {
    fn from(tokens: &Vec<usize>) -> Self {
        tokens.clone().into()
    }
}

impl From<&[usize]> for PromptKey {
    fn from(tokens: &[usize]) -> Self {
        tokens.to_vec().into()
    }
}

impl PromptKey {
    pub fn push_tokens(&mut self, tokens: Vec<usize>) {
        if tokens.is_empty() {
            return;
        }
        match self.0.last_mut() {
            Some(Span::Text(ids)) => ids.extend(tokens),
            _ => self.0.push(Span::Text(tokens)),
        }
    }

    pub fn push_image(&mut self, image: ImageKey) {
        self.0.push(Span::Image(image));
    }

    pub fn spans(&self) -> &[Span] {
        &self.0
    }

    pub fn rows(&self) -> CacheRows {
        CacheRows(self.0.iter().map(Span::rows).sum())
    }

    /// The rows the two start with alike. Never a count that ends inside
    /// an image.
    pub fn common_rows(&self, other: &PromptKey) -> CacheRows {
        let mut common = 0;
        for (a, b) in self.0.iter().zip(&other.0) {
            match (a, b) {
                (Span::Text(a), Span::Text(b)) => {
                    let same = a.iter().zip(b).take_while(|(x, y)| x == y).count();
                    common += same;
                    if same < a.len() || same < b.len() {
                        break;
                    }
                }
                (Span::Image(a), Span::Image(b)) if a == b => common += a.rows(),
                _ => break,
            }
        }
        CacheRows(common)
    }

    /// The rows before the last one when that one is a token's, so it can
    /// be run again for its logits. `None` after an image, whose rows
    /// have none, and for an empty sequence.
    pub(super) fn rows_before_last_token(&self, rows: CacheRows) -> Option<CacheRows> {
        let mut start = 0;
        for span in &self.0 {
            let end = start + span.rows();
            if rows.0 > start && rows.0 <= end {
                return match span {
                    Span::Text(_) => Some(CacheRows(rows.0 - 1)),
                    Span::Image(_) => None,
                };
            }
            start = end;
        }
        None
    }

    /// Where a sequence stands once it holds the first `rows` of this: the
    /// position is worked out from what the rows are, because under
    /// M-RoPE an image's rows outnumber its positions.
    pub fn cursor_at(&self, rows: CacheRows, layout: RowLayout) -> Cursor {
        let mut at = Cursor::default();
        for span in &self.0 {
            let left = rows.0 - at.rows.0;
            match span {
                Span::Text(ids) => at.advance_tokens(ids.len().min(left)),
                Span::Image(image) if image.rows() <= left => {
                    at.rows.0 += image.rows();
                    at.next.0 += grid_positions(image.nx, image.ny, layout);
                }
                Span::Image(_) => break,
            }
            if at.rows == rows {
                break;
            }
        }
        assert_eq!(at.rows, rows, "a prefix that ends inside an image");
        at
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(id: u8, part: usize, nx: usize, ny: usize) -> ImageKey {
        ImageKey {
            id: ImageId([id; 32]),
            part,
            nx,
            ny,
        }
    }

    fn key(parts: &[Result<&[usize], ImageKey>]) -> PromptKey {
        let mut key = PromptKey::default();
        for part in parts {
            match part {
                Ok(ids) => key.push_tokens(ids.to_vec()),
                Err(image) => key.push_image(*image),
            }
        }
        key
    }

    /// An image matches whole or not at all, by file, tile and grid.
    ///
    /// Sabotage: compare only `nx * ny` in the image arm; each wrong
    /// image matches.
    #[test]
    fn an_image_is_shared_whole_or_not_at_all() {
        let a = image(1, 0, 4, 3);
        let stored = key(&[Ok(&[1, 2, 3]), Err(a), Ok(&[5, 6, 7])]);
        assert_eq!(stored.rows(), CacheRows(18));
        for (other, rows, what) in [
            (key(&[Ok(&[1, 2, 3]), Err(a), Ok(&[5, 6, 9])]), 17, "text C"),
            (key(&[Ok(&[1, 2, 3]), Err(a)]), 15, "ends at the image"),
            (key(&[Ok(&[1, 2, 4]), Err(a)]), 2, "parts before it"),
            (
                key(&[Ok(&[1, 2, 3]), Err(image(2, 0, 4, 3))]),
                3,
                "a file of the same size",
            ),
            (
                key(&[Ok(&[1, 2, 3]), Err(image(1, 1, 4, 3))]),
                3,
                "another tile of it",
            ),
            (
                key(&[Ok(&[1, 2, 3]), Err(image(1, 0, 3, 4))]),
                3,
                "another grid of as many rows",
            ),
            (key(&[Ok(&[1, 2, 3, 8])]), 3, "text where the image was"),
        ] {
            assert_eq!(stored.common_rows(&other), CacheRows(rows), "{what}");
            assert_eq!(other.common_rows(&stored), CacheRows(rows), "{what}");
        }
    }

    /// Text added in pieces is the text added at once.
    #[test]
    fn neighbouring_text_is_one_span() {
        let pieces = key(&[Ok(&[1]), Ok(&[]), Ok(&[2, 3])]);
        assert_eq!(pieces, PromptKey::from(vec![1, 2, 3]));
    }

    /// Text, A, text, B: the position after each is the token count plus
    /// each image's positions, which under M-RoPE are its longer side.
    ///
    /// Sabotage: add `image.rows()` to `next`; the M-RoPE ones go wrong.
    #[test]
    fn the_position_is_worked_out_from_what_the_rows_are() {
        use crate::mmproj::cursor::RopePos;
        let k = key(&[
            Ok(&[1, 2, 3]),
            Err(image(1, 0, 4, 3)),
            Ok(&[5, 6]),
            Err(image(2, 0, 3, 8)),
            Ok(&[7]),
        ]);
        for (rows, mrope) in [(0, 0), (2, 2), (3, 3), (15, 7), (17, 9), (41, 17), (42, 18)] {
            let at = k.cursor_at(CacheRows(rows), RowLayout::Mrope);
            assert_eq!((at.rows, at.next), (CacheRows(rows), RopePos(mrope)));
            let at = k.cursor_at(CacheRows(rows), RowLayout::Text);
            assert_eq!(at.next, RopePos(rows));
        }
    }
}
