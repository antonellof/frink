//! What an edge of the tree spells: the cache rows of a sequence, each
//! one a token's or an image's.
//!
//! An image's row is known by its image ([`ImageKey`]: the file, the
//! part, the grid) and its place in it, which no token id can stand for.
//! So the rows are two lists. The ids are the tokens, with a filler where
//! an image's rows are; the images say which rows those are, one entry
//! for a whole run. A text sequence has no second list, and is stored and
//! compared as the plain ids it is.

use frink_models::prefix_cache::{ImageKey, PromptKey, Span};

/// The id an image's rows are given in [`Rows::ids`]. Never compared
/// alone: [`match_len`] reads the images wherever there are any.
const FILLER: u32 = 0;

/// Neighbouring rows of one image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ImageRun {
    /// Where the run starts in the sequence.
    at: usize,
    /// Which row of the image that is. Not 0 where a page cut the image.
    first: usize,
    len: usize,
    image: ImageKey,
}

impl ImageRun {
    fn end(&self) -> usize {
        self.at + self.len
    }
}

/// An owned sequence of rows.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct Rows {
    ids: Vec<u32>,
    images: Vec<ImageRun>,
}

impl Rows {
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn push_tokens(&mut self, tokens: &[usize]) {
        self.ids.extend(tokens.iter().map(|&t| t as u32));
    }

    pub fn truncate(&mut self, len: usize) {
        if len < self.len() {
            *self = RowsRef::from(&*self).up_to(len).to_rows();
        }
    }

    fn push_image(&mut self, image: ImageKey) {
        let (at, len) = (self.ids.len(), image.rows());
        self.ids.resize(at + len, FILLER);
        self.images.push(ImageRun {
            at,
            first: 0,
            len,
            image,
        });
    }

    /// The most rows up to `len` that end a page and no image's middle:
    /// where a request may take over. An image is decoded whole, so one
    /// that is cut would have to be encoded and decoded again anyway.
    pub fn whole_pages(&self, len: usize, page_size: usize) -> usize {
        let mut len = super::align_down(len, page_size);
        for run in self.images.iter().rev() {
            if run.at < len && len < run.end() {
                len = super::align_down(run.at, page_size);
            }
        }
        len
    }
}

impl From<&[usize]> for Rows {
    fn from(tokens: &[usize]) -> Self {
        let mut rows = Rows::default();
        rows.push_tokens(tokens);
        rows
    }
}

impl From<&Vec<usize>> for Rows {
    fn from(tokens: &Vec<usize>) -> Self {
        tokens.as_slice().into()
    }
}

impl From<&PromptKey> for Rows {
    fn from(key: &PromptKey) -> Self {
        let mut rows = Rows::default();
        for span in key.spans() {
            match span {
                Span::Text(tokens) => rows.push_tokens(tokens),
                Span::Image(image) => rows.push_image(*image),
            }
        }
        rows
    }
}

/// A borrowed stretch of rows.
#[derive(Debug, Clone, Copy)]
pub struct RowsRef<'a> {
    ids: &'a [u32],
    /// Every run of the sequence the stretch is from, whose row `skip` is
    /// `ids[0]`.
    images: &'a [ImageRun],
    skip: usize,
}

impl<'a> RowsRef<'a> {
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// The first `n` rows.
    pub fn up_to(self, n: usize) -> Self {
        RowsRef {
            ids: &self.ids[..n],
            ..self
        }
    }

    /// The rows from `n` on.
    pub fn past(self, n: usize) -> Self {
        RowsRef {
            ids: &self.ids[n..],
            skip: self.skip + n,
            ..self
        }
    }

    /// The runs inside the stretch, counted from its first row.
    fn runs(self) -> impl Iterator<Item = ImageRun> + 'a {
        let (from, to) = (self.skip, self.skip + self.ids.len());
        self.images.iter().filter_map(move |run| {
            let (start, end) = (run.at.max(from), run.end().min(to));
            (start < end).then(|| ImageRun {
                at: start - from,
                first: run.first + (start - run.at),
                len: end - start,
                image: run.image,
            })
        })
    }

    pub fn to_rows(self) -> Rows {
        Rows {
            ids: self.ids.to_vec(),
            images: self.runs().collect(),
        }
    }
}

impl<'a> From<&'a Rows> for RowsRef<'a> {
    fn from(rows: &'a Rows) -> Self {
        RowsRef {
            ids: &rows.ids,
            images: &rows.images,
            skip: 0,
        }
    }
}

impl<'a> From<&'a [u32]> for RowsRef<'a> {
    fn from(ids: &'a [u32]) -> Self {
        RowsRef {
            ids,
            images: &[],
            skip: 0,
        }
    }
}

impl<'a> From<&'a Vec<u32>> for RowsRef<'a> {
    fn from(ids: &'a Vec<u32>) -> Self {
        ids.as_slice().into()
    }
}

/// The length of the longest common prefix of `a` and `b`.
///
/// Equal on the overlap means the shorter length: a query shorter than
/// the node's key matches all of itself, and the caller decides what
/// that means.
pub fn match_len<'a, 'b>(a: impl Into<RowsRef<'a>>, b: impl Into<RowsRef<'b>>) -> usize {
    let (a, b) = (a.into(), b.into());
    let same = a.ids.iter().zip(b.ids).take_while(|(x, y)| x == y).count();
    if a.images.is_empty() && b.images.is_empty() {
        return same;
    }
    let (mut xs, mut ys) = (a.runs(), b.runs());
    loop {
        let differ_at = match (xs.next(), ys.next()) {
            (None, None) => return same,
            (Some(run), None) | (None, Some(run)) => run.at,
            (Some(x), Some(y)) if (x.at, x.first, x.image) != (y.at, y.first, y.image) => {
                x.at.min(y.at)
            }
            (Some(x), Some(y)) if x.len != y.len => x.end().min(y.end()),
            _ => continue,
        };
        return same.min(differ_at);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::radix::RadixCache;
    use frink_models::prefix_cache::ImageId;

    impl PartialEq<Vec<u32>> for Rows {
        fn eq(&self, ids: &Vec<u32>) -> bool {
            self.images.is_empty() && self.ids == *ids
        }
    }

    impl<'a, const N: usize> From<&'a [u32; N]> for RowsRef<'a> {
        fn from(ids: &'a [u32; N]) -> Self {
            ids.as_slice().into()
        }
    }

    fn image(file: u8, part: usize, nx: usize, ny: usize) -> ImageKey {
        ImageKey {
            id: ImageId([file; 32]),
            part,
            nx,
            ny,
        }
    }

    /// Three tokens, an image, then `after`.
    fn around(image: ImageKey, after: &[usize]) -> Rows {
        let mut key = PromptKey::from(vec![1, 2, 3]);
        key.push_image(image);
        key.push_tokens(after.to_vec());
        Rows::from(&key)
    }

    /// Two sequences are alike as far as their tokens and their images
    /// are, whatever the ids say: every one here has the same ids up to
    /// the text after the image.
    ///
    /// Sabotage: return `same` at once in `match_len`; red.
    #[test]
    fn an_image_row_is_its_image_and_its_place_in_it() {
        let rows = around(image(1, 0, 4, 3), &[5, 6]);
        assert_eq!(rows.len(), 17);
        assert_eq!(match_len(&rows, &rows), 17);
        let text = {
            let mut ids = vec![1, 2, 3];
            ids.resize(15, FILLER);
            ids
        };
        let mut two_small = PromptKey::from(vec![1, 2, 3]);
        two_small.push_image(image(1, 0, 4, 1));
        two_small.push_image(image(1, 1, 4, 2));
        for (other, same, what) in [
            (around(image(1, 0, 4, 3), &[5, 7]), 16, "text after it"),
            (around(image(2, 0, 4, 3), &[5, 6]), 3, "another file"),
            (around(image(1, 1, 4, 3), &[5, 6]), 3, "another tile"),
            (around(image(1, 0, 3, 4), &[5, 6]), 3, "another grid"),
            (Rows::from(&two_small), 3, "tiles of as many rows"),
        ] {
            assert_eq!(match_len(&rows, &other), same, "{what}");
            assert_eq!(match_len(&other, &rows), same, "{what}");
        }
        assert_eq!(match_len(&rows, &text), 3, "tokens that are the filler");
        assert_eq!(match_len(&text, &rows), 3);
    }

    /// A stretch of rows is the same whether it was cut out or built so,
    /// and a cut inside an image remembers how far in it is.
    ///
    /// Sabotage: leave `first` at `run.first` in `runs`; red.
    #[test]
    fn a_cut_inside_an_image_keeps_its_place() {
        let rows = around(image(1, 0, 4, 3), &[5, 6]);
        let view = RowsRef::from(&rows);
        let (head, tail) = (view.up_to(8).to_rows(), view.past(8).to_rows());
        assert_eq!((head.len(), tail.len()), (8, 9));
        assert_eq!(match_len(&tail, view.past(8)), 9);
        assert_eq!(match_len(&tail, view.past(4)), 0, "other rows of it");
        assert_eq!(match_len(&head, view), 8);
        assert_eq!(view.past(15).to_rows(), vec![5, 6], "text alone is plain");
    }

    /// Through the tree, whose pages cut the image: the match ends at the
    /// page where the two sequences part, another image's rows are on no
    /// page of it, and the nodes a split leaves still spell them.
    ///
    /// Sabotage: give `page_key` the ids alone; red.
    #[test]
    fn the_tree_finds_an_image_by_what_it_is() {
        let mut cache = RadixCache::new(4);
        let stored = around(image(1, 0, 4, 3), &[5, 6, 7, 8, 9]);
        cache.insert_prefix(&stored, &(0..20).collect::<Vec<_>>());
        for (query, cached, what) in [
            (stored.clone(), 20, "itself"),
            (around(image(1, 0, 4, 3), &[5, 6]), 16, "another question"),
            (around(image(2, 0, 4, 3), &[5, 6]), 0, "another image"),
        ] {
            assert_eq!(cache.peek_cached_len(&query), cached, "{what}");
            let found = cache.match_prefix(&query);
            assert_eq!(found.cached_len, cached, "{what}");
            let want: Vec<u32> = (0..cached as u32).collect();
            assert_eq!(cache.matched_indices(found.node), want, "{what}");
            cache.check_integrity();
        }
        assert_eq!(cache.match_prefix(&stored).cached_len, 20, "after a split");
    }

    /// A request takes over at a page's end that cuts no image, however
    /// many images that steps back over.
    ///
    /// Sabotage: walk the images forward; the last case reads 10.
    #[test]
    fn a_request_never_takes_over_inside_an_image() {
        // Rows 3..15 and 17..29 are images.
        let mut key = PromptKey::from(vec![1, 2, 3]);
        key.push_image(image(1, 0, 4, 3));
        key.push_tokens(vec![4, 5]);
        key.push_image(image(2, 0, 4, 3));
        key.push_tokens(vec![6; 10]);
        let rows = Rows::from(&key);
        for (len, page, whole) in [
            (39, 4, 36),
            (28, 4, 16),
            (16, 4, 16),
            (12, 4, 0),
            (31, 8, 16),
            (39, 10, 30),
            (28, 10, 0),
        ] {
            assert_eq!(rows.whole_pages(len, page), whole, "{len} by {page}");
        }
    }

    /// Text is what the tree mostly holds, and it costs what it did: the
    /// ids, and one empty list that owns no memory.
    #[test]
    fn text_keeps_no_list_of_images() {
        let text: Vec<u32> = (0..4096).collect();
        let rows = RowsRef::from(&text).to_rows();
        assert_eq!((rows.ids.capacity(), rows.images.capacity()), (4096, 0));
    }
}
