//! Two runs of one prompt whose indexers kept other positions: whether that
//! is a tie nearer than a rounding, or a fault.

use frink_metal::Choice;

/// An entry a batch and layer with an indexer, as `frink_metal::traced`
/// gives them.
pub type Choices = Vec<Vec<Choice>>;

/// One rounding to half, relative. ggml-metal's indexer rounds the queries
/// and keys it multiplies to half, so two scores nearer than this have no
/// order that upstream keeps. The bound is upstream's and not what Frink was
/// seen to do: the tiles of the GEMM are in f32 in the tests that use it.
const HALF: f32 = 1.0 / 2048.0;

/// Whether a token kept the best of its scores, of equals the first.
fn kept_the_best(c: &Choice) -> bool {
    let mut best: Vec<u32> = (0..c.scores.len() as u32).collect();
    best.sort_by(|&a, &b| c.scores[b as usize].total_cmp(&c.scores[a as usize]));
    best.truncate(c.kept.len());
    best.sort();
    best == c.kept
}

/// The one choice from which the runs part, told in words, where all of this
/// holds; else what does not. `wide` ran the prompt in one batch.
///
/// - Every token of both runs kept the best of its own scores.
/// - Up to that choice, by layer and by token, both kept the same.
/// - There every score of the two runs is the same within [`HALF`]. A score
///   is a sum over heads whose weights have either sign, so one near 0 has
///   the error of terms far larger than itself: the size that counts is the
///   token's largest score.
/// - One position is swapped for one other, and in both runs their two
///   scores are within the same bound of each other.
pub fn near_tie(wide: &Choices, narrow: &Choices) -> Result<String, String> {
    let mut parted: Vec<(usize, &Choice, &Choice)> = Vec::new();
    for (il, tokens) in wide.iter().enumerate() {
        // The narrow run's batches follow each other, a layer each.
        let mut again = narrow.iter().skip(il).step_by(wide.len()).flatten();
        for w in tokens {
            let n = again.next().filter(|n| n.position == w.position);
            let n = n.ok_or(format!("no second choice at position {}", w.position))?;
            if !kept_the_best(w) || !kept_the_best(n) {
                return Err(format!("not the best of the scores: {w:?} {n:?}"));
            }
            if w.kept != n.kept {
                parted.push((il, w, n));
            }
        }
    }
    let Some(&(il, w, n)) = parted.first() else {
        return Err("the same choices everywhere".into());
    };
    let place = format!("indexer {il}, position {}", w.position);
    let later = |&(l, c, _): &(usize, &Choice, &Choice)| l > il && c.position >= w.position;
    if !parted[1..].iter().all(later) {
        return Err(format!("{place} is not the only choice that parts first"));
    }
    let bound = HALF * w.scores.iter().fold(0f32, |m, s| m.max(s.abs()));
    for (i, (a, b)) in w.scores.iter().zip(&n.scores).enumerate() {
        // A NaN is not within it either.
        if !matches!((a - b).abs().partial_cmp(&bound), Some(o) if o.is_le()) {
            return Err(format!("{place}: {i} scores {a} and {b}, bound {bound:e}"));
        }
    }
    let only = |a: &Choice, b: &Choice| -> Vec<u32> {
        let ids = a.kept.iter().filter(|i| !b.kept.contains(i));
        ids.copied().collect()
    };
    let (&[a], &[b]) = (&only(w, n)[..], &only(n, w)[..]) else {
        return Err(format!("{place}: more than one position is swapped"));
    };
    let of = |c: &Choice| [c.scores[a as usize], c.scores[b as usize]];
    let ([wa, wb], [na, nb]) = (of(w), of(n));
    let told = format!("{place}: {a} ({wa}, {na}) for {b} ({wb}, {nb}), bound {bound:e}");
    match (wa - wb).abs() <= bound && (na - nb).abs() <= bound {
        true => Ok(told),
        false => Err(format!("{told}: not a tie")),
    }
}
