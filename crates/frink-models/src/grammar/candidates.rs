//! Which candidate tokens no viable parse stack accepts.
//!
//! The answer of `llama_grammar_reject_candidates`, found in another order
//! (see [`reject_over_stacks`]). This is the piece a
//! sampler hook sits on: it answers "of these tokens, which are
//! impossible?" without touching logits, a sampler, or a vocabulary.
//!
//! The algorithm is a shared-prefix walk, not a per-token replay. All
//! candidates are advanced one code point together, the stack set is
//! advanced once, and the survivors recurse. A token whose first character
//! is impossible costs one comparison; a token that fully matches costs
//! one pass per character. Replaying the whole machine per token would be
//! correct and roughly `vocab_size` times slower.
//!
//! Two things upstream does in `llama_grammar_apply_impl` are **not** here,
//! because they need a vocabulary rather than a grammar, and belong to the
//! sampler hook that does not exist yet:
//!
//! - an end-of-generation token is masked unless
//!   [`Grammar::allows_eog`](super::Grammar::allows_eog);
//! - a token whose piece is empty, or starts with a NUL byte, is masked
//!   unconditionally.
//!
//! Everything else about a candidate is decided here.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::element::{GrammarElement, GrammarRule, GrammarStack, GreType, RulePos};
use super::error::GrammarError;
use super::machine::{advance_stack, elem, match_char, match_partial_char, replace_top, Grammar};
use super::stacks::{Budget, Step};
use super::utf8::{decode_piece, PartialUtf8};

/// One token offered to the grammar.
///
/// `index` is the caller's own index -- a position in a logit array, say --
/// and is what [`reject_candidates`] hands back. The grammar never
/// interprets it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Candidate<'a> {
    pub index: usize,
    pub id: u32,
    /// The token's decoded piece, as bytes. Not `&str`: a BPE piece can
    /// hold a fragment of a multi-byte character and still be viable.
    pub piece: &'a [u8],
}

impl<'a> Candidate<'a> {
    pub fn new(index: usize, id: u32, piece: &'a [u8]) -> Self {
        Self { index, id, piece }
    }
}

/// A token piece decoded against the grammar's carried partial sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedPiece {
    /// Complete code points, always terminated by a `0`.
    pub code_points: Vec<u32>,
    /// Whatever incomplete sequence the piece ends with.
    pub partial_utf8: PartialUtf8,
}

/// Decode a piece the way the grammar would, continuing from the partial
/// UTF-8 sequence the grammar currently carries.
pub fn decode_for(grammar: &Grammar, piece: &[u8]) -> DecodedPiece {
    let (code_points, partial_utf8) = decode_piece(piece, grammar.partial_utf8());
    DecodedPiece {
        code_points,
        partial_utf8,
    }
}

/// The internal candidate: an index into the decoded arena plus a cursor
/// along it. `llama_grammar_candidate` keeps a raw `const uint32_t *` here
/// and walks it forwards on descent and backwards on return; `slot`/`off`
/// is the same cursor, and `off` can go back down the same way.
#[derive(Debug, Clone, Copy)]
struct Cand {
    index: usize,
    id: u32,
    slot: usize,
    off: usize,
    partial_utf8: PartialUtf8,
}

/// Return the `index` of every candidate that no viable stack accepts.
///
/// The result order follows the algorithm's traversal, not the input
/// order; callers mask by index, so it does not matter. If the grammar has
/// no viable stack left at all, every candidate is rejected.
pub fn reject_candidates(
    grammar: &Grammar,
    candidates: &[Candidate<'_>],
) -> Result<Vec<usize>, GrammarError> {
    if grammar.is_awaiting_trigger() {
        // A lazy grammar that has not fired constrains nothing, and its
        // stacks are still at the start of the parse -- so answering this
        // question from them would forbid the very prose the trigger
        // exists to allow. Upstream's `apply` returns before it ever asks;
        // a caller that gets here has skipped that check.
        return Err(GrammarError::AwaitingTrigger);
    }
    if candidates.is_empty() {
        return Ok(Vec::new());
    }
    if grammar.stacks().is_empty() {
        // A dead grammar accepts nothing. Upstream asserts this cannot
        // happen; it can only be reached by accepting a token the mask
        // should have removed, so say so rather than abort.
        return Ok(candidates.iter().map(|c| c.index).collect());
    }

    // Decode every piece once, against the grammar's carried partial.
    let mut arena: Vec<Vec<u32>> = Vec::with_capacity(candidates.len());
    let mut cands: Vec<Cand> = Vec::with_capacity(candidates.len());
    for c in candidates {
        let (code_points, partial_utf8) = decode_piece(c.piece, grammar.partial_utf8());
        arena.push(code_points);
        cands.push(Cand {
            index: c.index,
            id: c.id,
            slot: arena.len() - 1,
            off: 0,
            partial_utf8,
        });
    }

    let rejects = reject_over_stacks(
        grammar.rules(),
        grammar.stacks(),
        &arena,
        &cands,
        &mut Budget::new(),
    )?;
    Ok(rejects.into_iter().map(|c| c.index).collect())
}

/// Convenience for a single token: does any viable stack accept it?
pub fn accepts_token(grammar: &Grammar, id: u32, piece: &[u8]) -> Result<bool, GrammarError> {
    let c = [Candidate::new(0, id, piece)];
    Ok(reject_candidates(grammar, &c)?.is_empty())
}

/// `llama_grammar_reject_candidates`: which candidates every stack rejects.
///
/// llama.cpp shows each stack in turn what the ones before it rejected, so
/// with many stacks it reads most of the vocabulary once for each. Here a
/// candidate is read once at each character. Its next character decides
/// which stacks take it, so those advance together, and candidates whose
/// characters the same stacks take go on as one.
fn reject_over_stacks(
    rules: &[GrammarRule],
    stacks: &[GrammarStack],
    arena: &[Vec<u32>],
    candidates: &[Cand],
    budget: &mut Budget,
) -> Result<Vec<Cand>, GrammarError> {
    if stacks.is_empty() {
        return Err(GrammarError::Internal(
            "reject_over_stacks called with no stacks",
        ));
    }
    budget.spend(stacks.len() + candidates.len())?;
    let tops = Tops::of(rules, stacks)?;

    let mut rejects: Vec<Cand> = Vec::new();
    let mut by_char: HashMap<u32, Vec<Cand>> = HashMap::new();
    let mut by_partial: HashMap<(u32, i32), Vec<Cand>> = HashMap::new();
    for tok in candidates {
        let chr = arena[tok.slot][tok.off];
        if chr != 0 {
            // A stack resting on a token element goes by the id alone.
            if !tops.takes_token(tok.id) {
                by_char.entry(chr).or_default().push(*tok);
            }
        } else if tok.partial_utf8.n_remain != 0 {
            let partial = (tok.partial_utf8.value, tok.partial_utf8.n_remain);
            by_partial.entry(partial).or_default().push(*tok);
        }
        // Else it ends here, and any stack at all is a reading of it.
    }

    // The trailing partial sequence has to fit some character class. A
    // finished parse or a token element takes no part of a character.
    for group in by_partial.into_values() {
        let mut fits = false;
        for &(pos, _, _) in &tops.classes {
            budget.spend(1)?;
            if match_partial_char(rules, pos, group[0].partial_utf8)? {
                fits = true;
                break;
            }
        }
        if !fits {
            rejects.extend(group);
        }
    }

    let mut chars: Vec<u32> = by_char.keys().copied().collect();
    chars.sort_unstable();
    let mut by_classes: BTreeMap<Vec<usize>, Vec<Cand>> = BTreeMap::new();
    for (chr, taken_by) in chars.iter().zip(tops.taken_by(rules, &chars, budget)?) {
        let group = by_char.remove(chr).unwrap_or_default();
        if taken_by.is_empty() {
            rejects.extend(group);
        } else {
            by_classes.entry(taken_by).or_default().extend(group);
        }
    }

    for (classes, mut group) in by_classes {
        for tok in &mut group {
            tok.off += 1;
        }
        let mut step = Step::new(budget);
        for class in classes {
            let (_, after, stacks) = &tops.classes[class];
            for stack in stacks {
                // The rest of the stack differs, and so may the rule that
                // holds an equal class.
                let top = stack[stack.len() - 1];
                let next = RulePos::new(top.rule, top.index + after);
                advance_stack(rules, replace_top(rules, stack, next), &mut step)?;
            }
        }
        let next_stacks = step.into_stacks();
        for mut tok in reject_over_stacks(rules, &next_stacks, arena, &group, budget)? {
            tok.off -= 1;
            rejects.push(tok);
        }
    }
    Ok(rejects)
}

/// What a set of stacks rests on, equal character classes once.
struct Tops<'a> {
    /// Where a class stands, how many elements it has, and its stacks.
    classes: Vec<(RulePos, u32, Vec<&'a GrammarStack>)>,
    tokens: HashSet<u32>,
    not_tokens: HashSet<u32>,
}

impl<'a> Tops<'a> {
    fn of(rules: &'a [GrammarRule], stacks: &'a [GrammarStack]) -> Result<Self, GrammarError> {
        let mut tops = Tops {
            classes: Vec::new(),
            tokens: HashSet::new(),
            not_tokens: HashSet::new(),
        };
        let mut known: HashMap<&[GrammarElement], usize> = HashMap::new();
        for stack in stacks {
            // An empty stack is a finished parse, which takes no more.
            let Some(&pos) = stack.last() else {
                continue;
            };
            let top = elem(rules, pos);
            match top.gtype {
                GreType::Token => {
                    tops.tokens.insert(top.value);
                }
                GreType::TokenNot => {
                    tops.not_tokens.insert(top.value);
                }
                _ => {
                    let (_, after) = match_char(rules, pos, 0)?;
                    let class = &rules[pos.rule as usize][pos.index as usize..after.index as usize];
                    let at = *known.entry(class).or_insert_with(|| {
                        tops.classes
                            .push((pos, after.index - pos.index, Vec::new()));
                        tops.classes.len() - 1
                    });
                    tops.classes[at].2.push(stack);
                }
            }
        }
        Ok(tops)
    }

    fn takes_token(&self, id: u32) -> bool {
        self.tokens.contains(&id)
            || self.not_tokens.len() > 1
            || self.not_tokens.iter().any(|&not| not != id)
    }

    /// For each of `chars`, which are sorted, the classes that take it.
    fn taken_by(
        &self,
        rules: &[GrammarRule],
        chars: &[u32],
        budget: &mut Budget,
    ) -> Result<Vec<Vec<usize>>, GrammarError> {
        let mut taken_by = vec![Vec::new(); chars.len()];
        for (i, &(pos, len, _)) in self.classes.iter().enumerate() {
            // An exact character is looked up. A grammar may have thousands
            // of those, the starts of its words, and few of the others.
            let first = elem(rules, pos);
            let looked_at = if len == 1 && first.gtype == GreType::Char {
                match chars.binary_search(&first.value) {
                    Ok(at) => at..at + 1,
                    Err(_) => 0..0,
                }
            } else {
                0..chars.len()
            };
            budget.spend(1 + looked_at.len() * len as usize)?;
            for at in looked_at {
                if match_char(rules, pos, chars[at])?.0 {
                    taken_by[at].push(i);
                }
            }
        }
        Ok(taken_by)
    }
}

#[cfg(test)]
mod tests;
