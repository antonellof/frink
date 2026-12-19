//! The stacks one step of the machine reaches, and how much work a step
//! may be.
//!
//! A grammar can be open to several readings of the same text, and each is
//! a stack. `root ::= "(" root "b" | "(" root "c" | "a"` has twice as many
//! after every `(`, and no two are equal, so removing duplicates does not
//! help. llama.cpp has no limit; here a step that takes too much is an
//! error, which ends that one request.

use std::collections::HashSet;

use super::element::GrammarStack;
use super::error::GrammarError;

/// What one token may spend: to be accepted, all its characters together,
/// or to be chosen, over the whole vocabulary. A stack costs its length and
/// [`STACK`] for being one, and a candidate one for each character.
#[derive(Debug)]
pub(crate) struct Budget {
    left: usize,
}

/// Some 0.2 to 0.4 s of work, and every row of the batch waits for it. The
/// dearest honest grammar measured is an `enum` of 200,000 words that begin
/// alike. Over a vocabulary of 262,144 its mask spends 8.5 million, and a
/// token 1.8 million for each character. An object of 19,000 optional
/// properties spends 2.6 and 2.1 million.
const LIMIT: usize = 16 << 20;

const STACK: usize = 8;

/// What text that is no token may spend for each character, beyond
/// [`LIMIT`]. A client can send it at any length. The grammars of
/// llama.cpp's tests and of ours spend 35 in the median and 708 at most.
const CHARACTER: usize = 1 << 10;

impl Budget {
    pub(crate) fn new() -> Self {
        Budget { left: LIMIT }
    }

    pub(crate) fn text(characters: usize) -> Self {
        Budget {
            left: LIMIT.saturating_add(characters.saturating_mul(CHARACTER)),
        }
    }

    pub(crate) fn spend(&mut self, work: usize) -> Result<(), GrammarError> {
        match self.left.checked_sub(work) {
            Some(left) => {
                self.left = left;
                Ok(())
            }
            None => Err(GrammarError::TooManyStacks { limit: LIMIT }),
        }
    }
}

/// The stacks reached so far in one step, each once and in the order
/// llama.cpp finds them.
///
/// llama.cpp remembers what it has expanded for one stack of the step at a
/// time. This does for the whole step: stacks that differ only in where
/// they stand in nested optional groups reach the same ones after that.
pub(crate) struct Step<'b> {
    seen: HashSet<GrammarStack>,
    todo: Vec<GrammarStack>,
    reached: Vec<GrammarStack>,
    budget: &'b mut Budget,
}

impl<'b> Step<'b> {
    pub(crate) fn new(budget: &'b mut Budget) -> Self {
        Step {
            seen: HashSet::new(),
            todo: Vec::new(),
            reached: Vec::new(),
            budget,
        }
    }

    /// Work beside the stacks.
    pub(crate) fn spend(&mut self, work: usize) -> Result<(), GrammarError> {
        self.budget.spend(work)
    }

    /// A stack to expand.
    pub(crate) fn push(&mut self, stack: GrammarStack) -> Result<(), GrammarError> {
        self.budget.spend(stack.len() + STACK)?;
        self.todo.push(stack);
        Ok(())
    }

    /// The next stack to expand that has not been.
    pub(crate) fn pop(&mut self) -> Option<GrammarStack> {
        while let Some(stack) = self.todo.pop() {
            if self.seen.insert(stack.clone()) {
                return Some(stack);
            }
        }
        None
    }

    /// A stack from [`Self::pop`] that rests on something to match, or is
    /// a finished parse.
    pub(crate) fn reach(&mut self, stack: GrammarStack) {
        self.reached.push(stack);
    }

    pub(crate) fn into_stacks(self) -> Vec<GrammarStack> {
        self.reached
    }
}
