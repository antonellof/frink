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

/// What a step may spend. A stack costs its length, and [`STACK`] for being
/// one.
#[derive(Debug)]
pub(crate) struct Budget {
    left: usize,
    limit: usize,
}

/// A character accepted, or the start of a grammar. It takes some 80 ms to
/// spend. An object of 19,000 optional properties and an `enum` of 200,000
/// words stay below.
const STEP: usize = 4 << 20;

/// A mask over the whole vocabulary, which looks several characters ahead.
const MASK: usize = 64 << 20;

const STACK: usize = 8;

impl Budget {
    pub(crate) fn step() -> Self {
        Self::of(STEP)
    }

    pub(crate) fn mask() -> Self {
        Self::of(MASK)
    }

    fn of(limit: usize) -> Self {
        Budget { left: limit, limit }
    }

    fn spend(&mut self, stack: &GrammarStack) -> Result<(), GrammarError> {
        match self.left.checked_sub(stack.len() + STACK) {
            Some(left) => {
                self.left = left;
                Ok(())
            }
            None => Err(GrammarError::TooManyStacks { limit: self.limit }),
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

    /// A stack to expand.
    pub(crate) fn push(&mut self, stack: GrammarStack) -> Result<(), GrammarError> {
        self.budget.spend(&stack)?;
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
