//! The rule table of a running grammar, with where each alternate starts.

use std::ops::Deref;

use super::element::{GrammarRule, GreType, RulePos};

/// Compiled rules. Expanding a reference needs the starts of the rule's
/// alternates, for every stack that rests on it. llama.cpp walks the rule
/// to find them, and one literal can make a rule as long as the request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Rules {
    rules: Vec<GrammarRule>,
    /// The first element of every alternate, rule after rule.
    starts: Vec<u32>,
    /// Where each rule's starts begin, and the end of the last one's.
    first: Vec<usize>,
}

impl Rules {
    pub(crate) fn new(rules: Vec<GrammarRule>) -> Self {
        let mut starts = Vec::new();
        let mut first = vec![0];
        for rule in &rules {
            starts.push(0);
            for (i, element) in rule.iter().enumerate() {
                if element.gtype == GreType::Alt {
                    starts.push(i as u32 + 1);
                }
            }
            first.push(starts.len());
        }
        Rules {
            rules,
            starts,
            first,
        }
    }

    pub(crate) fn alternates(&self, rule: u32) -> impl Iterator<Item = RulePos> + '_ {
        let at = rule as usize;
        self.starts[self.first[at]..self.first[at + 1]]
            .iter()
            .map(move |&index| RulePos::new(rule, index))
    }
}

impl Deref for Rules {
    type Target = [GrammarRule];

    fn deref(&self) -> &[GrammarRule] {
        &self.rules
    }
}
