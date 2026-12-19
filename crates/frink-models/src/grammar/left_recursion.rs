//! Rules that can reach themselves before they consume anything.

use super::element::{GrammarRule, GreType};
use super::error::GrammarError;

/// Refuse what llama.cpp refuses, and what would never come to rest.
///
/// llama.cpp's search takes a rule for empty only if one of its alternates
/// is written empty. Left recursion behind a rule that is empty through
/// another one passes it, and expanding the stacks then has no end, there
/// and here before. Such a grammar is refused too.
pub(super) fn refuse(
    rules: &[GrammarRule],
    name_of: &impl Fn(u32) -> Option<String>,
) -> Result<(), GrammarError> {
    match upstream(rules).or_else(|| growing(rules)) {
        None => Ok(()),
        Some(rule_id) => Err(GrammarError::LeftRecursion {
            rule_id,
            name: name_of(rule_id),
        }),
    }
}

/// `llama_grammar_detect_left_recursion`, run over every rule.
pub(super) fn upstream(rules: &[GrammarRule]) -> Option<u32> {
    let n = rules.len();
    let mut visited = vec![false; n];
    let mut in_progress = vec![false; n];
    let mut may_be_empty = vec![false; n];
    (0..n)
        .find(|&i| {
            !visited[i] && search(rules, i, &mut visited, &mut in_progress, &mut may_be_empty)
        })
        .map(|i| i as u32)
}

/// Whether a rule can reach itself before it consumes anything.
///
/// Upstream recurses into each leftmost rule, also into one it is done
/// with. This keeps its own stack, for a chain of rules as long as a client
/// makes it, and reads each rule once: `a ::= b | b`, `b ::= c | c` and so
/// on doubles the work at every rule otherwise. A finished rule cannot lead
/// back to an open one, which would have been finished with it.
fn search(
    rules: &[GrammarRule],
    rule_index: usize,
    visited: &mut [bool],
    in_progress: &mut [bool],
    may_be_empty: &mut [bool],
) -> bool {
    struct Open {
        rule: usize,
        next: usize,
        leftmost: bool,
    }
    let mut open: Vec<Open> = Vec::new();
    let mut enter = Some(rule_index);
    loop {
        if let Some(rule) = enter.take() {
            in_progress[rule] = true;
            may_be_empty[rule] = has_empty_alternate(&rules[rule]);
            open.push(Open {
                rule,
                next: 0,
                leftmost: true,
            });
        }
        let Some(at) = open.last_mut() else {
            return false;
        };
        let Some(e) = rules[at.rule].get(at.next) else {
            in_progress[at.rule] = false;
            visited[at.rule] = true;
            open.pop();
            continue;
        };
        if e.gtype == GreType::RuleRef && at.leftmost {
            // Into leftmost rules, and into the next one along for as long
            // as the one before may be empty.
            let target = e.value as usize;
            if target < rules.len() {
                if in_progress[target] {
                    return true;
                }
                if !visited[target] {
                    // Back to this element once the target is finished.
                    enter = Some(target);
                    continue;
                }
                at.leftmost = may_be_empty[target];
            }
        } else {
            // A new alternate starts fresh; anything else has consumed
            // input, so nothing after it is leftmost any more.
            at.leftmost = e.is_end_of_sequence();
        }
        at.next += 1;
    }
}

/// Whether the very first element of an alternate ends the sequence.
fn has_empty_alternate(rule: &GrammarRule) -> bool {
    let mut at_start = true;
    for e in rule {
        if e.is_end_of_sequence() && at_start {
            return true;
        }
        at_start = e.is_end_of_sequence();
    }
    false
}

/// A rule that comes back to itself and leaves something to do each time,
/// so that the stack grows without end.
///
/// A rule that comes back without a rest is not one: `(a?)*` repeats what
/// may be empty, and reaches the stack it started from.
pub(super) fn growing(rules: &[GrammarRule]) -> Option<u32> {
    let edges = leftmost(rules, &empty(rules));
    let group = groups(&edges);
    edges.iter().enumerate().find_map(|(from, to)| {
        to.iter()
            .any(|&(to, rest)| rest && group[from] == group[to])
            .then_some(from as u32)
    })
}

/// Which rules can be empty, also through other rules.
fn empty(rules: &[GrammarRule]) -> Vec<bool> {
    // The alternates made of nothing but rules, as their own rule and the
    // rules in them not yet known to be empty.
    let mut alternates: Vec<(usize, usize)> = Vec::new();
    let mut waiting: Vec<Vec<usize>> = vec![Vec::new(); rules.len()];
    let mut found: Vec<usize> = Vec::new();
    for (owner, rule) in rules.iter().enumerate() {
        for alternate in rule.split(|e| e.is_end_of_sequence()).take(ends(rule)) {
            if alternate.iter().any(|e| e.gtype != GreType::RuleRef) {
                continue;
            }
            if alternate.is_empty() {
                found.push(owner);
            }
            for e in alternate {
                waiting[e.value as usize].push(alternates.len());
            }
            alternates.push((owner, alternate.len()));
        }
    }
    let mut empty = vec![false; rules.len()];
    while let Some(rule) = found.pop() {
        if std::mem::replace(&mut empty[rule], true) {
            continue;
        }
        for &i in &waiting[rule] {
            alternates[i].1 -= 1;
            if alternates[i].1 == 0 {
                found.push(alternates[i].0);
            }
        }
    }
    empty
}

/// How many alternates a rule has. The last one ends in `End`, after which
/// `split` yields one more.
fn ends(rule: &GrammarRule) -> usize {
    rule.iter().filter(|e| e.is_end_of_sequence()).count()
}

/// The rules each rule can start with, and whether something is left to do
/// after them.
fn leftmost(rules: &[GrammarRule], empty: &[bool]) -> Vec<Vec<(usize, bool)>> {
    rules
        .iter()
        .map(|rule| {
            let mut to = Vec::new();
            let mut at_start = true;
            for pair in rule.windows(2) {
                let e = pair[0];
                if e.gtype == GreType::RuleRef && at_start {
                    let target = e.value as usize;
                    to.push((target, !pair[1].is_end_of_sequence()));
                    at_start = empty[target];
                } else {
                    at_start = e.is_end_of_sequence();
                }
            }
            to
        })
        .collect()
}

/// The strongly connected component of each rule: Tarjan's algorithm, with
/// a stack of its own.
fn groups(edges: &[Vec<(usize, bool)>]) -> Vec<usize> {
    const NONE: usize = usize::MAX;
    let n = edges.len();
    let (mut order, mut low, mut group) = (vec![NONE; n], vec![NONE; n], vec![NONE; n]);
    let mut pending: Vec<usize> = Vec::new();
    let mut next = 0;
    for root in 0..n {
        if order[root] != NONE {
            continue;
        }
        let mut open = vec![(root, 0)];
        while let Some((rule, edge)) = open.last_mut() {
            let rule = *rule;
            if *edge == 0 {
                order[rule] = next;
                low[rule] = next;
                next += 1;
                pending.push(rule);
            }
            let Some(&(to, _)) = edges[rule].get(*edge) else {
                open.pop();
                if let Some(&(parent, _)) = open.last() {
                    low[parent] = low[parent].min(low[rule]);
                }
                if low[rule] == order[rule] {
                    while let Some(member) = pending.pop() {
                        group[member] = rule;
                        if member == rule {
                            break;
                        }
                    }
                }
                continue;
            };
            *edge += 1;
            if order[to] == NONE {
                open.push((to, 0));
            } else if group[to] == NONE {
                low[rule] = low[rule].min(order[to]);
            }
        }
    }
    group
}

#[cfg(test)]
mod tests;
