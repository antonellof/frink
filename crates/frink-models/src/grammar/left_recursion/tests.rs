use super::super::element::{GrammarElement, GrammarStack, RulePos};
use super::super::machine::elem;
use super::*;
use std::collections::HashSet;

/// llama.cpp's `llama_grammar_detect_left_recursion` as it stands, which
/// recurses and searches a finished rule again.
fn upstream_search(
    rules: &[GrammarRule],
    index: usize,
    visited: &mut [bool],
    in_progress: &mut [bool],
    may_be_empty: &mut [bool],
) -> bool {
    if in_progress[index] {
        return true;
    }
    in_progress[index] = true;
    let mut at_rule_start = true;
    for e in &rules[index] {
        if e.is_end_of_sequence() {
            if at_rule_start {
                may_be_empty[index] = true;
                break;
            }
            at_rule_start = true;
        } else {
            at_rule_start = false;
        }
    }
    let mut leftmost = true;
    for e in &rules[index] {
        if e.gtype == GreType::RuleRef && leftmost {
            let target = e.value as usize;
            if upstream_search(rules, target, visited, in_progress, may_be_empty) {
                return true;
            }
            leftmost = may_be_empty[target];
        } else {
            leftmost = e.is_end_of_sequence();
        }
    }
    in_progress[index] = false;
    visited[index] = true;
    false
}

/// Whether expanding a rule never comes to rest, found by doing it. Without
/// a rest to come back to, each rule adds at most one element.
fn grows(rules: &[GrammarRule], rule: usize) -> bool {
    let mut todo: Vec<GrammarStack> = vec![vec![RulePos::new(rule as u32, u32::MAX)]];
    let mut seen = HashSet::new();
    while let Some(mut stack) = todo.pop() {
        if stack.len() > 2 * rules.len() + 2 {
            return true;
        }
        if !seen.insert(stack.clone()) {
            continue;
        }
        let Some(pos) = stack.pop() else { continue };
        let target = match pos.index {
            u32::MAX => pos.rule,
            _ if elem(rules, pos).gtype != GreType::RuleRef => continue,
            _ => {
                if !elem(rules, pos.next()).is_end_of_sequence() {
                    stack.push(pos.next());
                }
                elem(rules, pos).value
            }
        };
        for (i, _) in rules[target as usize].iter().enumerate() {
            let at = RulePos::new(target, i as u32);
            if i == 0 || elem(rules, RulePos::new(target, i as u32 - 1)).gtype == GreType::Alt {
                let mut next = stack.clone();
                if !elem(rules, at).is_end_of_sequence() {
                    next.push(at);
                }
                todo.push(next);
            }
        }
    }
    false
}

fn random_rules(below: &mut impl FnMut(u64) -> u64) -> Vec<GrammarRule> {
    let n = 1 + below(7);
    (0..n)
        .map(|_| {
            let mut rule = GrammarRule::new();
            for alternate in 0..1 + below(3) {
                if alternate > 0 {
                    rule.push(GrammarElement::new(GreType::Alt, 0));
                }
                for _ in 0..below(4) {
                    rule.push(match below(2) {
                        0 => GrammarElement::new(GreType::Char, 97),
                        _ => GrammarElement::new(GreType::RuleRef, below(n) as u32),
                    });
                }
            }
            rule.push(GrammarElement::new(GreType::End, 0));
            rule
        })
        .collect()
}

/// [`upstream`] finds what llama.cpp's search does, in the same rule, and
/// [`growing`] refuses exactly the rules that never come to rest.
///
/// Sabotage: let `at.leftmost` stay true, or turn false, after a finished
/// rule; count an edge without a rest in `growing`; stop `empty` at the
/// alternates that are written empty; red.
#[test]
fn what_is_refused_is_what_upstream_refuses_or_what_never_ends() {
    let mut state = 1u64;
    let mut below = |n: u64| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) % n
    };
    let (mut by_both, mut only_here, mut fine) = (0, 0, 0);
    for _ in 0..50_000 {
        let rules = random_rules(&mut below);
        let (mut visited, mut in_progress, mut may_be_empty) =
            (vec![false; 8], vec![false; 8], vec![false; 8]);
        let theirs = (0..rules.len()).find(|&i| {
            !visited[i]
                && upstream_search(&rules, i, &mut visited, &mut in_progress, &mut may_be_empty)
        });
        assert_eq!(upstream(&rules), theirs.map(|i| i as u32), "{rules:?}");
        let never_ends = (0..rules.len()).any(|i| grows(&rules, i));
        assert_eq!(growing(&rules).is_some(), never_ends, "{rules:?}");
        match (theirs, never_ends) {
            (Some(_), _) => by_both += 1,
            (None, true) => only_here += 1,
            (None, false) => fine += 1,
        }
    }
    assert!(
        by_both > 5_000 && only_here > 50 && fine > 5_000,
        "{by_both} refused by both, {only_here} only here, {fine} fine"
    );
}

/// Repeating what may be empty is no left recursion that grows, also two
/// rules down: it works, and it goes on working.
#[test]
fn a_repeated_group_that_may_be_empty_is_not_refused() {
    for (text, takes) in [
        (r#"root ::= (("a"?))* "b""#, "aab"),
        (r#"root ::= ((("a"?) ("b"*)))* "c""#, "abbac"),
        (
            r#"root ::= x "." x
x ::= y | x1
x1 ::= "a" x | y
y ::= "b"? "c"?"#,
            "abc.aab",
        ),
    ] {
        let mut g = super::super::Grammar::from_str_with_root(text, "root")
            .unwrap_or_else(|e| panic!("{text}: {e}"));
        g.accept_str(takes)
            .unwrap_or_else(|e| panic!("{text}: {e}"));
        assert!(g.allows_eog(), "{text}");
    }
}

#[test]
fn left_recursion_behind_an_indirectly_empty_rule_is_refused_by_name() {
    let text = "root ::= b root \"z\" | \"x\"\nb ::= c\nc ::= | \"y\"";
    let e = super::super::Grammar::from_str_with_root(text, "root").unwrap_err();
    assert!(e.to_string().contains("\"root\""), "{e}");
}
