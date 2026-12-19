use super::super::machine::match_token;
use super::*;

/// llama.cpp's walk as it stands, to compare with.
/// `llama_grammar_reject_candidates`: a candidate is rejected only if
/// *every* stack rejects it, so the reject set is intersected across
/// stacks by feeding each stack the previous stack's rejects.
fn upstream(
    rules: &Rules,
    stacks: &[GrammarStack],
    arena: &[Vec<u32>],
    candidates: &[Cand],
) -> Result<Vec<Cand>, GrammarError> {
    if stacks.is_empty() {
        return Err(GrammarError::Internal("upstream called with no stacks"));
    }
    if candidates.is_empty() {
        return Ok(Vec::new());
    }

    let mut rejects = upstream_for_stack(rules, &stacks[0], arena, candidates)?;
    for stack in &stacks[1..] {
        if rejects.is_empty() {
            break;
        }
        rejects = upstream_for_stack(rules, stack, arena, &rejects)?;
    }
    Ok(rejects)
}

/// `llama_grammar_reject_candidates_for_stack`.
fn upstream_for_stack(
    rules: &Rules,
    stack: &GrammarStack,
    arena: &[Vec<u32>],
    candidates: &[Cand],
) -> Result<Vec<Cand>, GrammarError> {
    let mut rejects: Vec<Cand> = Vec::with_capacity(candidates.len());

    let Some(&stack_pos) = stack.last() else {
        // The grammar is satisfied. Only a token that contributes nothing
        // more survives: no complete code points and no partial sequence.
        for tok in candidates {
            if arena[tok.slot][tok.off] != 0 || tok.partial_utf8.n_remain != 0 {
                rejects.push(*tok);
            }
        }
        return Ok(rejects);
    };

    let stack_elem = elem(rules, stack_pos);

    // A stack resting on a token element decides on the token id alone.
    if matches!(stack_elem.gtype, GreType::Token | GreType::TokenNot) {
        for tok in candidates {
            if arena[tok.slot][tok.off] == 0 {
                // The character rules consumed this token's code points;
                // reject only if it ended mid-codepoint.
                if tok.partial_utf8.n_remain != 0 {
                    rejects.push(*tok);
                }
            } else if !match_token(stack_elem, tok.id) {
                rejects.push(*tok);
            }
        }
        return Ok(rejects);
    }

    let mut next_candidates: Vec<Cand> = Vec::with_capacity(candidates.len());

    for tok in candidates {
        if arena[tok.slot][tok.off] == 0 {
            // Out of complete code points. Reject only if the trailing
            // partial sequence could not possibly satisfy this position.
            if tok.partial_utf8.n_remain != 0
                && !match_partial_char(rules, stack_pos, tok.partial_utf8)?
            {
                rejects.push(*tok);
            }
        } else if match_char(rules, stack_pos, arena[tok.slot][tok.off])?.0 {
            let mut advanced = *tok;
            advanced.off += 1;
            next_candidates.push(advanced);
        } else {
            rejects.push(*tok);
        }
    }

    if next_candidates.is_empty() {
        return Ok(rejects);
    }

    // Advance the stack past this character class once, for everyone.
    let (_, stack_pos_after) = match_char(rules, stack_pos, 0)?;
    let mut budget = Budget::new();
    let mut step = Step::new(&mut budget);
    advance_stack(rules, replace_top(rules, stack, stack_pos_after), &mut step)?;
    let next_stacks = step.into_stacks();

    let next_rejects = upstream(rules, &next_stacks, arena, &next_candidates)?;
    for tok in next_rejects {
        let mut back = tok;
        back.off -= 1;
        rejects.push(back);
    }

    Ok(rejects)
}

/// `None` if the mask is refused for its work.
fn both(g: &Grammar, pieces: &[Vec<u8>]) -> Option<(Vec<usize>, Vec<usize>)> {
    let offered: Vec<Candidate<'_>> = pieces
        .iter()
        .enumerate()
        .map(|(i, p)| Candidate::new(i, i as u32, p))
        .collect();
    let mut ours = match reject_candidates(g, &offered) {
        Err(GrammarError::TooManyStacks { .. }) => return None,
        ours => ours.unwrap(),
    };
    let mut arena = Vec::new();
    let mut cands = Vec::new();
    for c in &offered {
        let (code_points, partial_utf8) = decode_piece(c.piece, g.partial_utf8());
        arena.push(code_points);
        cands.push(Cand {
            index: c.index,
            id: c.id,
            slot: c.index,
            off: 0,
            partial_utf8,
        });
    }
    let theirs = upstream(g.rules(), g.stacks(), &arena, &cands).unwrap();
    let mut theirs: Vec<usize> = theirs.iter().map(|c| c.index).collect();
    ours.sort_unstable();
    theirs.sort_unstable();
    Some((ours, theirs))
}

/// The mask is llama.cpp's on random grammars, at each step of a text they
/// allow, over every short piece, halves of characters among them.
///
/// Sabotage: key a class by its first element; leave the partial sequences
/// out; let a token element take any id; advance only a class's first
/// stack; red.
#[test]
fn the_mask_is_what_llama_cpp_finds() {
    let letters: [&[u8]; 6] = [b"a", b"b", b"c", "\u{e9}".as_bytes(), b"\xc3", b"\xa9"];
    let mut pieces: Vec<Vec<u8>> = vec![Vec::new()];
    let mut from = 0;
    for _ in 0..3 {
        let to = pieces.len();
        for at in from..to {
            for letter in letters {
                pieces.push([&pieces[at], letter].concat());
            }
        }
        from = to;
    }
    pieces.remove(0);

    let mut state = 7u64;
    let mut below = |n: usize| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as usize % n
    };
    let (mut compared, mut mixed, mut halves, mut refused) = (0, 0, 0, 0);
    for _ in 0..3_000 {
        let atoms = [
            "\"a\"",
            "\"b\"",
            "\"ab\"",
            "[ab]",
            "[a-c]",
            "[^a]",
            "[^bc]",
            "[^a-bbc]",
            ".",
            "\"\u{e9}\"",
            "[\u{e8}-\u{ea}]",
            "[ac]",
            "<[7]>",
            "!<[7]>",
            "!<[9]>",
            "r0",
            "r1",
            "r2",
            "\"a\"?",
        ];
        let mut text = String::from("root ::= r0 r1 | r2\n");
        for rule in 0..3 {
            let alternates: Vec<String> = (0..1 + below(3))
                .map(|_| {
                    let items: Vec<&str> =
                        (0..below(4)).map(|_| atoms[below(atoms.len())]).collect();
                    items.join(" ")
                })
                .collect();
            text += &format!("r{rule} ::= {}\n", alternates.join(" | "));
        }
        let Ok(mut g) = Grammar::from_str_with_root(&text, "root") else {
            continue;
        };
        for _ in 0..5 {
            let Some((ours, theirs)) = both(&g, &pieces) else {
                refused += 1;
                break;
            };
            assert_eq!(ours, theirs, "{text}");
            compared += 1;
            mixed += usize::from(!ours.is_empty() && ours.len() < pieces.len());
            halves += usize::from(g.partial_utf8().n_remain != 0);
            let allowed: Vec<usize> = (0..pieces.len())
                .filter(|i| ours.binary_search(i).is_err())
                .collect();
            if allowed.is_empty() {
                break;
            }
            let next = allowed[below(allowed.len())];
            // llama.cpp's mask lets a token element match inside a token's
            // text, and its accept does not.
            if g.accept_token(next as u32, &pieces[next]).is_err() {
                break;
            }
        }
    }
    assert!(
        compared > 2_000 && mixed > 1_000 && halves > 100 && refused < 20,
        "{compared} masks, {mixed} of them mixed, {halves} in a character, {refused} refused"
    );
}
