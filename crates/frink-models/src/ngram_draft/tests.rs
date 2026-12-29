use super::hashed::{HashedDrafter, HashedTable};
use super::*;
use serde_json::Value;

const CASES: &str = include_str!("../../tests/llama_ngram_drafts/cases.json");
const GOLDEN: &str = include_str!("../../tests/llama_ngram_drafts/golden.json");

fn tokens(list: &Value) -> Vec<usize> {
    let ids = list.as_array().unwrap().iter();
    ids.map(|id| id.as_u64().unwrap() as usize).collect()
}

fn size(sizes: &Value, name: &str, default: usize) -> usize {
    sizes[name].as_u64().map_or(default, |n| n as usize)
}

fn spec(case: &Value) -> NgramSpec {
    let map = |name: &str| {
        let d = MapSizes::default();
        MapSizes {
            n: size(&case[name], "n", d.n),
            m: size(&case[name], "m", d.m),
            min_hits: size(&case[name], "min_hits", d.min_hits.into()) as u16,
        }
    };
    let d = ModSizes::default();
    let kinds = case["types"].as_array().unwrap().iter();
    NgramSpec::new(NgramParams {
        kinds: kinds
            .map(|k| k.as_str().unwrap().parse().unwrap())
            .collect(),
        simple: map("simple"),
        map_k: map("map_k"),
        map_k4v: map("map_k4v"),
        modulo: ModSizes {
            n_match: size(&case["mod"], "n_match", d.n_match),
            n_min: size(&case["mod"], "n_min", d.n_min),
            n_max: size(&case["mod"], "n_max", d.n_max),
        },
    })
    .unwrap()
}

/// The drafts of a turn, one a round, as `tools/oracle/ngram_drafts.cpp`
/// asks for them.
fn rounds(spec: &NgramSpec, prompt: &[usize], answer: &[usize]) -> Vec<Vec<usize>> {
    let mut drafter = spec.begin(prompt);
    let sequence = [prompt, answer].concat();
    let mut out = Vec::new();
    let mut at = 0;
    while at < answer.len() {
        let draft = drafter.propose_tokens(&sequence[..=prompt.len() + at], answer.len() - at - 1);
        let agreed = draft
            .iter()
            .zip(&answer[at + 1..])
            .take_while(|(d, a)| d == a)
            .count();
        if !draft.is_empty() {
            drafter.accepted(agreed);
        }
        out.push(draft);
        at += 1 + agreed;
    }
    out
}

/// Every kind proposes what llama.cpp proposes, in every round.
#[test]
fn the_drafts_are_llama_cpps() {
    let (cases, golden): (Value, Value) = (
        serde_json::from_str(CASES).unwrap(),
        serde_json::from_str(GOLDEN).unwrap(),
    );
    let (cases, golden) = (&cases["cases"], &golden["cases"]);
    assert_eq!(
        cases.as_array().unwrap().len(),
        golden.as_array().unwrap().len()
    );
    let mut wrong = Vec::new();
    for (case, golden) in cases
        .as_array()
        .unwrap()
        .iter()
        .zip(golden.as_array().unwrap())
    {
        assert_eq!(case["name"], golden["name"]);
        let spec = spec(case);
        for (t, turn) in case["turns"].as_array().unwrap().iter().enumerate() {
            let theirs = golden["drafts"][t].as_array().unwrap().iter().map(tokens);
            let theirs: Vec<_> = theirs.collect();
            let ours = rounds(&spec, &tokens(&turn["prompt"]), &tokens(&turn["answer"]));
            if let Some(r) =
                (0..ours.len().max(theirs.len())).find(|&r| ours.get(r) != theirs.get(r))
            {
                wrong.push(format!(
                    "{} turn {t} round {r}: {:?}, llama.cpp {:?}",
                    case["name"],
                    ours.get(r),
                    theirs.get(r)
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A prompt that leaves the table more than a quarter full empties it. The
/// real table takes a million tokens to get there, so this one is small.
#[test]
fn a_table_over_a_quarter_full_starts_over() {
    let begin = |len: usize| {
        let mut table = HashedTable::with_entries(2, 4096);
        HashedDrafter::begin(ModSizes::default(), &mut table, &Vec::from_iter(0..len));
        table.used()
    };
    let used = begin(900);
    assert!((700..=898).contains(&used), "{used}");
    assert_eq!(begin(2500), 0);
}

/// The first continuation seen wins where two are as frequent.
#[test]
fn equal_counts_take_the_first_seen() {
    let spec = NgramSpec::new(NgramParams {
        kinds: vec![NgramKind::Cache],
        ..NgramParams::default()
    })
    .unwrap();
    let history = [1, 2, 3, 4, 50, 1, 2, 3, 4, 60, 1, 2, 3, 4];
    assert_eq!(spec.begin(&[]).propose_tokens(&history, 1), [50]);
}

/// Short histories, and a budget of nothing, draft nothing.
#[test]
fn nothing_to_go_by_is_no_draft() {
    for kind in NgramKind::ALL {
        let spec = NgramSpec::new(NgramParams {
            kinds: vec![kind],
            ..NgramParams::default()
        })
        .unwrap();
        for len in 0..4 {
            let history = Vec::from_iter(0..len);
            assert!(spec.begin(&history).propose_tokens(&history, 9).is_empty());
        }
        assert!(spec
            .begin(&[1; 200])
            .propose_tokens(&[1; 200], 0)
            .is_empty());
    }
    assert!(NgramSpec::new(NgramParams::default()).is_none());
}
