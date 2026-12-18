use super::*;
use crate::models::ArchFacts;
use crate::test_source::StubSource;

const N_LAYERS: usize = 2;

fn apertus_without(drop: &str) -> StubSource {
    let mut names = vec!["token_embd.weight", "output.weight"];
    let layered = [
        "blk.0.attn_q_norm.weight",
        "blk.0.attn_k_norm.weight",
        "blk.1.attn_q_norm.weight",
        "blk.1.attn_k_norm.weight",
    ];
    names.extend(layered);
    names.retain(|n| *n != drop);
    StubSource::with_tensors(&names)
}

/// What the config loader refuses `file` for (`ArchFacts::refusal`).
fn refusal(file: &StubSource, arch: &str) -> Option<String> {
    ArchFacts::of(arch).refusal(file, arch, N_LAYERS)
}

/// A complete apertus file loads; the next three tests each drop one
/// REQUIRED tensor, which frink used to serve without.
#[test]
fn a_complete_apertus_file_passes() {
    assert_eq!(refusal(&apertus_without("none"), "apertus"), None);
}

/// `apertus.cpp:24`: frink tied the head to the embedding instead.
#[test]
fn apertus_without_output_weight_is_refused_by_name() {
    let why = refusal(&apertus_without("output.weight"), "apertus").expect("refused");
    assert!(
        why.starts_with("output.weight is absent; apertus.cpp:24"),
        "{why}"
    );
}

/// `apertus.cpp:49`, on a layer past the first too: frink skipped
/// the Q norm.
#[test]
fn apertus_without_attn_q_norm_is_refused_by_name() {
    let why = refusal(&apertus_without("blk.1.attn_q_norm.weight"), "apertus").expect("refused");
    assert!(
        why.starts_with("blk.1.attn_q_norm.weight is absent; apertus.cpp:49"),
        "{why}"
    );
}

/// `apertus.cpp:51`: frink skipped the K norm.
#[test]
fn apertus_without_attn_k_norm_is_refused_by_name() {
    let why = refusal(&apertus_without("blk.0.attn_k_norm.weight"), "apertus").expect("refused");
    assert!(
        why.starts_with("blk.0.attn_k_norm.weight is absent; apertus.cpp:51"),
        "{why}"
    );
}

/// `codeshell.cpp:25`: the head is REQUIRED, and an embedding alone
/// does not stand in for it. The reverse is the graph's own
/// fallback (`:15-20`) and loads, reading the embedding from the head.
#[test]
fn codeshell_without_output_weight_is_refused_and_without_token_embd_loads() {
    let no_head = StubSource::with_tensors(&["token_embd.weight"]);
    let why = refusal(&no_head, "codeshell").expect("refused");
    assert!(
        why.starts_with("output.weight is absent; codeshell.cpp:25"),
        "{why}"
    );
    let no_embd = StubSource::with_tensors(&["output.weight"]);
    assert_eq!(refusal(&no_embd, "codeshell"), None);
    let rule = output_head("codeshell");
    assert_eq!(rule.embedding_from_output(), Some("codeshell.cpp:15-20"));
    assert_eq!(rule.embedding_tensor(&no_embd), OUTPUT);
    let both = StubSource::with_tensors(&["token_embd.weight", "output.weight"]);
    assert_eq!(rule.embedding_tensor(&both), TOKEN_EMBD);
}

/// Every REQUIRED graph refuses a file without its head, by name and
/// with its own line: before #670 only `apertus` and `codeshell` did,
/// and the other graphs here were served with a head tied to the
/// embedding from files libllama refuses.
#[test]
fn every_required_head_refuses_a_file_without_it() {
    let no_head = StubSource::with_tensors(&["token_embd.weight"]);
    let with_head = StubSource::with_tensors(&["token_embd.weight", "output.weight"]);
    let mut seen = 0;
    for arch in crate::models::facts::tests::every_tabled_name() {
        let OutputHead::Required(line) = output_head(arch) else {
            continue;
        };
        seen += 1;
        let why = output_head(arch)
            .refusal(&no_head, arch)
            .unwrap_or_else(|| panic!("{arch}: served without its REQUIRED head"));
        assert!(
            why.starts_with(&format!(
                "output.weight is absent; {line} creates it REQUIRED"
            )),
            "{arch}: {why}"
        );
        assert_eq!(output_head(arch).refusal(&with_head, arch), None, "{arch}");
        assert_eq!(
            output_head(arch).head_tensor(&with_head, arch).ok(),
            Some(OUTPUT)
        );
    }
    assert!(seen >= 40, "the audit has 46 REQUIRED graphs, saw {seen}");
}

/// A graph that never creates `output.weight` reads its head from the
/// embedding, and refuses a file that carries one: frink used to
/// prefer it, a head llama.cpp never reads, from a file libllama
/// refuses for its tensor count.
#[test]
fn a_tied_only_graph_refuses_a_present_head_and_reads_the_embedding() {
    let no_head = StubSource::with_tensors(&["token_embd.weight"]);
    let decoy = StubSource::with_tensors(&["token_embd.weight", "output.weight"]);
    for (arch, line) in [
        ("gemma", "gemma.cpp:20"),
        ("gemma2", "gemma2.cpp:37"),
        ("openelm", "openelm.cpp:23"),
        ("bitnet", "bitnet.cpp:15,164"),
        ("plm", "plm.cpp:24-25"),
        ("gemma4-assistant", "gemma4-assistant.cpp:35"),
    ] {
        assert_eq!(output_head(arch), OutputHead::TiedOnly(line), "{arch}");
        assert_eq!(refusal(&no_head, arch), None, "{arch}");
        let rule = output_head(arch);
        assert_eq!(rule.head_tensor(&no_head, arch).ok(), Some(TOKEN_EMBD));
        let why = rule.refusal(&decoy, arch).expect("refused");
        assert!(
            why.starts_with("output.weight is present") && why.contains(line),
            "{arch}: {why}"
        );
        assert!(rule.head_tensor(&decoy, arch).is_err(), "{arch}");
    }
}

/// The default reads the file's head when it has one and the
/// embedding when it does not, as `llama.cpp:41-46` create it.
#[test]
fn a_tied_fallback_graph_prefers_the_head_and_falls_back_to_the_embedding() {
    let no_head = StubSource::with_tensors(&["token_embd.weight"]);
    let with_head = StubSource::with_tensors(&["token_embd.weight", "output.weight"]);
    for arch in [
        "llama",
        "qwen2",
        "starcoder2",
        "jais2",
        "deepseek2",
        "glm-dsa",
        "gemma4",
        // Tied only until `752103e9` made the head optional.
        "command-r",
        "cohere2",
    ] {
        let rule = output_head(arch);
        assert_eq!(rule, OutputHead::TiedFallback, "{arch}");
        assert_eq!(rule.refusal(&no_head, arch), None, "{arch}");
        assert_eq!(rule.head_tensor(&no_head, arch).ok(), Some(TOKEN_EMBD));
        assert_eq!(rule.head_tensor(&with_head, arch).ok(), Some(OUTPUT));
        assert_eq!(rule.embedding_from_output(), None, "{arch}");
    }
}

/// A legacy row for a registry architecture would never be read: the
/// registry's statement wins (`ArchFacts::of`).
#[test]
fn no_legacy_output_head_row_is_shadowed_by_the_registry() {
    for (arch, _) in OUTPUT_HEADS {
        assert!(
            crate::models::find(arch).is_none(),
            "{arch}: state it in models/<arch>.rs"
        );
    }
}

/// The audit table in `docs/MODELS.md` and the facts agree, both ways:
/// every catalog name has a row, and every row's head is the one the
/// loaders read, line for line. The table is the audit #670 asked
/// for; this keeps it from drifting from the code.
#[test]
fn the_models_md_audit_table_is_the_facts() {
    // Read at run time: an `include_str!` outside the crate would not
    // build from the published crate (`frink-cli/tests/packaged_includes.rs`).
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/MODELS.md");
    let doc = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
    let doc = doc.as_str();
    let start = doc
        .find("<!-- output-head-audit:start -->")
        .expect("audit table start marker");
    let end = doc
        .find("<!-- output-head-audit:end -->")
        .expect("audit table end marker");
    let mut rows: Vec<(&str, &str, &str)> = Vec::new();
    for line in doc[start..end].lines().filter(|l| l.starts_with("| `")) {
        let cells: Vec<&str> = line.split('|').map(str::trim).collect();
        let (names, head, upstream) = (cells[1], cells[2], cells[3]);
        for name in names.split('`').skip(1).step_by(2) {
            rows.push((name, head, upstream));
        }
    }
    for p in crate::capability::architecture_catalog() {
        assert!(
            rows.iter().any(|r| r.0 == p.gguf_name),
            "{}: no row in docs/MODELS.md's LM head audit",
            p.gguf_name
        );
    }
    let line_of = |upstream: &str| upstream.split('`').nth(1).unwrap_or_default().to_string();
    for (name, head, upstream) in rows {
        let got = output_head(name);
        match head {
            "REQUIRED" => assert!(
                matches!(got, OutputHead::Required(l) if l == line_of(upstream)),
                "{name}: {got:?}"
            ),
            "tied only" => assert!(
                matches!(got, OutputHead::TiedOnly(l) if l == line_of(upstream)),
                "{name}: {got:?}"
            ),
            "reverse tied" => assert!(
                matches!(got, OutputHead::ReverseTied { head, .. } if head == line_of(upstream)),
                "{name}: {got:?}"
            ),
            // The no-head, draft and no-graph rows are not served by a
            // loader that reads this fact, so it stays the default.
            "tied fallback" | "no head" | "draft head" | "no graph" => {
                assert_eq!(got, OutputHead::TiedFallback, "{name}")
            }
            other => panic!("{name}: unknown head kind {other:?}"),
        }
    }
}

/// `vocab_pad` as `apertus.cpp:22-31` reads the key: absent or zero is
/// the vocabulary, narrower pads, equal does not, wider is refused, and
/// a head whose rows are not `n_vocab_out` is refused for its shape. On
/// a graph that does not read the key (`llama`), it is dead.
#[test]
fn vocab_size_out_is_read_only_where_the_graph_reads_it() {
    use frink_gguf::GgufValue;
    let line = ArchFacts::of("apertus").tensors.vocab_size_out;
    assert!(line.is_some());
    assert_eq!(ArchFacts::of("llama").tensors.vocab_size_out, None);
    let file = |v: Option<u32>| {
        let f = StubSource::with_tensors(&["output.weight"]);
        match v {
            Some(v) => f.with_key("apertus.vocab_size_out", GgufValue::U32(v)),
            None => f,
        }
    };
    let pad = |v, rows| vocab_pad(&file(v), "apertus", line, 48, rows);
    assert_eq!(pad(None, 48).ok(), Some(None));
    assert_eq!(pad(Some(0), 48).ok(), Some(None));
    assert_eq!(pad(Some(48), 48).ok(), Some(None));
    let narrow = VocabPad {
        head_rows: 40,
        n_vocab: 48,
    };
    assert_eq!(pad(Some(40), 40).ok(), Some(Some(narrow)));
    let why = |r: Result<Option<VocabPad>, LoadError>| r.unwrap_err().to_string();
    assert!(why(pad(Some(56), 56)).contains("exceeds the tokenizer's 48 tokens"));
    assert!(why(pad(Some(40), 48)).contains("output.weight has 48 rows"));
    assert!(why(pad(None, 40)).contains("output.weight has 40 rows"));
    let dead = file(Some(40));
    assert_eq!(vocab_pad(&dead, "apertus", None, 48, 48).ok(), Some(None));
}

/// #729, shared with lfm3 (#712): `rope_freqs.weight` is REQUIRED only
/// when the file has a full-attention layer, and the refusal names the
/// tensor, the lines and that layer.
#[test]
fn rope_freqs_is_required_only_with_a_full_attention_layer() {
    let without = StubSource::with_tensors(&["token_embd.weight"]);
    let with = StubSource::with_tensors(&["token_embd.weight", ROPE_FREQS]);
    assert_eq!(
        missing_first_full_rope_freqs(&without, None, "x.cpp:1"),
        None
    );
    assert_eq!(
        missing_first_full_rope_freqs(&with, Some(3), "x.cpp:1"),
        None
    );
    let msg = missing_first_full_rope_freqs(&without, Some(3), "x.cpp:1").expect("refused");
    assert!(msg.starts_with("rope_freqs.weight is absent"), "{msg}");
    assert!(msg.contains("x.cpp:1"), "{msg}");
    assert!(msg.contains("layer 3"), "{msg}");
}
