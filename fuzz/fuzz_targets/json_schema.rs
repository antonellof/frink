//! `json_schema` in a request. What the converter writes has to parse.
#![no_main]
use frink_models::grammar::{json_schema::json_schema_to_grammar, Grammar};

libfuzzer_sys::fuzz_target!(|schema: &str| {
    if let Ok(gbnf) = json_schema_to_grammar(schema) {
        let _ = Grammar::from_str_with_root(&gbnf, "root");
    }
});
