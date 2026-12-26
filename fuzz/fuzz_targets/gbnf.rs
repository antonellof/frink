//! `grammar` in a request.
#![no_main]
use frink_models::grammar::Grammar;

libfuzzer_sys::fuzz_target!(|src: &str| {
    let _ = Grammar::from_str_with_root(src, "root");
});
