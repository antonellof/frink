//! The sampling defaults a GGUF carries, read off a real file header.

use super::*;

/// `general.sampling.*` from a file as the converter writes it: only
/// the keys the file carries come back, so a file naming just `top_k`
/// leaves every other field to whoever sets it next.
#[test]
fn gguf_sampling_metadata_is_read_off_the_header() {
    use crate::sampling::GgufSamplingDefaults;
    let full = GgufSamplingDefaults::from_gguf(&open_metadata_gguf(
        "sampling_full",
        &[
            ("general.architecture", Kv::Str("llama")),
            ("general.sampling.temp", Kv::F32(1.0)),
            ("general.sampling.top_k", Kv::U32(20)),
            ("general.sampling.top_p", Kv::F32(0.95)),
            ("general.sampling.sequence", Kv::Str("top_k;temperature")),
        ],
    ))
    .expect("reads");
    assert_eq!(
        full,
        GgufSamplingDefaults {
            temp: Some(1.0),
            top_p: Some(0.95),
            top_k: Some(20),
            sequence: Some("top_k;temperature".to_string()),
            ..GgufSamplingDefaults::default()
        }
    );

    let none = GgufSamplingDefaults::from_gguf(&open_metadata_gguf(
        "sampling_absent",
        &[("general.architecture", Kv::Str("llama"))],
    ))
    .expect("reads");
    assert_eq!(none, GgufSamplingDefaults::default());
}
