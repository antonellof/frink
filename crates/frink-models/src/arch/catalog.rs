//! The architecture catalog (`crate::arch`), built at compile time: the
//! row of every name of every `crate::models` definition
//! ([`crate::models::ModelDef::profile`], in [`REGISTRY`] order), then
//! the triaged generic rows (`triage`), then the rows no definition holds
//! yet (`catalog_rows`).

use super::catalog_rows::ROWS;
use super::triage::{NEOX_ROPE_TRIAGED, NORM_ROPE_TRIAGED};
use super::ArchProfile;
use crate::models::REGISTRY;

/// Full inventory keyed by GGUF `general.architecture` string.
/// Kept in sync with `.scratch/llama.cpp/src/llama-arch.cpp` `LLM_ARCH_NAMES`.
pub fn architecture_catalog() -> &'static [ArchProfile] {
    &CATALOG
}

/// How many names the registry's definitions hold.
const fn registry_names() -> usize {
    let mut n = 0;
    let mut i = 0;
    while i < REGISTRY.len() {
        n += REGISTRY[i].names.len();
        i += 1;
    }
    n
}

const LEN: usize =
    registry_names() + NORM_ROPE_TRIAGED.len() + NEOX_ROPE_TRIAGED.len() + ROWS.len();

static CATALOG: [ArchProfile; LEN] = build();

/// Byte equality, which `==` on `&str` is not yet in a `const fn`.
const fn same(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// The catalog. Fails the BUILD, not a test, when a definition's
/// profile is not its first name's or a name has two rows: either would
/// make `resolve_profile` answer from whichever row came first.
const fn build() -> [ArchProfile; LEN] {
    let mut out = [ROWS[0]; LEN];
    let mut k = 0;
    let mut i = 0;
    while i < REGISTRY.len() {
        let def = &REGISTRY[i];
        assert!(
            same(def.profile.gguf_name, def.names[0]),
            "a ModelDef's profile must be named for its first name"
        );
        let mut j = 0;
        while j < def.names.len() {
            out[k] = def.profile.named(def.names[j]);
            k += 1;
            j += 1;
        }
        i += 1;
    }
    i = 0;
    while i < NORM_ROPE_TRIAGED.len() {
        let (name, class, blocker) = NORM_ROPE_TRIAGED[i];
        out[k] = ArchProfile::gqa_norm(name).triaged(class, blocker);
        k += 1;
        i += 1;
    }
    i = 0;
    while i < NEOX_ROPE_TRIAGED.len() {
        let (name, class, blocker) = NEOX_ROPE_TRIAGED[i];
        out[k] = ArchProfile::gqa_neox(name).triaged(class, blocker);
        k += 1;
        i += 1;
    }
    i = 0;
    while i < ROWS.len() {
        out[k] = ROWS[i];
        k += 1;
        i += 1;
    }
    i = 0;
    while i < LEN {
        let mut j = i + 1;
        while j < LEN {
            assert!(
                !same(out[i].gguf_name, out[j].gguf_name),
                "an architecture name has two catalog rows"
            );
            j += 1;
        }
        i += 1;
    }
    out
}
