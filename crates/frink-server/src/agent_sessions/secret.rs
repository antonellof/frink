//! Random words, and the comparison of one.

use std::io::Read;

use sha2::{Digest, Sha256};

/// `bytes` from the system's generator, two hex digits each.
pub(super) fn random_hex(bytes: usize) -> std::io::Result<String> {
    let mut raw = vec![0u8; bytes];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut raw)?;
    Ok(raw.iter().map(|b| format!("{b:02x}")).collect())
}

/// A word only its holder knows. It has no `Display`, and `Debug` hides it.
pub(super) struct Secret(String);

impl std::fmt::Debug for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Secret(…)")
    }
}

impl Secret {
    pub(super) fn new() -> std::io::Result<Self> {
        random_hex(32).map(Secret)
    }

    /// Compared by digest, so that the time it takes says nothing of how
    /// much was right.
    pub(super) fn is(&self, given: &[u8]) -> bool {
        Sha256::digest(self.0.as_bytes()) == Sha256::digest(given)
    }

    /// For the one place that hands it out.
    pub(super) fn reveal(&self) -> &str {
        &self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_secret_is_long_new_each_time_and_not_printed() {
        let (a, b) = (Secret::new().unwrap(), Secret::new().unwrap());
        assert_eq!(a.reveal().len(), 64);
        assert_ne!(a.reveal(), b.reveal());
        assert!(a.is(a.reveal().as_bytes()) && !a.is(b.reveal().as_bytes()) && !a.is(b""));
        assert!(!format!("{a:?}").contains(a.reveal()));
    }
}
