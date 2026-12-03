//! SentencePiece's precompiled normalization map, as a Unigram GGUF
//! carries it in `tokenizer.ggml.precompiled_charsmap`.
//!
//! The blob is what SentencePiece compiles its normalization rule
//! (`nmt_nfkc` for T5) into: a little-endian `u32` byte length, that many
//! bytes of XOR-compressed compact double array (XCDA) over input byte
//! strings, then the NUL-terminated replacement strings its leaves point
//! at. Read and walked as llama.cpp does (`llama-vocab.cpp:1004-1023`
//! and `normalize_prefix`, `:1281-1355`; the load checks are
//! `:2370-2400`).
//!
//! # A refusal upstream defers
//!
//! llama.cpp checks each array index and each replacement string as the
//! walk reaches it and throws from inside `llama_tokenize` when one is
//! out of bounds. Frink walks every state reachable from the root once
//! at load, over every non-NUL byte, and refuses the file there, so a
//! map that loads can never fail a request. SentencePiece lays the array
//! out in 256-entry blocks, so a map it wrote passes this check; a map
//! that fails it is one some input would make llama.cpp throw on.

use std::collections::HashSet;

use super::TokenizerLoadError;

/// A validated precompiled charsmap: every index [`Self::longest_prefix`]
/// can compute is inside `units`, and every replacement offset a leaf
/// holds starts a NUL-terminated string inside `replacements`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Charsmap {
    units: Vec<u32>,
    replacements: Vec<u8>,
}

/// `xcda_array_view::get_base`: bits 10-30, shifted left by 8 more when
/// bit 9 is set.
fn base(unit: u32) -> u32 {
    (unit >> 10) << ((unit & (1 << 9)) >> 6)
}

/// `get_lcheck`: the label this unit was reached by, with bit 31 kept so
/// that a value unit never equals a label.
fn lcheck(unit: u32) -> u32 {
    unit & ((1 << 31) | 0xff)
}

/// `get_leaf`: bit 8.
fn leaf(unit: u32) -> bool {
    (unit >> 8) & 1 == 1
}

/// `get_value`: the low 31 bits.
fn value(unit: u32) -> u32 {
    unit & ((1 << 31) - 1)
}

impl Charsmap {
    /// Reads `tokenizer.ggml.precompiled_charsmap`, or `None` when the
    /// file has none (then input bytes pass through unchanged).
    pub(crate) fn from_gguf(
        file: &impl frink_gguf::TensorSource,
    ) -> Result<Option<Self>, TokenizerLoadError> {
        let Some(v) = file.metadata("tokenizer.ggml.precompiled_charsmap") else {
            return Ok(None);
        };
        let bad = |reason: String| TokenizerLoadError::BadPrecompiledCharsmap { reason };
        // `llama-vocab.cpp:2372-2378`: an array of INT8 or UINT8.
        let frink_gguf::GgufValue::Array(items) = v else {
            return Err(bad("it is not an array".into()));
        };
        let blob = items
            .iter()
            .map(|item| match item {
                frink_gguf::GgufValue::U8(b) => Some(*b),
                frink_gguf::GgufValue::I8(b) => Some(*b as u8),
                _ => None,
            })
            .collect::<Option<Vec<u8>>>()
            .ok_or_else(|| bad("its elements are not INT8 or UINT8".into()))?;
        Self::from_bytes(&blob).map(Some).map_err(bad)
    }

    fn from_bytes(blob: &[u8]) -> Result<Self, String> {
        // `:2383-2392`.
        let Some(header) = blob.first_chunk::<4>() else {
            return Err(format!(
                "{} bytes is too small for its 4-byte XCDA length header",
                blob.len()
            ));
        };
        let xcda_len = u32::from_le_bytes(*header) as usize;
        if xcda_len + 4 >= blob.len() {
            return Err(format!(
                "its XCDA claims {xcda_len} bytes, which leaves no replacement strings in a \
                 {}-byte blob",
                blob.len()
            ));
        }
        // `xcda_array_size = xcda_blob_size / sizeof(uint32_t)`: a
        // trailing partial unit is skipped, as upstream skips it.
        let (whole, _partial) = blob[4..4 + xcda_len].as_chunks::<4>();
        let units: Vec<u32> = whole.iter().map(|c| u32::from_le_bytes(*c)).collect();
        let map = Charsmap {
            units,
            replacements: blob[4 + xcda_len..].to_vec(),
        };
        map.validate()?;
        Ok(map)
    }

    /// Walks every state reachable from the root over every byte the
    /// walk can see (it stops at NUL), checking each index and each
    /// replacement string the walk could touch. See the module docs.
    fn validate(&self) -> Result<(), String> {
        // `xcda_array_size > 0` gates the walk (`:1300`): an empty array
        // matches nothing and is never indexed.
        let Some(&root) = self.units.first() else {
            return Ok(());
        };
        let mut seen = HashSet::new();
        let mut stack = vec![base(root)];
        while let Some(state) = stack.pop() {
            if !seen.insert(state) {
                continue;
            }
            for c in 1..=255u32 {
                let idx = state ^ c;
                let Some(&unit) = self.units.get(idx as usize) else {
                    return Err(format!(
                        "XCDA index {idx} is past its {} units",
                        self.units.len()
                    ));
                };
                if lcheck(unit) != c {
                    continue;
                }
                let child = idx ^ base(unit);
                if leaf(unit) {
                    let Some(&value_unit) = self.units.get(child as usize) else {
                        return Err(format!(
                            "XCDA value index {child} is past its {} units",
                            self.units.len()
                        ));
                    };
                    self.replacement(value(value_unit) as usize)?;
                }
                stack.push(child);
            }
        }
        Ok(())
    }

    /// The NUL-terminated string at `offset` (`:1331-1345`).
    fn replacement(&self, offset: usize) -> Result<&[u8], String> {
        let tail = self.replacements.get(offset..).filter(|t| !t.is_empty());
        let Some(tail) = tail else {
            return Err(format!(
                "replacement offset {offset} is past its {} bytes of strings",
                self.replacements.len()
            ));
        };
        let len = tail
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| format!("the replacement string at offset {offset} is unterminated"))?;
        Ok(&tail[..len])
    }

    /// The longest prefix of `input` the map rewrites, as the
    /// replacement and the number of input bytes it consumes, or `None`
    /// when no prefix is a key (`normalize_prefix`, `:1293-1347`).
    pub(crate) fn longest_prefix(&self, input: &[u8]) -> Option<(&[u8], usize)> {
        let unit = |i: u32| self.units.get(i as usize).copied();
        let mut node = base(unit(0)?);
        let mut longest = None;
        for (i, &c) in input.iter().enumerate() {
            if c == 0 {
                break;
            }
            node ^= c as u32;
            // In bounds: `validate` visited this state over this byte.
            let u = unit(node)?;
            if lcheck(u) != c as u32 {
                break;
            }
            node ^= base(u);
            if leaf(u) {
                longest = Some((i + 1, value(unit(node)?)));
            }
        }
        let (consumed, offset) = longest?;
        let replacement = self.replacement(offset as usize).ok()?;
        Some((replacement, consumed))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Builds a blob for `rules` the way SentencePiece lays one out:
    /// state `S` keeps its children at `S ^ c` and its value at `S ^ 0`,
    /// one 256-entry block per state. The same layout generated the
    /// `unigram-flags-test-vocab` fixture's map.
    pub(crate) fn blob(rules: &[(&[u8], &str)]) -> Vec<u8> {
        struct Node {
            kids: Vec<(u8, usize)>,
            value: Option<u32>,
        }
        let mut nodes = vec![Node {
            kids: Vec::new(),
            value: None,
        }];
        let mut strings = Vec::new();
        for (key, to) in rules {
            let mut n = 0;
            for &b in *key {
                n = match nodes[n].kids.iter().find(|(c, _)| *c == b) {
                    Some(&(_, k)) => k,
                    None => {
                        nodes.push(Node {
                            kids: Vec::new(),
                            value: None,
                        });
                        let k = nodes.len() - 1;
                        nodes[n].kids.push((b, k));
                        k
                    }
                };
            }
            nodes[n].value = Some(strings.len() as u32);
            strings.extend_from_slice(to.as_bytes());
            strings.push(0);
        }
        let state = |i: usize| (256 * (i + 1)) as u32;
        let mut units = vec![0u32; 256 * (nodes.len() + 1)];
        units[0] = state(0) << 10;
        for (i, node) in nodes.iter().enumerate() {
            let s = state(i);
            if let Some(v) = node.value {
                units[s as usize] = (1 << 31) | v;
            }
            for &(c, k) in &node.kids {
                let idx = s ^ c as u32;
                let leaf = nodes[k].value.is_some() as u32;
                units[idx as usize] = ((idx ^ state(k)) << 10) | (leaf << 8) | c as u32;
            }
        }
        let mut out = ((units.len() * 4) as u32).to_le_bytes().to_vec();
        out.extend(units.iter().flat_map(|u| u.to_le_bytes()));
        out.extend_from_slice(&strings);
        out
    }

    #[test]
    fn the_longest_key_wins_and_a_bare_prefix_of_one_matches_nothing() {
        let map = Charsmap::from_bytes(&blob(&[(b"ab", "X"), (b"abcd", "Y")])).unwrap();
        assert_eq!(map.longest_prefix(b"abcde"), Some((&b"Y"[..], 4)));
        assert_eq!(map.longest_prefix(b"abc"), Some((&b"X"[..], 2)));
        assert_eq!(map.longest_prefix(b"a"), None);
        assert_eq!(map.longest_prefix(b"zab"), None);
    }

    #[test]
    fn a_nul_byte_ends_the_walk() {
        let map = Charsmap::from_bytes(&blob(&[(b"a", "X"), (b"ab", "Y")])).unwrap();
        assert_eq!(map.longest_prefix(b"ab"), Some((&b"Y"[..], 2)));
        assert_eq!(map.longest_prefix(b"a\0b"), Some((&b"X"[..], 1)));
        assert_eq!(map.longest_prefix(b"\0a"), None);
    }

    #[test]
    fn a_header_that_leaves_no_strings_is_refused() {
        let mut b = blob(&[(b"a", "X")]);
        let xcda = u32::from_le_bytes(b[..4].try_into().unwrap()) as usize;
        b.truncate(4 + xcda);
        assert!(Charsmap::from_bytes(&b)
            .unwrap_err()
            .contains("no replacement"));
        assert!(Charsmap::from_bytes(&[1, 0])
            .unwrap_err()
            .contains("too small"));
    }

    /// The walk would index past the array for input `"a"`, which is
    /// where llama.cpp throws mid-request; frink refuses at load.
    #[test]
    fn an_index_past_the_array_is_refused_at_load() {
        let mut b = blob(&[(b"a", "X")]);
        let xcda = u32::from_le_bytes(b[..4].try_into().unwrap()) as usize;
        // Drop the last block: the leaf's value unit goes with it.
        let units = xcda / 4 - 256;
        let mut short = ((units * 4) as u32).to_le_bytes().to_vec();
        short.extend_from_slice(&b[4..4 + units * 4]);
        short.extend_from_slice(&b[4 + xcda..]);
        b = short;
        assert!(Charsmap::from_bytes(&b).unwrap_err().contains("past its"));
    }

    #[test]
    fn an_unterminated_replacement_is_refused_at_load() {
        let mut b = blob(&[(b"a", "XY")]);
        b.pop();
        assert!(Charsmap::from_bytes(&b)
            .unwrap_err()
            .contains("unterminated"));
    }
}
