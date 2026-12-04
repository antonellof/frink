//! `tokenizer.model`: a SentencePiece `ModelProto`, read for what the
//! converter asks of it and nothing else.
//!
//! `_create_vocab_sentencepiece` loads the file with the `sentencepiece`
//! library and asks, per id, for the piece, its score and whether it is
//! unknown, control, unused or byte. Each of those is a field of
//! `ModelProto.pieces[id]` (`piece` = 1, `score` = 2, `type` = 3), and
//! the piece count is the vocabulary size. That is all this reads, plus
//! `trainer_spec.byte_fallback` (`ModelProto` field 2, `TrainerSpec`
//! field 35), because loading checks byte pieces against it.
//!
//! Loading also refuses a model the library cannot initialise, and
//! those checks are repeated here, so a file the converter fails on is
//! refused too: an empty piece, a piece defined twice, no unknown piece
//! or two of them, a byte piece that is not `<0xXX>` or appears without
//! `byte_fallback`, and `byte_fallback` without all 256 byte pieces
//! (`ModelInterface::InitializePieces`). The library also builds the
//! normalizer from `normalizer_spec`; that is not read, so a malformed
//! precompiled character map the library would reject is not caught.
//! Nothing here depends on it.
//!
//! The file is untrusted. Every length on the wire is bounded by the
//! bytes left in its enclosing message before anything is sliced, a
//! piece costs at least two bytes on the wire, and nothing is
//! preallocated from a declared size. Wire types this message cannot
//! hold (groups) and known fields in an unexpected wire type are
//! refused by name, as is a piece type the schema does not define.

use super::HfError;

pub(super) const FILE: &str = "tokenizer.model";

/// `ModelProto.SentencePiece.Type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

impl Kind {
    fn from_wire(v: u64) -> Option<Kind> {
        Some(match v {
            1 => Kind::Normal,
            2 => Kind::Unknown,
            3 => Kind::Control,
            4 => Kind::UserDefined,
            5 => Kind::Unused,
            6 => Kind::Byte,
            _ => return None,
        })
    }

    /// The pieces the library indexes as text; the others are reserved
    /// and live in a map of their own, so a text piece and a reserved
    /// piece may share a spelling.
    fn is_text(self) -> bool {
        matches!(self, Kind::Normal | Kind::UserDefined | Kind::Unused)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct Piece {
    pub(super) piece: String,
    pub(super) score: f32,
    pub(super) kind: Kind,
}

fn bad(why: String) -> HfError {
    HfError::Unsupported(format!(
        "{FILE} is not a SentencePiece model the converter can load: {why}"
    ))
}

/// The protobuf wire types.
const VARINT: u8 = 0;
const FIXED64: u8 = 1;
const LEN: u8 = 2;
const FIXED32: u8 = 5;

/// A cursor over one message's bytes.
struct Wire<'a> {
    buf: &'a [u8],
    pos: usize,
    /// What is being read, for the refusal.
    what: &'static str,
}

impl<'a> Wire<'a> {
    fn new(buf: &'a [u8], what: &'static str) -> Self {
        Wire { buf, pos: 0, what }
    }

    fn done(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn take(&mut self, n: u64) -> Result<&'a [u8], HfError> {
        let left = self.buf.len() - self.pos;
        // Bounded by the bytes left in this message, before it slices.
        let n = usize::try_from(n)
            .ok()
            .filter(|&n| n <= left)
            .ok_or_else(|| {
                bad(format!(
                    "{} declares {n} bytes with {left} left at offset {}",
                    self.what, self.pos
                ))
            })?;
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn varint(&mut self) -> Result<u64, HfError> {
        let mut v: u64 = 0;
        for i in 0..10 {
            let b = *self
                .buf
                .get(self.pos)
                .ok_or_else(|| bad(format!("{} ends inside a varint", self.what)))?;
            self.pos += 1;
            // The tenth byte holds bit 63 only.
            if i == 9 && b > 1 {
                break;
            }
            v |= u64::from(b & 0x7f) << (7 * i);
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err(bad(format!(
            "{} has a varint longer than 64 bits",
            self.what
        )))
    }

    /// The next field number and wire type.
    fn tag(&mut self) -> Result<(u64, u8), HfError> {
        let t = self.varint()?;
        let field = t >> 3;
        if field == 0 {
            return Err(bad(format!("{} has a field numbered 0", self.what)));
        }
        Ok((field, (t & 7) as u8))
    }

    /// Skips a field this reader does not use.
    fn skip(&mut self, field: u64, wire: u8) -> Result<(), HfError> {
        match wire {
            VARINT => self.varint().map(drop),
            FIXED64 => self.take(8).map(drop),
            LEN => {
                let n = self.varint()?;
                self.take(n).map(drop)
            }
            FIXED32 => self.take(4).map(drop),
            _ => Err(bad(format!(
                "{} field {field} has wire type {wire} (a group or no type at all)",
                self.what
            ))),
        }
    }

    /// Refuses a known field sent in the wrong wire type.
    fn expect(&self, field: u64, wire: u8, want: u8, name: &str) -> Result<(), HfError> {
        if wire == want {
            return Ok(());
        }
        Err(bad(format!(
            "{} field {field} ({name}) has wire type {wire}, not {want}",
            self.what
        )))
    }
}

/// The pieces of `tokenizer.model`, checked as loading checks them.
pub(super) fn parse(buf: &[u8]) -> Result<Vec<Piece>, HfError> {
    let mut w = Wire::new(buf, "ModelProto");
    let mut pieces = Vec::new();
    let mut byte_fallback = false;
    while !w.done() {
        match w.tag()? {
            (1, wire) => {
                w.expect(1, wire, LEN, "pieces")?;
                let n = w.varint()?;
                pieces.push(piece(w.take(n)?)?);
            }
            (2, wire) => {
                w.expect(2, wire, LEN, "trainer_spec")?;
                let n = w.varint()?;
                // A singular message seen twice is merged, so a later
                // `byte_fallback` overrides an earlier one.
                if let Some(b) = trainer_byte_fallback(w.take(n)?)? {
                    byte_fallback = b;
                }
            }
            (field, wire) => w.skip(field, wire)?,
        }
    }
    check(&pieces, byte_fallback)?;
    Ok(pieces)
}

/// One `ModelProto.SentencePiece`. A field seen twice keeps its last
/// value, as a singular protobuf field does.
fn piece(buf: &[u8]) -> Result<Piece, HfError> {
    let mut w = Wire::new(buf, "SentencePiece");
    let mut text: &[u8] = &[];
    let mut score = 0.0f32;
    let mut kind = Kind::Normal;
    while !w.done() {
        match w.tag()? {
            (1, wire) => {
                w.expect(1, wire, LEN, "piece")?;
                let n = w.varint()?;
                text = w.take(n)?;
            }
            (2, wire) => {
                w.expect(2, wire, FIXED32, "score")?;
                let b = w.take(4)?;
                score = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
            (3, wire) => {
                w.expect(3, wire, VARINT, "type")?;
                let v = w.varint()?;
                kind = Kind::from_wire(v).ok_or_else(|| {
                    bad(format!(
                        "a piece has type {v}, which the schema does not define"
                    ))
                })?;
            }
            (field, wire) => w.skip(field, wire)?,
        }
    }
    let piece = std::str::from_utf8(text)
        .map_err(|_| {
            bad(format!(
                "a piece is not UTF-8: {:?}",
                String::from_utf8_lossy(text)
            ))
        })?
        .to_string();
    Ok(Piece { piece, score, kind })
}

/// `TrainerSpec.byte_fallback` (field 35), if this chunk sets it.
fn trainer_byte_fallback(buf: &[u8]) -> Result<Option<bool>, HfError> {
    let mut w = Wire::new(buf, "TrainerSpec");
    let mut out = None;
    while !w.done() {
        match w.tag()? {
            (35, wire) => {
                w.expect(35, wire, VARINT, "byte_fallback")?;
                out = Some(w.varint()? != 0);
            }
            (field, wire) => w.skip(field, wire)?,
        }
    }
    Ok(out)
}

/// `<0x00>` to `<0xFF>`, upper-case, as `ByteToPiece` spells them; the
/// library's reverse lookup knows no other spelling.
fn piece_to_byte(p: &str) -> Option<u8> {
    let hex = p.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 || !hex.bytes().all(|c| matches!(c, b'0'..=b'9' | b'A'..=b'F')) {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

/// `ModelInterface::InitializePieces`' refusals.
fn check(pieces: &[Piece], byte_fallback: bool) -> Result<(), HfError> {
    use std::collections::HashSet;
    let mut text: HashSet<&str> = HashSet::new();
    let mut reserved: HashSet<&str> = HashSet::new();
    let mut unk = None;
    let mut bytes = [false; 256];
    for (i, p) in pieces.iter().enumerate() {
        if p.piece.is_empty() {
            return Err(bad(format!("piece {i} is empty")));
        }
        let set = if p.kind.is_text() {
            &mut text
        } else {
            &mut reserved
        };
        if !set.insert(&p.piece) {
            return Err(bad(format!("piece {:?} is defined twice", p.piece)));
        }
        if p.kind == Kind::Unknown {
            if let Some(first) = unk {
                return Err(bad(format!("pieces {first} and {i} are both unknown")));
            }
            unk = Some(i);
        }
        if p.kind == Kind::Byte {
            if !byte_fallback {
                return Err(bad(format!(
                    "byte piece {:?} without trainer_spec.byte_fallback",
                    p.piece
                )));
            }
            let b = piece_to_byte(&p.piece)
                .ok_or_else(|| bad(format!("byte piece {:?} is not <0xXX>", p.piece)))?;
            bytes[usize::from(b)] = true;
        }
    }
    if unk.is_none() {
        return Err(bad("no piece is the unknown piece".into()));
    }
    if byte_fallback {
        if let Some(b) = bytes.iter().position(|f| !f) {
            return Err(bad(format!(
                "trainer_spec.byte_fallback is set but byte <0x{b:02X}> has no piece"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// A varint on the wire.
    pub(crate) fn varint(mut v: u64, out: &mut Vec<u8>) {
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                return;
            }
            out.push(b | 0x80);
        }
    }

    fn len_field(field: u64, body: &[u8], out: &mut Vec<u8>) {
        varint(field << 3 | 2, out);
        varint(body.len() as u64, out);
        out.extend_from_slice(body);
    }

    /// One encoded `SentencePiece`; `kind` 1 (NORMAL) is left out, as
    /// the library leaves out a default.
    pub(crate) fn encode_piece(piece: &str, score: f32, kind: u64) -> Vec<u8> {
        let mut p = Vec::new();
        len_field(1, piece.as_bytes(), &mut p);
        varint(2 << 3 | 5, &mut p);
        p.extend_from_slice(&score.to_le_bytes());
        if kind != 1 {
            varint(3 << 3, &mut p);
            varint(kind, &mut p);
        }
        p
    }

    /// A `ModelProto` of the given pieces, with a trainer spec (and an
    /// unread normalizer spec, which is skipped).
    pub(crate) fn encode_model(pieces: &[(&str, f32, u64)], byte_fallback: bool) -> Vec<u8> {
        let mut m = Vec::new();
        let mut spec = Vec::new();
        // model_type BPE (field 3), vocab_size (field 4): skipped.
        varint(3 << 3, &mut spec);
        varint(2, &mut spec);
        varint(4 << 3, &mut spec);
        varint(pieces.len() as u64, &mut spec);
        if byte_fallback {
            varint(35 << 3, &mut spec);
            varint(1, &mut spec);
        }
        len_field(2, &spec, &mut m);
        for (p, s, k) in pieces {
            len_field(1, &encode_piece(p, *s, *k), &mut m);
        }
        len_field(3, &[0x0a, 0x03, b'i', b'd', b'n'], &mut m);
        m
    }

    fn refusal(buf: &[u8]) -> String {
        parse(buf).unwrap_err().to_string()
    }

    #[test]
    fn a_model_reads_as_its_pieces_in_order() {
        let m = encode_model(
            &[
                ("<unk>", 0.0, 2),
                ("<s>", 0.0, 3),
                ("\u{2581}a", -1.5, 1),
                ("b", -2.25, 4),
                ("c", 0.0, 5),
            ],
            false,
        );
        let p = parse(&m).unwrap();
        let got: Vec<(&str, f32, Kind)> = p
            .iter()
            .map(|p| (p.piece.as_str(), p.score, p.kind))
            .collect();
        assert_eq!(
            got,
            [
                ("<unk>", 0.0, Kind::Unknown),
                ("<s>", 0.0, Kind::Control),
                ("\u{2581}a", -1.5, Kind::Normal),
                ("b", -2.25, Kind::UserDefined),
                ("c", 0.0, Kind::Unused),
            ]
        );
    }

    #[test]
    fn a_field_seen_twice_keeps_its_last_value() {
        let mut p = encode_piece("first", 1.0, 3);
        p.extend(encode_piece("second", 2.0, 2));
        let mut m = Vec::new();
        len_field(1, &p, &mut m);
        assert_eq!(
            parse(&m).unwrap(),
            [Piece {
                piece: "second".into(),
                score: 2.0,
                kind: Kind::Unknown
            }]
        );
    }

    #[test]
    fn byte_pieces_need_byte_fallback_and_all_256() {
        let mut pieces: Vec<(String, f32, u64)> = vec![("<unk>".into(), 0.0, 2)];
        pieces.extend((0..=255u8).map(|b| (format!("<0x{b:02X}>"), 0.0, 6)));
        let enc = |ps: &[(String, f32, u64)], bf| {
            let v: Vec<(&str, f32, u64)> =
                ps.iter().map(|(p, s, k)| (p.as_str(), *s, *k)).collect();
            encode_model(&v, bf)
        };
        assert_eq!(parse(&enc(&pieces, true)).unwrap().len(), 257);
        assert!(refusal(&enc(&pieces, false)).contains("byte_fallback"));
        let mut missing = pieces.clone();
        missing.remove(1 + 0x41);
        assert!(refusal(&enc(&missing, true)).contains("<0x41>"));
        let mut lower = pieces.clone();
        lower[1 + 0xab].0 = "<0xab>".into();
        assert!(refusal(&enc(&lower, true)).contains("<0xab>"));
    }

    #[test]
    fn what_loading_refuses_is_refused() {
        type Pieces<'a> = &'a [(&'a str, f32, u64)];
        let cases: &[(Pieces, &str)] = &[
            (&[("a", 0.0, 1)], "unknown"),
            (&[("<unk>", 0.0, 2), ("<x>", 0.0, 2)], "both unknown"),
            (&[("<unk>", 0.0, 2), ("", 0.0, 1)], "empty"),
            (&[("<unk>", 0.0, 2), ("a", 0.0, 1), ("a", 0.0, 4)], "twice"),
            (
                &[("<unk>", 0.0, 2), ("<s>", 0.0, 3), ("<s>", 0.0, 6)],
                "twice",
            ),
            (&[("<unk>", 0.0, 2), ("a", 0.0, 7)], "type 7"),
        ];
        for (pieces, needle) in cases {
            let e = refusal(&encode_model(pieces, false));
            assert!(e.contains(needle) && e.contains(FILE), "{needle}: {e}");
        }
        // A text piece and a reserved piece may share a spelling.
        let m = encode_model(
            &[("<unk>", 0.0, 2), ("<s>", 0.0, 1), ("<s>", 0.0, 3)],
            false,
        );
        assert_eq!(parse(&m).unwrap().len(), 3);
    }

    #[test]
    fn malformed_wire_data_is_refused_by_name() {
        let mut group = Vec::new();
        varint(9 << 3 | 3, &mut group);
        let mut wrong = Vec::new();
        varint(1 << 3, &mut wrong);
        varint(1, &mut wrong);
        let cases: &[(&[u8], &str)] = &[
            (b"x", "ends inside a varint"),
            (&[0xff; 11], "longer than 64 bits"),
            (&[0x00], "numbered 0"),
            (&group, "wire type 3"),
            (&wrong, "(pieces) has wire type 0"),
            (&[0x0a, 0x02, 0x0a, 0x01, 0xff], "declares"),
            (&[0x0a, 0x03, 0x0a, 0x01, 0xff], "not UTF-8"),
        ];
        for (buf, needle) in cases {
            let e = refusal(buf);
            assert!(e.contains(needle), "{needle}: {e}");
        }
    }

    /// A declared length past the end is refused before anything is
    /// sliced or sized. Sized far past any lazy reservation: a reader
    /// that trusted it would ask for 2^58 bytes.
    #[test]
    fn a_hostile_length_is_bounded_by_the_bytes_left() {
        for field in [1u64, 2, 3, 77] {
            let mut m = Vec::new();
            varint(field << 3 | 2, &mut m);
            varint(u64::MAX / 64, &mut m);
            m.extend_from_slice(b"short");
            let e = refusal(&m);
            assert!(
                e.contains("declares") && e.contains("5 left"),
                "{field}: {e}"
            );
        }
        // Inside a piece, bounded by the piece, not the file.
        let mut inner = Vec::new();
        varint(1 << 3 | 2, &mut inner);
        varint(40, &mut inner);
        let mut m = Vec::new();
        len_field(1, &inner, &mut m);
        m.extend_from_slice(&[0u8; 64]);
        let e = refusal(&m);
        assert!(
            e.contains("SentencePiece declares 40 bytes with 0 left"),
            "{e}"
        );
    }
}
