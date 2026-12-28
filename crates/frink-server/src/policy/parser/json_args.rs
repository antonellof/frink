//! Arguments written as one JSON object, read a character at a time: what
//! has arrived of them can go out before the call ends.
//!
//! Shared by the formats that name the tool in a header and then write its
//! arguments ([`super::ministral3`], [`super::headed`]), as they share
//! `p.tool_args(p.json())` in llama.cpp.

/// `std::isspace` in the C locale.
pub(crate) fn is_c_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c')
}

/// A call's arguments as they arrive. They start with the `{` that
/// upstream's mapper writes with the name, before any argument has arrived.
#[derive(Debug)]
pub(crate) struct JsonArgs {
    json: JsonReader,
    /// The arguments sent so far.
    pub(crate) arguments: String,
    /// Read and not sent: whitespace, which a cut-off call loses, and an
    /// escape still arriving.
    held: String,
    /// Whether the arguments are an object. Others are read, not sent.
    object: bool,
}

impl Default for JsonArgs {
    fn default() -> Self {
        JsonArgs {
            json: JsonReader::default(),
            arguments: "{".to_string(),
            held: String::new(),
            object: false,
        }
    }
}

impl JsonArgs {
    /// Whether no character of the value has been read.
    pub(crate) fn is_unfed(&self) -> bool {
        self.json.is_unfed()
    }

    pub(crate) fn is_object(&self) -> bool {
        self.object
    }

    /// Reads `text` as far as the value goes. Returns the bytes read, and
    /// whether the value ended (`Some(true)`) or cannot be JSON
    /// (`Some(false)`).
    pub(crate) fn read(&mut self, text: &str) -> (usize, Option<bool>) {
        for (at, c) in text.char_indices() {
            let first = self.json.is_unfed();
            let step = self.json.step(c);
            if first {
                self.object = c == '{';
            }
            match step {
                Step::Hold => self.held.push(c),
                Step::Take | Step::TakeAndEnd => {
                    // The first brace went out with the name.
                    if self.object && !first {
                        self.arguments.push_str(&self.held);
                        self.arguments.push(c);
                    }
                    self.held.clear();
                }
                Step::EndBefore => return (at, Some(true)),
                Step::Fail => return (at, Some(false)),
            }
            if step == Step::TakeAndEnd {
                return (at + c.len_utf8(), Some(true));
            }
        }
        (text.len(), None)
    }
}

/// What one character did to a [`JsonReader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Step {
    /// Part of the value.
    Take,
    /// Part of the value, once something after it is: whitespace, or an
    /// escape that has not ended.
    Hold,
    /// The value's last character.
    TakeAndEnd,
    /// The value ended before this character: a bare number.
    EndBefore,
    /// Not JSON.
    Fail,
}

/// Reads one JSON value a character at a time and says where it stops
/// being one, as the PEG builder's `json()` does
/// (`common/peg-parser.cpp`). That grammar takes any character in a
/// string but `"` and `\`, a raw newline included, where `serde_json`
/// does not, and a reader that resumes does not read a long argument
/// again for every token.
#[derive(Debug)]
pub(super) struct JsonReader {
    /// The open containers, by their closing bracket.
    open: Vec<char>,
    at: At,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum At {
    /// The value itself, where no whitespace may come first.
    Start,
    /// A value inside a container. `first` in an array, where `]` may
    /// come instead.
    Value {
        first: bool,
    },
    /// A key. `first` in an object, where `}` may come instead.
    Key {
        first: bool,
    },
    Colon,
    /// After a member: a comma, or the container's close.
    Next,
    Str {
        key: bool,
        escape: Escape,
    },
    Number(Number),
    /// What is left of `true`, `false` or `null`.
    Literal(&'static str),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Escape {
    None,
    /// After the backslash.
    Open,
    /// This many hex digits to come.
    Hex(u8),
}

/// Where in `-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Number {
    Minus,
    Zero,
    Int,
    Point,
    Fraction,
    Exponent,
    Sign,
    Power,
}

impl Number {
    fn step(self, c: char) -> Option<Number> {
        use Number as N;
        match (self, c) {
            (N::Minus, '0') => Some(N::Zero),
            (N::Minus, '1'..='9') | (N::Int, '0'..='9') => Some(N::Int),
            (N::Zero | N::Int, '.') => Some(N::Point),
            (N::Point | N::Fraction, '0'..='9') => Some(N::Fraction),
            (N::Zero | N::Int | N::Fraction, 'e' | 'E') => Some(N::Exponent),
            (N::Exponent, '+' | '-') => Some(N::Sign),
            (N::Exponent | N::Sign | N::Power, '0'..='9') => Some(N::Power),
            _ => None,
        }
    }

    /// Whether the number may stop before `c`. Upstream refuses one
    /// followed by any character a number is made of, so `01` is not a
    /// `0`.
    fn may_end_before(self, c: char) -> bool {
        matches!(
            self,
            Number::Zero | Number::Int | Number::Fraction | Number::Power
        ) && !matches!(c, '0'..='9' | '.' | 'e' | 'E' | '+' | '-')
    }
}

impl Default for JsonReader {
    fn default() -> Self {
        JsonReader {
            open: Vec::new(),
            at: At::Start,
        }
    }
}

/// The JSON value `text` starts with, as far as it was written, and
/// whether that is all of it. Whitespace at a cut and an unfinished
/// escape are left out, as upstream leaves them out. A number at the end
/// of `text` may still grow, so it is not whole.
pub(super) fn json_prefix(text: &str) -> (&str, bool) {
    let mut json = JsonReader::default();
    let mut end = 0;
    for (at, c) in text.char_indices() {
        match json.step(c) {
            Step::Take => end = at + c.len_utf8(),
            Step::Hold => {}
            Step::TakeAndEnd => return (&text[..at + c.len_utf8()], true),
            Step::EndBefore => return (&text[..at], true),
            Step::Fail => break,
        }
    }
    (&text[..end], false)
}

impl JsonReader {
    pub(super) fn is_unfed(&self) -> bool {
        self.at == At::Start
    }

    pub(super) fn step(&mut self, c: char) -> Step {
        match self.at {
            At::Str { key, escape } => self.string(c, key, escape),
            At::Number(number) => match number.step(c) {
                Some(next) => self.go(At::Number(next)),
                None if !number.may_end_before(c) => Step::Fail,
                None if self.open.is_empty() => Step::EndBefore,
                None => {
                    self.at = At::Next;
                    self.step(c)
                }
            },
            At::Literal(rest) => match rest.strip_prefix(c) {
                Some("") => self.value_ended(),
                Some(rest) => self.go(At::Literal(rest)),
                None => Step::Fail,
            },
            At::Start => self.value(c),
            _ if is_c_space(c) => Step::Hold,
            At::Value { first: true } if c == ']' => self.close(c),
            At::Value { .. } => self.value(c),
            At::Key { first: true } if c == '}' => self.close(c),
            At::Key { .. } if c == '"' => self.go(At::Str {
                key: true,
                escape: Escape::None,
            }),
            At::Colon if c == ':' => self.go(At::Value { first: false }),
            At::Next if c == ',' => self.go(match self.open.last() {
                Some('}') => At::Key { first: false },
                _ => At::Value { first: false },
            }),
            At::Next => self.close(c),
            At::Key { .. } | At::Colon => Step::Fail,
        }
    }

    fn go(&mut self, at: At) -> Step {
        self.at = at;
        Step::Take
    }

    fn value(&mut self, c: char) -> Step {
        let at = match c {
            '{' => {
                self.open.push('}');
                At::Key { first: true }
            }
            '[' => {
                self.open.push(']');
                At::Value { first: true }
            }
            '"' => At::Str {
                key: false,
                escape: Escape::None,
            },
            '-' => At::Number(Number::Minus),
            '0' => At::Number(Number::Zero),
            '1'..='9' => At::Number(Number::Int),
            't' => At::Literal("rue"),
            'f' => At::Literal("alse"),
            'n' => At::Literal("ull"),
            _ => return Step::Fail,
        };
        self.go(at)
    }

    fn close(&mut self, c: char) -> Step {
        if self.open.last() != Some(&c) {
            return Step::Fail;
        }
        self.open.pop();
        self.value_ended()
    }

    fn value_ended(&mut self) -> Step {
        self.at = At::Next;
        if self.open.is_empty() {
            Step::TakeAndEnd
        } else {
            Step::Take
        }
    }

    fn string(&mut self, c: char, key: bool, escape: Escape) -> Step {
        let (escape, step) = match (escape, c) {
            (Escape::None, '"') if key => return self.go(At::Colon),
            (Escape::None, '"') => return self.value_ended(),
            (Escape::None, '\\') => (Escape::Open, Step::Hold),
            (Escape::None, c) if is_c_space(c) => (Escape::None, Step::Hold),
            (Escape::None, _) => (Escape::None, Step::Take),
            (Escape::Open, 'u') => (Escape::Hex(4), Step::Hold),
            (Escape::Open, '"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't') => {
                (Escape::None, Step::Take)
            }
            (Escape::Hex(1), c) if c.is_ascii_hexdigit() => (Escape::None, Step::Take),
            (Escape::Hex(left), c) if c.is_ascii_hexdigit() => (Escape::Hex(left - 1), Step::Hold),
            _ => return Step::Fail,
        };
        self.at = At::Str { key, escape };
        step
    }
}
