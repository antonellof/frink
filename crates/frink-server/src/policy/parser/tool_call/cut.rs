//! What a reply that ends inside a tool call is worth: what llama.cpp
//! makes of it.
//!
//! The opener and all after it are never content. Until the tool is
//! named there is no call. From then on there is one, and its arguments
//! are what had arrived, with the JSON left open: a client can tell a
//! call cut off from one the model finished, and is not handed a value
//! the model was still writing as if it were whole.
//!
//! `crate::llama_replies::cuts` holds every format to the pin's answer at
//! every character of a call.

use super::*;
use crate::policy::parser::json_args::json_prefix;
use crate::policy::parser::json_list::Keys;

/// The end of a list of calls written as JSON.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Tail {
    /// Nothing is left, or the last call is cut off after its name.
    Read,
    /// Cut off before the name of the last call.
    Unnamed,
    /// Text that is no call.
    Text,
}

/// `text` as a JSON string whose closing quote has not arrived.
fn open_string(text: &str) -> String {
    let mut quoted = Value::String(text.to_string()).to_string();
    quoted.pop();
    quoted
}

/// The arguments of a call cut off: an object, open from the first.
fn open_object(arguments: &str) -> String {
    if arguments.starts_with('{') {
        arguments.to_string()
    } else {
        "{".to_string()
    }
}

/// One call object that may not have closed: its name, if that is whole,
/// its arguments, and its id if that is whole. `Err` is an
/// object that is no call.
pub(super) fn json_call(
    text: &str,
    of: Keys,
) -> Result<Option<(String, String, Option<String>)>, ()> {
    let keys = [of.name, "arguments", "parameters", of.id, "type"];
    let mut rest = text.strip_prefix('{').ok_or(())?;
    let (mut name, mut arguments, mut id) = (None, String::new(), None);
    loop {
        rest = rest.trim_start().trim_start_matches(',').trim_start();
        if rest.starts_with('}') {
            break;
        }
        let (key, whole) = json_prefix(rest);
        if !whole {
            let begun = key.strip_prefix('"').unwrap_or("");
            if rest.is_empty()
                || (rest.len() == key.len() && keys.iter().any(|k| k.starts_with(begun)))
            {
                break;
            }
            return Err(());
        }
        rest = rest[key.len()..].trim_start();
        let key = key.trim_matches('"');
        if !keys.contains(&key) {
            return Err(());
        }
        rest = match rest.strip_prefix(':') {
            Some(value) => value.trim_start(),
            None if rest.is_empty() => break,
            None => return Err(()),
        };
        let (value, whole) = json_prefix(rest);
        match key {
            _ if key == of.name && whole => {
                let value = serde_json::from_str::<String>(value).map_err(|_| ())?;
                name = Some(value);
            }
            "arguments" | "parameters" => arguments = value.to_string(),
            _ if key == of.id && whole => {
                id = serde_json::from_str(value)
                    .ok()
                    .as_ref()
                    .and_then(written_id);
            }
            _ => {}
        }
        if !whole {
            break;
        }
        rest = &rest[value.len()..];
    }
    Ok(name.map(|name| (name, open_object(&arguments), id)))
}

/// Gemma 4's arguments, from past their `{`, as JSON up to where they
/// end.
fn gemma_prefix(mut rest: &str) -> String {
    let mut out = "{".to_string();
    let mut open = vec!['}'];
    let mut key = true;
    while let Some(c) = rest.chars().next() {
        if c.is_whitespace() {
            rest = &rest[c.len_utf8()..];
        } else if key && c != '}' {
            let (name, value) = match gemma::key(rest) {
                Ok(read) => read,
                Err(name) => return out + &open_string(name),
            };
            out += &format!("{}:", Value::from(name));
            (rest, key) = (value, false);
        } else if let Some(text) = rest.strip_prefix(gemma::QUOTE) {
            let Some((text, after)) = text.split_once(gemma::QUOTE) else {
                return out + &open_string(text);
            };
            out += &Value::from(text).to_string();
            rest = after;
        } else if gemma::QUOTE.starts_with(rest) {
            out.push('"');
            break;
        } else {
            out.push(c);
            rest = &rest[c.len_utf8()..];
            match c {
                '{' => open.push('}'),
                '[' => open.push(']'),
                '}' | ']' => {
                    open.pop();
                }
                _ => {}
            }
            if open.is_empty() {
                break;
            }
            key = open.last() == Some(&'}') && matches!(c, '{' | ',');
        }
    }
    out
}

/// Gemma 4's arguments from past their `{`, of a call that closed. Text
/// that is no such object (a value without its quotes) is read pair by
/// pair.
pub(super) fn gemma_whole(args: &str) -> String {
    let json = gemma_prefix(&format!("{args}{}", gemma::ARGS_CLOSE));
    match serde_json::from_str::<Value>(&json) {
        Ok(value) => value.to_string(),
        Err(_) => gemma_arguments(args),
    }
}

/// MiniMax-M3: the members of an element that has not closed, each after
/// a comma but the first.
fn m3_members(text: &str, schema: Option<&Value>, array: bool) -> String {
    let props = schema.map(|s| s.get("properties").unwrap_or(s));
    let mut out = String::new();
    let mut pos = 0;
    while let Some(at) = text[pos..].find(M3_TAG).map(|i| i + pos) {
        let (name, inner, next) = match m3_read_element(text, at) {
            M3Element::Skipped { next } => {
                pos = next;
                continue;
            }
            M3Element::Element { name, inner, next } => (name, inner, Some(next)),
            M3Element::Truncated => {
                let Some((name, inner)) = text[at + M3_TAG.len()..].split_once('>') else {
                    break;
                };
                (name.to_string(), inner.to_string(), None)
            }
        };
        let schema = if array {
            schema.and_then(|s| s.get("items"))
        } else {
            props.and_then(|p| p.get(&name))
        };
        let mut member = match array {
            true => String::new(),
            false => format!("{}:", Value::String(name)),
        };
        member += &match next {
            Some(_) => m3_nested_value(&inner, schema).to_string(),
            None => m3_open_value(&inner, schema),
        };
        if !out.is_empty() && !member.is_empty() {
            out.push(',');
        }
        out += &member;
        let Some(next) = next else {
            break;
        };
        pos = next;
    }
    out
}

fn m3_open_value(inner: &str, schema: Option<&Value>) -> String {
    match declared_type(schema).as_deref() {
        Some("object") => format!("{{{}", m3_members(inner, schema, false)),
        Some("array") => format!("[{}", m3_members(inner, schema, true)),
        None | Some("string") => open_string(inner),
        Some(_) => json_prefix(inner).0.to_string(),
    }
}

impl ToolCallParser {
    /// What the buffer adds to the arguments of `open`, which the reply
    /// ended inside of.
    fn cut_arguments(&self, open: &OpenCall) -> String {
        let (lead, none) = if open.started { (",", "") } else { ("{", "{") };
        let param = self
            .markers
            .param
            .expect("a streaming format has parameters");
        let Some(start) = self.buffer.find(param.open) else {
            return none.to_string();
        };
        let (key, value) = match (self.read_param_header(start, &param), param.name) {
            (Some((key, string, at)), _) => {
                let value = self.cut_value(&open.name, &key, &self.buffer[at..], string);
                (key, value)
            }
            // GLM's key is an element of its own.
            (None, NameStyle::Paired { key_close, .. }) => {
                match self.buffer[start + param.open.len()..].split_once(key_close) {
                    Some((key, _)) => (key.trim().to_string(), String::new()),
                    None => return none.to_string(),
                }
            }
            (None, _) => return none.to_string(),
        };
        format!("{lead}{}:{value}", Value::String(key))
    }

    /// A value as far as it was written. A string's closing tag, if part
    /// of it has arrived, is still text: that it closes is not certain.
    fn cut_value(&self, tool: &str, key: &str, raw: &str, wire_says_string: bool) -> String {
        let whole = raw;
        let raw = match self.markers.trim_newlines {
            TrimStyle::One => raw.strip_prefix('\n').unwrap_or(raw),
            TrimStyle::None if self.format == ToolCallFormat::MiniCpm5 => minicpm5::unwrapped(raw),
            TrimStyle::None => raw,
        };
        let schema = self.tools.get(tool);
        let property = schema.and_then(|t| {
            let document = t.parameters.as_ref()?;
            Some((document.get("properties")?.get(key)?, document))
        });
        let string = wire_says_string
            || match property {
                Some((property, document)) => Types::of(property, document).has(Types::STRING),
                None => true,
            };
        if !string {
            json_prefix(raw.trim_start()).0.to_string()
        } else if self.format == ToolCallFormat::MiniCpm5
            && whole != minicpm5::CDATA_OPEN
            && minicpm5::CDATA_OPEN.starts_with(whole)
        {
            // Whether it is text or CDATA is not certain.
            String::new()
        } else if raw.is_empty() && self.markers.trim_newlines == TrimStyle::One {
            // The newline before the value has not arrived.
            String::new()
        } else {
            open_string(raw)
        }
    }

    /// End the call the reply stopped inside of, its JSON open.
    pub(super) fn end_cut_call(&mut self, open: OpenCall, events: &mut Vec<ToolCallEvent>) {
        let fragment = self.cut_arguments(&open);
        self.buffer.clear();
        let index = open.index;
        let arguments = open.ledger + &fragment;
        if !fragment.is_empty() {
            events.push(ToolCallEvent::CallArguments { index, fragment });
        }
        events.push(ToolCallEvent::CallEnd { index, arguments });
        self.emitted = index + 1;
    }

    /// The calls of `body`, a list of JSON objects with commas or
    /// nothing between them, whose end has not arrived.
    pub(super) fn cut_list(&self, body: &str, calls: &mut Vec<ToolCall>) -> Tail {
        let first = calls.len();
        let mut rest = body;
        let list = matches!(self.format, ToolCallFormat::JsonList(_));
        if list {
            rest = rest.trim_start();
            rest = rest.strip_prefix('[').unwrap_or(rest);
        }
        loop {
            let between = |c: char| c.is_whitespace() || ";,".contains(c);
            rest = rest.trim_start_matches(between);
            if list && calls.len() > first {
                // A second block, where nothing closes the first.
                let next = rest.strip_prefix(self.markers.open);
                rest = next.map_or(rest, |next| next.trim_start_matches(between));
            }
            if rest.is_empty() {
                return if calls.len() == first {
                    Tail::Unnamed
                } else {
                    Tail::Read
                };
            }
            if let Some(end) = json_object_end(rest) {
                let Some(call) = self.call_from_json(&rest[..end], calls.len()) else {
                    return Tail::Text;
                };
                calls.push(call);
                rest = &rest[end..];
                continue;
            }
            let read = match self.keyed_by_name() {
                true => self.keyed_call(rest),
                false => json_call(rest, self.keys()),
            };
            return match read {
                // After a call, what the list ends with.
                Err(()) if calls.len() > first => Tail::Read,
                Err(()) => Tail::Text,
                Ok(None) => Tail::Unnamed,
                Ok(Some((name, arguments, id))) => {
                    if self.known(&name) {
                        calls.push(ToolCall {
                            index: calls.len(),
                            name,
                            arguments,
                            id: id.filter(|_| self.format.calls_bring_an_id()),
                        });
                    }
                    Tail::Read
                }
            };
        }
    }

    /// [`json_call`] for `{"name": {…}}`. Upstream's reader of Apertus 1.5
    /// takes the name with its colon, the other as soon as it is a tool's.
    fn keyed_call(&self, text: &str) -> Result<Option<(String, String, Option<String>)>, ()> {
        let rest = text.strip_prefix('{').ok_or(())?.trim_start();
        if !rest.is_empty() && !rest.starts_with('"') {
            return Err(());
        }
        let (key, whole) = json_prefix(rest);
        let after = rest[key.len()..].trim_start();
        if !whole || after.is_empty() {
            let name = key.trim_matches('"');
            let named = !self.keeps_what_is_no_call() && self.known(name);
            return Ok(named.then(|| (name.to_string(), open_object(""), None)));
        }
        let value = after.strip_prefix(':').ok_or(())?.trim_start();
        let name = serde_json::from_str::<String>(key).map_err(|_| ())?;
        Ok(Some((name, open_object(json_prefix(value).0), None)))
    }

    /// Whether `body` ends before the name of its first call.
    fn unnamed_list(&self, body: &str) -> bool {
        let mut calls = Vec::new();
        self.cut_list(body, &mut calls) == Tail::Unnamed && calls.is_empty()
    }

    /// Whether `text`, which ends a reply after a call, is the start of
    /// the block's closer or of the next opener.
    pub(super) fn begins_marker(&self, text: &str) -> bool {
        let text = text.trim();
        let markers = [self.markers.open, self.markers.close];
        !text.is_empty() && markers.iter().any(|marker| marker.starts_with(text))
    }

    /// End a muse-glimmer tool channel that the reply stopped in before
    /// its invoke: the header has named the tool.
    pub(super) fn end_cut_channel(&mut self, events: &mut Vec<ToolCallEvent>) {
        let Some(name) = self.recipient.take().map(|name| self.canonical_name(name)) else {
            return;
        };
        if !self.known(&name) {
            return;
        }
        let index = self.emitted;
        events.push(ToolCallEvent::CallStart {
            index,
            name: name.clone(),
            id: None,
        });
        self.buffer.clear();
        let open = OpenCall {
            index,
            name,
            ledger: String::new(),
            started: false,
        };
        self.end_cut_call(open, events);
    }

    /// Gemma 4's one call from past its block opener, which nothing
    /// closes. `Err` is text that is no call, `Ok(None)` one without its
    /// name.
    pub(super) fn cut_gemma(&self, body: &str) -> Result<Option<(String, String)>, ()> {
        let Some(call) = body.strip_prefix(gemma::CALL_KEY) else {
            return if gemma::CALL_KEY.starts_with(body) {
                Ok(None)
            } else {
                Err(())
            };
        };
        Ok(call
            .split_once(gemma::ARGS_OPEN)
            .map(|(name, args)| (name.trim().to_string(), gemma_prefix(args))))
    }

    /// The arguments of a MiniMax-M3 invoke cut off in `interior`.
    pub(super) fn cut_m3(&self, name: &str, interior: &str) -> String {
        let schema = self
            .tools
            .get(name)
            .and_then(|tool| tool.parameters.as_ref());
        format!("{{{}", m3_members(interior, schema, false))
    }

    /// Where the call starts that `text` ends in before its tool is
    /// named, if it does, and `text` holds no call before it.
    pub(crate) fn cut_opener(&self, text: &str) -> Option<usize> {
        let open = self.markers.open;
        if self.format == ToolCallFormat::Llama3 {
            return self.unnamed_llama_call(text);
        }
        // The first one: a later one may be quoted inside a value.
        let first = match self.markers.invoke {
            Some(invoke) => text.find(open).or_else(|| text.find(invoke.open))?,
            None => text.find(open)?,
        };
        let body = text[first..].strip_prefix(open).unwrap_or(&text[first..]);
        let body = body.trim_start();
        let unnamed = match self.format {
            ToolCallFormat::Qwen25 | ToolCallFormat::JsonList(_) => self.unnamed_list(body),
            ToolCallFormat::Mistral => {
                body.is_empty()
                    || body
                        .strip_prefix('[')
                        .is_some_and(|list| self.unnamed_list(list))
            }
            ToolCallFormat::Gemma4 => self.cut_gemma(body) == Ok(None),
            // Its opener is the start of the tag that names the tool.
            ToolCallFormat::MiniCpm5 => !body.contains('>'),
            ToolCallFormat::Glm47 | ToolCallFormat::Ling3 => {
                let name = body.split('<').next().unwrap_or(body);
                !name.contains(char::is_whitespace) && "<arg_key>".starts_with(&body[name.len()..])
            }
            // These name the tool before the opener, or read the reply
            // to its end themselves.
            ToolCallFormat::GptOss
            | ToolCallFormat::Inkling
            | ToolCallFormat::Llama3
            | ToolCallFormat::Ministral3
            | ToolCallFormat::KimiK2
            | ToolCallFormat::MistralSmall32
            | ToolCallFormat::Lfm2
            | ToolCallFormat::FunctionaryV31
            | ToolCallFormat::Solar
            | ToolCallFormat::Olala
            | ToolCallFormat::FunctionaryV32
            | ToolCallFormat::MuseGlimmer => false,
            ToolCallFormat::Qwen3Coder
            | ToolCallFormat::MiniMax
            | ToolCallFormat::SeedOss
            | ToolCallFormat::K2Horizon
            | ToolCallFormat::DeepSeekV32
            | ToolCallFormat::DeepSeekV4
            | ToolCallFormat::MiniMaxM3 => {
                let invoke = self.markers.invoke.expect("these have one");
                invoke.open.starts_with(body)
                    || body
                        .strip_prefix(invoke.open)
                        .is_some_and(|name| invoke.name.end_in(name).is_none())
            }
        };
        unnamed.then_some(first)
    }
}
