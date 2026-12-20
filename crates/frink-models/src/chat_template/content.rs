//! A message's content as one string or as a list of parts, whichever the
//! template reads: llama.cpp's `messages_inp_normalizer` and the two
//! capabilities it asks (`common/chat.cpp`, `common/jinja/caps.cpp`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use minijinja::value::{Enumerator, Object, ObjectRepr, Value as JinjaValue};
use serde_json::{json, Value};

use super::py_compat::py_str;
use super::{ChatTemplate, RenderOptions};

/// The type of the part that stands for an image: its text is the
/// request's marker.
pub const MEDIA_MARKER: &str = "media_marker";

/// `concat_content_parts`: the text parts and the media markers of
/// `(type, text)` in order, a newline before a text part unless the text so
/// far is empty or ends in a marker. A part of another type is skipped.
///
/// The one join. Every wire's parts reach it, with or without an image.
pub fn join_parts<'a>(parts: impl IntoIterator<Item = (&'a str, &'a str)>) -> String {
    let mut text = String::new();
    let mut last_was_marker = false;
    for (kind, piece) in parts {
        let is_marker = kind == MEDIA_MARKER;
        if !is_marker && kind != "text" {
            continue;
        }
        if !is_marker && !last_was_marker && !text.is_empty() {
            text.push('\n');
        }
        last_was_marker = is_marker;
        text.push_str(piece);
    }
    text
}

/// `common_chat_msg::render_content`, the text of an assistant message the
/// model continues: its text parts with a blank line between them, where a
/// rendered message has a newline. Markers are left out, as upstream.
pub fn continued_text<'a>(parts: impl IntoIterator<Item = (&'a str, &'a str)>) -> String {
    let mut text = String::new();
    for (_, piece) in parts.into_iter().filter(|(kind, _)| *kind == "text") {
        if !text.is_empty() {
            text.push_str("\n\n");
        }
        text.push_str(piece);
    }
    text
}

/// The `(type, text)` of each part of a JSON content list.
fn kinds(parts: &[Value]) -> impl Iterator<Item = (&str, &str)> {
    parts.iter().map(|part| {
        let of = |key| part.get(key).and_then(Value::as_str).unwrap_or("");
        (of("type"), of("text"))
    })
}

/// [`join_parts`] over a JSON content list.
pub(super) fn join_json(parts: &[Value]) -> String {
    join_parts(kinds(parts))
}

/// What a template reads `message.content` as.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ContentShape {
    /// A string: a list is joined.
    #[default]
    Text,
    /// A list of parts: a string becomes a list of one.
    Parts,
    /// Both: content is given as it came.
    Either,
}

impl ContentShape {
    /// llama.cpp's `supports_string_content` and `supports_typed_content`,
    /// learned by rendering one user turn with each.
    ///
    /// Upstream counts a template as reading parts when it iterates the
    /// content, indexes it with a number or runs `selectattr` on it, given a
    /// string, and, where it tests `content is string`, given a list.
    /// minijinja does not say what a template did with a string, so the list
    /// alone is asked, through a part that sees its keys being read.
    /// `llama_renders` in frink-server holds the answer to llama.cpp's for
    /// every template it bundles.
    pub(super) fn of(template: &ChatTemplate, bos: Option<&str>, eos: Option<&str>) -> Self {
        const MARKER: &str = "STRING_MARKER";
        if !template.is_jinja() {
            return Self::Text;
        }
        let opts = RenderOptions {
            add_generation_prompt: true,
            bos_token: bos.map(str::to_string),
            eos_token: eos.map(str::to_string),
            ..Default::default()
        };
        let render = |content: JinjaValue| {
            let message = JinjaValue::from_iter([
                ("role".to_string(), JinjaValue::from("user")),
                ("content".to_string(), content),
            ]);
            template.render_values(JinjaValue::from(vec![message]), &opts)
        };
        let read = Arc::new(AtomicBool::new(false));
        let part = JinjaValue::from_object(WatchedPart {
            text: MARKER,
            walked: AtomicBool::new(false),
            read: Arc::clone(&read),
        });
        let parts = render(JinjaValue::from(vec![part]));
        let typed = parts.is_ok() && read.load(Ordering::Relaxed);
        let string = match render(JinjaValue::from(MARKER)) {
            Err(_) => false,
            // Iterated letter by letter, or only looked at.
            Ok(text) => !typed || text.contains(MARKER),
        };
        match (string, typed) {
            (false, true) => Self::Parts,
            (true, true) => Self::Either,
            (_, false) => Self::Text,
        }
    }

    /// Each message's content in this shape. Content holding an image is
    /// joined first whatever the shape, as `to_json_oaicompat` does.
    pub(super) fn apply(self, messages: &mut [Value]) {
        for message in messages {
            let Some(content) = message.get_mut("content") else {
                continue;
            };
            if let Value::Array(parts) = &*content {
                let media = kinds(parts).any(|(kind, _)| kind == MEDIA_MARKER);
                if media || self == Self::Text {
                    *content = Value::String(join_json(parts));
                }
            }
            if let (Self::Parts, Value::String(text)) = (self, &*content) {
                *content = json!([{"type": "text", "text": text}]);
            }
        }
    }
}

/// Messages as template values, their content lists as [`PyList`]s.
pub(super) fn as_values(messages: &[Value]) -> JinjaValue {
    let value = |(key, value): (&String, &Value)| {
        let value = match value {
            Value::Array(parts) if key == "content" => {
                let parts = parts.iter().map(JinjaValue::from_serialize).collect();
                JinjaValue::from_object(PyList(parts))
            }
            other => JinjaValue::from_serialize(other),
        };
        (key.clone(), value)
    };
    messages
        .iter()
        .map(|message| match message {
            Value::Object(fields) => JinjaValue::from_iter(fields.iter().map(value)),
            other => JinjaValue::from_serialize(other),
        })
        .collect()
}

/// A content list that becomes text as Python writes it, as llama.cpp's
/// engine does under `~` and the string filters (Spark 2.5 joins a tool
/// result with `~`, Gemma 4 trims a system turn). minijinja writes JSON
/// there, and offers no other place to say so.
#[derive(Debug)]
struct PyList(Vec<JinjaValue>);

impl Object for PyList {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Seq
    }

    fn get_value(self: &Arc<Self>, key: &JinjaValue) -> Option<JinjaValue> {
        self.0.get(key.as_usize()?).cloned()
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        Enumerator::Seq(self.0.len())
    }

    fn render(self: &Arc<Self>, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&py_str(&JinjaValue::from_dyn_object(self.clone())))
    }
}

/// The probe's one text part, which records whether a template read a key
/// of it.
///
/// Printing the list or running `tojson` on it walks the part's keys first,
/// and upstream does not count either as reading parts. A template that
/// does one of those and then reads the part too is taken for one that reads
/// a string; no template llama.cpp bundles does both.
#[derive(Debug)]
struct WatchedPart {
    text: &'static str,
    walked: AtomicBool,
    read: Arc<AtomicBool>,
}

impl Object for WatchedPart {
    fn get_value(self: &Arc<Self>, key: &JinjaValue) -> Option<JinjaValue> {
        if !self.walked.load(Ordering::Relaxed) {
            self.read.store(true, Ordering::Relaxed);
        }
        match key.as_str()? {
            "type" => Some("text".into()),
            "text" => Some(self.text.into()),
            _ => None,
        }
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        self.walked.store(true, Ordering::Relaxed);
        Enumerator::Str(&["type", "text"])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parts(texts: &[&'static str]) -> Vec<(&'static str, &'static str)> {
        let kind = |t: &str| if t == "M" { MEDIA_MARKER } else { "text" };
        texts.iter().map(|t| (kind(t), *t)).collect()
    }

    /// Sabotage: drop the `!last_was_marker` test, or the empty test; red.
    #[test]
    fn parts_join_with_newlines_but_not_around_a_marker() {
        for (given, joined) in [
            (&["a", "b"][..], "a\nb"),
            (&["a", "M", "b"], "aMb"),
            (&["M", "b", "c"], "Mb\nc"),
            (&["", "b"], "b"),
            (&["a", "", "b"], "a\n\nb"),
        ] {
            assert_eq!(join_parts(parts(given)), joined, "{given:?}");
        }
        assert_eq!(continued_text(parts(&["a", "M", "", "b"])), "a\n\n\n\nb");
    }

    /// llama.cpp's engine at the pin, on these three templates.
    ///
    /// Sabotage: drop `PyList::render`; red.
    #[test]
    fn a_content_list_becomes_text_as_python_writes_it() {
        let message = json!({"role": "user", "content": [{"type": "text", "text": "a"}]});
        for source in [
            "{{ '' ~ messages[0].content }}",
            "{{ messages[0].content | trim }}",
            "{{ messages[0].content | string }}",
        ] {
            let template = ChatTemplate::from_jinja(source).unwrap();
            let text = template.render(std::slice::from_ref(&message), &Default::default());
            assert_eq!(text.unwrap(), "[{'type': 'text', 'text': 'a'}]", "{source}");
        }
    }

    fn shape(source: &str) -> ContentShape {
        ContentShape::of(&ChatTemplate::from_jinja(source).unwrap(), None, None)
    }

    /// The four kinds of template. llama.cpp bundles none that reads a list
    /// only, so that one is held here alone.
    ///
    /// Sabotage: record without asking `walked`; the third is red.
    #[test]
    fn a_template_is_given_the_content_it_reads() {
        let each = "{% for p in messages[0].content %}{{ p.text }}{% endfor %}";
        let both = format!(
            "{{% if messages[0].content is string %}}{{{{ messages[0].content }}}}\
             {{% else %}}{each}{{% endif %}}"
        );
        assert_eq!(shape("{{ messages[0].content }}"), ContentShape::Text);
        assert_eq!(shape(each), ContentShape::Parts);
        let counts = "{{ messages[0].content | length }}{{ messages[0].content | tojson }}\
                      {{ messages[0].content }}";
        assert_eq!(shape(counts), ContentShape::Text);
        assert_eq!(shape(&both), ContentShape::Either);

        let list = json!([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]);
        let given = |shape: ContentShape, content: &Value| {
            let mut messages = [json!({"role": "user", "content": content})];
            shape.apply(&mut messages);
            messages[0]["content"].clone()
        };
        assert_eq!(given(ContentShape::Text, &list), json!("a\nb"));
        assert_eq!(given(ContentShape::Either, &list), list);
        assert_eq!(given(ContentShape::Either, &json!("a")), json!("a"));
        assert_eq!(
            given(ContentShape::Parts, &json!("a")),
            json!([{"type": "text", "text": "a"}])
        );
        let image = json!([{"type": "text", "text": "a"}, {"type": MEDIA_MARKER, "text": "M"}]);
        assert_eq!(given(ContentShape::Either, &image), json!("aM"));
    }
}
