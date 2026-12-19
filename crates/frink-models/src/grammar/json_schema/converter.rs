//! `common_schema_converter`: the rule table, and `visit`'s emission half.
//!
//! [`super::branch`] decides *which* branch a schema takes; this module
//! emits the GBNF for it. Splitting the two is what lets the branch
//! conditions be read twice -- once to dispatch, once to refuse the
//! keywords no branch used -- without a second copy of the conditions.

use super::branch::{select, Branch};
use super::error::{at, SchemaError};
use super::pattern::PatternCompiler;
use super::primitives::{
    build_repetition, builtin, escape_in_range, format_literal, is_reserved_name, primitive,
    BuiltinRule, SPACE_RULE,
};
use super::refs::ref_rule_name;
use super::value::JsonValue;
use crate::grammar::parser::MAX_NESTING;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::Arc;

/// `INVALID_RULE_CHARS_RE`: every run of characters a GBNF rule name
/// cannot contain becomes one `-`.
pub(super) fn collapse_invalid(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut in_run = false;
    for c in name.chars() {
        if c.is_ascii_alphanumeric() || c == '-' {
            out.push(c);
            in_run = false;
        } else if !in_run {
            out.push('-');
            in_run = true;
        }
    }
    out
}

/// How large the grammar of one request has become
/// ([`super::GrammarBuilder::size`]).
///
/// A schema's grammar can be far larger than the schema: a list of types
/// is converted once per type, so nested lists double it at every level
/// (#939). llama.cpp has no limit here.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GrammarSize {
    /// Schemas converted, each as often as it was.
    nodes: usize,
    /// Bytes of the rules.
    text: usize,
}

impl GrammarSize {
    pub const MAX_NODES: usize = 20_000;
    pub const MAX_TEXT: usize = 16 << 20;
    /// Schemas inside one another, a `$ref` counting as what it points at.
    /// The conversion recurses, on a server thread of 2 MiB of stack. JSON
    /// itself is read to 128 levels, so only a chain of `$ref`s gets here.
    pub const MAX_DEPTH: usize = 256;

    /// Counts one more schema, whose rules are yet to come.
    pub fn node(&mut self) -> Result<(), SchemaError> {
        self.nodes += 1;
        self.check()
    }

    /// Whether it is still within the limits.
    pub fn check(&self) -> Result<(), SchemaError> {
        if self.nodes > Self::MAX_NODES || self.text > Self::MAX_TEXT {
            return Err(SchemaError::TooLarge {
                why: format!(
                    "at most {} schemas and {} MiB of rules in one request. A \"type\" that lists \
                     several types is converted once for each, with all that is nested in it",
                    Self::MAX_NODES,
                    Self::MAX_TEXT >> 20
                ),
            });
        }
        Ok(())
    }

    /// Counts a rule.
    pub fn rule(&mut self, name: &str, body: &str) {
        self.text += name.len() + body.len();
    }
}

/// The rule table under construction.
pub(super) struct Converter {
    /// A `BTreeMap` because upstream's is a `std::map`, and
    /// `format_grammar` emits it in iteration order: the grammar text is
    /// sorted by rule name.
    rules: BTreeMap<String, String>,
    refs: HashMap<String, Arc<JsonValue>>,
    resolving: HashSet<String>,
    pub(super) size: GrammarSize,
    /// Schemas being converted, one inside the other.
    depth: usize,
    suffixes: HashMap<String, Suffixes>,
}

/// The numbered names one rule name has given out, so that the search for
/// the lowest free one does not start over: property names in Chinese, say,
/// all collapse to the same rule name.
#[derive(Default)]
struct Suffixes {
    /// Every number below this is taken,
    next: u32,
    /// by the rule with this body; the lowest, if several have it.
    bodies: HashMap<String, u32>,
}

impl Converter {
    pub(super) fn new(refs: HashMap<String, Arc<JsonValue>>) -> Self {
        let mut rules = BTreeMap::new();
        rules.insert("space".to_string(), SPACE_RULE.to_string());
        Converter {
            rules,
            refs,
            resolving: HashSet::new(),
            size: GrammarSize::default(),
            depth: 0,
            suffixes: HashMap::new(),
        }
    }

    /// Fold another document's `$ref` table in, for a builder that
    /// compiles several schemas into ONE grammar
    /// ([`super::GrammarBuilder`]).
    ///
    /// A pointer that two documents spell the same way and mean
    /// differently is refused: the rule name is derived from the pointer,
    /// so keeping the first silently compiles the second tool's arguments
    /// against the first tool's definition.
    pub(super) fn add_refs(
        &mut self,
        refs: HashMap<String, Arc<JsonValue>>,
    ) -> Result<(), SchemaError> {
        for (pointer, target) in refs {
            match self.refs.get(&pointer) {
                Some(existing) if *existing != target => {
                    return Err(SchemaError::RefCollision { pointer });
                }
                Some(_) => {}
                None => {
                    self.refs.insert(pointer, target);
                }
            }
        }
        Ok(())
    }

    /// Whether a rule of this exact name has been emitted.
    pub(super) fn has_rule(&self, name: &str) -> bool {
        self.rules.contains_key(name)
    }

    /// [`Self::insert_rule`], refused where the rules become too large.
    pub(super) fn add_rule(&mut self, name: &str, rule: &str) -> Result<String, SchemaError> {
        let name = self.insert_rule(name, rule);
        self.size.check()?;
        Ok(name)
    }

    /// `_add_rule`. A name already bound to a *different* body gets the
    /// lowest numeric suffix that is free or already holds this same body.
    pub(super) fn insert_rule(&mut self, name: &str, rule: &str) -> String {
        let esc = collapse_invalid(name);
        self.size.rule(&esc, rule);
        match self.rules.get(&esc) {
            None => {
                self.rules.insert(esc.clone(), rule.to_string());
                return esc;
            }
            Some(existing) if existing == rule => return esc,
            Some(_) => {}
        }
        let taken = self.suffixes.entry(esc.clone()).or_default();
        if let Some(i) = taken.bodies.get(rule) {
            return format!("{esc}{i}");
        }
        loop {
            let key = format!("{esc}{}", taken.next);
            match self.rules.get(&key) {
                None => {
                    self.rules.insert(key.clone(), rule.to_string());
                    return key;
                }
                Some(existing) if existing == rule => return key,
                Some(existing) => {
                    taken.bodies.entry(existing.clone()).or_insert(taken.next);
                    taken.next += 1;
                }
            }
        }
    }

    /// `_add_primitive`: add the rule, then every builtin its body names.
    fn add_primitive(&mut self, name: &str, rule: &BuiltinRule) -> Result<String, SchemaError> {
        let n = self.add_rule(name, rule.content)?;
        for dep in rule.deps {
            if !self.rules.contains_key(*dep) {
                // Every name in a `deps` list is a key of one of the two
                // builtin tables; `primitives::builtin` is total over them.
                if let Some(dep_rule) = builtin(dep) {
                    self.add_primitive(dep, dep_rule)?;
                }
            }
        }
        Ok(n)
    }

    /// `format_grammar`.
    pub(super) fn finish(self) -> String {
        let mut out = String::new();
        for (name, rule) in &self.rules {
            let _ = writeln!(out, "{name} ::= {rule}");
        }
        out
    }

    /// `visit`.
    pub(super) fn visit(&mut self, schema: &JsonValue, name: &str) -> Result<String, SchemaError> {
        self.visit_as(schema, None, name)
    }

    /// `visit` of `schema` with `one_type` as its `"type"`.
    fn visit_as(
        &mut self,
        schema: &JsonValue,
        one_type: Option<&JsonValue>,
        name: &str,
    ) -> Result<String, SchemaError> {
        self.size.node()?;
        if self.depth == GrammarSize::MAX_DEPTH {
            return Err(SchemaError::TooLarge {
                why: format!(
                    "at most {} schemas may stand in one another, \"$ref\"s followed",
                    GrammarSize::MAX_DEPTH
                ),
            });
        }
        self.depth += 1;
        let rule = self.convert(schema, one_type, name);
        self.depth -= 1;
        rule
    }

    fn convert(
        &mut self,
        schema: &JsonValue,
        one_type: Option<&JsonValue>,
        name: &str,
    ) -> Result<String, SchemaError> {
        let obj = schema.as_object().ok_or_else(|| SchemaError::NotAnObject {
            at: at(name),
            kind: schema.kind(),
        })?;
        let selection = select(obj, one_type, name)?;
        selection.check_unconsumed(obj, name)?;

        let rule_name = if is_reserved_name(name) {
            format!("{name}-")
        } else if name.is_empty() {
            "root".to_string()
        } else {
            name.to_string()
        };

        match selection.branch {
            Branch::Ref(reference) => {
                let target = self.resolve_ref(reference)?;
                self.add_rule(&rule_name, &target)
            }
            Branch::Union(alts) => {
                let body = self.union_rule(name, alts.iter().map(|alt| (alt, None)))?;
                self.add_rule(&rule_name, &body)
            }
            Branch::TypeUnion(types) => {
                let body = self.union_rule(name, types.iter().map(|t| (schema, Some(t))))?;
                self.add_rule(&rule_name, &body)
            }
            Branch::Const(value) => {
                let body = format_literal(&value.dump());
                self.add_rule(&rule_name, &body)
            }
            Branch::Enum(values) => {
                let alts: Vec<String> = values.iter().map(|v| format_literal(&v.dump())).collect();
                let body = format!("({})", alts.join(" | "));
                self.add_rule(&rule_name, &body)
            }
            Branch::Object {
                properties,
                required,
                additional,
            } => {
                let body = self.object_rule(properties, &required, name, additional)?;
                self.add_rule(&rule_name, &body)
            }
            Branch::Tuple(items) => {
                let mut body = String::from("\"[\" space ");
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        body.push_str(" \",\" space ");
                    }
                    let sub = self.visit(item, &child_name(name, &format!("tuple-{i}")))?;
                    body.push_str(&sub);
                }
                body.push_str(" space \"]\"");
                self.add_rule(&rule_name, &body)
            }
            Branch::List { items, min, max } => {
                let item_rule = self.visit(items, &child_name(name, "item"))?;
                let body = format!(
                    "\"[\" space {} space \"]\"",
                    build_repetition(&item_rule, min, max, "\",\" space")
                );
                self.add_rule(&rule_name, &body)
            }
            Branch::Pattern(pattern) => PatternCompiler::compile(self, pattern, &rule_name),
            Branch::Uuid { format } => {
                let target = if rule_name == "root" { "root" } else { format };
                // `uuid` is a primitive with no dependencies, so the rule
                // name is free to be `uuid3` while the body stays the same.
                let uuid = primitive("uuid").ok_or(SchemaError::Internal(
                    "a builtin rule vanished from its table",
                ))?;
                self.add_primitive(target, uuid)
            }
            Branch::StringFormat { format } => {
                let prim_name = format!("{format}-string");
                let rule = builtin(&prim_name).ok_or(SchemaError::Internal(
                    "a builtin rule vanished from its table",
                ))?;
                let target = self.add_primitive(&prim_name, rule)?;
                self.add_rule(&rule_name, &target)
            }
            Branch::BoundedString { min, max } => {
                let char_rule = self.add_primitive_named("char")?;
                let body = format!(
                    "\"\\\"\" {} \"\\\"\"",
                    build_repetition(&char_rule, min, max, "")
                );
                self.add_rule(&rule_name, &body)
            }
            Branch::ObjectPrimitive => {
                let target = self.add_primitive_named("object")?;
                self.add_rule(&rule_name, &target)
            }
            Branch::ValuePrimitive => {
                let target = self.add_primitive_named("value")?;
                self.add_rule(&rule_name, &target)
            }
            Branch::Primitive(type_name) => {
                let target = if rule_name == "root" {
                    "root"
                } else {
                    type_name
                };
                let rule = primitive(type_name).ok_or(SchemaError::Internal(
                    "a builtin rule vanished from its table",
                ))?;
                self.add_primitive(target, rule)
            }
        }
    }

    /// `_add_primitive` for a builtin referred to by its own name.
    fn add_primitive_named(&mut self, name: &str) -> Result<String, SchemaError> {
        match primitive(name) {
            Some(rule) => self.add_primitive(name, rule),
            // Unreachable: every caller passes a `PRIMITIVE_RULES` key.
            None => Ok(name.to_string()),
        }
    }

    /// `_generate_union_rule`.
    fn union_rule<'a>(
        &mut self,
        name: &str,
        alts: impl Iterator<Item = (&'a JsonValue, Option<&'a JsonValue>)>,
    ) -> Result<String, SchemaError> {
        let mut rules = Vec::new();
        for (i, (alt, one_type)) in alts.enumerate() {
            let sub_name = if name.is_empty() {
                format!("alternative-{i}")
            } else {
                format!("{name}-{i}")
            };
            rules.push(self.visit_as(alt, one_type, &sub_name)?);
        }
        Ok(rules.join(" | "))
    }

    /// `_resolve_ref`. The "currently resolving" set is what stops a
    /// recursive schema from expanding forever: the inner sighting of the
    /// ref returns the name the outer one is about to define.
    fn resolve_ref(&mut self, reference: &str) -> Result<String, SchemaError> {
        let mut ref_name = ref_rule_name(reference);
        if !self.rules.contains_key(&ref_name) && !self.resolving.contains(reference) {
            self.resolving.insert(reference.to_string());
            let resolved =
                self.refs
                    .get(reference)
                    .cloned()
                    .ok_or_else(|| SchemaError::UnsupportedRef {
                        reference: reference.to_string(),
                    })?;
            let visited = self.visit(&resolved, &ref_name);
            self.resolving.remove(reference);
            ref_name = visited?;
        }
        Ok(ref_name)
    }

    /// `_build_object_rule`.
    fn object_rule(
        &mut self,
        properties: &[(String, JsonValue)],
        required: &[String],
        name: &str,
        additional: Option<&JsonValue>,
    ) -> Result<String, SchemaError> {
        let mut required_props: Vec<String> = Vec::new();
        let mut optional_props: Vec<String> = Vec::new();
        let mut kv_rule_names: HashMap<String, String> = HashMap::new();
        let mut prop_names: Vec<String> = Vec::new();
        let required: HashSet<&str> = required.iter().map(String::as_str).collect();

        for (prop_name, prop_schema) in properties {
            let prop_rule = self.visit(prop_schema, &child_name(name, prop_name))?;
            let kv = self.add_rule(
                &child_name(name, &format!("{prop_name}-kv")),
                &format!(
                    "{} space \":\" space {prop_rule}",
                    format_literal(&JsonValue::String(prop_name.clone()).dump())
                ),
            )?;
            kv_rule_names.insert(prop_name.clone(), kv);
            if required.contains(prop_name.as_str()) {
                required_props.push(prop_name.clone());
            } else {
                optional_props.push(prop_name.clone());
            }
            prop_names.push(prop_name.clone());
        }

        let open_tail =
            matches!(additional, Some(v) if v.as_bool() == Some(true) || v.as_object().is_some());
        if open_tail {
            let sub_name = child_name(name, "additional");
            let value_rule = match additional {
                Some(v) if v.as_object().is_some() => {
                    self.visit(v, &format!("{sub_name}-value"))?
                }
                _ => self.add_primitive_named("value")?,
            };
            let key_rule = if prop_names.is_empty() {
                self.add_primitive_named("string")?
            } else {
                let body = self.not_strings(&prop_names)?;
                self.add_rule(&format!("{sub_name}-k"), &body)?
            };
            let kv_rule = self.add_rule(
                &format!("{sub_name}-kv"),
                &format!("{key_rule} \":\" space {value_rule}"),
            )?;
            kv_rule_names.insert("*".to_string(), kv_rule);
            optional_props.push("*".to_string());
        }

        if required_props.is_empty() && optional_props.is_empty() {
            return Ok("\"{\" space \"}\"".to_string());
        }
        let mut rule = String::from("\"{\" space ");
        for (i, key) in required_props.iter().enumerate() {
            if i > 0 {
                rule.push_str(" \",\" space ");
            }
            rule.push_str(kv_rule_names.get(key).map(String::as_str).unwrap_or(""));
        }

        if !optional_props.is_empty() {
            rule.push_str(" (");
            if !required_props.is_empty() {
                rule.push_str(" \",\" space ( ");
            }
            let starts = self.optional_chain(name, &optional_props, &kv_rule_names)?;
            rule.push_str(&starts.join(" | "));
            if !required_props.is_empty() {
                rule.push_str(" )");
            }
            rule.push_str(" )?");
        }

        rule.push_str(" space \"}\"");
        Ok(rule)
    }

    /// `get_recursive_refs`: the chain of `<k>-rest` rules that lets the
    /// optional properties appear in declaration order, each one optional.
    ///
    /// Upstream recurses once per property, and again from each of them.
    /// Here every `-rest` rule is written once, from the last property
    /// back; the rules and their names are upstream's. Returns what each
    /// property starts the object with.
    fn optional_chain(
        &mut self,
        name: &str,
        ks: &[String],
        kv_rule_names: &HashMap<String, String>,
    ) -> Result<Vec<String>, SchemaError> {
        let mut starts = Vec::with_capacity(ks.len());
        // What follows the property: nothing, or its `-rest` rule.
        let mut rest = String::new();
        for (i, k) in ks.iter().enumerate().rev() {
            let kv_rule_name = kv_rule_names.get(k).map(String::as_str).unwrap_or("");
            let comma_ref = format!("( \",\" space {kv_rule_name} )");
            starts.push(if k == "*" {
                format!("{kv_rule_name} {comma_ref}*{rest}")
            } else {
                format!("{kv_rule_name}{rest}")
            });
            if let Some(before) = i.checked_sub(1).map(|b| &ks[b]) {
                let many = if k == "*" { "*" } else { "?" };
                let body = format!("{comma_ref}{many}{rest}");
                let rest_name = child_name(name, &format!("{before}-rest"));
                rest = format!(" {}", self.add_rule(&rest_name, &body)?);
            }
        }
        starts.reverse();
        Ok(starts)
    }

    /// `_not_strings`: a JSON string that is none of `strings`, used as
    /// the key rule for the additional-properties tail so a declared
    /// property cannot be smuggled in through it.
    ///
    /// The trie is keyed on `char`, not on `u8` as upstream's is, so a
    /// non-ASCII property name yields codepoint classes rather than lone
    /// UTF-8 bytes. Its nodes stand in a list, and the walk keeps its own
    /// stack: a name is as long as the client likes.
    fn not_strings(&mut self, strings: &[String]) -> Result<String, SchemaError> {
        #[derive(Default)]
        struct TrieNode {
            children: BTreeMap<char, usize>,
            is_end: bool,
        }

        let mut trie = vec![TrieNode::default()];
        for s in strings {
            // One group stands in the other for each character.
            if s.chars().nth(MAX_NESTING).is_some() {
                let start: String = s.chars().take(40).collect();
                return Err(SchemaError::TooLarge {
                    why: format!(
                        "the property {start:?}... has a name of more than {MAX_NESTING} \
                         characters, beside \"additionalProperties\" that are not false"
                    ),
                });
            }
            let mut at = 0;
            for c in s.chars() {
                let new = trie.len();
                at = *trie[at].children.entry(c).or_insert(new);
                if at == new {
                    trie.push(TrieNode::default());
                }
            }
            trie[at].is_end = true;
        }
        let char_rule = self.add_primitive_named("char")?;

        let mut out = String::from("[\"] ( ");
        // The nodes whose children are being written, with the first
        // characters written so far.
        let mut open = Vec::new();
        if !trie[0].children.is_empty() {
            open.push((trie[0].children.iter(), String::new()));
        }
        while let Some((children, rejects)) = open.last_mut() {
            let Some((c, child)) = children.next() else {
                let _ = write!(out, " | [^\"{rejects}] {char_rule}*");
                open.pop();
                if !open.is_empty() {
                    out.push(')');
                }
                continue;
            };
            if !rejects.is_empty() {
                out.push_str(" | ");
            }
            escape_in_range(*c, rejects);
            out.push('[');
            escape_in_range(*c, &mut out);
            out.push(']');
            let child = &trie[*child];
            if !child.children.is_empty() {
                out.push_str(" (");
                open.push((child.children.iter(), String::new()));
            } else if child.is_end {
                let _ = write!(out, " {char_rule}+");
            }
        }
        out.push_str(" )");
        if !trie[0].is_end {
            out.push('?');
        }
        out.push_str(" [\"]");
        Ok(out)
    }
}

/// `name + (name.empty() ? "" : "-") + suffix`.
fn child_name(name: &str, suffix: &str) -> String {
    if name.is_empty() {
        suffix.to_string()
    } else {
        format!("{name}-{suffix}")
    }
}
