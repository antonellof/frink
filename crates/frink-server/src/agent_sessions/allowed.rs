//! Which tool calls of a turn may run, for noticing one that ran without.

use std::collections::HashMap;

#[derive(Debug, Default)]
pub(super) struct Allowed {
    /// The tool call of each question that has no answer yet.
    asked: HashMap<String, String>,
    /// How many calls of each id may run, in this turn. A model may give two
    /// calls one id, or none.
    runs: HashMap<String, usize>,
}

impl Allowed {
    pub(super) fn asks(&mut self, key: &str, call: &str) {
        self.asked.insert(key.into(), call.into());
    }

    pub(super) fn answer(&mut self, key: &str, yes: bool) {
        if let Some(call) = self.asked.remove(key).filter(|_| yes) {
            *self.runs.entry(call).or_default() += 1;
        }
    }

    /// An error when `agent` runs a tool that nobody had allowed.
    pub(super) fn may_run(&self, agent: &str, call: &str, tool: &str) -> Result<(), String> {
        if self.runs.get(call).is_some_and(|left| *left > 0) {
            return Ok(());
        }
        Err(format!(
            "{agent} ran the tool {tool:?} without waiting for an answer"
        ))
    }

    /// The same for one that has run, which takes its yes away.
    pub(super) fn ran(&mut self, agent: &str, call: &str, tool: &str) -> Result<(), String> {
        self.may_run(agent, call, tool)?;
        if let Some(left) = self.runs.get_mut(call) {
            *left -= 1;
        }
        Ok(())
    }

    /// A yes is for its turn. None of its calls runs any more.
    pub(super) fn turn_is_over(&mut self) {
        self.asked.clear();
        self.runs.clear();
    }
}
