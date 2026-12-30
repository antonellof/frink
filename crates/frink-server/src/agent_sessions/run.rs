//! A program at work: one task that owns the process, the open questions
//! and every clock.
//!
//! The answer to a question is no unless a page says yes in time. All that
//! can go wrong ends in a function that returns an error, and an error ends
//! the program with its questions unanswered, so that nothing asked for
//! runs.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use axum::http::StatusCode;
use frink_api::agents::{AgentState, AgentWhat, AnsweredBy};
use tokio::sync::{mpsc, oneshot, watch, OwnedSemaphorePermit};
use tokio::time::{sleep_until, Instant, MissedTickBehavior};

use super::ask;
use super::bounds::Bounds;
use super::history::{History, Refused};
use super::mcp::{Call, Said};
use super::process::Process;
use super::protocol::{Heard, Protocol, Question, Wire};
use super::secret::random_hex;
use super::session::{no, Command, No, Order, Session};
use super::show::in_order;
use crate::api_keys::Guest;

const STOPPED: &str = "It was stopped.";
/// Text of one kind that waits to be written.
const PIECE_BYTES: usize = 16 * 1024;
/// How often the program's own processes are looked for.
const LOOK_EVERY: Duration = Duration::from_millis(500);

pub(super) struct Run {
    pub session: Arc<Session>,
    pub history: Arc<History>,
    pub process: Process,
    pub protocol: Box<dyn Protocol>,
    pub commands: mpsc::Receiver<Command>,
    /// What the program says on the route of [`super::mcp`].
    pub calls: mpsc::Receiver<Call>,
    pub closing: watch::Receiver<bool>,
    pub bounds: Bounds,
    /// The project, canonical.
    pub folder: PathBuf,
    /// Said as soon as the program has reported in.
    pub first: Option<String>,
    pub continued: bool,
    /// Said once it has.
    pub notices: Vec<String>,
    /// Given back when the program has ended.
    pub held: (OwnedSemaphorePermit, Option<Guest>),
}

struct Open {
    id: String,
    key: String,
    asked: Instant,
}

/// What one run remembers.
struct Memory {
    began: Instant,
    open: Vec<Open>,
    /// Text not yet written: whether it is a thought, and since when.
    words: Option<(bool, String, Instant)>,
    stopping: Option<Instant>,
    /// The program's calls that wait for a [`Wire::Reply`], by their key.
    held: HashMap<String, Held>,
    /// Numbers the keys.
    calls: u64,
}

struct Held {
    /// The program's own number for it.
    rpc: String,
    /// `None` when it does not wait any more.
    reply: Option<oneshot::Sender<String>>,
}

impl Memory {
    /// Whether the program has given up on that question.
    fn is_alone(&self, open: &Open) -> bool {
        self.held.get(&open.key).is_some_and(|held| {
            let reply = held.reply.as_ref();
            reply.is_none_or(oneshot::Sender::is_closed)
        })
    }
}

type Goes<T = ()> = Result<T, String>;

impl Run {
    pub(super) async fn go(mut self) {
        let mut memory = Memory {
            began: Instant::now(),
            open: Vec::new(),
            words: None,
            stopping: None,
            held: HashMap::new(),
            calls: 0,
        };
        let mut reason = match self.talk(&mut memory).await {
            Ok(reason) | Err(reason) => reason,
        };
        // Whoever waits for an outcome hears that there is none.
        self.session.set_door(None);
        self.calls.close();
        memory.held.clear();
        self.commands.close();
        while self.commands.try_recv().is_ok() {}
        if let Err(more) = self.flush(&mut memory) {
            reason = more;
        }
        for open in std::mem::take(&mut memory.open) {
            let _ = self.add(answered(open.id, false, AnsweredBy::Ended));
        }
        let (code, stderr) = self.process.end(self.bounds.end_within).await;
        let mut run = self.session.run.lock().await;
        let ended = AgentWhat::Ended {
            reason,
            code,
            stderr,
        };
        if let Err(e) = self
            .history
            .add(ended, self.bounds.event_bytes, self.bounds.history_bytes)
        {
            tracing::warn!(
                "agent session {}: its end is not in its history: {e:?}",
                self.session.id
            );
        }
        self.session.set_state(AgentState::Ended);
        *run = None;
        drop(self.held);
    }

    /// Goes on until the program is to end, and says why.
    async fn talk(&mut self, memory: &mut Memory) -> Goes<String> {
        let first = self.first.clone().unwrap_or_default();
        self.add(AgentWhat::User { text: first })?;
        let opening = self.protocol.open();
        self.send(memory, opening).await?;
        let mut pages = self.session.pages.subscribe();
        let mut look = tokio::time::interval(LOOK_EVERY);
        look.set_missed_tick_behavior(MissedTickBehavior::Delay);
        loop {
            self.look_at_the_clock(memory).await?;
            let wake = self.wake(memory);
            tokio::select! {
                said = self.process.next() => match said {
                    Some(line) => {
                        let heard = line.and_then(|line| self.protocol.hear(&line));
                        for heard in heard.map_err(|e| format!("The program was ended: {e}."))? {
                            self.take(memory, heard).await?;
                        }
                    }
                    None if memory.stopping.is_some() => return Ok(STOPPED.into()),
                    None => return Ok("The program ended by itself.".into()),
                },
                Some(call) = self.calls.recv() => self.called(memory, call).await?,
                Some((order, reply)) = self.commands.recv() => {
                    let (outcome, end) = self.obey(memory, order).await?;
                    let _ = reply.send(outcome);
                    if let Some(reason) = end {
                        return Ok(reason);
                    }
                }
                () = is_set(&mut self.closing) => {
                    return Ok("The server was stopped.".into());
                }
                _ = look.tick() => self.process.look(),
                // Both move a question's end.
                _ = pages.changed() => {}
                () = sleep_until(wake) => {}
            }
        }
    }

    async fn called(&mut self, memory: &mut Memory, call: Call) -> Goes {
        if let Said::Cancelled { rpc } = &call.said {
            let theirs = memory.held.values_mut().filter(|held| held.rpc == *rpc);
            theirs.for_each(|held| held.reply = None);
            return Ok(());
        }
        memory.calls += 1;
        let key = format!("call-{}", memory.calls);
        if let Said::Ask { rpc, .. } = &call.said {
            let (rpc, reply) = (rpc.clone(), Some(call.reply));
            memory.held.insert(key.clone(), Held { rpc, reply });
        }
        let heard = self.protocol.called(&key, call.said);
        for heard in heard.map_err(|e| format!("The program was ended: {e}."))? {
            self.take(memory, heard).await?;
        }
        Ok(())
    }

    /// When a question is answered no, and why.
    fn end_of(&self, memory: &Memory, open: &Open) -> (Instant, AnsweredBy) {
        if memory.is_alone(open) {
            return (open.asked, AnsweredBy::Ended);
        }
        let late = open.asked + self.bounds.answer_within;
        let pages = *self.session.pages.borrow();
        if pages.open == 0 {
            let alone = pages.left.max(open.asked) + self.bounds.page_within;
            if alone < late {
                return (alone, AnsweredBy::NoPage);
            }
        }
        (late, AnsweredBy::Timeout)
    }

    fn wake(&self, memory: &Memory) -> Instant {
        let words = memory.words.as_ref();
        let words = words.map(|(_, _, since)| *since + self.bounds.flush_every);
        let ready = (self.session.state() == AgentState::Starting)
            .then(|| memory.began + self.bounds.ready_within);
        let stop = memory.stopping.map(|at| at + self.bounds.stop_within);
        let asks = memory.open.iter().map(|open| self.end_of(memory, open).0);
        let next = asks.chain([words, ready, stop].into_iter().flatten()).min();
        next.unwrap_or_else(|| Instant::now() + self.bounds.answer_within)
    }

    async fn look_at_the_clock(&mut self, memory: &mut Memory) -> Goes {
        let now = Instant::now();
        let since = memory.words.as_ref().map(|(_, _, since)| *since);
        if since.is_some_and(|since| since + self.bounds.flush_every <= now) {
            self.flush(memory)?;
        }
        let state = self.session.state();
        if state == AgentState::Starting && memory.began + self.bounds.ready_within <= now {
            return Err(format!(
                "The program was ended: it had not reported in after {} seconds.",
                self.bounds.ready_within.as_secs()
            ));
        }
        if memory
            .stopping
            .is_some_and(|at| at + self.bounds.stop_within <= now)
        {
            return Err("The program was ended: it did not stop when it was asked to.".into());
        }
        while let Some((i, by)) = memory.open.iter().enumerate().find_map(|(i, open)| {
            let (end, by) = self.end_of(memory, open);
            (end <= now).then_some((i, by))
        }) {
            self.answer(memory, i, false, by).await?;
        }
        Ok(())
    }

    async fn take(&mut self, memory: &mut Memory, heard: Heard) -> Goes {
        let (thought, text) = match heard {
            Heard::Text(text) => (false, text),
            Heard::Thought(text) => (true, text),
            Heard::Child(pid) => {
                self.process.told_of(pid);
                return Ok(());
            }
            other => {
                self.flush(memory)?;
                return self.take_whole(memory, other).await;
            }
        };
        if memory
            .words
            .as_ref()
            .is_some_and(|(was, ..)| *was != thought)
        {
            self.flush(memory)?;
        }
        let (_, words, _) = memory
            .words
            .get_or_insert_with(|| (thought, String::new(), Instant::now()));
        words.push_str(&text);
        if words.len() >= PIECE_BYTES {
            self.flush(memory)?;
        }
        Ok(())
    }

    async fn take_whole(&mut self, memory: &mut Memory, heard: Heard) -> Goes {
        match heard {
            Heard::Text(_) | Heard::Thought(_) | Heard::Child(_) => {}
            Heard::Send(wire) => self.send(memory, vec![wire]).await?,
            Heard::Over => return Err(STOPPED.into()),
            Heard::Ready { resume } => {
                let kept = self.session.set_resume(resume);
                kept.map_err(|e| format!("The session cannot be written: {e}."))?;
                let continued = self.continued;
                self.add(AgentWhat::Started { continued })?;
                for text in std::mem::take(&mut self.notices) {
                    self.add(AgentWhat::Notice { text })?;
                }
                self.session.set_state(AgentState::Idle);
                if let Some(text) = self.first.take() {
                    self.say(memory, &text).await?;
                }
            }
            Heard::ToolStarted { call, tool, input } => {
                let input = ask::shown(&input);
                let bytes = input.len();
                let tool = in_order(&tool);
                let started = |input| AgentWhat::ToolStarted {
                    call: call.clone(),
                    tool: tool.clone(),
                    input,
                };
                if !self.fits(started(input))? {
                    self.add(started(format!("({bytes} bytes, too long to be kept)")))?;
                }
            }
            Heard::ToolEnded {
                call,
                output,
                failed,
            } => {
                let bytes = output.len();
                let ended = |output| AgentWhat::ToolEnded {
                    call: call.clone(),
                    output,
                    failed,
                };
                if !self.fits(ended(output))? {
                    self.add(ended(format!("({bytes} bytes, too long to be kept)")))?;
                }
            }
            Heard::Asks(question) => self.ask(memory, question).await?,
            Heard::Notice(text) => self.add(AgentWhat::Notice { text })?,
            Heard::TurnEnded { stopped } => {
                while !memory.open.is_empty() {
                    self.answer(memory, 0, false, AnsweredBy::Ended).await?;
                }
                memory.stopping = None;
                self.add(AgentWhat::TurnEnded { stopped })?;
                self.session.set_state(AgentState::Idle);
            }
        }
        Ok(())
    }

    async fn ask(&mut self, memory: &mut Memory, question: Question) -> Goes {
        if memory.stopping.is_some() {
            let answer = self.protocol.answer(&question.key, false);
            return self.send(memory, answer).await;
        }
        if !ask::needs_answer(&self.folder, &question) {
            let answer = self.protocol.answer(&question.key, true);
            return self.send(memory, answer).await;
        }
        let id = random_hex(16).map_err(|e| format!("No random number for a question: {e}."))?;
        let ask = ask::card(id.clone(), &self.folder, &question);
        let tool = ask.tool.clone();
        if !self.fits(AgentWhat::Asked { ask })? {
            self.add(AgentWhat::Notice {
                text: format!(
                    "The agent asked to use {tool} with more than can be shown whole (the most is \
                     {} bytes), so the answer was no.",
                    self.bounds.event_bytes
                ),
            })?;
            let answer = self.protocol.answer(&question.key, false);
            return self.send(memory, answer).await;
        }
        memory.open.push(Open {
            id,
            key: question.key,
            asked: Instant::now(),
        });
        self.session.set_state(AgentState::Waiting);
        Ok(())
    }

    /// Answers the open question number `i`. It is written down first: what
    /// is not in the history does not run.
    async fn answer(&mut self, memory: &mut Memory, i: usize, yes: bool, by: AnsweredBy) -> Goes {
        let open = memory.open.remove(i);
        self.add(answered(open.id, yes, by))?;
        let answer = self.protocol.answer(&open.key, yes);
        self.send(memory, answer).await?;
        if memory.open.is_empty() {
            self.session.set_state(AgentState::Working);
        }
        Ok(())
    }

    /// The outcome for who gave the order, and why the program is to end
    /// when it is.
    async fn obey(
        &mut self,
        memory: &mut Memory,
        order: Order,
    ) -> Goes<(Result<(), No>, Option<String>)> {
        // An answer that comes with the end of its time comes too late.
        self.look_at_the_clock(memory).await?;
        let state = self.session.state();
        let conflict = |kind, why: &str| Ok((Err(no(StatusCode::CONFLICT, kind, why)), None));
        match order {
            Order::Say(text) => {
                if state != AgentState::Idle {
                    return conflict(
                        "agents_busy",
                        "the agent is at work. Wait for the end of its turn, or stop it",
                    );
                }
                self.add(AgentWhat::User { text: text.clone() })?;
                self.say(memory, &text).await?;
            }
            Order::Answer(given) => {
                let Some(i) = memory.open.iter().position(|open| open.id == given.ask) else {
                    return conflict(
                        "agents_ask_over",
                        "this question is not open: it was answered, or its time is over",
                    );
                };
                self.answer(memory, i, given.yes, AnsweredBy::User).await?;
            }
            Order::Stop => {
                let working = matches!(state, AgentState::Working | AgentState::Waiting);
                if !working || memory.stopping.is_some() {
                    return Ok((Ok(()), Some(STOPPED.into())));
                }
                while !memory.open.is_empty() {
                    self.answer(memory, 0, false, AnsweredBy::Stopped).await?;
                }
                memory.stopping = Some(Instant::now());
                let stop = self.protocol.stop();
                self.send(memory, stop).await?;
            }
        }
        Ok((Ok(()), None))
    }

    async fn say(&mut self, memory: &mut Memory, text: &str) -> Goes {
        let said = self.protocol.say(text);
        self.send(memory, said).await?;
        self.session.set_state(AgentState::Working);
        Ok(())
    }

    async fn send(&mut self, memory: &mut Memory, wires: Vec<Wire>) -> Goes {
        for wire in wires {
            match wire {
                Wire::Line(line) => {
                    let sent = self.process.send(&line).await;
                    sent.map_err(|e| format!("The program was ended: {e}."))?;
                }
                Wire::Reply { key, text } => {
                    // It may have gone meanwhile, and then runs nothing.
                    let held = memory.held.remove(&key).and_then(|held| held.reply);
                    held.map(|reply| reply.send(text));
                }
                Wire::Interrupt => self.process.interrupt(),
            }
        }
        Ok(())
    }

    fn flush(&self, memory: &mut Memory) -> Goes {
        match memory.words.take() {
            Some((true, text, _)) => self.add(AgentWhat::Thought { text }),
            Some((false, text, _)) => self.add(AgentWhat::Text { text }),
            None => Ok(()),
        }
    }

    /// Writes an event, or says that it is too long.
    fn fits(&self, what: AgentWhat) -> Goes<bool> {
        match self
            .history
            .add(what, self.bounds.event_bytes, self.bounds.history_bytes)
        {
            Ok(()) => Ok(true),
            Err(Refused::TooLong(_)) => Ok(false),
            Err(Refused::Over(why)) => Err(format!("The program was ended: {why}.")),
        }
    }

    fn add(&self, what: AgentWhat) -> Goes {
        if self.fits(what)? {
            return Ok(());
        }
        Err(format!(
            "The program was ended: something it said takes more than {} bytes, the most this \
             server keeps of one event.",
            self.bounds.event_bytes
        ))
    }
}

/// Waits until it is true, or nobody is left to say so.
pub(super) async fn is_set(flag: &mut watch::Receiver<bool>) {
    let _ = flag.wait_for(|set| *set).await;
}

fn answered(ask: String, yes: bool, by: AnsweredBy) -> AgentWhat {
    AgentWhat::Answered { ask, yes, by }
}
