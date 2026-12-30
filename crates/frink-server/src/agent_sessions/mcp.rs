//! The route on which an agent's program asks before a tool runs, for one
//! that asks by calling a tool of an MCP server: JSON-RPC over HTTP, one
//! message a request (<https://modelcontextprotocol.io/specification>, its
//! "Streamable HTTP" transport).
//!
//! Whoever may use it can ask a question and learn the answer, and no more:
//! a yes comes from a page alone, by another route. It is open to a request
//! that names this machine as its host, is not from a web page, and has the
//! word that this run of the program was given in a file.

use std::convert::Infallible;
use std::sync::Arc;

use axum::{
    body::Bytes,
    extract::{Path, State},
    http::{HeaderMap, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    Json,
};
use serde_json::{json, Value};
use tokio::sync::{mpsc, oneshot};

use super::secret::Secret;
use super::session::{no, No};
use super::{guard, routes};
use crate::AppState;

/// The server's and the tool's names. The program is told both.
pub(super) const SERVER: &str = "frink";
pub(super) const TOOL: &str = "approve";
/// Carries the word of the run.
pub(super) const WORD_HEADER: &str = "x-frink-ask";
/// The revisions whose messages are read here, newest first.
const REVISIONS: &[&str] = &["2025-11-25", "2025-06-18", "2025-03-26"];

/// What the program said on the route.
#[derive(Debug, PartialEq)]
pub(super) enum Said {
    Hello {
        name: String,
        version: String,
    },
    /// It has asked which tools there are, and so knows ours.
    Listed,
    /// It wants an answer. `rpc` is its own number for the request.
    Ask {
        rpc: String,
        input: Value,
    },
    /// It does not wait for that one any more.
    Cancelled {
        rpc: String,
    },
}

pub(super) struct Call {
    pub said: Said,
    /// Takes the answer to [`Said::Ask`]. Dropped, it is an error there.
    pub reply: oneshot::Sender<String>,
}

/// The way from the route to one run of a program.
pub(super) struct Door {
    word: Secret,
    calls: mpsc::Sender<Call>,
}

impl Door {
    pub(super) fn new() -> std::io::Result<(Self, mpsc::Receiver<Call>)> {
        let (calls, heard) = mpsc::channel(8);
        let word = Secret::new()?;
        Ok((Door { word, calls }, heard))
    }

    /// For the file the program reads it from.
    pub(super) fn word(&self) -> &str {
        self.word.reveal()
    }
}

#[derive(Debug, PartialEq)]
enum Reply {
    /// A notification has none.
    Nothing,
    Now(Value),
    /// The tool's result, once there is an answer. The request's id.
    Later(Value),
}

fn read(message: &Value) -> (Option<Said>, Reply) {
    let params = &message["params"];
    let text = |value: &Value| value.as_str().unwrap_or_default().to_string();
    let method = message["method"].as_str().unwrap_or_default();
    let Some(id) = message.get("id") else {
        let cancelled = (method == "notifications/cancelled").then(|| Said::Cancelled {
            rpc: params["requestId"].to_string(),
        });
        return (cancelled, Reply::Nothing);
    };
    let result = |result: Value| Reply::Now(json!({"jsonrpc": "2.0", "id": id, "result": result}));
    match method {
        "initialize" => {
            let wanted = params["protocolVersion"].as_str();
            let known = REVISIONS.iter().find(|known| Some(**known) == wanted);
            let said = Said::Hello {
                name: text(&params["clientInfo"]["name"]),
                version: text(&params["clientInfo"]["version"]),
            };
            let answer = result(json!({
                "protocolVersion": known.unwrap_or(&REVISIONS[0]),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER, "version": env!("CARGO_PKG_VERSION")},
            }));
            (Some(said), answer)
        }
        "ping" => (None, result(json!({}))),
        "tools/list" => {
            let tool = json!({
                "name": TOOL,
                "description": "Asks the user in Frink Studio whether a tool may run.",
                "inputSchema": {"type": "object"},
            });
            (Some(Said::Listed), result(json!({"tools": [tool]})))
        }
        "tools/call" if params["name"] == TOOL => {
            let said = Said::Ask {
                rpc: id.to_string(),
                input: params["arguments"].clone(),
            };
            (Some(said), Reply::Later(id.clone()))
        }
        _ => (
            None,
            Reply::Now(error(id, -32601, "there is no such method")),
        ),
    }
}

fn error(id: &Value, code: i32, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

pub(super) async fn hear(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, No> {
    let sessions = routes::sessions(&state)?;
    guard::check_program(&sessions, &headers)?;
    let closed = || {
        no(
            StatusCode::FORBIDDEN,
            "agents_ask",
            "this is not the word of a program that runs in this session",
        )
    };
    let door = sessions.session(&id).ok().and_then(|s| s.door());
    let given = headers.get(WORD_HEADER).map_or(&b""[..], |w| w.as_bytes());
    let door = door.filter(|door| door.word.is(given)).ok_or_else(closed)?;
    let Ok(message) = serde_json::from_slice::<Value>(&body) else {
        let answer = error(&Value::Null, -32700, "this is not JSON");
        return Ok((StatusCode::BAD_REQUEST, Json(answer)).into_response());
    };
    let (said, reply) = read(&message);
    let (tx, answer) = oneshot::channel();
    if let Some(said) = said {
        let sent = door.calls.send(Call { said, reply: tx }).await;
        sent.map_err(|_| closed())?;
    }
    Ok(match reply {
        Reply::Nothing => StatusCode::ACCEPTED.into_response(),
        Reply::Now(answer) => Json(answer).into_response(),
        // As a stream, since a person answers: it shows signs of life
        // meanwhile, and no client takes it for dead.
        Reply::Later(id) => {
            let last = futures_util::stream::once(async move {
                let answer = match answer.await {
                    Ok(text) => {
                        let content = json!([{"type": "text", "text": text}]);
                        json!({"jsonrpc": "2.0", "id": id, "result": {"content": content}})
                    }
                    Err(_) => error(&id, -32000, "the session has ended, so the answer is no"),
                };
                Ok::<_, Infallible>(Event::default().event("message").data(answer.to_string()))
            });
            let alive = KeepAlive::new().interval(crate::sse::KEEPALIVE_INTERVAL);
            Sse::new(last).keep_alive(alive).into_response()
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_message_is_read_as_what_it_is() {
        let ask = |id: Option<Value>, method: &str, params: Value| {
            let mut message = json!({"jsonrpc": "2.0", "method": method, "params": params});
            if let Some(id) = id {
                message["id"] = id;
            }
            read(&message)
        };
        let client = json!({"protocolVersion": "2025-06-18",
            "clientInfo": {"name": "claude-code", "version": "1"}});
        let (said, reply) = ask(Some(json!(0)), "initialize", client);
        let (name, version) = ("claude-code".into(), "1".into());
        assert_eq!(said, Some(Said::Hello { name, version }));
        let Reply::Now(reply) = reply else { panic!() };
        assert_eq!(reply["result"]["protocolVersion"], "2025-06-18");
        let (_, reply) = ask(
            Some(json!(0)),
            "initialize",
            json!({"protocolVersion": "x"}),
        );
        let Reply::Now(reply) = reply else { panic!() };
        assert_eq!(reply["result"]["protocolVersion"], REVISIONS[0]);

        let input = json!({"tool_name": "Bash"});
        let call = |name: &str| json!({"name": name, "arguments": input});
        let (said, reply) = ask(Some(json!("a")), "tools/call", call(TOOL));
        let rpc = "\"a\"".to_string();
        assert_eq!(
            said,
            Some(Said::Ask {
                rpc: rpc.clone(),
                input: input.clone()
            })
        );
        assert_eq!(reply, Reply::Later(json!("a")));
        let (said, reply) = ask(Some(json!(1)), "tools/call", call("other"));
        assert!(said.is_none() && matches!(reply, Reply::Now(r) if r["error"]["code"] == -32601));

        let cancel = ask(None, "notifications/cancelled", json!({"requestId": "a"}));
        assert_eq!(cancel, (Some(Said::Cancelled { rpc }), Reply::Nothing));
        let other = ask(None, "notifications/initialized", Value::Null);
        assert_eq!(other, (None, Reply::Nothing));
        assert_eq!(read(&json!([1])), (None, Reply::Nothing));
    }
}
