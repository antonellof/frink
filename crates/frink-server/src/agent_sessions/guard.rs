//! Who may use the routes: a page of ours, on this machine, that was given
//! the link the server printed.
//!
//! Three checks, each for a stranger the others let through. `Host` stops a
//! site whose name was pointed at this machine: its pages count as the same
//! origin and could read answers. `Origin` stops another site's page, whose
//! browser sends requests here by itself. The secret stops everything else
//! that can open a port on this machine, the agent included. When the server
//! has an API key it is wanted as well, by the layer around all routes.

use std::net::SocketAddr;
use std::sync::Arc;

use axum::{
    body::Body,
    extract::State,
    http::{header, HeaderMap, Method, Request, StatusCode},
    middleware::Next,
    response::Response,
};
use frink_api::agents::AGENT_SECRET_HEADER;

use super::session::{no, No};
use super::AgentSessions;
use crate::{admin::json_error, AppState};

/// Where Studio's own development server puts it.
const STUDIO: &[&str] = &["http://localhost:5173", "http://127.0.0.1:5173"];

/// The origins a page may have: Studio's usual ones, and those on this
/// machine that `FRINK_CORS_ORIGINS` names. That variable also opens the
/// model's routes to other sites, which is no reason to let them run
/// programs or to send them the secret.
pub(super) fn origins(cors: Option<&str>) -> Result<Vec<String>, String> {
    let named = match cors {
        None => Vec::new(),
        Some(spec) => crate::security::parse_cors_origins(spec)?,
    };
    let named = named
        .iter()
        .filter_map(|o| o.to_str().ok().map(str::to_string))
        .filter(|origin| is_here(origin));
    Ok(named.chain(STUDIO.iter().map(|o| o.to_string())).collect())
}

/// Whether `origin` is on this machine, and is nothing but an origin.
fn is_here(origin: &str) -> bool {
    let rest = origin
        .strip_prefix("http://")
        .or_else(|| origin.strip_prefix("https://"));
    let Some(rest) = rest else { return false };
    let host = match rest.rsplit_once(':') {
        Some((host, port)) if port.parse::<u16>().is_ok() => host,
        _ => rest,
    };
    let v4 = |host: &str| {
        host.parse::<std::net::Ipv4Addr>()
            .is_ok_and(|ip| ip.is_loopback())
    };
    host == "localhost" || host == "[::1]" || v4(host)
}

/// For the route of [`super::mcp`]: a program on this machine, and no page,
/// not even one of ours.
pub(super) fn check_program(sessions: &AgentSessions, headers: &HeaderMap) -> Result<(), No> {
    let text = |name| headers.get(name).map(|v| v.to_str().unwrap_or_default());
    let host = text(header::HOST).unwrap_or_default();
    let refusal = if !sessions.bound().is_some_and(|addr| is_ours(host, addr)) {
        Refusal::Host(host.to_string())
    } else if headers.contains_key(header::ORIGIN) {
        Refusal::Page
    } else {
        return Ok(());
    };
    let (why, kind) = refusal.say();
    Err(no(StatusCode::FORBIDDEN, kind, why))
}

/// Why a request is refused, if it is.
fn refusal(sessions: &AgentSessions, method: &Method, headers: &HeaderMap) -> Option<Refusal> {
    let text = |name| headers.get(name).map(|v| v.to_str().unwrap_or_default());
    let host = text(header::HOST).unwrap_or_default();
    if !sessions.bound().is_some_and(|addr| is_ours(host, addr)) {
        return Some(Refusal::Host(host.to_string()));
    }
    match text(header::ORIGIN) {
        // A page's own GET has none.
        None if method == Method::GET => {}
        None => return Some(Refusal::NoOrigin),
        Some(origin) if sessions.origins().iter().any(|o| o == origin) => {}
        Some(origin) => return Some(Refusal::Origin(origin.to_string())),
    }
    let given = headers.get(AGENT_SECRET_HEADER);
    if !given.is_some_and(|given| sessions.secret_is(given.as_bytes())) {
        return Some(Refusal::Secret);
    }
    None
}

#[derive(Debug, PartialEq, Eq)]
enum Refusal {
    Host(String),
    Origin(String),
    NoOrigin,
    /// Where only a program may ask.
    Page,
    Secret,
}

impl Refusal {
    fn say(&self) -> (String, &'static str) {
        match self {
            Refusal::Host(host) => (
                format!(
                    "agent sessions are for this machine: the request was made to {host:?}, and \
                     only 127.0.0.1, localhost and [::1] with the server's own port will do"
                ),
                "agents_host",
            ),
            Refusal::Origin(origin) if !is_here(origin) => (
                format!(
                    "the page is on {origin:?}, and only a page on this machine (localhost, \
                     127.0.0.1 or [::1]) may use agent sessions"
                ),
                "agents_origin",
            ),
            Refusal::Origin(origin) => (
                format!(
                    "the page is on {origin}, which may not use agent sessions. If it is your \
                     Studio, start the server with --cors-origins {origin} (FRINK_CORS_ORIGINS)"
                ),
                "agents_origin",
            ),
            Refusal::NoOrigin => (
                "a request that changes something needs an Origin header, which a page's always \
                 has"
                .into(),
                "agents_origin",
            ),
            Refusal::Page => (
                "this route is for an agent's program, not for a page".into(),
                "agents_origin",
            ),
            Refusal::Secret => (
                "this page does not have the secret of the server's present start. Open Studio \
                 with the link the server printed in its terminal"
                    .into(),
                "agents_secret",
            ),
        }
    }
}

/// `host` as a `Host` header names this server, listening on `addr`.
fn is_ours(host: &str, addr: SocketAddr) -> bool {
    let name = match host.rsplit_once(':') {
        Some((name, port)) if port == addr.port().to_string() => name,
        // HTTP's own port is left out.
        _ if addr.port() == 80 => host,
        _ => return false,
    };
    name == "127.0.0.1" || name == "[::1]" || name.eq_ignore_ascii_case("localhost")
}

pub(super) async fn check(
    State(state): State<Arc<AppState>>,
    request: Request<Body>,
    next: Next,
) -> Response {
    let Some(sessions) = &state.agents else {
        return json_error(
            StatusCode::NOT_FOUND,
            "agent sessions are off. Start the server with --agent-dir and the folder of a \
             project",
            "agents_off",
        );
    };
    if let Some(refusal) = refusal(sessions, request.method(), request.headers()) {
        let (message, kind) = refusal.say();
        return json_error(StatusCode::FORBIDDEN, &message, kind);
    }
    next.run(request).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_this_machine_with_our_port_is_a_host() {
        let addr: SocketAddr = "127.0.0.1:8383".parse().unwrap();
        for host in [
            "127.0.0.1:8383",
            "localhost:8383",
            "LOCALHOST:8383",
            "[::1]:8383",
        ] {
            assert!(is_ours(host, addr), "{host}");
        }
        for host in [
            "",
            "localhost",
            "localhost:80",
            "localhost:08383",
            "evil.example:8383",
            "localhost.evil.example:8383",
            "127.0.0.1.evil.example:8383",
            "evil.example:80@localhost:8383",
            "0.0.0.0:8383",
        ] {
            assert!(!is_ours(host, addr), "{host}");
        }
        assert!(is_ours("localhost", "127.0.0.1:80".parse().unwrap()));
    }

    #[test]
    fn each_check_refuses_by_itself_and_a_page_of_ours_passes() {
        let (sessions, _) = crate::agent_sessions::tests::manager("guard", |_| {});
        let secret = sessions.secret.reveal().to_string();
        let good = [
            ("host", "localhost:8383"),
            ("origin", "http://127.0.0.1:5173"),
            (AGENT_SECRET_HEADER, secret.as_str()),
        ];
        let with = |changes: &[(&'static str, Option<&str>)]| {
            let mut headers = HeaderMap::new();
            for (name, value) in good {
                headers.insert(name, value.parse().unwrap());
            }
            for (name, value) in changes {
                headers.remove(*name);
                if let Some(value) = value {
                    headers.insert(*name, value.parse().unwrap());
                }
            }
            headers
        };
        let (get, post) = (Method::GET, Method::POST);
        assert_eq!(refusal(&sessions, &post, &with(&[])), None);
        assert_eq!(refusal(&sessions, &get, &with(&[("origin", None)])), None);
        let site = "http://evil.example";
        let refused = [
            (
                &get,
                ("host", Some("evil.example:8383")),
                Refusal::Host("evil.example:8383".into()),
            ),
            (&get, ("host", None), Refusal::Host(String::new())),
            (&get, ("origin", Some(site)), Refusal::Origin(site.into())),
            (
                &post,
                ("origin", Some("null")),
                Refusal::Origin("null".into()),
            ),
            (&post, ("origin", None), Refusal::NoOrigin),
            (&get, (AGENT_SECRET_HEADER, None), Refusal::Secret),
            (&get, (AGENT_SECRET_HEADER, Some("")), Refusal::Secret),
            (&post, (AGENT_SECRET_HEADER, Some("0000")), Refusal::Secret),
        ];
        for (method, change, why) in refused {
            assert_eq!(refusal(&sessions, method, &with(&[change])), Some(why));
        }
    }

    #[test]
    fn a_page_elsewhere_is_never_one_of_ours_nor_in_the_link() {
        for here in [
            "http://localhost:4173",
            "https://localhost",
            "http://127.0.0.2:80",
            "http://[::1]:3000",
        ] {
            assert_eq!(origins(Some(here)).unwrap()[0], here);
        }
        for elsewhere in [
            "https://studio.example",
            "http://localhost.evil.example:5173",
            "http://localhost@evil.example",
            "http://localhost:80@evil.example",
            "http://localhost:80/x",
            "http://127.0.0.1.evil.example",
            "http://192.168.1.2:5173",
            "http://0.0.0.0:5173",
            "localhost:5173",
            "null",
        ] {
            assert_eq!(origins(Some(elsewhere)).unwrap(), STUDIO, "{elsewhere}");
        }
        let cors = Some("https://studio.example,http://127.0.0.1:4173".into());
        let (sessions, _) = crate::agent_sessions::tests::manager("elsewhere", |s| s.cors = cors);
        let link = sessions.link();
        assert!(link.starts_with("http://127.0.0.1:4173/ui/sessions#agents="));
        // The usual one too, when its address is named.
        for named in ["http://127.0.0.1:5173", "http://[::1]:5173"] {
            let cors = Some(named.to_string());
            let (sessions, _) = crate::agent_sessions::tests::manager("named", |s| s.cors = cors);
            assert!(sessions.link().starts_with(&format!("{named}/ui/")));
        }
    }

    #[test]
    fn another_studio_is_named_with_the_cors_option_and_the_refusal_says_so() {
        let ours = origins(Some("http://127.0.0.1:4173")).unwrap();
        assert!(ours.iter().any(|o| o == "http://127.0.0.1:4173"));
        assert!(ours.iter().any(|o| o == "http://localhost:5173"));
        assert!(origins(Some("*")).is_err());
        let (said, _) = Refusal::Origin("https://a.example".into()).say();
        assert!(!said.contains("cors") && said.contains("this machine"));
        let (said, _) = Refusal::Origin("http://127.0.0.1:4173".into()).say();
        assert!(
            said.contains("--cors-origins http://127.0.0.1:4173"),
            "{said}"
        );
        assert!(said.contains("FRINK_CORS_ORIGINS"), "{said}");
    }
}
