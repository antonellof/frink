//! What a model lacks for an agent, said before the agent starts.

use anyhow::{bail, Result};
use frink_models::chat_template::ChatTemplate;
use frink_server::agents::Agent;

use super::server::Served;

/// Says what will not work well, and stops where nothing can.
pub(super) fn report(agent: &Agent, served: &Served) -> Result<()> {
    for warning in warnings(agent, served)? {
        super::say(&warning);
    }
    Ok(())
}

fn warnings(agent: &Agent, served: &Served) -> Result<Vec<String>> {
    if served.embedding {
        bail!(
            "{} makes embeddings and cannot answer a chat. Name a chat model with -m and \
             another --port",
            served.model
        );
    }
    let mut out = Vec::new();
    let renders_tools = served.template.as_deref().is_some_and(|source| {
        ChatTemplate::from_jinja(source).is_ok_and(|template| template.handles_tools())
    });
    if !renders_tools {
        out.push(format!(
            "{} has no chat template for tool calls. The server describes the tools to it in \
             words, and it may still not call them: {} may only talk. A model made for tool \
             calls works better",
            served.model, agent.name
        ));
    }
    match served.context {
        Some(context) if context <= agent.instructions => {
            bail!(
            "{} has {context} tokens of context here, and {}'s own instructions take more than \
             {}. Start with a larger -c, or a model that has more{}",
            served.model,
            agent.name,
            agent.instructions,
            if served.ours { "" } else { ", on another --port" }
        )
        }
        Some(context) if context < 2 * agent.instructions => out.push(format!(
            "{} has {context} tokens of context here, which {}'s own instructions fill for a \
             large part. Long tasks need a larger -c",
            served.model, agent.name
        )),
        Some(_) => {}
        None => out.push(format!(
            "the server does not say how much context {} has, so {} goes by its own guess",
            served.model, agent.name
        )),
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use frink_server::agents::agent;

    fn served(context: Option<usize>, template: &str) -> Served {
        Served {
            model: "m".into(),
            context,
            template: Some(template.into()),
            ..Default::default()
        }
    }

    #[test]
    fn a_model_that_fits_gets_no_remark() {
        let good = served(Some(65_536), "{% if tools %}{{ tools }}{% endif %}");
        for a in frink_server::agents::AGENTS {
            assert_eq!(
                warnings(a, &good).unwrap(),
                Vec::<String>::new(),
                "{}",
                a.id
            );
        }
    }

    #[test]
    fn what_can_work_goes_on_with_a_warning_and_what_cannot_stops() {
        let claude = agent("claude").unwrap();
        let told = |s: &Served| warnings(claude, s);
        assert!(told(&served(Some(65_536), "{{ messages }}")).unwrap()[0].contains("tool calls"));
        let tools = "{{ tools }}";
        let little = served(Some(claude.instructions + 1), tools);
        assert!(told(&little).unwrap()[0].contains("-c"));
        assert!(told(&served(None, tools)).unwrap()[0].contains("does not say"));
        let short = told(&served(Some(claude.instructions), tools)).unwrap_err();
        assert!(short.to_string().contains("larger -c"), "{short}");
        let encoder = Served {
            embedding: true,
            ..served(Some(65_536), tools)
        };
        assert!(told(&encoder).is_err());
    }
}
