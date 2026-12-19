//! The prompt `frink run` feeds the model: `-p`/`-f`, escapes, and the
//! chat template. Moved out of `run/mod.rs`, with `final_prompt` as the
//! one place every generation path builds it.

use super::*;

/// The checkpoint's own chat template, evaluated.
///
/// This used to be a near-identical copy of `frink-server`'s marker
/// sniffer -- six hand-written renderers picked by which literal marker
/// a template string happened to contain. Both are gone; both now
/// compile the real Jinja source with
/// [`frink_models::chat_template`], so `frink -m mistral.gguf -p hi`
/// and `POST /v1/chat/completions` frame the same conversation the same
/// way, including for the families the sniffer never recognised.
pub(super) struct ChatKind {
    template: frink_models::chat_template::ChatTemplate,
    kwargs: serde_json::Map<String, serde_json::Value>,
    bos_token: Option<String>,
    eos_token: Option<String>,
    /// `enable_thinking` under the kwargs: whether the template supports
    /// thinking, as llama-cli passes it.
    enable_thinking: bool,
    /// What llama-cli does to the conversation before rendering it with
    /// this template: a system turn folded in where the template will
    /// not show one, TranslateGemma's typed user turn.
    reshape: frink_models::chat_template::reshape::Reshape,
}

impl ChatKind {
    pub(super) fn detect_for_gguf(
        file: &ShardedGguf,
        byte_tokenizer: bool,
        flags: &frink_models::template_flags::TemplateFlags,
    ) -> Self {
        Self::new(
            flags.template.clone().unwrap_or_else(|| {
                frink_models::chat_template::ChatTemplate::from_gguf_metadata(
                    file.metadata_str("tokenizer.chat_template"),
                    file.metadata_str("general.architecture"),
                    byte_tokenizer,
                    frink_models::chat_template::ChatTemplate::vocab_has_chatml(file),
                )
            }),
            flags.kwargs.clone(),
            file.token_text("tokenizer.ggml.bos_token_id"),
            file.token_text("tokenizer.ggml.eos_token_id"),
        )
    }

    fn new(
        template: frink_models::chat_template::ChatTemplate,
        kwargs: serde_json::Map<String, serde_json::Value>,
        bos_token: Option<String>,
        eos_token: Option<String>,
    ) -> Self {
        let enable_thinking =
            template.supports_thinking(bos_token.as_deref(), eos_token.as_deref());
        let reshape = frink_models::chat_template::reshape::Reshape::for_template(
            &template,
            bos_token.as_deref(),
            eos_token.as_deref(),
        );
        ChatKind {
            template,
            kwargs,
            bos_token,
            eos_token,
            enable_thinking,
            reshape,
        }
    }

    /// One conversation turn, framed the way this checkpoint expects.
    ///
    /// A template that will not render is an error, never a fallback to
    /// a guessed framing: a silently mis-framed prompt is exactly the
    /// bug that made this stop sniffing, and it shows up as degenerate
    /// output rather than as a message.
    pub(super) fn wrap_user(&self, system: Option<&str>, user: &str) -> anyhow::Result<String> {
        let mut messages = Vec::new();
        if let Some(sys) = system {
            messages.push(serde_json::json!({"role": "system", "content": sys}));
        }
        messages.push(serde_json::json!({"role": "user", "content": user}));
        self.reshape
            .apply(&mut messages, &self.kwargs)
            .map_err(|e| anyhow::anyhow!("chat template failed to render: {e}"))?;
        let opts = frink_models::chat_template::RenderOptions {
            add_generation_prompt: true,
            bos_token: self.bos_token.clone(),
            eos_token: self.eos_token.clone(),
            extra: self.kwargs.clone(),
            enable_thinking: Some(self.enable_thinking),
            ..Default::default()
        };
        self.template
            .render(&messages, &opts)
            .map_err(|e| anyhow::anyhow!("chat template failed to render: {e}"))
    }
}

pub(super) fn apply_escapes(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// The prompt every generation path feeds the model: `-p`/`-f`, wrapped
/// in the checkpoint's chat template unless `--no-cnv`, echoed when
/// `--verbose-prompt` asks.
///
/// ONE function for the four paths. Each used to build it inline, and
/// `--verbose-prompt` reached only the generic decoder's copy: on an
/// MLA, Gemma-4 or GLM-5.2 checkpoint the flag was accepted and did
/// nothing.
pub(super) fn final_prompt(args: &InferArgs, file: &ShardedGguf) -> anyhow::Result<String> {
    let user_prompt = resolve_prompt(args)?;
    let prompt = if args.no_cnv {
        // `--system` lives inside the chat template, so a raw prompt
        // has nowhere to put it. Accepting both and dropping one is
        // the silent kind of wrong.
        if args.system.is_some() {
            anyhow::bail!(
                "--system has no effect with --no-cnv: the system prompt is placed by the chat \
                 template, which --no-cnv skips. Drop one of the two"
            );
        }
        user_prompt
    } else {
        ChatKind::detect_for_gguf(file, false, &args.template_flags)
            .wrap_user(args.system.as_deref(), &user_prompt)?
    };
    if args.verbose_prompt {
        eprintln!("----- prompt -----");
        eprintln!("{prompt}");
        eprintln!("------------------");
    }
    Ok(prompt)
}

/// The prompt's tokens, and its chunks when it holds images.
///
/// A prompt holding images is split at its markers and tokenized as
/// `mtmd_tokenize` does ([`super::media::tokenize_prompt`]; the tokens
/// returned are its text tokens); any other as llama.cpp's text path.
pub(super) fn prompt_tokens(
    media: Option<&super::media::Media>,
    prompt: &str,
    tokenizer: &CliTokenizer,
    file: &ShardedGguf,
    bos_id: Option<usize>,
    ctx_size: usize,
) -> anyhow::Result<(Vec<usize>, Option<super::media::Tokenized>)> {
    if let Some(m) = media.filter(|m| !m.images.is_empty()) {
        let chunks = super::media::tokenize_prompt(m, prompt, tokenizer, file, ctx_size)?;
        return Ok((chunks.text_tokens.clone(), Some(chunks)));
    }
    let mut tokens = tokenizer.encode(prompt, SpecialTokens::Parse);
    // Match llama.cpp vocab add_bos (qwen2/BPE default false). Blindly
    // prepending bos_token_id poisons Qwen2-MoE (`<|endoftext|>`).
    frink_models::tokenizer::prepend_bos(
        &mut tokens,
        bos_id.filter(|_| frink_models::tokenizer::should_add_bos_token(file)),
    );
    Ok((tokens, None))
}

/// Refuses a prompt of `rows` cache rows that leaves no room to
/// generate in a context of `ctx_size`.
pub(super) fn check_fits(rows: usize, ctx_size: usize) -> anyhow::Result<()> {
    if rows >= ctx_size {
        anyhow::bail!(
            "prompt length {rows} >= context size {ctx_size}; raise -c or shorten prompt"
        );
    }
    Ok(())
}

pub(super) fn resolve_prompt(args: &InferArgs) -> anyhow::Result<String> {
    let mut prompt = if let Some(path) = &args.file {
        let mut buf = String::new();
        let mut f = std::fs::File::open(path)?;
        f.read_to_string(&mut buf)?;
        buf
    } else {
        args.prompt.clone()
    };
    if args.escape && !args.no_escape {
        prompt = apply_escapes(&prompt);
    }
    Ok(super::media::with_markers(
        prompt,
        super::media::image_paths(args).len(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use frink_models::template_flags::{TemplateFlagValues, TemplateFlags};

    #[test]
    fn the_template_flags_reach_the_rendered_prompt() {
        let kwargs = [r#"{"mode": "x"}"#.to_string()];
        let flags = TemplateFlags::resolve(TemplateFlagValues {
            template: Some("{{ messages[0].content }}:{{ mode }}"),
            kwargs: &kwargs,
            ..Default::default()
        })
        .unwrap();
        let kind = ChatKind::new(
            flags.template.clone().unwrap(),
            flags.kwargs.clone(),
            None,
            None,
        );
        assert_eq!(kind.wrap_user(None, "hi").unwrap(), "hi:x");
    }

    /// llama-cli's default: thinking on where the template supports it,
    /// and `-rea off` still turns it off.
    #[test]
    fn enable_thinking_defaults_to_whether_the_template_thinks() {
        // `if enable_thinking`, not `is false`: undefined and `true` must
        // render differently, or the default could go unseen.
        let source = "{{ messages[0].content }}{% if enable_thinking %}<think>{% endif %}";
        let render = |reasoning| {
            let flags = TemplateFlags::resolve(TemplateFlagValues {
                template: Some(source),
                reasoning,
                ..Default::default()
            })
            .unwrap();
            ChatKind::new(
                flags.template.clone().unwrap(),
                flags.kwargs.clone(),
                None,
                None,
            )
            .wrap_user(None, "hi")
            .unwrap()
        };
        assert_eq!(render(None), "hi<think>");
        assert_eq!(render(Some(false)), "hi");
    }

    /// `-sys` on a template that raises on a system turn, as Gemma 2's
    /// does, folds into the user's turn, as llama-cli folds it.
    #[test]
    fn a_system_prompt_the_template_refuses_is_folded_in() {
        let gemma2 = "{% if messages[0]['role'] == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}\
                      {% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}";
        let flags = TemplateFlags::resolve(TemplateFlagValues {
            template: Some(gemma2),
            ..Default::default()
        })
        .unwrap();
        let kind = ChatKind::new(
            flags.template.clone().unwrap(),
            flags.kwargs.clone(),
            None,
            None,
        );
        assert_eq!(
            kind.wrap_user(Some("Be brief."), "Hi").unwrap(),
            "<user>Be brief.\nHi"
        );
    }
}
