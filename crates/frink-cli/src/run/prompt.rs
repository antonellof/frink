//! The prompt `frink run` feeds the model: `-p`/`-f`, escapes, and the
//! chat template. Moved out of `run/mod.rs`, with `final_prompt` as the
//! one place every generation path builds it.

use super::*;
use frink_models::text_specials::TextSpecials;

pub(crate) fn apply_escapes(s: &str) -> String {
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
        frink_models::chat_prompt::ChatPrompt::detect_for_gguf(file, false, &args.template_flags)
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
    tokenizer: &GgufTokenizer,
    file: &ShardedGguf,
    bos_id: Option<usize>,
    ctx_size: usize,
) -> anyhow::Result<(Vec<usize>, Option<super::media::Tokenized>)> {
    if let Some(m) = media.filter(|m| !m.images.is_empty()) {
        let chunks = super::media::tokenize_prompt(m, prompt, tokenizer, file, ctx_size)?;
        return Ok((chunks.text_tokens.clone(), Some(chunks)));
    }
    let mut tokens = tokenizer.encode(prompt, SpecialTokens::Parse);
    let arch = file.metadata_str("general.architecture").unwrap_or("");
    if matches!(
        select_engine_kind(arch),
        Ok(SelectedEngineKind::EncoderDecoder)
    ) {
        return Ok((TextSpecials::encoder_prompt(file, &tokens), None));
    }
    // Match llama.cpp vocab add_bos (qwen2/BPE default false). Blindly
    // prepending bos_token_id poisons Qwen2-MoE (`<|endoftext|>`).
    frink_models::tokenizer::prepend_bos(
        &mut tokens,
        bos_id.filter(|_| frink_models::tokenizer::should_add_bos_token(file)),
    );
    Ok((tokens, None))
}

/// Refuses a prompt with an id the model has no row for, before an engine
/// reads that row. `frink parity --tokens` asks it too.
pub(crate) fn check_vocab(tokens: &[usize], vocab_size: usize) -> anyhow::Result<()> {
    if let Some(&bad) = tokens.iter().find(|&&t| t >= vocab_size) {
        anyhow::bail!("prompt token {bad} outside vocab_size {vocab_size}");
    }
    Ok(())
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
