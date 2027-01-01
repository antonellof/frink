//! `frink run` with drafters: llama.cpp's `-md`, `--mtp` and `--spec-type`.
//!
//! The loop lives in `frink_models::speculative`, and every token is a
//! draw of the plain loop's [`TokenStep`]. Nothing here re-implements it:
//! this file reads which drafters are asked for, loads the second
//! checkpoint, refuses the combinations speculation cannot honour, and
//! streams the tokens the shared loop commits.

use super::*;
use frink_models::dflash::{DFlashDraft, DFlashDrafter};
use frink_models::eagle3::{Eagle3Draft, Eagle3Drafter, Eagle3Head};
use frink_models::mtp::{MtpDrafter, MtpHead};
use frink_models::ngram_draft::choice::{DraftFile, DraftModelType, SpecChoice};
use frink_models::ngram_draft::{NgramFirst, NgramSpec};
use frink_models::speculative::target::{DecoderSequence, VerifySequence};
use frink_models::speculative::{Drafter, Drawn, MinDraft};
use frink_models::tapped_drafter::TappedDrafter;
use frink_models::{Gemma4Assistant, Gemma4AssistantDrafter, Gemma4Engine, Gemma4Sequence};
use frink_models::{Qwen4expDrafter, Qwen4expEngine, Qwen4expHead, Qwen4expSequence};

/// The drafters the command line names, the `-md` model and the model's own
/// MTP head among them; `None` when it names none.
pub(super) fn drafters(args: &InferArgs) -> anyhow::Result<Option<SpecChoice>> {
    let has_model = args.model_draft.is_some();
    let choice = SpecChoice::parse(
        args.spec.types().as_deref(),
        args.spec.sizes().as_deref(),
        has_model,
    )
    .map_err(|why| anyhow::anyhow!(why))?;
    let choice = choice.unwrap_or_default();
    Ok((has_model || choice.model.is_some() || choice.ngram.is_some()).then_some(choice))
}

/// One answer to draft for, whichever engine gives it.
pub(super) struct Answer<'a> {
    pub args: &'a InferArgs,
    pub tokenizer: &'a GgufTokenizer,
    pub tokens: &'a [usize],
    pub max_new: usize,
    pub sampling: &'a frink_models::sampling::SamplingParams,
    pub step: TokenStep,
    pub stop_tokens: &'a frink_models::tokenizer::StopTokens,
}

/// Qwen4 with its own MTP head, a `-md` file's, or the n-gram types.
pub(super) fn run_qwen4exp_speculative(
    model_path: &str,
    engine: &Qwen4expEngine,
    choice: &SpecChoice,
    answer: Answer,
) -> anyhow::Result<()> {
    let args = answer.args;
    let head = Qwen4expHead::chosen(choice, args.model_draft.as_deref(), model_path, engine)
        .map_err(|why| anyhow::anyhow!(why))?;
    let mut head = head.map(|head| {
        let path = args.model_draft.as_deref().unwrap_or(model_path);
        announce_mtp(path, args);
        Qwen4expDrafter::new(head.into(), args.draft_max, args.draft_p_min)
    });
    let head = head.as_mut().map(|head| head as &mut dyn Drafter);
    answer.speculate(&mut Qwen4expSequence::new(engine), choice, head)
}

/// Gemma 4 with its assistant (`-md FILE --spec-type draft-mtp`), or the
/// n-gram types.
pub(super) fn run_gemma4_speculative(
    engine: &Gemma4Engine,
    choice: &SpecChoice,
    answer: Answer,
) -> anyhow::Result<()> {
    let args = answer.args;
    let path = args.model_draft.as_deref();
    let head = Gemma4Assistant::chosen(choice, path, engine).map_err(|why| anyhow::anyhow!(why))?;
    let mut head = head.map(|head| {
        eprintln!(
            "frink: Gemma 4 assistant {}, drafting up to {}",
            path.unwrap_or_default(),
            args.draft_max
        );
        Gemma4AssistantDrafter::new(head.into(), engine, args.draft_max, args.draft_p_min)
    });
    let head = head.as_mut().map(|head| head as &mut dyn Drafter);
    answer.speculate(&mut Gemma4Sequence::new(engine), choice, head)
}

fn announce_mtp(path: &str, args: &InferArgs) {
    eprintln!(
        "frink: MTP head of {path}, drafting up to {}",
        args.draft_max
    );
}

pub(super) fn run_infer_speculative(
    model_path: &str,
    decoder: &frink_models::Decoder,
    choice: &SpecChoice,
    caches: &mut [KvCache],
    answer: Answer,
) -> anyhow::Result<()> {
    let (args, tokens) = (answer.args, answer.tokens);
    let mut tapped;
    let model_weights;
    let mut model_drafter;
    let draft_path = args.model_draft.as_deref();
    // llama.cpp infers the type from the draft file when none is given; a
    // type that disagrees with the file is refused rather than overridden.
    let model_type = match draft_path {
        Some(path) => {
            let file = DraftFile::of(&frink_gguf::ShardedGguf::open(path)?);
            let named = choice.model_type(path, file);
            Some(named.map_err(|why| anyhow::anyhow!(why))?)
        }
        None => choice.model,
    };
    let path = draft_path.unwrap_or(model_path);
    let inner: Option<&mut dyn Drafter> = match model_type {
        None => None,
        Some(DraftModelType::Mtp) => {
            let head = MtpHead::load(path, &decoder.config, &args.rope.overrides()?)?;
            announce_mtp(path, args);
            let drafter = MtpDrafter::new(head.into(), args.draft_max, args.draft_p_min);
            tapped = TappedDrafter::Mtp(drafter);
            Some(&mut tapped)
        }
        Some(DraftModelType::DFlash(_)) => {
            let draft = DFlashDraft::load(&frink_gguf::GgufFile::open(path)?)?
                .with_flash_attn(decoder.config.flash_attn);
            // Refused at construction when the draft does not fit the
            // target: widths, the token table, the layers it reads.
            let drafter = DFlashDrafter::new(draft, decoder, args.draft_max, args.draft_p_min)?;
            eprintln!(
                "frink: {} draft {path} (block {}, drafting up to {}, reading target layers \
                 {:?})",
                drafter.config().head.as_str(),
                drafter.config().block_size,
                drafter.n_max(),
                drafter.config().target_layers
            );
            tapped = TappedDrafter::DFlash(drafter);
            Some(&mut tapped)
        }
        Some(DraftModelType::Eagle3) => {
            let draft = Eagle3Draft::load(path)?.with_flash_attn(decoder.config.flash_attn);
            eprintln!(
                "frink: EAGLE-3 draft {path}, drafting up to {}, reading target layers {:?}",
                args.draft_max,
                draft.target_layers()
            );
            let head = Eagle3Head::new(draft.into(), decoder)?;
            let drafter = Eagle3Drafter::new(head, args.draft_max, args.draft_p_min);
            tapped = TappedDrafter::Eagle3(drafter);
            Some(&mut tapped)
        }
        Some(DraftModelType::Simple) => {
            model_weights = frink_models::draft_model::load(path, &decoder.config)?;
            eprintln!("frink: draft model {path}");

            // Refused at construction when the vocabularies differ. The two
            // models must number their tokens identically, or the draft
            // reads and proposes other tokens than the target.
            model_drafter = frink_models::DraftModelSpeculator::from_weights(
                &model_weights,
                &decoder.config,
                args.draft_max,
                args.draft_p_min,
            )?;

            // One warm-up proposal, to find out whether this drafter's KV
            // actually lands in the host caches it owns. A backend that
            // keeps KV on the device leaves them empty, and a drafter that
            // cannot see its own rows cannot roll back the ones the target
            // rejected. Found by running it: on Metal this panicked
            // mid-answer, after the first block had already been printed.
            let _ = model_drafter.propose(tokens, &[], 1)?;
            if !model_drafter.keeps_host_kv() {
                anyhow::bail!(
                    "--model-draft needs the draft model's KV cache in host memory, and this \
                     backend keeps it on the device, so the drafter cannot roll back the \
                     positions the target rejects. Re-run with --device cpu, or without \
                     --model-draft. Speculative decoding on a device-resident KV cache is \
                     not implemented yet"
                );
            }
            Some(&mut model_drafter)
        }
    };
    answer.speculate(&mut DecoderSequence::new(decoder, caches), choice, inner)
}

impl Answer<'_> {
    /// Streams the answer `target` gives, verifying what `choice`'s n-gram
    /// types and `inner` draft, and reports what the drafts came to.
    fn speculate(
        self,
        target: &mut impl VerifySequence,
        choice: &SpecChoice,
        inner: Option<&mut dyn Drafter>,
    ) -> anyhow::Result<()> {
        let Self {
            args,
            tokenizer,
            tokens,
            max_new,
            sampling,
            mut step,
            stop_tokens,
        } = self;
        if tokens.is_empty() {
            anyhow::bail!("speculative decoding needs a prompt to continue");
        }
        // `--spec-draft-n-min` is the model's and the head's alone.
        let mut model = inner.map(|inner| MinDraft {
            inner,
            n_min: args.draft_min,
        });
        let mut drafter = NgramFirst {
            ngram: choice.ngram.as_ref().map(NgramSpec::drafter),
            model: model.as_mut().map(|model| model as &mut dyn Drafter),
        };

        let mut stdout = io::stdout().lock();
        let decode_t = Instant::now();
        let mut text = TextOut::new(tokenizer, &[], args.special_text());
        let mut end = None;
        let result = frink_models::speculative::speculative_decode_drawn(
            target,
            tokens,
            max_new,
            &mut drafter,
            |row, window| -> anyhow::Result<Drawn> {
                let Some(next) = step.next(row, sampling, window)? else {
                    // The grammar is satisfied and permits nothing further.
                    return Ok(Drawn::Ended(None));
                };
                if !args.ignore_eos && stop_tokens.contains(next) {
                    end = Some(next);
                    return Ok(Drawn::Ended(end));
                }
                let _ = print_piece(&mut stdout, &text.push(next).0)?;
                Ok(Drawn::Live(next))
            },
        )?;
        let _ = print_piece(&mut stdout, &text.finish(end))?;
        let emitted = result.tokens_generated;
        let decode_secs = decode_t.elapsed().as_secs_f64();
        writeln!(stdout)?;

        if !crate::cli_output::show_timings() {
            return Ok(());
        }
        let tps = if decode_secs > 0.0 {
            emitted as f64 / decode_secs
        } else {
            0.0
        };
        eprintln!(
            "frink: predict {emitted} tokens, {tps:.2} t/s over {} verification steps",
            result.verification_steps
        );
        // Reported as a pair with the throughput, and per position rather
        // than folded into the mean: a drafter that is right at position 0
        // and useless by position 7 has the same mean as a uniformly
        // mediocre one, and the two want opposite block sizes. A speedup
        // without an accept rate cannot be reproduced or debugged.
        match result.acceptance_length() {
            Some(len) => eprintln!(
                "frink: acceptance length {len:.2} tokens/step, accepted {} of {} drafted",
                result.accepted_tokens, result.drafted_tokens
            ),
            // `None` and 1.00 are different answers: "the drafter never got
            // to propose" is not "it proposed and never helped".
            None => {
                eprintln!("frink: the drafter proposed nothing, so no acceptance length exists")
            }
        }
        let per_pos: Vec<String> = result
            .accept_rate_per_position()
            .iter()
            .map(|r| format!("{r:.2}"))
            .collect();
        if !per_pos.is_empty() {
            eprintln!("frink: accept rate per position [{}]", per_pos.join(", "));
        }
        Ok(())
    }
}
