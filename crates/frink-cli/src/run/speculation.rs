//! `frink run` with drafters: llama.cpp's `-md` and `--spec-type`.
//!
//! The loop lives in `frink_models::speculative`, and every token is a
//! draw of the plain loop's [`TokenStep`]. Nothing here re-implements it:
//! this file reads which drafters are asked for, loads the second
//! checkpoint, refuses the combinations speculation cannot honour, and
//! streams the tokens the shared loop commits.

use super::*;
use frink_models::ngram_draft::choice::SpecChoice;
use frink_models::ngram_draft::{NgramFirst, NgramSpec};
use frink_models::speculative::{Drafter, Drawn, MinDraft};

/// The drafters the command line names, and the `-md` model among them;
/// `None` when it names none.
pub(super) fn drafters(args: &InferArgs) -> anyhow::Result<Option<SpecChoice>> {
    let has_model = args.model_draft.is_some();
    let choice = SpecChoice::parse(
        args.spec.types().as_deref(),
        args.spec.sizes().as_deref(),
        has_model,
    )
    .map_err(|why| anyhow::anyhow!(why))?;
    let choice = choice.unwrap_or_default();
    Ok((has_model || choice.ngram.is_some()).then_some(choice))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_infer_speculative(
    args: &InferArgs,
    decoder: &frink_models::Decoder,
    choice: &SpecChoice,
    tokenizer: &GgufTokenizer,
    tokens: &[usize],
    max_new: usize,
    sampling: &frink_models::sampling::SamplingParams,
    mut step: TokenStep,
    stop_tokens: &frink_models::tokenizer::StopTokens,
    caches: &mut [KvCache],
) -> anyhow::Result<()> {
    if tokens.is_empty() {
        anyhow::bail!("speculative decoding needs a prompt to continue");
    }
    let mut dflash_drafter;
    let model_weights;
    let mut model_drafter;
    let is_dflash = |path| -> anyhow::Result<bool> {
        let is_dflash = frink_models::dflash::is_dflash_draft(&frink_gguf::GgufFile::open(path)?);
        // llama.cpp infers the type from the draft file when none is given
        // (`common_speculative_types_from_gguf`); a type that disagrees
        // with the file is refused rather than overridden.
        choice
            .check_file(path, is_dflash)
            .map_err(|why| anyhow::anyhow!(why))?;
        Ok(is_dflash)
    };
    let inner: Option<&mut dyn Drafter> = if let Some(draft_path) = args.model_draft.as_deref() {
        Some(if is_dflash(draft_path)? {
            let draft =
                frink_models::dflash::DFlashDraft::load(&frink_gguf::GgufFile::open(draft_path)?)?
                    .with_flash_attn(decoder.config.flash_attn);
            // Refused at construction when the draft does not fit the
            // target: widths, the token table, the layers it reads.
            dflash_drafter = frink_models::dflash::DFlashDrafter::new(
                draft,
                decoder,
                args.draft_max,
                args.draft_p_min,
            )?;
            eprintln!(
            "frink: DFlash draft {draft_path} (block {}, drafting up to {}, reading target layers \
             {:?})",
            dflash_drafter.config().block_size,
            dflash_drafter.n_max(),
            dflash_drafter.config().target_layers
        );
            &mut dflash_drafter
        } else {
            model_weights = frink_models::draft_model::load(draft_path, &decoder.config)?;
            eprintln!("frink: draft model {draft_path}");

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
            let _ = model_drafter.propose(tokens, &[], 1);
            if !model_drafter.keeps_host_kv() {
                anyhow::bail!(
                    "--model-draft needs the draft model's KV cache in host memory, and this \
                 backend keeps it on the device, so the drafter cannot roll back the \
                 positions the target rejects. Re-run with --device cpu, or without \
                 --model-draft. Speculative decoding on a device-resident KV cache is \
                 not implemented yet"
                );
            }
            &mut model_drafter
        })
    } else {
        None
    };
    // `--spec-draft-n-min` is the draft model's alone.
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
    let mut text = TextOut::new(tokenizer, &[]);
    let result = frink_models::speculative::speculative_decode_drawn(
        decoder,
        tokens,
        0,
        caches,
        max_new,
        &mut drafter,
        |row, window| -> anyhow::Result<Drawn> {
            let Some(next) = step.next(row, sampling, window)? else {
                // The grammar is satisfied and permits nothing further.
                return Ok(Drawn::Ended(None));
            };
            if !args.ignore_eos && stop_tokens.contains(next) {
                return Ok(Drawn::Ended(Some(next)));
            }
            let _ = print_piece(&mut stdout, &text.push(next).0)?;
            Ok(Drawn::Live(next))
        },
    )?;
    let _ = print_piece(&mut stdout, &text.finish())?;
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
        None => eprintln!("frink: the drafter proposed nothing, so no acceptance length exists"),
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
