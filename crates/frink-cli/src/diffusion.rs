//! `frink diffusion`: llama.cpp's `llama-diffusion-cli`
//! (`examples/diffusion/diffusion-cli.cpp`) for the text models that fill in
//! masks. The loop is `frink_models::diffusion`; here are the flags, the
//! prompt and the progress display.

use std::io::{IsTerminal, Write};

use anyhow::Context;
use frink_gguf::ShardedGguf;
use frink_models::chat_prompt::ChatPrompt;
use frink_models::diffusion::{generate, Algorithm, DiffusionModel, DiffusionParams, Schedule};
use frink_models::gpu_layers::GpuLayers;
use frink_models::offload::OffloadDevice;
use frink_models::text_specials::TextSpecials;
use frink_models::tokenizer::SpecialTokens;
use frink_models::GgufTokenizer;

#[derive(clap::Args, Debug)]
pub struct DiffusionArgs {
    /// GGUF of a masked-diffusion text model (`dream`, `llada`, `llada-moe`, `rnd1`).
    #[arg(short = 'm', long)]
    pub model: String,

    /// The user's message, placed by the chat template.
    #[arg(short = 'p', long, default_value = "", conflicts_with = "file")]
    pub prompt: String,

    /// Read the prompt from a file, less one newline at its end.
    #[arg(short = 'f', long)]
    pub file: Option<std::path::PathBuf>,

    /// System prompt, placed by the chat template.
    #[arg(long = "system", visible_aliases = ["sys", "system-prompt"], conflicts_with = "no_cnv")]
    pub system: Option<String>,

    /// Take the prompt as it is, without the chat template. Frink's own:
    /// llama-diffusion-cli always applies one.
    #[arg(long = "no-cnv", default_value_t = false)]
    pub no_cnv: bool,

    /// Do not expand `\n`, `\t`, `\r` and `\\` in the prompt.
    #[arg(long = "no-escape", default_value_t = false)]
    pub no_escape: bool,

    /// Length of the prompt and the answer together, in tokens.
    #[arg(long = "ubatch-size", visible_alias = "ub", default_value_t = 512)]
    pub ubatch_size: usize,

    /// At least `--ubatch-size`: the whole text is one batch.
    #[arg(short = 'b', long = "batch-size", default_value_t = 2048)]
    pub batch_size: usize,

    /// The prompt has to be shorter than this (0: the model's own context).
    #[arg(short = 'c', long = "ctx-size", default_value_t = 0)]
    pub ctx_size: usize,

    #[arg(long = "temp", visible_alias = "temperature", default_value_t = 0.8)]
    pub temp: f32,

    /// 0 switches it off.
    #[arg(long = "top-k", default_value_t = 40)]
    pub top_k: i32,

    /// 1 switches it off.
    #[arg(long = "top-p", default_value_t = 0.95)]
    pub top_p: f32,

    /// -1 takes one from the clock.
    #[arg(short = 's', long = "seed", default_value_t = -1, allow_negative_numbers = true)]
    pub seed: i64,

    #[arg(short = 't', long = "threads", default_value_t = 0)]
    pub threads: usize,

    /// These models run on the CPU: anything that asks for a GPU is refused.
    #[arg(long = "n-gpu-layers", visible_aliases = ["gpu-layers", "ngl"], default_value = "auto")]
    pub n_gpu_layers: GpuLayers,

    /// Only `auto`, `cpu` and `none`: these models run on the CPU.
    #[arg(
        long = "device",
        visible_alias = "dev",
        value_name = "DEVICE",
        ignore_case = true,
        value_parser = clap::builder::TypedValueParser::map(
            clap::builder::PossibleValuesParser::new(OffloadDevice::ALL.map(|d| d.as_str())),
            |s| s.parse::<OffloadDevice>().expect("a listed value parses"),
        ),
    )]
    pub device: Option<OffloadDevice>,

    #[arg(long = "diffusion-steps", default_value_t = 128)]
    pub steps: usize,

    /// Fill in the whole answer at once, by a time that falls to this.
    /// Exactly one of this and `--diffusion-block-length` is needed.
    #[arg(long = "diffusion-eps", default_value_t = 0.0)]
    pub eps: f32,

    /// Fill in the answer block by block, each this long.
    #[arg(long = "diffusion-block-length", default_value_t = 0)]
    pub block_length: usize,

    /// Which masks go first: 0 origin, 1 entropy, 2 margin, 3 random,
    /// 4 confidence.
    #[arg(long = "diffusion-algorithm", default_value_t = 4)]
    pub algorithm: u8,

    /// Show the answer as it fills in.
    #[arg(long = "diffusion-visual", default_value_t = false)]
    pub visual: bool,

    /// Anything but 0 adds llama.cpp's Gumbel noise.
    #[arg(long = "diffusion-add-gumbel-noise", default_value_t = 0.0)]
    pub gumbel_noise: f32,

    /// Only 0: llama-diffusion-cli reads it and never hands it on.
    #[arg(long = "diffusion-alg-temp", default_value_t = 0.0)]
    pub alg_temp: f32,

    /// Only 0: llama-diffusion-cli reads it and never hands it on.
    #[arg(long = "diffusion-cfg-scale", default_value_t = 0.0)]
    pub cfg_scale: f32,
}

impl DiffusionArgs {
    fn schedule(&self) -> anyhow::Result<Schedule> {
        match (self.eps != 0.0, self.block_length != 0) {
            (true, false) => Ok(Schedule::Timestep { eps: self.eps }),
            (false, true) => Ok(Schedule::Block {
                length: self.block_length,
            }),
            _ => anyhow::bail!(
                "give exactly one of --diffusion-eps (0.001, say) and --diffusion-block-length \
                 (32, say)"
            ),
        }
    }

    /// What llama.cpp aborts on or drops, before a model is loaded for it.
    fn check(&self) -> anyhow::Result<(Schedule, Algorithm)> {
        for (flag, value) in [
            ("--diffusion-alg-temp", self.alg_temp),
            ("--diffusion-cfg-scale", self.cfg_scale),
        ] {
            anyhow::ensure!(
                value == 0.0,
                "{flag} {value} would change nothing: llama-diffusion-cli takes the flag and \
                 never hands it to its loop. Only 0 is accepted"
            );
        }
        anyhow::ensure!(
            self.ubatch_size <= self.batch_size,
            "-ub {} is over -b {}: the whole text is one batch",
            self.ubatch_size,
            self.batch_size
        );
        anyhow::ensure!(
            !frink_models::offload::asks_for_a_device(Some(self.n_gpu_layers), self.device),
            "-ngl / -dev ask for a GPU, and masked-diffusion models run on the CPU only so far \
             (#1261). Pass -ngl 0"
        );
        let algorithm = match self.algorithm {
            0 => Algorithm::Origin,
            1 => Algorithm::Entropy,
            2 => Algorithm::Margin,
            3 => Algorithm::Random,
            4 => Algorithm::Confidence,
            n => anyhow::bail!("--diffusion-algorithm {n}: it is 0 to 4"),
        };
        Ok((self.schedule()?, algorithm))
    }

    /// Checks the flags and puts the process on the CPU. `main` calls it
    /// before the process registers itself, which reads the backend and so
    /// settles it.
    pub fn apply_flags(&self) -> anyhow::Result<()> {
        self.check()?;
        if self.threads > 0 {
            // SAFETY: no other thread exists yet.
            unsafe {
                std::env::set_var("RAYON_NUM_THREADS", self.threads.to_string());
                std::env::set_var("FRINK_CPU_THREADS", self.threads.to_string());
            }
        }
        // SAFETY: as above; the CPU pool starts after it.
        unsafe { frink_models::offload::select(OffloadDevice::None)? };
        frink_core::weight_matrix::default_cpu_int_dot_on();
        frink_core::threads::init_cpu_pool();
        Ok(())
    }

    fn prompt(&self, file: &ShardedGguf) -> anyhow::Result<String> {
        let mut prompt = match &self.file {
            Some(path) => {
                let text = std::fs::read_to_string(path)
                    .with_context(|| format!("reading {}", path.display()))?;
                text.strip_suffix('\n').unwrap_or(&text).to_string()
            }
            None => self.prompt.clone(),
        };
        if !self.no_escape {
            prompt = crate::run::apply_escapes(&prompt);
        }
        if self.no_cnv {
            return Ok(prompt);
        }
        ChatPrompt::detect_for_gguf(file, false, &Default::default())
            .wrap_user(self.system.as_deref(), &prompt)
    }

    /// llama.cpp's "no seed" is the largest one, which -1 is as a `u32`.
    fn seed(&self) -> anyhow::Result<u32> {
        if self.seed == -1 || self.seed == i64::from(u32::MAX) {
            return Ok(crate::run::seed_from_args(-1) as u32);
        }
        u32::try_from(self.seed).with_context(|| format!("--seed {} is no u32", self.seed))
    }
}

/// llama.cpp's progress line.
fn bar(step: usize, steps: usize) -> String {
    let full = step * 50 / steps;
    format!(
        "\rdiffusion step: {step}/{steps} [{}{}] {}%",
        "=".repeat(full),
        " ".repeat(50 - full),
        step * 100 / steps
    )
}

/// Runs the loop. [`DiffusionArgs::apply_flags`] has been called.
pub fn run(args: DiffusionArgs) -> anyhow::Result<()> {
    let (schedule, algorithm) = args.check()?;
    let path = crate::pull::resolve_model_path(&args.model)?;
    let file = ShardedGguf::open(&path)?;
    let model = DiffusionModel::from_gguf(&file)?;
    let tokenizer = GgufTokenizer::from_gguf(&file)?;

    let text = args.prompt(&file)?;
    let mut ids = tokenizer.encode(&text, SpecialTokens::Parse);
    // A template that writes the BOS itself does not get a second one
    // (`common_chat_templates_apply`).
    let bos = file.metadata_u64("tokenizer.ggml.bos_token_id");
    if !args.no_cnv
        && frink_models::tokenizer::should_add_bos_token(&file)
        && bos.is_some_and(|bos| ids.first() == Some(&(bos as usize)))
    {
        ids.remove(0);
    }
    let prompt = TextSpecials::encoder_prompt(&file, &ids);
    let n_ctx = match args.ctx_size {
        0 => model.context_length(),
        n => n,
    };
    anyhow::ensure!(
        prompt.len() < n_ctx,
        "the prompt has {} tokens, and the context {n_ctx}",
        prompt.len()
    );

    let params = DiffusionParams {
        steps: args.steps,
        schedule,
        algorithm,
        temperature: args.temp,
        top_k: args.top_k,
        top_p: args.top_p,
        seed: args.seed()?,
        gumbel_noise: args.gumbel_noise != 0.0,
        shift_logits: model.shift_logits(),
        mask: model.mask(),
        length: args.ubatch_size,
    };
    eprintln!("frink: diffusion on the CPU, {params:?}");

    let hidden = tokenizer.control_tokens();
    let written = |tokens: &[usize]| -> String {
        let shown: Vec<usize> = tokens
            .iter()
            .copied()
            .filter(|&id| !hidden.contains(id))
            .collect();
        tokenizer.decode(&shown)
    };
    let mut screen = std::io::stderr().lock();
    let show = screen.is_terminal() || args.visual;
    let answer = generate(
        &params,
        &prompt,
        |tokens, out| model.logits(tokens, out).map_err(anyhow::Error::msg),
        |step, tokens| {
            if !show {
                return;
            }
            let bar = bar(step, params.steps);
            // A closed terminal is no reason to stop.
            let _ = if args.visual {
                let text: String = tokens[prompt.len()..]
                    .chunk_by(|a, b| (*a == params.mask) == (*b == params.mask))
                    .map(|run| match run[0] == params.mask {
                        true => " ".repeat(run.len()),
                        false => written(run),
                    })
                    .collect();
                writeln!(screen, "\x1b[2J\x1b[H{bar}\n {text}")
            } else {
                write!(screen, "{bar}")
            };
            let _ = screen.flush();
        },
    )?;
    if args.visual {
        write!(screen, "\x1b[2J\x1b[H")?;
    } else if show {
        writeln!(screen)?;
    }
    println!("{}", written(&answer[prompt.len()..]));
    Ok(())
}
