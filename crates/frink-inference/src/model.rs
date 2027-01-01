//! Load a model, generate text: the part of the engine a program embeds.
//!
//! It runs the path `frink run` runs, so a prompt gives the tokens the
//! command gives for the same settings. The crates re-exported beside it
//! are the engine's own parts and change more often than this does.

use std::ops::ControlFlow;
use std::path::Path;

use frink_gguf::ShardedGguf;
use frink_models::chat_prompt::ChatPrompt;
use frink_models::expert_fit::{expert_budget, Beside, Weights};
use frink_models::text_loop::{Ended, SpecialText, TextLoop};
use frink_models::tokenizer::{
    prepend_bos, should_add_bos_token, SpecialTokens, StopTokens, SuppressedTokens,
};
use frink_models::{
    ensure_generic_decoder, BudgetBackend, Decoder, GgufTokenizer, ModelConfig, Sampler,
    SamplingParams,
};

/// Why a call failed, in a sentence: a file that cannot be read, a model
/// frink refuses, a prompt that does not fit.
#[derive(Debug)]
pub struct Error(anyhow::Error);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:#}", self.0)
    }
}

impl std::error::Error for Error {}

impl From<anyhow::Error> for Error {
    fn from(e: anyhow::Error) -> Self {
        Error(e)
    }
}

/// How a model is loaded.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct LoadOptions {
    /// Tokens a prompt and its answer may take together. `None` is the
    /// context the model was trained with.
    pub context_size: Option<usize>,
}

impl LoadOptions {
    pub fn context_size(mut self, tokens: usize) -> Self {
        self.context_size = Some(tokens);
        self
    }
}

/// What one generation may do. The default is greedy, 256 tokens.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct GenerateOptions {
    /// The most tokens to generate; the context may end it sooner.
    pub max_tokens: usize,
    /// The sampler chain. Temperature 0, the default, is greedy.
    pub sampling: SamplingParams,
    /// The same seed, prompt and settings draw the same tokens.
    pub seed: u64,
    /// Strings that end the answer. They are not part of it.
    pub stop: Vec<String>,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        GenerateOptions {
            max_tokens: 256,
            sampling: SamplingParams::default(),
            seed: 0,
            stop: Vec::new(),
        }
    }
}

impl GenerateOptions {
    pub fn max_tokens(mut self, tokens: usize) -> Self {
        self.max_tokens = tokens;
        self
    }

    pub fn temperature(mut self, temperature: f32) -> Self {
        self.sampling.temperature = temperature;
        self
    }

    pub fn sampling(mut self, sampling: SamplingParams) -> Self {
        self.sampling = sampling;
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn stop(mut self, stop: impl Into<String>) -> Self {
        self.stop.push(stop.into());
        self
    }
}

/// One turn of a conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    /// `system`, `user` or `assistant`, or another role the model's
    /// template knows.
    pub role: String,
    pub content: String,
}

impl Message {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Message {
            role: role.into(),
            content: content.into(),
        }
    }

    pub fn system(content: impl Into<String>) -> Self {
        Self::new("system", content)
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::new("user", content)
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new("assistant", content)
    }
}

/// Why an answer ended.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Finish {
    /// The model ended it.
    Stop,
    /// One of [`GenerateOptions::stop`], named here.
    StopString(String),
    /// `max_tokens`, or the end of the context.
    Length,
    /// The caller's closure returned [`ControlFlow::Break`].
    Cancelled,
}

/// A finished answer.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Answer {
    pub text: String,
    pub finish: Finish,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
}

/// A loaded model.
///
/// The weights never change, so one model can be shared between threads
/// (`Arc<Model>`). Each call has a KV cache of its own and starts from an
/// empty context: a conversation is sent whole, every time.
///
/// Load a model before using the re-exported crates on the CPU: the first
/// use settles which dot products the process runs, and `load` asks for
/// ggml's.
pub struct Model {
    decoder: Decoder,
    tokenizer: GgufTokenizer,
    chat: ChatPrompt,
    stop_tokens: StopTokens,
    suppressed: SuppressedTokens,
    bos: Option<usize>,
    context_size: usize,
}

impl Model {
    /// Loads a GGUF: a file, the first shard of a split one, or a Hugging
    /// Face directory frink can read. The weights stay mapped.
    ///
    /// # Errors
    ///
    /// A model whose graph frink does not run is refused by name, and so is
    /// one that needs a dedicated engine (Gemma 4, GLM-5.2, DeepSeek-V4 and
    /// the others `docs/MODELS.md` lists): those run in the command and the
    /// server.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Error> {
        Self::load_with(path, &LoadOptions::default())
    }

    pub fn load_with(path: impl AsRef<Path>, options: &LoadOptions) -> Result<Self, Error> {
        Ok(Self::open(path.as_ref(), options)?)
    }

    fn open(path: &Path, options: &LoadOptions) -> anyhow::Result<Self> {
        // What the binaries do at startup: ggml's integer dot products, and
        // workers with the stack a forward pass needs. A global rayon pool
        // the program built itself is left as it is.
        frink_core::weight_matrix::default_cpu_int_dot_on();
        frink_core::threads::init_cpu_pool();
        let file = ShardedGguf::open(path)?;
        let arch = file
            .metadata_str("general.architecture")
            .unwrap_or("unknown");
        ensure_generic_decoder(arch).map_err(|e| anyhow::anyhow!("{e}"))?;
        let tokenizer = GgufTokenizer::from_gguf(&file)?;
        let trained = file
            .metadata_u64(&format!("{arch}.context_length"))
            .map_or(4096, |n| n as usize);
        let context_size = options.context_size.unwrap_or(trained);
        anyhow::ensure!(context_size > 0, "a context of 0 tokens holds nothing");

        let mut config = ModelConfig::from_gguf(&file)?;
        config.apply_runtime_context(context_size);
        let backend = backend();
        config.set_run_attention(
            frink_models::host_kv_types_from_env(backend).map_err(anyhow::Error::msg)?,
            frink_models::host_flash_attn_from_env(backend).map_err(anyhow::Error::msg)?,
        );
        let experts =
            expert_budget(Weights::of(&file), Beside::default()).map_err(anyhow::Error::msg)?;
        let decoder = Decoder::from_gguf_with_expert_cache(path, config, experts.cache_bytes)?;
        Ok(Model {
            decoder,
            chat: ChatPrompt::detect_for_gguf(&file, false, &Default::default()),
            stop_tokens: StopTokens::from_gguf(&file),
            suppressed: SuppressedTokens::from_gguf(&file)?,
            bos: file
                .metadata_u64("tokenizer.ggml.bos_token_id")
                .map(|id| id as usize)
                .filter(|_| should_add_bos_token(&file)),
            tokenizer,
            context_size,
        })
    }

    /// The name the file gives itself.
    pub fn name(&self) -> &str {
        &self.decoder.config.name
    }

    /// Tokens a prompt and its answer may take together.
    pub fn context_size(&self) -> usize {
        self.context_size
    }

    /// The tokens `text` becomes as a prompt, the model's BOS included.
    pub fn tokenize(&self, text: &str) -> Vec<usize> {
        let mut ids = self.tokenizer.encode(text, SpecialTokens::Parse);
        prepend_bos(&mut ids, self.bos);
        ids
    }

    /// Continues `prompt` as it is, with no chat template.
    pub fn generate(&self, prompt: &str, options: &GenerateOptions) -> Result<Answer, Error> {
        self.stream(prompt, options, |_| ControlFlow::Continue(()))
    }

    /// [`Self::generate`], handing over each piece of text as it comes.
    /// Pieces are whole characters and never hold part of a stop string.
    pub fn stream(
        &self,
        prompt: &str,
        options: &GenerateOptions,
        on_text: impl FnMut(&str) -> ControlFlow<()>,
    ) -> Result<Answer, Error> {
        Ok(self.run(prompt, options, on_text)?)
    }

    /// Answers a conversation framed by the model's own chat template.
    pub fn chat(&self, messages: &[Message], options: &GenerateOptions) -> Result<Answer, Error> {
        self.chat_stream(messages, options, |_| ControlFlow::Continue(()))
    }

    /// [`Self::chat`], handing over each piece of text as it comes.
    pub fn chat_stream(
        &self,
        messages: &[Message],
        options: &GenerateOptions,
        on_text: impl FnMut(&str) -> ControlFlow<()>,
    ) -> Result<Answer, Error> {
        let prompt = self.chat_prompt(messages)?;
        self.stream(&prompt, options, on_text)
    }

    /// The prompt [`Self::chat`] sends for this conversation.
    pub fn chat_prompt(&self, messages: &[Message]) -> Result<String, Error> {
        let turns = messages
            .iter()
            .map(|m| serde_json::json!({"role": m.role, "content": m.content}))
            .collect();
        Ok(self.chat.render(turns)?)
    }

    fn run(
        &self,
        prompt: &str,
        options: &GenerateOptions,
        mut on_text: impl FnMut(&str) -> ControlFlow<()>,
    ) -> anyhow::Result<Answer> {
        let tokens = self.tokenize(prompt);
        anyhow::ensure!(
            !tokens.is_empty(),
            "the prompt is empty, and this model starts none on its own"
        );
        let vocab = self.decoder.config.vocab_size;
        if let Some(bad) = tokens.iter().find(|&&t| t >= vocab) {
            anyhow::bail!("prompt token {bad} is outside the model's vocabulary of {vocab}");
        }
        anyhow::ensure!(
            tokens.len() < self.context_size,
            "the prompt is {} tokens and the context {}: nothing is left to answer in",
            tokens.len(),
            self.context_size
        );
        let mut sampling = options.sampling.clone();
        sampling.logit_bias = self.suppressed.after(sampling.logit_bias);
        let mut sampler = Sampler::new(options.seed);
        let mut kv = self.decoder.config.new_kv_caches();
        let logits = self.decoder.forward_batch_last(&tokens, 0, &mut kv);

        let mut text = String::new();
        let done = TextLoop {
            prompt: &tokens,
            max_new: options.max_tokens.min(self.context_size - tokens.len()),
            tokenizer: &self.tokenizer,
            stop_tokens: &self.stop_tokens,
            stop_strings: &options.stop,
            special: SpecialText::Written,
        }
        .run(
            logits,
            |row, window| anyhow::Ok(Some(sampler.sample(row, &sampling, window)?)),
            |token, n| {
                let pos = tokens.len() + n;
                Ok(self.decoder.forward_token(token, pos, &mut kv))
            },
            |piece| {
                text.push_str(piece);
                Ok(on_text(piece))
            },
        )?;
        Ok(Answer {
            text,
            finish: match done.ended {
                Ended::EndOfGeneration | Ended::Complete => Finish::Stop,
                Ended::StopString(stop) => Finish::StopString(stop),
                Ended::Length => Finish::Length,
                Ended::Cancelled => Finish::Cancelled,
            },
            prompt_tokens: tokens.len(),
            generated_tokens: done.ids.len(),
        })
    }
}

/// The backend whose KV store the caches are checked against.
fn backend() -> BudgetBackend {
    if cfg!(feature = "metal") {
        BudgetBackend::Metal
    } else if cfg!(any(feature = "cuda", feature = "rocm")) {
        BudgetBackend::Cuda
    } else {
        BudgetBackend::Cpu
    }
}
