//! Load-time engine selection (llama.cpp `llama_model_*` factory analogue).
//!
//! GGUF text-generation architectures that the generic [`crate::decoder::Decoder`]
//! can run are routed there. Dedicated stacks (MLA / DSA / recurrent /
//! T5 encoder-decoder) are selected here and must not accumulate
//! `if arch` branches inside matmul / attention kernels.

use crate::capability::{resolve_profile, ArchPath, DecoderFamily};
use crate::decoder::Decoder;
use crate::engine::{Engine, KimiEngine, MlaEngine};
use crate::gemma4_engine::Gemma4Engine;
use crate::gemma4_gguf_loader;
use crate::loader::LoadError;
use crate::mla_dsa::engine::MlaDsaEngine;
use crate::mla_gguf_loader;
use crate::models::deepseek4::{
    is_deepseek4_arch, Deepseek4Engine, DEEPSEEK41_ARCH, DEEPSEEK4_ARCH,
};
use crate::models::glm5_next::{Glm5NextEngine, GLM5_NEXT_ARCH};
use crate::models::inkling2::Inkling2Engine;
use crate::models::metis16::{Metis16Engine, METIS16_ARCH};
use crate::models::nemochonk::{NemochonkEngine, NEMOCHONK_ARCH};
use crate::models::qwen4exp::{Qwen4expEngine, QWEN4EXP_ARCH};
use crate::models::rwkv::{RwkvEngine, RWKV_ARCHES};
use crate::models::t5::{self, T5Engine};
use crate::models::zaya1::{Zaya1Engine, ZAYA1_ARCH};
use thiserror::Error;

/// Why a GGUF cannot be served by the currently compiled engine set.
#[derive(Debug, Error)]
pub enum EngineSelectError {
    #[error("architecture {0:?} is outside the text-generation scope ({1})")]
    OutOfScope(String, &'static str),
    #[error("architecture {0:?} requires a dedicated engine that is not wired for serve yet: {1}")]
    DedicatedUnavailable(String, &'static str),
    #[error("unknown or unsupported architecture {0:?}")]
    Unknown(String),
}

/// Result of load-time engine selection for a GGUF architecture string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectedEngineKind {
    /// Standard / Phi / Gemma / Qwen3 GQA path via [`Decoder`].
    GenericDecoder,
    /// Kimi's dedicated stack (its own loader).
    DedicatedStack,
    /// MLA memory engines (DeepSeek2 / Mistral4) — fail-closed for generic.
    Mla,
    /// Gemma-4 dedicated text engine (per-layer emb + shared KV + SWA split).
    Gemma4,
    /// T5 (`t5`): an encoder reads the prompt and a decoder answers
    /// ([`T5Engine`]).
    EncoderDecoder,
    /// Inkling 2 (`inkling2`, `inkling2_loop`): relative attention, short
    /// convolutions, attention over depth, and a looped core.
    Inkling2,
    /// DeepSeek-V4 and V4.1 (`deepseek4`, `deepseek41`):
    /// hyper-connections, compressed sparse attention, V4's hash-routed
    /// first layers and V4.1's Engram tables; host only.
    Deepseek4,
    /// Mistral 5 (`nemochonk`): three residual streams, gated delta
    /// products beside indexed attention, latent experts; host only.
    Nemochonk,
    /// ZAYA1 (`zaya1`): convolved queries and keys, a value from the token
    /// before, a router that may skip its expert; host or Metal.
    Zaya1,
    /// `metis16`: its layers run several passes, with a memory of the
    /// token's way through them; host or Metal.
    Metis16,
    /// RWKV (`rwkv7`, `arwkv7`): no attention, a matrix a head carried
    /// from token to token; host or Metal.
    Rwkv,
    /// Qwen4 (`qwen4exp`): Qwen3.5's layers under gated residual
    /// streams, block-sparse attention and an n-gram table; host or Metal.
    Qwen4exp,
    /// GLM-5.3-Flash (`glm5-next`): Kimi's delta attention and latent
    /// attention over indexed blocks, on DeepSeek-V4's residual streams;
    /// host or Metal.
    Glm5Next,
    /// Latent attention under plain residual blocks, with a lightning
    /// indexer (`glm-dsa`), beside delta attention (`kimi-linear`, `kimi-k3`, `kimi-k31`, `bailingmoe3`, `raon1`) or
    /// over residual streams (`raon1`, `xing4_0`, `hy_v4`, `hy_v4_flash`); host, or whole on Metal.
    MlaDsa,
}

/// Resolve which engine kind a GGUF `general.architecture` should use.
pub fn select_engine_kind(arch: &str) -> Result<SelectedEngineKind, EngineSelectError> {
    let profile =
        resolve_profile(arch).ok_or_else(|| EngineSelectError::Unknown(arch.to_string()))?;
    match profile.path {
        ArchPath::GenericGqa { .. } | ArchPath::TestFixture { .. } => {
            Ok(SelectedEngineKind::GenericDecoder)
        }
        ArchPath::Deferred { reason } => {
            Err(EngineSelectError::OutOfScope(arch.to_string(), reason))
        }
        ArchPath::DedicatedOnly { .. } if is_inkling2_arch(arch) => {
            Ok(SelectedEngineKind::Inkling2)
        }
        ArchPath::DedicatedOnly { .. } if is_deepseek4_arch(arch) => {
            Ok(SelectedEngineKind::Deepseek4)
        }
        ArchPath::DedicatedOnly { .. } if arch == NEMOCHONK_ARCH => {
            Ok(SelectedEngineKind::Nemochonk)
        }
        ArchPath::DedicatedOnly { .. } if arch == ZAYA1_ARCH => Ok(SelectedEngineKind::Zaya1),
        ArchPath::DedicatedOnly { .. } if arch == METIS16_ARCH => Ok(SelectedEngineKind::Metis16),
        ArchPath::DedicatedOnly { .. } if RWKV_ARCHES.contains(&arch) => {
            Ok(SelectedEngineKind::Rwkv)
        }
        ArchPath::DedicatedOnly { .. } if arch == QWEN4EXP_ARCH => Ok(SelectedEngineKind::Qwen4exp),
        ArchPath::DedicatedOnly { .. } if arch == GLM5_NEXT_ARCH => {
            Ok(SelectedEngineKind::Glm5Next)
        }
        ArchPath::DedicatedOnly { .. } if is_mla_dsa_arch(arch) => Ok(SelectedEngineKind::MlaDsa),
        ArchPath::DedicatedOnly { reason } => match profile.family {
            DecoderFamily::Dedicated => Ok(SelectedEngineKind::DedicatedStack),
            DecoderFamily::Mla => Ok(SelectedEngineKind::Mla),
            DecoderFamily::GemmaFamily if is_gemma4_arch(arch) => Ok(SelectedEngineKind::Gemma4),
            DecoderFamily::EncoderDecoder => Ok(SelectedEngineKind::EncoderDecoder),
            _ => Err(EngineSelectError::DedicatedUnavailable(
                arch.to_string(),
                reason,
            )),
        },
    }
}

/// Fail-closed check used by `frink-server` before constructing a
/// [`Decoder`] for architectures that need another engine.
pub fn ensure_generic_decoder(arch: &str) -> Result<(), EngineSelectError> {
    match select_engine_kind(arch)? {
        SelectedEngineKind::GenericDecoder => Ok(()),
        SelectedEngineKind::DedicatedStack => Err(EngineSelectError::DedicatedUnavailable(
            arch.to_string(),
            "use the dedicated Kimi loader, not generic Decoder",
        )),
        SelectedEngineKind::Mla => Err(EngineSelectError::DedicatedUnavailable(
            arch.to_string(),
            "use load_mla_engine_from_path / ServedEngine::Mla — not generic Decoder",
        )),
        SelectedEngineKind::Gemma4 => Err(EngineSelectError::DedicatedUnavailable(
            arch.to_string(),
            "use load_gemma4_engine_from_path / ServedEngine::Gemma4 — not generic Decoder",
        )),
        SelectedEngineKind::Inkling2 => Err(EngineSelectError::DedicatedUnavailable(
            arch.to_string(),
            "use load_inkling2_engine_from_path / ServedEngine::Inkling2 — not generic Decoder",
        )),
        SelectedEngineKind::Deepseek4 => Err(EngineSelectError::DedicatedUnavailable(
            arch.to_string(),
            "use load_deepseek4_engine_from_path / ServedEngine::Deepseek4 — not generic Decoder",
        )),
        SelectedEngineKind::Nemochonk => Err(EngineSelectError::DedicatedUnavailable(
            arch.to_string(),
            "use load_nemochonk_engine_from_path / ServedEngine::Nemochonk — not generic Decoder",
        )),
        SelectedEngineKind::Zaya1 => Err(EngineSelectError::DedicatedUnavailable(
            arch.to_string(),
            "use load_zaya1_engine_from_path / ServedEngine::Zaya1 — not generic Decoder",
        )),
        SelectedEngineKind::Metis16 => Err(EngineSelectError::DedicatedUnavailable(
            arch.to_string(),
            "use load_metis16_engine_from_path / ServedEngine::Metis16 — not generic Decoder",
        )),
        SelectedEngineKind::Rwkv => Err(EngineSelectError::DedicatedUnavailable(
            arch.to_string(),
            "use load_rwkv_engine_from_path / ServedEngine::Rwkv — not generic Decoder",
        )),
        SelectedEngineKind::Qwen4exp => Err(EngineSelectError::DedicatedUnavailable(
            arch.to_string(),
            "use load_qwen4exp_engine_from_path / ServedEngine::Qwen4exp — not generic Decoder",
        )),
        SelectedEngineKind::Glm5Next => Err(EngineSelectError::DedicatedUnavailable(
            arch.to_string(),
            "use load_glm5_next_engine_from_path / ServedEngine::Glm5Next — not generic Decoder",
        )),
        SelectedEngineKind::MlaDsa => Err(EngineSelectError::DedicatedUnavailable(
            arch.to_string(),
            "use load_mla_dsa_engine_from_path / ServedEngine::MlaDsa — not generic Decoder",
        )),
        SelectedEngineKind::EncoderDecoder => Err(EngineSelectError::DedicatedUnavailable(
            arch.to_string(),
            "use load_t5_engine_from_path / ServedEngine::T5 — not generic Decoder",
        )),
    }
}

/// Type-erased serve handle: today ordinary GGUFs use [`Decoder`];
/// Kimi/GLM/MLA use dedicated engines once loaders succeed.
pub enum ServedEngine {
    Decoder(Box<Decoder>),
    Kimi(KimiEngine),
    Mla(MlaEngine),
    // Boxed: the Gemma-4 engine is ~200 bytes larger than any other
    // variant, so inlining it would pad every `ServedEngine` to its size.
    Gemma4(Box<Gemma4Engine>),
    Inkling2(Box<Inkling2Engine>),
    Deepseek4(Box<Deepseek4Engine>),
    Nemochonk(Box<NemochonkEngine>),
    Zaya1(Box<Zaya1Engine>),
    Metis16(Box<Metis16Engine>),
    Rwkv(Box<RwkvEngine>),
    T5(Box<T5Engine>),
    Qwen4exp(Box<Qwen4expEngine>),
    Glm5Next(Box<Glm5NextEngine>),
    MlaDsa(Box<MlaDsaEngine>),
}

impl ServedEngine {
    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Decoder(d) => Engine::vocab_size(d.as_ref()),
            Self::Kimi(k) => Engine::vocab_size(k),
            Self::Mla(m) => Engine::vocab_size(m),
            Self::Gemma4(g) => Engine::vocab_size(g.as_ref()),
            Self::Inkling2(e) => Engine::vocab_size(e.as_ref()),
            Self::Deepseek4(e) => Engine::vocab_size(e.as_ref()),
            Self::Nemochonk(e) => Engine::vocab_size(e.as_ref()),
            Self::Zaya1(e) => Engine::vocab_size(e.as_ref()),
            Self::Metis16(e) => Engine::vocab_size(e.as_ref()),
            Self::Rwkv(e) => Engine::vocab_size(e.as_ref()),
            Self::T5(e) => Engine::vocab_size(e.as_ref()),
            Self::Qwen4exp(e) => Engine::vocab_size(e.as_ref()),
            Self::Glm5Next(e) => Engine::vocab_size(e.as_ref()),
            Self::MlaDsa(e) => Engine::vocab_size(e.as_ref()),
        }
    }
}

/// Open a DeepSeek-2 / Mistral-4 GGUF and build [`ServedEngine::Mla`].
pub fn load_mla_engine_from_path(path: &std::path::Path) -> Result<ServedEngine, LoadError> {
    let file = frink_gguf::ShardedGguf::open(path)?;
    let arch = file
        .metadata_str("general.architecture")
        .unwrap_or("unknown");
    match select_engine_kind(arch) {
        Ok(SelectedEngineKind::Mla) => {}
        Ok(other) => {
            return Err(LoadError::DedicatedArchitectureRequired(
                arch.to_string(),
                match other {
                    SelectedEngineKind::GenericDecoder => "generic decoder arch, not MLA",
                    SelectedEngineKind::DedicatedStack => "dedicated non-MLA stack",
                    SelectedEngineKind::EncoderDecoder => "encoder-decoder, not MLA",
                    SelectedEngineKind::Gemma4 => "gemma4 dedicated, not MLA",
                    SelectedEngineKind::Inkling2 => "inkling2 dedicated, not MLA",
                    SelectedEngineKind::Deepseek4 => "deepseek4 dedicated, not MLA",
                    SelectedEngineKind::Nemochonk => "nemochonk dedicated, not MLA",
                    SelectedEngineKind::Zaya1 => "zaya1 dedicated, not MLA",
                    SelectedEngineKind::Metis16 => "metis16 dedicated, not MLA",
                    SelectedEngineKind::Rwkv => "RWKV dedicated, not MLA",
                    SelectedEngineKind::Qwen4exp => "qwen4exp dedicated, not MLA",
                    SelectedEngineKind::Glm5Next => "glm5-next dedicated, not MLA",
                    SelectedEngineKind::MlaDsa => "the latent attention engine, not plain MLA",
                    SelectedEngineKind::Mla => unreachable!(),
                },
            ));
        }
        Err(EngineSelectError::Unknown(a)) => {
            return Err(LoadError::UnsupportedArchitecture(a));
        }
        Err(EngineSelectError::OutOfScope(a, r)) => {
            return Err(LoadError::UnsupportedFeature(a, r.to_string()));
        }
        Err(EngineSelectError::DedicatedUnavailable(a, r)) => {
            return Err(LoadError::DedicatedArchitectureRequired(a, r));
        }
    }
    // llama.cpp refuses an MLA context whose K and V types differ
    // (`llama_init_from_model`: "model does not support different K and
    // V cache types"), and so does this, in its words.
    let (ctk, ctv) = crate::kv_types_from_env();
    if let Some(why) = mla_kv_pair_refusal(&ctk, &ctv) {
        return Err(LoadError::UnsupportedFeature(arch.to_string(), why));
    }
    crate::refuse_flash_attn_off(arch)
        .map_err(|e| LoadError::UnsupportedFeature(arch.to_string(), e))?;
    Ok(ServedEngine::Mla(mla_gguf_loader::load_mla_engine(&file)?))
}

/// Why an MLA model cannot run K at `ctk` and V at `ctv`, or `None`.
fn mla_kv_pair_refusal(ctk: &str, ctv: &str) -> Option<String> {
    let (k, v) = (
        ctk.trim().to_ascii_lowercase(),
        ctv.trim().to_ascii_lowercase(),
    );
    (k != v).then(|| {
        format!(
            "model does not support different K ({k}) and V ({v}) cache types; give -ctk \
             and -ctv the same type"
        )
    })
}

/// Neither `glm4moe` nor `glm4` is here: GLM-4.5 / 4.5-Air / 4.6 and
/// GLM-4-0414 are plain GQA and run on the generic decoder
/// (`tests/glm4moe_graphs.rs`, `tests/glm4_graphs.rs`); both used to be
/// sent to this loader for MLA keys their graphs never read.
fn is_mla_dsa_arch(arch: &str) -> bool {
    crate::mla_dsa::served(arch).is_some()
}

fn is_inkling2_arch(arch: &str) -> bool {
    crate::models::inkling2::INKLING2_ARCHES.contains(&arch)
}

/// Architectures whose engine runs on the host CPU in every build: an
/// offload asked for by name is refused, and without one the engine pins
/// itself there ([`frink_core::weight_matrix::HostScope`]).
pub fn is_host_only_arch(arch: &str) -> bool {
    [DEEPSEEK41_ARCH, NEMOCHONK_ARCH].contains(&arch)
}

/// The issue of an architecture whose engine runs on the CPU and on Metal
/// alone, whole or not at all. An offload to another device, or in a
/// build without Metal, is refused by name.
pub fn metal_only_engine_issue(arch: &str) -> Option<&'static str> {
    match arch {
        QWEN4EXP_ARCH => Some("#1086"),
        GLM5_NEXT_ARCH => Some("#1100"),
        ZAYA1_ARCH | METIS16_ARCH => Some("#1212"),
        DEEPSEEK4_ARCH => Some("#1110"),
        _ if RWKV_ARCHES.contains(&arch) => Some("#1242"),
        _ => is_inkling2_arch(arch).then_some("#693"),
    }
}

fn is_gemma4_arch(arch: &str) -> bool {
    crate::gemma4_engine::GEMMA4_ARCHES.contains(&arch)
}

/// Open a GGUF of latent attention under plain residual blocks
/// ([`crate::mla_dsa::SERVED`]) and build
/// [`ServedEngine::MlaDsa`]. Its experts are resident.
pub fn load_mla_dsa_engine_from_path(path: &std::path::Path) -> Result<ServedEngine, LoadError> {
    let file = frink_gguf::ShardedGguf::open(path)?;
    let arch = file
        .metadata_str("general.architecture")
        .unwrap_or("unknown");
    let Some(row) = crate::mla_dsa::served(arch) else {
        return Err(LoadError::UnsupportedArchitecture(arch.to_string()));
    };
    let mut engine = (row.load)(&file)?;
    engine.kv_dtype = crate::host_kv_types_from_env(crate::BudgetBackend::Cpu)
        .and_then(|types| crate::engine_kv_dtype(engine.hp.name, types))
        .map_err(|e| LoadError::UnsupportedFeature(arch.to_string(), e))?;
    engine.flash_attn = crate::host_flash_attn_from_env(crate::BudgetBackend::Cpu)
        .map_err(|e| LoadError::UnsupportedFeature(arch.to_string(), e))?;
    Ok(ServedEngine::MlaDsa(Box::new(engine)))
}

/// Open a Gemma-4 GGUF and build [`ServedEngine::Gemma4`].
pub fn load_gemma4_engine_from_path(path: &std::path::Path) -> Result<ServedEngine, LoadError> {
    let file = frink_gguf::ShardedGguf::open(path)?;
    let arch = file
        .metadata_str("general.architecture")
        .unwrap_or("unknown");
    if !is_gemma4_arch(arch) {
        return Err(LoadError::DedicatedArchitectureRequired(
            arch.to_string(),
            "not a gemma4 architecture",
        ));
    }
    match select_engine_kind(arch) {
        Ok(SelectedEngineKind::Gemma4) => {}
        Ok(other) => {
            return Err(LoadError::DedicatedArchitectureRequired(
                arch.to_string(),
                match other {
                    SelectedEngineKind::GenericDecoder => "generic decoder arch, not Gemma4",
                    SelectedEngineKind::Mla => "MLA arch, not Gemma4",
                    SelectedEngineKind::DedicatedStack => "dedicated non-Gemma4 stack",
                    SelectedEngineKind::EncoderDecoder => "encoder-decoder, not Gemma4",
                    SelectedEngineKind::Inkling2 => "inkling2 dedicated, not Gemma4",
                    SelectedEngineKind::Deepseek4 => "deepseek4 dedicated, not Gemma4",
                    SelectedEngineKind::Nemochonk => "nemochonk dedicated, not Gemma4",
                    SelectedEngineKind::Zaya1 => "zaya1 dedicated, not Gemma4",
                    SelectedEngineKind::Metis16 => "metis16 dedicated, not Gemma4",
                    SelectedEngineKind::Rwkv => "RWKV dedicated, not Gemma4",
                    SelectedEngineKind::Qwen4exp => "qwen4exp dedicated, not Gemma4",
                    SelectedEngineKind::Glm5Next => "glm5-next dedicated, not Gemma4",
                    SelectedEngineKind::MlaDsa => "the latent attention engine, not Gemma4",
                    SelectedEngineKind::Gemma4 => unreachable!(),
                },
            ));
        }
        Err(EngineSelectError::Unknown(a)) => {
            return Err(LoadError::UnsupportedArchitecture(a));
        }
        Err(EngineSelectError::OutOfScope(a, r)) => {
            return Err(LoadError::UnsupportedFeature(a, r.to_string()));
        }
        Err(EngineSelectError::DedicatedUnavailable(a, r)) => {
            return Err(LoadError::DedicatedArchitectureRequired(a, r));
        }
    }
    Ok(ServedEngine::Gemma4(Box::new(
        gemma4_gguf_loader::load_gemma4_engine(&file)?,
    )))
}

/// Open an `inkling2` / `inkling2_loop` GGUF and build
/// [`ServedEngine::Inkling2`].
pub fn load_inkling2_engine_from_path(path: &std::path::Path) -> Result<ServedEngine, LoadError> {
    let file = frink_gguf::ShardedGguf::open(path)?;
    let arch = file
        .metadata_str("general.architecture")
        .unwrap_or("unknown");
    match select_engine_kind(arch) {
        Ok(SelectedEngineKind::Inkling2) => {}
        Ok(_) => {
            return Err(LoadError::DedicatedArchitectureRequired(
                arch.to_string(),
                "not an inkling2 / inkling2_loop architecture",
            ));
        }
        Err(EngineSelectError::Unknown(a)) => return Err(LoadError::UnsupportedArchitecture(a)),
        Err(EngineSelectError::OutOfScope(a, r)) => {
            return Err(LoadError::UnsupportedFeature(a, r.to_string()));
        }
        Err(EngineSelectError::DedicatedUnavailable(a, r)) => {
            return Err(LoadError::DedicatedArchitectureRequired(a, r));
        }
    }
    let mut engine = crate::models::inkling2::load_inkling2_engine(&file)?;
    engine.kv_dtype = crate::host_kv_types_from_env(crate::BudgetBackend::Cpu)
        .and_then(|types| crate::engine_kv_dtype("Inkling 2", types))
        .map_err(|e| LoadError::UnsupportedFeature("inkling2".to_string(), e))?;
    engine.flash_attn = crate::host_flash_attn_from_env(crate::BudgetBackend::Cpu)
        .map_err(|e| LoadError::UnsupportedFeature("inkling2".to_string(), e))?;
    Ok(ServedEngine::Inkling2(Box::new(engine)))
}

/// Open a `deepseek4` or `deepseek41` GGUF and build [`ServedEngine::Deepseek4`], its
/// routed experts streamed through a store of `expert_cache_bytes` when
/// given.
pub fn load_deepseek4_engine_from_path(
    path: &std::path::Path,
    expert_cache_bytes: Option<u64>,
) -> Result<ServedEngine, LoadError> {
    let file = frink_gguf::ShardedGguf::open(path)?;
    let mut engine = crate::models::deepseek4::load_deepseek4_engine(&file, expert_cache_bytes)?;
    engine.kv_dtype = crate::host_kv_types_from_env(crate::BudgetBackend::Cpu)
        .and_then(|types| crate::engine_kv_dtype("DeepSeek-V4", types))
        .map_err(|e| LoadError::UnsupportedFeature(DEEPSEEK4_ARCH.to_string(), e))?;
    engine.flash_attn = crate::host_flash_attn_from_env(crate::BudgetBackend::Cpu)
        .map_err(|e| LoadError::UnsupportedFeature(DEEPSEEK4_ARCH.to_string(), e))?;
    Ok(ServedEngine::Deepseek4(Box::new(engine)))
}

/// Open a `nemochonk` GGUF and build [`ServedEngine::Nemochonk`], its
/// routed experts streamed through a store of `expert_cache_bytes` when
/// given.
pub fn load_nemochonk_engine_from_path(
    path: &std::path::Path,
    expert_cache_bytes: Option<u64>,
) -> Result<ServedEngine, LoadError> {
    let file = frink_gguf::ShardedGguf::open(path)?;
    let mut engine = crate::models::nemochonk::load_nemochonk_engine(&file, expert_cache_bytes)?;
    engine.kv_dtype = crate::host_kv_types_from_env(crate::BudgetBackend::Cpu)
        .and_then(|types| crate::engine_kv_dtype("NemoChonk", types))
        .map_err(|e| LoadError::UnsupportedFeature(NEMOCHONK_ARCH.to_string(), e))?;
    engine.flash_attn = crate::host_flash_attn_from_env(crate::BudgetBackend::Cpu)
        .map_err(|e| LoadError::UnsupportedFeature(NEMOCHONK_ARCH.to_string(), e))?;
    Ok(ServedEngine::Nemochonk(Box::new(engine)))
}

/// Open a `zaya1` GGUF and build [`ServedEngine::Zaya1`], its routed
/// experts streamed through a store of `expert_cache_bytes` when given.
pub fn load_zaya1_engine_from_path(
    path: &std::path::Path,
    expert_cache_bytes: Option<u64>,
) -> Result<ServedEngine, LoadError> {
    let file = frink_gguf::ShardedGguf::open(path)?;
    let mut engine = crate::models::zaya1::load_zaya1_engine(&file, expert_cache_bytes)?;
    engine.kv_dtype = crate::host_kv_types_from_env(crate::BudgetBackend::Cpu)
        .and_then(|types| crate::engine_kv_dtype("ZAYA1", types))
        .map_err(|e| LoadError::UnsupportedFeature(ZAYA1_ARCH.to_string(), e))?;
    engine.flash_attn = crate::host_flash_attn_from_env(crate::BudgetBackend::Cpu)
        .map_err(|e| LoadError::UnsupportedFeature(ZAYA1_ARCH.to_string(), e))?;
    Ok(ServedEngine::Zaya1(Box::new(engine)))
}

/// Open a `metis16` GGUF and build [`ServedEngine::Metis16`], its routed
/// experts streamed through a store of `expert_cache_bytes` when given.
pub fn load_metis16_engine_from_path(
    path: &std::path::Path,
    expert_cache_bytes: Option<u64>,
) -> Result<ServedEngine, LoadError> {
    let file = frink_gguf::ShardedGguf::open(path)?;
    let mut engine = crate::models::metis16::load_metis16_engine(&file, expert_cache_bytes)?;
    engine.kv_dtype = crate::host_kv_types_from_env(crate::BudgetBackend::Cpu)
        .and_then(|types| crate::engine_kv_dtype("metis16", types))
        .map_err(|e| LoadError::UnsupportedFeature(METIS16_ARCH.to_string(), e))?;
    engine.flash_attn = crate::host_flash_attn_from_env(crate::BudgetBackend::Cpu)
        .map_err(|e| LoadError::UnsupportedFeature(METIS16_ARCH.to_string(), e))?;
    Ok(ServedEngine::Metis16(Box::new(engine)))
}

/// Open an `rwkv7` or `arwkv7` GGUF and build [`ServedEngine::Rwkv`]. It has
/// no K and V to keep at the cache types and no attention `-fa` chooses; the
/// types are still held to what an engine takes.
pub fn load_rwkv_engine_from_path(path: &std::path::Path) -> Result<ServedEngine, LoadError> {
    let file = frink_gguf::ShardedGguf::open(path)?;
    let engine = crate::models::rwkv::load_rwkv_engine(&file)?;
    crate::host_kv_types_from_env(crate::BudgetBackend::Cpu)
        .and_then(|types| crate::engine_kv_dtype("RWKV", types))
        .map_err(|e| LoadError::UnsupportedFeature(engine.hp.arch.to_string(), e))?;
    Ok(ServedEngine::Rwkv(Box::new(engine)))
}

/// Open a `t5` GGUF and build [`ServedEngine::T5`].
pub fn load_t5_engine_from_path(path: &std::path::Path) -> Result<ServedEngine, LoadError> {
    let refused = |e| LoadError::UnsupportedFeature(t5::ARCH.to_string(), e);
    let file = frink_gguf::ShardedGguf::open(path)?;
    let mut engine = t5::load_t5_engine(&file)?;
    engine.kv_dtype = crate::host_kv_types_from_env(crate::BudgetBackend::Cpu)
        .and_then(|types| crate::engine_kv_dtype("T5", types))
        .map_err(refused)?;
    engine.flash_attn =
        crate::host_flash_attn_from_env(crate::BudgetBackend::Cpu).map_err(refused)?;
    Ok(ServedEngine::T5(Box::new(engine)))
}

/// Open a `qwen4exp` GGUF and build [`ServedEngine::Qwen4exp`], its
/// routed experts streamed through a store of `expert_cache_bytes` when
/// given.
pub fn load_qwen4exp_engine_from_path(
    path: &std::path::Path,
    expert_cache_bytes: Option<u64>,
) -> Result<ServedEngine, LoadError> {
    let file = frink_gguf::ShardedGguf::open(path)?;
    let mut engine = crate::models::qwen4exp::load_qwen4exp_engine(&file, expert_cache_bytes)?;
    engine.kv_dtype = crate::host_kv_types_from_env(crate::BudgetBackend::Cpu)
        .and_then(|types| crate::engine_kv_dtype("Qwen4", types))
        .map_err(|e| LoadError::UnsupportedFeature(QWEN4EXP_ARCH.to_string(), e))?;
    engine.flash_attn = crate::host_flash_attn_from_env(crate::BudgetBackend::Cpu)
        .map_err(|e| LoadError::UnsupportedFeature(QWEN4EXP_ARCH.to_string(), e))?;
    Ok(ServedEngine::Qwen4exp(Box::new(engine)))
}

/// Open a `glm5-next` GGUF and build [`ServedEngine::Glm5Next`], its
/// routed experts streamed through a store of `expert_cache_bytes` when
/// given.
pub fn load_glm5_next_engine_from_path(
    path: &std::path::Path,
    expert_cache_bytes: Option<u64>,
) -> Result<ServedEngine, LoadError> {
    let file = frink_gguf::ShardedGguf::open(path)?;
    let mut engine = crate::models::glm5_next::load_glm5_next_engine(&file, expert_cache_bytes)?;
    engine.kv_dtype = crate::host_kv_types_from_env(crate::BudgetBackend::Cpu)
        .and_then(|types| crate::engine_kv_dtype("GLM-5.3-Flash", types))
        .map_err(|e| LoadError::UnsupportedFeature(GLM5_NEXT_ARCH.to_string(), e))?;
    engine.flash_attn = crate::host_flash_attn_from_env(crate::BudgetBackend::Cpu)
        .map_err(|e| LoadError::UnsupportedFeature(GLM5_NEXT_ARCH.to_string(), e))?;
    Ok(ServedEngine::Glm5Next(Box::new(engine)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// llama.cpp's MLA refusal, in its words: one type for both halves
    /// (`llama_init_from_model`), however each is spelled.
    #[test]
    fn mla_refuses_k_and_v_of_different_types() {
        let why = mla_kv_pair_refusal("q8_0", "f16").expect("a pair that differs");
        assert!(
            why.contains("does not support different K (q8_0) and V (f16) cache types"),
            "{why}"
        );
        assert_eq!(mla_kv_pair_refusal("f16", " F16 "), None);
    }

    #[test]
    fn llama_and_qwen3_select_generic_decoder() {
        assert_eq!(
            select_engine_kind("llama").unwrap(),
            SelectedEngineKind::GenericDecoder
        );
        assert_eq!(
            select_engine_kind("qwen3").unwrap(),
            SelectedEngineKind::GenericDecoder
        );
        assert_eq!(
            select_engine_kind("gemma3").unwrap(),
            SelectedEngineKind::GenericDecoder
        );
        assert_eq!(
            select_engine_kind("phi3").unwrap(),
            SelectedEngineKind::GenericDecoder
        );
        // `mixtral` was HERE and is not a generic-decoder row any
        // more: no converter writes that string, libllama refuses it,
        // and every real Mixtral checkpoint declares `llama` (which is
        // the first case in this test). See `capability::NO_UPSTREAM_ARCH`.
        assert_eq!(
            select_engine_kind("olmoe").unwrap(),
            SelectedEngineKind::GenericDecoder
        );
    }

    /// `mamba2` reaches the generic decoder since 2026-09-14
    /// (`layer_shapes::pure_recurrent_block`). RWKV-7 has an engine of its
    /// own, and RWKV-6 is refused by what it lacks.
    #[test]
    fn mamba_is_generic_and_only_rwkv_7_has_an_engine() {
        assert!(matches!(
            select_engine_kind("mamba2").unwrap(),
            SelectedEngineKind::GenericDecoder
        ));
        assert!(ensure_generic_decoder("mamba2").is_ok());
        for arch in RWKV_ARCHES {
            assert_eq!(select_engine_kind(arch).unwrap(), SelectedEngineKind::Rwkv);
            assert!(ensure_generic_decoder(arch).is_err());
        }
        for arch in ["rwkv6", "rwkv6qwen2"] {
            let why = select_engine_kind(arch).unwrap_err().to_string();
            assert!(why.contains("RWKV-6") && why.contains("#1242"), "{why}");
        }
    }

    #[test]
    fn deepseek2_is_mla_not_generic() {
        assert_eq!(
            select_engine_kind("deepseek2").unwrap(),
            SelectedEngineKind::Mla
        );
        assert!(ensure_generic_decoder("deepseek2").is_err());
    }

    #[test]
    fn glm4_is_generic_and_glm_dsa_is_the_dedicated_stack() {
        assert_eq!(
            select_engine_kind("glm4").unwrap(),
            SelectedEngineKind::GenericDecoder
        );
        assert!(ensure_generic_decoder("glm4").is_ok());
        assert_eq!(
            select_engine_kind("glm-dsa").unwrap(),
            SelectedEngineKind::MlaDsa
        );
    }

    #[test]
    fn gemma4_selects_dedicated_engine() {
        assert_eq!(
            select_engine_kind("gemma4").unwrap(),
            SelectedEngineKind::Gemma4
        );
        assert!(matches!(
            select_engine_kind("gemma4-assistant"),
            Err(EngineSelectError::OutOfScope(_, why)) if why.contains("--spec-type draft-mtp")
        ));
        assert!(ensure_generic_decoder("gemma4").is_err());
    }
}
