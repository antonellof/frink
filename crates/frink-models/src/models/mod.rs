//! Per-architecture definitions (ADR 0003).
//!
//! [`facts::ArchFacts`] is what the loaders read about an architecture.
//! [`facts::ArchFacts::of`] answers from the [`REGISTRY`] entry that
//! names it, and from the legacy name-keyed tables
//! ([`facts::ArchFacts::from_tables`]) for every architecture that has
//! not moved yet. One file per llama.cpp `src/models/<arch>.cpp`.

pub mod afmoe;
pub mod aion;
pub mod apertus;
pub mod arcee;
pub mod arctic;
pub mod arwkv7;
pub mod baichuan;
pub mod bailingmoe;
pub mod bailingmoe2;
pub mod bailingmoe3;
pub mod beam;
pub mod bienenelfe1;
pub mod bitnet;
pub mod bloom;
pub mod chatglm;
pub mod clover_moe;
pub mod codeshell;
pub mod cogvlm;
pub mod cohere2;
pub mod cohere2moe;
pub mod command_r;
pub mod dbrx;
pub mod deci;
pub mod deepseek;
pub mod deepseek2_ocr;
pub mod deepseek32;
pub mod deepseek4;
pub mod deepseek41;
pub mod domynedge;
pub mod dots1;
pub mod dots3note;
pub mod dream;
pub mod ergo;
pub mod ernie4_5;
pub mod ernie4_5_moe;
pub mod exaone;
pub mod exaone4;
pub mod exaone_moe;
pub mod facts;
pub mod falcon;
pub mod falcon_h1;
pub mod flint;
pub mod gemma;
pub mod gemma2;
pub mod gemma3;
pub mod gemma3n;
pub mod gemma4_assistant;
pub mod gemma_embedding;
pub mod gemma_embedding2;
pub mod glm4;
pub mod glm4moe;
pub mod glm5_next;
pub mod glm_dsa;
pub mod glm_loop;
pub mod gpt2;
pub mod gpt_oss;
pub mod gptneox;
pub mod granite;
pub mod granite_hybrid;
pub mod granite_moe;
pub mod granite_swa;
pub mod granite_switch;
pub mod grok;
pub mod grovemoe;
pub mod hrm_text;
pub mod hunyuan_dense;
pub mod hunyuan_moe;
pub mod hy_v3;
pub mod hy_v4;
pub mod hy_v4_flash;
pub mod inkling2;
pub mod inkling2_loop;
pub mod internlm2;
pub mod jais;
pub mod jais2;
pub mod jamba;
pub mod k2_horizon;
pub mod kimi_k3;
pub mod kimi_k31;
pub mod kimi_linear;
pub mod laguna;
pub mod lfm2;
pub mod lfm2moe;
pub mod lfm3;
pub mod limite;
pub mod llada;
pub mod llama;
pub mod llama4;
pub mod llama_embed;
pub mod load_throws;
pub mod maincoder;
pub mod maion_coder;
pub mod mamba;
pub mod mamba2;
pub mod maple;
pub mod mellum;
pub mod metis16;
pub mod mimo2;
pub mod minicpm;
pub mod minicpm3;
pub mod minicpm5_moe;
pub mod minimax_01;
pub mod minimax_m2;
pub mod minimax_m3;
pub mod mistral3;
pub mod mistral_large4;
pub mod modern_bert;
pub mod mpt;
pub mod muse_glimmer;
pub mod muse_spark;
pub mod nanbeige;
pub mod nemochonk;
pub mod nemotron;
pub mod nemotron_h;
pub mod nemotron_h_moe;
pub mod nomic_bert_moe;
pub mod olmo;
pub mod olmo2;
pub mod olmoe;
pub mod openelm;
pub mod orion;
pub mod paddleocr;
pub mod pangu_embedded;
pub mod phi2;
pub mod phi3;
pub mod phimoe;
pub mod plamo;
pub mod plamo2;
pub mod plamo3;
pub mod quark;
pub mod qwen;
pub mod qwen2;
pub mod qwen2moe;
pub mod qwen2vl;
pub mod qwen3;
pub mod qwen35;
pub mod qwen35moe;
pub mod qwen3moe;
pub mod qwen3next;
pub mod qwen3vl;
pub mod qwen3vlmoe;
pub mod qwen4exp;
pub mod raon1;
pub mod refact;
mod refused_keys;
pub mod ricursive;
pub mod rwkv;
pub mod rwkv6;
pub mod rwkv6_base;
pub mod rwkv6qwen2;
pub mod rwkv7;
pub mod rwkv7_base;
pub mod seed_oss;
pub mod smallthinker;
pub mod smollm3;
pub mod spark2_5;
pub mod stablelm;
pub mod starcoder;
pub mod starcoder2;
pub mod step35;
pub mod t5;
pub mod t5encoder;
pub mod talkie;
pub mod xing4_0;
pub mod xverse;
pub mod zaya1;

#[cfg(test)]
mod tests;

pub use facts::{ArchFacts, HparamRules};

use crate::arch::ArchProfile;

/// One architecture as llama.cpp defines it.
#[derive(Debug, Clone, Copy)]
pub struct ModelDef {
    /// Every `general.architecture` string this definition answers for.
    /// The first is the llama.cpp spelling; any other is a frink alias
    /// that runs the same graph with the same rows.
    pub names: &'static [&'static str],
    /// The llama.cpp file the facts were read from.
    pub source: &'static str,
    /// The catalog row of [`Self::names`]' first name; every other name
    /// gets the same row under its own spelling.
    /// `crate::arch::architecture_catalog` is built from these at
    /// compile time, and the build fails when `profile.gguf_name` is not
    /// `names[0]` or a name has a second row.
    pub profile: ArchProfile,
    /// Every table row, stated here instead of in the legacy tables.
    /// `profile` and `audited` stay `None` / `false`: [`ArchFacts::of`]
    /// fills in the catalog row of the name it was asked for and the
    /// audited flag from [`Self::evidence`].
    pub facts: ArchFacts,
    /// Why the generic path is trusted for these names, or `None` for
    /// an unaudited row. [`AUDITED`] (`capability::AUDITED_GENERIC_GQA`)
    /// is every name of every definition that has it.
    pub evidence: Option<&'static str>,
}

/// Every architecture that has moved out of the legacy tables.
pub const REGISTRY: &[ModelDef] = &[
    llama::DEF,
    granite::DEF,
    granite_moe::DEF,
    olmo::DEF,
    olmo2::DEF,
    exaone4::DEF,
    qwen::DEF,
    qwen2::DEF,
    qwen2moe::DEF,
    qwen2vl::DEF,
    qwen3::DEF,
    qwen3vl::DEF,
    qwen3vlmoe::DEF,
    paddleocr::DEF,
    deepseek2_ocr::DEF,
    cogvlm::DEF,
    aion::DEF,
    qwen3moe::DEF,
    bienenelfe1::DEF,
    flint::DEF,
    beam::DEF,
    maion_coder::DEF,
    muse_spark::DEF,
    k2_horizon::DEF,
    minicpm5_moe::DEF,
    ricursive::DEF,
    limite::DEF,
    domynedge::DEF,
    ergo::DEF,
    granite_switch::DEF,
    olmoe::DEF,
    dots1::DEF,
    phimoe::DEF,
    dbrx::DEF,
    grok::DEF,
    gpt_oss::DEF,
    llama4::DEF,
    stablelm::DEF,
    gptneox::DEF,
    phi2::DEF,
    falcon::DEF,
    plamo::DEF,
    command_r::DEF,
    cohere2::DEF,
    cohere2moe::DEF,
    bloom::DEF,
    refact::DEF,
    baichuan::DEF,
    mpt::DEF,
    jais::DEF,
    gpt2::DEF,
    starcoder::DEF,
    gemma2::DEF,
    gemma3::DEF,
    mellum::DEF,
    plamo3::DEF,
    maple::DEF,
    spark2_5::DEF,
    granite_swa::DEF,
    afmoe::DEF,
    exaone_moe::DEF,
    laguna::DEF,
    smallthinker::DEF,
    muse_glimmer::DEF,
    step35::DEF,
    mimo2::DEF,
    lfm3::DEF,
    quark::DEF,
    hunyuan_dense::DEF,
    hunyuan_moe::DEF,
    maincoder::DEF,
    talkie::DEF,
    arctic::DEF,
    bailingmoe::DEF,
    bailingmoe2::DEF,
    deepseek::DEF,
    ernie4_5::DEF,
    ernie4_5_moe::DEF,
    seed_oss::DEF,
    apertus::DEF,
    arcee::DEF,
    codeshell::DEF,
    jais2::DEF,
    nemotron::DEF,
    orion::DEF,
    pangu_embedded::DEF,
    starcoder2::DEF,
    xverse::DEF,
    exaone::DEF,
    chatglm::DEF,
    openelm::DEF,
    deci::DEF,
    minicpm::DEF,
    smollm3::DEF,
    bitnet::DEF,
    gemma::DEF,
    glm4::DEF,
    glm4moe::DEF,
    hrm_text::DEF,
    internlm2::DEF,
    mistral3::DEF,
    nanbeige::DEF,
    phi3::DEF,
    mamba::DEF,
    mamba2::DEF,
    jamba::DEF,
    falcon_h1::DEF,
    granite_hybrid::DEF,
    granite_hybrid::ALIAS_DEF,
    lfm2::DEF,
    lfm2moe::DEF,
    minimax_01::DEF,
    minimax_m2::DEF,
    nemotron_h::DEF,
    nemotron_h_moe::DEF,
    plamo2::DEF,
    qwen35::DEF,
    qwen35moe::DEF,
    qwen3next::DEF,
    clover_moe::DEF,
    hy_v3::DEF,
    minicpm3::DEF,
    grovemoe::DEF,
];

/// How many names [`AUDITED`] holds: every name of every definition with
/// evidence.
const fn audited_len() -> usize {
    let mut n = 0;
    let mut i = 0;
    while i < REGISTRY.len() {
        if REGISTRY[i].evidence.is_some() {
            n += REGISTRY[i].names.len();
        }
        i += 1;
    }
    n
}

const AUDITED_NAMES: [&str; audited_len()] = {
    let mut out = [""; audited_len()];
    let mut k = 0;
    let mut i = 0;
    while i < REGISTRY.len() {
        if REGISTRY[i].evidence.is_some() {
            let names = REGISTRY[i].names;
            let mut j = 0;
            while j < names.len() {
                out[k] = names[j];
                k += 1;
                j += 1;
            }
        }
        i += 1;
    }
    out
};

/// Every architecture whose use of the shared generic path is backed by
/// evidence, in registry order: the names of each [`ModelDef`] whose
/// [`ModelDef::evidence`] is `Some` (plan step 10, #403). Derived at
/// compile time, so a definition cannot be audited in one place and not
/// the other; `capability::AUDITED_GENERIC_GQA` is this list.
pub const AUDITED: &[&str] = &AUDITED_NAMES;

/// The registry entry naming `arch`.
pub fn find(arch: &str) -> Option<&'static ModelDef> {
    REGISTRY.iter().find(|def| def.names.contains(&arch))
}
