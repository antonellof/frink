//! `qwen4exp` (Qwen4-35B-A3B): `src/models/qwen4exp.cpp` at the pinned commit.
//!
//! This is a hybrid architecture with:
//!
//! - **Hyper-Connection (HC)** multi-stream residual mixing: 4 parallel
//!   residual streams instead of layer norms, with per-token gated merge
//!   (`build_hc_mix`) and scatter back (`build_hc_combine`).
//!
//! - **Gated Delta-Network (GDN)** linear attention on recurrent layers
//!   (every layer except every 4th), using `crate::gdn` with V heads TILED
//!   over K heads.
//!
//! - **Full attention** on non-recurrent layers (every 4th layer by default),
//!   with the gate interleaved inside `attn_q` and per-head QK norm.
//!
//! - **QSA (Quantized Sparse Attention)** indexer for block-sparse attention:
//!   selects which KV cells to attend to via lightning-indexer-style scoring
//!   with pooled keys.
//!
//! - **PLE (Per-Layer Embeddings)** n-gram hash embeddings on the PLE layers.
//!
//! - **MoE FFN** with shared experts and a sigmoid gate on the shared expert.
//!
//! # Tensor layout
//!
//! - `tok_embd.weight`: `{n_embd, n_vocab}` (no bias)
//! - `output.weight`: optional, falls back to `tok_embd` if absent
//! - Per-layer:
//!   - `blk.N.attn_qkv.weight`, `blk.N.attn_output.weight` (full attention)
//!   - `blk.N.attn_qkv.weight`, `blk.N.ssm_*` (GDN linear attention)
//!   - `blk.N.hc_attn_*`, `blk.N.hc_ffn_*` (hyper-connection weights)
//!   - `blk.N.ffn_*_exps` (MoE experts)
//!   - `blk.N.ple_*` (PLE on PLE layers)
//!
//! # Which layers
//!
//! `qwen4exp.cpp:17-24`: linear attention everywhere except every
//! `full_attention_interval`-th layer (default 4). The file may carry
//! `attention.recurrent_layers` as a bool array; otherwise the interval rule
//! decides.
//!
//! Evidence: `tests/qwen4exp_graphs.rs`, against libllama (TODO: implement).

use super::facts::{ArchFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::{ArchProfile, DecoderFamily, MemoryKind, QkNormStyle, TriageClass};
use crate::norm_sites::{NormSites, StoredNorm};

pub const FACTS: ArchFacts = ArchFacts {
    topology: TopologyFacts {
        reads_nextn: true,
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        norm_sites: NormSites {
            ffn: Some(StoredNorm::required(&["post_attention_norm"])),
            post_attn: None,
            ..NormSites::GENERIC
        },
        q_gate_interleaved: true,
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["qwen4exp"],
    source: "src/models/qwen4exp.cpp",
    // Qwen4-exp (Qwen4-35B-A3B, 40 layers) is a hybrid architecture with:
    // - Hyper-Connection (HC) multi-stream residual mixing (4 parallel streams)
    // - Gated Delta-Network (GDN) linear attention on recurrent layers
    // - Full attention on non-recurrent layers (every 4th by default)
    // - QSA (Quantized Sparse Attention) indexer
    // - PLE (Per-Layer Embeddings) on PLE layers
    // - MoE FFN with shared experts
    //
    // The architecture builds on `qwen35`'s foundation with the addition of
    // hyper-connection mixing and the QSA indexer.
    profile: ArchProfile::gqa_neox("qwen4exp")
        .with_family(DecoderFamily::Hybrid)
        .with_memory(MemoryKind::Hybrid)
        .with_qk_norm(QkNormStyle::PerHead)
        .triaged(
            TriageClass::NewCode,
            "a GATED DELTA-NET over a hybrid memory INDEX (`src/models/qwen4exp.cpp`, \
             `llama-memory-hybrid-idx.h:1-20`): a memory class frink does not have, which \
             selects -- by a block-sparse QSA indexer and a pooled-KV score (`:84-149`, \
             the PLE n-gram hash with one constant set per layer) -- which KV cells each \
             layer reads, so no decoder body can serve it",
        ),
    facts: FACTS,
    // The delta-net half is `crate::gdn`'s tested seam; the hybrid memory \
    // INDEX, the QSA indexer and the PLE hash are not yet served, so the \
    // graph is refused by name on them while the facts above stay real for \
    // the trunk frink does load.
    evidence: None,
};
