//! `mistral-large4` (Mistral Large 4): `src/models/mistral-large4.cpp` at
//! the pin (`447c7e64`), on the shared engine of latent attention with an
//! indexer ([`crate::mla_dsa`]).
//!
//! What is its own:
//!
//! - the queries are made of the layer's input by `attn_q`, without a query
//!   latent, and each head's is multiplied by a gain that grows with the
//!   logarithm of the position (`:236-245,345`). The indexer's queries have
//!   a norm of their own and such a gain too (`:280-290`);
//! - some layers rotate nothing. There the whole head goes through
//!   `attn_k_b`, and a row keeps the width of the others' (`:247-252`);
//! - a layer may read the rows of an earlier one (`:36-42,349-352`);
//! - the rotated pairs have learned divisors, the same for every layer and
//!   the indexers (`:90,173-180`), and YaRN no magnitude (`:223-224`);
//! - the logits are capped by a `tanh` (`:472-476`), and a router has no
//!   `exp_probs_b` (`:444`).

use frink_gguf::{ShardedGguf, TensorSource};

use crate::layer_shapes::read_u64_per_layer;
use crate::loader::LoadError;
use crate::mla_dsa::engine::{Header, MlaDsaEngine};
use crate::mla_dsa::header::{Family, Layers, Trunk};
use crate::mla_dsa::Pairing;
use crate::mla_yarn::YarnLogMul;

/// The architecture this file reads.
pub const MISTRAL_LARGE4_ARCH: &str = "mistral-large4";

pub const MISTRAL_LARGE4: Family = Family {
    arch: MISTRAL_LARGE4_ARCH,
    name: "Mistral Large 4",
    source: "mistral-large4.cpp",
    index_pairs: Pairing::Norm,
    k_norm_eps: None,
    query_latent: false,
    learned_freqs: true,
    yarn: Ok(YarnLogMul::Unscaled),
    gating_optional: false,
    bias_optional: true,
};

/// The layer whose rows each layer reads, its own by default (`:36-42`).
fn row_sources(
    file: &impl TensorSource,
    n_layer: usize,
    turns: &[bool],
) -> Result<Vec<Option<usize>>, LoadError> {
    let f = MISTRAL_LARGE4;
    let name = f.key("attention.kv_source_map");
    let Some(from) = read_u64_per_layer(file, &name, n_layer)? else {
        return Ok(vec![None; n_layer]);
    };
    let one = |il: usize| {
        let source = from[il] as usize;
        if source == il {
            return Ok(None);
        }
        let why = match () {
            _ if source > il => "which comes after it",
            _ if from[source] as usize != source => "which has no rows of its own",
            _ if turns[source] != turns[il] => "and only one of the two rotates",
            _ => return Ok(Some(source)),
        };
        Err(f.no(format!(
            "`{name}`: layer {il} reads the rows of layer {source}, {why}; llama.cpp throws \
             \"invalid KV source layer\" (mistral-large4.cpp:38-42)"
        )))
    };
    (0..n_layer).map(one).collect()
}

/// What sets the layers apart (`:28-42`).
fn layers(file: &impl TensorSource, trunk: &Trunk) -> Result<Layers, LoadError> {
    let f = MISTRAL_LARGE4;
    let flags = |name: &str| {
        let flags = f.layer_flags(file, name, trunk.n_layer)?;
        Ok::<_, LoadError>(flags.unwrap_or(vec![true; trunk.n_layer]))
    };
    let own_indexer = flags("attention.indexer.types")?;
    if own_indexer.first() == Some(&false) {
        return Err(f.no(format!(
            "`{}` gives layer 0 no indexer: llama.cpp throws \"the first layer must have a full \
             indexer\" (mistral-large4.cpp:32-34)",
            f.key("attention.indexer.types")
        )));
    }
    let turns = flags("attention.rope_pattern")?;
    let rows_from = row_sources(file, trunk.n_layer, &turns)?;
    let mut layers = Layers::alike(f, trunk, own_indexer)?;
    for ((of, turns), rows_from) in layers.attn.iter_mut().zip(turns).zip(rows_from) {
        of.ssmax = true;
        of.shape.rows_from = rows_from;
        if !turns {
            of.shape.blank = of.shape.rope.take().map_or(0, |r| r.n_rot);
        }
    }
    Ok(layers)
}

/// `load_arch_hparams` (`:6-61`).
pub fn read_hparams(file: &impl TensorSource) -> Result<Header, LoadError> {
    let f = MISTRAL_LARGE4;
    let mut header = f.read(file, |trunk| layers(file, trunk))?;
    let bias = (0..header.hp.n_layer).map(|il| format!("blk.{il}.exp_probs_b.bias"));
    if let Some(name) = bias.into_iter().find(|n| file.find_tensor(n).is_some()) {
        return Err(f.no(format!(
            "`{name}`: the graph reads no such tensor (mistral-large4.cpp:444), and llama.cpp \
             refuses a file with one it does not read"
        )));
    }
    let cap = file.metadata_f32(&f.key("final_logit_softcapping"));
    // An odd function of an odd function: the sign makes no difference.
    header.hp.logit_cap = cap.map(f32::abs).filter(|&cap| cap != 0.0);
    Ok(header)
}

/// Reads a `mistral-large4` file into its engine.
pub fn load_mistral_large4_engine(file: &ShardedGguf) -> Result<MlaDsaEngine, LoadError> {
    crate::mla_dsa::engine::load(file, read_hparams(file)?)
}
