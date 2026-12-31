//! `glm-loop` (GLM-5.4): `src/models/glm-dsa.cpp` at the pin (`447c7e64`)
//! with `loop_end` set, on the shared engine of latent attention with an
//! indexer ([`crate::mla_dsa`]).
//!
//! It is `glm-dsa` ([`super::glm_dsa`]) with a range of its layers run twice
//! ([`crate::mla_dsa::looped`]). What is its own here: the keys that say
//! which, and what they may not say (`:72-83`).

use frink_gguf::{ShardedGguf, TensorSource};

use super::glm_dsa::{own_indexers, GLM_DSA};
use crate::loader::required::req_u64;
use crate::loader::LoadError;
use crate::mla_dsa::engine::{Header, MlaDsaEngine};
use crate::mla_dsa::header::{Family, Layers, Trunk};
use crate::mla_dsa::looped::LoopRange;

/// The architecture this file reads.
pub const GLM_LOOP_ARCH: &str = "glm-loop";

pub const GLM_LOOP: Family = Family {
    arch: GLM_LOOP_ARCH,
    name: "GLM-5.4",
    ..GLM_DSA
};

/// `LLAMA_MAX_LAYERS`, over the layers and the second pass' cache slots.
const MAX_LAYERS: usize = 512;

/// The keys of the loop and what llama.cpp throws "invalid GLM loop
/// configuration" on.
fn loop_range(
    file: &impl TensorSource,
    n_dense: usize,
    trunk: &Trunk,
) -> Result<LoopRange, LoadError> {
    let f = GLM_LOOP;
    let key = |name: &str| Ok::<_, LoadError>(req_u64(file, &f.key(name))? as usize);
    let (start, end) = (key("loop.start")?, key("loop.end")?);
    let (count, window) = (key("loop.count")?, key("attention.sliding_window")?);
    let n = trunk.n_layer;
    let no = |why: String| Err(f.no(format!("{why} (glm-dsa.cpp:79-82)")));
    if count != 2 {
        return no(format!(
            "`loop.count` = {count}: the graph runs the range twice"
        ));
    }
    if start >= end || end >= n {
        return no(format!(
            "`loop.start` = {start} and `loop.end` = {end} of {n} layers: the range must hold a \
             layer and leave one after it"
        ));
    }
    if end - start > MAX_LAYERS.saturating_sub(n) {
        return no(format!(
            "{n} layers and {} that run twice are more than {MAX_LAYERS}",
            end - start
        ));
    }
    if window == 0 || window as u64 > trunk.n_ctx_train {
        return no(format!(
            "`attention.sliding_window` = {window} is not in 1..={}",
            trunk.n_ctx_train
        ));
    }
    // A second pass is routed whatever its layer was (`:566`), and a dense
    // layer has no router: llama.cpp reads a tensor that is not there.
    if start < n_dense {
        return Err(f.no(format!(
            "layer {start} is dense (`leading_dense_block_count` = {n_dense}) and runs twice: \
             the second pass is a routed one (glm-dsa.cpp:566)"
        )));
    }
    Ok(LoopRange {
        layers: start..end,
        window,
    })
}

/// `load_arch_hparams` (`:32-100`).
pub fn read_hparams(file: &impl TensorSource) -> Result<Header, LoadError> {
    let f = GLM_LOOP;
    if file
        .metadata_u64(&f.key("nextn_predict_layers"))
        .unwrap_or(0)
        > 0
    {
        return Err(
            f.no("`nextn_predict_layers` is not 0: a loop has no MTP block \
                         (glm-dsa.cpp:79)"),
        );
    }
    let types = f.key("attention.indexer.types");
    if file.metadata(&types).is_none() {
        return Err(LoadError::MissingHparam(types));
    }
    let n_dense = file.metadata_u64(&f.key("leading_dense_block_count"));
    let mut looped = None;
    let mut header = f.read(file, |trunk| {
        looped = Some(loop_range(file, n_dense.unwrap_or(0) as usize, trunk)?);
        Layers::alike(f, trunk, own_indexers(f, file, trunk)?)
    })?;
    header.looped = looped;
    Ok(header)
}

/// Reads a `glm-loop` file into its engine.
pub fn load_glm_loop_engine(file: &ShardedGguf) -> Result<MlaDsaEngine, LoadError> {
    crate::mla_dsa::engine::load(file, read_hparams(file)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::required::testing::Edited;
    use frink_gguf::GgufValue::{self, Array, Bool, U32};

    fn read(edits: &[(&str, Option<GgufValue>)]) -> Result<Header, LoadError> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
        let file = ShardedGguf::open(format!("{dir}/glm_loop_tiny.gguf")).unwrap();
        let edits = edits.iter().map(|(k, v)| (GLM_LOOP.key(k), v.clone()));
        read_hparams(&Edited {
            file: &file,
            edits: edits.collect(),
        })
    }

    #[test]
    fn the_keys_say_which_layers_run_twice() {
        let h = read(&[]).expect("a converter-written file loads");
        let looped = LoopRange {
            layers: 2..4,
            window: 5,
        };
        assert_eq!(h.looped, Some(looped));
        assert_eq!(h.own_indexer, [true, true, false, true, false, true]);
    }

    /// Each condition of `:79-82`, one at a time.
    #[test]
    fn what_llama_cpp_calls_an_invalid_loop_is_refused_by_name() {
        for (name, value, says) in [
            ("loop.count", 1, "`loop.count` = 1"),
            ("loop.count", 3, "`loop.count` = 3"),
            ("loop.start", 4, "`loop.start` = 4"),
            ("loop.end", 6, "`loop.end` = 6"),
            ("nextn_predict_layers", 1, "no MTP block"),
            (
                "attention.sliding_window",
                0,
                "`attention.sliding_window` = 0",
            ),
            (
                "attention.sliding_window",
                513,
                "`attention.sliding_window` = 513",
            ),
            ("leading_dense_block_count", 3, "layer 2 is dense"),
        ] {
            let err = read(&[(name, Some(U32(value)))])
                .expect_err(name)
                .to_string();
            assert!(err.contains(says), "{name} = {value}: {err}");
        }
        let shared = Array([false, true, false, true, false, true].map(Bool).to_vec());
        let err = read(&[("attention.indexer.types", Some(shared))]).expect_err("shared");
        assert!(
            err.to_string().contains("layer 0 is a shared indexer"),
            "{err}"
        );
    }

    /// `:71`: the types have no default here, and the loop's keys none at all.
    #[test]
    fn the_keys_of_the_loop_are_required() {
        for name in [
            "loop.start",
            "loop.end",
            "loop.count",
            "attention.sliding_window",
            "attention.indexer.types",
        ] {
            let err = read(&[(name, None)]).expect_err(name).to_string();
            assert!(err.contains(&GLM_LOOP.key(name)), "{err}");
        }
    }

    /// 512 slots, the second pass' among them.
    #[test]
    fn more_layers_than_llama_cpp_has_slots_for_are_refused() {
        let trunk = |n_layer| Trunk {
            n_layer,
            n_ctx_train: 512,
            heads: vec![4],
            attn: read(&[]).unwrap().attn[0].clone(),
        };
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
        let file = ShardedGguf::open(format!("{dir}/glm_loop_tiny.gguf")).unwrap();
        assert!(loop_range(&file, 1, &trunk(510)).is_ok());
        let err = loop_range(&file, 1, &trunk(511)).unwrap_err().to_string();
        assert!(err.contains("more than 512"), "{err}");
    }
}
