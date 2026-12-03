//! `load_arch_hparams` and `load_arch_tensors` of `inkling2.cpp`
//! (`:4-158`), and the loop's on top (`inkling2-loop.cpp:7-63`).

use frink_core::kv_store::KvDtype;
use frink_core::weight_matrix::WeightMatrix;
use frink_core::Tensor;
use frink_gguf::{GgufValue, ShardedGguf, TensorSource};

use super::{
    AttnInputs, Inkling2Engine, Inkling2Hparams, Inkling2Layer, Inkling2Weights, INKLING2_ARCHES,
};
use crate::loader::{load_f32_vec, load_weight_matrix, split_expert_tensor, LoadError};

fn refuse(arch: &str, why: impl Into<String>) -> LoadError {
    LoadError::UnsupportedFeature(arch.to_string(), why.into())
}

fn req_u64(file: &impl TensorSource, key: &str) -> Result<u64, LoadError> {
    file.metadata_u64(key)
        .ok_or_else(|| LoadError::MissingHparam(key.to_string()))
}

fn req_f32(file: &impl TensorSource, key: &str) -> Result<f32, LoadError> {
    file.metadata_f32(key)
        .ok_or_else(|| LoadError::MissingHparam(key.to_string()))
}

/// `ml.get_key_or_arr`: a scalar for every layer, or one per layer.
fn per_layer(
    file: &impl TensorSource,
    key: &str,
    n: usize,
    required: bool,
) -> Result<Option<Vec<usize>>, LoadError> {
    let got = crate::layer_shapes::read_u64_per_layer(file, key, n)?;
    match got {
        Some(v) => Ok(Some(v.into_iter().map(|x| x as usize).collect())),
        None if required => Err(LoadError::MissingHparam(key.to_string())),
        None => Ok(None),
    }
}

/// `ml.get_arr(sliding_window_pattern)`: one bool per layer.
fn swa_pattern(file: &impl TensorSource, key: &str) -> Result<Vec<bool>, LoadError> {
    match file.metadata(key) {
        Some(GgufValue::Array(items)) => items
            .iter()
            .map(|v| match v {
                GgufValue::Bool(b) => Ok(*b),
                other => v.as_u64().map(|u| u != 0).ok_or_else(|| {
                    LoadError::UnsupportedFeature(key.to_string(), format!("entry {other:?}"))
                }),
            })
            .collect(),
        Some(other) => Err(LoadError::UnsupportedFeature(
            key.to_string(),
            format!("not an array: {other:?}"),
        )),
        None => Err(LoadError::MissingHparam(key.to_string())),
    }
}

/// `load_arch_hparams` (`:4-82`) after the common loader's reads
/// (`llama-model.cpp:1608-1773`) of the keys this graph uses.
pub fn read_hparams(file: &impl TensorSource) -> Result<Inkling2Hparams, LoadError> {
    let arch = file
        .metadata_str("general.architecture")
        .ok_or_else(|| LoadError::MissingHparam("general.architecture".into()))?
        .to_string();
    if !INKLING2_ARCHES.contains(&arch.as_str()) {
        return Err(LoadError::UnsupportedArchitecture(arch));
    }
    let k = |s: &str| format!("{arch}.{s}");
    let n_layer = req_u64(file, &k("block_count"))? as usize;
    if n_layer == 0 || n_layer > 512 {
        return Err(LoadError::ImplausibleHparam(
            k("block_count"),
            n_layer as u64,
            "llama.cpp takes 1..=512 layers".into(),
        ));
    }
    if file.metadata_u64(&k("nextn_predict_layers")).unwrap_or(0) != 0 {
        // The loop refuses NextN layers (`inkling2-loop.cpp:20`), and the
        // plain graph would run them as trunk layers; neither is served.
        return Err(refuse(
            &arch,
            "NextN layers (`nextn_predict_layers`) are not served",
        ));
    }
    let counts = crate::expert_counts::read_expert_counts(file, &arch, n_layer)?;
    if counts.n_expert_groups > 1 {
        return Err(refuse(
            &arch,
            "grouped expert routing is not served for inkling2",
        ));
    }
    let n_embd = req_u64(file, &k("embedding_length"))? as usize;
    let n_head = per_layer(file, &k("attention.head_count"), n_layer, true)?.unwrap_or_default();
    let n_head_kv =
        per_layer(file, &k("attention.head_count_kv"), n_layer, false)?.unwrap_or(n_head.clone());
    let head_default = n_embd / n_head[0].max(1);
    let get = |s: &str, d: usize| file.metadata_u64(&k(s)).map_or(d, |v| v as usize);
    let head_dim_full = get("attention.key_length", head_default);
    let v_full = get("attention.value_length", head_default);
    let head_dim_swa = get("attention.key_length_swa", head_dim_full);
    let v_swa = get("attention.value_length_swa", v_full);

    let hp = Inkling2Hparams {
        n_layer,
        n_embd,
        head_dim_full,
        head_dim_swa,
        n_expert: counts.n_expert as usize,
        n_expert_used: counts.used_per_layer.iter().map(|&u| u as usize).collect(),
        n_ff_exp: per_layer(file, &k("expert_feed_forward_length"), n_layer, true)?
            .unwrap_or_default(),
        rms_eps: req_f32(file, &k("attention.layer_norm_rms_epsilon"))?,
        qk_clip: req_f32(file, &k("attention.qk_clip"))?,
        attn_res_block: req_u64(file, &k("attn_res.block_size"))? as usize,
        n_conv: req_u64(file, &k("shortconv.l_cache"))? as usize,
        n_rel: req_u64(file, &k("attention.relative_length"))? as usize,
        rel_extent: req_u64(file, &k("attention.relative_extent"))? as usize,
        rel_clip: req_f32(file, &k("attention.relative_clip"))?,
        log_scale_floor: req_u64(file, &k("attention.log_scale_floor"))? as u32,
        log_scale_alpha: req_f32(file, &k("attention.log_scale_alpha"))?,
        n_vocab_padded: req_u64(file, &k("vocab_size"))? as usize,
        n_vocab: req_u64(file, &k("vocab_size_unpadded"))? as usize,
        situ_beta: req_f32(file, &k("activation.situ_beta"))?,
        situ_linear_beta: req_f32(file, &k("activation.situ_linear_beta"))?,
        expert_weights_scale: file.metadata_f32(&k("expert_weights_scale")).unwrap_or(0.0),
        final_softcap: file
            .metadata_f32(&k("final_logit_softcapping"))
            .unwrap_or(0.0),
        n_swa: req_u64(file, &k("attention.sliding_window"))? as usize,
        is_swa: swa_pattern(file, &k("attention.sliding_window_pattern"))?,
        n_head,
        n_head_kv,
        arch: arch.clone(),
    };
    validate(&hp, v_full, v_swa)?;
    Ok(hp)
}

/// `:38-77`, in upstream's words.
fn validate(hp: &Inkling2Hparams, v_full: usize, v_swa: usize) -> Result<(), LoadError> {
    let arch = &hp.arch;
    if hp.is_swa.len() != hp.n_layer
        || hp.n_rel == 0
        || hp.rel_extent == 0
        || hp.n_swa == 0
        || hp.attn_res_block == 0
        || hp.log_scale_floor == 0
        || !(2..=64).contains(&hp.n_conv)
        || hp.rel_extent > i32::MAX as usize
        || hp.n_swa > i32::MAX as usize
        || hp.n_vocab == 0
        || hp.n_vocab > hp.n_vocab_padded
    {
        return Err(refuse(
            arch,
            "invalid dimensions, vocabulary, or layer pattern (inkling2.cpp:38-43)",
        ));
    }
    for v in [
        hp.rms_eps,
        hp.qk_clip,
        hp.rel_clip,
        hp.situ_beta,
        hp.situ_linear_beta,
    ] {
        if !v.is_finite() || v <= 0.0 {
            return Err(refuse(
                arch,
                "normalization, clipping and scaling parameters must be finite and positive \
                 (inkling2.cpp:45-49)",
            ));
        }
    }
    if !hp.log_scale_alpha.is_finite() || hp.log_scale_alpha < 0.0 {
        return Err(refuse(
            arch,
            "invalid logarithmic scale (inkling2.cpp:51-53)",
        ));
    }
    for il in 0..hp.n_layer {
        let (nh, nkv) = (hp.n_head[il], hp.n_head_kv[il]);
        let v = if hp.is_swa[il] { v_swa } else { v_full };
        if nkv == 0
            || !nh.is_multiple_of(nkv)
            || hp.head_dim(il) != v
            || hp.n_expert_used[il] == 0
            || hp.n_expert_used[il] > hp.n_expert
            || hp.n_ff_exp[il] == 0
        {
            return Err(refuse(
                arch,
                format!(
                    "invalid attention or expert dimensions on layer {il} (inkling2.cpp:66-70)"
                ),
            ));
        }
    }
    Ok(())
}

/// A tensor's shape against the one `create_tensor` asks for, in ggml
/// order (`ne[0]` first). A trailing 1 is the same shape.
fn check_shape(file: &impl TensorSource, name: &str, want: &[usize]) -> Result<(), LoadError> {
    let info = file.find_tensor(name).ok_or_else(|| {
        LoadError::UnsupportedFeature(
            name.to_string(),
            "absent; llama.cpp creates it REQUIRED (flag 0)".into(),
        )
    })?;
    let mut got: Vec<usize> = info.shape.iter().map(|&d| d as usize).collect();
    let mut want = want.to_vec();
    while got.len() > 1 && got.last() == Some(&1) {
        got.pop();
    }
    while want.len() > 1 && want.last() == Some(&1) {
        want.pop();
    }
    if got != want {
        return Err(LoadError::UnsupportedFeature(
            name.to_string(),
            format!("shape {got:?}, llama.cpp's create_tensor asks for {want:?}"),
        ));
    }
    Ok(())
}

/// An F32 `[cols, rows]` tensor as a row-major matrix, for the small
/// tables this graph multiplies by.
fn f32_matrix(
    file: &impl TensorSource,
    name: &str,
    cols: usize,
    rows: usize,
) -> Result<WeightMatrix, LoadError> {
    check_shape(file, name, &[cols, rows])?;
    let data = load_f32_vec(file, name)?;
    Ok(WeightMatrix::F32(Tensor::new(data, vec![rows, cols])))
}

/// `load_arch_tensors` (`:84-158`) for physical layer `i`.
fn load_layer(
    file: &impl TensorSource,
    hp: &Inkling2Hparams,
    i: usize,
) -> Result<Inkling2Layer, LoadError> {
    let n_embd = hp.n_embd;
    let (nh, nkv, hd) = (hp.n_head[i], hp.n_head_kv[i], hp.head_dim(i));
    let (n_rel, n_conv, n_ff) = (hp.n_rel, hp.n_conv, hp.n_ff_exp[i]);
    let t = |s: &str| format!("blk.{i}.{s}.weight");
    let mat = |s: &str, dims: &[usize]| -> Result<WeightMatrix, LoadError> {
        check_shape(file, &t(s), dims)?;
        load_weight_matrix(file, &t(s))
    };
    let vec = |s: &str, dims: &[usize]| -> Result<Vec<f32>, LoadError> {
        check_shape(file, &t(s), dims)?;
        load_f32_vec(file, &t(s))
    };
    let inputs = if hp.is_swa[i] {
        AttnInputs::Sliding {
            attn_norm: vec("attn_norm", &[n_embd])?,
        }
    } else {
        AttnInputs::Full {
            q_norm: vec("attn_q_inp_norm", &[n_embd])?,
            k_norm: vec("attn_k_inp_norm", &[n_embd])?,
            v_norm: vec("attn_v_inp_norm", &[n_embd])?,
            k_conv_proj: Box::new(mat("attn_k_conv_proj", &[n_embd, n_conv * nkv])?),
            v_conv_proj: Box::new(mat("attn_v_conv_proj", &[n_embd, n_conv * nkv])?),
        }
    };
    let attn_res_query = if i > 0 {
        let n_q = if hp.is_swa[i] { 1 } else { 3 };
        Some(vec("attn_res_query", &[n_embd, n_q])?)
    } else {
        None
    };
    let probs_b = format!("blk.{i}.exp_probs_b.bias");
    let exp_probs_b = if file.find_tensor(&probs_b).is_some() {
        check_shape(file, &probs_b, &[hp.n_expert])?;
        Some(load_f32_vec(file, &probs_b)?)
    } else {
        None
    };
    let gate_up_name = t("ffn_gate_up_exps");
    check_shape(file, &gate_up_name, &[n_embd, 2 * n_ff, hp.n_expert])?;
    let down_name = t("ffn_down_exps");
    check_shape(file, &down_name, &[n_ff, n_embd, hp.n_expert])?;
    Ok(Inkling2Layer {
        wq: mat("attn_q", &[n_embd, hd * nh])?,
        wk: mat("attn_k", &[n_embd, hd * nkv])?,
        wv: mat("attn_v", &[n_embd, hd * nkv])?,
        wo: mat("attn_output", &[hd * nh, n_embd])?,
        w_gate: mat("attn_gate", &[n_embd, hd * nh])?,
        q_clip: vec("attn_q_clip", &[hd, nh])?,
        sink_proj: mat("attn_sink_proj", &[n_embd, nh])?,
        rel: mat("attn_rel", &[n_embd, n_rel * nh])?,
        rel_bias: f32_matrix(file, &t("attn_rel_bias"), n_rel, hp.extent(i))?,
        rel_clip: vec("attn_rel_clip", &[n_rel, nh])?,
        k_conv: vec("attn_k_conv", &[n_conv, hd * nkv])?,
        v_conv: vec("attn_v_conv", &[n_conv, hd * nkv])?,
        attn_post_conv: vec("attn_post_conv", &[n_conv, n_embd])?,
        ffn_post_conv: vec("ffn_post_conv", &[n_conv, n_embd])?,
        inputs,
        attn_res_query,
        ffn_res_query: vec("ffn_res_query", &[n_embd])?,
        ffn_norm: vec("ffn_norm", &[n_embd])?,
        gate_inp: mat("ffn_gate_inp", &[n_embd, hp.n_expert])?,
        exp_probs_b,
        gate_up: split_expert_tensor(file, &gate_up_name, hp.n_expert)?,
        down: split_expert_tensor(file, &down_name, hp.n_expert)?,
    })
}

/// Reads an `inkling2` or `inkling2_loop` file into its engine.
pub fn load_inkling2_engine(file: &ShardedGguf) -> Result<Inkling2Engine, LoadError> {
    let hp = read_hparams(file)?;
    // `:87-89`: the tokenizer must be the unpadded vocabulary.
    let n_tokens = match file.metadata("tokenizer.ggml.tokens") {
        Some(GgufValue::Array(items)) => items.len(),
        _ => return Err(LoadError::MissingHparam("tokenizer.ggml.tokens".into())),
    };
    if n_tokens != hp.n_vocab {
        return Err(refuse(
            &hp.arch,
            format!(
                "the tokenizer has {n_tokens} tokens and vocab_size_unpadded is {} \
                 (inkling2.cpp:87-89)",
                hp.n_vocab
            ),
        ));
    }
    let n_embd = hp.n_embd;
    let shape = |name: &str, dims: &[usize]| check_shape(file, name, dims);
    shape("token_embd.weight", &[n_embd, hp.n_vocab_padded])?;
    shape("output.weight", &[n_embd, hp.n_vocab_padded])?;
    let vec = |name: &str| -> Result<Vec<f32>, LoadError> {
        shape(name, &[n_embd])?;
        load_f32_vec(file, name)
    };
    let weights = Inkling2Weights {
        tok_embd: load_weight_matrix(file, "token_embd.weight")?,
        tok_norm: vec("token_embd_norm.weight")?,
        output: load_weight_matrix(file, "output.weight")?,
        output_norm: vec("output_norm.weight")?,
        output_res_query: vec("output_res_query.weight")?,
        layers: (0..hp.n_layer)
            .map(|i| load_layer(file, &hp, i))
            .collect::<Result<_, _>>()?,
    };
    let core = if hp.arch == "inkling2_loop" {
        Some(crate::models::inkling2_loop::load_core(file, &hp, &shape)?)
    } else {
        None
    };
    crate::loader::assert_every_tensor_consumed(file)?;
    Ok(Inkling2Engine {
        hp,
        weights,
        core,
        kv_dtype: KvDtype::F16,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_source::StubSource;

    /// The fixture's keys (`scripts/make_inkling2_fixture.py`), with
    /// `edits` replacing or (with `None`) removing some.
    fn keys(arch: &str, edits: &[(&str, Option<GgufValue>)]) -> StubSource {
        use GgufValue::{Array, Bool, String as S, F32, U32};
        let n = 6;
        let mut kv: Vec<(String, GgufValue)> = vec![
            ("general.architecture".into(), S(arch.into())),
            ("block_count".into(), U32(n)),
            ("embedding_length".into(), U32(32)),
            ("attention.head_count".into(), U32(4)),
            ("attention.head_count_kv".into(), U32(2)),
            ("attention.key_length".into(), U32(8)),
            ("attention.value_length".into(), U32(8)),
            ("attention.layer_norm_rms_epsilon".into(), F32(1e-5)),
            ("expert_count".into(), U32(4)),
            ("expert_used_count".into(), U32(2)),
            ("expert_feed_forward_length".into(), U32(12)),
            ("vocab_size".into(), U32(64)),
            ("vocab_size_unpadded".into(), U32(48)),
            ("attention.sliding_window".into(), U32(3)),
            (
                "attention.sliding_window_pattern".into(),
                Array((0..n).map(|i| Bool(i % 2 == 0)).collect()),
            ),
            ("shortconv.l_cache".into(), U32(3)),
            ("activation.situ_beta".into(), F32(1.5)),
            ("activation.situ_linear_beta".into(), F32(2.0)),
            ("attn_res.block_size".into(), U32(2)),
            ("attention.relative_length".into(), U32(4)),
            ("attention.relative_extent".into(), U32(4)),
            ("attention.qk_clip".into(), F32(2.5)),
            ("attention.relative_clip".into(), F32(0.8)),
            ("attention.log_scale_floor".into(), U32(4)),
            ("attention.log_scale_alpha".into(), F32(0.3)),
            ("loop.start".into(), U32(2)),
            ("loop.end".into(), U32(4)),
            ("loop.count".into(), U32(3)),
            ("loop.gate_rank".into(), U32(4)),
        ];
        for (k, v) in edits {
            kv.retain(|(name, _)| name != k);
            if let Some(v) = v {
                kv.push(((*k).to_string(), v.clone()));
            }
        }
        let mut src = StubSource::with_tensors(&[]);
        for (k, v) in kv {
            let key = if k.starts_with("general.") {
                k
            } else {
                format!("{arch}.{k}")
            };
            src = src.with_key(&key, v);
        }
        src
    }

    #[test]
    fn the_fixture_keys_read() {
        let hp = read_hparams(&keys("inkling2", &[])).expect("reads");
        assert_eq!(
            (hp.n_layer, hp.n_rel, hp.rel_extent, hp.n_swa),
            (6, 4, 4, 3)
        );
        assert_eq!(hp.extent(0), 3, "a sliding layer's extent is the window");
        assert_eq!(hp.extent(1), 4);
        assert_eq!(hp.expert_weights_scale, 0.0, "absent reads as 0");
        let hp = read_hparams(&keys("inkling2_loop", &[])).expect("reads");
        assert_eq!(
            crate::models::inkling2_loop::read_core_keys(&keys("inkling2_loop", &[]), &hp)
                .expect("core"),
            (2, 4, 3, 4, false)
        );
    }

    /// Each check of `inkling2.cpp:38-77` refuses by name, and so does a
    /// REQUIRED key gone.
    #[test]
    fn invalid_hparams_are_refused_as_upstream_refuses_them() {
        use GgufValue::{F32, U32};
        let bad: &[(&str, Option<GgufValue>)] = &[
            ("shortconv.l_cache", Some(U32(1))),
            ("shortconv.l_cache", Some(U32(65))),
            ("vocab_size_unpadded", Some(U32(65))),
            ("attention.relative_length", Some(U32(0))),
            ("attn_res.block_size", Some(U32(0))),
            ("attention.qk_clip", Some(F32(0.0))),
            ("activation.situ_beta", Some(F32(f32::NAN))),
            ("attention.log_scale_alpha", Some(F32(-0.1))),
            ("expert_used_count", Some(U32(0))),
            ("attention.head_count_kv", Some(U32(3))),
            ("attention.qk_clip", None),
            ("attention.relative_extent", None),
            ("attention.sliding_window_pattern", None),
        ];
        for (key, value) in bad {
            let src = keys("inkling2", &[(key, value.clone())]);
            assert!(
                read_hparams(&src).is_err(),
                "{key} = {value:?} was accepted"
            );
        }
    }

    /// `inkling2-loop.cpp:19-23`: the core on block boundaries, after a
    /// prelude, two passes unless `varying`.
    #[test]
    fn an_invalid_loop_core_is_refused() {
        use GgufValue::{Bool, U32};
        let hp = read_hparams(&keys("inkling2_loop", &[])).expect("reads");
        let core = |edits: &[(&str, Option<GgufValue>)]| {
            crate::models::inkling2_loop::read_core_keys(&keys("inkling2_loop", edits), &hp)
        };
        assert!(core(&[("loop.start", Some(U32(0)))]).is_err(), "no prelude");
        assert!(
            core(&[("loop.start", Some(U32(3)))]).is_err(),
            "off a block"
        );
        assert!(
            core(&[("loop.end", Some(U32(8)))]).is_err(),
            "past the layers"
        );
        assert!(core(&[("loop.count", Some(U32(1)))]).is_err(), "one pass");
        assert!(
            core(&[
                ("loop.count", Some(U32(1))),
                ("loop.varying", Some(Bool(true)))
            ])
            .is_ok(),
            "a varying loop takes one pass"
        );
        assert!(core(&[("loop.gate_rank", Some(U32(0)))]).is_err(), "rank 0");
        assert!(core(&[("loop.gate_rank", None)]).is_err(), "rank absent");
    }
}
