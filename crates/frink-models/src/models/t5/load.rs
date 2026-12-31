//! The keys and tensors of `t5.cpp:3-113` and `t5encoder.cpp:3-42`.

use frink_core::kv_store::KvDtype;
use frink_core::weight_matrix::WeightMatrix;
use frink_gguf::{ShardedGguf, TensorSource};

use super::decoder::{DecoderLayer, T5Decoder};
use super::encoder::{EncoderLayer, T5Encoder};
use super::layers::{FeedForward, SelfAttention};
use super::position::RelativeBias;
use super::{T5Engine, T5Hparams, ARCH};
use crate::cross_attention::{CrossAttention, Projections};
use crate::loader::required::{check_shape, refuse, req_f32, req_u64};
use crate::loader::{assert_every_tensor_consumed, load_f32_vec, load_weight_matrix, LoadError};

/// The keys both architectures read.
pub(crate) fn read_hparams(file: &impl TensorSource, arch: &str) -> Result<T5Hparams, LoadError> {
    let key = |s: &str| format!("{arch}.{s}");
    let count = |s: &str| req_u64(file, &key(s)).map(|v| v as usize);
    let or = |s: &str, d: usize| file.metadata_u64(&key(s)).map_or(d, |v| v as usize);
    let (n_embd, n_head) = (count("embedding_length")?, count("attention.head_count")?);
    if n_embd == 0 || n_head == 0 {
        return Err(refuse(arch, "a model without a width or without heads"));
    }
    let head_dim = or("attention.key_length", n_embd / n_head);
    let v_head_dim = or("attention.value_length", n_embd / n_head);
    if head_dim != v_head_dim || head_dim == 0 {
        return Err(refuse(
            arch,
            format!(
                "K heads of {head_dim} beside V heads of {v_head_dim}, where the graph asserts \
                 one width (t5.cpp:121)"
            ),
        ));
    }
    let n_head_kv = or("attention.head_count_kv", n_head);
    if n_head_kv != n_head {
        return Err(refuse(
            arch,
            format!(
                "{n_head_kv} KV heads for {n_head} heads: attn_q is as wide as the KV heads \
                 (t5.cpp:67), so the graph has no Q for the others"
            ),
        ));
    }
    let n_buckets = count("attention.relative_buckets_count")?;
    // Outside, the rule divides by zero or by the logarithm of 1.
    if !(4..256).contains(&n_buckets) {
        return Err(refuse(
            arch,
            format!("{n_buckets} relative position buckets, outside 4..256"),
        ));
    }
    let n_vocab = file
        .find_tensor("token_embd.weight")
        .and_then(|t| t.shape.get(1).copied())
        .ok_or_else(|| refuse(arch, "no token_embd.weight"))? as usize;
    Ok(T5Hparams {
        n_layer: count("block_count")?,
        n_embd,
        n_vocab,
        n_ff: count("feed_forward_length")?,
        n_head,
        head_dim,
        n_buckets,
        rms_eps: req_f32(file, &key("attention.layer_norm_rms_epsilon"))?,
        n_ctx_train: count("context_length")?,
    })
}

/// The tensors under `prefix`, in the shapes `create_tensor` asks for.
struct Reader<'a> {
    file: &'a ShardedGguf,
    hp: &'a T5Hparams,
    prefix: String,
}

impl Reader<'_> {
    fn has(&self, name: &str) -> bool {
        let name = format!("{}{name}.weight", self.prefix);
        self.file.find_tensor(&name).is_some()
    }

    fn mat(&self, name: &str, dims: [usize; 2]) -> Result<WeightMatrix, LoadError> {
        let name = format!("{}{name}.weight", self.prefix);
        check_shape(self.file, &name, &dims)?;
        load_weight_matrix(self.file, &name)
    }

    fn vec(&self, name: &str, dims: &[usize]) -> Result<Vec<f32>, LoadError> {
        let name = format!("{}{name}.weight", self.prefix);
        check_shape(self.file, &name, dims)?;
        load_f32_vec(self.file, &name)
    }

    fn norm(&self, name: &str) -> Result<Vec<f32>, LoadError> {
        self.vec(name, &[self.hp.n_embd])
    }

    fn projections(&self, site: &str) -> Result<Projections, LoadError> {
        let (d, width) = (self.hp.n_embd, self.hp.n_head * self.hp.head_dim);
        Ok(Projections {
            wq: self.mat(&format!("{site}_q"), [d, width])?,
            wk: self.mat(&format!("{site}_k"), [d, width])?,
            wv: self.mat(&format!("{site}_v"), [d, width])?,
            wo: self.mat(&format!("{site}_o"), [width, d])?,
        })
    }

    fn bias(&self, name: &str) -> Result<Option<RelativeBias>, LoadError> {
        if !self.has(name) {
            return Ok(None);
        }
        Ok(Some(RelativeBias {
            table: self.vec(name, &[self.hp.n_head, self.hp.n_buckets])?,
            n_head: self.hp.n_head,
        }))
    }

    fn self_attention(&self, il: usize) -> Result<SelfAttention, LoadError> {
        let bias = self.bias("attn_rel_b")?;
        if il == 0 && bias.is_none() {
            return Err(LoadError::UnsupportedFeature(
                format!("{}attn_rel_b.weight", self.prefix),
                "absent; the layers without a table of their own read the first one's \
                 (t5.cpp:158,300)"
                    .into(),
            ));
        }
        Ok(SelfAttention {
            norm: self.norm("attn_norm")?,
            proj: self.projections("attn")?,
            bias,
        })
    }

    fn ffn(&self) -> Result<FeedForward, LoadError> {
        let (d, n_ff) = (self.hp.n_embd, self.hp.n_ff);
        let gated = self.has("ffn_gate");
        Ok(FeedForward {
            norm: self.norm("ffn_norm")?,
            up: self.mat("ffn_up", [d, n_ff])?,
            gate: gated.then(|| self.mat("ffn_gate", [d, n_ff])).transpose()?,
            down: self.mat("ffn_down", [n_ff, d])?,
        })
    }
}

pub(crate) fn load_token_embd(
    file: &ShardedGguf,
    hp: &T5Hparams,
) -> Result<WeightMatrix, LoadError> {
    let top = Reader {
        file,
        hp,
        prefix: String::new(),
    };
    top.mat("token_embd", [hp.n_embd, hp.n_vocab])
}

/// `output.weight`, which both architectures may lack.
pub(crate) fn load_output(
    file: &ShardedGguf,
    hp: &T5Hparams,
) -> Result<Option<WeightMatrix>, LoadError> {
    let top = Reader {
        file,
        hp,
        prefix: String::new(),
    };
    let has = top.has("output");
    has.then(|| top.mat("output", [hp.n_embd, hp.n_vocab]))
        .transpose()
}

pub(crate) fn load_encoder(file: &ShardedGguf, hp: &T5Hparams) -> Result<T5Encoder, LoadError> {
    let at = |prefix: String| Reader { file, hp, prefix };
    let layers = (0..hp.n_layer)
        .map(|il| {
            let r = at(format!("enc.blk.{il}."));
            Ok(EncoderLayer {
                attn: r.self_attention(il)?,
                ffn: r.ffn()?,
            })
        })
        .collect::<Result<_, LoadError>>()?;
    Ok(T5Encoder {
        layers,
        output_norm: at("enc.".into()).norm("output_norm")?,
    })
}

fn load_decoder(
    file: &ShardedGguf,
    hp: &T5Hparams,
    n_layer: usize,
) -> Result<T5Decoder, LoadError> {
    let at = |prefix: String| Reader { file, hp, prefix };
    let layers = (0..n_layer)
        .map(|il| {
            let r = at(format!("dec.blk.{il}."));
            // Created and never used upstream (`t5.cpp:98-101`).
            r.bias("cross_attn_rel_b")?;
            Ok(DecoderLayer {
                attn: r.self_attention(il)?,
                cross_norm: r.norm("cross_attn_norm")?,
                cross: CrossAttention {
                    proj: r.projections("cross_attn")?,
                },
                ffn: r.ffn()?,
            })
        })
        .collect::<Result<_, LoadError>>()?;
    Ok(T5Decoder {
        layers,
        output_norm: at("dec.".into()).norm("output_norm")?,
        output: load_output(file, hp)?,
    })
}

pub fn load_t5_engine(file: &ShardedGguf) -> Result<T5Engine, LoadError> {
    let arch = file.metadata_str("general.architecture").unwrap_or("");
    if arch != ARCH {
        return Err(LoadError::UnsupportedArchitecture(arch.to_string()));
    }
    let hp = read_hparams(file, ARCH)?;
    let of = |name: &str| file.metadata_u64(name).map(|v| v as usize);
    let n_dec = of("t5.decoder_block_count").unwrap_or(hp.n_layer);
    if n_dec > hp.n_layer {
        return Err(refuse(
            ARCH,
            format!(
                "{n_dec} decoder layers over {} encoder layers: llama.cpp's cache has a layer \
                 for each of the encoder's, so it cannot run this file either \
                 (llama-kv-cache.cpp:1434)",
                hp.n_layer
            ),
        ));
    }
    // `llama_model_decoder_start_token`, or BOS (`completion.cpp:535`).
    let start = of("t5.decoder_start_token_id").or_else(|| of("tokenizer.ggml.bos_token_id"));
    let start = start.filter(|&t| t < hp.n_vocab).ok_or_else(|| {
        refuse(
            ARCH,
            "no token to start the decoder from: neither `t5.decoder_start_token_id` nor a BOS \
             inside the vocabulary",
        )
    })?;
    let engine = T5Engine {
        tok_embd: load_token_embd(file, &hp)?,
        encoder: load_encoder(file, &hp)?,
        decoder: load_decoder(file, &hp, n_dec)?,
        start,
        hp,
        kv_dtype: KvDtype::F16,
        flash_attn: Default::default(),
    };
    assert_every_tensor_consumed(file)?;
    engine.probe_kernels();
    frink_core::kernel_registry::seal_or_error()
        .map_err(|e| LoadError::StrictKernels(e.to_string()))?;
    Ok(engine)
}
