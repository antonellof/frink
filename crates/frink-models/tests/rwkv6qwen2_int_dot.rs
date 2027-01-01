//! `rwkv6qwen2` with Q8_0 matrices and one head of keys and values for two, on the int-dot kernels
//! `frink` ships, against libllama's greedy decode. A binary of its own,
//! holding one test, because `FRINK_CPU_INT_DOT` is read once per process.

mod common;

#[test]
fn a_quantized_decode_is_llama_cpps() {
    common::rwkv6::a_quantized_decode_is_llama_cpps("rwkv6qwen2_q8");
}
