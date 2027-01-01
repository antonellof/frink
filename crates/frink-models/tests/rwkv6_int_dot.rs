//! `rwkv6` with Q8_0 matrices, on the int-dot kernels
//! `frink` ships, against libllama's greedy decode. A binary of its own,
//! holding one test, because `FRINK_CPU_INT_DOT` is read once per process.

mod common;

#[test]
fn a_quantized_decode_is_llama_cpps() {
    common::rwkv6::a_quantized_decode_is_llama_cpps("rwkv6_q8");
}
