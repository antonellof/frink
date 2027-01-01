//! `arwkv7` with Q8_0 matrices, with the group norm and no gate, on the
//! int-dot kernels `frink` ships, against libllama's greedy decode. A binary of
//! its own, holding one test, because `FRINK_CPU_INT_DOT` is read once per
//! process.

mod common;

#[test]
fn a_quantized_decode_is_llama_cpps() {
    common::rwkv7::a_quantized_decode_is_llama_cpps("arwkv7_q8");
}
