//! The order of a router's scores in the kernels, as
//! `frink_moe::selection::descending` is on the host.

/// The head of a kernel source that ranks scores.
macro_rules! score_key_msl {
    () => {
        r#"
#include <metal_stdlib>
using namespace metal;

// Orders as the floats do, one key for both zeros and above them all a NaN;
// never 0. On the bits, since Metal's fast math leaves a float comparison
// with a NaN undefined.
static inline uint moe_score_key(uint bits) {
    const uint mag = bits & 0x7fffffffu;
    if (mag > 0x7f800000u) return 0xffffffffu;
    return (bits >> 31) != 0u ? 0x80000000u - mag : 0x80000000u + mag;
}
"#
    };
}
pub(crate) use score_key_msl;
