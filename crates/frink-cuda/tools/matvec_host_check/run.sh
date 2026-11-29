#!/usr/bin/env bash
# Executes the coalesced matvec CUDA C, at both widths, the q8_1
# quantizer and the dp4a matvecs at every geometry, and the matvecs
# generated from a GEMM dequant (`matvec_kinds::generic`), on this host
# and compares them bit for bit against the Rust scalar twins. No GPU
# involved; see ../mul_mm_host_check/shim.h for what this does and does
# not establish.
#
#   crates/frink-cuda/tools/matvec_host_check/run.sh
#
# Needs a C++14 compiler. Every row of
# `frink_cuda::matvec_kinds::coalesced::COALESCED` is covered at every
# width automatically; adding a kind needs no edit here.
#
# `-ffp-contract=off` is required: contraction fuses `acc += a * b`
# into an FMA and the result stops being bit-comparable to the twin. A
# real GPU does contract, which is why the on-device test compares with
# a relative tolerance instead. `-fno-strict-aliasing` because the
# kernels read byte buffers through `uint4` / `unsigned short` /
# `float4` pointers, which CUDA defines and ISO C++ does not.
#
# Every unit runs twice: on a 32-lane warp (CUDA, RDNA) and on a 64-lane
# wavefront (CDNA), where two logical warps share one wavefront and the
# shim applies HIP's shuffle rules (`FRINK_SHIM_WAVE`, ../mul_mm_host_check/shim.h).
# The twin is the same at both: a shuffle that left its width to the
# wavefront would read the other logical warp at 64 and diverge.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../../.." && pwd)"
shim="$here/../mul_mm_host_check"
cxx="${CXX:-c++}"
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT

cargo run -q --manifest-path "$root/Cargo.toml" -p frink-cuda \
    --example matvec_host_check -- "$out"

status=0
for wave in 32 64; do
echo "-- wave$wave"
while read -r unit fn tag rows row_bytes n_blocks warps; do
    bin="$out/run_${unit}_w$wave"
    if [ ! -x "$bin" ]; then
        { echo '#include "shim.h"'; cat "$out/$unit.cu"; cat "$here/main.cpp"; } > "$out/tu_$unit.cpp"
        "$cxx" -std=c++14 -O1 -ffp-contract=off -fno-strict-aliasing -Wall -Wextra \
            -Wno-unused-function -I"$shim" -DFX_KERNEL="$fn" -DFRINK_SHIM_WAVE="$wave" \
            "$out/tu_$unit.cpp" -o "$bin"
    fi
    "$bin" "$out/$tag" "$rows" "$row_bytes" "$n_blocks" "$warps" || status=1
done < "$out/manifest.txt"

# The q8_1 quantizer (`quant` lines: bytes compared whole) and the dp4a
# matvecs (`dot` lines, every geometry and the routed form), through
# their own driver. The remaining fields are the driver's arguments.
while read -r mode unit fn tag args; do
    bin="$out/run_${unit}_w$wave"
    if [ ! -x "$bin" ]; then
        quant=""
        [ "$mode" = quant ] && quant="-DFQ_QUANT_DRIVER"
        { echo '#include "shim.h"'; cat "$out/$unit.cu"; cat "$here/dp4a_main.cpp"; } > "$out/tu_$unit.cpp"
        "$cxx" -std=c++14 -O1 -ffp-contract=off -fno-strict-aliasing -Wall -Wextra \
            -Wno-unused-function -I"$shim" -DFX_KERNEL="$fn" -DFRINK_SHIM_WAVE="$wave" $quant \
            "$out/tu_$unit.cpp" -o "$bin"
    fi
    # shellcheck disable=SC2086 # `args` is the driver's argument list.
    "$bin" "$out/$tag" $args || status=1
done < "$out/dp4a_manifest.txt"
done

if [ "$status" -eq 0 ]; then
    echo "OK: every coalesced matvec (both widths), every generated matvec, the q8_1 quantizer and every dp4a matvec (every geometry) match their scalar twins bit for bit, at wave32 and wave64"
else
    echo "FAIL: a matvec's CUDA C diverges from its scalar twin" >&2
fi
exit "$status"
