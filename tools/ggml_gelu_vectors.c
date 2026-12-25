// libggml's GELU on the CPU, for every f16 input (#969): each file under
// crates/frink-core/src/ggml_gelu/ is this program's stdout at the pin,
// against one ISA's libggml. tools/oracle/gelu_vectors.sh builds and runs
// it from scripts/oracle.sh.
//
// ggml looks GELU up in an f16 table that each build fills at start, with
// its own contraction and the host's tanhf. All 65536 answers would be
// large to keep, so a line holds one FNV-1a hash of 256 of them:
//
//   tanhf <hash>          the libm's tanhf of every f16 value
//   table <block> <hash>  ggml_gelu of the f16 values block*256 ..
//   drawn <block> <hash>  ggml_gelu of 256 f32 draws in [-12, 12), most of
//                         which are no f16 value, so the input's rounding
//                         counts too
//
// A hash takes the f32 bits of each answer, low byte first, with any NaN
// as 0x7fc00000.

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "ggml.h"
#include "ggml-cpu.h"

#define BLOCK 256
#define DRAWN 65536

static uint64_t hash(const float * v, int n) {
    uint64_t h = 0xcbf29ce484222325u;
    for (int i = 0; i < n; i++) {
        uint32_t bits = 0x7fc00000u;
        if (v[i] == v[i]) memcpy(&bits, &v[i], sizeof(bits));
        for (int b = 0; b < 4; b++) h = (h ^ ((bits >> (8 * b)) & 0xff)) * 0x100000001b3u;
    }
    return h;
}

// ggml_gelu of `n` values, in place, on one thread.
static void gelu(float * v, int n) {
    struct ggml_init_params params = { 16 * 1024 * 1024, NULL, false };
    struct ggml_context * ctx = ggml_init(params);
    struct ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    memcpy(x->data, v, n * sizeof(float));
    struct ggml_tensor * y = ggml_gelu(ctx, x);
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    ggml_graph_compute_with_ctx(ctx, graph, 1);
    memcpy(v, y->data, n * sizeof(float));
    ggml_free(ctx);
}

static float v[65536];

int main(void) {
    ggml_cpu_init();
    for (int i = 0; i < 65536; i++) v[i] = tanhf(ggml_fp16_to_fp32((ggml_fp16_t) i));
    printf("tanhf %016llx\n", (unsigned long long) hash(v, 65536));

    for (int i = 0; i < 65536; i++) v[i] = ggml_fp16_to_fp32((ggml_fp16_t) i);
    gelu(v, 65536);
    for (int b = 0; b < 65536 / BLOCK; b++)
        printf("table %d %016llx\n", b, (unsigned long long) hash(v + b * BLOCK, BLOCK));

    uint32_t st = 969;
    for (int i = 0; i < DRAWN; i++) {
        st = st * 1664525u + 1013904223u;
        v[i] = ((float) (st >> 8) / 16777216.0f - 0.5f) * 24.0f;
    }
    gelu(v, DRAWN);
    for (int b = 0; b < DRAWN / BLOCK; b++)
        printf("drawn %d %016llx\n", b, (unsigned long long) hash(v + b * BLOCK, BLOCK));
    return 0;
}
