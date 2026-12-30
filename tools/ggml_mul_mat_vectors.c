// The libggml answers frink's quantized CPU matmuls are held to (#895):
// each file under crates/frink-quant/src/ggml_vectors/ is this program's
// stdout at the pin, against one ISA's libggml.
// tools/oracle/mul_mat_vectors.sh builds and runs it from
// scripts/oracle.sh. By hand:
//   O=target/oracle/$(cat tools/llama_cpp_pin)
//   cc -O2 -std=c11 tools/ggml_mul_mat_vectors.c -I$O/src/ggml/include
//      -L$O/build/bin -lggml -lggml-base -lggml-cpu -lm -Wl,-rpath,$O/build/bin -o /tmp/mmv
//
// One line group per case: `<type> rows=R cols=C n=N <op>`, then the
// output's f32 bits, N columns of R. The weight sits where llama.cpp
// puts one: in the CPU's first extra buffer type that supports the op
// (CPU_REPACK), else in plain memory. So a case takes the kernel
// llama.cpp takes for that type, row count and batch, on one thread.
//
// Every input is drawn from one LCG that restarts at each weight:
// arbitrary code bytes, f16 scales drawn as bits (no rounding to agree
// on), activations in [-2, 2).

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#define MAX_N 6

static uint32_t st;
static uint32_t next(void) { st = st * 1664525u + 1013904223u; return st >> 8; }
static float rnd(void) { return ((float) next() / 16777216.0f - 0.5f) * 4.0f; }

struct kind {
    enum ggml_type type;
    int scale_at[2]; // byte offsets of the block's f16 fields, -1 for none
};

static const struct kind kinds[] = {
    { GGML_TYPE_Q2_K, { 80, 82 } },
    { GGML_TYPE_Q3_K, { 108, -1 } },
    { GGML_TYPE_Q4_K, { 0, 2 } },
    { GGML_TYPE_Q5_K, { 0, 2 } },
    { GGML_TYPE_Q6_K, { 208, -1 } },
    { GGML_TYPE_Q4_1, { 0, 2 } },
    { GGML_TYPE_Q5_0, { 0, -1 } },
    { GGML_TYPE_Q5_1, { 0, 2 } },
    { GGML_TYPE_Q1_0, { 0, -1 } },
    { GGML_TYPE_Q2_0, { 0, -1 } },
    { GGML_TYPE_TQ2_0, { 64, -1 } },
    { GGML_TYPE_NVFP4, { -1, -1 } },
};

// The MoE router's product: the values are drawn, not their bytes.
static const struct kind f32_kind = { GGML_TYPE_F32, { -1, -1 } };

// An NVFP4 file holds a factor for each product (ggml_mul_mat_ext).
#define WEIGHT_SCALE 0.7f

static void fill(const struct kind * k, uint8_t * w, size_t n_blocks) {
    if (k->type == GGML_TYPE_F32) {
        for (size_t i = 0; i < n_blocks; i++) {
            const float v = rnd();
            memcpy(w + i * sizeof(float), &v, sizeof(float));
        }
        return;
    }
    const size_t bytes = ggml_type_size(k->type);
    for (size_t b = 0; b < n_blocks; b++, w += bytes) {
        for (size_t i = 0; i < bytes; i++) w[i] = (uint8_t) next();
        for (int f = 0; f < 2; f++) {
            if (k->scale_at[f] < 0) continue;
            // 2^-8 to 2^-6, either sign for the second field.
            uint16_t h = (uint16_t) (0x1c00 + next() % 0x0800);
            if (f == 1 && (next() & 1)) h |= 0x8000;
            memcpy(w + k->scale_at[f], &h, 2);
        }
        // Four UE4M3 scales, 2^-3 to 2^1.
        for (int f = 0; k->type == GGML_TYPE_NVFP4 && f < 4; f++) w[f] = (uint8_t) (0x20 + next() % 0x20);
    }
}

static struct ggml_tensor * product(struct ggml_context * ctx, struct ggml_tensor * w,
                                    struct ggml_tensor * x, struct ggml_tensor * ids,
                                    struct ggml_tensor * scale) {
    return ids ? ggml_mul_mat_id_ext(ctx, w, x, ids, scale, NULL) : ggml_mul_mat_ext(ctx, w, x, scale, NULL);
}

static void run(const struct kind * k, int rows, int cols, int n, bool routed) {
    st = 12345u + 7u * (uint32_t) k->type + 1000u * (uint32_t) rows + (uint32_t) cols;
    const size_t nbytes = ggml_row_size(k->type, cols) * rows;
    uint8_t * data = malloc(nbytes);
    fill(k, data, nbytes / ggml_type_size(k->type));
    float * xs = malloc(sizeof(float) * cols * MAX_N);
    for (int i = 0; i < cols * MAX_N; i++) xs[i] = rnd();

    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 1);
    ggml_backend_dev_t dev = ggml_backend_get_device(cpu);
    struct ggml_init_params ip = { 1 << 20, NULL, true };
    struct ggml_context * wctx = ggml_init(ip);
    struct ggml_context * ctx = ggml_init(ip);
    struct ggml_tensor * w = ggml_new_tensor_3d(wctx, k->type, cols, rows, routed ? 2 : 1);
    struct ggml_tensor * x = routed ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cols, 1, n)
                                    : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, n);
    struct ggml_tensor * ids = routed ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, n) : NULL;
    struct ggml_tensor * scale = k->type == GGML_TYPE_NVFP4 ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1) : NULL;
    struct ggml_tensor * out = product(ctx, w, x, ids, scale);

    // llama.cpp's weight_buft_supported over make_cpu_buft_list.
    ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
    ggml_backend_dev_get_extra_bufts_t extra = (ggml_backend_dev_get_extra_bufts_t)
        ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    for (ggml_backend_buffer_type_t * b = extra ? extra(dev) : NULL; b && *b; b++) {
        w->buffer = ggml_backend_buft_alloc_buffer(*b, 0);
        const bool ok = ggml_backend_dev_supports_op(dev, out);
        ggml_backend_buffer_free(w->buffer);
        w->buffer = NULL;
        if (ok) { buft = *b; break; }
    }
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, buft);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    // A routed weight is two experts with the same rows: ggml repacks a
    // 3D weight for ggml_mul_mat_id, and one expert would count as 2D.
    uint8_t * all = malloc(nbytes * 2);
    memcpy(all, data, nbytes);
    memcpy(all + nbytes, data, nbytes);
    ggml_backend_tensor_set(w, all, 0, nbytes * (routed ? 2 : 1));
    free(all);
    ggml_backend_tensor_set(x, xs, 0, sizeof(float) * cols * n);
    if (scale) {
        const float s = WEIGHT_SCALE;
        ggml_backend_tensor_set(scale, &s, 0, sizeof(s));
    }
    if (ids) {
        int32_t zero[MAX_N] = { 0 };
        ggml_backend_tensor_set(ids, zero, 0, sizeof(int32_t) * n);
    }
    struct ggml_context * gctx = ggml_init((struct ggml_init_params) { 1 << 20, NULL, true });
    struct ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, out);
    if (ggml_backend_graph_compute(cpu, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: compute failed\n", ggml_type_name(k->type));
        exit(1);
    }
    printf("%s rows=%d cols=%d n=%d %s\n", ggml_type_name(k->type), rows, cols, n,
           routed ? "mul_mat_id" : "mul_mat");
    uint32_t * bits = malloc(sizeof(uint32_t) * rows * n);
    ggml_backend_tensor_get(out, bits, 0, sizeof(uint32_t) * rows * n);
    for (int i = 0; i < rows * n; i++) {
        printf("0x%08x%c", bits[i], (i % 8 == 7 || i + 1 == rows * n) ? '\n' : ' ');
    }
    fprintf(stderr, "%s rows=%d n=%d: %s\n", ggml_type_name(k->type), rows, n, ggml_backend_buft_name(buft));
    free(bits);
    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(wbuf);
    ggml_free(gctx);
    ggml_free(ctx);
    ggml_free(wctx);
    ggml_backend_free(cpu);
    free(xs);
    free(data);
}

// One row of n values through ggml_soft_max (scores in [-8, 8), the
// router's), ggml_norm (in [-7, 9), eps 1e-5: a mean to take off) or
// ggml_silu (in [-100, 100), past the normal range of exp).
enum row_op { SOFT_MAX, NORM, SILU };
static const struct { const char * name; float scale, shift; } row_ops[] = {
    { "soft_max", 4.0f, 0.0f }, { "norm", 4.0f, 1.0f }, { "silu", 50.0f, 0.0f },
};
static void one_row(enum row_op op, int n) {
    st = 777u + (uint32_t) n;
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 1);
    struct ggml_context * ctx = ggml_init((struct ggml_init_params) { 1 << 20, NULL, true });
    struct ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    struct ggml_tensor * out = op == NORM ? ggml_norm(ctx, x, 1e-5f)
                             : op == SILU ? ggml_silu(ctx, x) : ggml_soft_max(ctx, x);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    float xs[256];
    for (int i = 0; i < n; i++) xs[i] = rnd() * row_ops[op].scale + row_ops[op].shift;
    ggml_backend_tensor_set(x, xs, 0, sizeof(float) * n);
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    if (ggml_backend_graph_compute(cpu, gf) != GGML_STATUS_SUCCESS) exit(1);
    uint32_t bits[256];
    ggml_backend_tensor_get(out, bits, 0, sizeof(uint32_t) * n);
    printf("%s n=%d\n", row_ops[op].name, n);
    for (int i = 0; i < n; i++) printf("0x%08x%c", bits[i], (i % 8 == 7 || i + 1 == n) ? '\n' : ' ');
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
}

// ggml_ssm_scan (#945): two heads, three tokens, a state to start from.
// Mamba-2 has one decay a head and two channels, Mamba-1 one decay a
// state and one channel. Prints what the scan takes from the C library,
// each dt's softplus and each decay (a token's heads in order), since
// log1pf differs between two releases of glibc; then the outputs, then
// the states left.
static void print_bits(const float * v, int len) {
    uint32_t bits;
    for (int i = 0; i < len; i++) {
        memcpy(&bits, v + i, sizeof(bits));
        printf("0x%08x%c", bits, (i % 8 == 7 || i + 1 == len) ? '\n' : ' ');
    }
}
static struct ggml_tensor * drawn(struct ggml_tensor * t, bool negative) {
    float * v = t->data;
    for (int64_t i = 0; i < ggml_nelements(t); i++) {
        v[i] = rnd();
        if (negative && v[i] > 0) v[i] = -v[i];
    }
    return t;
}
static void ssm_scan(int n, bool per_state) {
    enum { H = 2, R = 3 };
    const int dim = per_state ? 1 : 2;
    st = 4242u + (uint32_t) n + 1000u * per_state;
    struct ggml_context * ctx = ggml_init((struct ggml_init_params) { 1 << 22, NULL, false });
    struct ggml_tensor * s  = drawn(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, dim, H), false);
    struct ggml_tensor * x  = drawn(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, H, R), false);
    struct ggml_tensor * dt = drawn(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, R), false);
    struct ggml_tensor * A  = drawn(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, per_state ? n : 1, H), true);
    struct ggml_tensor * B  = drawn(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, 1, R), false);
    struct ggml_tensor * C  = drawn(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, 1, R), false);
    struct ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    *(int32_t *) ids->data = 0;
    // The output stands away from every input, as in a graph: clang's
    // loop turns scalar, and fuses, where they are within 64 bytes.
    ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1024);
    struct ggml_tensor * out = ggml_ssm_scan(ctx, s, x, dt, A, B, C, ids, 1);
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    if (ggml_graph_compute_with_ctx(ctx, gf, 1) != GGML_STATUS_SUCCESS) exit(1);
    printf("ssm_scan n=%d decay=%s\n", n, per_state ? "state" : "head");
    // As ggml_compute_softplus_f32 and the scan's two loops spell them.
    const int per_head = per_state ? n : 1;
    float softplus[R * H], decay[R * H * 128];
    for (int i = 0; i < R * H; i++) {
        const float v = ((const float *) dt->data)[i];
        softplus[i] = log1pf(expf(v));
        for (int k = 0; k < per_head; k++) {
            decay[i * per_head + k] = expf(softplus[i] * ((const float *) A->data)[i % H * per_head + k]);
        }
    }
    print_bits(softplus, R * H);
    print_bits(decay, R * H * per_head);
    print_bits(out->data, (int) ggml_nelements(out));
    ggml_free(ctx);
}

int main(void) {
    for (size_t i = 0; i < sizeof(kinds) / sizeof(kinds[0]); i++) {
        // Three super-blocks (24 blocks of 32): an odd count of one and
        // an even count of the other. Rows a multiple of 8 and not; a
        // batch of one, a full quad and a quad with a rest.
        const int rows[] = { 8, 11 };
        for (int r = 0; r < 2; r++) {
            run(&kinds[i], rows[r], 768, 1, false);
            run(&kinds[i], rows[r], 768, MAX_N, false);
        }
        // An odd count of blocks, for the kinds 768 has an even one of:
        // ggml's AVX2 bodies take those of 32 and of 64 in pairs.
        const int blck = (int) ggml_blck_size(kinds[i].type);
        if (blck == 32) run(&kinds[i], 11, 224, MAX_N, false);
        if (blck == 64 || blck == 128) run(&kinds[i], 11, 3 * blck, MAX_N, false);
#if defined(__aarch64__)
        // Rows two divides and eight does not, by an even batch: with i8mm
        // ggml multiplies two rows by two columns (`nrc == 2`). Off ARM no
        // kind has such a body.
        run(&kinds[i], 10, 768, MAX_N, false);
#endif
        // A routed expert (ggml_mul_mat_id): never the GEMM.
        run(&kinds[i], 8, 768, MAX_N, true);
    }
    // F32 (#918): rows four divides and not, one column, three (tinyBLAS
    // on x86, not on NEON) and six, and a width no lane count divides.
    const int widths[] = { 768, 50 };
    for (int c = 0; c < 2; c++) {
        const int rows[] = { 8, 11 };
        for (int r = 0; r < 2; r++) {
            run(&f32_kind, rows[r], widths[c], 1, false);
            run(&f32_kind, rows[r], widths[c], 3, false);
            run(&f32_kind, rows[r], widths[c], MAX_N, false);
        }
        run(&f32_kind, 8, widths[c], MAX_N, true);
    }
    // Whole groups of eight, of four only, and scores past the last one.
    // 16 and 40 round to another answer if eight lanes close in another
    // order; 8, 64 and 128 do not.
    const int scores[] = { 4, 5, 8, 12, 15, 64, 128, 16, 40 };
    for (size_t i = 0; i < sizeof(scores) / sizeof(scores[0]); i++) one_row(SOFT_MAX, scores[i]);
    // LayerNorm: whole groups of eight, of four only, and a tail.
    const int norms[] = { 5, 8, 12, 15, 32, 40, 64, 100, 128, 250 };
    for (size_t i = 0; i < sizeof(norms) / sizeof(norms[0]); i++) one_row(NORM, norms[i]);
    // SiLU: the same, and a head of 3 that no register covers.
    const int silus[] = { 3, 5, 8, 12, 15, 64, 100, 250 };
    for (size_t i = 0; i < sizeof(silus) / sizeof(silus[0]); i++) one_row(SILU, silus[i]);
    // The scan: whole steps of 16 and 32 states, whole groups of four
    // past them, and one to three states past those.
    const int states[] = { 1, 3, 4, 7, 8, 13, 16, 18, 21, 32, 37, 64, 77 };
    for (int p = 0; p < 2; p++) {
        for (size_t i = 0; i < sizeof(states) / sizeof(states[0]); i++) ssm_scan(states[i], p == 1);
    }
    return 0;
}
