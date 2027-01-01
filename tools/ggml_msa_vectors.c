// libggml's answers for what MiniMax-M3's attention over chosen blocks has
// that no other graph does: flash attention over an F32 K and V that nobody
// cast to F16, for one token over the rows of its blocks and for several
// under a mask, and the order ggml_top_k gives the blocks in.
//
// The calls are those of build_attn_msa_fa in src/models/minimax-m3.cpp at
// the pin. The inputs are drawn by `draw`, which the test in
// crates/frink-models/src/mla_dsa/grouped_tests.rs repeats, so only the
// answers are printed: `<part> <bits of each value in hex>`.
//
// Built and run by tools/oracle/msa_vectors.sh.
#include "ggml.h"
#include "ggml-cpu.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

// A head, the query heads of a K/V head, the K/V heads and a block.
enum { D = 32, GP = 2, KV = 2, BLOCK = 2 };

static struct ggml_context * ctx;
static uint32_t state = 0x4D33;

static float draw(void) {
    state = state * 1664525u + 1013904223u;
    return (float) (int32_t) (state >> 16) / 32768.0f - 1.0f;
}

// [D, n, 1, KV], drawn position by position.
static struct ggml_tensor * rows(int n, float by) {
    struct ggml_tensor * t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, n, 1, KV);
    for (int p = 0; p < n; p++) {
        for (int g = 0; g < KV; g++) {
            for (int d = 0; d < D; d++) {
                ((float *) t->data)[(g * n + p) * D + d] = draw() * by;
            }
        }
    }
    return t;
}

// The blocks that K/V head g of token i keeps, in their order.
static const int KEPT[KV][3] = { { 2, 0, 1 }, { 1, 3, 2 } };

static void print(const char * part, struct ggml_tensor * out, int from) {
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, 1);
    printf("%s", part);
    for (int i = from; i < ggml_nelements(out); i++) {
        printf(" %08x", ((uint32_t *) out->data)[i]);
    }
    printf("\n");
}

// n tokens after `start` others, the last one's answer printed.
static void attend(const char * part, int n, int start) {
    const int total = start + n;
    struct ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, n, GP, KV);
    for (int i = 0; i < n; i++) {
        for (int h = 0; h < GP * KV; h++) {
            for (int d = 0; d < D; d++) {
                ((float *) q->data)[(h * n + i) * D + d] = draw() * 3.0f;
            }
        }
    }
    struct ggml_tensor * k = rows(total, 2.0f);
    struct ggml_tensor * v = rows(total, 1.0f);
    const bool gather = n == 1;
    const int keys = gather ? 3 * BLOCK : total;
    struct ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, keys, n, 1, KV);
    struct ggml_tensor * gk = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, keys, 1, KV);
    struct ggml_tensor * gv = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, keys, 1, KV);
    for (int g = 0; g < KV; g++) {
        for (int i = 0; i < n; i++) {
            for (int c = 0; c < keys; c++) {
                int p = gather ? KEPT[g][c / BLOCK] * BLOCK + c % BLOCK : c;
                bool held = p <= start + i;
                if (!gather) {
                    bool kept = false;
                    for (int b = 0; b < 3; b++) {
                        // Another choice for each token.
                        kept |= (KEPT[g][b] + i) % ((total + 1) / BLOCK) == p / BLOCK;
                    }
                    held = held && (kept || p / BLOCK == (start + i) / BLOCK);
                }
                ((ggml_fp16_t *) mask->data)[(g * n + i) * keys + c] =
                    ggml_fp32_to_fp16(held ? 0.0f : -INFINITY);
                if (i == 0) {
                    float * to_k = (float *) gk->data + (g * keys + c) * D;
                    float * to_v = (float *) gv->data + (g * keys + c) * D;
                    memset(to_k, 0, D * sizeof(float));
                    memset(to_v, 0, D * sizeof(float));
                    if (p < total) {
                        memcpy(to_k, (float *) k->data + (g * total + p) * D, D * sizeof(float));
                        memcpy(to_v, (float *) v->data + (g * total + p) * D, D * sizeof(float));
                    }
                }
            }
        }
    }
    struct ggml_tensor * o = ggml_flash_attn_ext(ctx, q, gk, gv, mask, 1.0f / sqrtf((float) D), 0.0f, 0.0f);
    ggml_prec_set_acc(o, GGML_PREC_F32);
    o = ggml_cont(ctx, ggml_permute(ctx, o, 0, 1, 3, 2));
    print(part, o, (n - 1) * GP * KV * D);
}

int main(void) {
    struct ggml_init_params params = { 64 * 1024 * 1024, NULL, false };
    ctx = ggml_init(params);

    attend("gathered", 1, 6);
    attend("masked", 5, 8);
    attend("tiled", 70, 8);
    { // the order of the blocks
        struct ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 11);
        for (int i = 0; i < 11; i++) {
            ((float *) x->data)[i] = draw();
        }
        print("order", ggml_top_k(ctx, x, 5), 0);
    }
    ggml_free(ctx);
    return 0;
}
