// libggml's answers for the parts of Gemma 3n no other graph has, in F32:
// the way in and out of its residual streams, what a layer predicts and
// corrects of them, the Laurel branch and the sparse feed-forward gate.
//
// The calls are those of src/models/gemma3n.cpp at the pin, for one token.
// The inputs are drawn by `draw`, which the test in
// crates/frink-models/src/models/gemma3n_tests.rs repeats, so only the
// answers are printed: `<part> <bits of each f32 in hex>`.
//
// Built and run by tools/oracle/gemma3n_vectors.sh.
#include "ggml.h"
#include "ggml-cpu.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { D = 32, S = 4, LOW = 64, FF = 64 };
static const float EPS = 1e-5f;

static struct ggml_context * ctx;
static uint32_t state = 0x3E00;

static float draw(void) {
    state = state * 1664525u + 1013904223u;
    return (float) (int32_t) (state >> 16) / 32768.0f - 1.0f;
}

// Values in (-by, by), around `centre`.
static struct ggml_tensor * input(int64_t a, int64_t b, int64_t c, float by, float centre) {
    struct ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, a, b, c);
    float * x = (float *) t->data;
    for (int64_t i = 0; i < a * b * c; i++) {
        x[i] = draw() * by + centre;
    }
    return t;
}

static struct ggml_tensor * slice(struct ggml_tensor * x, int i) {
    return ggml_view_2d(ctx, x, x->ne[0], x->ne[1], x->nb[1], i * x->nb[2]);
}

static struct ggml_tensor * rest(struct ggml_tensor * x) {
    return ggml_view_3d(ctx, x, D, 1, S - 1, x->nb[1], x->nb[2], x->nb[2]);
}

static struct ggml_tensor * magnitude(struct ggml_tensor * x) {
    return ggml_sqrt(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, x)));
}

static struct ggml_tensor * norm(struct ggml_tensor * x, struct ggml_tensor * w) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, EPS), w);
}

static struct ggml_tensor * route(struct ggml_tensor * x, struct ggml_tensor * router, struct ggml_tensor * w) {
    return ggml_tanh(ctx, ggml_mul_mat(ctx, router, ggml_scale(ctx, norm(x, w), 1.0f / (float) D)));
}

static void print(const char * part, struct ggml_tensor * out) {
    out = ggml_cont(ctx, out);
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, 1);
    printf("%s", part);
    for (int64_t i = 0; i < ggml_nelements(out); i++) {
        uint32_t bits;
        memcpy(&bits, (float *) out->data + i, sizeof bits);
        printf(" %08x", bits);
    }
    printf("\n");
}

int main(void) {
    struct ggml_init_params params = { 16 * 1024 * 1024, NULL, false };
    ctx = ggml_init(params);

    { // the stacked input
        struct ggml_tensor * x = input(D, 1, 1, 3.0f, 0.0f);
        struct ggml_tensor * m = input(D, D, S - 1, 0.5f, 0.0f);
        struct ggml_tensor * length = magnitude(x);
        struct ggml_tensor * added = ggml_mul_mat(ctx, m, ggml_repeat_4d(ctx, x, D, 1, S - 1, 1));
        added = ggml_div(ctx, ggml_mul(ctx, added, length), magnitude(added));
        print("open", ggml_concat(ctx, x, added, 2));
    }
    { // the merged output
        struct ggml_tensor * x = input(D, 1, S, 3.0f, 0.0f);
        struct ggml_tensor * m = input(D, D, S - 1, 0.5f, 0.0f);
        struct ggml_tensor * length = magnitude(slice(x, 0));
        struct ggml_tensor * back = ggml_mul_mat(ctx, m, rest(x));
        back = ggml_div(ctx, ggml_mul(ctx, back, length), magnitude(back));
        struct ggml_tensor * sum = slice(x, 0);
        for (int i = 0; i < S - 1; i++) {
            sum = ggml_add(ctx, sum, slice(back, i));
        }
        print("close", ggml_scale(ctx, sum, 1.0f / (float) S));
    }
    { // altup_predict, altup_correct
        struct ggml_tensor * x = input(D, 1, S, 3.0f, 0.0f);
        struct ggml_tensor * active = input(D, 1, 1, 3.0f, 0.0f);
        struct ggml_tensor * router = input(D, S, 1, 6.0f, 0.0f);
        struct ggml_tensor * w = input(D, 1, 1, 0.2f, 1.0f);
        struct ggml_tensor * predict = input(S, S * S, 1, 0.5f, 0.0f);
        struct ggml_tensor * correct = input(S, S, 1, 0.5f, 0.0f);

        struct ggml_tensor * coefs = ggml_mul_mat(ctx, predict, route(slice(x, 0), router, w));
        coefs = ggml_reshape_3d(ctx, coefs, S, S, 1);
        struct ggml_tensor * mixed = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3)), coefs);
        mixed = ggml_cont(ctx, ggml_permute(ctx, mixed, 0, 2, 1, 3));
        print("predict", ggml_add(ctx, mixed, x));

        coefs = ggml_scale_bias(ctx, ggml_mul_mat(ctx, correct, route(active, router, w)), 1.0f, 1.0f);
        coefs = ggml_cont_3d(ctx, ggml_transpose(ctx, coefs), 1, 1, S);
        struct ggml_tensor * changed = ggml_repeat_4d(ctx, ggml_sub(ctx, active, slice(x, 0)), D, 1, S, 1);
        print("correct", ggml_add(ctx, ggml_mul(ctx, changed, coefs), x));
    }
    { // laurel
        struct ggml_tensor * x = input(D, 1, 1, 3.0f, 0.0f);
        struct ggml_tensor * l = input(D, LOW, 1, 0.5f, 0.0f);
        struct ggml_tensor * r = input(LOW, D, 1, 0.5f, 0.0f);
        struct ggml_tensor * w = input(D, 1, 1, 0.2f, 1.0f);
        print("laurel", ggml_add(ctx, norm(ggml_mul_mat(ctx, r, ggml_mul_mat(ctx, l, x)), w), x));
    }
    { // gaussian_topk
        struct ggml_tensor * x = input(FF, 1, 1, 1.0f, 0.3f);
        // Few uniform draws pass the cutoff, so three are raised above it.
        for (int i = 0; i < 3; i++) {
            ((float *) x->data)[7 + 20 * i] += 2.5f;
        }
        struct ggml_tensor * mean = ggml_mean(ctx, x);
        struct ggml_tensor * std = ggml_sqrt(ctx, ggml_scale(ctx,
            ggml_sum_rows(ctx, ggml_sqr(ctx, ggml_sub(ctx, x, mean))), 1.0f / (float) (x->ne[0] - 1)));
        struct ggml_tensor * cutoff = ggml_add(ctx, mean, ggml_scale(ctx, std, 1.6448533535003662f));
        print("sparse", ggml_relu(ctx, ggml_sub(ctx, x, cutoff)));
    }
    ggml_free(ctx);
    return 0;
}
