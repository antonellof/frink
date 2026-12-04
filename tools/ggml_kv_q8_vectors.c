// The libggml answers frink_core::kv_q8's tests pin (#535, #786): each file
// under crates/frink-core/src/kv_q8/ggml_vectors/ is this program's stdout
// at the pin, against one ISA's libggml. tools/oracle/kv_q8_vectors.sh
// builds and runs it from scripts/oracle.sh (Apple silicon: aarch64.txt;
// CI's x86 oracle job: x86_avx2.txt and x86_generic.txt). By hand:
//   O=target/oracle/$(cat tools/llama_cpp_pin)
//   cc -O2 -std=c11 tools/ggml_kv_q8_vectors.c -I$O/src/ggml/include \
//      -L$O/build/bin -lggml -lggml-base -lggml-cpu -lm -Wl,-rpath,$O/build/bin -o /tmp/kvq8
//
// It draws its inputs from one LCG, in order: two Walsh-Hadamard transforms
// (ggml_mul_mat with GGML_HINT_SRC0_IS_HADAMARD, the CPU's FWHT), eight
// q8_0 dots (the CPU type traits' from_float and vec_dot), and three
// ggml_flash_attn_ext calls over q8_0 K and V on one thread. The answers
// are the ISA's libggml was built for.

#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "ggml.h"
#include "ggml-cpu.h"

static uint32_t st = 12345;
static float rnd(void) { st = st * 1664525u + 1013904223u; return ((float)(st >> 8) / 16777216.0f - 0.5f) * 4.0f; }

static void fa_case(int D, int H, int HKV, int NKV, int NQ, float softcap) {
    struct ggml_init_params ip = { 64*1024*1024, NULL, false };
    struct ggml_context * ctx = ggml_init(ip);
    struct ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, NQ, H);
    struct ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, NKV, HKV);
    struct ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, NKV, HKV);
    float * qd = q->data;
    for (int i = 0; i < D*NQ*H; i++) qd[i] = rnd();
    const struct ggml_type_traits_cpu * tq = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    float tmp[4096];
    for (int h = 0; h < HKV; h++) for (int t = 0; t < NKV; t++) {
        for (int i = 0; i < D; i++) tmp[i] = rnd();
        tq->from_float(tmp, (char*)k->data + t*k->nb[1] + h*k->nb[2], D);
    }
    for (int h = 0; h < HKV; h++) for (int t = 0; t < NKV; t++) {
        for (int i = 0; i < D; i++) tmp[i] = rnd();
        tq->from_float(tmp, (char*)v->data + t*v->nb[1] + h*v->nb[2], D);
    }
    struct ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, NULL, 1.0f/sqrtf((float)D), 0.0f, softcap);
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, 1);
    printf("case D=%d H=%d HKV=%d NKV=%d NQ=%d softcap=%g\n", D, H, HKV, NKV, NQ, softcap);
    float * od = out->data;
    for (int i = 0; i < D*H*NQ; i++) printf("0x%08x,%c", *(uint32_t*)&od[i], (i % 8 == 7) ? '\n' : ' ');
    printf("\n");
    // Under a softcap the answer is also the C library's tanhf, which
    // ggml calls per score (`s = logit_softcap*tanhf(s)`): two hosts of
    // one ISA with different libms (glibc 2.39's tanhf and the
    // correctly rounded one of later glibc) answer differently. Each
    // score ggml capped, as ggml computes it, and this libm's tanhf of
    // it, so a reader can tell whether its own libm is this one.
    if (softcap != 0.0f) {
        float scale = 1.0f/sqrtf((float)D);
        scale /= softcap;
        char qq[8192];
        for (int h = 0; h < H; h++) for (int iq = 0; iq < NQ; iq++) {
            tq->from_float((float*)((char*)q->data + iq*q->nb[1] + h*q->nb[2]), qq, D);
            for (int t = 0; t < NKV; t++) {
                float s;
                tq->vec_dot(D, &s, 0, (char*)k->data + t*k->nb[1] + (h/(H/HKV))*k->nb[2], 0, qq, 0, 1);
                s = s*scale;
                float th = tanhf(s);
                printf("tanhf 0x%08x 0x%08x\n", *(uint32_t*)&s, *(uint32_t*)&th);
            }
        }
    }
    ggml_free(ctx);
}

static void fwht_case(int n, int rows) {
    struct ggml_init_params ip = { 16*1024*1024, NULL, false };
    struct ggml_context * ctx = ggml_init(ip);
    struct ggml_tensor * rot = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n);
    struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, rows);
    memset(rot->data, 0, ggml_nbytes(rot));
    float * xd = x->data;
    for (int i = 0; i < n*rows; i++) xd[i] = rnd();
    struct ggml_tensor * r = ggml_mul_mat(ctx, rot, x);
    ggml_mul_mat_set_hint(r, GGML_HINT_SRC0_IS_HADAMARD);
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, r);
    ggml_graph_compute_with_ctx(ctx, gf, 1);
    printf("fwht n=%d rows=%d\n", n, rows);
    float * rd = r->data;
    for (int i = 0; i < n*rows; i++) printf("0x%08x,%c", *(uint32_t*)&rd[i], (i % 8 == 7) ? '\n' : ' ');
    printf("\n");
    ggml_free(ctx);
}

static void dot_case(int n) {
    const struct ggml_type_traits_cpu * tq = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    float a[4096], b[4096]; char qa[8192], qb[8192];
    for (int i = 0; i < n; i++) a[i] = rnd();
    for (int i = 0; i < n; i++) b[i] = rnd();
    tq->from_float(a, qa, n); tq->from_float(b, qb, n);
    float s; tq->vec_dot(n, &s, 0, qa, 0, qb, 0, 1);
    printf("dot n=%d 0x%08x\n", n, *(uint32_t*)&s);
}

int main(void) {
    ggml_cpu_init();
    fwht_case(64, 2);
    fwht_case(128, 1);
    for (int n = 32; n <= 256; n += 32) dot_case(n);
    fa_case(128, 4, 2, 5, 1, 0.0f);
    fa_case(96, 2, 1, 7, 2, 0.0f);
    fa_case(64, 2, 2, 3, 1, 30.0f);
    return 0;
}
