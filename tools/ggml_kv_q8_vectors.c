// The libggml answers frink_core::kv_q8's tests pin (#535, #786, #788): each
// file under crates/frink-core/src/kv_q8/ggml_vectors/ is this program's
// stdout at the pin, against one ISA's libggml. tools/oracle/kv_q8_vectors.sh
// builds and runs it from scripts/oracle.sh (Apple silicon: aarch64.txt;
// CI's x86 oracle job: x86_avx2.txt and x86_generic.txt). By hand:
//   O=target/oracle/$(cat tools/llama_cpp_pin)
//   cc -O2 -std=c11 tools/ggml_kv_q8_vectors.c -I$O/src/ggml/include \
//      -L$O/build/bin -lggml -lggml-base -lggml-cpu -lm -Wl,-rpath,$O/build/bin -o /tmp/kvq8
//
// It draws its inputs from one LCG, in order: two Walsh-Hadamard transforms
// (ggml_mul_mat with GGML_HINT_SRC0_IS_HADAMARD, the CPU's FWHT), eight
// q8_0 dots (the CPU type traits' from_float and vec_dot), three
// ggml_flash_attn_ext calls over q8_0 K and V on one thread, then four
// over K and V of different types (q8_0/f16, f16/q8_0, f32/f16,
// f16/f32: -ctk and -ctv apart, #788), an f32 half cast to f16 before
// the flash op as llama.cpp's graph casts it, then seventeen
// ggml_vec_dot_f32 calls (#801), then eleven ggml_ssm_conv calls (#811).
// The answers are those of
// the ISA libggml was built for, and under a softcap of its C library's
// tanhf, which each capped case also prints per score.

#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "ggml.h"
#include "ggml-cpu.h"

static uint32_t st = 12345;
static float rnd(void) { st = st * 1664525u + 1013904223u; return ((float)(st >> 8) / 16777216.0f - 0.5f) * 4.0f; }

static void store_row(enum ggml_type t, const float * src, char * dst, int n) {
    if (t == GGML_TYPE_F32) {
        memcpy(dst, src, n*sizeof(float));
    } else {
        ggml_get_type_traits_cpu(t)->from_float(src, dst, n);
    }
}

static void fa_case_kv(int D, int H, int HKV, int NKV, int NQ, float softcap,
                       enum ggml_type tk, enum ggml_type tv) {
    struct ggml_init_params ip = { 64*1024*1024, NULL, false };
    struct ggml_context * ctx = ggml_init(ip);
    struct ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, NQ, H);
    struct ggml_tensor * k = ggml_new_tensor_3d(ctx, tk, D, NKV, HKV);
    struct ggml_tensor * v = ggml_new_tensor_3d(ctx, tv, D, NKV, HKV);
    float * qd = q->data;
    for (int i = 0; i < D*NQ*H; i++) qd[i] = rnd();
    float tmp[4096];
    for (int h = 0; h < HKV; h++) for (int t = 0; t < NKV; t++) {
        for (int i = 0; i < D; i++) tmp[i] = rnd();
        store_row(tk, tmp, (char*)k->data + t*k->nb[1] + h*k->nb[2], D);
    }
    for (int h = 0; h < HKV; h++) for (int t = 0; t < NKV; t++) {
        for (int i = 0; i < D; i++) tmp[i] = rnd();
        store_row(tv, tmp, (char*)v->data + t*v->nb[1] + h*v->nb[2], D);
    }
    // llama.cpp casts an f32 K or V to f16 before the flash op
    // (build_attn_mha, src/llama-graph.cpp), and so does this.
    struct ggml_tensor * ka = tk == GGML_TYPE_F32 ? ggml_cast(ctx, k, GGML_TYPE_F16) : k;
    struct ggml_tensor * va = tv == GGML_TYPE_F32 ? ggml_cast(ctx, v, GGML_TYPE_F16) : v;
    struct ggml_tensor * out = ggml_flash_attn_ext(ctx, q, ka, va, NULL, 1.0f/sqrtf((float)D), 0.0f, softcap);
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, 1);
    if (tk == GGML_TYPE_Q8_0 && tv == GGML_TYPE_Q8_0) {
        printf("case D=%d H=%d HKV=%d NKV=%d NQ=%d softcap=%g\n", D, H, HKV, NKV, NQ, softcap);
    } else {
        printf("case D=%d H=%d HKV=%d NKV=%d NQ=%d softcap=%g K=%s V=%s\n", D, H, HKV, NKV, NQ,
               softcap, ggml_type_name(tk), ggml_type_name(tv));
    }
    float * od = out->data;
    for (int i = 0; i < D*H*NQ; i++) printf("0x%08x,%c", *(uint32_t*)&od[i], (i % 8 == 7) ? '\n' : ' ');
    printf("\n");
    // Under a softcap the answer is also the C library's tanhf, which
    // ggml calls per score (`s = logit_softcap*tanhf(s)`): two hosts of
    // one ISA with different libms (glibc 2.39's tanhf and the
    // correctly rounded one of later glibc) answer differently. Each
    // score ggml capped, computed as ggml computes it (Q through the K
    // type's vec_dot_type, the K type's vec_dot), and this libm's tanhf
    // of it, so a reader can tell whether its own libm is this one.
    if (softcap != 0.0f) {
        float scale = 1.0f/sqrtf((float)D);
        scale /= softcap;
        const struct ggml_type_traits_cpu * tkt = ggml_get_type_traits_cpu(ka->type);
        const struct ggml_type_traits_cpu * tqt = ggml_get_type_traits_cpu(tkt->vec_dot_type);
        char qq[16384];
        for (int h = 0; h < H; h++) for (int iq = 0; iq < NQ; iq++) {
            tqt->from_float((float*)((char*)q->data + iq*q->nb[1] + h*q->nb[2]), qq, D);
            for (int t = 0; t < NKV; t++) {
                float s;
                tkt->vec_dot(D, &s, 0, (char*)ka->data + t*ka->nb[1] + (h/(H/HKV))*ka->nb[2], 0, qq, 0, 1);
                s = s*scale;
                float th = tanhf(s);
                printf("tanhf 0x%08x 0x%08x\n", *(uint32_t*)&s, *(uint32_t*)&th);
            }
        }
    }
    ggml_free(ctx);
}

static void fa_case(int D, int H, int HKV, int NKV, int NQ, float softcap) {
    fa_case_kv(D, H, HKV, NKV, NQ, softcap, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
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

// ggml_vec_dot_f32, the F32 type's vec_dot (#801): its body follows the
// SIMD width libggml was built for (NEON, AVX2, SSE3 without AVX).
static void vdot_case(int n) {
    const struct ggml_type_traits_cpu * tf = ggml_get_type_traits_cpu(GGML_TYPE_F32);
    float a[4096], b[4096];
    for (int i = 0; i < n; i++) a[i] = rnd();
    for (int i = 0; i < n; i++) b[i] = rnd();
    float s; tf->vec_dot(n, &s, 0, a, 0, b, 0, 1);
    printf("vdot n=%d 0x%08x\n", n, *(uint32_t*)&s);
}

// ggml_ssm_conv (#811): per channel and token a float accumulator over
// the d_conv taps in order, `sumf += s*c`, which the compiler vectorizes
// and, where the build has FMA, contracts in the scalar remainder.
static void ssm_conv_case(int nc, int d_inner, int n_t) {
    struct ggml_init_params ip = { 16*1024*1024, NULL, false };
    struct ggml_context * ctx = ggml_init(ip);
    struct ggml_tensor * sx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nc - 1 + n_t, d_inner, 1);
    struct ggml_tensor * c = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc, d_inner);
    float * sd = sx->data;
    for (int i = 0; i < (nc - 1 + n_t)*d_inner; i++) sd[i] = rnd();
    float * cd = c->data;
    for (int i = 0; i < nc*d_inner; i++) cd[i] = rnd();
    struct ggml_tensor * out = ggml_ssm_conv(ctx, sx, c);
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, 1);
    printf("ssmconv nc=%d d_inner=%d n_t=%d\n", nc, d_inner, n_t);
    float * od = out->data;
    for (int i = 0; i < d_inner*n_t; i++) printf("0x%08x,%c", *(uint32_t*)&od[i], (i % 8 == 7) ? '\n' : ' ');
    printf("\n");
    ggml_free(ctx);
}

int main(void) {
    ggml_cpu_init();
    fwht_case(64, 2);
    fwht_case(128, 1);
    for (int n = 32; n <= 256; n += 32) dot_case(n);
    fa_case(128, 4, 2, 5, 1, 0.0f);
    fa_case(96, 2, 1, 7, 2, 0.0f);
    fa_case(64, 2, 2, 3, 1, 30.0f);
    // K and V of different types (-ctk and -ctv apart, #788).
    fa_case_kv(128, 4, 2, 5, 1, 0.0f, GGML_TYPE_Q8_0, GGML_TYPE_F16);
    fa_case_kv(96, 2, 1, 7, 2, 0.0f, GGML_TYPE_F16, GGML_TYPE_Q8_0);
    fa_case_kv(64, 2, 2, 3, 1, 30.0f, GGML_TYPE_F32, GGML_TYPE_F16);
    fa_case_kv(64, 4, 2, 4, 1, 0.0f, GGML_TYPE_F16, GGML_TYPE_F32);
    // f32 dots at widths around every body's step and leftover split.
    static const int vdot_widths[] = {1, 3, 4, 5, 8, 15, 16, 17, 31, 32, 33, 47, 64, 65, 100, 128, 131};
    for (unsigned i = 0; i < sizeof vdot_widths / sizeof vdot_widths[0]; i++) vdot_case(vdot_widths[i]);
    // ggml_ssm_conv at every tap count from 1 to 9, and 12, 13.
    static const int conv_taps[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13};
    for (unsigned i = 0; i < sizeof conv_taps / sizeof conv_taps[0]; i++) ssm_conv_case(conv_taps[i], 8, 2);
    return 0;
}
