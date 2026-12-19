// libllama's own 6-token prefill against six one-token decodes of the same ids.
#include "llama.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static void quiet(enum ggml_log_level l, const char * t, void * u) { (void) l; (void) t; (void) u; }
static float * run(struct llama_model * m, enum ggml_type kv, int fa, int one, int nv) {
    llama_token ids[6] = { 3, 7, 11, 19, 23, 5 };
    struct llama_context_params p = llama_context_default_params();
    p.n_ctx = 64; p.n_batch = 64; p.n_ubatch = 64; p.n_threads = 2; p.n_threads_batch = 2;
    p.type_k = kv; p.type_v = kv;
    p.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    struct llama_context * c = llama_init_from_model(m, p);
    if (!c) return NULL;
    int bad = 0;
    if (one) for (int i = 0; i < 6; i++) bad |= llama_decode(c, llama_batch_get_one(ids + i, 1));
    else bad = llama_decode(c, llama_batch_get_one(ids, 6));
    float * out = malloc(sizeof(float) * nv);
    if (bad) return NULL;
    memcpy(out, llama_get_logits_ith(c, -1), sizeof(float) * nv);
    llama_free(c);
    return out;
}
int main(int argc, char ** argv) {
    llama_log_set(quiet, NULL);
    llama_backend_init();
    for (int a = 1; a < argc; a++) {
        struct llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        struct llama_model * m = llama_model_load_from_file(argv[a], mp);
        if (!m) { printf("GAP %s load failed\n", argv[a]); continue; }
        int nv = llama_vocab_n_tokens(llama_model_get_vocab(m));
        const char * n = strrchr(argv[a], '/');
        for (int t = 0; t < 2; t++) for (int fa = 0; fa < 2; fa++) {
            enum ggml_type kv = t ? GGML_TYPE_F32 : GGML_TYPE_F16;
            float * x = run(m, kv, fa, 0, nv), * y = run(m, kv, fa, 1, nv), w = 0;
            for (int i = 0; x && y && i < nv; i++) w = fmaxf(w, fabsf(x[i] - y[i]));
            printf("GAP %s kv=%s flash=%d %s%.3e\n", n ? n + 1 : argv[a], t ? "f32" : "f16", fa, x && y ? "" : "failed ", w);
        }
        llama_model_free(m);
    }
    return 0;
}
