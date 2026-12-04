// The oracle's dynamic temperature: llama_sampler_init_temp_ext
// (src/llama-sampler.cpp) applied by libllama at the pin to a few fixed
// logit lists, each printed by token id. Its output is the table in
// crates/frink-models/src/sampler_chain.rs,
// `dynamic_temperature_matches_libllama`.
//
//   cc -I<llama.cpp>/include -I<llama.cpp>/ggml/include tools/oracle/temp_ext.c \
//      -L<build>/bin -lllama -Wl,-rpath,<build>/bin -o temp_ext && ./temp_ext
#include "llama.h"
#include <stdio.h>
#include <math.h>
static void run(const char *name, const float *logits, int n, float t, float d, float e) {
    llama_token_data data[16];
    for (int i = 0; i < n; i++) { data[i].id = i; data[i].logit = logits[i]; data[i].p = 0.0f; }
    llama_token_data_array arr = { data, (size_t)n, -1, false };
    struct llama_sampler *s = llama_sampler_init_temp_ext(t, d, e);
    llama_sampler_apply(s, &arr);
    printf("%s t=%g d=%g e=%g size=%zu:", name, t, d, e, arr.size);
    for (int id = 0; id < n; id++)
        for (size_t i = 0; i < arr.size; i++)
            if (arr.data[i].id == id) printf(" %d:%.9g", id, arr.data[i].logit);
    printf("\n");
    llama_sampler_free(s);
}
int main(void) {
    float a[] = {3.0f, 1.0f, 0.5f, -1.0f, 2.0f};
    float flat[] = {1.0f, 1.0f, 1.0f, 1.0f};
    float peak[] = {0.0f, -200.0f, -200.0f};
    float one[] = {2.0f};
    run("a", a, 5, 0.8f, 0.5f, 1.0f);
    run("a", a, 5, 0.8f, 0.5f, 2.0f);
    run("a", a, 5, 1.0f, 2.0f, 0.5f);
    run("flat", flat, 4, 0.7f, 0.3f, 1.0f);
    run("peak", peak, 3, 0.5f, 1.0f, 1.0f);
    run("one", one, 1, 0.5f, 1.0f, 1.0f);
    run("a", a, 5, 0.8f, -1.0f, 1.0f);
    return 0;
}
