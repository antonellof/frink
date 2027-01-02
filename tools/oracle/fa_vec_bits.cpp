// The bits ggml-metal answers for attention with fewer than 20 queries, one
// FLASH_ATTN_EXT a line. `tools/oracle/fa_vec_bits.sh` builds and runs it; the
// test in crates/frink-metal/src/attn/tests/fa_batch.rs makes the same inputs.
//
//   type width queries cells used window softcap sinks hash
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static const int HEADS = 4, KV_HEADS = 2;

static uint32_t step(uint32_t & x) { return x = x * 1664525u + 1013904223u; }

static std::vector<float> noise(size_t n, uint32_t seed) {
    std::vector<float> out(n);
    for (auto & v : out) v = (float) (step(seed) >> 8) / (float) (1 << 23) - 1.0f;
    return out;
}

// [width, cells, KV_HEADS] of `used` rows a head, in the order Frink stores
// them ([width, KV_HEADS, used]); the other cells are zero.
static std::vector<char> cache(ggml_type type, int width, int cells, int used, uint32_t seed) {
    const size_t row = ggml_row_size(type, width);
    std::vector<char> out(row * cells * KV_HEADS);
    for (int r = 0; r < used; r++) for (int h = 0; h < KV_HEADS; h++) {
        char * to = out.data() + row * (size_t) (h * cells + r);
        if (type == GGML_TYPE_F16) {
            for (int i = 0; i < width; i++) {
                ((ggml_fp16_t *) to)[i] = ggml_fp32_to_fp16((float) (step(seed) >> 8) / (float) (1 << 23) - 1.0f);
            }
            continue;
        }
        // Blocks of 32: a scale that is a power of two, so that every value is exact.
        const int codes = type == GGML_TYPE_Q8_0 ? 32 : 16;
        for (int b = 0; b < width / 32; b++, to += 2 + codes) {
            const ggml_fp16_t d = ggml_fp32_to_fp16(type == GGML_TYPE_Q8_0 ? 1.0f / 128 : 1.0f / 8);
            memcpy(to, &d, 2);
            for (int i = 0; i < codes; i++) to[2 + i] = (char) (step(seed) >> 24);
        }
    }
    return out;
}

static int family = 0;

int main() {
    ggml_log_set([](ggml_log_level, const char * text, void *) {
        if (const char * at = strstr(text, "MTLGPUFamilyApple")) sscanf(at, "MTLGPUFamilyApple%d", &family);
    }, nullptr);
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev || std::string(ggml_backend_dev_name(dev)).rfind("MTL", 0) != 0) return fprintf(stderr, "no Metal\n"), 1;
    ggml_backend_t metal = ggml_backend_dev_init(dev, nullptr);
    if (!family) return fprintf(stderr, "no Apple GPU family\n"), 1;
    printf("# ggml %s\n# family %d\n# type width queries cells used window softcap sinks hash\n", ggml_commit(), family);

    auto one = [&](ggml_type type, int width, int n_q, int cells, int used, int window, float softcap, bool sinks) {
        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, n_q, HEADS);
        ggml_tensor * k = ggml_new_tensor_3d(ctx, type, width, cells, KV_HEADS);
        ggml_tensor * v = ggml_new_tensor_3d(ctx, type, width, cells, KV_HEADS);
        ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, cells, n_q);
        ggml_tensor * s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, HEADS);
        ggml_tensor * o = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / sqrtf((float) width), 0.0f, softcap);
        if (sinks) ggml_flash_attn_ext_set_sinks(o, s);
        ggml_cgraph * g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g, o);
        if (!ggml_backend_supports_op(metal, o)) exit((fprintf(stderr, "not on Metal: %d\n", width), 2));
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, metal);

        // Frink's rows are [queries, HEADS, width].
        std::vector<float> from = noise((size_t) width * n_q * HEADS, 3), to(from.size());
        for (int r = 0; r < n_q; r++) for (int h = 0; h < HEADS; h++) {
            memcpy(&to[(size_t) (h * n_q + r) * width], &from[(size_t) (r * HEADS + h) * width], width * 4);
        }
        ggml_backend_tensor_set(q, to.data(), 0, ggml_nbytes(q));
        const auto ks = cache(type, width, cells, used, 5), vs = cache(type, width, cells, used, 7);
        ggml_backend_tensor_set(k, ks.data(), 0, ks.size());
        ggml_backend_tensor_set(v, vs.data(), 0, vs.size());
        std::vector<ggml_fp16_t> mask((size_t) cells * n_q, ggml_fp32_to_fp16(-INFINITY));
        for (int r = 0; r < n_q; r++) for (int c = 0; c <= used - n_q + r; c++) {
            if (window == 0 || used - n_q + r - c < window) mask[(size_t) r * cells + c] = 0;
        }
        ggml_backend_tensor_set(m, mask.data(), 0, ggml_nbytes(m));
        if (sinks) {
            const auto logits = noise(HEADS, 11);
            ggml_backend_tensor_set(s, logits.data(), 0, ggml_nbytes(s));
        }
        if (ggml_backend_graph_compute(metal, g) != GGML_STATUS_SUCCESS) exit(3);
        std::vector<uint32_t> got(ggml_nelements(o));
        ggml_backend_tensor_get(o, got.data(), 0, ggml_nbytes(o));
        uint64_t hash = 0xcbf29ce484222325ull;
        for (uint32_t x : got) for (int b = 0; b < 4; b++) hash = (hash ^ ((x >> (8 * b)) & 255)) * 0x100000001b3ull;
        printf("%s %d %d %d %d %d %g %d %016llx\n", ggml_type_name(type), width, n_q, cells, used, window, softcap, sinks, (unsigned long long) hash);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    };
    // Both sides of every step of the table, and a last tile that is not full.
    for (int width : { 32, 64, 96, 128, 256, 512 }) for (int cells : { 256, 768, 1024, 2048, 2304, 3840, 4096, 4352, 16128, 16384 }) {
        for (int n_q : { 1, 2, 3, 4, 8, 19 }) one(GGML_TYPE_F16, width, n_q, cells, cells - 9, 0, 0.0f, false);
    }
    for (ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) for (int width : { 64, 128, 256 }) {
        for (int cells : { 768, 1024, 4096 }) for (int n_q : { 2, 8 }) one(type, width, n_q, cells, cells - 9, 0, 0.0f, false);
    }
    for (int width : { 64, 128 }) for (int cells : { 256, 2304 }) {
        one(GGML_TYPE_F16, width, 8, cells, cells - 9, 0, 30.0f, false);
        one(GGML_TYPE_F16, width, 8, cells, cells - 9, 0, 0.0f, true);
        // No longer than upstream's own cache for a window of 100.
        if (cells == 256) one(GGML_TYPE_F16, width, 8, cells, cells - 9, 100, 0.0f, false);
    }
    return 0;
}
