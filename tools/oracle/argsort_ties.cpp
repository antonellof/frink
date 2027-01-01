// The order ggml-metal's argsort leaves equal scores in, for
// crates/frink-quant/src/tie_order/tests.rs.
//
// Each row is made by `row` below, which the test repeats. A line is the
// row's width, its number of different scores, the FNV-1a of the whole order
// (ids as little-endian u32) and the first ids.
//
// Needs a Mac: build against a libggml with Metal at the commit in
// tools/llama_cpp_pin. The blocks are as wide as the GPU's threadgroup
// allows, printed by ggml as th_max (1024 on an M5), and the test assumes
// 1024.
//
//   clang++ -std=c++17 -I$SRC/ggml/include tools/oracle/argsort_ties.cpp \
//       -L$LIB -lggml -lggml-base -Wl,-rpath,$LIB -o argsort_ties
//   ./argsort_ties > crates/frink-quant/src/tie_order/ggml_metal.txt
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <vector>

static std::vector<float> row(uint32_t n, uint32_t kinds) {
    uint32_t x = n * 2654435761u + kinds;
    std::vector<float> v(n);
    for (float & s : v) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = (float) (x % kinds) * 0.25f - 0.25f;
    }
    return v;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!gpu) {
        fprintf(stderr, "no GPU\n");
        return 1;
    }
    for (uint32_t n : { 2, 3, 4, 5, 6, 7, 8, 9, 16, 24, 33, 60, 64, 82, 100, 128, 129, 256, 300, 512, 896, 1024, 1025, 1500, 2049, 3000 }) {
        for (uint32_t kinds : { 1, 2, 3, 7 }) {
            ggml_init_params params = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx = ggml_init(params);
            ggml_tensor * scores = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
            ggml_tensor * order = ggml_argsort(ctx, scores, GGML_SORT_ORDER_DESC);
            ggml_cgraph * graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, order);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
            const std::vector<float> v = row(n, kinds);
            ggml_backend_tensor_set(scores, v.data(), 0, n * sizeof(float));
            if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) {
                return 1;
            }
            std::vector<uint32_t> ids(n);
            ggml_backend_tensor_get(order, ids.data(), 0, n * sizeof(uint32_t));
            uint32_t hash = 2166136261u;
            for (uint32_t id : ids) {
                for (int b = 0; b < 4; b++) {
                    hash = (hash ^ ((id >> (8 * b)) & 0xff)) * 16777619u;
                }
            }
            printf("%u %u %08x", n, kinds, hash);
            for (uint32_t i = 0; i < n && i < 16; i++) {
                printf(" %u", ids[i]);
            }
            printf("\n");
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }
    ggml_backend_free(gpu);
}
