// What ggml-metal's top-k keeps of equal scores where the last columns are
// masked, as they are for a token that does not see every block, for
// crates/frink-quant/src/tie_order/tests.rs.
//
// Each row is `row` of argsort_ties.cpp with -inf from column `seen` on. A
// line is the columns, the number of different scores, `seen`, and the ids
// kept, ascending.
//
// Needs a Mac; built as argsort_ties.cpp is:
//
//   ./top_k_ties > crates/frink-quant/src/tie_order/ggml_metal_top_k.txt
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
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
    for (uint32_t n : { 33, 64, 86, 128, 129, 192 }) {
        for (uint32_t kinds : { 1, 2, 7 }) {
            for (uint32_t seen : { n / 4, n * 2 / 3, n - 1 }) {
                for (uint32_t kept : { 3, 7 }) {
                    ggml_init_params params = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
                    ggml_context * ctx = ggml_init(params);
                    ggml_tensor * scores = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
                    ggml_tensor * top = ggml_top_k(ctx, scores, kept);
                    ggml_cgraph * graph = ggml_new_graph(ctx);
                    ggml_build_forward_expand(graph, top);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
                    std::vector<float> v = row(n, kinds);
                    std::fill(v.begin() + seen, v.end(), -INFINITY);
                    ggml_backend_tensor_set(scores, v.data(), 0, n * sizeof(float));
                    if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) {
                        return 1;
                    }
                    std::vector<int32_t> ids(kept);
                    ggml_backend_tensor_get(top, ids.data(), 0, kept * sizeof(int32_t));
                    std::sort(ids.begin(), ids.end());
                    printf("%u %u %u", n, kinds, seen);
                    for (int32_t id : ids) {
                        printf(" %d", id);
                    }
                    printf("\n");
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                }
            }
        }
    }
    ggml_backend_free(gpu);
}
