// What libllama ranks and keeps in every layer that chooses: a router's
// experts (ggml_argsort) and an indexer's positions or blocks (ggml_top_k).
// A ggml_step is a choice too, between its argument and 0: ZAYA1's, whether a
// token skips its expert. It is printed as two scores, the argument and 0. The
// step is written over its argument, which is therefore kept when the ggml_sub
// before it has run.
// choice_margin.py runs it and judges a prompt by it.
//
//   ./choice_gaps MODEL PROMPT_TOKENS "3 7 11 ..." EXPERTS_A_TOKEN
//
// The first PROMPT_TOKENS are one batch, the others follow one by one, over an
// f16 cache with flash attention on auto. A line is the ranked tensor, which
// of its name in the batch, the position, the ids kept, ascending, and the
// scores of all:
//
//   ffn_moe_probs-1 0 16 | 2 5 | 0.31 0.02 ...
//
// On the GPU, or with CPU=1 set on the CPU alone. Built against the libllama
// at the pin:
//
//   c++ -std=c++17 -O2 tools/oracle/choice_gaps.cpp -I$SRC/include \
//       -I$SRC/ggml/include -L$BIN -lllama -lggml -lggml-base \
//       -Wl,-rpath,$BIN -o choice_gaps
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <sstream>
#include <string>
#include <vector>

static int end_pos = 0;
static int n_experts = 0;
static std::map<std::string, int> seen;
static std::map<const ggml_tensor *, std::vector<float>> differences;

static bool on_node(ggml_tensor * t, bool ask, void *) {
    const bool top = t->op == GGML_OP_TOP_K;
    const bool step = t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_STEP;
    const bool sub = t->op == GGML_OP_SUB && t->type == GGML_TYPE_F32 && t->ne[0] == 1;
    if (ask) {
        return top || step || sub || t->op == GGML_OP_ARGSORT;
    }
    if (sub) {
        auto & kept = differences[t];
        kept.resize(ggml_nelements(t));
        ggml_backend_tensor_get(t, kept.data(), 0, ggml_nbytes(t));
        return true;
    }
    ggml_tensor * ranked = t->src[0];
    if (ranked->type != GGML_TYPE_F32 || !ggml_is_contiguous(ranked)) {
        fprintf(stderr, "%s is not read: not contiguous f32\n", ranked->name);
        return true;
    }
    if (step) {
        const auto found = differences.find(ranked);
        if (found == differences.end()) {
            fprintf(stderr, "%s is not read: no difference\n", ranked->name);
            return true;
        }
        const std::vector<float> & by = found->second;
        const int nth = seen["step"]++;
        for (size_t i = 0; i < by.size(); i++) {
            printf("step %d %d | %d | %.9g 0\n", nth, (int) (end_pos - by.size() + i),
                   by[i] > 0 ? 0 : 1, by[i]);
        }
        return true;
    }
    std::vector<int32_t> ids(ggml_nelements(t));
    std::vector<float> scores(ggml_nelements(ranked));
    ggml_backend_tensor_get(t, ids.data(), 0, ggml_nbytes(t));
    ggml_backend_tensor_get(ranked, scores.data(), 0, ggml_nbytes(ranked));
    const int64_t width = t->ne[0], columns = ranked->ne[0];
    const int64_t kept = top ? width : n_experts;
    const int nth = seen[ranked->name]++;
    // The last layer's rows may be the last tokens' alone.
    const int64_t rows = (int64_t) ids.size() / width;
    for (int64_t i = 0; i < rows; i++) {
        const auto row = ids.begin() + i * width;
        std::vector<int32_t> keep(row, row + kept);
        std::sort(keep.begin(), keep.end());
        printf("%s %d %d |", ranked->name, nth, (int) (end_pos - rows + i));
        for (int32_t id : keep) {
            printf(" %d", id);
        }
        printf(" |");
        for (int64_t c = 0; c < columns; c++) {
            printf(" %.9g", scores[i * columns + c]);
        }
        printf("\n");
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s MODEL PROMPT_TOKENS \"TOKENS\" EXPERTS_A_TOKEN\n", argv[0]);
        return 1;
    }
    const size_t n_prompt = atoi(argv[2]);
    n_experts = atoi(argv[4]);
    std::vector<llama_token> tokens;
    std::stringstream in(argv[3]);
    for (int t; in >> t;) {
        tokens.push_back(t);
    }
    if (n_prompt == 0 || n_prompt > tokens.size()) {
        fprintf(stderr, "%zu prompt tokens of %zu\n", n_prompt, tokens.size());
        return 1;
    }

    llama_backend_init();
    const bool cpu = getenv("CPU") != nullptr;
    ggml_backend_dev_t none[1] = { nullptr };
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = cpu ? 0 : 99;
    if (cpu) {
        mp.devices = none;
    }
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        return 1;
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = std::max<uint32_t>(128, tokens.size());
    cp.n_batch = cp.n_ubatch = cp.n_ctx;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    cp.cb_eval = on_node;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        return 1;
    }
    llama_batch batch = llama_batch_init(cp.n_batch, 0, 1);
    for (size_t at = 0; at < tokens.size();) {
        const int n = at ? 1 : (int) n_prompt;
        batch.n_tokens = n;
        end_pos = (int) at + n;
        seen.clear();
        differences.clear();
        for (int i = 0; i < n; i++) {
            batch.token[i] = tokens[at + i];
            batch.pos[i] = (int) at + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = i + 1 == n;
        }
        if (llama_decode(ctx, batch)) {
            return 1;
        }
        at += n;
    }
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
