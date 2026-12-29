// libllama's answer for EAGLE-3 drafting rounds, the golden that
// `crates/frink-models/tests/eagle3_graphs.rs` holds frink to.
//
//   eagle3_ref <target.gguf> <draft.gguf> <n_max> <rounds> <tok0> <tok1> ...
//
// The loop is `common_speculative_impl_draft_eagle3`, written out against
// the public and `llama-ext.h` API so every step frink mirrors is visible
// here:
//
//   1. the target decodes the committed tokens with the input of the
//      draft's three layers extracted;
//   2. the draft's encoder turns each position p into a row g[p], and its
//      decoder reads (token p + 1, g[p]) at position p (`process()`);
//   3. the anchor completes the last pair, (anchor, g[last]) at `last`,
//      and each drafted token is read beside the decoder's own row before
//      its output norm, `n_max` times (`draft()`);
//   4. the drafted cells leave the draft's KV.
//
// Round r commits the first `r % (n_max + 1)` drafts whatever the target
// thinks of them, as `mtp_reference.cpp` does and for its reason. Printed,
// one line per round:
//   round <r> anchor <id> draft <id...> scores <f32...>
// where `scores` are the drafted tokens' logits.
//
// F32 KV and no flash attention, as every other golden here.

#include "llama.h"
#include "../src/llama-ext.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static llama_context * make_ctx(llama_model * model, llama_context * other) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = 128;
    cp.n_ubatch = 128;
    cp.no_perf = true;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.ctx_other = other;
    return llama_init_from_model(model, cp);
}

static int argmax(const float * v, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

static void process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch, const char * what) {
    if (llama_process(ctx, type, batch) != 0) {
        fprintf(stderr, "%s failed\n", what);
        exit(1);
    }
}

int main(int argc, char ** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s <target.gguf> <draft.gguf> <n_max> <rounds> <tok...>\n", argv[0]);
        return 2;
    }
    const int n_max = atoi(argv[3]);
    const int rounds = atoi(argv[4]);
    std::vector<llama_token> committed;
    for (int i = 5; i < argc; ++i) committed.push_back((llama_token) atoi(argv[i]));

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    llama_model * tgt = llama_model_load_from_file(argv[1], mp);
    llama_model * dft = llama_model_load_from_file(argv[2], mp);
    if (!tgt || !dft) return 1;
    llama_context * ctx_t = make_ctx(tgt, nullptr);
    llama_context * ctx_d = make_ctx(dft, ctx_t);
    if (!ctx_t || !ctx_d) return 1;

    const int32_t * layers = llama_model_target_layer_ids(dft);
    const int n_layers = (int) llama_model_target_layer_ids_n(dft);
    for (int k = 0; k < n_layers; ++k) llama_set_embeddings_layer_inp(ctx_t, (uint32_t) layers[k], true);
    llama_set_embeddings_nextn(ctx_d, true, true);

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(tgt));
    const size_t n_embd_t = llama_model_n_embd(tgt);
    const size_t n_embd_d = llama_model_n_embd(dft);
    const size_t n_enc = n_layers * n_embd_t;
    llama_batch_ext * bt = llama_batch_ext_init(ctx_t);
    llama_batch_ext * bd = llama_batch_ext_init(ctx_d);

    // The target over the committed tokens, and the encoder over its rows:
    // `g` holds one per position.
    std::vector<float> g;
    auto target_forward = [&]() {
        const size_t n = committed.size();
        llama_memory_clear(llama_get_memory(ctx_t), true);
        llama_batch_ext_clear(bt);
        for (size_t i = 0; i < n; ++i) {
            const int32_t idx = llama_batch_ext_add_token(bt, 0, committed[i]);
            const llama_pos p = (llama_pos) i;
            llama_batch_ext_set_pos(bt, idx, &p);
            llama_batch_ext_set_output_logits(bt, idx, true);
        }
        process(ctx_t, LLAMA_PROCESS_TYPE_DECODE, bt, "target decode");
        std::vector<float> feats(n * n_enc);
        for (int k = 0; k < n_layers; ++k) {
            const float * src = llama_get_embeddings_layer_inp(ctx_t, (uint32_t) layers[k]);
            for (size_t i = 0; i < n; ++i) {
                memcpy(feats.data() + i * n_enc + k * n_embd_t, src + i * n_embd_t, n_embd_t * sizeof(float));
            }
        }
        llama_batch_ext_clear(bd);
        llama_pos p = llama_memory_seq_pos_max(llama_get_memory(ctx_d), 0) + 1;
        for (size_t i = 0; i < n; ++i, ++p) {
            const int32_t idx = llama_batch_ext_add_embd(bd, 0, { feats.data() + i * n_enc, 1, n_enc });
            llama_batch_ext_set_pos(bd, idx, &p);
            llama_batch_ext_set_output_logits(bd, idx, true);
        }
        process(ctx_d, LLAMA_PROCESS_TYPE_ENCODE, bd, "encode");
        const float * rows = llama_get_embeddings_nextn(ctx_d);
        g.assign(rows, rows + n * n_embd_d);
        return (llama_token) argmax(llama_get_logits_ith(ctx_t, (int32_t) n - 1), n_vocab);
    };
    auto pair = [&](llama_token id, size_t at, const float * row, bool output) {
        const int32_t idx = llama_batch_ext_add_token(bd, 0, id);
        const llama_pos p = (llama_pos) at;
        llama_batch_ext_set_pos(bd, idx, &p);
        llama_batch_ext_set_output_logits(bd, idx, output);
        if (!llama_batch_ext_set_embd_token(bd, idx, { row, 1, n_embd_d })) {
            fprintf(stderr, "the draft context takes no row\n");
            exit(1);
        }
    };
    // The pairs that stand at `from` and after, but the last position's.
    auto follow = [&](size_t from) {
        llama_memory_seq_rm(llama_get_memory(ctx_d), 0, (llama_pos) from, -1);
        llama_batch_ext_clear(bd);
        for (size_t p = from; p + 1 < committed.size(); ++p) {
            pair(committed[p + 1], p, g.data() + p * n_embd_d, false);
        }
        if (from + 1 < committed.size()) process(ctx_d, LLAMA_PROCESS_TYPE_DECODE, bd, "draft follow");
    };

    llama_token anchor = target_forward();
    follow(0);
    for (int r = 0; r < rounds; ++r) {
        const size_t last = committed.size() - 1;
        std::vector<llama_token> draft;
        std::vector<float> scores;
        std::vector<float> row(g.begin() + last * n_embd_d, g.begin() + (last + 1) * n_embd_d);
        llama_token token = anchor;
        for (int i = 0; i < n_max; ++i) {
            llama_batch_ext_clear(bd);
            pair(token, last + i, row.data(), true);
            process(ctx_d, LLAMA_PROCESS_TYPE_DECODE, bd, "draft decode");
            const float * logits = llama_get_logits_ith(ctx_d, 0);
            token = argmax(logits, n_vocab);
            draft.push_back(token);
            scores.push_back(logits[token]);
            memcpy(row.data(), llama_get_embeddings_nextn_ith(ctx_d, 0), n_embd_d * sizeof(float));
        }
        printf("round %d anchor %d draft", r, anchor);
        for (auto t : draft) printf(" %d", t);
        printf(" scores");
        for (auto s : scores) printf(" %.9g", s);
        printf("\n");

        const int kept = r % (n_max + 1);
        committed.push_back(anchor);
        committed.insert(committed.end(), draft.begin(), draft.begin() + kept);
        llama_memory_seq_rm(llama_get_memory(ctx_d), 0, (llama_pos) last, -1);
        anchor = target_forward();
        follow(last);
    }

    llama_batch_ext_free(bt);
    llama_batch_ext_free(bd);
    llama_free(ctx_d);
    llama_free(ctx_t);
    llama_model_free(dft);
    llama_model_free(tgt);
    llama_backend_free();
    return 0;
}
