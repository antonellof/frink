// libllama's answer for MTP drafting rounds, the golden that
// `crates/frink-models/tests/mtp_graphs.rs` holds frink to.
//
//   mtp_ref <model.gguf> <n_max> <rounds> <tok0> <tok1> ...
//   MTP_ASSISTANT=<draft.gguf> mtp_ref <target.gguf> <n_max> <rounds> ...
//
// The loop is `common_speculative_impl_draft_mtp` with one head, written
// out against the public API so every step frink mirrors is visible here:
//
//   1. the target decodes the prompt and keeps its `h_nextn` rows;
//   2. the head decodes the same tokens, each beside the row of the token
//      BEFORE it, the first beside zeros (`process()`);
//   3. the head decodes the anchor beside the last committed row, then its
//      own likeliest token beside its own row, `n_max` times (`draft()`);
//   4. the drafted cells leave the head's KV, the target decodes
//      `[anchor, drafts...]`, and step 2 runs over the committed prefix.
//
// With MTP_ASSISTANT the head is a file of its own that reads the target's
// KV and has none (`gemma4-assistant`, `is_mem_shared`): steps 2 and 4 of
// the head fall away, and every drafted token is decoded at the anchor's
// position. `gemma4_assistant_graphs.rs` replays those.
//
// Round r commits the first `r % (n_max + 1)` drafts whatever the target
// thinks of them: random weights agree on nothing, and every length has to
// be seen. The target starts over each round, because a recurrent one
// cannot drop its last tokens.
//
// Printed, one line per round:
//   round <r> anchor <id> draft <id...> scores <f32...>
// where `scores` are the drafted tokens' logits.
//
// F32 KV and no flash attention, as every other golden here.

#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static llama_context * make_ctx(llama_model * model, llama_context_type type, llama_context * other) {
    llama_context_params cp = llama_context_default_params();
    cp.ctx_type = type;
    cp.ctx_other = other;
    cp.n_ctx = 128;
    cp.n_batch = 128;
    cp.n_ubatch = 128;
    cp.no_perf = true;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    return llama_init_from_model(model, cp);
}

static int argmax(const float * v, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

static void add(llama_batch_ext * batch, llama_token id, llama_pos pos, const float * h, int n_embd) {
    const int32_t idx = llama_batch_ext_add_token(batch, 0, id);
    llama_batch_ext_set_pos(batch, idx, &pos);
    llama_batch_ext_set_output_logits(batch, idx, true);
    if (h && !llama_batch_ext_set_embd_state(batch, idx, { h, 1, (size_t) n_embd })) {
        fprintf(stderr, "the MTP context takes no state row\n");
        exit(1);
    }
}

static void decode(llama_context * ctx, llama_batch_ext * batch, const char * what) {
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        fprintf(stderr, "%s decode failed\n", what);
        exit(1);
    }
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <model.gguf> <n_max> <rounds> <tok...>\n", argv[0]);
        return 2;
    }
    const int n_max = atoi(argv[2]);
    const int rounds = atoi(argv[3]);
    std::vector<llama_token> committed;
    for (int i = 4; i < argc; ++i) committed.push_back((llama_token) atoi(argv[i]));

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.load_mtp = true;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const char * assistant = getenv("MTP_ASSISTANT");
    const bool shared = assistant != nullptr;
    llama_model * head = shared ? llama_model_load_from_file(assistant, mp) : model;
    if (!head) return 1;
    llama_context * ctx_t = make_ctx(model, LLAMA_CONTEXT_TYPE_DEFAULT, nullptr);
    llama_context * ctx_d = make_ctx(head, LLAMA_CONTEXT_TYPE_MTP, shared ? ctx_t : nullptr);
    if (!ctx_t || !ctx_d) return 1;
    llama_set_embeddings_nextn(ctx_t, true, false);
    llama_set_embeddings_nextn(ctx_d, true, true);

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    // As wide as every residual stream together on a model that has several.
    const int n_embd = llama_model_n_embd_nextn(model);
    llama_batch_ext * bt = llama_batch_ext_init(ctx_t);
    llama_batch_ext * bd = llama_batch_ext_init(ctx_d);

    // The target over the whole sequence: row i of `hidden` is `h_nextn`
    // after token i.
    std::vector<float> hidden;
    auto target_forward = [&](const std::vector<llama_token> & toks) {
        llama_memory_clear(llama_get_memory(ctx_t), true);
        llama_batch_ext_clear(bt);
        for (size_t i = 0; i < toks.size(); ++i) add(bt, toks[i], (llama_pos) i, nullptr, 0);
        decode(ctx_t, bt, "target");
        const float * h = llama_get_embeddings_nextn(ctx_t);
        hidden.assign(h, h + toks.size() * n_embd);
    };
    const std::vector<float> zeros(n_embd, 0.0f);
    // The head over the committed tokens from `from` on.
    auto follow = [&](size_t from) {
        if (shared) return;
        llama_memory_seq_rm(llama_get_memory(ctx_d), 0, (llama_pos) from, -1);
        llama_batch_ext_clear(bd);
        for (size_t i = from; i < committed.size(); ++i) {
            add(bd, committed[i], (llama_pos) i, i == 0 ? zeros.data() : hidden.data() + (i - 1) * n_embd, n_embd);
        }
        decode(ctx_d, bd, "head");
    };

    target_forward(committed);
    follow(0);
    llama_token anchor = argmax(llama_get_logits_ith(ctx_t, (int32_t) committed.size() - 1), n_vocab);

    for (int r = 0; r < rounds; ++r) {
        const size_t pos0 = committed.size();
        std::vector<llama_token> draft;
        std::vector<float> scores;
        std::vector<float> h(hidden.begin() + (pos0 - 1) * n_embd, hidden.begin() + pos0 * n_embd);
        llama_token token = anchor;
        for (int i = 0; i < n_max; ++i) {
            llama_batch_ext_clear(bd);
            add(bd, token, (llama_pos) (shared ? pos0 : pos0 + i), h.data(), n_embd);
            decode(ctx_d, bd, "draft");
            const float * logits = llama_get_logits_ith(ctx_d, 0);
            token = argmax(logits, n_vocab);
            draft.push_back(token);
            scores.push_back(logits[token]);
            memcpy(h.data(), llama_get_embeddings_nextn_ith(ctx_d, 0), n_embd * sizeof(float));
        }
        printf("round %d anchor %d draft", r, anchor);
        for (auto t : draft) printf(" %d", t);
        printf(" scores");
        for (auto s : scores) printf(" %.9g", s);
        printf("\n");

        const int kept = r % (n_max + 1);
        committed.push_back(anchor);
        committed.insert(committed.end(), draft.begin(), draft.begin() + kept);
        target_forward(committed);
        anchor = argmax(llama_get_logits_ith(ctx_t, (int32_t) committed.size() - 1), n_vocab);
        follow(pos0);
    }

    llama_batch_ext_free(bt);
    llama_batch_ext_free(bd);
    llama_free(ctx_d);
    llama_free(ctx_t);
    if (shared) llama_model_free(head);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
