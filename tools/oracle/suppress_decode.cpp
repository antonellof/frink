// A greedy decode of a checkpoint that suppresses tokens
// (tokenizer.ggml.suppress_tokens), through the sampler chain
// common_sampler_init builds (common/sampling.cpp) at the pin.
//
//   suppress_decode <model.gguf> < cases.json > golden.json
//
// A case is a repeat penalty and the bias entries in --logit-bias's
// spelling. Its answer is the tokens chosen, their text, and at each step
// the argmax of the raw logits, which is what a chain that forgot the
// suppressed tokens would choose.
//
// Read by crates/frink-server/src/suppress_tests.rs and
// crates/frink-cli/tests/suppress_tokens.rs.
#include "common.h"
#include "json.h"
#include "llama.h"
#include "sampling.h"

#include <algorithm>
#include <cstdio>
#include <iostream>
#include <iterator>
#include <string>
#include <unistd.h>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: suppress_decode <model.gguf> < cases.json\n");
        return 2;
    }
    const int answer = dup(STDOUT_FILENO);
    dup2(STDERR_FILENO, STDOUT_FILENO);

    llama_backend_init();
    auto mparams         = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model  = llama_model_load_from_file(argv[1], mparams);
    if (!model) {
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    const std::string   text((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    const common_json   spec    = common_json::parse(text);
    const std::string   prompt  = spec.at("prompt").get<std::string>();
    const int           predict = spec.at("n_predict").get<int>();

    common_json cases = common_json::array();
    for (const auto & one_case : spec.at("cases")) {
        auto cparams    = llama_context_default_params();
        cparams.n_ctx   = 64;
        llama_context * ctx = llama_init_from_model(model, cparams);
        if (!ctx) {
            return 1;
        }
        common_params_sampling params;
        params.temp           = 0.0f;
        params.penalty_repeat = one_case.value("repeat", 1.0f);
        for (const auto & entry : one_case.at("bias")) {
            const std::string bias = entry.get<std::string>();
            const size_t      at   = bias.find_first_of("+-");
            const float       sign = bias[at] == '-' ? -1.0f : 1.0f;
            params.logit_bias.push_back({ std::stoi(bias.substr(0, at)), sign * std::stof(bias.substr(at + 1)) });
        }
        common_sampler * smpl = common_sampler_init(model, params);

        std::vector<llama_token> tokens = common_tokenize(vocab, prompt, true, true);
        for (const llama_token token : tokens) {
            common_sampler_accept(smpl, token, false);
        }
        common_json chosen = common_json::array();
        common_json raw    = common_json::array();
        std::string out;
        for (int i = 0; i < predict; i++) {
            if (llama_decode(ctx, llama_batch_get_one(tokens.data(), (int32_t) tokens.size())) != 0) {
                return 1;
            }
            const float * logits = llama_get_logits_ith(ctx, -1);
            raw.push_back((int) (std::max_element(logits, logits + llama_vocab_n_tokens(vocab)) - logits));
            const llama_token token = common_sampler_sample(smpl, ctx, -1);
            common_sampler_accept(smpl, token, true);
            chosen.push_back((int) token);
            if (llama_vocab_is_eog(vocab, token)) {
                break;
            }
            out += common_token_to_piece(ctx, token);
            tokens = { token };
        }
        common_json entry = common_json::object();
        entry["name"]       = one_case.at("name");
        entry["tokens"]     = chosen;
        entry["raw_argmax"] = raw;
        entry["text"]       = out;
        cases.push_back(entry);
        common_sampler_free(smpl);
        llama_free(ctx);
    }
    common_json out = common_json::object();
    out["cases"]    = cases;

    const std::string body = out.dump(1) + "\n";
    size_t            at   = 0;
    while (at < body.size()) {
        const ssize_t n = write(answer, body.data() + at, body.size() - at);
        if (n <= 0) {
            return 1;
        }
        at += n;
    }
    llama_model_free(model);
    return 0;
}
