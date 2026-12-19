// llama.cpp's own draw under a grammar: common_sampler_sample
// (common/sampling.cpp) at the pin, on logits given here instead of a
// model's. The model only lends its vocabulary and a context to hold them.
//
//   grammar_draw <model.gguf> < cases.json > golden.json
//
// A case is a grammar, the text already accepted, one logit per token
// spelled out in "logits" (every other token gets "rest") and the sampler
// settings. Its answer is every outcome many seeds give: the token, and the
// candidates common_sampler_get_candidates holds after that draw, by token
// id. The set does not depend on the random stream, which frink does not
// share, so frink must reach the same set. "freq" is how often each came up.
//
// Read by crates/frink-models/src/sampling/constrained/tests.rs.
#include "common.h"
#include "json.h"
#include "llama.h"
#include "sampling.h"

#include <algorithm>
#include <cstdio>
#include <iostream>
#include <iterator>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: grammar_draw <model.gguf> < cases.json\n");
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
    auto cparams        = llama_context_default_params();
    cparams.n_ctx       = 32;
    cparams.n_threads   = 1;
    llama_context * ctx = llama_init_from_model(model, cparams);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab         = llama_vocab_n_tokens(vocab);
    llama_token one           = 1;
    if (!ctx || llama_decode(ctx, llama_batch_get_one(&one, 1)) != 0) {
        return 1;
    }
    float * row = llama_get_logits_ith(ctx, -1);

    common_json out    = common_json::object();
    common_json pieces = common_json::array();
    common_json eog    = common_json::array();
    for (int id = 0; id < n_vocab; id++) {
        pieces.push_back(common_token_to_piece(vocab, id, true));
        if (llama_vocab_is_eog(vocab, id)) {
            eog.push_back(id);
        }
    }
    out["pieces"] = pieces;
    out["eog"]    = eog;
    common_json cases = common_json::array();

    const std::string text((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    const common_json spec = common_json::parse(text);
    for (const auto & one_case : spec.at("cases")) {
        std::map<std::pair<llama_token, std::vector<std::pair<llama_token, float>>>, int> outcomes;
        const int seeds = one_case.value("seeds", 4000);
        for (int seed = 1; seed <= seeds; seed++) {
            common_params_sampling params;
            params.seed    = seed;
            params.top_k   = one_case.value("top_k", 0);
            params.top_p   = one_case.value("top_p", 1.0f);
            params.min_p   = one_case.value("min_p", 0.0f);
            params.temp    = one_case.value("temperature", 1.0f);
            params.grammar = { COMMON_GRAMMAR_TYPE_USER, one_case.at("grammar").get<std::string>() };
            common_sampler * smpl = common_sampler_init(model, params);
            for (const auto & id : one_case.at("accepted")) {
                common_sampler_accept(smpl, id.get<llama_token>(), true);
            }
            std::fill(row, row + n_vocab, one_case.at("rest").get<float>());
            for (const auto & pair : one_case.at("logits")) {
                row[pair.at(0).get<int>()] = pair.at(1).get<float>();
            }
            const llama_token id    = common_sampler_sample(smpl, ctx, -1);
            const auto *      cur_p = common_sampler_get_candidates(smpl, false);
            std::vector<std::pair<llama_token, float>> candidates;
            for (size_t i = 0; i < cur_p->size; i++) {
                if (cur_p->data[i].p > 0.0f) {
                    candidates.push_back({ cur_p->data[i].id, cur_p->data[i].p });
                }
            }
            std::sort(candidates.begin(), candidates.end());
            outcomes[{ id, candidates }]++;
            common_sampler_free(smpl);
        }
        common_json list = common_json::array();
        for (const auto & [outcome, count] : outcomes) {
            common_json candidates = common_json::array();
            for (const auto & [id, p] : outcome.second) {
                common_json pair = common_json::array();
                pair.push_back(id);
                pair.push_back(p);
                candidates.push_back(pair);
            }
            common_json entry   = common_json::object();
            entry["token"]      = outcome.first;
            entry["freq"]       = double(count) / seeds;
            entry["candidates"] = candidates;
            list.push_back(entry);
        }
        common_json entry = common_json::object();
        entry["name"]     = one_case.at("name");
        entry["outcomes"] = list;
        cases.push_back(entry);
    }
    out["cases"] = cases;

    const std::string body = out.dump(1) + "\n";
    size_t            at   = 0;
    while (at < body.size()) {
        const ssize_t n = write(answer, body.data() + at, body.size() - at);
        if (n <= 0) {
            return 1;
        }
        at += n;
    }
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
