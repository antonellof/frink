// A logit bias beside the penalties, through the sampler chain
// common_sampler_init builds (common/sampling.cpp) at the pin, so the order
// of the two is llama.cpp's and not this program's.
//
//   bias_penalties <model.gguf> < cases.json > golden.json
//
// A case is the first tokens' logits, the bias entries in --logit-bias's
// spelling, the tokens accepted so far and the penalties. Its answer is the
// score each token is left with, and the greedy choice. The model only lends
// the vocabulary the chain is built for.
//
// Scores are strings, "%.9g", which names one float. The arithmetic is a
// few scalar sums whose products are exact, so it does not depend on the ISA.
//
// Read by crates/frink-models/src/sampling/penalties.rs.
#include "common.h"
#include "json.h"
#include "llama.h"
#include "sampling.h"

#include <cstdio>
#include <iostream>
#include <iterator>
#include <string>
#include <unistd.h>
#include <vector>

// Runs the chain over the case's logits. Ending in a temperature of 0 it
// draws greedily; without one it leaves every score as the penalties did.
static std::vector<float> run(const llama_model * model, const common_json & one_case, bool greedy, llama_token & chosen) {
    common_params_sampling params;
    params.samplers = { COMMON_SAMPLER_TYPE_PENALTIES };
    params.temp     = 1.0f;
    if (greedy) {
        params.samplers.push_back(COMMON_SAMPLER_TYPE_TEMPERATURE);
        params.temp = 0.0f;
    }
    params.penalty_last_n  = 64;
    params.penalty_repeat  = one_case.value("repeat", 1.0f);
    params.penalty_present = one_case.value("presence", 0.0f);
    params.penalty_freq    = one_case.value("frequency", 0.0f);
    for (const auto & entry : one_case.at("bias")) {
        const std::string text = entry.get<std::string>();
        const size_t      at   = text.find_first_of("+-");
        const float       sign = text[at] == '-' ? -1.0f : 1.0f;
        params.logit_bias.push_back({ std::stoi(text.substr(0, at)), sign * std::stof(text.substr(at + 1)) });
    }
    common_sampler * smpl = common_sampler_init(model, params);
    for (const auto & id : one_case.at("accepted")) {
        common_sampler_accept(smpl, id.get<llama_token>(), false);
    }
    std::vector<llama_token_data> data;
    for (const auto & logit : one_case.at("logits")) {
        data.push_back({ (llama_token) data.size(), std::stof(logit.get<std::string>()), 0.0f });
    }
    llama_token_data_array cur_p = { data.data(), data.size(), -1, false };
    llama_sampler_apply(common_sampler_get(smpl), &cur_p);
    chosen = cur_p.data[cur_p.selected].id;
    std::vector<float> scores(data.size());
    for (size_t i = 0; i < cur_p.size; i++) {
        scores[cur_p.data[i].id] = cur_p.data[i].logit;
    }
    common_sampler_free(smpl);
    return scores;
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: bias_penalties <model.gguf> < cases.json\n");
        return 2;
    }
    const int answer = dup(STDOUT_FILENO);
    dup2(STDERR_FILENO, STDOUT_FILENO);

    llama_backend_init();
    auto mparams        = llama_model_default_params();
    mparams.vocab_only  = true;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (!model) {
        return 1;
    }
    const std::string text((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    common_json cases = common_json::array();
    const common_json spec = common_json::parse(text);
    for (const auto & one_case : spec.at("cases")) {
        llama_token chosen;
        common_json scores = common_json::array();
        for (const float score : run(model, one_case, false, chosen)) {
            char buf[32];
            snprintf(buf, sizeof(buf), "%.9g", score);
            scores.push_back(std::string(buf));
        }
        run(model, one_case, true, chosen);
        common_json entry = common_json::object();
        entry["name"]     = one_case.at("name");
        entry["scores"]   = scores;
        entry["greedy"]   = chosen;
        cases.push_back(entry);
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
