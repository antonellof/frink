// What the n-gram drafters of --spec-type propose, through the interface
// llama-server drafts with (common/speculative.h) at the pin.
//
//   ngram_drafts < cases.json > golden.json
//
// A case names the types, their sizes, and one or more turns. A turn is a
// prompt and the answer the model is going to give: the drafter is asked
// after each token the draw commits, its draft is held to the answer as
// llama-server holds it to its sampler, and it is told how many agreed.
// The turns of a case follow each other in slots of their own, so what they
// share is what the slots of a server share. No model is needed.
//
// Read by crates/frink-models/src/ngram_draft/tests.rs.
#include "common.h"
#include "json.h"
#include "speculative.h"

#include <algorithm>
#include <cstdio>
#include <iostream>
#include <iterator>
#include <string>
#include <unistd.h>
#include <vector>

static llama_tokens tokens_of(const common_json & list) {
    llama_tokens out;
    for (const auto & id : list) {
        out.push_back(id.get<llama_token>());
    }
    return out;
}

static void sizes(const common_json & one_case, const char * name, common_params_speculative_ngram_map & map) {
    if (!one_case.contains(name)) {
        return;
    }
    const common_json & s = one_case.at(name);
    map.size_n   = s.value("n", (int) map.size_n);
    map.size_m   = s.value("m", (int) map.size_m);
    map.min_hits = s.value("min_hits", (int) map.min_hits);
}

static common_json run(const common_json & one_case) {
    common_params_speculative params;
    std::vector<std::string>  names;
    for (const auto & name : one_case.at("types")) {
        names.push_back(name.get<std::string>());
    }
    params.types = common_speculative_types_from_names(names);
    sizes(one_case, "simple", params.ngram_simple);
    sizes(one_case, "map_k", params.ngram_map_k);
    sizes(one_case, "map_k4v", params.ngram_map_k4v);
    if (one_case.contains("mod")) {
        const common_json & s   = one_case.at("mod");
        params.ngram_mod.n_match = s.value("n_match", (int) params.ngram_mod.n_match);
        params.ngram_mod.n_min   = s.value("n_min", (int) params.ngram_mod.n_min);
        params.ngram_mod.n_max   = s.value("n_max", (int) params.ngram_mod.n_max);
    }

    const auto & turns = one_case.at("turns");
    common_speculative_ptr spec(common_speculative_init(params, turns.size()));

    common_json out = common_json::array();
    for (size_t t = 0; t < turns.size(); t++) {
        llama_tokens       history = tokens_of(turns.at(t).at("prompt"));
        const llama_tokens answer  = tokens_of(turns.at(t).at("answer"));
        const llama_seq_id seq     = (llama_seq_id) t;
        common_json        drafts  = common_json::array();

        common_speculative_begin(spec.get(), seq, history);
        for (size_t at = 0; at < answer.size();) {
            llama_tokens draft;
            // the draw after the draft commits one token more
            const int n_max = (int) (answer.size() - at) - 1;
            if (n_max > 0) {
                auto & dp   = common_speculative_get_draft_params(spec.get(), seq);
                dp          = {};
                dp.drafting = true;
                dp.n_max    = n_max;
                dp.pos0     = (llama_pos) history.size();
                dp.id_last  = answer[at];
                dp.prompt   = &history;
                dp.result   = &draft;
                common_speculative_draft(spec.get());
            }
            size_t agreed = 0;
            while (agreed < draft.size() && draft[agreed] == answer[at + 1 + agreed]) {
                agreed++;
            }
            if (!draft.empty()) {
                common_speculative_accept(spec.get(), seq, (uint16_t) agreed);
            }
            common_json tokens = common_json::array();
            for (const llama_token id : draft) {
                tokens.push_back(id);
            }
            drafts.push_back(tokens);
            history.insert(history.end(), answer.begin() + at, answer.begin() + at + 1 + agreed);
            at += 1 + agreed;
        }
        out.push_back(drafts);
    }
    return out;
}

int main() {
    const int answer = dup(STDOUT_FILENO);
    dup2(STDERR_FILENO, STDOUT_FILENO);

    const std::string text((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    const common_json spec  = common_json::parse(text);
    common_json       cases = common_json::array();
    for (const auto & one_case : spec.at("cases")) {
        common_json entry = common_json::object();
        entry["name"]     = one_case.at("name");
        entry["drafts"]   = run(one_case);
        cases.push_back(entry);
    }
    common_json out = common_json::object();
    out["cases"]    = cases;

    const std::string body = out.dump() + "\n";
    size_t            at   = 0;
    while (at < body.size()) {
        const ssize_t n = write(answer, body.data() + at, body.size() - at);
        if (n <= 0) {
            return 1;
        }
        at += n;
    }
    return 0;
}
