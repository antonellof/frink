// llama.cpp's masked-diffusion loop, `diffusion_generate` of
// examples/diffusion/diffusion.cpp at the pin, compiled into this file as it
// is: only what it decodes with is exchanged, so that a case can take its
// logits from a table in place of a model.
//
//   diffusion_ref random
//       the standard library's draws, which no standard fixes, and the
//       transfer counts of the timestep schedule
//   diffusion_ref table
//       whole runs over the table of `table_logit`, one line a run
//   diffusion_ref logits <model.gguf> <id...>
//       one pass over the ids: every row's logits, one line a row, or with
//       DIFFUSION_ROWS=n in the environment every n-th row's
//   diffusion_ref run <model.gguf> <key=value,...[;...]> <id...>
//       runs over a model, each as a line of `table`
//
// Read by crates/frink-models/src/diffusion/tests.rs.
#include "common.h"
#include "llama.h"
#include "log.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace table {
constexpr int32_t VOCAB = 61;
constexpr llama_token MASK = 60;
bool on = false;
uint32_t seed = 0;
std::vector<float> logits;

// Multiples of 2^-17 in [-4, 4), so that every host has the same. Each goes
// by the whole sequence, or a wrong token of one step could leave the next
// ones as they are.
float logit(uint32_t sum, uint32_t own, uint32_t pos, uint32_t id) {
    uint32_t h = 2166136261u;
    for (uint32_t x : {seed, sum, own, pos, id}) {
        h = (h ^ x) * 16777619u;
    }
    h ^= h >> 15;
    h *= 0x2c1b3c6du;
    h ^= h >> 12;
    return (float) (h >> 12) / 131072.0f - 4.0f;
}

void decode(const std::vector<llama_token> & ids) {
    uint32_t sum = 0;
    for (llama_token id : ids) {
        sum = sum * 31u + (uint32_t) id;
    }
    logits.resize(ids.size() * VOCAB);
    for (size_t pos = 0; pos < ids.size(); pos++) {
        for (int32_t id = 0; id < VOCAB; id++) {
            logits[pos * VOCAB + id] = logit(sum, ids[pos], pos, id);
        }
    }
}
}  // namespace table

struct either_batch {
    std::vector<llama_token> ids;
    std::optional<common_batch> real;

    explicit either_batch(llama_context * ctx) {
        if (!table::on) {
            real.emplace(ctx);
        }
    }
    void clear() {
        ids.clear();
        if (real) {
            real->clear();
        }
    }
    void add(llama_token id, llama_pos pos, llama_seq_id seq, bool output) {
        ids.push_back(id);
        if (real) {
            real->add(id, pos, seq, output);
        }
    }
    either_batch * get() { return this; }
};

static int32_t either_process(llama_context * ctx, llama_process_type type, either_batch * batch) {
    if (batch->real) {
        return llama_process(ctx, type, batch->real->get());
    }
    table::decode(batch->ids);
    return 0;
}
static float * either_logits(llama_context * ctx) {
    return table::on ? table::logits.data() : llama_get_logits(ctx);
}
static const llama_model * either_model(const llama_context * ctx) {
    return table::on ? nullptr : llama_get_model(ctx);
}
static const llama_vocab * either_vocab(const llama_model * model) {
    return table::on ? nullptr : llama_model_get_vocab(model);
}
static int32_t either_n_tokens(const llama_vocab * vocab) {
    return table::on ? table::VOCAB : llama_vocab_n_tokens(vocab);
}
static void either_causal(llama_context * ctx, bool causal) {
    if (!table::on) {
        llama_set_causal_attn(ctx, causal);
    }
}

#define common_batch          either_batch
#define llama_process         either_process
#define llama_get_logits      either_logits
#define llama_get_model       either_model
#define llama_model_get_vocab either_vocab
#define llama_vocab_n_tokens  either_n_tokens
#define llama_set_causal_attn either_causal
#include "diffusion.cpp"
#undef common_batch
#undef llama_process
#undef llama_get_logits
#undef llama_get_model
#undef llama_model_get_vocab
#undef llama_vocab_n_tokens
#undef llama_set_causal_attn

static FILE * answer = nullptr;

struct fnv {
    uint64_t h = 0xcbf29ce484222325ull;
    void add(uint32_t x) {
        for (int i = 0; i < 4; i++) {
            h = (h ^ ((x >> (8 * i)) & 255u)) * 0x100000001b3ull;
        }
    }
};

// Every state that a step starts from, and how many there were.
struct seen {
    fnv hash;
    int32_t steps = 0;
};

static bool on_step(int32_t step, int32_t, const llama_token * tokens, int32_t n, void * data) {
    auto & s = *static_cast<seen *>(data);
    s.hash.add(step);
    for (int32_t i = 0; i < n; i++) {
        s.hash.add(tokens[i]);
    }
    s.steps++;
    return true;
}

// `<settings> | <ids> | <steps> <hash of their states> | <tokens>`. A context
// that is not null is the model's.
static bool run(llama_context * ctx, const diffusion_params & given, const std::vector<llama_token> & ids) {
    diffusion_params p = given;
    seen s;
    p.step_callback           = on_step;
    p.step_callback_user_data = &s;
    std::vector<llama_token> out(p.max_length);
    int32_t n = 0;
    // It is compared with null and handed on, never read.
    auto * any = ctx ? ctx : reinterpret_cast<llama_context *>(&s);
    diffusion_generate(any, ids.data(), out.data(), ids.size(), p, n);
    fprintf(answer, "steps=%d,algorithm=%d,temp=%g,top_k=%d,top_p=%g,seed=%u,gumbel=%d,shift=%d,mask=%d,length=%d,",
            p.steps, (int) p.algorithm, p.temperature, p.top_k, p.top_p, (uint32_t) p.seed, (int) p.add_gumbel_noise,
            (int) p.shift_logits, p.mask_token_id, p.max_length);
    if (p.schedule == DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED) {
        fprintf(answer, "block=%d |", p.block_length);
    } else {
        fprintf(answer, "eps=%g |", p.eps);
    }
    for (llama_token id : ids) {
        fprintf(answer, " %d", id);
    }
    fprintf(answer, " | %d %016" PRIx64 " |", s.steps, s.hash.h);
    for (llama_token id : out) {
        fprintf(answer, " %d", id);
    }
    fprintf(answer, "\n");
    return n == p.max_length;
}

// The first draw of this seed is so near 2^32 that it rounds to 1.0f: libc++
// returns that, and libstdc++ the float below.
constexpr uint32_t ROUNDS_UP = 14784396;

static int table_runs() {
    table::on = true;
    struct schedule {
        int32_t steps, length, block;
        float eps;
    };
    struct chain {
        float temp, top_p;
        int32_t top_k;
        bool gumbel;
    };
    // More steps than masks; a last step that has most of them left; blocks
    // the prompt pushes past the end; one block whose steps do not divide it.
    const schedule schedules[] = { { 8, 24, 0, 1e-3f }, { 30, 24, 0, 0.1f }, { 16, 32, 8, 0 }, { 5, 32, 32, 0 } };
    // Greedy; the command's defaults; no filter; no temperature, which still
    // draws; few candidates; and the noise, which takes draws of its own.
    const chain chains[] = {
        { 0.8f, 0.95f, 1, false }, { 0.8f, 0.95f, 40, false }, { 1.0f, 1.0f, 0, false }, { 0.0f, 1.0f, 0, false },
        { 0.7f, 1.0f, 3, false },  { 0.8f, 0.95f, 40, true },  { 1.3f, 0.5f, 0, true },
    };
    // The noise goes on the first row alone, which only the first two can show.
    const std::vector<llama_token> prompts[] = { { 3, 7, 11, 19, 23 }, { 5 }, { table::MASK, 8, table::MASK } };
    for (const auto & sc : schedules) {
        for (int alg = 0; alg < 5; alg++) {
            for (const auto & ch : chains) {
                for (bool shift : { false, true }) {
                    table::seed++;
                    diffusion_params p;
                    p.steps            = sc.steps;
                    p.max_length       = sc.length;
                    p.block_length     = sc.block;
                    p.eps              = sc.eps;
                    p.schedule         = sc.block ? DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED :
                                                    DIFFUSION_TRANSFER_SCHEDULE_TIMESTEP_BASED;
                    p.algorithm        = (diffusion_algorithm) alg;
                    p.temperature      = ch.temp;
                    p.top_k            = ch.top_k;
                    p.top_p            = ch.top_p;
                    p.add_gumbel_noise = ch.gumbel;
                    p.shift_logits     = shift;
                    p.seed             = 1000003 * table::seed;
                    p.mask_token_id    = table::MASK;
                    fprintf(answer, "%u ", table::seed);
                    if (!run(nullptr, p, prompts[table::seed % 3])) {
                        return 1;
                    }
                }
            }
        }
    }
    // One step that takes every mask whose draw is below 1.
    diffusion_params p;
    p.steps         = 1;
    p.max_length    = 8;
    p.eps           = 1e-3f;
    p.algorithm     = DIFFUSION_ALGORITHM_ORIGIN;
    p.top_k         = 1;
    p.top_p         = 1.0f;
    p.seed          = ROUNDS_UP;
    p.mask_token_id = table::MASK;
    fprintf(answer, "%u ", ++table::seed);
    return run(nullptr, p, { 3, 7 }) ? 0 : 1;
}

static int random_draws() {
    for (uint32_t seed : { 0u, 1u, 42u, 4294967295u, ROUNDS_UP }) {
        std::mt19937 raw(seed), one(seed), two(seed);
        std::uniform_real_distribution<float> f(0.0f, 1.0f);
        std::uniform_real_distribution<double> d(0.0, 1.0);
        fprintf(answer, "seed %u", seed);
        for (int i = 0; i < 4; i++) {
            float x = f(one);
            double y = d(two);
            uint32_t xb;
            uint64_t yb;
            memcpy(&xb, &x, 4);
            memcpy(&yb, &y, 8);
            fprintf(answer, " %" PRIu32 " %08" PRIx32 " %016" PRIx64, (uint32_t) raw(), xb, yb);
        }
        // Past the generator's state twice, and every draw in the hash.
        fnv h;
        for (int i = 0; i < 1500; i++) {
            float x = f(one);
            double y = d(two);
            uint32_t xb, yb[2];
            memcpy(&xb, &x, 4);
            memcpy(yb, &y, 8);
            h.add(xb);
            h.add(yb[0]);
            h.add(yb[1]);
        }
        fprintf(answer, " %016" PRIx64 "\n", h.h);
    }
    for (float eps : { 1e-3f, 1e-2f, 0.1f, 0.5f }) {
        for (int32_t steps : { 1, 2, 3, 8, 20, 64, 128, 256 }) {
            fnv h;
            for (int32_t step = 0; step < steps; step++) {
                for (int32_t left = 1; left <= 512; left++) {
                    h.add(calculate_transfer_count(step, steps, left, DIFFUSION_TRANSFER_SCHEDULE_TIMESTEP_BASED, eps));
                }
            }
            fprintf(answer, "transfer %g %d %016" PRIx64 "\n", eps, steps, h.h);
        }
    }
    return 0;
}

static bool set(diffusion_params & p, const std::string & k, const std::string & v) {
    if      (k == "steps")     { p.steps            = std::stoi(v); }
    else if (k == "length")    { p.max_length       = std::stoi(v); }
    else if (k == "algorithm") { p.algorithm        = (diffusion_algorithm) std::stoi(v); }
    else if (k == "temp")      { p.temperature      = std::stof(v); }
    else if (k == "top_k")     { p.top_k            = std::stoi(v); }
    else if (k == "top_p")     { p.top_p            = std::stof(v); }
    else if (k == "seed")      { p.seed             = (int32_t) std::stoul(v); }
    else if (k == "gumbel")    { p.add_gumbel_noise = v == "1"; }
    else if (k == "eps")       { p.eps              = std::stof(v); }
    else if (k == "block") {
        p.block_length = std::stoi(v);
        p.schedule     = DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED;
    } else {
        return false;
    }
    return true;
}

static std::vector<llama_token> ids_of(char ** from, char ** to) {
    std::vector<llama_token> ids;
    for (; from < to; from++) {
        ids.push_back(atoi(*from));
    }
    return ids;
}

int main(int argc, char ** argv) {
    answer = fdopen(dup(STDOUT_FILENO), "w");
    dup2(STDERR_FILENO, STDOUT_FILENO);
    const std::string mode = argc > 1 ? argv[1] : "";
    int ret = 2;
    if (mode == "random") {
        ret = random_draws();
    } else if (mode == "table") {
        ret = table_runs();
    } else if ((mode == "logits" && argc > 3) || (mode == "run" && argc > 4)) {
        llama_backend_init();
        auto mp         = llama_model_default_params();
        mp.n_gpu_layers = 0;
        llama_model * model = llama_model_load_from_file(argv[2], mp);
        if (!model || !llama_model_is_diffusion(model)) {
            fprintf(stderr, "not a model of this loop\n");
            return 1;
        }
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const auto ids = ids_of(argv + (mode == "run" ? 4 : 3), argv + argc);
        diffusion_params p;
        p.mask_token_id = llama_vocab_mask(vocab);
        p.top_k         = 1;
        p.top_p         = 1.0f;
        p.max_length    = ids.size();
        // As diffusion-cli.cpp: on unless the file says otherwise.
        char shift[8];
        const bool told = llama_model_meta_val_str(model, "diffusion.shift_logits", shift, sizeof(shift)) >= 0;
        p.shift_logits  = !told || strcmp(shift, "true") == 0;
        std::vector<diffusion_params> runs;
        for (const auto & settings : string_split<std::string>(mode == "run" ? argv[3] : "", ';')) {
            diffusion_params r = p;
            for (const auto & part : string_split<std::string>(settings, ',')) {
                const auto at = part.find('=');
                if (at != std::string::npos && !set(r, part.substr(0, at), part.substr(at + 1))) {
                    fprintf(stderr, "unknown setting %s\n", part.c_str());
                    return 2;
                }
            }
            runs.push_back(r);
            p.max_length = std::max(p.max_length, r.max_length);
        }
        auto cp            = llama_context_default_params();
        cp.n_ctx           = p.max_length;
        cp.n_batch         = p.max_length;
        cp.n_ubatch        = p.max_length;
        cp.n_threads       = 1;
        cp.n_threads_batch = 1;
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) {
            return 1;
        }
        if (mode == "run") {
            ret = 0;
            for (const auto & r : runs) {
                ret |= run(ctx, r, ids) ? 0 : 1;
            }
        } else {
            common_batch batch(ctx);
            for (size_t i = 0; i < ids.size(); i++) {
                batch.add(ids[i], i, 0, true);
            }
            llama_set_causal_attn(ctx, false);
            ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);
            const char * every = getenv("DIFFUSION_ROWS");
            for (size_t i = 0; ret == 0 && i < ids.size(); i += every ? atoi(every) : 1) {
                const float * row = llama_get_logits_ith(ctx, i);
                for (int32_t id = 0; id < n_vocab; id++) {
                    fprintf(answer, id ? " %.9g" : "%.9g", row[id]);
                }
                fprintf(answer, "\n");
            }
        }
        llama_free(ctx);
        llama_model_free(model);
    } else {
        fprintf(stderr, "usage: diffusion_ref random | table | logits <model> <id...> | run <model> <settings> <id...>\n");
    }
    fclose(answer);
    return ret;
}
