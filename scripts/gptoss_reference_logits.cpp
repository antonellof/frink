// Dumps llama.cpp's own logits for an explicit token-id sequence.
//
// This is the *reference* half of frink's gpt-oss coverage test: the
// golden values checked into `crates/frink-models/tests/` are produced
// by this program running against a real llama.cpp build, not by
// re-reading a spec or by frink checking itself.
//
// Build (out-of-source llama.cpp build in $LL):
//   clang++ -std=c++17 -O2 scripts/gptoss_reference_logits.cpp \
//     -I$LLAMA_SRC/include -I$LLAMA_SRC/ggml/include \
//     -L$LL/bin -lllama -Wl,-rpath,$LL/bin -o /tmp/gptoss_ref
//
// Run:
//   /tmp/gptoss_ref model.gguf 3 7 11 19 23 5
//   /tmp/gptoss_ref --lora adapter.gguf:0.5 model.gguf 3 7 11 19 23 5
//
// `--lora FNAME[:SCALE]` (repeatable, before the model path) loads a
// LoRA adapter GGUF through `llama_adapter_lora_init` and applies it at
// SCALE (default 1.0) through `llama_set_adapters_lora`, which is what
// `llama-cli --lora-scaled` does. It is the reference half of frink's
// LoRA coverage test.
//
// `REF_N_CTX=N` in the environment sizes the context and the batch at
// N instead of 128, for a prompt that has to cross a boundary the
// model only reaches far out (Llama 4's 8192-position chunk,
// `tests/llama4_graphs.rs`). The whole prompt is still one batch.
//
// Prints one float per line, full precision, for the LAST position.
//
// `REF_LAST_ONLY=1` asks for the last position's logits alone, as
// `llama-completion` does, where the default asks for every position's.
// DeepSeek-V4.1 runs its last layers only for the tokens an asked-for
// position can see, so there the two differ.
//
// `REF_BATCHES=a,b,...` decodes the prompt in batches of those sizes
// (they must add up to it) instead of one, and `REF_N_UBATCH=N` sizes
// the ubatch apart from the batch.
//
// `REF_NGL=N` offloads, in a libllama built with a GPU backend (every
// golden but the `metal` ones of `tools/oracle/goldens.tsv` is the CPU's),
// `REF_KV_F16=1` keeps the K/V in f16, llama.cpp's own default, and
// `REF_FLASH_ATTN=auto` leaves flash attention to libllama, as its own
// default does: on Metal it is off for a file with a head width ggml-metal
// has no kernel for. `REF_FLASH_ATTN=1` forces it, and such an attention then
// runs on the CPU.
//
// `REF_DECODE_STEPS=N` switches to a GREEDY DECODE dump instead: the
// prompt is still one batch, then the argmax is fed back N-1 times, each
// as its OWN one-token `llama_decode`, so llama.cpp's single-token decode
// graph is what answers every step after the first. The output is the
// golden format `crates/frink-models/tests/decode_step_graphs.rs` reads,
// verbatim:
//
//   # comment lines
//   prompt <tok0> <tok1> ...
//   tokens <g0> <g1> ... <g{N-1}>
//   logits <n_vocab floats>        (N lines; line i is the distribution
//                                   g_i is the argmax of)
//
// Why every step and not only the tokens: two engines can agree on an
// argmax while one of them is wrong by a margin the argmax hides, and
// on a 48-entry synthetic vocabulary the margin is all there is.

#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    std::vector<std::string> lora_paths;
    std::vector<float>       lora_scales;
    int argi = 1;
    while (argi + 1 < argc && strcmp(argv[argi], "--lora") == 0) {
        std::string spec = argv[argi + 1];
        float scale = 1.0f;
        size_t colon = spec.rfind(':');
        if (colon != std::string::npos) {
            scale = (float) atof(spec.c_str() + colon + 1);
            spec.resize(colon);
        }
        lora_paths.push_back(spec);
        lora_scales.push_back(scale);
        argi += 2;
    }

    if (argc - argi < 2) {
        fprintf(stderr, "usage: %s [--lora adapter.gguf[:scale]]... model.gguf tok0 [tok1 ...]\n", argv[0]);
        return 2;
    }

    const char * model_path = argv[argi];
    std::vector<llama_token> toks;
    for (int i = argi + 1; i < argc; ++i) {
        toks.push_back((llama_token) atoi(argv[i]));
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    const char * ngl_env = getenv("REF_NGL");
    mparams.n_gpu_layers = ngl_env ? atoi(ngl_env) : 0;

    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        fprintf(stderr, "failed to load model\n");
        return 1;
    }

    std::vector<llama_adapter_lora *> adapters;
    for (const auto & path : lora_paths) {
        llama_adapter_lora * a = llama_adapter_lora_init(model, path.c_str());
        if (!a) {
            fprintf(stderr, "failed to load lora adapter %s\n", path.c_str());
            return 1;
        }
        adapters.push_back(a);
    }

    llama_context_params cparams = llama_context_default_params();
    const char * n_ctx_env = getenv("REF_N_CTX");
    const uint32_t n_ctx = n_ctx_env ? (uint32_t) atoi(n_ctx_env) : 128;
    cparams.n_ctx     = n_ctx;
    cparams.n_batch   = n_ctx;
    const char * n_ubatch_env = getenv("REF_N_UBATCH");
    cparams.n_ubatch  = n_ubatch_env ? (uint32_t) atoi(n_ubatch_env) : n_ctx;
    cparams.no_perf   = true;
    // F32 KV. llama.cpp defaults to an F16 cache, which alone puts a
    // ~1e-4 floor under any comparison and would hide a real error of
    // that size in the graph under test.
    const ggml_type kv_type = getenv("REF_KV_F16") ? GGML_TYPE_F16 : GGML_TYPE_F32;
    cparams.type_k    = kv_type;
    cparams.type_v    = kv_type;
    // ggml's CPU flash-attention kernel accumulates V in F16
    // (`VKQ16`), which is a second ~1e-4 floor. frink's CPU attention
    // is plain F32, so compare against the F32 reference path.
    // (`REF_FLASH_ATTN` turns it on.)
    const char * flash = getenv("REF_FLASH_ATTN");
    cparams.flash_attn_type = !flash                       ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                              : strcmp(flash, "auto") == 0 ? LLAMA_FLASH_ATTN_TYPE_AUTO
                                                           : LLAMA_FLASH_ATTN_TYPE_ENABLED;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "failed to create context\n");
        return 1;
    }

    if (!adapters.empty()) {
        if (llama_set_adapters_lora(ctx, adapters.data(), adapters.size(), lora_scales.data()) != 0) {
            fprintf(stderr, "failed to set lora adapters\n");
            return 1;
        }
    }

    const bool last_only = getenv("REF_LAST_ONLY") != nullptr;
    const char * batches_env = getenv("REF_BATCHES");
    std::vector<size_t> sizes;
    size_t covered = 0;
    for (const char * p = batches_env; p && *p;) {
        char * end = nullptr;
        const long v = strtol(p, &end, 10);
        if (end == p || v < 1 || (*end != ',' && *end != '\0')) {
            fprintf(stderr, "REF_BATCHES=%s is not a list of batch sizes\n", batches_env);
            return 2;
        }
        sizes.push_back((size_t) v);
        covered += (size_t) v;
        p = *end ? end + 1 : end;
    }
    if (!batches_env) {
        sizes.push_back(covered = toks.size());
    }
    if (covered != toks.size()) {
        fprintf(stderr, "REF_BATCHES=%s covers %zu of %zu tokens\n", batches_env, covered, toks.size());
        return 2;
    }

    // An encoder-decoder reads the prompt with its encoder, and its decoder
    // starts from a token of its own (tools/completion/completion.cpp:527).
    // By name: `llama_model_has_encoder` is also true of the EAGLE-3 and
    // DFlash draft heads, whose encoder reads features and not a prompt.
    char arch[64] = {0};
    llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
    const std::vector<llama_token> prompt = toks;
    if (strcmp(arch, "t5") == 0) {
        if (llama_encode(ctx, llama_batch_get_one(toks.data(), (int32_t) toks.size())) != 0) {
            fprintf(stderr, "llama_encode failed\n");
            return 1;
        }
        llama_token start = llama_model_decoder_start_token(model);
        if (start == LLAMA_TOKEN_NULL) {
            start = llama_vocab_bos(llama_model_get_vocab(model));
        }
        toks  = { start };
        sizes = { 1 };
    }

    llama_batch batch = llama_batch_init((int32_t) toks.size(), 0, 1);
    size_t first = 0;
    for (size_t size : sizes) {
        batch.n_tokens = (int32_t) size;
        for (size_t i = 0; i < size; ++i) {
            batch.token[i]     = toks[first + i];
            batch.pos[i]       = (llama_pos) (first + i);
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = !last_only || first + i + 1 == toks.size();
        }
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "llama_decode failed\n");
            return 1;
        }
        first += size;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    const float * logits = llama_get_logits_ith(ctx, batch.n_tokens - 1);
    const char * steps_env = getenv("REF_DECODE_STEPS");
    if (steps_env) {
        const int n_steps = atoi(steps_env);
        if (n_steps < 1 || toks.size() + (size_t) n_steps > n_ctx) {
            fprintf(stderr, "REF_DECODE_STEPS=%s does not fit n_ctx %u\n", steps_env, n_ctx);
            return 2;
        }
        std::vector<std::vector<float>> rows;
        std::vector<llama_token>        picked;
        llama_batch one = llama_batch_init(1, 0, 1);
        for (int step = 0; step < n_steps; ++step) {
            rows.emplace_back(logits, logits + n_vocab);
            llama_token best = 0;
            for (int i = 1; i < n_vocab; ++i) {
                if (logits[i] > logits[best]) {
                    best = (llama_token) i;
                }
            }
            picked.push_back(best);
            if (step + 1 == n_steps) {
                break;
            }
            one.n_tokens     = 1;
            one.token[0]     = best;
            one.pos[0]       = (llama_pos) (toks.size() + (size_t) step);
            one.n_seq_id[0]  = 1;
            one.seq_id[0][0] = 0;
            one.logits[0]    = 1;
            if (llama_decode(ctx, one) != 0) {
                fprintf(stderr, "llama_decode failed at decode step %d\n", step + 1);
                return 1;
            }
            logits = llama_get_logits_ith(ctx, 0);
        }
        llama_batch_free(one);
        printf("# llama.cpp greedy decode: the prompt as one batch, then one-token batches\n");
        printf("# scripts/gptoss_reference_logits.cpp with REF_DECODE_STEPS=%d\n", n_steps);
        printf("prompt");
        for (llama_token t : prompt) printf(" %d", (int) t);
        printf("\ntokens");
        for (llama_token t : picked) printf(" %d", (int) t);
        printf("\n");
        for (const auto & row : rows) {
            printf("logits");
            for (float v : row) printf(" %.9g", v);
            printf("\n");
        }
    } else {
        for (int i = 0; i < n_vocab; ++i) {
            printf("%.9g\n", logits[i]);
        }
    }

    llama_batch_free(batch);
    llama_free(ctx);
    for (auto * a : adapters) {
        llama_adapter_lora_free(a);
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
