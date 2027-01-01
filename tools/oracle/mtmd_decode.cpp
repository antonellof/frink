// A greedy decode through one or more images, as libmtmd and libllama
// run it: the oracle for frink's decode with images
// (docs/plans/multimodal.md, steps 4b and 8, ADR 0011).
//
//   mtmd_decode <mmproj.gguf> <text.gguf> <image.ppm>... <prompt>
//
// The prompt holds mtmd's default media marker (`<__media__>`) once per
// image; the images go there in the order given. `mtmd_tokenize` (with
// all the bitmaps) splits the prompt at the markers, tokenizes each
// text part (special tokens parsed), and puts the projector's markers
// around each image (`<|vision_start|>` and `<|vision_end|>` for
// Qwen-VL); `mtmd_helper_eval_chunks` then decodes the text chunks as
// token batches and each image chunk as embedding rows, each in batches
// of `n_batch`, the image rows at their M-RoPE positions from the
// running `n_past`, and advances the position past each image by
// `mtmd_input_chunk_get_n_pos`. Each step after that is a one-token
// batch at the next position, its argmax fed back.
//
// The output is `tools/oracle/goldens.py`'s decode format, with the
// chunk layout in front so a reader can hold its own tokenization and
// positions to the oracle's:
//
//   # comment lines
//   chunk text <id> <id> ...          (one line per chunk, in order)
//   chunk image <nx> <ny> <n_tokens> <n_pos> <t0>
//                                     (t0: the image's first position,
//                                      the n_past it was decoded at)
//   n_past <position of the first generated token>
//   tokens <g0> <g1> ... <g{N-1}>
//   logits <n_vocab floats>           (N lines; line i is the distribution
//                                      g_i is the argmax of)
//
// `REF_DECODE_STEPS=N` (default 32) and `MTMD_N_BATCH=B` (default 16,
// below the large fixture image's 35 rows, so an image is decoded in
// more than one batch) set the decode. `MTMD_N_CTX=C` (default 256, what
// every golden uses) sizes the context: a real model's image needs more.
//
// The text context is the one every text golden here uses
// (scripts/gptoss_reference_logits.cpp): F32 KV and flash attention
// off, `n_ubatch` equal to `n_batch`. To hold a real model to
// llama.cpp's own defaults instead, `MTMD_CTK` and `MTMD_CTV` set the K
// and V types (`f32`, the default here, or `f16`), `MTMD_FLASH_ATTN=1`
// leaves flash attention on AUTO, and `MTMD_THREADS=T` sets the thread
// count, which llama.cpp's answer follows from 512 cells up (ADR 0009,
// split-KV). `REF_NGL=N` offloads the text model, in a libllama built with
// a GPU backend, and `MTMD_FEED="<id> ..."` feeds those tokens instead of
// each step's argmax, so that two builds whose choices part still answer
// for the same sequence, and `MTMD_ROWS=<file>` decodes the raw f32 rows in
// it, image after image, in place of the encoder's, whose last bits differ
// by host: how docs/plans/qwen4exp.md measures Metal. Such a
// build at `REF_NGL=0` is no CPU reference: ggml still runs a product of 32
// rows or more on the GPU. The mtmd context is
// always `mtmd_context_params_default()` on the CPU, as tools/oracle/
// mtmd_embd.cpp builds it, so the image rows are the ones the mtmd
// goldens hold; `MTMD_GPU=1` puts the encoder on the GPU.

#include "ggml-backend.h"
#include "llama-cpp.h"
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"
#include "ppm.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

static void quiet(enum ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

static int env_int(const char * name, int fallback) {
    const char * v = std::getenv(name);
    return v ? std::atoi(v) : fallback;
}

// The cache type `name` holds, f32 when unset.
static bool env_kv_type(const char * name, ggml_type & type) {
    const char * v = std::getenv(name);
    if (!v || std::strcmp(v, "f32") == 0) {
        type = GGML_TYPE_F32;
    } else if (std::strcmp(v, "f16") == 0) {
        type = GGML_TYPE_F16;
    } else {
        std::fprintf(stderr, "%s must be f32 or f16\n", name);
        return false;
    }
    return true;
}

// `mtmd_helper_eval_chunks` with the images' rows read from `path`.
static int eval_with_rows(const char * path, mtmd_context * ctx, llama_context * lctx,
                          const mtmd_input_chunks * chunks, int n_batch, llama_pos * n_past) {
    std::FILE * f = std::fopen(path, "rb");
    if (!f) {
        return -1;
    }
    int res = 0;
    const size_t n = mtmd_input_chunks_size(chunks);
    for (size_t i = 0; i < n && res == 0; i++) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            res = mtmd_helper_eval_chunk_single(ctx, lctx, chunk, *n_past, 0, n_batch, i + 1 == n, n_past);
            continue;
        }
        std::vector<float> rows(mtmd_input_chunk_get_n_tokens(chunk) *
                                llama_model_n_embd_inp(llama_get_model(lctx)));
        res = std::fread(rows.data(), sizeof(float), rows.size(), f) == rows.size()
                  ? mtmd_helper_decode_image_chunk(ctx, lctx, chunk, rows.data(), *n_past, 0, n_batch, n_past,
                                                   nullptr, nullptr)
                  : -1;
    }
    std::fclose(f);
    return res;
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s <mmproj.gguf> <text.gguf> <image.ppm>... <prompt>\n", argv[0]);
        return 2;
    }
    const int n_images = argc - 4;
    const char * prompt = argv[argc - 1];
    const int n_steps = env_int("REF_DECODE_STEPS", 32);
    const int n_batch = env_int("MTMD_N_BATCH", 16);
    const int n_ctx = env_int("MTMD_N_CTX", 256);
    if (n_steps < 1 || n_batch < 1 || n_ctx < 1) {
        std::fprintf(stderr, "REF_DECODE_STEPS, MTMD_N_BATCH and MTMD_N_CTX must be positive\n");
        return 2;
    }
    llama_log_set(quiet, nullptr);
    mtmd_helper_log_set(quiet, nullptr);
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = env_int("REF_NGL", 0);
    mp.progress_callback = [](float, void *) { return true; };
    llama_model * model = llama_model_load_from_file(argv[2], mp);
    if (!model) {
        std::fprintf(stderr, "cannot load text model %s\n", argv[2]);
        return 1;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx;
    cparams.n_batch = n_batch;
    cparams.n_ubatch = n_batch;
    cparams.no_perf = true;
    if (!env_kv_type("MTMD_CTK", cparams.type_k) || !env_kv_type("MTMD_CTV", cparams.type_v)) {
        return 2;
    }
    const bool flash_attn = env_int("MTMD_FLASH_ATTN", 0) != 0;
    cparams.flash_attn_type = flash_attn ? LLAMA_FLASH_ATTN_TYPE_AUTO : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    const int n_threads = env_int("MTMD_THREADS", 0);
    if (n_threads > 0) {
        cparams.n_threads = n_threads;
        cparams.n_threads_batch = n_threads;
    }
    llama_context * lctx = llama_init_from_model(model, cparams);
    if (!lctx) {
        std::fprintf(stderr, "cannot create the text context\n");
        return 1;
    }

    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = std::getenv("MTMD_GPU") != nullptr;
    cp.print_timings = false;
    mtmd_context * ctx = mtmd_init_from_file(argv[1], model, cp);
    if (!ctx) {
        std::fprintf(stderr, "cannot load mmproj %s\n", argv[1]);
        return 1;
    }

    // Still images, as `mtmd_helper_bitmap_init_from_buf` makes them: not
    // `mergeable` (only video frames are), so two adjacent images of one
    // size are two chunks, never one temporal patch
    // (`mtmd_group_mergeable_bitmaps`).
    std::vector<mtmd_bitmap *> bitmaps;
    for (int i = 0; i < n_images; ++i) {
        const char * path = argv[3 + i];
        uint32_t nx = 0, ny = 0;
        std::vector<unsigned char> rgb;
        if (!read_ppm(path, nx, ny, rgb)) {
            std::fprintf(stderr, "cannot read %s as a binary P6 PPM with maxval 255\n", path);
            return 1;
        }
        bitmaps.push_back(mtmd_bitmap_init(nx, ny, rgb.data()));
    }

    mtmd_input_text text;
    text.text = prompt;
    text.text_len = std::strlen(prompt);
    text.add_special = true;
    text.parse_special = true;
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    std::vector<const mtmd_bitmap *> views(bitmaps.begin(), bitmaps.end());
    if (mtmd_tokenize(ctx, chunks, &text, views.data(), views.size()) != 0) {
        std::fprintf(stderr, "mtmd_tokenize failed\n");
        return 1;
    }

    printf("# libmtmd + libllama greedy decode through %d image(s): mtmd_helper_eval_chunks,\n", n_images);
    printf("# then one-token batches. tools/oracle/mtmd_decode.cpp with REF_DECODE_STEPS=%d\n", n_steps);
    const bool f32_kv = cparams.type_k == GGML_TYPE_F32 && cparams.type_v == GGML_TYPE_F32;
    printf("# MTMD_N_BATCH=%d, %s KV, flash attention %s\n", n_batch,
           f32_kv ? "F32" : "MTMD_CTK/MTMD_CTV", flash_attn ? "auto" : "off");
    // What the reader needs to run the same decode: the prompt (no
    // whitespace in it, so one word) and the batch size.
    printf("prompt %s\n", prompt);
    printf("n_batch %d\n", n_batch);
    // Each chunk's first position, counted as `mtmd_helper_eval_chunks`
    // advances `n_past`: a text chunk by its tokens, an image by
    // `mtmd_input_chunk_get_n_pos`.
    llama_pos t0 = 0;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n = 0;
            const llama_token * ids = mtmd_input_chunk_get_tokens_text(chunk, &n);
            printf("chunk text");
            for (size_t j = 0; j < n; j++) {
                printf(" %d", (int) ids[j]);
            }
            printf("\n");
        } else {
            const size_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
            const mtmd_image_tokens * it = mtmd_input_chunk_get_tokens_image(chunk);
            // The grid as the M-RoPE rule lays it out: the last token is
            // at (nx - 1, ny - 1) relative to the image's first position.
            const mtmd_decoder_pos last = mtmd_image_tokens_get_decoder_pos(it, 0, n_tokens - 1);
            const mtmd_decoder_pos first = mtmd_image_tokens_get_decoder_pos(it, t0, 0);
            printf("chunk image %u %u %zu %d %d\n", last.x + 1, last.y + 1, n_tokens,
                   (int) mtmd_input_chunk_get_n_pos(chunk), (int) first.t);
        }
        t0 += mtmd_input_chunk_get_n_pos(chunk);
    }

    llama_pos n_past = 0;
    const char * rows_path = std::getenv("MTMD_ROWS");
    if ((rows_path ? eval_with_rows(rows_path, ctx, lctx, chunks, n_batch, &n_past)
                   : mtmd_helper_eval_chunks(ctx, lctx, chunks, 0, 0, n_batch, true, &n_past)) != 0) {
        std::fprintf(stderr, "decoding the prompt failed\n");
        return 1;
    }
    printf("n_past %d\n", (int) n_past);

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const float * logits = llama_get_logits_ith(lctx, -1);
    std::vector<std::vector<float>> rows;
    std::vector<llama_token> picked;
    std::istringstream feed(std::getenv("MTMD_FEED") ? std::getenv("MTMD_FEED") : "");
    llama_batch_ext_ptr one(llama_batch_ext_init(lctx));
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
        llama_token next = best;
        feed >> next;
        if (feed.fail()) {
            next = best;
        }
        llama_batch_ext_clear(one.get());
        const int32_t idx = llama_batch_ext_add_token(one.get(), 0, next);
        const llama_pos pos = n_past + step;
        if (idx < 0 || !llama_batch_ext_set_pos(one.get(), idx, &pos) ||
            !llama_batch_ext_set_output_logits(one.get(), idx, true) ||
            llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, one.get()) != 0) {
            std::fprintf(stderr, "decode failed at step %d\n", step + 1);
            return 1;
        }
        logits = llama_get_logits_ith(lctx, -1);
    }
    printf("tokens");
    for (llama_token t : picked) {
        printf(" %d", (int) t);
    }
    printf("\n");
    for (const auto & row : rows) {
        printf("logits");
        for (float v : row) {
            printf(" %.9g", v);
        }
        printf("\n");
    }

    mtmd_input_chunks_free(chunks);
    for (mtmd_bitmap * b : bitmaps) {
        mtmd_bitmap_free(b);
    }
    mtmd_free(ctx);
    llama_free(lctx);
    llama_model_free(model);
    return 0;
}
