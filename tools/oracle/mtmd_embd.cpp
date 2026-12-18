// The image embeddings libmtmd computes for one image, the oracle for
// frink's vision encoders (docs/plans/multimodal.md, ADR 0011).
//
//   mtmd_embd <mmproj.gguf> <text.gguf> <image.ppm>
//
// Prints every float of the image chunk's embeddings on stdout, one
// row of `n_embd` per image token, `%.9g` (round-trips an f32), and
// `tokens <n> nx <nx> ny <ny> n_embd <n>` on stderr.
//
// It goes through the public path llama-server takes for an
// `image_url` part: an RGB bitmap (`mtmd_bitmap_init`), the default
// media marker tokenized with `mtmd_tokenize`, the image chunk encoded
// with `mtmd_encode_chunk`, the rows read with `mtmd_get_output_embd`.
// So preprocessing (smart resize, Pillow bicubic, mean/std) is part of
// the answer, not only the encoder.
//
// The context is `mtmd_context_params_default()` on the CPU, what
// llama-server builds by default: flash attention AUTO, which the
// warmup resolves to ENABLED on the CPU backend (K and V cast to f16
// inside the attention, `build_attn`). Four threads; no op this graph
// runs on the CPU splits a reduction by thread.
//
// The image is a binary PPM (P6, maxval 255) so this needs no decoder:
// decoding PNG/JPEG is a later step of the plan, and stb_image is what
// llama-server would use for it.
//
// The text model is required by `mtmd_tokenize` (the image markers are
// text) and by mtmd's check that the projector's width is the text
// model's `n_embd`. Nothing of it runs here.

#include "ggml-backend.h"
#include "llama.h"
#include "mtmd.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static bool read_ppm(const char * path, uint32_t & nx, uint32_t & ny, std::vector<unsigned char> & rgb) {
    FILE * f = std::fopen(path, "rb");
    if (!f) {
        return false;
    }
    char magic[3] = {};
    unsigned w = 0, h = 0, maxval = 0;
    const bool ok = std::fscanf(f, "%2s %u %u %u", magic, &w, &h, &maxval) == 4 &&
                    std::strcmp(magic, "P6") == 0 && maxval == 255 && w > 0 && h > 0 &&
                    std::fgetc(f) != EOF; // the one whitespace byte after maxval
    if (!ok) {
        std::fclose(f);
        return false;
    }
    rgb.resize((size_t) w * h * 3);
    const size_t got = std::fread(rgb.data(), 1, rgb.size(), f);
    std::fclose(f);
    nx = w;
    ny = h;
    return got == rgb.size();
}

// MTMD_EMBD_TENSOR=<name> (a graph node's name, e.g. `kqv_out-0`): its
// value in the image's encode is printed after the embeddings, on
// stderr, as `tensor <name> <ne0> <ne1> <ne2>` and one float per line.
// MTMD_EMBD_LIST=1 also prints every node's name, op and type as the
// scheduler asks, to find a name to tap. For finding where frink's
// encoder first differs; not read by CI.
struct tensor_tap {
    const char * name = nullptr;
    std::vector<int64_t> ne;
    std::vector<float> data;
};

static bool tap(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * want = (tensor_tap *) user_data;
    if (ask && std::getenv("MTMD_EMBD_LIST")) {
        std::fprintf(stderr, "node %s op %s type %d\n", ggml_get_name(t), ggml_op_desc(t), (int) t->type);
    }
    if (std::strcmp(ggml_get_name(t), want->name) != 0) {
        return !ask;
    }
    if (ask) {
        return true;
    }
    if ((t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16) || !ggml_is_contiguous(t)) {
        std::fprintf(stderr, "tensor %s is not contiguous f32 or f16\n", want->name);
        return true;
    }
    want->ne = { t->ne[0], t->ne[1], t->ne[2] };
    want->data.resize(ggml_nelements(t));
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, want->data.data(), 0, ggml_nbytes(t));
    } else {
        std::vector<ggml_fp16_t> h(ggml_nelements(t));
        ggml_backend_tensor_get(t, h.data(), 0, ggml_nbytes(t));
        for (size_t i = 0; i < h.size(); i++) {
            want->data[i] = ggml_fp16_to_fp32(h[i]);
        }
    }
    return true;
}

static void quiet(enum ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s <mmproj.gguf> <text.gguf> <image.ppm>\n", argv[0]);
        return 2;
    }
    llama_log_set(quiet, nullptr);
    mtmd_log_set(quiet, nullptr);
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.progress_callback = [](float, void *) { return true; };
    llama_model * model = llama_model_load_from_file(argv[2], mp);
    if (!model) {
        std::fprintf(stderr, "cannot load text model %s\n", argv[2]);
        return 1;
    }

    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = false;
    cp.print_timings = false;
    tensor_tap want;
    want.name = std::getenv("MTMD_EMBD_TENSOR");
    if (want.name) {
        cp.cb_eval = tap;
        cp.cb_eval_user_data = &want;
    }
    mtmd_context * ctx = mtmd_init_from_file(argv[1], model, cp);
    if (!ctx) {
        std::fprintf(stderr, "cannot load mmproj %s\n", argv[1]);
        return 1;
    }

    uint32_t nx = 0, ny = 0;
    std::vector<unsigned char> rgb;
    if (!read_ppm(argv[3], nx, ny, rgb)) {
        std::fprintf(stderr, "cannot read %s as a binary P6 PPM with maxval 255\n", argv[3]);
        return 1;
    }
    mtmd_bitmap * bitmap = mtmd_bitmap_init(nx, ny, rgb.data());

    mtmd_input_text text;
    text.text = mtmd_default_marker();
    text.text_len = std::strlen(text.text);
    text.add_special = false;
    text.parse_special = true;
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const mtmd_bitmap * bitmaps[] = { bitmap };
    if (mtmd_tokenize(ctx, chunks, &text, bitmaps, 1) != 0) {
        std::fprintf(stderr, "mtmd_tokenize failed\n");
        return 1;
    }

    const int n_embd = llama_model_n_embd_inp(model);
    int found = 0;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            continue;
        }
        found++;
        if (mtmd_encode_chunk(ctx, chunk) != 0) {
            std::fprintf(stderr, "mtmd_encode_chunk failed\n");
            return 1;
        }
        const size_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
        const mtmd_image_tokens * it = mtmd_input_chunk_get_tokens_image(chunk);
        const mtmd_decoder_pos last = mtmd_image_tokens_get_decoder_pos(it, 0, n_tokens - 1);
        std::fprintf(stderr, "tokens %zu nx %u ny %u n_embd %d\n", n_tokens, last.x + 1, last.y + 1, n_embd);
        const float * embd = mtmd_get_output_embd(ctx);
        for (size_t t = 0; t < n_tokens; t++) {
            for (int j = 0; j < n_embd; j++) {
                std::printf("%s%.9g", j ? " " : "", embd[t * n_embd + j]);
            }
            std::printf("\n");
        }
    }
    if (want.name && !want.ne.empty()) {
        std::fprintf(stderr, "tensor %s %lld %lld %lld\n", want.name, (long long) want.ne[0],
                     (long long) want.ne[1], (long long) want.ne[2]);
        for (float v : want.data) {
            std::fprintf(stderr, "%.9g\n", v);
        }
    }
    if (found != 1) {
        std::fprintf(stderr, "expected one image chunk, got %d\n", found);
        return 1;
    }

    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bitmap);
    mtmd_free(ctx);
    llama_model_free(model);
    return 0;
}
