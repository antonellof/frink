// Reference dumper for `frink parity`: llama.cpp's own answers for a
// GGUF, in two modes.
//
//   logits    llama.cpp's last-position logits for an EXPLICIT token-id
//             sequence, written as raw f32.
//   tokenize  llama.cpp's token ids for a batch of raw texts, written as
//             length-prefixed i32 runs.
//   embed     llama.cpp's POOLED EMBEDDING for one raw text, printed as
//             one f32 per line.
//
// Why the logits mode takes token ids and not text: `frink` and
// llama.cpp were once compared by greedy text, and it proved nothing —
// the two tokenizers had to agree first, and once they did the sequences
// still diverged after ~3 tokens from ordinary numeric drift flipping a
// single argmax. Text is the wrong medium. That mode dumps the logit
// vector at one position, so the comparison is over a distribution
// instead of over one sampled draw, and the tokenizer is removed from
// the experiment entirely by passing the ids in.
//
// Why the tokenize mode exists: removing the tokenizer from the logits
// experiment left it outside the only cross-engine oracle in the repo,
// and a real defect lived there undetected for the life of the project
// (one hardcoded pre-tokenizer regex for every BPE checkpoint, so every
// run of 4+ digits and every run of 2+ whitespace tokenized differently
// from llama.cpp). The tokenizer needs its OWN oracle, on the same file,
// against the same library. That is this mode.
//
// Build (macOS, Homebrew llama.cpp):
//   ./tools/build_llama_logits.sh
//
// or by hand (macOS, Homebrew llama.cpp):
//   P=$(brew --prefix llama.cpp)
//   cc -std=c11 -O2 -I"$P/include" -L"$P/lib" -lllama \
//       -Wl,-rpath,"$P/lib" tools/llama_logits.c -o target/llama_logits
//
// Why the embed mode exists: an encoder has no "first-token logit", so
// the logits mode cannot reach a BGE/E5/nomic checkpoint at all. What it
// has instead is one pooled vector per sequence, and that is what this
// mode dumps — through llama.cpp's own pooling (`llama_get_embeddings_seq`
// with the model's own `pooling_type`), so the comparison covers the
// pooling rule and not only the graph. It takes TEXT rather than ids,
// unlike the logits mode, because a BERT checkpoint's `[CLS]`/`[SEP]`
// wrapping is part of what is being checked; frink's tokenizer is
// already held to this same library by the tokenize mode above, so the
// tokenizer is not an uncontrolled variable here.
//
// Usage:
//   llama_logits <model.gguf> <out.bin> <tok0> <tok1> ...
//       Writes n_vocab f32 to <out.bin> and prints "libllama <path>"
//       followed by "n_vocab <N>". The path is the library that
//       actually answered — see print_reference_identity below for why
//       a verdict without it is only half an experiment.
//
//       With LLAMA_LOGITS_DECODE_STEPS=N (N >= 1) in the environment it
//       is a GREEDY DECODE instead: the prompt as one batch, then the
//       argmax fed back N-1 times, each as its own one-token
//       llama_decode, and <out.bin> holds N rows of n_vocab f32. Row i
//       is the distribution whose argmax (first maximum) is fed at step
//       i+1. `frink parity --decode-steps` reads it: prefill parity
//       alone cannot see a defect that only shows once decode starts.
//       FRINK_CTK sets the K cache type and FRINK_CTV the V cache type,
//       each f16, f32 or q8_0 and f16 when unset, as frink's -ctk and
//       -ctv do (llama.cpp's own -ctk and -ctv): FRINK_CTK=f32
//       FRINK_CTV=f32 runs an f32 K/V cache, FRINK_CTK=q8_0
//       FRINK_CTV=q8_0 a q8_0 one, and a pair may differ.
//       FRINK_ROPE_SCALING, FRINK_ROPE_FREQ_BASE, FRINK_ROPE_FREQ_SCALE,
//       FRINK_YARN_ORIG_CTX, FRINK_YARN_EXT_FACTOR, FRINK_YARN_ATTN_FACTOR,
//       FRINK_YARN_BETA_SLOW and FRINK_YARN_BETA_FAST are llama.cpp's
//       --rope-scaling, --rope-freq-base, --rope-freq-scale,
//       --yarn-orig-ctx and --yarn-* flags, read by `frink parity` too.
//
//       With LLAMA_LOGITS_DUMP_TENSORS=<dir> it also writes the prompt's
//       per-layer intermediates into <dir> (see "tensor dump" below),
//       for `frink parity --dump-tensors`.
//
//   llama_logits --tokenize <model.gguf> <cases.bin> <out.bin>
//       Reads an FXTK case file, writes an FXTK result file, and prints
//       "tokenized <N> cases".
//
//   llama_logits --embed <model.gguf> <text>
//       Prints n_embd_out floats, one per line, un-normalized, and prints
//       the token ids llama.cpp used to stderr.
//
// Exit codes: 0 ok, 1 failed, 2 bad arguments or a malformed case file,
// 3 llama.cpp cannot load this checkpoint (see EXIT_MODEL_UNSUPPORTED).
//
// FXTK wire format (little-endian throughout, written byte by byte so
// the two sides do not have to share a host endianness):
//
//   cases   "FXTK" | u32 n_cases | repeat( u32 n_bytes | n_bytes text )
//   result  "FXTK" | u32 version=2 | u32 flags | u32 n_vocab
//                  | u32 n_cases  | repeat( run(parse_special=false)
//                                           run(parse_special=true) )
//           run    u32 n_tokens | n_tokens i32
//           flags bit0 = add_bos, bit1 = add_eos, as the vocab reports
//           them. The ids themselves are dumped with add_special=false,
//           so the BOS policy is compared as a FLAG rather than being
//           baked into every sequence, where one disagreement would
//           misreport every case as a tokenizer divergence.
//
//           Every case is tokenized TWICE, once per parse_special
//           setting, because the two are different questions and
//           frink has to answer both. Version 1 dumped only the
//           parse_special=true answer, and that hid a real defect:
//           frink parsed special-token markers unconditionally, so a
//           document that MENTIONED `<|im_end|>` in prose was off by
//           one token against llama.cpp's default, and the only
//           reference the oracle had was the one setting on which the
//           two agreed.
//
// CPU only (n_gpu_layers = 0) in the logits mode by default: the frink
// side of the comparison is its CPU path, which is the one
// cross-validated against NumPy. Comparing a GPU reference against a CPU
// candidate would confound two differences. LLAMA_LOGITS_NGL=<n> offloads
// n layers, for the other pairing: frink on Metal against a libllama
// built with Metal (a libllama without a GPU backend ignores it and
// stays on the CPU, so one variable serves a CPU and a Metal dumper in
// the same `frink parity` run). It exists because ggml-cpu quantizes
// a Q8_0 matmul's activations to Q8_0 and ggml-metal does not, and a
// recurrent fixture amplifies that past the WRONG line (#714). The
// tokenize mode loads vocab_only, so it touches no backend at all.

// dladdr is a GNU extension on glibc; harmless elsewhere.
#define _GNU_SOURCE

#include "llama.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__) || defined(__linux__)
#  include <dlfcn.h>
#  define FX_HAVE_DLADDR 1
#endif

#define FXTK_MAGIC "FXTK"
#define FXTK_VERSION 2u

// Exit code for "llama.cpp itself cannot load this checkpoint". Kept
// distinct from the generic failure code because it is not evidence
// about frink: a reference with no answer has no verdict, and a caller
// that cannot tell the two apart has to either ignore real failures or
// report a missing reference as a defect.
#define EXIT_MODEL_UNSUPPORTED 3

// Prints WHICH libllama actually answered, as `libllama <path>`.
//
// A parity verdict is not a property of frink alone: the same
// checkpoint scored DRIFT against one libllama and WRONG against
// another, and the printed report said nothing that distinguished the
// two runs (issue #102). The two builds turned out to differ in the
// K-quant path -- their Q8_0 answers are bit-identical, their Q4_K/Q6_K
// answers are not -- so a report that omits the reference's identity is
// omitting half the experiment.
//
// The path is taken from the LOADED image rather than from the compile
// -time -L flag, because an rpath, a DYLD_LIBRARY_PATH or a Homebrew
// relink can all make those two different, and the one that computed
// the logits is the one that matters.
static void print_reference_identity(void) {
#ifdef FX_HAVE_DLADDR
    Dl_info info;
    // Any exported llama symbol identifies the image; this one exists in
    // every version the dumper can be built against.
    if (dladdr((void *) (uintptr_t) &llama_backend_init, &info) != 0 && info.dli_fname) {
        printf("libllama %s\n", info.dli_fname);
        return;
    }
#endif
    printf("libllama unknown\n");
}

static uint32_t rd_u32(const unsigned char * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

static void wr_u32(FILE * f, uint32_t v) {
    unsigned char b[4] = {
        (unsigned char) ( v        & 0xff),
        (unsigned char) ((v >>  8) & 0xff),
        (unsigned char) ((v >> 16) & 0xff),
        (unsigned char) ((v >> 24) & 0xff),
    };
    fwrite(b, 1, sizeof(b), f);
}

static void wr_i32(FILE * f, int32_t v) {
    wr_u32(f, (uint32_t) v);
}

static unsigned char * read_all(const char * path, size_t * out_len) {
    FILE * f = fopen(path, "rb");
    if (!f) {
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long n = ftell(f);
    if (n < 0) {
        fclose(f);
        return NULL;
    }
    rewind(f);
    // One extra byte so the blob is always safe to treat as a buffer
    // even when the file is empty; the caller reads *out_len only.
    unsigned char * buf = (unsigned char *) malloc((size_t) n + 1);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    if (n > 0 && fread(buf, 1, (size_t) n, f) != (size_t) n) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_len = (size_t) n;
    return buf;
}

// The RoPE context overrides, as `common/arg.cpp:2329-2394` writes them
// into `common_params` and `common_context_params_to_llama` copies them
// into the context (`common/common.cpp:1759-1766`): the value as given,
// sentinels and all, for libllama to resolve. `frink parity` reads the
// same variables (`frink_models::rope_overrides::ENV_VARS`), so the two
// engines run one context. An unset or empty variable leaves the
// default; one that does not parse is refused.
static bool env_float(const char * name, float * out) {
    const char * v = getenv(name);
    if (!v || !*v) {
        return true;
    }
    char * end = NULL;
    const float f = strtof(v, &end);
    if (end == v || *end != '\0') {
        fprintf(stderr, "%s=%s is not a number\n", name, v);
        return false;
    }
    *out = f;
    return true;
}

static bool apply_rope_overrides(struct llama_context_params * cp) {
    const char * kind = getenv("FRINK_ROPE_SCALING");
    if (kind && *kind) {
        if (strcmp(kind, "none") == 0) {
            cp->rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_NONE;
        } else if (strcmp(kind, "linear") == 0) {
            cp->rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_LINEAR;
        } else if (strcmp(kind, "yarn") == 0) {
            cp->rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_YARN;
        } else {
            fprintf(stderr, "FRINK_ROPE_SCALING=%s: llama.cpp takes none, linear or yarn\n", kind);
            return false;
        }
    }
    const char * orig = getenv("FRINK_YARN_ORIG_CTX");
    if (orig && *orig) {
        char * end = NULL;
        const long n = strtol(orig, &end, 10);
        if (end == orig || *end != '\0') {
            fprintf(stderr, "FRINK_YARN_ORIG_CTX=%s is not an integer\n", orig);
            return false;
        }
        cp->yarn_orig_ctx = (uint32_t) n;
    }
    return env_float("FRINK_ROPE_FREQ_BASE", &cp->rope_freq_base)
        && env_float("FRINK_ROPE_FREQ_SCALE", &cp->rope_freq_scale)
        && env_float("FRINK_YARN_EXT_FACTOR", &cp->yarn_ext_factor)
        && env_float("FRINK_YARN_ATTN_FACTOR", &cp->yarn_attn_factor)
        && env_float("FRINK_YARN_BETA_SLOW", &cp->yarn_beta_slow)
        && env_float("FRINK_YARN_BETA_FAST", &cp->yarn_beta_fast);
}

static struct llama_model * load_model(const char * path, bool vocab_only) {
    struct llama_model_params mparams = llama_model_default_params();
    const char * ngl = getenv("LLAMA_LOGITS_NGL");
    mparams.n_gpu_layers = (ngl && !vocab_only) ? atoi(ngl) : 0;
    mparams.vocab_only   = vocab_only;
    // LLAMA_LOGITS_REPACK=0 keeps the CPU's weights as the file has them.
    // At the pin `repack.cpp`'s forward_mul_mat_id has room for one row
    // per token and expert, and GroveMoE's chunk bank may send two.
    const char * repack = getenv("LLAMA_LOGITS_REPACK");
    if (repack && strcmp(repack, "0") == 0) {
        mparams.use_extra_bufts = false;
    }

    struct llama_model * model = llama_model_load_from_file(path, mparams);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", path);
    }
    return model;
}

// ---------------------------------------------------------------- tokenize

static int cmd_tokenize(const char * model_path, const char * in_path, const char * out_path) {
    size_t blob_len = 0;
    unsigned char * blob = read_all(in_path, &blob_len);
    if (!blob) {
        fprintf(stderr, "cannot read case file %s\n", in_path);
        return 1;
    }
    if (blob_len < 8 || memcmp(blob, FXTK_MAGIC, 4) != 0) {
        fprintf(stderr, "%s is not an FXTK case file\n", in_path);
        free(blob);
        return 2;
    }

    const uint32_t n_cases = rd_u32(blob + 4);

    // Two passes: validate every length prefix before loading a model,
    // so a truncated case file fails in milliseconds and says so,
    // instead of failing after a multi-second load with a torn read.
    size_t * offsets = (size_t *) malloc(sizeof(size_t) * (size_t) (n_cases ? n_cases : 1));
    size_t * lengths = (size_t *) malloc(sizeof(size_t) * (size_t) (n_cases ? n_cases : 1));
    if (!offsets || !lengths) {
        fprintf(stderr, "out of memory for %u cases\n", n_cases);
        free(offsets);
        free(lengths);
        free(blob);
        return 1;
    }
    size_t at = 8;
    for (uint32_t i = 0; i < n_cases; i++) {
        if (at + 4 > blob_len) {
            fprintf(stderr, "case file truncated in the length of case %u\n", i);
            free(offsets);
            free(lengths);
            free(blob);
            return 2;
        }
        const uint32_t len = rd_u32(blob + at);
        at += 4;
        if (at + len > blob_len) {
            fprintf(stderr, "case file truncated in the body of case %u\n", i);
            free(offsets);
            free(lengths);
            free(blob);
            return 2;
        }
        offsets[i] = at;
        lengths[i] = len;
        at += len;
    }

    struct llama_model * model = load_model(model_path, true);
    if (!model) {
        free(offsets);
        free(lengths);
        free(blob);
        return EXIT_MODEL_UNSUPPORTED;
    }
    const struct llama_vocab * vocab = llama_model_get_vocab(model);

    FILE * f = fopen(out_path, "wb");
    if (!f) {
        fprintf(stderr, "cannot open %s for writing\n", out_path);
        llama_model_free(model);
        free(offsets);
        free(lengths);
        free(blob);
        return 1;
    }

    uint32_t flags = 0;
    if (llama_vocab_get_add_bos(vocab)) flags |= 1u;
    if (llama_vocab_get_add_eos(vocab)) flags |= 2u;

    fwrite(FXTK_MAGIC, 1, 4, f);
    wr_u32(f, FXTK_VERSION);
    wr_u32(f, flags);
    wr_u32(f, (uint32_t) llama_vocab_n_tokens(vocab));
    wr_u32(f, n_cases);

    int rc = 0;
    for (uint32_t i = 0; i < n_cases && rc == 0; i++) {
        const char * text = (const char *) (blob + offsets[i]);
        const int32_t text_len = (int32_t) lengths[i];

        // One token per byte is the hard ceiling for any byte-fallback
        // vocabulary, so this never needs a retry; +4 covers the
        // specials llama.cpp may still emit for an empty case.
        int32_t cap = text_len + 4;
        llama_token * toks = (llama_token *) malloc(sizeof(llama_token) * (size_t) cap);
        if (!toks) {
            fprintf(stderr, "out of memory tokenizing case %u\n", i);
            rc = 1;
            break;
        }
        // add_special = false: BOS/EOS policy travels in `flags`.
        // parse_special: both, false first. See the format note above.
        for (int parse_special = 0; parse_special <= 1 && rc == 0; parse_special++) {
            const int32_t n = llama_tokenize(vocab, text, text_len, toks, cap, false, parse_special != 0);
            if (n < 0) {
                fprintf(stderr, "case %u needs %d tokens, buffer held %d\n", i, -n, cap);
                rc = 1;
                break;
            }
            wr_u32(f, (uint32_t) n);
            for (int32_t t = 0; t < n; t++) {
                wr_i32(f, (int32_t) toks[t]);
            }
        }
        free(toks);
    }

    fclose(f);
    llama_model_free(model);
    free(offsets);
    free(lengths);
    free(blob);

    if (rc == 0) {
        printf("tokenized %u cases\n", n_cases);
    }
    return rc;
}

// ------------------------------------------------------------ tensor dump

// LLAMA_LOGITS_DUMP_TENSORS=<dir>: the prompt's intermediates, through
// llama.cpp's own eval callback (`cb_eval`), so a first-token KL that
// moved can be traced to the layer and the op that moved it. Read by
// `frink parity --dump-tensors`, which writes frink's side under the
// same names.
//
// Every f32 node whose name is `<base>-<layer>` (or `result_norm`) with
// <base> in DUMP_NAMES is written as raw host-order f32 to
// <dir>/<name>.f32, and one line `<name>\t<ne0>\t<rows>` is appended to
// <dir>/manifest.tsv. A view that keeps the name of the tensor it views
// is skipped, since it holds the same bytes. A name the graph gives twice
// (`Qcur` before and after RoPE, `ffn_out` before and after the
// residual) is written `<name>#2` the second time.
//
// Only the prompt's `llama_decode` dumps; the decode steps do not, so a
// file holds one forward pass. The callback splits the graph at each
// dumped node; it does not change what any node computes, and
// `frink parity --dump-tensors` checks that by comparing the logits
// against a run without it.

#define DUMP_MAX_SEEN 4096

static const char * const DUMP_NAMES[] = {
    "attn_norm", "Qcur", "Kcur", "Vcur", "kqv_out", "attn_out", "ffn_inp",
    "attn_post_norm", "ffn_norm", "ffn_moe_out", "ffn_out", "l_out",
};

struct dump_ctx {
    const char * dir;
    int active;
    FILE * manifest;
    int n_seen;
    char seen[DUMP_MAX_SEEN][GGML_MAX_NAME];
    int count[DUMP_MAX_SEEN];
};

static bool dump_name_wanted(const char * name) {
    if (strcmp(name, "result_norm") == 0) {
        return true;
    }
    // `<base>-<digits>` exactly: ggml names a view `<name> (view)`.
    const char * dash = strrchr(name, '-');
    if (!dash || dash[1] == '\0') {
        return false;
    }
    for (const char * c = dash + 1; *c; c++) {
        if (*c < '0' || *c > '9') {
            return false;
        }
    }
    const size_t base = (size_t) (dash - name);
    for (size_t i = 0; i < sizeof(DUMP_NAMES) / sizeof(DUMP_NAMES[0]); i++) {
        if (strlen(DUMP_NAMES[i]) == base && strncmp(name, DUMP_NAMES[i], base) == 0) {
            return true;
        }
    }
    return false;
}

// Contiguous f32 in host memory: the CPU backend's only layout for the
// nodes above, checked rather than assumed. A view counts only when it
// RENAMES what it views: `kqv_out` is the name of a reshape of the
// flash-attention output, while the reshape of `Qcur` repeats the name
// of the matmul it views.
static bool dump_tensor_plain(const struct ggml_tensor * t) {
    if (t->type != GGML_TYPE_F32 || t->data == NULL) {
        return false;
    }
    if (t->view_src != NULL && (t->view_offs != 0 || strcmp(t->view_src->name, t->name) == 0)) {
        return false;
    }
    size_t stride = sizeof(float);
    for (int d = 0; d < GGML_MAX_DIMS; d++) {
        if (t->nb[d] != stride) {
            return false;
        }
        stride *= (size_t) t->ne[d];
    }
    return true;
}

static bool dump_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    struct dump_ctx * d = (struct dump_ctx *) user_data;
    if (ask) {
        return d->active && dump_name_wanted(t->name) && dump_tensor_plain(t);
    }
    // Returning false here would CANCEL the graph compute, so every path
    // below returns true; a tensor that cannot be written is reported.
    int slot = -1;
    for (int i = 0; i < d->n_seen; i++) {
        if (strcmp(d->seen[i], t->name) == 0) {
            slot = i;
            break;
        }
    }
    if (slot < 0) {
        if (d->n_seen == DUMP_MAX_SEEN) {
            fprintf(stderr, "tensor dump: more than %d names, %s not written\n", DUMP_MAX_SEEN, t->name);
            return true;
        }
        slot = d->n_seen++;
        snprintf(d->seen[slot], GGML_MAX_NAME, "%s", t->name);
        d->count[slot] = 0;
    }
    const int occurrence = ++d->count[slot];
    char name[GGML_MAX_NAME + 8];
    if (occurrence == 1) {
        snprintf(name, sizeof(name), "%s", t->name);
    } else {
        snprintf(name, sizeof(name), "%s#%d", t->name, occurrence);
    }
    char path[4096];
    snprintf(path, sizeof(path), "%s/%s.f32", d->dir, name);
    FILE * f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "tensor dump: cannot open %s\n", path);
        return true;
    }
    const size_t n = (size_t) (t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3]);
    fwrite(t->data, sizeof(float), n, f);
    fclose(f);
    fprintf(d->manifest, "%s\t%lld\t%lld\n", name, (long long) t->ne[0],
            (long long) (n / (size_t) t->ne[0]));
    return true;
}

// ------------------------------------------------------------------ logits

static int cmd_logits(const char * model_path, const char * out_path, int n_tokens, char ** tok_argv) {
    llama_token * tokens = (llama_token *) malloc(sizeof(llama_token) * (size_t) n_tokens);
    if (!tokens) {
        fprintf(stderr, "out of memory for %d tokens\n", n_tokens);
        return 1;
    }
    for (int i = 0; i < n_tokens; i++) {
        tokens[i] = (llama_token) atoi(tok_argv[i]);
    }

    struct llama_model * model = load_model(model_path, false);
    if (!model) {
        free(tokens);
        return EXIT_MODEL_UNSUPPORTED;
    }

    struct llama_context_params cparams = llama_context_default_params();
    // Context and batch must both cover the whole prompt: this decodes it
    // in ONE call, because splitting it would change the batch shape and
    // therefore which kernels llama.cpp picks — the thing under test.
    const char * steps_env = getenv("LLAMA_LOGITS_DECODE_STEPS");
    const int n_steps = steps_env ? atoi(steps_env) : 1;
    if (n_steps < 1) {
        fprintf(stderr, "LLAMA_LOGITS_DECODE_STEPS=%s is not a positive count\n", steps_env);
        free(tokens);
        llama_model_free(model);
        return 1;
    }
    cparams.n_ctx    = (uint32_t) (n_tokens + n_steps) + 8;
    cparams.n_batch  = (uint32_t) n_tokens;
    cparams.n_ubatch = (uint32_t) n_tokens;
    // LLAMA_LOGITS_FLASH_ATTN=0 keeps llama.cpp off its flash-attention
    // path. The default stays AUTO, which is what every published parity
    // number was measured under; the switch exists because llama.cpp
    // itself aborts under AUTO on a real PLM-1.8B file
    // (`ggml_set_rows: GGML_ASSERT(a->ne[0] == b->ne[0])` from
    // `build_attn` when the K head is 192 wide and the V head 128 --
    // measured 2026-09-12 against 1269cb1), and runs the same file with
    // it disabled, as `scripts/gptoss_reference_logits.cpp` always does.
    const char * fa = getenv("LLAMA_LOGITS_FLASH_ATTN");
    if (fa && strcmp(fa, "0") == 0) {
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }
    // LLAMA_LOGITS_THREADS=<n>: llama.cpp's own answer follows its thread
    // count where a decode step attends over 512 cells or more (ADR 0009,
    // split-KV). With 1 that kernel never runs, and what is left between
    // the engines is not the host's core count.
    const char * threads = getenv("LLAMA_LOGITS_THREADS");
    if (threads) {
        const int n_threads = atoi(threads);
        if (n_threads < 1) {
            fprintf(stderr, "LLAMA_LOGITS_THREADS=%s is not a positive count\n", threads);
            free(tokens);
            llama_model_free(model);
            return 1;
        }
        cparams.n_threads       = n_threads;
        cparams.n_threads_batch = n_threads;
    }

    // FRINK_CTK (K) and FRINK_CTV (V) are read by BOTH engines, so the
    // same two variables decide the K and V element types on each side of
    // the comparison and the two cannot disagree about them. Each is
    // llama.cpp's -ctk / -ctv: one half only, f16 when unset (llama.cpp's
    // default and frink's). f32/f32 is what `tools/oracle` runs: on the
    // synthetic fixtures an f16 cache alone moves llama.cpp's own decode
    // by KL 2.9e-2 (measured, `phimoe_tiny` step 3, against itself with an
    // f32 cache).
    //
    // q8_0 is frink's CPU q8_0 store (#535). With a q8_0 V llama.cpp turns
    // flash attention on (a quantized V requires it), and with either
    // half q8_0 its attention rotation for that half, unless
    // LLAMA_ATTN_ROT_DISABLE is set, which frink reads too.
    const char * kv_vars[2] = { "FRINK_CTK", "FRINK_CTV" };
    enum ggml_type * kv_types[2] = { &cparams.type_k, &cparams.type_v };
    for (int half = 0; half < 2; half++) {
        const char * ty = getenv(kv_vars[half]);
        if (!ty || strcmp(ty, "f16") == 0) {
            *kv_types[half] = GGML_TYPE_F16;
        } else if (strcmp(ty, "f32") == 0) {
            *kv_types[half] = GGML_TYPE_F32;
        } else if (strcmp(ty, "q8_0") == 0) {
            *kv_types[half] = GGML_TYPE_Q8_0;
        } else {
            fprintf(stderr, "%s=%s: the reference dumper takes f16, f32 or q8_0\n",
                    kv_vars[half], ty);
            llama_model_free(model);
            free(tokens);
            return 1;
        }
    }

    if (!apply_rope_overrides(&cparams)) {
        llama_model_free(model);
        free(tokens);
        return 1;
    }

    // Static, not stack (the seen-name table is ~0.3 MB) and not heap:
    // the callback stays registered for the decode steps, where
    // `active == 0` makes it ask for nothing, so it must outlive `ctx`.
    static struct dump_ctx dump_state;
    struct dump_ctx * dump = NULL;
    const char * dump_dir = getenv("LLAMA_LOGITS_DUMP_TENSORS");
    if (dump_dir && *dump_dir) {
        dump = &dump_state;
        char manifest[4096];
        snprintf(manifest, sizeof(manifest), "%s/manifest.tsv", dump_dir);
        if (!(dump->manifest = fopen(manifest, "w"))) {
            fprintf(stderr, "LLAMA_LOGITS_DUMP_TENSORS: cannot write %s\n", manifest);
            llama_model_free(model);
            free(tokens);
            return 1;
        }
        dump->dir = dump_dir;
        cparams.cb_eval = dump_cb;
        cparams.cb_eval_user_data = dump;
    }

    struct llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "failed to create context\n");
        if (dump) {
            fclose(dump->manifest);
        }
        llama_model_free(model);
        free(tokens);
        return 1;
    }

    char arch[64] = {0};
    llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
    const bool every_row = strcmp(arch, "cogvlm") == 0;

    struct llama_batch batch = llama_batch_init((int32_t) n_tokens, 0, 1);
    for (size_t i = 0; i < (size_t) n_tokens; i++) {
        batch.token[i]     = tokens[i];
        batch.pos[i]       = (llama_pos) i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        // Only the last position's logits are wanted; asking for all of
        // them would allocate n_tokens*n_vocab floats for nothing. But
        // `cogvlm.cpp` picks no output rows (it has no `inp_out_ids`), and
        // llama.cpp copies its answer from the first row on: asked for the
        // last row alone it returns the first one's (ADR 0009, #1254).
        batch.logits[i]    = every_row || (i + 1 == (size_t) n_tokens);
    }
    batch.n_tokens = (int32_t) n_tokens;

    if (dump) {
        dump->active = 1;
    }
    // An encoder-decoder reads the prompt with its encoder, and its decoder
    // starts from a token of its own (tools/completion/completion.cpp:527).
    // By name: `llama_model_has_encoder` is also true of the EAGLE-3 and
    // DFlash draft heads, whose encoder reads features and not a prompt.
    int prompt_rc = 0;
    if (strcmp(arch, "t5") == 0) {
        prompt_rc = llama_encode(ctx, batch);
        llama_token start = llama_model_decoder_start_token(model);
        if (start == LLAMA_TOKEN_NULL) {
            start = llama_vocab_bos(llama_model_get_vocab(model));
        }
        batch.token[0]  = start;
        batch.logits[0] = 1;
        batch.n_tokens  = 1;
    }
    if (prompt_rc == 0) {
        prompt_rc = llama_decode(ctx, batch);
    }
    if (dump) {
        dump->active = 0;
        fclose(dump->manifest);
    }
    if (prompt_rc != 0) {
        fprintf(stderr, "llama_decode failed\n");
        llama_batch_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        free(tokens);
        return 1;
    }

    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    const float * logits = llama_get_logits_ith(ctx, batch.n_tokens - 1);
    if (!logits) {
        fprintf(stderr, "llama_get_logits_ith returned NULL\n");
        llama_batch_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        free(tokens);
        return 1;
    }

    FILE * f = fopen(out_path, "wb");
    if (!f) {
        fprintf(stderr, "cannot open %s for writing\n", out_path);
        llama_batch_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        free(tokens);
        return 1;
    }
    fwrite(logits, sizeof(float), (size_t) n_vocab, f);
    for (int step = 1; step < n_steps; step++) {
        llama_token next = 0;
        for (int32_t v = 1; v < n_vocab; v++) {
            if (logits[v] > logits[next]) {
                next = v;
            }
        }
        struct llama_batch one = llama_batch_get_one(&next, 1);
        if (llama_decode(ctx, one) != 0) {
            fprintf(stderr, "llama_decode failed at decode step %d\n", step);
            fclose(f);
            llama_batch_free(batch);
            llama_free(ctx);
            llama_model_free(model);
            free(tokens);
            return 1;
        }
        logits = llama_get_logits_ith(ctx, -1);
        if (!logits) {
            fprintf(stderr, "llama_get_logits_ith returned NULL at decode step %d\n", step);
            fclose(f);
            llama_batch_free(batch);
            llama_free(ctx);
            llama_model_free(model);
            free(tokens);
            return 1;
        }
        fwrite(logits, sizeof(float), (size_t) n_vocab, f);
    }
    fclose(f);

    print_reference_identity();
    printf("n_vocab %d\n", n_vocab);
    if (every_row) {
        printf("asked for every row\n");
    }

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    free(tokens);
    return 0;
}

// ------------------------------------------------------------------- embed

// Pooled embedding for one text, through llama.cpp's own tokenizer
// (add_special = true, so a WPM vocab gets its [CLS]/[SEP]) and its own
// pooling type (whatever the GGUF's `{arch}.pooling_type` said).
static int cmd_embed(const char * model_path, const char * text) {
    struct llama_model * model = load_model(model_path, false);
    if (!model) {
        return EXIT_MODEL_UNSUPPORTED;
    }

    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    const int text_len = (int) strlen(text);
    int cap = text_len + 8;
    llama_token * toks = (llama_token *) malloc(sizeof(llama_token) * (size_t) cap);
    if (!toks) {
        fprintf(stderr, "out of memory\n");
        llama_model_free(model);
        return 1;
    }
    int32_t n_tokens = llama_tokenize(vocab, text, text_len, toks, cap, true, true);
    if (n_tokens < 0) {
        cap = -n_tokens;
        llama_token * grown = (llama_token *) realloc(toks, sizeof(llama_token) * (size_t) cap);
        if (!grown) {
            fprintf(stderr, "out of memory\n");
            free(toks);
            llama_model_free(model);
            return 1;
        }
        toks = grown;
        n_tokens = llama_tokenize(vocab, text, text_len, toks, cap, true, true);
    }
    if (n_tokens <= 0) {
        fprintf(stderr, "tokenization produced %d tokens\n", (int) n_tokens);
        free(toks);
        llama_model_free(model);
        return 1;
    }

    struct llama_context_params cparams = llama_context_default_params();
    cparams.embeddings = true;
    // LLAMA_LOGITS_FLASH_ATTN=1 asks for flash attention where AUTO turns it
    // off, as it does at a head width ggml-metal has no kernel for: the op
    // then runs on the CPU (tools/oracle/host_ops.patch).
    const char * fa = getenv("LLAMA_LOGITS_FLASH_ATTN");
    if (fa && strcmp(fa, "1") == 0) {
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    // A non-causal model cannot be split across micro-batches: every
    // token attends to every other one, so n_ubatch must cover the whole
    // sequence. Same reason the logits mode decodes in one call.
    cparams.n_ctx    = (uint32_t) n_tokens + 8;
    cparams.n_batch  = (uint32_t) n_tokens + 8;
    cparams.n_ubatch = (uint32_t) n_tokens + 8;

    struct llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "failed to create context\n");
        free(toks);
        llama_model_free(model);
        return 1;
    }

    struct llama_batch batch = llama_batch_init(n_tokens, 0, 1);
    for (int32_t i = 0; i < n_tokens; i++) {
        batch.token[i]     = toks[i];
        batch.pos[i]       = (llama_pos) i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        // Pooled output is produced only for positions flagged for
        // output; the upstream embedding example flags every one.
        batch.logits[i]    = 1;
    }
    batch.n_tokens = n_tokens;

    int rc = 0;
    if (llama_decode(ctx, batch) < 0) {
        fprintf(stderr, "llama_decode failed\n");
        rc = 1;
    } else {
        const enum llama_pooling_type pooling = llama_pooling_type(ctx);
        const float * embd = (pooling == LLAMA_POOLING_TYPE_NONE)
            ? llama_get_embeddings_ith(ctx, 0)
            : llama_get_embeddings_seq(ctx, 0);
        if (!embd) {
            fprintf(stderr, "no embeddings returned (pooling_type %d)\n", (int) pooling);
            rc = 1;
        } else {
            // The answer's width, which a projection after the last norm
            // makes another than the model's, and a rank head another yet.
            const int32_t n_embd = pooling == LLAMA_POOLING_TYPE_RANK
                ? (int32_t) llama_model_n_cls_out(model)
                : llama_model_n_embd_out(model);
            fprintf(stderr, "pooling_type %d, n_tokens %d, ids:", (int) pooling, (int) n_tokens);
            for (int32_t i = 0; i < n_tokens; i++) {
                fprintf(stderr, " %d", (int) toks[i]);
            }
            fprintf(stderr, "\n");
            for (int32_t i = 0; i < n_embd; i++) {
                printf("%.9g\n", (double) embd[i]);
            }
        }
    }

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    free(toks);
    return rc;
}

int main(int argc, char ** argv) {
    if (argc >= 2 && strcmp(argv[1], "--tokenize") == 0) {
        if (argc != 5) {
            fprintf(stderr, "usage: %s --tokenize <model.gguf> <cases.bin> <out.bin>\n", argv[0]);
            return 2;
        }
        llama_backend_init();
        const int rc = cmd_tokenize(argv[2], argv[3], argv[4]);
        llama_backend_free();
        return rc;
    }

    if (argc >= 2 && strcmp(argv[1], "--embed") == 0) {
        if (argc != 4) {
            fprintf(stderr, "usage: %s --embed <model.gguf> <text>\n", argv[0]);
            return 2;
        }
        llama_backend_init();
        const int rc = cmd_embed(argv[2], argv[3]);
        llama_backend_free();
        return rc;
    }

    if (argc < 4) {
        fprintf(stderr, "usage: %s <model.gguf> <out.bin> <tok0> [tok1 ...]\n", argv[0]);
        fprintf(stderr, "       %s --tokenize <model.gguf> <cases.bin> <out.bin>\n", argv[0]);
        fprintf(stderr, "       %s --embed <model.gguf> <text>\n", argv[0]);
        return 2;
    }

    llama_backend_init();
    const int rc = cmd_logits(argv[1], argv[2], argc - 3, argv + 3);
    llama_backend_free();
    return rc;
}
