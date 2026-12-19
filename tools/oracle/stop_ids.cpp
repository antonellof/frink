// Which tokens end a generation, as libllama decides it: for each
// vocab-only GGUF named on the command line, one line with the ids
// `llama_vocab_is_eog` is true of, in order.
//
//   stop_ids <vocab.gguf>...
//
// tools/oracle/stop_ids.py writes the files and the golden.
#include "llama.h"

#include <cstdio>

int main(int argc, char ** argv) {
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            fputs(text, stderr);
        }
    }, nullptr);
    llama_backend_init();
    llama_model_params params = llama_model_default_params();
    params.vocab_only = true;
    for (int i = 1; i < argc; i++) {
        llama_model * model = llama_model_load_from_file(argv[i], params);
        if (model == nullptr) {
            fprintf(stderr, "cannot load %s\n", argv[i]);
            return 1;
        }
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const char * sep = "";
        for (llama_token id = 0; id < llama_vocab_n_tokens(vocab); id++) {
            if (llama_vocab_is_eog(vocab, id)) {
                printf("%s%d", sep, id);
                sep = " ";
            }
        }
        printf("\n");
        llama_model_free(model);
    }
    return 0;
}
