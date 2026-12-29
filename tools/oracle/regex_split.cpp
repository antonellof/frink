// The oracle's pre-tokenizer split: libllama's own
// `llama_vocab_regex_split` (src/llama-vocab-regex.cpp at the pin) over
// the list `llama_vocab_get_bpe_pre` returns for one pre type.
//
//   regex_split <LLAMA_VOCAB_PRE_TYPE_* value> < corpus.hex > splits.hex
//
// Each stdin line is one text, hex-encoded UTF-8; each stdout line is that
// text's pieces, hex-encoded and separated by spaces. `byte_encode` is
// false so the pieces are the text's own bytes, not the GPT-2 byte map of
// them.
#include "llama-vocab.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

static std::string unhex(const std::string & h) {
    std::string out;
    for (size_t i = 0; i + 1 < h.size(); i += 2) {
        out.push_back((char) std::stoi(h.substr(i, 2), nullptr, 16));
    }
    return out;
}

static std::string hex(const std::string & s) {
    static const char * d = "0123456789abcdef";
    std::string out;
    for (unsigned char c : s) {
        out.push_back(d[c >> 4]);
        out.push_back(d[c & 15]);
    }
    return out;
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <pre type> < corpus.hex\n", argv[0]);
        return 2;
    }
    const auto pre = llama_vocab_get_bpe_pre((llama_vocab_pre_type) std::atoi(argv[1]));
    for (std::string line; std::getline(std::cin, line);) {
        std::string out;
        for (const auto & p : llama_vocab_regex_split(unhex(line), pre.regexes, false)) {
            if (!out.empty()) {
                out.push_back(' ');
            }
            out += hex(p);
        }
        std::cout << out << '\n';
    }
    return 0;
}
