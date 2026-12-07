// llama.cpp's own tokenizer over files, for bench/g_prompts.py llamacheck.
//
//   g_tokenize MODEL.gguf FILE...
//
// Loads the vocabulary only (llama_model_params.vocab_only: no tensor is read,
// no weight reaches a device), tokenizes each file's bytes as the server
// tokenizes a chat prompt (add_special and parse_special true), and prints one
// line per file: path, a tab, the token count, a tab, the ids separated by
// spaces. g_prompts.py runs it with CUDA_VISIBLE_DEVICES="" so the CUDA
// backend sees no device at all.
#include "llama.h"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static void quiet(enum ggml_log_level, const char *, void *) {}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL.gguf FILE...\n", argv[0]);
        return 2;
    }
    llama_log_set(quiet, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (model == nullptr) {
        fprintf(stderr, "cannot load the vocabulary from %s\n", argv[1]);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    for (int a = 2; a < argc; a++) {
        std::ifstream f(argv[a], std::ios::binary);
        if (!f) {
            fprintf(stderr, "cannot read %s\n", argv[a]);
            return 1;
        }
        std::stringstream ss;
        ss << f.rdbuf();
        const std::string text = ss.str();
        std::vector<llama_token> ids(text.size() + 16);
        int n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), ids.data(),
                               (int32_t) ids.size(), true, true);
        if (n < 0) {
            fprintf(stderr, "tokenize failed for %s: %d\n", argv[a], n);
            return 1;
        }
        printf("%s\t%d\t", argv[a], n);
        for (int i = 0; i < n; i++) {
            printf(i ? " %d" : "%d", ids[i]);
        }
        printf("\n");
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
