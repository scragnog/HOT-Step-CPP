#pragma once
#include "../bpe.h"
#include "gguf.h"
#include <algorithm>

// Flash's GGUF carries the Qwen vocabulary, merges and token types.
struct FlashTokenizer {
    BPETokenizer bpe;
    std::unordered_map<std::string, int> special;
    size_t max_special = 0;
};

static bool flash_tokenizer_load(FlashTokenizer * tok, const char * path) {
    if (!load_bpe_from_gguf(&tok->bpe, path)) return false;
    gguf_init_params params = { true, nullptr };
    gguf_context * ctx = gguf_init_from_file(path, params);
    if (!ctx) return false;
    const char * family = flash_gguf_family(ctx);
    if (!family || strcmp(family, "Flash LM")) { gguf_free(ctx); return false; }
    int64_t tokens = gguf_find_key(ctx, "tokenizer.ggml.tokens");
    int64_t types = gguf_find_key(ctx, "tokenizer.ggml.token_type");
    if (tokens < 0 || types < 0 || gguf_get_kv_type(ctx, types) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(ctx, types) != GGUF_TYPE_INT32 ||
        gguf_get_arr_n(ctx, tokens) != gguf_get_arr_n(ctx, types)) {
        gguf_free(ctx);
        return false;
    }
    const int32_t * values = static_cast<const int32_t *>(gguf_get_arr_data(ctx, types));
    for (size_t i = 0; i < gguf_get_arr_n(ctx, tokens); ++i) {
        if (values[i] != 3 && values[i] != 4) continue;
        std::string token = gguf_get_arr_str(ctx, tokens, i);
        if (!token.empty()) {
            tok->max_special = std::max(tok->max_special, token.size());
            tok->special.emplace(token, (int) i);
        }
    }
    gguf_free(ctx);
    return true;
}

static std::vector<int> flash_tokenizer_encode(const FlashTokenizer * tok, const std::string & text) {
    std::vector<int> ids;
    size_t start = 0, pos = 0;
    while (pos < text.size()) {
        size_t length = std::min(tok->max_special, text.size() - pos);
        auto found = tok->special.end();
        while (length > 0) {
            found = tok->special.find(text.substr(pos, length));
            if (found != tok->special.end()) break;
            --length;
        }
        if (!length) { ++pos; continue; }
        for (const auto & chunk : gpt2_pre_tokenize(text.substr(start, pos - start)))
            encode_chunk(&tok->bpe, chunk, ids);
        ids.push_back(found->second);
        pos += length;
        start = pos;
    }
    for (const auto & chunk : gpt2_pre_tokenize(text.substr(start)))
        encode_chunk(&tok->bpe, chunk, ids);
    return ids;
}
