#pragma once
#include <gguf.h>
#include <cstring>

// Qwen3.5 is shared with other models. Flash's 32,768 music tokens make
// the vocabulary distinctive even in the unlooped lm-24 intermediate.
static const char * flash_gguf_family(const gguf_context * ctx) {
    int64_t arch_key = gguf_find_key(ctx, "general.architecture");
    if (arch_key < 0 || gguf_get_kv_type(ctx, arch_key) != GGUF_TYPE_STRING) return nullptr;
    const char * arch = gguf_get_val_str(ctx, arch_key);
    if (!strcmp(arch, "ace-music-flash-dit")) return "Flash DiT";
    if (!strcmp(arch, "ace-music-flash-audio-decoder")) return "Flash Decoder";
    if (strcmp(arch, "qwen35")) return nullptr;
    int64_t key = gguf_find_key(ctx, "tokenizer.ggml.tokens");
    if (key < 0 || gguf_get_kv_type(ctx, key) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(ctx, key) != GGUF_TYPE_STRING || gguf_get_arr_n(ctx, key) != 280845)
        return nullptr;
    if (strcmp(gguf_get_arr_str(ctx, key, 248077), "<|00000|>") ||
        strcmp(gguf_get_arr_str(ctx, key, 280844), "<|32767|>")) return nullptr;
    return "Flash LM";
}
