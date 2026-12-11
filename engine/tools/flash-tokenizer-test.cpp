#include "../src/flash/tokenizer.h"
#include "../src/model-registry.h"
#include "../src/model-store.h"
#include <cstdio>

int main(int argc, char ** argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: flash-tokenizer-test LM.gguf tokenizer.json LM-24.gguf DiT.gguf decoder.gguf\n");
        return 2;
    }
    const char * expected_types[] = { "Flash LM", "Flash LM", "Flash DiT", "Flash Decoder" };
    const char * paths[] = { argv[1], argv[3], argv[4], argv[5] };
    for (int i = 0; i < 4; ++i) {
        std::string actual = registry_classify_gguf(paths[i]);
        printf("family %d: %s\n", i, actual.c_str());
        if (actual != expected_types[i]) return 1;
    }
    ModelStore * store = store_create(EVICT_STRICT);
    FlashTokenizer * cached = store_flash_tokenizer(store, argv[1]);
    if (!cached || store_flash_tokenizer(store, argv[1]) != cached ||
        store_flash_tokenizer(store, argv[4]) != nullptr) {
        store_free(store);
        return 1;
    }
    store_free(store);
    FlashTokenizer tok;
    if (!flash_tokenizer_load(&tok, argv[1])) return 2;
    yyjson_doc * doc = yyjson_read_file(argv[2], 0, nullptr, nullptr);
    if (!doc) return 2;
    yyjson_val * root = yyjson_doc_get_root(doc);
    yyjson_val * cases = yyjson_obj_get(root, "cases");
    if (!yyjson_is_arr(cases) || yyjson_arr_size(cases) == 0 ||
        yyjson_get_int(yyjson_obj_get(root, "vocab_size")) != tok.bpe.n_vocab) {
        yyjson_doc_free(doc);
        return 2;
    }
    size_t idx, max;
    yyjson_val * row;
    int failures = 0;
    yyjson_arr_foreach(cases, idx, max, row) {
        yyjson_val * text = yyjson_obj_get(row, "text");
        yyjson_val * expected = yyjson_obj_get(row, "ids");
        if (!yyjson_is_str(text) || !yyjson_is_arr(expected)) { ++failures; continue; }
        auto actual = flash_tokenizer_encode(&tok, std::string(yyjson_get_str(text), yyjson_get_len(text)));
        bool ok = actual.size() == yyjson_arr_size(expected);
        size_t j; size_t n; yyjson_val * value;
        yyjson_arr_foreach(expected, j, n, value) {
            if (j >= actual.size() || actual[j] != yyjson_get_int(value)) ok = false;
        }
        printf("%s: %s (%zu ids, expected %zu)\n", yyjson_get_str(yyjson_obj_get(row, "name")),
               ok ? "PASS" : "FAIL", actual.size(), yyjson_arr_size(expected));
        if (!ok) ++failures;
    }
    yyjson_doc_free(doc);
    return failures ? 1 : 0;
}
