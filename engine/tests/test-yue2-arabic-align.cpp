// Arabic-script lyrics get an MMS_FA-readable romanisation while the word spans
// stay codepoint offsets into the original lyrics (GH #369). No models or GPU.
#include "../src/yue2/yue2-ctc-align.h"

#include <cstdio>

int main() {
    // Byte escapes keep the source encoding-proof on MSVC without /utf-8.
    const std::string lyrics =
        "[Verse]\n"
        "\xd9\x85" "\xd8\xb1" "\xd8\xad" "\xd8\xa8" "\xd8\xa7" " " "\xd8\xa8" "\xd8\xa7" "\xd9\x84" "\xd8\xb9" "\xd8\xa7" "\xd9\x84" "\xd9\x85" "\n"
        "\xd9\x82" "\xd9\x8e" "\xd9\x84" "\xd9\x92" "\xd8\xa8" "\xd9\x90" "\xd9\x8a" " " "\xd9\xa1" "\xd9\xa2";
    const auto ws = yue2_cursor_words_of(lyrics);

    // "[Verse]\n" is 8 codepoints. The ayn romanises to an apostrophe and stays in
    // the target; harakat drop out; the digit-only word is skipped.
    struct { int64_t c0, c1; const char * norm; } want[] = {
        { 8, 13, "mrhba" },
        { 14, 21, "bal'alm" },
        { 22, 29, "qlby" },
    };

    int fails = 0;
    if (ws.size() != 3) {
        printf("FAIL: want 3 words, got %zu\n", ws.size());
        return 1;
    }
    for (size_t i = 0; i < 3; i++) {
        if (ws[i].c0 != want[i].c0 || ws[i].c1 != want[i].c1 || ws[i].norm != want[i].norm) {
            printf("FAIL word %zu: got [%lld,%lld) \"%s\", want [%lld,%lld) \"%s\"\n", i, (long long) ws[i].c0,
                   (long long) ws[i].c1, ws[i].norm.c_str(), (long long) want[i].c0, (long long) want[i].c1,
                   want[i].norm);
            fails++;
        }
    }
    // GH #369 reporter's sample: six words, the fifth opens with ayn, and the
    // comma after the third stays inside that word's span. Plus Urdu "hai" (heh goal +
    // yeh barree), which has no Latin letter of its own.
    const std::string sample =
        "\xd8\xa8" "\xd8\xad" "\xd8\xa8" "\xd9\x83" " " "\xd9\x8a" "\xd8\xa7" " " "\xd8\xba" "\xd8\xa7" "\xd9\x84" "\xd9\x8a" "\xd8\x8c" " " "\xd8\xaf" "\xd8\xa7" "\xd9\x8a" "\xd9\x85" "\xd9\x8b" "\xd8\xa7" " " "\xd8\xb9" "\xd9\x84" "\xd9\x89" " " "\xd8\xa8" "\xd8\xa7" "\xd9\x84" "\xd9\x8a" "\n"
        "\xdb\x81" "\xdb\x92";
    const auto sw = yue2_cursor_words_of(sample);
    struct { int64_t c0, c1; const char * norm; } want2[] = {
        { 0, 4, "bhbk" },   { 5, 7, "ya" },     { 8, 13, "ghaly" },
        { 14, 20, "dayma" }, { 21, 24, "'la" }, { 25, 29, "baly" },
        { 30, 32, "hy" },
    };
    if (sw.size() != 7) {
        printf("FAIL: sample wants 7 words, got %zu\n", sw.size());
        return 1;
    }
    for (size_t i = 0; i < 7; i++) {
        if (sw[i].c0 != want2[i].c0 || sw[i].c1 != want2[i].c1 || sw[i].norm != want2[i].norm) {
            printf("FAIL sample word %zu: got [%lld,%lld) \"%s\", want [%lld,%lld) \"%s\"\n", i, (long long) sw[i].c0,
                   (long long) sw[i].c1, sw[i].norm.c_str(), (long long) want2[i].c0, (long long) want2[i].c1,
                   want2[i].norm);
            fails++;
        }
    }
    printf(fails ? "FAIL: %d word(s)\n" : "PASS: yue2 arabic align (3+7 words)\n", fails);
    return fails ? 1 : 0;
}
