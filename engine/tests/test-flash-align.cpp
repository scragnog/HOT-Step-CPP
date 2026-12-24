// flash-align.h on made-up attention: line starts, tags, the pause before a line, a glance at a line before
// an instrumental, and unsung lines. No models.
#include "../src/flash/flash-align.h"

static int failures = 0;

static void check(const char * name, const std::string & got, const std::string & want) {
    const bool ok = got == want;
    printf("%s: %s\n", name, ok ? "PASS" : "FAIL");
    if (!ok) printf("  got:\n%s  want:\n%s", got.c_str(), want.c_str()), ++failures;
}

int main() {
    const std::vector<std::string> tokens = { "[Verse]", "\n", "one", " two", "\n\n", "[Solo]\n", "three", "\n" };
    const int n = (int) tokens.size();
    std::vector<float> attention;
    // `frames` frames on one token, which gets `share` of the head; the other tokens get a little.
    const auto hold = [&](int token, int frames, float share) {
        for (int f = 0; f < frames; ++f) {
            for (int t = 0; t < n; ++t) attention.push_back(t == token ? share : 0.001f);
        }
    };
    hold(0, 25, 0.05f);
    hold(1, 25, 0.05f);
    hold(2, 50, 0.1f);  // the head moves to the line two seconds before it is sung
    hold(2, 25, 0.9f);
    hold(3, 25, 0.9f);
    const auto sung = attention;
    hold(4, 5, 0.05f);
    hold(5, 50, 0.05f);
    hold(6, 50, 0.9f);
    hold(7, 25, 0.05f);
    // Two sung frames in five average 0.43, so the line at frame 100 starts at 97: 97 / 25 + 0.54 s.
    check("line starts", flash::align_lrc(tokens, attention),
          "[00:00.00][Verse]\n[00:04.42]one two\n[00:06.74][Solo]\n[00:08.74]three\n");
    check("a song that ends early", flash::align_lrc(tokens, sung), "[00:00.00][Verse]\n[00:04.42]one two\n");
    check("fewer frames than tokens", flash::align_lrc(tokens, { sung.begin(), sung.begin() + 3 * n }), "[00:00.00][Verse]\n");
    check("no music", flash::align_lrc(tokens, {}), "");
    check("no lyric", flash::align_lrc({}, {}), "");

    // The head glances at "one" for a second, five seconds before it is sung.
    attention.clear();
    hold(0, 25, 0.05f);
    hold(2, 25, 0.9f);
    hold(2, 125, 0.05f);
    hold(2, 25, 0.9f);
    hold(3, 25, 0.9f);
    check("a glance before an instrumental", flash::align_lrc(tokens, attention), "[00:00.00][Verse]\n[00:07.46]one two\n");
    // Sung for a second, then a gap: the path has moved on from the first word, so the line stays put.
    attention.clear();
    hold(0, 25, 0.05f);
    hold(2, 10, 0.9f);
    hold(3, 15, 0.9f);
    hold(3, 125, 0.05f);
    hold(6, 25, 0.9f);
    check("a short line before a gap", flash::align_lrc(tokens, attention),
          "[00:00.00][Verse]\n[00:01.54]one two\n[00:07.50][Solo]\n[00:07.54]three\n");
    // The song goes from "one two" to the end without singing "three".
    attention.clear();
    hold(2, 25, 0.9f);
    hold(3, 25, 0.9f);
    for (int t = 4; t < n; ++t) hold(t, 10, 0.05f);
    check("a skipped line", flash::align_lrc(tokens, attention), "[00:00.00][Verse]\n[00:00.62]one two\n[00:02.94][Solo]\n");

    attention[7] = NAN;
    check("bad attention", flash::align_lrc(tokens, attention), "");
    return failures != 0;
}
