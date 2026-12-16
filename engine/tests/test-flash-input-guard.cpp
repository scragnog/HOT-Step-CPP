// flash-contract.h: the lyric/caption marks upstream strips (acemusic/lm/contract.py) and the
// music-stage repeat guard (acemusic/lm/stages.py RepeatGuard), against a scripted sampler. No models.
#include "../src/flash/flash-contract.h"

#include <cstdio>
#include <functional>

static int failures = 0;

static void check(const char * name, bool ok) {
    printf("%s: %s\n", name, ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
}

// A scripted music stage: run r emits scripts[r], then ends by itself (a stop token or the limit).
struct Script {
    std::vector<std::vector<int>> runs;
    std::vector<uint64_t> seeds;
    std::vector<std::vector<int>> resumes;

    void operator()(uint64_t seed, std::vector<int> resume, const std::function<bool(int)> & push) {
        const auto & run = runs.at(seeds.size());
        seeds.push_back(seed);
        resumes.push_back(resume);
        for (int id : run) {
            if (!push(id)) return;
        }
    }
};

static std::vector<int> repeat(int id, int n) { return std::vector<int>(n, id); }

static std::vector<int> join(std::vector<int> a, const std::vector<int> & b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

int main() {
    using flash::chat_prompt;
    using flash::instrumental;

    // Input hygiene.
    check("BOM-only lyric is instrumental", instrumental("\xEF\xBB\xBF"));
    check("zero-width-only lyric is instrumental", instrumental("\xE2\x80\x8B\n\xE2\x80\x8C \xE2\x80\x8D\r\n"));
    check("BiDi marks around a tag", instrumental("\xE2\x81\xA6[Verse]\xE2\x81\xA9\n\xD8\x9C[Chorus]\xE2\x80\xAE"));
    check("words are still lyrics", !instrumental("\xE2\x80\x8Bla la la"));
    check("a mark inside a line is kept", !instrumental("[Verse]\xE2\x80\x8B[Chorus]"));
    const std::string prompt = chat_prompt("\xEF\xBB\xBFWarm piano", "\xEF\xBB\xBF\xE2\x80\x8F", true);
    check("BOM lyric prompts as instrumental", prompt.find("# Lyric\n[Instrumental]\n") != std::string::npos);
    check("caption BOM is stripped", prompt.find("# Caption\nWarm piano\n") != std::string::npos);
    check("lyric BOM is stripped", chat_prompt("Calm", "\xEF\xBB\xBFHello\nthere", true).find("# Lyric\nHello\nthere\n") !=
                                       std::string::npos);

    check("limit with a penalty", flash::repeat_limit(1.2, 50) == 16);
    check("limit without a penalty", flash::repeat_limit(1.0, 50) == 250 && flash::repeat_limit(1.2, 0) == 250);

    // A run that ends by itself, and one a different id follows, are music.
    {
        Script script{ { join(join({ 1 }, repeat(2, 15)), { 3, 3 }) } };
        std::vector<int> released;
        const auto kept = flash::guarded_music(16, 10, script, [&](int id) { released.push_back(id); });
        const auto want = join(join({ 1 }, repeat(2, 15)), { 3, 3 });
        check("runs under the limit are kept", kept == want && released == want && script.seeds.size() == 1);
    }

    // A run reaching the limit is dropped and the stage goes on from the last released id.
    {
        Script script{ { join({ 1, 2, 3 }, repeat(7, 40)), { 4, 5, 5 } } };
        std::vector<int> released;
        bool held_reached_consumer = false;
        const auto kept = flash::guarded_music(16, 10, script, [&](int id) {
            released.push_back(id);
            if (id == 7) held_reached_consumer = true;
        });
        check("trip: the run never reaches the consumer", !held_reached_consumer);
        check("trip: kept is what was released", kept == released && kept == std::vector<int>({ 1, 2, 3, 4, 5, 5 }));
        check("trip: resumes from the released ids", script.resumes.size() == 2 && script.resumes[0].empty() &&
                                                         script.resumes[1] == std::vector<int>({ 1, 2, 3 }));
        check("trip: next seed", script.seeds == std::vector<uint64_t>({ 10, 11 }));
    }

    // Three recoveries are allowed; the fourth trip fails the song.
    {
        Script script{ { repeat(9, 16), repeat(9, 16), repeat(9, 16), { 4, 9 } } };
        const auto kept = flash::guarded_music(16, 0, script, [](int) {});
        check("three recoveries then music", kept == std::vector<int>({ 4, 9 }) &&
                                                  script.seeds == std::vector<uint64_t>({ 0, 1, 2, 3 }));
        Script stuck{ { repeat(9, 16), repeat(9, 16), repeat(9, 16), repeat(9, 16) } };
        bool threw = false;
        try {
            flash::guarded_music(16, 0, stuck, [](int) {});
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check("fourth trip fails", threw && stuck.seeds.size() == 4);
    }

    printf("%s\n", failures ? "FAILED" : "ALL PASS");
    return failures ? 1 : 0;
}
