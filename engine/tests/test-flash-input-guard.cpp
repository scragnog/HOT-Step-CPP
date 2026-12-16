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

struct Cancelled {};

// A scripted music stage: run r emits runs[r], then ends by itself (a stop token or the limit), or
// is cancelled once its tokens are pushed when `cancel_after` names it.
struct Script {
    std::vector<std::vector<int>> runs;
    int cancel_after = -1;
    std::vector<uint64_t> seeds;
    std::vector<std::vector<int>> resumes;

    void operator()(uint64_t seed, std::vector<int> resume, const std::function<bool(int)> & push) {
        const auto & run = runs.at(seeds.size());
        seeds.push_back(seed);
        resumes.push_back(resume);
        for (int id : run) {
            if (!push(id)) break;
        }
        if ((int) seeds.size() - 1 == cancel_after) throw Cancelled{};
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
    check("NBSP around a zero-width space", instrumental("\xC2\xA0\xE2\x80\x8B\xC2\xA0\n\xE3\x80\x80[Intro]\xE2\x80\xAF"));
    // CR alone, U+2028 and U+0085 break lines, as Python's splitlines: the marks are at line ends.
    check("marked tags split by CR", instrumental("[Verse]\xE2\x80\x8B\r\xE2\x80\x8B[Chorus]"));
    check("marked tags split by U+2028 and U+0085",
          instrumental("[A]\xE2\x80\x8F\xE2\x80\xA8\xE2\x80\x8F[B]\xC2\x85\xE2\x80\x8B[C]"));
    check("words are still lyrics", !instrumental("\xE2\x80\x8B\xC2\xA0la la la"));
    check("a mark inside a line is kept", !instrumental("[Verse]\xE2\x80\x8B[Chorus]"));
    check("an unclosed tag is lyrics", !instrumental("[Verse"));
    const std::string prompt = chat_prompt("\xEF\xBB\xBF\xC2\xA0Warm piano\xE3\x80\x80", "\xEF\xBB\xBF\xE2\x80\x8F", true);
    check("BOM lyric prompts as instrumental", prompt.find("# Lyric\n[Instrumental]\n") != std::string::npos);
    check("caption BOM and Unicode spaces are stripped", prompt.find("# Caption\nWarm piano\n") != std::string::npos);
    check("CR-split marked tags prompt as instrumental",
          chat_prompt("Calm", "[Verse]\xE2\x80\x8B\r\xE2\x80\x8B[Chorus]", true).find("# Lyric\n[Instrumental]\n") !=
              std::string::npos);
    check("lyric lines: BOM gone, Unicode spaces trimmed, CR and CRLF break",
          chat_prompt("Calm", "\xEF\xBB\xBFHello\xC2\xA0\r\nthere\rnow\n", true).find("# Lyric\nHello\nthere\nnow\n\n\n") !=
              std::string::npos);

    check("limit with a penalty", flash::repeat_limit(1.2, 50) == 16);
    check("limit without a penalty", flash::repeat_limit(1.0, 50) == 250 && flash::repeat_limit(1.2, 0) == 250);

    std::vector<std::string> warnings;
    const auto warn = [&](const std::string & line) { warnings.push_back(line); };

    // A run that ends by itself, and one a different id follows, are music.
    {
        Script script{ { join(join({ 1 }, repeat(2, 15)), { 3, 3 }) } };
        std::vector<int> released;
        warnings.clear();
        const auto kept = flash::guarded_music(16, 10, script, [&](int id) { released.push_back(id); }, warn);
        const auto want = join(join({ 1 }, repeat(2, 15)), { 3, 3 });
        check("runs under the limit are kept", kept == want && released == want && script.seeds.size() == 1 &&
                                                   warnings.empty());
    }

    // A run reaching the limit is dropped and the stage goes on from the last released id.
    {
        Script script{ { join({ 1, 2, 3 }, repeat(7, 40)), { 4, 5, 5 } } };
        std::vector<int> released;
        bool held_reached_consumer = false;
        warnings.clear();
        const auto kept = flash::guarded_music(16, 10, script, [&](int id) {
            released.push_back(id);
            if (id == 7) held_reached_consumer = true;
        }, warn);
        check("trip: the run never reaches the consumer", !held_reached_consumer);
        check("trip: kept is what was released", kept == released && kept == std::vector<int>({ 1, 2, 3, 4, 5, 5 }));
        check("trip: resumes from the released ids", script.resumes.size() == 2 && script.resumes[0].empty() &&
                                                         script.resumes[1] == std::vector<int>({ 1, 2, 3 }));
        check("trip: next seed", script.seeds == std::vector<uint64_t>({ 10, 11 }));
        check("trip: one warning", warnings.size() == 1 &&
                                       warnings[0].find("token 7 16 times in a row after 3 music tokens") != std::string::npos);
    }

    // Three recoveries are allowed; the fourth trip fails the song.
    {
        Script script{ { repeat(9, 16), repeat(9, 16), repeat(9, 16), { 4, 9 } } };
        warnings.clear();
        const auto kept = flash::guarded_music(16, 0, script, [](int) {}, warn);
        check("three recoveries then music", kept == std::vector<int>({ 4, 9 }) &&
                                                  script.seeds == std::vector<uint64_t>({ 0, 1, 2, 3 }) && warnings.size() == 3);
        Script stuck{ { repeat(9, 16), repeat(9, 16), repeat(9, 16), repeat(9, 16) } };
        bool threw = false;
        try {
            flash::guarded_music(16, 0, stuck, [](int) {}, warn);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check("fourth trip fails", threw && stuck.seeds.size() == 4);
    }

    // A cancel as a stage returns (the pipeline's check after sample()) releases nothing held and
    // counts no trip, whether the stage ended by itself or on a full run.
    for (const auto & run : { join({ 1, 2 }, repeat(3, 5)), join({ 1, 2 }, repeat(3, 16)) }) {
        Script script{ { run }, 0 };
        std::vector<int> released;
        warnings.clear();
        bool cancelled = false;
        try {
            flash::guarded_music(16, 0, script, [&](int id) { released.push_back(id); }, warn);
        } catch (const Cancelled &) {
            cancelled = true;
        }
        check(run.size() == 7 ? "cancel: held run not flushed" : "cancel: full run not counted",
              cancelled && released == std::vector<int>({ 1, 2 }) && script.seeds.size() == 1 && warnings.empty());
    }

    printf("%s\n", failures ? "FAILED" : "ALL PASS");
    return failures ? 1 : 0;
}
