// flash-contract.h given_plan_prefix: where the plan is cut and what is written in, against
// upstream given_plan_prefix (acemusic/lm/stages.py), and the plan of a request that brings its own
// music tokens (flash-pipeline.h given_plan). No models.
#include "../src/flash/flash-pipeline.h"

#include <cstdio>

static int failures = 0;

static void expect(const char * name, const std::string & plan, const std::map<std::string, std::string> & given,
                   const std::string & want) {
    const std::string got = flash::given_plan_prefix(plan, given);
    const bool ok = got == want;
    printf("%s: %s\n", name, ok ? "PASS" : "FAIL");
    if (!ok) {
        printf("  want [%s]\n  got  [%s]\n", want.c_str(), got.c_str());
        ++failures;
    }
}

static void check(const char * name, bool ok) {
    printf("%s: %s\n", name, ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
}

int main() {
    const std::string plan =
        "<think>\nbpm: 120\ncaption: The track opens with a piano\n  and a slow pulse.\nduration: 180\n"
        "keyscale: E\xE2\x99\xAD major\nlanguage: en\ntimesignature: 4\n</think>";

    expect("all given read as given", plan,
           { { "bpm", "120" }, { "duration", "180" }, { "keyscale", "E\xE2\x99\xAD major" }, { "timesignature", "4" } }, "");
    expect("nothing given", plan, {}, "");
    // A wrong field: cut at its line, written as given.
    expect("duration differs", plan, { { "duration", "213" } },
           "<think>\nbpm: 120\ncaption: The track opens with a piano\n  and a slow pulse.\nduration: 213\n");
    // Field order decides, not the map's: keyscale is wrong too, but duration comes first.
    expect("first wrong field in order", plan, { { "keyscale", "C# minor" }, { "duration", "200" } },
           "<think>\nbpm: 120\ncaption: The track opens with a piano\n  and a slow pulse.\nduration: 200\n");
    expect("keyscale differs", plan, { { "duration", "180" }, { "keyscale", "C# minor" } },
           "<think>\nbpm: 120\ncaption: The track opens with a piano\n  and a slow pulse.\nduration: 180\n"
           "keyscale: C# minor\n");
    expect("timesignature differs", plan, { { "timesignature", "3" } },
           "<think>\nbpm: 120\ncaption: The track opens with a piano\n  and a slow pulse.\nduration: 180\n"
           "keyscale: E\xE2\x99\xAD major\nlanguage: en\ntimesignature: 3\n");

    // A missing field goes before the earliest later field the plan has.
    const std::string no_duration =
        "<think>\nbpm: 90\ncaption: Calm.\nlanguage: en\nkeyscale: A minor\n</think>";
    expect("missing field before earliest later field", no_duration, { { "duration", "60" } },
           "<think>\nbpm: 90\ncaption: Calm.\nduration: 60\n");
    // ...and before </think> when no later field is there.
    expect("missing field before </think>", "<think>\nbpm: 90\ncaption: Calm.\n</think>", { { "timesignature", "4" } },
           "<think>\nbpm: 90\ncaption: Calm.\ntimesignature: 4\n");
    // An empty value is cut at its own line, not the next one.
    expect("empty value", "<think>\nbpm: 90\nduration:\nkeyscale: A minor\n</think>", { { "duration", "60" } },
           "<think>\nbpm: 90\nduration: 60\n");

    // The raw first line is compared, as upstream: a quoted value is rewritten.
    expect("quoted value is rewritten", "<think>\nbpm: 90\nduration: '20'\nkeyscale: A minor\n</think>",
           { { "duration", "20" } }, "<think>\nbpm: 90\nduration: 20\n");
    // A duplicate field (which plan_fields refuses) is judged by its first line and cut there.
    const std::string duplicate = "<think>\nbpm: 90\nduration: 180\nkeyscale: A minor\nduration: 200\n</think>";
    expect("duplicate: first line wrong", duplicate, { { "duration", "200" } }, "<think>\nbpm: 90\nduration: 200\n");
    expect("duplicate: first line right", duplicate, { { "duration", "180" } }, "");

    const std::string description = "Synths: \"wide\" # warm";
    const std::string expected = "caption: \"Synths: \\\"wide\\\" # warm\"\n";
    for (const std::string & input : {
        "<think>\ncaption:\nduration: 90\n</think>",
        "<think>\ncaption: >-\n  Old text\n  with another line.\nduration: 90\n</think>",
        "<think>caption: old\nduration: 90\n</think>",
        "<think>\nduration: 90\n</think>",
    }) {
        std::map<std::string, flash::PlanField> fields;
        check("original caption parses", flash::plan_fields(input, fields));
        std::string replaced = input;
        flash::replace_plan_caption(replaced, fields, description);
        const std::string want = input.find("caption:") == std::string::npos
            ? "<think>\nduration: 90\n" + expected + "</think>"
            : input.substr(0, input.find("caption:")) + expected + "duration: 90\n</think>";
        fields.clear();
        check("caption span and line break", replaced == want);
        check("replacement caption round-trips",
              flash::plan_fields(replaced, fields) && flash::metadata_value(fields, "caption") == description);
    }

    std::map<std::string, flash::PlanField> fields;
    bool final_field = false;
    const std::string closed = flash::given_plan_prefix("<think>\nduration: 90\nlanguage: en</think>",
        {{"timesignature", "\"6/8\""}}, &final_field) + "</think>";
    check("forced final field leaves only the plan close",
          final_field && closed == "<think>\nduration: 90\nlanguage: en\ntimesignature: \"6/8\"\n</think>" &&
          flash::plan_fields(closed, fields) && flash::metadata_value(fields, "timesignature") == "6/8");
    fields.clear();
    const std::string norwegian = flash::plan_language_text("no");
    check("Norwegian remains a YAML string", norwegian == "'no'" &&
          flash::plan_fields("<think>\nlanguage: " + norwegian + "\n</think>", fields) &&
          flash::metadata_value(fields, "language") == "no");
    std::string lyrics;
    for (int i = 0; i < 4074; ++i) lyrics += "\xC3\xA9";
    check("4096 Unicode characters fit", !flash::chat_prompt("X", lyrics, true, true).empty());
    bool rejected = false;
    try {
        flash::chat_prompt("X", lyrics + "z", true, true);
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    check("4097 Unicode characters refused", rejected);

    // music_codes: the planned duration reaches the DiT when it is given, the tokens' length otherwise.
    flash::Request codes;
    codes.caption = "Calm.";
    codes.music.assign(150 * 25, 1);
    check("music_codes without a duration plan their own length", flash::SongPipeline::given_plan(codes).duration == 150);
    codes.duration = 180;
    check("music_codes keep the planned duration",
          flash::caption_condition(flash::SongPipeline::given_plan(codes)).find("- duration: 180 seconds") != std::string::npos);

    printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
