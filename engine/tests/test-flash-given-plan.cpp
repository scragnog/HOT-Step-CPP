// flash-contract.h given_plan_prefix: where the plan is cut and what is written in, against
// upstream given_plan_prefix (acemusic/lm/stages.py). No models.
#include "../src/flash/flash-contract.h"

#include <cstdio>

static int failures = 0;

static void expect(const char * name, const std::string & plan, const std::map<std::string, std::string> & given,
                   const std::string & want) {
    std::map<std::string, flash::PlanField> fields;
    std::string got = flash::plan_fields(plan, fields) ? flash::given_plan_prefix(plan, fields, given) : "<unparsed>";
    const bool ok = got == want;
    printf("%s: %s\n", name, ok ? "PASS" : "FAIL");
    if (!ok) {
        printf("  want [%s]\n  got  [%s]\n", want.c_str(), got.c_str());
        ++failures;
    }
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

    printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
