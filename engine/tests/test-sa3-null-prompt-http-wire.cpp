// CPU-only check of the HTTP wiring for Sa3PluginParams::null_prompt_uncond.
//   1. sa3_apply_null_prompt_uncond_param(): absent / empty / "0" / junk -> OFF,
//      "1" / "true" -> ON, and the flag never alters any other field.
//   2. Both SA3 request sites in hot-step-server.cpp (/sa3-refine and /sa3-synth)
//      read the "null_prompt_uncond" request param through that helper.
// Usage: test-sa3-null-prompt-http-wire [path/to/hot-step-server.cpp]
// Header-only: sa3-refine.h pulls ggml/yyjson/LuaJIT headers, no link step needs weights.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include "sa3-refine.h"

static int g_fail = 0;
static void check(bool ok, const char * what, double got, double want) {
    std::printf("%s %-70s got %.7g want %.7g\n", ok ? "ok  " : "FAIL", what, got, want);
    if (!ok) g_fail++;
}
static bool flag_for(const char * v) {
    Sa3PluginParams sp;
    sa3_apply_null_prompt_uncond_param(sp, v);
    return sp.null_prompt_uncond;
}
static int count_of(const std::string & hay, const std::string & needle) {
    int n = 0;
    for (size_t p = hay.find(needle); p != std::string::npos; p = hay.find(needle, p + needle.size())) n++;
    return n;
}

int main(int argc, char ** argv) {
    check(!Sa3PluginParams().null_prompt_uncond, "default-constructed params: flag OFF", 0, 0);
    check(!flag_for(nullptr),  "param absent (nullptr): OFF", flag_for(nullptr), 0);
    check(!flag_for(""),       "param empty: OFF",            flag_for(""), 0);
    check(!flag_for("0"),      "param \"0\": OFF",            flag_for("0"), 0);
    check(!flag_for("false"),  "param \"false\": OFF",        flag_for("false"), 0);
    check(!flag_for("yes"),    "param \"yes\" (unknown): OFF", flag_for("yes"), 0);
    check(flag_for("1"),       "param \"1\": ON",             flag_for("1"), 1);
    check(flag_for("true"),    "param \"true\": ON",          flag_for("true"), 1);

    // The flag must not touch any other field, and absent must not clear a prior value set elsewhere.
    Sa3PluginParams a; a.solver = "euler"; a.guidance_scale = 4.5f; a.seed_b = 7; a.seed_blend = 0.25f;
    sa3_apply_null_prompt_uncond_param(a, "1");
    check(a.solver == "euler" && a.guidance_scale == 4.5f && a.seed_b == 7 && a.seed_blend == 0.25f,
          "ON leaves solver/guidance_scale/seed_b/seed_blend untouched", 1, 1);
    Sa3PluginParams b; b.null_prompt_uncond = true;
    sa3_apply_null_prompt_uncond_param(b, nullptr);
    check(b.null_prompt_uncond, "absent param does not clear an already-set flag", b.null_prompt_uncond, 1);

    // Both request sites must call the helper with the request param.
    const char * path = argc > 1 ? argv[1] : "engine/tools/hot-step-server.cpp";
    std::ifstream f(path, std::ios::binary);
    std::stringstream ss; ss << f.rdbuf();
    const std::string src = ss.str();
    check(!src.empty(), "server source readable", (double) src.size(), 1);
    check(count_of(src, "Sa3PluginParams sa3_sp;") == 2, "server has exactly 2 Sa3PluginParams sites",
          count_of(src, "Sa3PluginParams sa3_sp;"), 2);
    const int wired = count_of(src, "sa3_apply_null_prompt_uncond_param(sa3_sp,");
    check(wired == 2, "server wires null_prompt_uncond at both sites", wired, 2);
    const int named = count_of(src, "\"null_prompt_uncond\"");
    check(named >= 2, "server reads the \"null_prompt_uncond\" request param at both sites", named, 2);

    std::puts(g_fail ? "FAILED" : "ALL PASS");
    return g_fail ? 1 : 0;
}
