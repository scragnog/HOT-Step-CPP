#pragma once
// Whole-song stage and conditioning protocol adapted from ACE Music v1 Flash
// (acemusic/lm/{contract,conditions,stages}.py at dd00bae; the input marks and the repeat guard at 5498bfe).
// Copyright ACE Music. Licensed under the Apache License, Version 2.0.
// https://www.apache.org/licenses/LICENSE-2.0

#include "tokenizer.h"

#include <yyjson.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <locale>
#include <map>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace flash {

constexpr int token_rate = 25;
constexpr int max_duration = 600;
constexpr int max_music_tokens = max_duration * token_rate;
constexpr int plan_limit = 1024;
constexpr int score_limit = 8192;
constexpr const char * instruction = "Generate audio semantic tokens based on the given conditions:";

static std::string trim(std::string_view text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) return {};
    return std::string(text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1));
}

// Upstream _strip_line_marks (acemusic/lm/contract.py): whitespace and the BOM, zero-width and
// BiDi marks a paste leaves at a line's ends, so a pasted "empty" lyric still reads as instrumental.
static std::string strip_line_marks(const std::string & line) {
    size_t first = std::string::npos, last = 0;
    for (size_t offset = 0; offset < line.size();) {
        int length = 1;
        const int cp = utf8_codepoint(line.c_str() + offset, &length);
        const bool mark = cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n' || cp == 0xFEFF || cp == 0x061C ||
                          (cp >= 0x200B && cp <= 0x200F) || (cp >= 0x202A && cp <= 0x202E) || (cp >= 0x2066 && cp <= 0x2069);
        if (!mark) {
            if (first == std::string::npos) first = offset;
            last = std::min(offset + length, line.size());
        }
        offset += length;
    }
    return first == std::string::npos ? std::string{} : line.substr(first, last - first);
}

static bool instrumental(const std::string & lyrics) {
    std::istringstream lines(lyrics);
    for (std::string line; std::getline(lines, line);) {
        const std::string text = strip_line_marks(line);
        size_t pos = 0;
        while ((pos = text.find_first_not_of(" \t\r\n", pos)) != std::string::npos) {
            if (text[pos++] != '[') return false;
            const auto end = text.find_first_of("]\r\n", pos);
            if (end == std::string::npos || text[end] != ']') return false;
            pos = end + 1;
        }
    }
    return true;
}

static std::string strip_bom(std::string text) {
    while (text.rfind("\xEF\xBB\xBF", 0) == 0) text.erase(0, 3);
    return text;
}

static std::string chat_prompt(const std::string & caption, const std::string & raw_lyrics, bool abc) {
    const std::string lyrics = strip_bom(raw_lyrics);
    std::string normalized;
    for (size_t i = 0; i < lyrics.size(); ++i) {
        if (lyrics[i] != '\r') normalized += lyrics[i];
        else if (i + 1 == lyrics.size() || lyrics[i + 1] != '\n') normalized += '\n';
    }
    std::string lyric;
    if (instrumental(normalized)) {
        lyric = "[Instrumental]\n";
    } else {
        std::istringstream lines(normalized);
        for (std::string line; std::getline(lines, line);) lyric += trim(line) + "\n";
    }
    std::string user = "# Caption\n" + trim(strip_bom(caption)) + "\n\n# Lyric\n" + lyric;
    // Upstream slices Unicode code points, not UTF-8 bytes.
    size_t offset = 0;
    for (int n = 0; offset < user.size() && n < 4096; ++n) {
        int length = 1;
        utf8_codepoint(user.c_str() + offset, &length);
        offset += length;
    }
    user.resize(offset);
    return std::string("<|im_start|>system\n# Instruction\n") + instruction + "<|im_end|>\n"
        "<|im_start|>user\n" + user + "\n\n# Reference\nnone\nuse_abc: " + (abc ? "true" : "false") +
        "<|im_end|>\n<|im_start|>assistant\n";
}

struct Plan {
    std::string caption, bpm, key, metre, language;
    double duration = 0;
};

static std::string duration_text(double seconds) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out.precision(15);
    out << seconds;
    return out.str();
}

struct PlanField {
    size_t offset;
    size_t length;
    std::string value;
};

// The model emits a flat map in field order. Accept its plain, quoted, wrapped
// and folded scalars without treating model text as executable YAML tags.
static bool plan_fields(const std::string & text, std::map<std::string, PlanField> & fields) {
    const auto begin = text.find("<think>");
    const auto end = text.find("</think>");
    if (begin == std::string::npos || end == std::string::npos || end <= begin) return false;
    static const std::regex key_line(R"((^|\n)([a-z_]+):[ \t]*)");
    const auto body = text.substr(begin + 7, end - begin - 7);
    const std::sregex_iterator stop;
    auto it = std::sregex_iterator(body.begin(), body.end(), key_line);
    while (it != stop) {
        const auto match = *it++;
        const size_t offset = match.position() + match.length();
        const size_t field_end = it == stop ? body.size() : (size_t) it->position();
        std::string value = trim(std::string_view(body).substr(offset, field_end - offset));
        const auto length = value.size();
        if (!value.empty() && (value.front() == '>' || value.front() == '|') && value.find('\n') != std::string::npos) {
            value = trim(value.substr(value.find('\n') + 1));
        }
        if (value.size() > 1 && value.front() == value.back() && (value.front() == '"' || value.front() == '\'')) {
            if (value.front() == '"') {
                if (yyjson_doc * doc = yyjson_read(value.data(), value.size(), 0)) {
                    value = yyjson_get_str(yyjson_doc_get_root(doc));
                    yyjson_doc_free(doc);
                } else {
                    value = value.substr(1, value.size() - 2);
                }
            } else {
                value = value.substr(1, value.size() - 2);
                for (size_t pos = 0; (pos = value.find("''", pos)) != std::string::npos; ++pos) value.erase(pos, 1);
            }
        }
        static const std::regex wrap(R"([ \t]*\r?\n[ \t]*)");
        value = std::regex_replace(value, wrap, " ");
        if (!fields.emplace(match[2].str(), PlanField{ begin + 7 + offset, length, trim(value) }).second) return false;
    }
    return !fields.empty();
}

static std::string metadata_value(const std::map<std::string, PlanField> & fields, const char * key) {
    const auto field = fields.find(key);
    if (field == fields.end()) return {};
    std::string value = field->second.value;
    std::string lower = value;
    for (auto & ch : lower) ch = (char) std::tolower((unsigned char) ch);
    if (lower == "n/a" || lower == "none" || lower == "null" || lower == "~" || lower == "-1") return {};
    return value;
}

// Upstream given_plan_prefix (acemusic/lm/stages.py), line for line: on a closed plan, the text cut
// at the first given field, in PLAN_FIELDS order, that is missing or whose first `key:` line reads
// otherwise, with that field written as given, for the model to go on from. Empty when every given
// field reads as given. A missing field goes before the earliest later field, else before
// </think>. Fields are raw `^key:` lines, so a duplicate or unparsable later line never stops it.
static std::string given_plan_prefix(const std::string & plan, const std::map<std::string, std::string> & given) {
    static const char * order[] = { "bpm", "caption", "duration", "keyscale", "language", "timesignature" };
    struct Line { size_t start; std::string key, value; };
    std::vector<Line> lines;  // re.finditer(r"(?m)^([a-z_]+):(.*)$")
    for (size_t start = 0; start <= plan.size();) {
        const size_t end = std::min(plan.find('\n', start), plan.size());
        size_t i = start;
        while (i < end && ((plan[i] >= 'a' && plan[i] <= 'z') || plan[i] == '_')) ++i;
        if (i > start && i < end && plan[i] == ':') {
            lines.push_back({ start, plan.substr(start, i - start), trim(std::string_view(plan).substr(i + 1, end - i - 1)) });
        }
        start = end + 1;
    }
    const auto first = [&](const char * key) {
        return std::find_if(lines.begin(), lines.end(), [&](const Line & l) { return l.key == key; });
    };
    for (size_t k = 0; k < 6; ++k) {
        const auto value = given.find(order[k]);
        if (value == given.end()) continue;
        const auto written = first(order[k]);
        if (written != lines.end() && written->value == value->second) continue;
        size_t cut = plan.find("</think>");
        if (written != lines.end()) {
            cut = written->start;
        } else {
            for (size_t later = k + 1; later < 6; ++later) {
                const auto f = first(order[later]);
                if (f != lines.end()) cut = std::min(cut, f->start);
            }
        }
        return plan.substr(0, cut) + order[k] + ": " + value->second + "\n";
    }
    return {};
}

static bool parse_plan(const std::map<std::string, PlanField> & fields, Plan & plan) {
    const std::string text = metadata_value(fields, "duration");
    std::istringstream duration(text);
    duration.imbue(std::locale::classic());
    if (!(duration >> plan.duration) || duration.peek() != EOF || !std::isfinite(plan.duration)) return false;
    plan.caption = metadata_value(fields, "caption");
    plan.bpm = metadata_value(fields, "bpm");
    plan.key = metadata_value(fields, "keyscale");
    plan.metre = metadata_value(fields, "timesignature");
    const auto label = plan.metre.find("time signature");
    if (label != std::string::npos) plan.metre = trim(plan.metre.erase(label, 14));
    plan.language = metadata_value(fields, "language");
    return true;
}

static std::string recover_score(const std::string & text) {
    const size_t key = text.rfind("\nK:");
    if (key == std::string::npos && text.rfind("K:", 0) != 0) return {};
    const size_t header_end = text.find('\n', key == std::string::npos ? 0 : key + 1);
    if (header_end == std::string::npos) return {};
    static const std::regex excluded(R"abc((^|\n)[ \t]*[A-Za-z]:[^\n]*|"[^"\n]*"|%[^\n]*)abc");
    static const std::regex bar(R"(\|(\||\]|:)?|:\|)");
    const std::string body = text.substr(header_end + 1);
    std::string notation = body;
    for (auto it = std::sregex_iterator(body.begin(), body.end(), excluded); it != std::sregex_iterator(); ++it) {
        notation.replace(it->position(), it->length(), it->length(), ' ');
    }
    size_t boundary = 0;
    for (auto it = std::sregex_iterator(notation.begin(), notation.end(), bar); it != std::sregex_iterator(); ++it) {
        boundary = it->position() + it->length();
    }
    if (!boundary || notation.find_first_of("ABCDEFGabcdefgzZ") >= boundary) return {};
    return text.substr(0, header_end + 1 + boundary);
}

static std::string dit_language(const Plan & plan, const std::string & lyrics) {
    if (instrumental(lyrics)) return "zxx";
    const std::string first = trim(plan.language.substr(0, plan.language.find(',')));
    if (first.empty() || first == "unknown" || first == "und" || first == "zxx") return "en";
    return first;
}

static std::string caption_condition(const Plan & plan) {
    const auto value = [](const std::string & field) { return field.empty() ? "N/A" : field; };
    return std::string("# Instruction\n") + instruction + "\n\n# Caption\n" + plan.caption +
        "\n\n# Metas\n- bpm: " + value(plan.bpm) + "\n- timesignature: " + value(plan.metre) +
        "\n- keyscale: " + value(plan.key) + "\n- duration: " + duration_text(std::ceil(plan.duration)) +
        " seconds\n<|endoftext|>\n";
}

// Upstream RepeatGuard (acemusic/lm/stages.py, #17). A long run of one music id despite a
// repetition penalty suggests a stalled sampler. The guard holds the stage's trailing run of one
// id back from the DiT until another id follows it, and trips once the run reaches `limit`.
struct RepeatGuard {
    size_t limit;
    std::vector<int> held;
    bool tripped = false;

    // False once tripped: the stage stops there and the held run is dropped.
    template <class Release> bool push(int id, Release && release) {
        if (!held.empty() && id != held.back()) {
            for (int h : held) release(h);
            held.clear();
        }
        held.push_back(id);
        tripped = held.size() >= limit;
        return !tripped;
    }
};

// 16 with a repetition penalty; without one a model may hold a code for a while, so ten seconds.
static size_t repeat_limit(double penalty, int window) {
    return penalty > 1 && window > 0 ? 16 : 10 * token_rate;
}

constexpr int repeat_recoveries = 3;  // per song, then the render fails

// The music stage under a RepeatGuard. `sample(seed, resume, push)` samples on from the music
// prefix plus the released ids `resume`, passes each token to `push` and stops when it returns
// false. A tripped run is dropped and the stage goes on from the last released token with the next
// seed. A run still held when the stage ends by itself is music like any other. `release` sees
// each id once it is kept, in order; the return holds them all.
template <class Sample, class Release>
static std::vector<int> guarded_music(size_t limit, uint64_t seed, Sample && sample, Release && release) {
    std::vector<int> kept;
    const auto keep = [&](int id) {
        kept.push_back(id);
        release(id);
    };
    for (int recoveries = 0;; ++recoveries) {
        RepeatGuard guard{ limit };
        sample(seed + recoveries, std::vector<int>(kept), [&](int id) { return guard.push(id, keep); });
        if (!guard.tripped) {
            for (int id : guard.held) keep(id);
            return kept;
        }
        const std::string message = "the language model wrote token " + std::to_string(guard.held.back()) + " " +
            std::to_string(guard.held.size()) + " times in a row after " + std::to_string(kept.size()) + " music tokens";
        if (recoveries == repeat_recoveries) {
            throw std::runtime_error("Flash: " + message + ", " + std::to_string(recoveries + 1) +
                                     " times in this song; restarting the music stage did not help");
        }
        fprintf(stderr, "[Flash] WARNING: %s; the music stage goes on from before that run\n", message.c_str());
    }
}

}  // namespace flash
