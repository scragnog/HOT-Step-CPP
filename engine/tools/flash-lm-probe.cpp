// flash-lm-probe: parity gates for the Flash LM against the upstream oracle's fixtures
// (engine/tools/flash-fixtures). Sampler replay, teacher-forced logits at depths 2, 1
// and 3, greedy stage prefixes, music-stage speed and op placement.
//
//   flash-lm-probe <lm.gguf> <fixtures dir> [--ctx N] [--skip-logits]

#include "../src/flash/lm.h"
#include "../src/flash/sampler.h"
#include "../src/timer.h"
#include "yyjson.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

struct Call {
    std::string      stage;
    std::vector<int> prompt, history, generated;
    uint64_t         seed;
    FlashRecipe      recipe;
};

static std::vector<int> ints(yyjson_val * arr) {
    std::vector<int> out;
    size_t           i, n;
    yyjson_val *     v;
    yyjson_arr_foreach(arr, i, n, v) out.push_back((int) yyjson_get_int(v));
    return out;
}

struct Rows {
    int              first, width;
    std::string      file;
    std::vector<int> forced, replay;
    std::vector<double> uniform;
};

// One depth's trace: per call, the head window and the rows. Also fills each call's
// token rule (allow, block, stops) into its recipe.
static std::vector<Rows> read_depth(const std::string & dir, int depth, std::vector<Call> & calls) {
    std::vector<Rows> out;
    yyjson_doc *      doc = yyjson_read_file((dir + "/logits/d" + std::to_string(depth) + ".json").c_str(), 0, nullptr, nullptr);
    if (!doc) return out;
    size_t       i, n;
    yyjson_val * c;
    yyjson_arr_foreach(yyjson_doc_get_root(doc), i, n, c) {
        Rows r;
        r.first          = (int) yyjson_get_int(yyjson_obj_get(c, "first_id"));
        r.width          = (int) yyjson_get_int(yyjson_obj_get(c, "width"));
        r.file           = dir + "/logits/" + yyjson_get_str(yyjson_obj_get(c, "logits"));
        auto allow       = ints(yyjson_obj_get(c, "allow_ids"));
        auto block       = ints(yyjson_obj_get(c, "block_ids"));
        FlashRecipe & rc = calls[i].recipe;
        rc.allow_first = allow[0], rc.allow_last = allow[1], rc.block_first = block[0], rc.block_last = block[1];
        rc.stops = ints(yyjson_obj_get(c, "stop_ids"));
        size_t       j, m;
        yyjson_val * row;
        yyjson_arr_foreach(yyjson_obj_get(c, "rows"), j, m, row) {
            r.forced.push_back((int) yyjson_get_int(yyjson_obj_get(row, "forced_token")));
            r.replay.push_back((int) yyjson_get_int(yyjson_obj_get(row, "replay_token")));
            r.uniform.push_back(yyjson_get_real(yyjson_obj_get(row, "uniform")));
        }
        out.push_back(std::move(r));
    }
    yyjson_doc_free(doc);
    return out;
}

// The ids a recipe may draw: its allow range and stops, or everything outside its block.
static bool allowed(const FlashRecipe & r, int id) {
    if (r.allow_first >= 0) {
        return (id >= r.allow_first && id <= r.allow_last) ||
               std::find(r.stops.begin(), r.stops.end(), id) != r.stops.end();
    }
    return r.block_first < 0 || id < r.block_first || id > r.block_last;
}

// best and second best allowed logit of a window starting at `first`
static void top2(const FlashRecipe & r, const float * row, int first, int width, int * best, float * margin) {
    float a = -INFINITY, b = -INFINITY;
    *best   = -1;
    for (int i = 0; i < width; i++) {
        if (!allowed(r, first + i)) continue;
        if (row[i] > a) {
            b = a, a = row[i], *best = first + i;
        } else if (row[i] > b) {
            b = row[i];
        }
    }
    *margin = a - b;
}

struct Tally {
    long positions = 0, agree = 0, near_misses = 0, far_misses = 0;
    double max_abs = 0, sum_abs = 0, sum_kl = 0;
    long   cells   = 0;
};

// KL(oracle || ours) in nats over the ids the recipe may draw, at temperature 1.
static double kl_allowed(const FlashRecipe & r, const float * ours, const float * theirs, int first, int width) {
    double mo = -INFINITY, mt = -INFINITY;
    for (int i = 0; i < width; i++) {
        if (!allowed(r, first + i)) continue;
        mo = std::max(mo, (double) ours[i]), mt = std::max(mt, (double) theirs[i]);
    }
    double zo = 0, zt = 0;
    for (int i = 0; i < width; i++) {
        if (!allowed(r, first + i)) continue;
        zo += exp(ours[i] - mo), zt += exp(theirs[i] - mt);
    }
    double kl = 0;
    for (int i = 0; i < width; i++) {
        if (!allowed(r, first + i)) continue;
        const double lt = theirs[i] - mt - log(zt), lo = ours[i] - mo - log(zo);
        kl += exp(lt) * (lt - lo);
    }
    return kl;
}

static bool teacher_forced(FlashLM * m, const std::vector<Call> & calls, const std::vector<Rows> & depth,
                           std::map<std::string, Tally> & tally, int label) {
    std::vector<float> ours, theirs;
    for (size_t c = 0; c < calls.size(); c++) {
        const Call & call = calls[c];
        const Rows & rows = depth[c];
        int          first, count;
        flash_output_range(call.recipe, m->n_vocab, &first, &count);
        if (first != rows.first || count != rows.width) {
            fprintf(stderr, "call %zu: head window %d+%d, oracle %d+%d\n", c, first, count, rows.first, rows.width);
            return false;
        }
        FILE * f = fopen(rows.file.c_str(), "rb");
        if (!f) return false;
        ours.resize(count);
        theirs.resize(count);
        std::vector<int> ids = call.prompt;
        ids.insert(ids.end(), call.history.begin(), call.history.end());
        flash_lm_reset(m);
        if (!flash_lm_decode(m, ids.data(), (int) ids.size(), first, count, ours.data())) return false;
        Tally & t = tally[call.stage];
        for (size_t r = 0; r < rows.forced.size(); r++) {
            if (fread(theirs.data(), sizeof(float), count, f) != (size_t) count) {
                fclose(f);
                return false;
            }
            int   ob, tb;
            float om, tm;
            top2(call.recipe, ours.data(), first, count, &ob, &om);
            top2(call.recipe, theirs.data(), first, count, &tb, &tm);
            t.positions++;
            t.sum_kl += kl_allowed(call.recipe, ours.data(), theirs.data(), first, count);
            if (ob == tb) {
                t.agree++;
            } else if (tm < 0.1f) {
                t.near_misses++;
            } else {
                t.far_misses++;
                printf("  d%d %s row %zu: ours %d, oracle %d (oracle margin %.4f)\n", label, call.stage.c_str(), r,
                       ob, tb, tm);
            }
            for (int i = 0; i < count; i++) {
                if (!allowed(call.recipe, first + i)) continue;
                const double d = fabs((double) ours[i] - theirs[i]);
                t.max_abs      = std::max(t.max_abs, d);
                t.sum_abs += d;
                t.cells++;
            }
            if (r + 1 < rows.forced.size() && !flash_lm_decode(m, &rows.forced[r], 1, first, count, ours.data())) {
                fclose(f);
                return false;
            }
        }
        fclose(f);
    }
    return true;
}

static bool report(const std::map<std::string, Tally> & tally, int depth, double bound) {
    Tally all;
    for (auto & [stage, t] : tally) {
        printf("  d%d %-5s positions %5ld  top-1 %6.2f%%  near-tie misses %ld  other misses %ld  max|d| %.4f  mean|d| %.5f  KL %.3e\n",
               depth, stage.c_str(), t.positions, 100.0 * t.agree / t.positions, t.near_misses, t.far_misses,
               t.max_abs, t.sum_abs / std::max(1L, t.cells), t.sum_kl / std::max(1L, t.positions));
        all.positions += t.positions, all.agree += t.agree, all.near_misses += t.near_misses,
            all.far_misses += t.far_misses, all.sum_kl += t.sum_kl;
    }
    const double pct = 100.0 * all.agree / std::max(1L, all.positions);
    const bool   ok  = pct >= bound && all.far_misses == 0;
    printf("LOGITS d%d: %s  top-1 %.2f%% over %ld positions (bound %.1f%%), %ld misses not near ties, mean KL %.3e\n",
           depth, ok ? "PASS" : "FAIL", pct, all.positions, bound, all.far_misses,
           all.sum_kl / std::max(1L, all.positions));
    return ok;
}

// The scheduler's placement of a prefill and a decode graph.
static bool placement(FlashLM * m, int n) {
    ggml_context * ctx = graph_arena_begin(&m->arena_prefill);
    ggml_cgraph *  gf  = ggml_new_graph_custom(ctx, FLASH_LM_NODES, false);
    FlashLMInputs  in;
    flash_lm_build(m, ctx, gf, n, (int) GGML_PAD(n, 256), 248044, 32801, &in);
    ggml_backend_sched_reset(m->sched);
    if (!ggml_backend_sched_alloc_graph(m->sched, gf)) return false;
    std::map<std::string, int> cpu, gpu;
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        const ggml_op op = node->op;
        if (op == GGML_OP_NONE || op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE ||
            op == GGML_OP_TRANSPOSE) {
            continue;  // no kernel runs for these
        }
        ggml_backend_t b = ggml_backend_sched_get_tensor_backend(m->sched, node);
        (b == m->backend ? gpu : cpu)[ggml_op_desc(node)]++;
    }
    auto count = [](const std::map<std::string, int> & map, const char * op) {
        auto it = map.find(op);
        return it == map.end() ? 0 : it->second;
    };
    printf("PLACEMENT n=%d: %d nodes, %d splits on %s;", n, ggml_graph_n_nodes(gf),
           ggml_backend_sched_get_n_splits(m->sched), ggml_backend_name(m->backend));
    printf(" GATED_DELTA_NET gpu %d cpu %d, SSM_CONV gpu %d cpu %d, CPU nodes:", count(gpu, "GATED_DELTA_NET"),
           count(cpu, "GATED_DELTA_NET"), count(gpu, "SSM_CONV"), count(cpu, "SSM_CONV"));
    for (auto & [op, k] : cpu) printf(" %s x%d", op.c_str(), k);
    printf(cpu.empty() ? " none\n" : "\n");
    ggml_backend_sched_reset(m->sched);
    return cpu.empty() || m->backend == m->cpu_backend;
}

static int sample_run(FlashLM * m, const Call & call, FlashRecipe r, int limit, uint64_t seed, std::vector<int> & got,
                      double * seconds) {
    int first, count;
    flash_output_range(r, m->n_vocab, &first, &count);
    std::vector<float> logits(count);
    std::vector<int>   ids   = call.prompt;
    std::vector<int>   stage = call.history;
    ids.insert(ids.end(), stage.begin(), stage.end());
    std::mt19937_64   random(seed);
    FlashDistribution d;
    Timer             timer;
    flash_lm_reset(m);
    if (!flash_lm_decode(m, ids.data(), (int) ids.size(), first, count, logits.data())) return -1;
    for (int k = 0; k < limit; k++) {
        flash_distribution(m->n_vocab, r, logits.data(), first, count, stage, d);
        const int token = flash_pick(d, flash_uniform(random));
        if (std::find(r.stops.begin(), r.stops.end(), token) != r.stops.end()) break;
        got.push_back(token);
        stage.push_back(token);
        if (!flash_lm_decode(m, &token, 1, first, count, logits.data())) return -1;
    }
    *seconds = timer.ms() / 1000.0;
    return (int) got.size();
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: flash-lm-probe <lm.gguf> <fixtures dir> [--ctx N] [--skip-logits]\n");
        return 2;
    }
    const std::string dir = argv[2];
    int               ctx = 8192;
    bool              skip_logits = false;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = atoi(argv[++i]);
        if (!strcmp(argv[i], "--skip-logits")) skip_logits = true;
    }

    yyjson_doc * doc = yyjson_read_file((dir + "/song/lm.json").c_str(), 0, nullptr, nullptr);
    if (!doc) {
        fprintf(stderr, "cannot read %s/song/lm.json\n", dir.c_str());
        return 2;
    }
    yyjson_val *      root = yyjson_doc_get_root(doc);
    std::vector<Call> calls;
    size_t            i, n;
    yyjson_val *      c;
    yyjson_arr_foreach(yyjson_obj_get(root, "sampling_calls"), i, n, c) {
        Call call;
        call.stage     = yyjson_get_str(yyjson_obj_get(c, "stage"));
        call.prompt    = ints(yyjson_obj_get(c, "prompt_ids"));
        call.history   = ints(yyjson_obj_get(c, "history_ids"));
        call.generated = ints(yyjson_obj_get(c, "generated_ids"));
        call.seed      = yyjson_get_uint(yyjson_obj_get(c, "seed"));
        yyjson_val * r = yyjson_obj_get(c, "recipe");
        call.recipe.temperature = yyjson_get_num(yyjson_obj_get(r, "temperature"));
        call.recipe.top_k       = (int) yyjson_get_int(yyjson_obj_get(r, "top_k"));
        call.recipe.top_p       = yyjson_get_num(yyjson_obj_get(r, "top_p"));
        call.recipe.penalty     = yyjson_get_num(yyjson_obj_get(r, "penalty"));
        call.recipe.window      = (int) yyjson_get_int(yyjson_obj_get(r, "window"));
        calls.push_back(call);
    }
    const double oracle_tps = yyjson_get_num(yyjson_obj_get(root, "music_tokens_per_second"));
    std::map<std::string, std::vector<int>> greedy;
    yyjson_val * gv = yyjson_obj_get(root, "greedy");
    for (const char * s : { "plan", "abc", "music" }) {
        greedy[s] = ints(yyjson_obj_get(yyjson_obj_get(gv, s), "generated_ids"));
    }
    yyjson_doc_free(doc);

    std::vector<Rows> depths[4];
    for (int d = 1; d <= 3; d++) {
        depths[d] = read_depth(dir, d, calls);
        if (depths[d].size() != calls.size()) {
            fprintf(stderr, "cannot read the depth %d trace\n", d);
            return 2;
        }
    }
    bool pass = true;

    // sampler replay: the oracle's logits row, recipe and draw give its token
    {
        long rows = 0, same = 0;
        for (int d = 1; d <= 3; d++) {
            for (size_t k = 0; k < calls.size(); k++) {
                const Rows & r = depths[d][k];
                FILE *       f = fopen(r.file.c_str(), "rb");
                if (!f) return 2;
                std::vector<float> row(r.width);
                std::vector<int>   stage = calls[k].history;
                FlashDistribution  dist;
                for (size_t j = 0; j < r.forced.size(); j++) {
                    if (fread(row.data(), sizeof(float), r.width, f) != (size_t) r.width) return 2;
                    flash_distribution(280845, calls[k].recipe, row.data(), r.first, r.width, stage, dist);
                    const int token = flash_pick(dist, r.uniform[j]);
                    rows++;
                    if (token == r.replay[j]) {
                        same++;
                    } else if (rows - same <= 5) {
                        printf("  replay d%d call %zu row %zu: ours %d, oracle %d\n", d, k, j, token, r.replay[j]);
                    }
                    stage.push_back(r.forced[j]);
                }
                fclose(f);
            }
        }
        printf("SAMPLER replay: %s  %ld / %ld rows\n", same == rows ? "PASS" : "FAIL", same, rows);
        pass &= same == rows;
    }

    FlashLM m;
    if (!flash_lm_load(&m, argv[1], ctx, 2)) return 2;

    pass &= placement(&m, 512);
    pass &= placement(&m, 1);

    if (!skip_logits) {
        for (int d : { 2, 1, 3 }) {
            flash_lm_reset(&m);
            if (!flash_lm_set_visits(&m, d)) return 1;
            std::map<std::string, Tally> tally;
            Timer                        timer;
            if (!teacher_forced(&m, calls, depths[d], tally, d)) {
                printf("LOGITS d%d: FAIL (run error)\n", d);
                pass = false;
                continue;
            }
            pass &= report(tally, d, 99.5);
            if (d == 2 && tally["music"].positions < 2000) {
                printf("LOGITS d2: FAIL  %ld music positions, the gate needs 2,000\n", tally["music"].positions);
                pass = false;
            }
            fprintf(stderr, "[Probe] depth %d replay took %.1f s\n", d, timer.ms() / 1000.0);
        }
        flash_lm_reset(&m);
        if (!flash_lm_set_visits(&m, 2)) return 1;
    }

    // greedy: first 48 tokens per stage from the stage's first prompt
    for (const char * s : { "plan", "abc", "music" }) {
        size_t k = 0;
        while (calls[k].stage != s) k++;
        Call        probe = calls[k];
        probe.history.clear();
        FlashRecipe r = probe.recipe;
        r.top_k = 1, r.top_p = 1.0, r.penalty = 1.0;
        std::vector<int> got;
        double           sec;
        if (sample_run(&m, probe, r, 48, probe.seed, got, &sec) < 0) return 1;
        size_t same = 0;
        while (same < got.size() && same < greedy[s].size() && got[same] == greedy[s][same]) same++;
        const bool ok = greedy[s].size() == 48 && got == greedy[s];
        printf("GREEDY %-5s: %s  %zu / %zu tokens equal\n", s, ok ? "PASS" : "FAIL", same, greedy[s].size());
        pass &= ok;
    }

    // music-stage speed: the oracle's music call with its full recipe and seed, until a stop
    {
        size_t k = 0;
        while (calls[k].stage != "music") k++;
        const int        room = ctx - (int) (calls[k].prompt.size() + calls[k].history.size());
        std::vector<int> got;
        double           sec = 0;
        const int        produced = sample_run(&m, calls[k], calls[k].recipe, room, calls[k].seed, got, &sec);
        if (produced < 0) return 1;
        printf("SPEED music: %d tokens in %.2f s = %.1f tokens/s (fixture capture on its own GPU: %.1f)\n", produced,
               sec, produced / sec, oracle_tps);
    }

    flash_lm_free(&m);
    printf("FLASH LM PROBE: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
