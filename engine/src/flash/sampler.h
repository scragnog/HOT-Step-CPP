#pragma once
// Flash LM sampler. distribution() and pick() are copied from ACE Music v1 Flash
// (src/cpp/tools/acemusic-lm.cpp at dd00bae, Copyright ACE Music, Apache-2.0),
// changed only to read a logits window that starts at token `first`.
// The uniform draw is derived from mt19937_64 bits here, so one seed gives one
// song on every standard library.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <random>
#include <utility>
#include <vector>

struct FlashRecipe {
    int              top_k = 0, window = 0;
    double           temperature = 1.0, top_p = 1.0, penalty = 1.0;
    int              allow_first = -1, allow_last = -1, block_first = -1, block_last = -1;
    std::vector<int> stops;
};

struct FlashChoice {
    int    token;
    double p;
};

typedef std::vector<FlashChoice> FlashDistribution;

// The head rows a stage scores: the music stage is its tokens and the end tokens just
// below them; a text stage is everything below the blocked range.
static void flash_output_range(const FlashRecipe & r, int n_vocab, int * first, int * count) {
    *first = 0;
    *count = n_vocab;
    if (r.allow_first >= 0) {
        int low = r.allow_first, high = r.allow_last;
        for (int id : r.stops) {
            low  = std::min(low, id);
            high = std::max(high, id);
        }
        *first = low;
        *count = high - low + 1;
    } else if (r.block_first >= 0 && r.block_last == n_vocab - 1) {
        *count = r.block_first;
    }
}

// The stage's distribution for one position: the kept tokens, most likely first, with
// probabilities that sum to one. `logits` holds tokens [first, first + count); `stage`
// holds the stage's tokens so far.
static void flash_distribution(int                      n_vocab,
                               const FlashRecipe &      r,
                               const float *            logits,
                               int                      first,
                               int                      count,
                               const std::vector<int> & stage,
                               FlashDistribution &      out) {
    auto logit = [&](int id) { return logits[id - first]; };
    std::vector<std::pair<int, float>> penalized;
    if (r.window > 0 && r.penalty != 1.0) {
        const size_t from = stage.size() > (size_t) r.window ? stage.size() - r.window : 0;
        for (size_t i = from; i < stage.size(); i++) {
            const int id = stage[i];
            if (id < first || id >= first + count) {
                continue;  // never offered below
            }
            if (std::find_if(penalized.begin(), penalized.end(), [&](auto & entry) { return entry.first == id; }) ==
                penalized.end()) {
                const double factor = std::pow(r.penalty, (double) std::count(stage.begin() + from, stage.end(), id));
                penalized.emplace_back(id, (float) (logit(id) < 0 ? logit(id) * factor : logit(id) / factor));
            }
        }
    }
    const int                          top_k = r.top_k > 0 ? r.top_k : n_vocab;
    std::vector<std::pair<float, int>> heap;
    heap.reserve((size_t) top_k + 1);
    auto offer = [&](int id) {
        float value = logit(id);
        if ((int) heap.size() == top_k && value <= heap.front().first) {
            return;
        }
        for (auto & entry : penalized) {
            if (entry.first == id) {
                value = entry.second;
            }
        }
        if ((int) heap.size() < top_k) {
            heap.emplace_back(value, id);
            std::push_heap(heap.begin(), heap.end(), std::greater<>());
        } else if (value > heap.front().first) {
            std::pop_heap(heap.begin(), heap.end(), std::greater<>());
            heap.back() = { value, id };
            std::push_heap(heap.begin(), heap.end(), std::greater<>());
        }
    };
    if (r.allow_first >= 0) {
        for (int id = r.allow_first; id <= r.allow_last; id++) {
            offer(id);
        }
        for (int id : r.stops) {
            offer(id);
        }
    } else {
        const int blocked = r.block_first >= 0 ? r.block_first : n_vocab;
        for (int id = 0; id < blocked; id++) {
            offer(id);
        }
        for (int id = r.block_first >= 0 ? r.block_last + 1 : n_vocab; id < n_vocab; id++) {
            offer(id);
        }
    }
    std::sort(heap.begin(), heap.end(), std::greater<>());
    out.clear();
    double total = 0;
    for (auto & entry : heap) {
        out.push_back({ entry.second, std::exp(((double) entry.first - heap[0].first) / r.temperature) });
        total += out.back().p;
    }
    double kept = 0;
    size_t size = 0;
    while (size < out.size() && kept < r.top_p * total) {
        kept += out[size++].p;
    }
    out.resize(size);
    for (auto & choice : out) {
        choice.p /= kept;
    }
}

// The token at `point` of the distribution's cumulative probability, 0 <= point < 1.
static int flash_pick(const FlashDistribution & d, double point) {
    for (auto & choice : d) {
        point -= choice.p;
        if (point < 0) {
            return choice.token;
        }
    }
    return d.back().token;
}

// [0, 1) from the top 53 bits of one mt19937_64 draw.
static double flash_uniform(std::mt19937_64 & random) {
    return (double) (random() >> 11) * (1.0 / 9007199254740992.0);
}
