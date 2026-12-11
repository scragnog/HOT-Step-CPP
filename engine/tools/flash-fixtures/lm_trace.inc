// Capture command for tools/acemusic-lm.cpp at dd00bae. The upstream sampler
// provides the replay token, while the recorded stream advances the model.
static void trace_logits(Engine & e, const Recipe & r, std::vector<llama_token> ids,
                         const std::vector<llama_token> & forced) {
    int first = 0;
    int end = e.n_vocab;
    if (r.allow_first >= 0) {
        first = r.allow_first;
        end = r.allow_last + 1;
        for (auto id : r.stops) {
            first = std::min(first, id);
            end = std::max(end, id + 1);
        }
    } else if (r.block_first >= 0 && r.block_last == e.n_vocab - 1) {
        end = r.block_first;
    }

    set_output_range(e, r);
    std::vector<llama_token> history(ids.end() - r.history, ids.end());
    std::mt19937_64 random(r.seed);
    Distribution choices;

    say("trace %d %d %zu\n", first, end - first, forced.size());
    for (auto token : forced) {
        const float * logits = decode_prompt(e, ids);
        distribution(e, r, logits, history, choices);
        const double uniform = static_cast<double>(random() >> 11) * (1.0 / 9007199254740992.0);
        say("row %.17g %d\n", uniform, pick(choices, uniform));
        fwrite(logits + first, sizeof(float), end - first, g_out);
        ids.push_back(token);
        history.push_back(token);
    }
    say("end trace\n");
}
