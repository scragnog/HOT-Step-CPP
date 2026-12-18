// hissy-filter: run the Hissyfilter post-filter on one audio file (the parity tool and the
// ace-server /hissyfilter route share hissy_run()).
//
//   hissy-filter IN OUT --model flash-hissyfilter-f16.gguf [--strength 1.0] [--chunk 10]
//
// Writes a float WAV at the input's rate and prints one JSON line: chunks, graph splits, CPU nodes,
// compute buffer, peaks before and after, and wall time.

#include "../src/audio-io.h"
#include "../src/post/hissyfilter.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    const char * in = nullptr, * out = nullptr, * model = nullptr;
    float        strength = 1.0f, chunk = 10.0f;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--strength") && i + 1 < argc) strength = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--chunk") && i + 1 < argc) chunk = (float) atof(argv[++i]);
        else if (!in) in = argv[i];
        else if (!out) out = argv[i];
        else {
            fprintf(stderr, "unexpected argument %s\n", argv[i]);
            return 2;
        }
    }
    if (!in || !out || !model) {
        fprintf(stderr, "usage: hissy-filter IN OUT --model FILE [--strength S] [--chunk SECONDS]\n");
        return 2;
    }
    int     n = 0, sr = 0;
    float * planar = audio_read(in, &n, &sr);
    if (!planar || n <= 0) {
        fprintf(stderr, "cannot read %s\n", in);
        return 1;
    }
    std::vector<float> filtered;
    HissyReport        report;
    std::string        err;
    const bool         ok = hissy_run(model, planar, n, sr, strength, filtered, report, err, chunk);
    free(planar);
    if (!ok) {
        fprintf(stderr, "hissy-filter: %s\n", err.c_str());
        return 1;
    }
    if (!audio_write_wav(out, filtered.data(), n, sr, WAV_F32)) {
        fprintf(stderr, "cannot write %s\n", out);
        return 1;
    }
    printf("{\"samples\":%d,\"rate\":%d,\"strength\":%g,\"chunk\":%g,\"chunks\":%d,\"splits\":%d,\"cpu_nodes\":%d,"
           "\"compute_mb\":%.1f,\"peak_in\":%.6f,\"peak_out\":%.6f,\"seconds\":%.3f}\n",
           n, sr, strength, chunk, report.chunks, report.splits, report.cpu_nodes, report.compute_bytes / 1048576.0,
           report.peak_in, report.peak_out, report.seconds);
    return 0;
}
