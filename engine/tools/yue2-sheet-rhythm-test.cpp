// yue2-sheet-rhythm-test.cpp -- GH #413. A rhythm eighth position outside the
// current meter (4/4 -> 3/4 with eighth 8) must not kill the song on the
// repair path (default): the row is dropped, counted, and ABC is produced.
// With drop_bad_rhythm=false (`--no-repair`) the reference failure stays.
// Header-only, no model or GPU.

#include "yue2/sheetsage-pipeline.h"

#include <cstdio>

static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { printf("FAIL: %s\n", m); g_fail++; } else printf("PASS: %s\n", m); } while (0)

static Yue2SheetEvent rhythm(double t, int num, int den, int eighth) {
    Yue2SheetEvent e;
    e.time = t;
    e.has_rhythm = true;
    if (num) { e.rhythm_has_meter = true; e.rhythm_meter_num = num; e.rhythm_meter_den = den; }
    e.rhythm_has_eighth = true;
    e.rhythm_eighth = eighth;
    return e;
}

int main() {
    std::vector<Yue2SheetEvent> ev;
    Yue2SheetEvent key;
    key.time = 0.0; key.has_key = true; key.key = "C:major";
    ev.push_back(key);
    Yue2SheetEvent note;
    note.time = 0.0; note.has_melody = true;
    Yue2SheetMelodyNote n; n.pitch = 60; n.track = 0; n.has_end_time = true; n.end_time = 1.0;
    note.melody.push_back(n);
    ev.push_back(note);
    // 4/4: beats 1-4, then 3/4: beats 1-3 plus one eighth-8 row that is outside 3/4.
    for (int i = 0; i < 4; ++i) ev.push_back(rhythm(0.5 * i, i == 0 ? 4 : 0, 4, 2 * i));
    for (int i = 0; i < 3; ++i) ev.push_back(rhythm(2.0 + 0.5 * i, i == 0 ? 3 : 0, 4, 2 * i));
    ev.push_back(rhythm(3.5, 0, 4, 8));
    const double duration = 4.0;

    using namespace yue2_sheet_pipeline_detail;
    NotationInputs strict = build_notation_inputs(ev, duration, false);
    CHECK(!strict.ok && strict.error == "Eighth position 8 is outside meter (3, 4)",
          "no-repair path: bad row still fails with the reference text");

    NotationInputs lax = build_notation_inputs(ev, duration, true);
    CHECK(lax.ok && lax.dropped_rhythm == 1, "repair path: 1 bad row dropped and counted");
    if (lax.ok) {
        Yue2SheetAbcResult r = yue2_sheet_notation_generate(lax.melody_midi_bytes, lax.beat_rows, lax.chord_rows,
                                                            lax.key_rows, lax.structure_rows, true);
        CHECK(r.ok && !r.abc.empty(), "repair path: ABC is produced");
        if (!r.ok) printf("  abc error: %s\n", r.error.c_str());
    }

    std::vector<Yue2SheetEvent> bad = { rhythm(0.0, 4, 4, 8), key };
    NotationInputs allbad = build_notation_inputs(bad, duration, true);
    CHECK(!allbad.ok && allbad.error == "Eighth position 8 is outside meter (4, 4)",
          "only bad rows: still fails even with dropping on");

    printf("%s\n", g_fail ? "SOME FAILED" : "ALL PASS");
    return g_fail ? 1 : 0;
}
