// yue2-sheet-octave-test.cpp -- SheetSage2-Refined writes the sung line (track 0)
// one octave low; the pipeline lifts it by +12 after stitching. Pins that shift:
// track 0 goes up an octave, track 1 is untouched, and a note that would pass
// MIDI 127 is left alone. Also pins the optional register gate: a window whose
// track-0 median is already at/above MIDI 60 keeps the model's octave. Header-only,
// no model, no GPU.

#include "yue2/sheetsage-pipeline.h"

#include <cstdio>
#include <initializer_list>
#include <vector>

static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { printf("FAIL: %s\n", m); g_fail++; } else printf("PASS: %s\n", m); } while (0)

static Yue2SheetMelodyNote note(int pitch, int track) {
    Yue2SheetMelodyNote n;
    n.pitch = pitch;
    n.track = track;
    return n;
}

int main() {
    Yue2SheetEvent a;
    a.has_melody = true;
    a.melody.push_back(note(60, 0));   // sung C4 as the model writes it
    a.melody.push_back(note(48, 1));   // played line, already in register
    Yue2SheetEvent b;
    b.has_melody = true;
    b.melody.push_back(note(115, 0));  // 115 + 12 == 127, still legal
    b.melody.push_back(note(116, 0));  // 116 + 12 == 128, left alone
    std::vector<Yue2SheetEvent> ev = { a, b };

    yue2_sheet_pipeline_detail::sheetsage_refined_octave_fix(ev);

    printf("track0 60 -> %d, track1 48 -> %d, 115 -> %d, 116 -> %d\n", ev[0].melody[0].pitch, ev[0].melody[1].pitch,
           ev[1].melody[0].pitch, ev[1].melody[1].pitch);
    CHECK(ev[0].melody[0].pitch == 72, "track 0 lifted exactly one octave (60 -> 72)");
    CHECK(ev[0].melody[1].pitch == 48, "track 1 untouched (48 stays 48)");
    CHECK(ev[1].melody[0].pitch == 127, "115 lifts to 127, the last legal pitch");
    CHECK(ev[1].melody[1].pitch == 116, "116 stays 116, a lift would pass MIDI 127");

    // ── register gate (Gap 2): per window, skip the lift when the track-0 median
    // is already at or above the floor (60). Windows: [0,10) low, [10,20) in
    // register, [20,30) median exactly at the floor, [30,40) median just under it.
    {
        std::vector<Yue2SheetWindow> wins(4);
        for (int i = 0; i < 4; i++) {
            wins[i].window_index = i;
            wins[i].accept_start = 10.0 * i;
            wins[i].accept_end   = 10.0 * (i + 1);
        }
        auto ev_at = [](double t, std::initializer_list<int> sung, int played) {
            Yue2SheetEvent e;
            e.time        = t;
            e.has_melody  = true;
            for (int p : sung) e.melody.push_back(note(p, 0));
            e.melody.push_back(note(played, 1));
            return e;
        };
        std::vector<Yue2SheetEvent> g = {
            ev_at(2.0, { 48, 50 }, 40), ev_at(4.0, { 52 }, 41),      // w0 median 50 -> lifted
            ev_at(12.0, { 66, 68 }, 42), ev_at(14.0, { 70 }, 43),    // w1 median 68 -> kept
            ev_at(22.0, { 58 }, 44), ev_at(24.0, { 60 }, 45), ev_at(26.0, { 62 }, 46),  // w2 median 60 -> kept
            ev_at(32.0, { 59, 60 }, 47),                             // w3 median 59.5 -> lifted
        };
        yue2_sheet_pipeline_detail::sheetsage_refined_octave_fix_gated(g, wins);

        printf("gated: w0 48/50/52 -> %d/%d/%d, w1 66/68/70 -> %d/%d/%d, w2 58/60/62 -> %d/%d/%d, w3 59/60 -> %d/%d\n",
               g[0].melody[0].pitch, g[0].melody[1].pitch, g[1].melody[0].pitch, g[2].melody[0].pitch,
               g[2].melody[1].pitch, g[3].melody[0].pitch, g[4].melody[0].pitch, g[5].melody[0].pitch,
               g[6].melody[0].pitch, g[7].melody[0].pitch, g[7].melody[1].pitch);
        CHECK(g[0].melody[0].pitch == 60 && g[0].melody[1].pitch == 62 && g[1].melody[0].pitch == 64,
              "gate: low window (median 50) is lifted a full octave");
        CHECK(g[2].melody[0].pitch == 66 && g[2].melody[1].pitch == 68 && g[3].melody[0].pitch == 70,
              "gate: in-register window (median 68) keeps the model's pitches");
        CHECK(g[4].melody[0].pitch == 58 && g[5].melody[0].pitch == 60 && g[6].melody[0].pitch == 62,
              "gate: median exactly at the floor (60) counts as in register and is kept");
        CHECK(g[7].melody[0].pitch == 71 && g[7].melody[1].pitch == 72,
              "gate: median 59.5 is under the floor and is lifted");
        CHECK(g[0].melody[2].pitch == 40 && g[3].melody[1].pitch == 43 && g[7].melody[2].pitch == 47,
              "gate: track 1 untouched in every window");

        // Flag OFF (the ungated function the pipeline calls by default) still lifts
        // every window, including the in-register one.
        std::vector<Yue2SheetEvent> h = { ev_at(12.0, { 66, 68 }, 42) };
        yue2_sheet_pipeline_detail::sheetsage_refined_octave_fix(h);
        CHECK(h[0].melody[0].pitch == 78 && h[0].melody[1].pitch == 80,
              "flag off: ungated fix still lifts an in-register window (default behaviour unchanged)");

        // No window plan -> the gate has nothing to key on and falls back to the plain lift.
        std::vector<Yue2SheetEvent> k = { ev_at(1.0, { 70 }, 44) };
        yue2_sheet_pipeline_detail::sheetsage_refined_octave_fix_gated(k, {});
        CHECK(k[0].melody[0].pitch == 82, "gate: empty window plan falls back to the plain lift");
    }

    // ── CLI: ace-train yue2-sheet --octave-register-gate [--register-floor N] ──
    // Drives the same parser cmd_yue2_sheet runs, then applies it to the options
    // the transcribe call receives.
    {
        auto parse = [](std::initializer_list<const char *> argv, SheetSageRegisterGateCli & c, int & bad) {
            std::vector<const char *> v(argv);
            bad = 0;
            for (size_t i = 0; i < v.size(); i++) {
                const int r = sheetsage_register_gate_cli_opt(c, v[i], i + 1 < v.size() ? v[i + 1] : nullptr);
                if (r < 0) { bad = 1; return; }
                if (r == 2) i++;
            }
        };

        SheetSageTranscribeOptions def;
        CHECK(!def.octave_register_gate && def.octave_register_floor == 60, "cli: library defaults are gate off, floor 60");

        SheetSageRegisterGateCli c0;
        int bad = 0;
        parse({ "--refined", "--key-mode" }, c0, bad);  // flag absent
        SheetSageTranscribeOptions o0;
        sheetsage_apply_register_gate_cli(o0, c0);
        CHECK(!bad && !o0.octave_register_gate && o0.octave_register_floor == 60 && sheetsage_register_gate_cli_valid(c0),
              "cli: flag absent -> gate false, floor 60, valid");

        SheetSageRegisterGateCli c1;
        parse({ "--octave-register-gate" }, c1, bad);
        SheetSageTranscribeOptions o1;
        sheetsage_apply_register_gate_cli(o1, c1);
        CHECK(!bad && o1.octave_register_gate && o1.octave_register_floor == 60 && sheetsage_register_gate_cli_valid(c1),
              "cli: --octave-register-gate -> gate true, floor stays 60");

        SheetSageRegisterGateCli c2;
        parse({ "--octave-register-gate", "--register-floor", "67" }, c2, bad);
        SheetSageTranscribeOptions o2;
        sheetsage_apply_register_gate_cli(o2, c2);
        CHECK(!bad && o2.octave_register_gate && o2.octave_register_floor == 67, "cli: --register-floor 67 reaches the options");

        // A custom floor changes which window is lifted: median 68 is in register at 60, low at 70.
        {
            std::vector<Yue2SheetWindow> w(1);
            w[0].accept_start = 0.0;
            w[0].accept_end   = 10.0;
            auto ev_at = [](double t, std::initializer_list<int> sung, int played) {
                Yue2SheetEvent e;
                e.time       = t;
                e.has_melody = true;
                for (int p : sung) e.melody.push_back(note(p, 0));
                e.melody.push_back(note(played, 1));
                return e;
            };
            std::vector<Yue2SheetEvent> hi = { ev_at(1.0, { 66, 68, 70 }, 44) };
            std::vector<Yue2SheetEvent> lo = hi;
            yue2_sheet_pipeline_detail::sheetsage_refined_octave_fix_gated(hi, w, o1.octave_register_floor);
            yue2_sheet_pipeline_detail::sheetsage_refined_octave_fix_gated(lo, w, 70);
            printf("floor sweep: floor 60 -> %d/%d/%d, floor 70 -> %d/%d/%d\n", hi[0].melody[0].pitch, hi[0].melody[1].pitch,
                   hi[0].melody[2].pitch, lo[0].melody[0].pitch, lo[0].melody[1].pitch, lo[0].melody[2].pitch);
            CHECK(hi[0].melody[1].pitch == 68 && lo[0].melody[1].pitch == 80, "cli: the floor value decides whether the window is lifted");
        }

        SheetSageRegisterGateCli c3;
        parse({ "--register-floor", "128" }, c3, bad);
        CHECK(bad, "cli: floor 128 is rejected (MIDI range)");
        SheetSageRegisterGateCli c4;
        parse({ "--register-floor", "6x" }, c4, bad);
        CHECK(bad, "cli: non-numeric floor is rejected");
        SheetSageRegisterGateCli c5;
        parse({ "--register-floor" }, c5, bad);
        CHECK(bad, "cli: missing floor value is rejected");
        SheetSageRegisterGateCli c6;
        parse({ "--register-floor", "55" }, c6, bad);
        CHECK(!bad && !sheetsage_register_gate_cli_valid(c6), "cli: --register-floor without the gate is invalid");
        SheetSageRegisterGateCli c7;
        CHECK(sheetsage_register_gate_cli_opt(c7, "--threads", "4") == 0 && !c7.gate, "cli: other options pass through untouched");
    }

    printf("%s\n", g_fail ? "FAILED" : "ALL PASSED");
    return g_fail ? 1 : 0;
}
