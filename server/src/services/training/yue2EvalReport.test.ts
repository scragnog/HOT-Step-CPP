import test from 'node:test';
import assert from 'node:assert/strict';
import {
  analyzeEval, bootstrapCI, buildStudy, gateReasons, hashPanel, lcsContiguousLen, leakageHits, pinnedFields,
  plannedRenders, renderId, renderMarkdown, seedFor, validatePanel, wavStats,
  type EvalArm, type EvalManifest, type EvalPanel, type EvalPrimary, type RenderRow, type ScoresFile,
} from './yue2EvalReport.js';

function makePanel(n: number): EvalPanel {
  const families = ['target', 'target', 'target', 'adjacent', 'control'] as const;
  return {
    id: 'test-panel',
    tracks: Array.from({ length: n }, (_, i) => ({
      id: `t${String(i + 1).padStart(2, '0')}`,
      title: `Original Track ${i + 1}`,
      family: families[i % families.length]!,
      caption: `English pop rock style ${i + 1}`,
      lyrics: `[Verse]\nLine one of song ${i + 1}\nLine two`,
    })),
  };
}

function makeManifest(overrides: Partial<EvalManifest> = {}): EvalManifest {
  const panel = overrides.panel ?? makePanel(10);
  const arms: EvalArm[] = overrides.arms ?? [
    { id: 'base-a', label: 'Base A', kind: 'base' },
    { id: 'base-b', label: 'Base B', kind: 'base' },
  ];
  const takes = overrides.takes ?? 2;
  const seedBase = overrides.seedBase ?? 1000;
  const primary: EvalPrimary = overrides.primary ?? { arm: 'base-b', reference: 'base-a' };
  const tracks = overrides.panelTrackIds ?? panel.tracks.map(t => t.id);
  const seeds: Record<string, number> = {};
  arms.forEach((arm, ai) => panel.tracks.forEach((track, ti) => {
    if (!tracks.includes(track.id)) return;
    for (let take = 1; take <= takes; take++) seeds[renderId(arm.id, track.id, take)] = seedFor(seedBase, ti, ai, take);
  }));
  const base: Omit<EvalManifest, 'pinnedHash'> = {
    format: 1, id: 'test-eval', title: 'Test eval', createdAt: '2026-12-16T00:00:00.000Z',
    engineCommit: 'abc1234', panel, panelHash: hashPanel(panel), panelTrackIds: tracks,
    arms, takes, seedBase, seeds, mode: 'noise-floor', primary, models: {}, params: {},
    ...overrides,
  };
  return { ...base, pinnedHash: pinnedFields(base) };
}

function passingRows(manifest: EvalManifest): RenderRow[] {
  return plannedRenders(manifest).map(p => ({
    id: p.id, arm: p.arm, trackId: p.trackId, family: p.family, take: p.take, seed: p.seed,
    file: `renders/${p.id}.wav`, durationSec: 40, peak: 0.8, rms: 0.2, clippedSamples: 0, silent: false,
    gateFailures: [], ar_kl: null, nar_drift: null,
  }));
}

function fullScore(value: number | Partial<Record<string, number>>): Record<string, number> {
  const base = { voice: 3, writing: 3, sound: 3, diction: 3, audio: 3, coherence: 3 };
  return typeof value === 'number' ? Object.fromEntries(Object.keys(base).map(k => [k, value])) : { ...base, ...value };
}

function scoresFor(manifest: EvalManifest, score: (rowId: string, arm: string, trackId: string) => Record<string, number>): ScoresFile {
  const scores: Record<string, Record<string, number>> = {};
  for (const p of plannedRenders(manifest)) scores[p.id] = score(p.id, p.arm, p.trackId);
  return { scores };
}

function wavBytes(samples: number[], sampleRate = 8000, channels = 1): Uint8Array {
  const data = Buffer.alloc(samples.length * 2);
  samples.forEach((s, i) => data.writeInt16LE(Math.max(-32768, Math.min(32767, Math.round(s * 32768))), i * 2));
  const buf = Buffer.alloc(44 + data.length);
  buf.write('RIFF', 0);
  buf.writeUInt32LE(36 + data.length, 4);
  buf.write('WAVE', 8);
  buf.write('fmt ', 12);
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(channels, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * channels * 2, 28);
  buf.writeUInt16LE(channels * 2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36);
  buf.writeUInt32LE(data.length, 40);
  data.copy(buf, 44);
  return buf;
}

test('panel validation requires ids, prompts and three families', () => {
  const good = makePanel(10);
  assert.deepEqual(validatePanel(good).errors, []);
  assert.deepEqual(validatePanel(good).warnings, []);

  const bad = makePanel(4);
  bad.tracks[1]!.id = bad.tracks[0]!.id;
  bad.tracks[2]!.caption = '';
  bad.tracks[3]!.family = 'other' as never;
  const errors = validatePanel(bad).errors;
  assert.ok(errors.some(e => /duplicate id/.test(e)));
  assert.ok(errors.some(e => /caption is required/.test(e)));
  assert.ok(errors.some(e => /family must be/.test(e)));
  assert.ok(errors.some(e => /panel has 4 tracks/.test(validatePanel(makePanel(4)).warnings!.join(' '))));
});

test('leakage hits match abbreviated training ids and ignore original titles', () => {
  const panel: EvalPanel = {
    id: 'p',
    tracks: [
      { id: 't1', title: 'Carnival', family: 'target', caption: 'c', lyrics: 'l' },
      { id: 't2', title: 'Beauty And A Freak', family: 'target', caption: 'c', lyrics: 'l' },
      { id: 't3', title: 'New Dawn', family: 'control', caption: 'c', lyrics: 'l' },
    ],
  };
  const training = [
    'John Michael Howell  - Carnival [OFFICIAL LYRIC VIDEO].wav',
    'Beauty And A Freak.wav',
    'John Michael Howell - 100 Years [OFFICIAL LYRIC VIDEO].wav',
  ];
  const hits = leakageHits(panel, training);
  assert.deepEqual(hits.map(h => h.trackId), ['t1', 't2']);
  assert.equal(leakageHits({ id: 'p', tracks: [panel.tracks[2]!] }, training).length, 0);
});

test('WAV stats and T0 gates measure duration, peak, silence and clipping', () => {
  const normal = wavStats(wavBytes(Array.from({ length: 8000 }, (_, i) => Math.sin(i / 10) * 0.5)));
  assert.equal(normal.sampleRate, 8000);
  assert.equal(normal.channels, 1);
  assert.ok(Math.abs(normal.durationSec - 1) < 1e-9);
  assert.ok(normal.peak > 0.45 && normal.peak <= 0.51);
  assert.equal(normal.clippedSamples, 0);
  assert.equal(normal.silent, false);
  assert.deepEqual(gateReasons(normal, { minDurationSec: 0.5, maxDurationSec: 2 }), []);
  assert.ok(gateReasons(normal, { minDurationSec: 2 }).some(r => /too short/.test(r)));

  const clipped = wavStats(wavBytes([1, -1, 0, 0]));
  assert.equal(clipped.clippedSamples, 2);
  assert.ok(gateReasons(clipped, { minDurationSec: 0 }).some(r => /clipped/.test(r)));

  const silent = wavStats(wavBytes(new Array(100).fill(0)));
  assert.equal(silent.silent, true);
  assert.ok(gateReasons(silent, { minDurationSec: 0 }).some(r => /silent/.test(r)));

  const stereo = wavStats(wavBytes(new Array(100).fill(0.25), 8000, 2));
  assert.equal(stereo.channels, 2);
  assert.equal(stereo.frames, 50);
  assert.throws(() => wavStats(new Uint8Array(16)), /RIFF\/WAVE/);
});

test('bootstrap CI is deterministic and widens with spread', () => {
  const flat = bootstrapCI([0, 0, 0, 0], { resamples: 500, seed: 7 });
  assert.deepEqual(flat, { mean: 0, lo: 0, hi: 0, n: 4 });

  const a = bootstrapCI([-1, -0.5, 0.5, 1], { resamples: 2000, seed: 42 });
  const b = bootstrapCI([-1, -0.5, 0.5, 1], { resamples: 2000, seed: 42 });
  assert.deepEqual(a, b);
  assert.ok(a.lo <= 0 && a.hi >= 0);
  assert.ok(a.lo < a.mean && a.hi > a.mean);

  const positive = bootstrapCI([0.6, 0.7, 0.8, 0.75, 0.9], { resamples: 2000, seed: 1 });
  assert.ok(positive.lo > 0.5);
});

test('noise-floor mode passes a base-vs-base panel whose CI contains zero', () => {
  const manifest = makeManifest();
  const rows = passingRows(manifest);
  const jitter = [-0.2, 0.2, 0.1, -0.1];
  const scores = scoresFor(manifest, (_id, arm, trackId) => {
    const idx = (Number(trackId.slice(1)) - 1) % jitter.length;
    const v = 3 + (arm === 'base-b' ? jitter[idx]! : 0);
    return fullScore(v);
  });
  const analysis = analyzeEval({ manifest, rows, scores });
  assert.equal(analysis.status, 'pass');
  assert.equal(analysis.gates.passed, true);
  assert.equal(analysis.comparison?.tracks, 10);
  assert.ok(analysis.comparison!.likeness.lo <= 0 && analysis.comparison!.likeness.hi >= 0);
  assert.match(analysis.verdict.summary, /^Pass:/);
  const md = renderMarkdown(analysis, manifest);
  assert.match(md, /Paired delta and interval/);
  assert.match(md, /likeness/);
});

test('noise-floor mode fails when one arm is clearly higher', () => {
  const manifest = makeManifest();
  const rows = passingRows(manifest);
  const scores = scoresFor(manifest, (id, arm) => fullScore(arm === 'base-b' ? 4 : 3));
  const analysis = analyzeEval({ manifest, rows, scores });
  assert.equal(analysis.status, 'fail');
  assert.ok(analysis.comparison!.likeness.mean > 0.9);
  assert.ok(analysis.comparison!.likeness.lo > 0);
});

test('superiority mode needs +0.5 likeness with CI above zero and a quality guardrail', () => {
  const arms: EvalArm[] = [
    { id: 'base', label: 'Base', kind: 'base' },
    { id: 'joint', label: 'Joint', kind: 'adapter' },
  ];
  const primary: EvalPrimary = { arm: 'joint', reference: 'base', minDelta: 0.5, maxQualityDrop: 0.3 };
  const manifest = makeManifest({ arms, primary, mode: 'superiority', takes: 2 });
  const rows = passingRows(manifest);
  const improvement = [0.7, 0.8, 0.9, 0.8];
  const good = scoresFor(manifest, (id, arm, trackId) => {
    if (arm === 'base') return fullScore(3);
    const v = 3 + improvement[(Number(trackId.slice(1)) - 1) % improvement.length]!;
    return fullScore(v);
  });
  const pass = analyzeEval({ manifest, rows, scores: good });
  assert.equal(pass.status, 'pass');

  const qualityDrop = scoresFor(manifest, (id, arm, trackId) => {
    if (arm === 'base') return fullScore(3);
    const v = 3 + improvement[(Number(trackId.slice(1)) - 1) % improvement.length]!;
    return { voice: v, writing: v, sound: v, diction: 2, audio: 2, coherence: 2 };
  });
  const fail = analyzeEval({ manifest, rows, scores: qualityDrop });
  assert.equal(fail.status, 'not-demonstrated');
  assert.match(fail.verdict.summary, /^Not demonstrated:/);
});

test('missing renders, missing scores and T0 failures gate before scoring', () => {
  const manifest = makeManifest();
  const rows = passingRows(manifest);
  const scores = scoresFor(manifest, () => fullScore(3));

  const missingRow = analyzeEval({ manifest, rows: rows.slice(1), scores });
  assert.equal(missingRow.status, 'fail');
  assert.equal(missingRow.coverage.missing.length, 1);

  const incomplete = analyzeEval({ manifest, rows, scores: null });
  assert.equal(incomplete.status, 'incomplete');
  assert.equal(incomplete.coverage.scored, 0);

  const partial = scoresFor(manifest, () => fullScore(3));
  delete partial.scores![rows[0]!.id];
  const partialAnalysis = analyzeEval({ manifest, rows, scores: partial });
  assert.equal(partialAnalysis.status, 'incomplete');
  assert.deepEqual(partialAnalysis.coverage.incompleteScores, [rows[0]!.id]);

  const clippedRows = rows.map((r, i) => i === 0 ? { ...r, gateFailures: ['clipped (12 samples at full scale)'] } : r);
  const clipped = analyzeEval({ manifest, rows: clippedRows, scores });
  assert.equal(clipped.status, 'fail');
  assert.equal(clipped.gates.passed, false);
});

test('lcsContiguousLen finds the longest contiguous shared code run', () => {
  assert.equal(lcsContiguousLen([1, 2, 3, 4, 5], [9, 2, 3, 4, 8]), 3);
  assert.equal(lcsContiguousLen([], [1, 2]), 0);
  assert.equal(lcsContiguousLen([7, 7, 7, 7], [7, 7, 7, 7, 7]), 4);
  assert.equal(lcsContiguousLen([1, 2, 1, 2, 1], [1, 2, 1, 2, 1]), 5);
  assert.equal(lcsContiguousLen([1, 9, 2], [3, 4]), 0);
});

test('memorisation check flags a replaying render and passes a clean one', () => {
  const manifest = makeManifest();
  const rows = passingRows(manifest);
  const scores = scoresFor(manifest, () => fullScore(3));
  const train = [{ id: 'train-song', codes: Array.from({ length: 400 }, (_, i) => i + 1) }];
  const cleanCodes: Record<string, number[]> = {};
  for (const p of plannedRenders(manifest)) {
    cleanCodes[p.id] = [90000, 90001, 1, 2, 3, ...Array.from({ length: 100 }, (_, i) => 50000 + i)];
  }
  const clean = analyzeEval({ manifest, rows, scores, trainingCodes: train, codesById: cleanCodes });
  assert.equal(clean.memorization.checked, true);
  assert.equal(clean.memorization.checkedRenders, rows.length);
  assert.equal(clean.memorization.flag, 'ok');
  assert.equal(clean.status, 'pass');
  assert.match(renderMarkdown(clean, manifest), /## Memorisation/);

  const replay = plannedRenders(manifest)[0]!.id;
  const replayCodes = { ...cleanCodes, [replay]: Array.from({ length: 500 }, (_, i) => i + 1) };
  const bad = analyzeEval({ manifest, rows, scores, trainingCodes: train, codesById: replayCodes });
  assert.equal(bad.memorization.flag, 'critical');
  assert.equal(bad.status, 'fail');
  assert.match(bad.verdict.summary, /replay a contiguous training code run/);
  assert.equal(bad.memorization.hits[0]!.id, replay);
  assert.equal(bad.memorization.hits[0]!.matchId, 'train-song');
  assert.equal(bad.memorization.hits[0]!.seconds, 16);
  assert.ok(bad.memorization.arms.some(a => a.flagged === 1));

  const unchecked = analyzeEval({ manifest, rows, scores });
  assert.equal(unchecked.memorization.checked, false);
  assert.equal(unchecked.memorization.flag, 'unchecked');
  assert.match(renderMarkdown(unchecked, manifest), /Not checked/);
});

test('study blind hides arm names and keeps one shuffled group per track', () => {
  const manifest = makeManifest();
  const study = buildStudy(manifest);
  const planned = plannedRenders(manifest);
  assert.equal(study.tracks.length, planned.length);
  assert.equal(new Set(study.tracks.map(t => t.id)).size, planned.length);
  assert.equal(study.tracks.filter(t => /base|arm/i.test(t.label + ' ' + (t.sublabel ?? ''))).length, 0);
  for (const track of manifest.panel.tracks) {
    const mine = study.tracks.filter(t => t.id.includes(`__${track.id}__`));
    assert.equal(mine.length, manifest.arms.length * manifest.takes);
    assert.equal(new Set(mine.map(t => t.label)).size, mine.length);
  }
  assert.deepEqual(buildStudy(manifest), study, 'blinding order is deterministic');
});
