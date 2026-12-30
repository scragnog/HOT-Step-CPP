import { test } from 'node:test';
import assert from 'node:assert/strict';
import { releaseYue2RenderLane, coverScoreHealth, jobCover, mapYue2Params, planYue2Jobs, yue2RequestForJob, waitYue2PlanJob, Yue2PlanStuckError, yue2MovesMelody, yue2PlanMode, yue2PreviewAbc, yue2TrackReplayParams, type Yue2PreparedJob } from './generate.js';
import { classifyYue2Score } from './scoreHealth.js';
import { buildYue2LyricSchedule } from './lyricSchedule.js';
import { yue2Seed, yue2SeedPlus } from './client.js';
import type { GenerationJob } from '../../generation/jobTypes.js';
import type { Yue2PersistedSelection } from './index.js';

test('ABC resolution rewrites the actual style tail and records the choice', () => {
  const abc = 'X:1\nQ:1/4=90\nK:C#\nC|';
  const result = mapYue2Params({ caption: 'synths 120 BPM, key of Db major.', lyrics: 'words',
    yue2Abc: abc, bpm: 90, keyScale: 'C# major', yue2MismatchResolution: { side: 'ABC', semitones: 0 } }, pick);
  assert.equal(result.req.style, 'synths 90 BPM, key of C# major.');
  assert.ok(result.notes.some(n => n.includes('ABC mismatch: ABC; transpose 0 semitones; final K:C#, Q:1/4=90')));
  const allowed = mapYue2Params({ caption: 'synths', yue2Abc: abc, bpm: 100, keyScale: 'Db major',
    yue2MismatchResolution: { side: 'mismatch allowed', semitones: 0 } }, pick);
  assert.ok(allowed.notes.some(n => n.includes('mismatch allowed') && n.includes('K:C#') && n.includes('Db major') && n.includes('100 BPM')));
});

test('adapter notes explain missing style template and full caption dropout', async () => {
  const fs = await import('node:fs');
  const os = await import('node:os');
  const path = await import('node:path');
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'yue2-prompt-'));
  const write = (name: string, metadata: Record<string, unknown>) => {
    const header = Buffer.from(JSON.stringify({ __metadata__: metadata }));
    const len = Buffer.alloc(8);
    len.writeBigUInt64LE(BigInt(header.length));
    const file = path.join(dir, `${name}.safetensors`);
    fs.writeFileSync(file, Buffer.concat([len, header]));
    return file;
  };
  const selection = (file: string): Yue2PersistedSelection => ({
    ...pick, adapters: { ar: { path: '', scales }, nar: { path: file, scales } },
  });
  try {
    const legacy = mapYue2Params({ caption: 'soft synths' }, selection(write('legacy', { trigger: 'tt' })));
    assert.ok(legacy.notes.some(n => /records no style_template/.test(n)));
    assert.equal(legacy.req.style, 'Instrumental, tt, soft synths, no vocals, no singing, no choir, no spoken words.');
    const dropout = mapYue2Params({ caption: 'soft synths' }, selection(write('dropout', { trigger: 'tt', style_template: 'upstream', caption_dropout: 1 })));
    assert.ok(dropout.notes.some(n => /caption dropout 1\.0/.test(n)));
    const empty = mapYue2Params({ caption: '' }, selection(write('empty', { trigger: 'tt', style_template: 'upstream', caption_dropout: 1 })));
    assert.ok(!empty.notes.some(n => /full Style Description is off-distribution/.test(n)));
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});


// #S3: a cover job's source identity and approved ABC are captured into the
// envelope at submit (index.ts's resolveRequest) and read ONLY from there —
// never from job.params, the raw request body. These tests build a job whose
// envelope and params deliberately disagree, so a regression that reads the
// old params path instead shows up immediately.

function fakeJob(envelopeOptions: Record<string, unknown> | undefined, params: Record<string, unknown>): GenerationJob {
  return {
    envelope: { backendId: 'yue2', options: envelopeOptions ? { yue2: envelopeOptions } : {} },
    params,
  } as unknown as GenerationJob;
}

test('cover melody provenance reaches score health from the captured envelope', () => {
  const captured = jobCover(fakeJob({ yue2Cover: { sourceId: 'source', melodyFromInstrument: true }, yue2Abc: 'X:1' }, {}));
  const health = classifyYue2Score('X:1\nM:4/4\nL:1/4\nK:C\nV: Vocal\nC4|');
  assert.match(coverScoreHealth(health, captured?.cover).reason, /melody from the instrument part/);
  assert.strictEqual(coverScoreHealth(health, { sourceId: 'source' }), health);
});

test('jobCover reads the ABC from the envelope, not from job.params', () => {
  const job = fakeJob(
    { yue2Cover: { sourceId: 'song-1' }, yue2Abc: 'X:1\nK:C\nENVELOPE\n' },
    { yue2Abc: 'X:1\nK:C\nSTALE PARAMS COPY\n' },
  );
  const captured = jobCover(job);
  assert.equal(captured?.abc, 'X:1\nK:C\nENVELOPE\n');
});

test('jobCover reads source identity from the envelope, not from job.params', () => {
  const job = fakeJob(
    { yue2Cover: { sourceId: 'envelope-id', sourceLabel: 'Envelope Label' }, yue2Abc: 'X:1\n' },
    { yue2Cover: { sourceId: 'stale-params-id', sourceLabel: 'Stale Params Label' }, yue2Abc: 'X:1\n' },
  );
  const captured = jobCover(job);
  assert.deepEqual(captured?.cover, { sourceId: 'envelope-id', sourceLabel: 'Envelope Label' });
});

test('jobCover reads full score, chord choice and rendered ABC from the envelope only', () => {
  const job = fakeJob(
    { yue2Cover: { sourceId: 'source', keepChords: false, fullScore: 'X:1\n"Am"C|' }, yue2Abc: 'X:1\nC|' },
    { yue2Cover: { sourceId: 'stale', keepChords: true, fullScore: 'wrong' }, yue2Abc: 'wrong' },
  );
  assert.deepEqual(jobCover(job), {
    cover: { sourceId: 'source', keepChords: false, fullScore: 'X:1\n"Am"C|' },
    abc: 'X:1\nC|',
  });
});

test('jobCover reads all five score choices from the captured envelope', () => {
  const cover = { sourceId: 'source', voices: 'vocal', keepChords: false,
    tempo: 'free', key: 'F#m', cfgScale: 1.25, fullScore: 'X:1\nK:Em\n"Em"E|' };
  const job = fakeJob(
    { yue2Cover: cover, yue2Abc: 'X:1\nK:F#m\nF|' },
    { yue2Cover: { ...cover, key: 'Bm', cfgScale: 2 }, yue2Abc: 'wrong' },
  );
  assert.deepEqual(jobCover(job), { cover, abc: 'X:1\nK:F#m\nF|' });
});

test('MusicXML cover reaches the YuE2 request from its captured score without source audio', () => {
  const score = 'X:1\nK:C\nC4|';
  const job = fakeJob(
    { yue2Cover: { sourceKind: 'musicxml' }, yue2Abc: score },
    { caption: 'quiet strings', yue2Abc: 'stale', sourceAudioUrl: '/audio/old.wav' },
  );
  const captured = jobCover(job);
  assert.deepEqual(captured, { cover: { sourceKind: 'musicxml' }, abc: score });
  const mapped = mapYue2Params({ ...job.params, yue2Abc: captured!.abc }, {
    lm: '', vae_variant: '', adapters: {
      ar: { path: '', scales: { global: 1, attn: 1, mlp: 1, early: 1, mid: 1, late: 1 } },
      nar: { path: '', scales: { global: 1, attn: 1, mlp: 1, early: 1, mid: 1, late: 1 } },
    },
  });
  assert.equal(mapped.req.abc, score);
  assert.equal('sourceAudioUrl' in mapped.req, false);
});

test('an ordinary (non-cover) job has no captured cover, regardless of job.params', () => {
  const job = fakeJob({ yue2Abc: 'X:1\n' }, { yue2Cover: { sourceId: 'ignored' } });
  assert.equal(jobCover(job), undefined);
});

test('a job with no envelope options for this backend has no captured cover', () => {
  const job = fakeJob(undefined, {});
  assert.equal(jobCover(job), undefined);
});

// Off by default (2026-10-12: condition strength 1 with the old
// soft-by-default ruined lyric adherence). Soft (bias) and hard (mask) both
// stay selectable, an explicit choice (current or saved) always wins, and a
// schedule that cannot be built must never fail the render.

const scales = { global: 1, attn: 1, mlp: 1, early: 1, mid: 1, late: 1 };
const pick: Yue2PersistedSelection = {
  lm: '', vae_variant: '',
  adapters: { ar: { path: '', scales }, nar: { path: '', scales } },
};
const abc = ['X:1', 'M:4/4', 'L:1/4', 'Q:1/4=60', 'K:C', '% verse', 'V: Vocal', 'C4|', ''].join('\n');
const lyrics = '[Verse]\nfirst line';

test('empty style and lyrics remain empty on the wire', () => {
  const { req } = mapYue2Params({ caption: '', lyrics: '', yue2CaptionBpmKey: false }, pick);
  assert.equal(req.style, '');
  assert.equal(req.lyrics, undefined);
});

test('Max Song Length sets the composer frame cap, clamped to 15 min', () => {
  const cap = (p: Record<string, unknown>) => mapYue2Params({ caption: 'folk', ...p }, pick).req.semantic_max_tokens;
  assert.equal(cap({}), undefined); // checkpoint default (6 min) stays in the engine
  assert.equal(cap({ yue2MaxMinutes: 10 }), 15000);
  assert.equal(cap({ yue2MaxMinutes: 15 }), 22500);
  assert.equal(cap({ yue2MaxMinutes: 40 }), 22500);
  assert.equal(cap({ yue2MaxMinutes: '' }), undefined);
  // The retired LM-tab knob no longer reaches the wire from a stale preset.
  assert.equal(cap({ yue2SemMaxTokens: 4000 }), undefined);
});

test('batch member metadata replays its own score and exact semantic and noise seeds', () => {
  const firstAbc = 'X:1\nK:C\nC4|';
  const secondAbc = 'X:2\nK:C\nD4|';
  const { req } = mapYue2Params({ caption: 'folk', seed: 7, yue2Abc: firstAbc }, pick);
  const saved = yue2TrackReplayParams({ ...req, lm_batch_size: 3, synth_batch_size: 2,
    songs: [{ style: 'folk', abc: firstAbc, seed: 7 }] }, {
    song: 1, variation: 1, seed: '18446744073709551610', noise_seed: '18446744073709551611', abc: secondAbc,
  });
  assert.equal(saved.yue2Abc, secondAbc);
  assert.equal(saved.yue2ScoreOrigin, 'supplied');
  assert.equal(saved.yue2Request.abc, secondAbc);
  assert.equal(saved.yue2Request.songs, undefined);
  assert.equal(saved.yue2Request.lm_batch_size, undefined);
  assert.equal(saved.yue2Request.synth_batch_size, undefined);
  const replay = mapYue2Params({ caption: 'folk', ...saved, randomSeed: false, batchSize: 1,
    yue2BatchSize: 1, yue2Variations: 1 }, pick).req;
  assert.equal(replay.abc, secondAbc);
  assert.equal(replay.seed, '18446744073709551610');
  assert.equal(replay.noise_seed, '18446744073709551611');
  assert.equal(replay.lm_batch_size, undefined);
  assert.equal(replay.synth_batch_size, undefined);
});

test('single-track metadata retains supplied scores and falls back to the final score on older engines', () => {
  const { req } = mapYue2Params({ caption: 'folk', lyrics, seed: 0, yue2Abc: abc }, pick);
  const td = { song: 0, variation: 0, seed: 0, noise_seed: 0 };
  assert.equal(yue2TrackReplayParams(req, td).yue2Abc, req.abc);
  const saved = yue2TrackReplayParams({ ...req, abc: undefined }, td, abc);
  assert.equal(saved.yue2Abc, abc);
  assert.equal(saved.seed, 0);
  assert.equal(saved.yue2NoiseSeed, 0);
});

test('score origin records the engine input path even though both paths save the rendered score', () => {
  const { req } = mapYue2Params({ caption: 'folk', lyrics, seed: 7 }, pick);
  const td = { song: 0, variation: 0, seed: 7, noise_seed: 7, abc };
  const engine = yue2TrackReplayParams(req, td, undefined, false);
  assert.equal(engine.yue2ScoreOrigin, 'engine');
  assert.equal(engine.yue2Abc, abc);
  for (const provenance of [{ abcSupplied: true }, { abcPlanned: true }]) {
    const saved = yue2TrackReplayParams({ ...req, abc }, td, undefined,
      !!provenance.abcSupplied || !!provenance.abcPlanned);
    assert.equal(saved.yue2ScoreOrigin, 'supplied');
    assert.equal(saved.yue2Abc, abc);
  }
});

test('supplied vocal scores retain every byte, including the last newline; blank scores stay absent', () => {
  for (const score of [abc, `\n${abc}\n`, abc.trim()]) {
    const mapped = mapYue2Params({ caption: 'folk', lyrics, yue2Abc: score }, pick);
    assert.equal(mapped.req.abc, score);
    assert.equal(mapped.abcSupplied, true);
  }
  assert.equal(mapYue2Params({ caption: 'folk', lyrics, yue2Abc: ' \n\t' }, pick).req.abc, undefined);
});

test('instrumental score replay is byte-idempotent through the mapper in both modes', () => {
  const score = 'X:1\nM:4/4\nL:1/4\nK:C\nV: Vocal\n"C"C2D2|\nV: Ins\nG4|\n';
  for (const yue2InstrumentalMode of ['overlap', 'resting']) {
    const params = { caption: 'folk', instrumental: true, yue2InstrumentalMode, yue2Abc: score };
    const first = mapYue2Params(params, pick).req.abc;
    assert.ok(first);
    assert.notEqual(first, score, 'the first pass transforms sung notes');
    assert.equal(mapYue2Params({ ...params, yue2Abc: first }, pick).req.abc, first);
  }
});

test('score provenance survives app planning, engine fallback and instrumental planning', () => {
  for (const instrumental of [false, true]) {
    for (const yue2AutoReplan of [false, true]) {
      const mapped = mapYue2Params({ caption: 'folk', lyrics, instrumental, yue2AutoReplan }, pick);
      assert.equal(mapped.abcSupplied, false, 'no user score, including engine fallback');
      // planYue2Jobs installs the chosen LM score into the mutable request.
      mapped.req.abc = abc;
      assert.equal(mapped.abcSupplied, false, 'an app-planned score is still LM-planned');
    }
  }
});

test('score provenance counts only supplied scores the request actually uses', () => {
  for (const yue2Abc of [undefined, '', '   ', abc]) {
    for (const yue2Cot of ['full', 'off']) {
      const mapped = mapYue2Params({ caption: 'folk', lyrics, yue2Abc, yue2Cot }, pick);
      assert.equal(mapped.abcSupplied, yue2Abc === abc && yue2Cot !== 'off');
    }
  }
});

test('yue2LyricSchedule defaults to off when a score and lyrics are supplied', () => {
  const { req, notes } = mapYue2Params({ caption: 'folk', lyrics, yue2Abc: abc }, pick);
  assert.equal(req.lyric_schedule, undefined);
  assert.ok(!notes.some(n => n.startsWith('Lyric schedule')));
});

test('a Free-tempo cover job still schedules lyrics from the captured lead sheet', () => {
  const full = ['X:1', 'M:4/4', 'L:1/4', 'Q:1/4=120', 'K:C', 'V:Vocal',
    '% verse', 'C4|C4|', '% chorus', 'Q:1/4=60', 'D4|D4|'].join('\n');
  const sent = full.replace(/^Q:.*\n/gm, '');
  const job = fakeJob({ yue2Cover: { sourceId: 's', tempo: 'free', clockScore: full }, yue2Abc: sent },
    { caption: 'piano', lyrics: '[Verse]\none\n[Chorus]\ntwo', yue2LyricSchedule: 'mask', models: {} });
  (job.envelope as any).models = {};
  const req = yue2RequestForJob(job);
  assert.equal(req.abc, sent);
  assert.deepEqual(req.lyric_schedule?.sections.map(x => x.start_sec), [0, 4]);
});

test('a Free-tempo cover with a promoted Ins melody clocks from the sent score, not the silent-Vocal full score', () => {
  const sung = ['X:1', 'M:4/4', 'L:1/4', 'Q:1/4=120', 'K:C', 'V:Vocal',
    '% verse', 'C4|C4|', '% chorus', 'Q:1/4=60', 'D4|D4|'].join('\n');
  const silent = sung.replace(/\nC4\|C4\|/, '\nz4|z4|').replace(/\nD4\|D4\|/, '\nz4|z4|');
  const job = fakeJob({ yue2Cover: { sourceId: 's', tempo: 'free', fullScore: silent, clockScore: sung },
    yue2Abc: sung.replace(/^Q:.*\n/gm, '') },
    { caption: 'piano', lyrics: '[Verse]\none\n[Chorus]\ntwo', yue2LyricSchedule: 'mask' });
  (job.envelope as any).models = {};
  assert.deepEqual(yue2RequestForJob(job).lyric_schedule?.sections.map(x => x.start_sec), [0, 4]);
});

test('tempo source sets caption and lyric clock without changing score spans', () => {
  const score = ['X:1', 'M:4/4', 'L:1/4', 'Q:1/4=96', 'K:C', 'V:Vocal',
    '% verse', 'C4|C4|', '% chorus', '[Q:1/4=76] D4|D4|',
    '% verse', '[Q:1/4=116] E4|E4|E4|'].join('\n');
  const params = { caption: 'piano', lyrics: '[Verse]\none\n[Chorus]\ntwo\n[Verse]\nthree',
    bpm: 120, yue2Abc: score, yue2LyricSchedule: 'mask', yue2LyricScheduleAbc: true };
  const scoreReq = mapYue2Params({ ...params, yue2TempoSource: 'score' }, pick).req;
  const defaultReq = mapYue2Params(params, pick).req;
  assert.match(scoreReq.style, /96 BPM/);
  assert.match(defaultReq.style, /120 BPM/);
  assert.deepEqual(scoreReq.lyric_schedule?.sections.map(s => s.start_sec), [0, 5, 11.316]);
  assert.deepEqual(defaultReq.lyric_schedule?.sections.map(s => s.start_sec), [0, 5, 10]);
  // The old clock ignored inline Q:; spaces keep its score spans at the same offsets.
  const baselineScore = score.replace(/\[Q:[^\]]*\]/g, match => ' '.repeat(match.length));
  const baseline = buildYue2LyricSchedule(baselineScore, params.lyrics,
    { mode: 'mask', bias: -4, abc: true, leadSec: 0, behind: -1 }).wire;
  assert.deepEqual(defaultReq.lyric_schedule, baseline);
  assert.deepEqual(defaultReq.lyric_schedule?.sections.map(s => s.abc), scoreReq.lyric_schedule?.sections.map(s => s.abc));
  assert.deepEqual(mapYue2Params({ ...params, yue2TempoSource: 'ui' }, pick).req.lyric_schedule, defaultReq.lyric_schedule);
  const noUiBpm = mapYue2Params({ ...params, bpm: undefined }, pick).req;
  assert.deepEqual(noUiBpm.lyric_schedule?.sections.map(s => s.start_sec), [0, 5, 10]);
  const noTempo = mapYue2Params({ ...params, yue2Abc: score.replace('Q:1/4=96\n', ''), yue2TempoSource: 'score' }, pick);
  assert.match(noTempo.req.style, /120 BPM/);
  assert.equal(noTempo.req.lyric_schedule, undefined);
});

test('an explicit "bias" is honoured with a usable score', () => {
  const { req, notes } = mapYue2Params({ caption: 'folk', lyrics, yue2Abc: abc, yue2LyricSchedule: 'bias' }, pick);
  assert.equal(req.lyric_schedule?.mode, 'bias');
  assert.equal(req.lyric_schedule?.bias, -4);
  assert.ok(notes.some(n => n.startsWith('Lyric schedule: bias')));
});

test('an explicit "off" is honoured even with a usable score', () => {
  const { req, notes } = mapYue2Params({ caption: 'folk', lyrics, yue2Abc: abc, yue2LyricSchedule: 'off' }, pick);
  assert.equal(req.lyric_schedule, undefined);
  assert.ok(!notes.some(n => n.startsWith('Lyric schedule')));
});

test('hard mask stays selectable but is never the default', () => {
  const { req } = mapYue2Params({ caption: 'folk', lyrics, yue2Abc: abc, yue2LyricSchedule: 'mask' }, pick);
  assert.equal(req.lyric_schedule?.mode, 'mask');
});

test('an explicit CFG other than 1 skips an explicitly requested schedule instead of the engine rejecting the job', () => {
  // yue2-pipeline.h:596 refuses lyric_schedule outright once CFG is on
  // ("needs cfg_scale 1 (no rule for the guidance set)"); the mapper must
  // never emit a schedule the engine will reject.
  const { req, notes } = mapYue2Params(
    { caption: 'folk', lyrics, yue2Abc: abc, yue2LyricSchedule: 'bias', yue2CfgScale: '1.2' }, pick);
  assert.equal(req.lyric_schedule, undefined);
  assert.equal(req.cfg_scale, 1.2);
  assert.ok(notes.some(n => n.includes('skipped') && n.includes('CFG 1.2')));
});

test('lyrics CFG: off when blank or equal to the CFG, sent and exclusive of Lyric Timing and CFG refinements when on', () => {
  const off = mapYue2Params({ caption: 'folk', lyrics, yue2Abc: abc, yue2CfgScale: '2.4', yue2CfgLyrics: '' }, pick);
  assert.equal(off.req.cfg_lyrics, undefined);
  const same = mapYue2Params({ caption: 'folk', lyrics, yue2Abc: abc, yue2CfgScale: '2.4', yue2CfgLyrics: '2.4' }, pick);
  assert.equal(same.req.cfg_lyrics, undefined);
  // blank CFG = the engine's 1.0 for full/melody, so 1 is the single blend too
  assert.equal(mapYue2Params({ caption: 'folk', lyrics, yue2Abc: abc, yue2CfgLyrics: '1' }, pick).req.cfg_lyrics, undefined);
  const on = mapYue2Params({ caption: 'folk', lyrics, yue2Abc: abc, yue2LyricSchedule: 'bias', yue2CfgScale: '1',
    yue2CfgLyrics: '1.6', yue2CfgMinP: 0.1, yue2CfgLogprob: true }, pick);
  assert.equal(on.req.cfg_scale, 1);
  assert.equal(on.req.cfg_lyrics, 1.6);
  assert.equal(on.req.lyric_schedule, undefined);
  assert.equal(on.req.cfg_min_p, undefined);
  assert.equal(on.req.cfg_logprob, undefined);
  assert.ok(on.notes.some(n => n.includes('skipped') && n.includes('lyrics guidance 1.6')));
  assert.ok(on.notes.some(n => n.includes('do not combine with lyrics guidance')));
});

test('an explicitly requested schedule that cannot be built falls back instead of failing the render', () => {
  // No "% section" label line: buildYue2LyricSchedule throws "needs a score
  // with labelled sections" — the render must still go ahead without C6.
  const unlabelled = ['X:1', 'M:4/4', 'L:1/4', 'Q:1/4=60', 'K:C', 'C4|', ''].join('\n');
  const { req, notes } = mapYue2Params(
    { caption: 'folk', lyrics, yue2Abc: unlabelled, yue2LyricSchedule: 'bias' }, pick);
  assert.equal(req.lyric_schedule, undefined);
  assert.ok(notes.some(n => n.includes('not built') && n.includes('rendering without it')));
});

test('no score or lyrics: an explicitly requested schedule never fires and never fails', () => {
  const { req } = mapYue2Params({ caption: 'folk', yue2LyricSchedule: 'bias' }, pick);
  assert.equal(req.lyric_schedule, undefined);
});

test('yue2PlanMode: every auto-replan, instrumental, cot and supplied-score combination', () => {
  for (const autoReplan of [undefined, true, false]) {
    for (const instrumental of [true, false]) {
      for (const cot of ['full', 'melody', 'off'] as const) {
        for (const supplied of [false, true]) {
          const params = { instrumental, ...(autoReplan === undefined ? {} : { yue2AutoReplan: autoReplan }) };
          const req = { cot, lyrics: instrumental ? '' : lyrics, ...(supplied ? { abc } : {}) };
          const want = cot === 'off' || supplied ? null : autoReplan !== false ? 'replan' : instrumental ? 'once' : null;
          assert.equal(yue2PlanMode(params, req), want, JSON.stringify({ autoReplan, instrumental, cot, supplied }));
        }
      }
    }
  }
  // Empty lyrics without the Instrumental switch is an instrumental too.
  assert.equal(yue2PlanMode({ yue2AutoReplan: false }, { cot: 'melody', lyrics: '' }), 'once');
  // A planner strength of its own needs a plan job apart from the render.
  assert.equal(yue2PlanMode({ yue2AutoReplan: false }, { cot: 'full', lyrics }, true), 'once');
  assert.equal(yue2PlanMode({ yue2AutoReplan: false }, { cot: 'off', lyrics }, true), null);
});

test('lyrics of section tags alone render as an instrumental (#430)', () => {
  const { req } = mapYue2Params({ caption: 'cumbia, instrumental', lyrics: '[Intro]\n\n[Verse]\n\n[Chorus]\n\n[Outro]\n' }, pick);
  assert.ok(!req.lyrics);
  assert.match(req.style, /^Instrumental\b/);
  assert.equal(yue2PlanMode({ yue2AutoReplan: false }, req), 'once');
  // One sung word keeps it a song.
  assert.equal(mapYue2Params({ caption: 'folk', lyrics: '[Verse]\nla\n[Chorus]' }, pick).req.lyrics, '[Verse]\nla\n[Chorus]');
});

test('a supplied score is moved for an instrumental whatever re-planning is, and left alone for a vocal cover', () => {
  const native = ['X:1', 'T:', 'M:4/4', 'L:1/32', 'Q:1/4=90', 'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"',
    'V: Ins clef=treble name="Ins Melody" snm="Inst."', 'K:C', '% verse', 'V: Vocal', '"C"c16"G"d16|', 'V: Ins', 'Z|', ''].join('\n');
  for (const yue2AutoReplan of [true, false]) {
    for (const cot of ['full', 'melody']) {
      const inst = mapYue2Params({ caption: 'piano', instrumental: true, yue2Abc: native, yue2Cot: cot, yue2AutoReplan }, pick).req;
      assert.match(inst.abc!, /\nV: Vocal\n"C"z16"G"z16\|\nV: Ins\nc16d16\|\n$/, `instrumental, autoReplan ${yue2AutoReplan}, cot ${cot}`);
      assert.equal(yue2PlanMode({ instrumental: true, yue2AutoReplan }, inst), null);
      const vocal = mapYue2Params({ caption: 'folk', lyrics, yue2Abc: native, yue2Cot: cot, yue2AutoReplan }, pick).req;
      assert.equal(vocal.abc, native, `vocal, autoReplan ${yue2AutoReplan}, cot ${cot}`);
    }
  }
});

test('Instrumental drops typed lyrics from Create to the wire, and words over a silent Vocal are reported (#552)', async () => {
  const { resolveCreateIntent } = await import('../../generation/resolve/resolveIntent.js');
  const silent = ['X:1', 'M:4/4', 'L:1/16', 'V: Vocal', 'V: Ins', 'K:C', '% verse', 'V: Vocal', '"C"z16|', 'V: Ins', 'c16|', ''].join('\n');
  const send = (instrumental: boolean, yue2Abc = silent) => mapYue2Params(resolveCreateIntent(
    { kind: 'create', params: { caption: 'jazz quartet', lyrics, instrumental, yue2Abc } }, 'yue2').request, pick);
  const warned = (r: ReturnType<typeof send>) => r.notes.some(n => /Vocal line is silent/.test(n));
  const on = send(true), off = send(false);
  assert.equal(on.req.lyrics, undefined);
  assert.equal(warned(on), false);
  assert.equal(off.req.lyrics, lyrics);
  assert.equal(warned(off), true);
  assert.equal(warned(send(false, abc)), false);
});

test('re-plan seeds follow from the job seed, so a pinned seed replays the same plans', async () => {
  const { yue2ReplanSeed } = await import('./generate.js');
  assert.equal(yue2ReplanSeed(2110292260, 1), 2110292260);
  const run = (base: number) => Array.from({ length: 10 }, (_, i) => yue2ReplanSeed(base, i + 1));
  assert.deepEqual(run(4242), run(4242));
  assert.equal(new Set(run(4242)).size, 10);
  for (const s of run(4294967295)) assert.ok(Number.isInteger(s) && Number(s) >= 0 && Number(s) < 2 ** 32);
  assert.equal(yue2ReplanSeed('15213961153666092475', 1), '15213961153666092475');
  assert.equal(yue2ReplanSeed('15213961153666092475', 2), '15213961153667092478');
});

test('a random seed is drawn exact (32 bits), so a take replays under the seed it recorded', () => {
  for (let i = 0; i < 200; i++) {
    const seed = mapYue2Params({ caption: 'folk', lyrics: 'la', randomSeed: true }, pick).req.seed!;
    assert.ok(Number.isSafeInteger(seed) && Number(seed) >= 0);
    assert.equal(Number(JSON.stringify({ seed }).match(/\d+/)![0]), seed);
  }
  assert.equal(mapYue2Params({ caption: 'folk', lyrics: 'la', seed: 12345 }, pick).req.seed, 12345);
});

test('the largest random seed stays exact after the engine derives from it (song offset, retries)', () => {
  const real = Math.random;
  Math.random = () => 1 - Number.EPSILON;
  try {
    const seed = mapYue2Params({ caption: 'folk', lyrics: 'la', randomSeed: true }, pick).req.seed!;
    assert.equal(seed, 2 ** 32 - 1);
    const derived = BigInt(seed) + 1000003n * 100n + 64n;
    assert.equal(BigInt(JSON.parse(JSON.stringify({ s: Number(derived) })).s), derived);
  } finally { Math.random = real; }
});

test('a seed above 2^53 reaches the engine request as its exact decimal string', () => {
  const big = '15213961153666092475';
  const { req } = mapYue2Params({ caption: 'folk', lyrics: 'la', seed: big, yue2NoiseSeed: big }, pick);
  assert.equal(req.seed, big);
  assert.equal(req.noise_seed, big);
  assert.match(JSON.stringify(req), /"seed":"15213961153666092475"/);
  assert.equal(yue2SeedPlus(big, 3), '15213961153666092478');
  assert.equal(yue2Seed(big), big);
  assert.equal(yue2Seed('42'), 42);        // a safe value stays a plain number
  assert.equal(yue2Seed(123456789), 123456789); // legacy numeric sessions
  assert.equal(yue2Seed('18446744073709551616'), undefined); // past uint64
});

test('planning keeps a pinned uint64 seed: engine plan request, then the render request', async t => {
  const big = '15213961153666092475';
  const abc = ['X:1', 'T:', 'M:4/4', 'L:1/32', 'Q:1/4=90', 'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"',
    'V: Ins clef=treble name="Ins Melody" snm="Inst."', 'K:C', '% verse', 'V: Vocal', '"C"c16"G"d16|', 'V: Ins', 'Z|', ''].join('\n');
  const sent: Array<Record<string, any>> = [];
  t.mock.method(globalThis, 'fetch', async (input: string | URL | Request, init?: RequestInit) => {
    const url = new URL(String(input));
    if (url.pathname === '/yue2/props') return Response.json({ max_plan_batch: 1 });
    if (url.pathname === '/yue2/synth') { sent.push(JSON.parse(String(init?.body))); return Response.json({ id: 'p1' }); }
    assert.equal(url.pathname, '/job');
    const songs = sent[sent.length - 1].songs as Array<{ seed: string }>;
    return Response.json({ status: 'done', tracks: songs.map((s, song) => ({ song, seed: s.seed, noise_seed: s.seed, variation: 0, abc, end_reason: 'completed' })) });
  });
  for (const yue2AutoReplan of [true, false]) {
    sent.length = 0;
    const { req } = mapYue2Params({ caption: 'folk', lyrics: 'la', seed: big, instrumental: !yue2AutoReplan, yue2AutoReplan, yue2ReplanAttempts: 1 }, pick);
    assert.equal(req.seed, big);
    const m = { job: { ...fakeJob(undefined, { instrumental: !yue2AutoReplan, yue2AutoReplan, yue2ReplanAttempts: 1 }), envelope: { backendId: 'yue2', models: {}, options: {} }, status: 'queued' }, req, log: () => {} } as unknown as Yue2PreparedJob;
    await planYue2Jobs([m]);
    assert.equal(sent[0].songs[0].seed, big, `plan request, autoReplan ${yue2AutoReplan}`);
    assert.equal(m.req.seed, big, `render request, autoReplan ${yue2AutoReplan}`);
  }
});

test('the experimental full-loop solvers and Plan Overdrive map to their plugins and params', () => {
  const lie = mapYue2Params({ caption: 'folk', yue2NarSolver: 'tlie', yue2LieAmount: -0.1, yue2LieCurve: 'sections',
    yue2LieSections: 'chorus=0.25', yue2NarScheduler: 'plan_overdrive', yue2OdShape: 'pulse', yue2OdDrive: 2 }, pick);
  assert.equal(lie.req.infer_method, 'md_tlie_yue2');
  assert.equal(lie.req.scheduler, 'md_plan_overdrive_yue2');
  assert.equal(lie.req.plugin_params?.['md_tlie_yue2:lie'], -0.1);
  assert.equal(lie.req.plugin_params?.['md_tlie_yue2:lie_curve'], 'sections');
  assert.equal(lie.req.plugin_params?.['md_tlie_yue2:section_lies'], 'chorus=0.25');
  assert.equal(lie.req.plugin_params?.['md_plan_overdrive_yue2:shape'], 'pulse');
  assert.equal(lie.req.plugin_params?.['md_plan_overdrive_yue2:drive'], 2);
  const eq = mapYue2Params({ caption: 'folk', yue2NarSolver: 'latent_eq', yue2EqGains: '0=1.2', yue2EqSection: 'chorus' }, pick);
  assert.equal(eq.req.infer_method, 'md_latent_eq_yue2');
  assert.equal(eq.req.plugin_params?.['md_latent_eq_yue2:gains'], '0=1.2');
  assert.equal(eq.req.plugin_params?.['md_latent_eq_yue2:section_only'], 'chorus');
});

test('an unlisted select value or an oversized text param falls back to the plugin default with a note', () => {
  const { req, notes } = mapYue2Params({ caption: 'folk', yue2NarSolver: 'tlie', yue2LieCurve: 'sideways',
    yue2LieSections: 'x'.repeat(201) }, pick);
  assert.equal(req.plugin_params?.['md_tlie_yue2:lie_curve'], undefined);
  assert.equal(req.plugin_params?.['md_tlie_yue2:section_lies'], undefined);
  assert.ok(notes.includes('Invalid yue2LieCurve — using the plugin default'));
  assert.ok(notes.includes('Invalid yue2LieSections — using the plugin default'));
});

// #286: the BPM/key tail is optional per render; absent means on.
test('base model uses the selected BPM and key in its caption', () => {
  const params = { caption: 'piano, 72 BPM, key of D minor.', lyrics, bpm: 96, keyScale: 'G minor' };
  assert.equal(mapYue2Params(params, pick).req.style, 'piano 96 BPM, key of G minor.');
  assert.equal(mapYue2Params({ ...params, yue2CaptionBpmKey: false }, pick).req.style, 'piano');
});

test('yue2CaptionBpmKey: on and absent keep the tail, off leaves it out', async () => {
  const fs = await import('node:fs');
  const os = await import('node:os');
  const nodePath = await import('node:path');
  const dir = fs.mkdtempSync(nodePath.join(os.tmpdir(), 'yue2-tail-'));
  try {
    const header = Buffer.from(JSON.stringify({ __metadata__: { trigger: 'tt', style_template: 'upstream' } }));
    const len = Buffer.alloc(8);
    len.writeBigUInt64LE(BigInt(header.length));
    const file = nodePath.join(dir, 'native-nar.safetensors');
    fs.writeFileSync(file, Buffer.concat([len, header]));
    const adapted: Yue2PersistedSelection = {
      ...pick, adapters: { ar: { path: '', scales }, nar: { path: file, scales } },
    };
    const base = { caption: 'sludgy riffs doom, 72 BPM, key of D minor.', lyrics, bpm: 90, keyScale: 'A minor' };
    const style = (extra: Record<string, unknown>) => mapYue2Params({ ...base, ...extra }, adapted).req.style;
    const on = 'tt, in the style of tt. sludgy riffs doom 90 BPM, key of A minor.';
    assert.equal(style({}), on, 'older request without the field');
    assert.equal(style({ yue2CaptionBpmKey: true }), on);
    assert.equal(style({ yue2CaptionBpmKey: false }), 'tt, in the style of tt. sludgy riffs doom');
    const instrumental = style({ lyrics: '', yue2CaptionBpmKey: false });
    assert.equal(instrumental, 'Instrumental, tt, in the style of tt. sludgy riffs doom, no vocals, no singing, no choir, no spoken words.');
    assert.equal(style({ lyrics: '', caption: instrumental, yue2CaptionBpmKey: false }).match(/no vocals/g)?.length, 1);
    // No adapter: the caption goes verbatim, so off still peels its own tail.
    assert.equal(mapYue2Params({ ...base, yue2CaptionBpmKey: false }, pick).req.style, 'sludgy riffs doom');
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

// The engine's nar_render wins over the server's guess (HOTSTEP-1108): inline
// keeps the lane even with keep-loaded on and no Lua plugin, lane hands it
// over even when the server's stale keep-loaded says off. Absent = older
// engine, judged by the server's own checks.
test('inline YuE2 renders hold the lane until completion; eligible renders hand it over', async t => {
  const { config } = await import('../../../config.js');
  const lane = await import('../../generation/gpuLane.js');
  const saved = config.aceServer.keepLoaded;
  t.after(() => { config.aceServer.keepLoaded = saved; });
  for (const keepLoaded of [false, true]) {
    for (const params of [{}, { yue2NarSolver: 'midpoint', yue2NarScheduler: 'uniform' },
      { yue2NarSolver: 'tlie', yue2NarScheduler: 'plan_overdrive' },
      { yue2NarSolver: 'wasserstein' }, { yue2NarSolver: 'ancestral' },
      { yue2NarSolver: 'latent_eq' }, { yue2NarSolver: 'tlie' }, { yue2NarScheduler: 'ht_v3' },
      { yue2NarScheduler: 'plan_aware' }, { yue2NarScheduler: 'plan_loose' }, { yue2NarScheduler: 'plan_overdrive' }]) {
      for (const phase of ['queued', 'plan', 'semantic', 'nar', 'vae_decode', 'done']) {
      for (const narRender of [undefined, 'lane', 'inline']) {
        config.aceServer.keepLoaded = keepLoaded;
        const { req } = mapYue2Params({ caption: 'folk', ...params }, pick);
        const engineSaysLane = narRender === undefined
          ? keepLoaded && !req.infer_method && !req.scheduler : narRender === 'lane';
        const expected = engineSaysLane && (phase === 'nar' || phase === 'vae_decode');
        let finish!: () => void;
        const rendering = new Promise<void>(resolve => { finish = resolve; });
        let lease!: Parameters<typeof lane.releaseGpuLane>[0];
        const first = lane.runOnWorkerLane(async held => { lease = held; await rendering; }, { family: 'yue2' });
        let secondStarted = false;
        const second = lane.runOnWorkerLane(async () => { secondStarted = true; }, { family: 'yue2' });
        await Promise.resolve();
        let releases = 0;
        const released = releaseYue2RenderLane(req, phase, {
          releaseLane: () => { releases++; return lane.releaseGpuLane(lease); },
          nextLaneFamily: lane.gpuLaneNextFamily,
        }, narRender);
        await Promise.resolve();
        try {
          const label = JSON.stringify({ keepLoaded, params, phase, narRender });
          assert.equal(released, expected, label);
          assert.equal(releases, Number(expected), label);
          assert.equal(secondStarted, expected, label);
        } finally {
          finish();
          await Promise.all([first, second]);
        }
        assert.equal(secondStarted, true, 'the next job starts after completion');
      }
      }
    }
  }
});

test('YuE2 handoff waits for other families and tolerates absent callbacks', async () => {
  const { config } = await import('../../../config.js');
  const saved = config.aceServer.keepLoaded;
  config.aceServer.keepLoaded = true;
  try {
    const { req } = mapYue2Params({ caption: 'folk' }, pick);
    let releases = 0;
    for (const family of [undefined, 'ace', 'minimax-m3']) {
      assert.equal(releaseYue2RenderLane(req, 'nar', {
        releaseLane: () => { releases++; return true; }, nextLaneFamily: () => family,
      }), false);
    }
    assert.equal(releases, 0);
    assert.equal(releaseYue2RenderLane(req, 'nar', { nextLaneFamily: () => 'yue2' }), false);
    assert.equal(releaseYue2RenderLane(req, 'nar', { releaseLane: () => true }), false);
    assert.equal(releaseYue2RenderLane(req, 'nar', {
      releaseLane: () => false, nextLaneFamily: () => 'yue2',
    }), false);
  } finally { config.aceServer.keepLoaded = saved; }
});

// ── GH #222: plan-stage inactivity timeout, cancel, no fallback behind a live planner ──

const fast = { inactivityMs: 60, hardCapMs: 5_000, graceMs: 120, pollMs: 5 };
const planScore = ['X:1', 'T:', 'M:4/4', 'L:1/32', 'Q:1/4=90', 'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"',
  'V: Ins clef=treble name="Ins Melody" snm="Inst."', 'K:C', '% verse', 'V: Vocal', '"C"c16"G"d16|', 'V: Ins', 'Z|', ''].join('\n');

/** Fake engine: status(n) answers the nth GET /job; cancels counts POST cancel=1. */
function fakePlanEngine(t: any, status: (n: number, cancelled: boolean) => Record<string, unknown>) {
  const log = { polls: 0, cancels: 0, synths: 0 };
  let cancelled = false;
  t.mock.method(globalThis, 'fetch', async (input: string | URL | Request) => {
    const url = new URL(String(input));
    if (url.pathname === '/yue2/props') return Response.json({ max_plan_batch: 4 });
    if (url.pathname === '/yue2/synth') { log.synths++; return Response.json({ id: 'p1' }); }
    if (url.searchParams.get('cancel')) { log.cancels++; cancelled = true; return Response.json({}); }
    return Response.json(status(log.polls++, cancelled));
  });
  return log;
}

test('plan wait: a cold load past the inactivity limit survives while the phase and counters advance', async t => {
  fakePlanEngine(t, n => n < 40 ? { status: 'running', phase: 'plan', phase_step: n, phase_total: 100 } : { status: 'done' });
  await waitYue2PlanJob('p1', fast);   // 40 polls x 5 ms = 200 ms of life against a 60 ms silence limit
});

test('plan wait: identical status answers do not reset the clock (a real stall)', async t => {
  const log = fakePlanEngine(t, (_n, cancelled) => ({ status: cancelled ? 'cancelled' : 'running', phase: 'plan', phase_step: 3, phase_total: 100 }));
  await assert.rejects(waitYue2PlanJob('p1', fast), /stalled/);
  assert.equal(log.cancels, 1);
});

test('plan wait: cancel is confirmed terminal before it throws', async t => {
  const ac = new AbortController();
  const log = fakePlanEngine(t, (n, cancelled) => { if (n === 2) ac.abort(); return { status: cancelled ? 'cancelled' : 'running', phase: 'plan', phase_step: n }; });
  await assert.rejects(waitYue2PlanJob('p1', { ...fast, signal: ac.signal }), /^Error: Cancelled$/);
  assert.equal(log.cancels, 1);
});

test('plan wait: a planner that will not stop after the cancel is a Yue2PlanStuckError', async t => {
  fakePlanEngine(t, () => ({ status: 'running', phase: 'plan', phase_step: 1 }));
  await assert.rejects(waitYue2PlanJob('p1', fast), (e: unknown) => e instanceof Yue2PlanStuckError && /did not stop/.test((e as Error).message));
});

test('plan wait: a failed cancel request is reported, not swallowed', async t => {
  t.mock.method(globalThis, 'fetch', async (input: string | URL | Request) => {
    if (new URL(String(input)).searchParams.get('cancel')) throw new Error('engine unreachable');
    return Response.json({ status: 'running', phase: 'plan' });
  });
  await assert.rejects(waitYue2PlanJob('p1', fast), /cancel request failed: engine unreachable/);
});

function planMember(params: Record<string, unknown> = {}) {
  const p = { caption: 'folk', lyrics: 'la', yue2ReplanAttempts: 1, ...params };
  const { req } = mapYue2Params(p, pick);
  const job = { ...fakeJob(undefined, p), envelope: { backendId: 'yue2', models: {}, options: {} }, status: 'running' };
  return { job, req, log: () => {} } as unknown as Yue2PreparedJob;
}

test('planYue2Jobs: a stuck planner throws, so no fallback render is queued behind it', async t => {
  const log = fakePlanEngine(t, () => ({ status: 'running', phase: 'plan', phase_step: 1 }));
  const m = planMember();
  await assert.rejects(planYue2Jobs([m], undefined, fast), Yue2PlanStuckError);
  assert.equal(log.synths, 1, 'only the plan was submitted');
});

test('planYue2Jobs: an engine failure still falls back to the engine plan', async t => {
  fakePlanEngine(t, () => ({ status: 'failed', error: 'boom' }));
  const m = planMember();
  await planYue2Jobs([m], undefined, fast);
  assert.equal(m.autoReplan, undefined);
  assert.equal(m.req.abc, undefined, 'the render keeps no app plan');
});

test('planYue2Jobs: one cancelled song leaves the survivor planned; all cancelled stops the stage', async t => {
  const tracks = (songs: number) => Array.from({ length: songs }, (_, song) => ({ song, seed: 1, abc: planScore, end_reason: 'completed' }));
  let sent = 0;
  t.mock.method(globalThis, 'fetch', async (input: string | URL | Request, init?: RequestInit) => {
    const url = new URL(String(input));
    if (url.pathname === '/yue2/props') return Response.json({ max_plan_batch: 4 });
    if (url.pathname === '/yue2/synth') { sent = JSON.parse(String(init?.body)).songs.length; return Response.json({ id: 'p1' }); }
    return Response.json({ status: 'done', tracks: tracks(sent) });
  });
  const [a, b] = [planMember(), planMember()];
  (a.job.status as string) = 'cancelled';
  await planYue2Jobs([a, b], undefined, fast);
  assert.ok(b.req.abc, 'the surviving member got its plan');

  const log = fakePlanEngine(t, (_n, cancelled) => ({ status: cancelled ? 'cancelled' : 'running', phase: 'plan', phase_step: _n }));
  const [c, d] = [planMember(), planMember()];
  const poll = setTimeout(() => { (c.job.status as string) = 'cancelled'; (d.job.status as string) = 'cancelled'; }, 30);
  await planYue2Jobs([c, d], undefined, fast);   // returns, the caller sees the cancelled status
  clearTimeout(poll);
  assert.equal(log.cancels, 1);
  assert.equal(c.req.abc, undefined);
});

// ── review round: poll failure, lead-signal cancel, cancel diagnostics ──
test('review: a rejected status poll must not authorize fallback with a live planner', async t => {
  let polls = 0, cancels = 0;
  t.mock.method(globalThis, 'fetch', async (input: string | URL | Request) => {
    const url = new URL(String(input));
    if (url.pathname === '/yue2/props') return Response.json({ max_plan_batch: 4 });
    if (url.pathname === '/yue2/synth') return Response.json({ id: 'p1' });
    if (url.searchParams.get('cancel')) { cancels++; return Response.json({}); }
    if (++polls === 2) throw new DOMException('status poll timed out', 'TimeoutError');
    return Response.json({ status: 'running', phase: 'plan', phase_step: 1 });
  });
  await assert.rejects(planYue2Jobs([planMember()], undefined, fast), Yue2PlanStuckError,
    'must confirm the existing planner stopped before permitting fallback');
  assert.equal(cancels, 1);
});

test('review: cancelling the lead through its signal must keep a surviving member planning', async t => {
  const [lead, survivor] = [planMember(), planMember()];
  const ac = new AbortController();
  let polls = 0, cancels = 0, sent = 0;
  t.mock.method(globalThis, 'fetch', async (input: string | URL | Request, init?: RequestInit) => {
    const url = new URL(String(input));
    if (url.pathname === '/yue2/props') return Response.json({ max_plan_batch: 4 });
    if (url.pathname === '/yue2/synth') { sent = JSON.parse(String(init?.body)).songs.length; return Response.json({ id: 'p1' }); }
    if (url.searchParams.get('cancel')) { cancels++; return Response.json({}); }
    if (++polls === 1) { lead.job.status = 'cancelled'; ac.abort(); }
    return Response.json(cancels ? { status: 'cancelled' } : polls < 4
      ? { status: 'running', phase: 'plan', phase_step: polls }
      : { status: 'done', tracks: Array.from({ length: sent }, (_, song) => ({ song, abc: planScore, end_reason: 'completed' })) });
  });
  await planYue2Jobs([lead, survivor], ac.signal, fast);
  assert.equal(cancels, 0, 'survivor still needs the planner');
  assert.ok(survivor.req.abc, JSON.stringify(survivor.autoReplan));
});

test('review: a rejected cancellation must remain in the error even if the planner later stops', async t => {
  t.mock.method(globalThis, 'fetch', async (input: string | URL | Request) => {
    if (new URL(String(input)).searchParams.get('cancel')) throw new Error('cancel transport failed');
    return Response.json({ status: 'done' });
  });
  const ac = new AbortController(); ac.abort();
  await assert.rejects(waitYue2PlanJob('p1', { ...fast, signal: ac.signal }), /cancel request failed: cancel transport failed/);
});

test('review: a non-success cancel response must be named in the stuck-planner error', async t => {
  t.mock.method(globalThis, 'fetch', async (input: string | URL | Request) => {
    if (new URL(String(input)).searchParams.get('cancel')) return Response.json({ error: 'cancel denied' }, { status: 500 });
    return Response.json({ status: 'running', phase: 'plan' });
  });
  const ac = new AbortController(); ac.abort();
  await assert.rejects(waitYue2PlanJob('p1', { ...fast, signal: ac.signal }), /cancel request failed.*500/);
});

// #401: an LM adapter learned its instrumentals with the melody on Vocal.
test('instrumental melody moves to Ins only without an adapter unless forced', () => {
  assert.equal(yue2MovesMelody({}, false), true);
  assert.equal(yue2MovesMelody({}, true), false);
  assert.equal(yue2MovesMelody({ yue2InstrumentalMelody: 'move' }, true), true);
  assert.equal(yue2MovesMelody({ yue2InstrumentalMelody: 'keep' }, false), false);
  assert.equal(yue2MovesMelody({ yue2InstrumentalMode: 'resting' }, true), true);   // Cover Studio's instrumentalise
  assert.match(mapYue2Params({ caption: 'folk', yue2Abc: abc }, pick).req.abc!, /V: Vocal\nZ\|/);
  assert.equal(mapYue2Params({ caption: 'folk', yue2Abc: abc, yue2InstrumentalMelody: 'keep' }, pick).req.abc, abc);
});

// #430: the score preview shows an instrumental as Continue renders it, and the
// re-submitted score is not moved a second time.
test('score preview moves an instrumental melody to Ins as the render would', () => {
  const notes: string[] = [];
  const shown = yue2PreviewAbc(abc, '', {}, false, notes);
  assert.match(shown, /V: Vocal\nZ\|/);
  assert.match(notes[0], /^Instrumental: moved/);
  assert.equal(mapYue2Params({ caption: 'folk', yue2Abc: shown }, pick).req.abc, shown);
  assert.equal(yue2PreviewAbc(abc, '[Verse]\nla la', {}, false, []), abc);   // sung: untouched
  assert.equal(yue2PreviewAbc(abc, '', {}, true, []), abc);                 // adapter keeps Vocal (#401)
});

// The row stamp says which style template wrote the style prompt (display metadata).
test('halves.template records the chosen style template, and is absent without a template', async () => {
  const fs = await import('node:fs');
  const os = await import('node:os');
  const nodePath = await import('node:path');
  const dir = fs.mkdtempSync(nodePath.join(os.tmpdir(), 'yue2-tpl-'));
  try {
    const adapterWith = (name: string, meta: Record<string, unknown>): Yue2PersistedSelection => {
      const header = Buffer.from(JSON.stringify({ __metadata__: { trigger: 'tt', ...meta } }));
      const len = Buffer.alloc(8);
      len.writeBigUInt64LE(BigInt(header.length));
      const file = nodePath.join(dir, `${name}.safetensors`);
      fs.writeFileSync(file, Buffer.concat([len, header]));
      return { ...pick, adapters: { ar: { path: '', scales }, nar: { path: file, scales } } };
    };
    const params = { caption: 'sludgy riffs doom', lyrics };
    const upstream = mapYue2Params(params, adapterWith('up', { style_template: 'upstream' })).halves.template;
    const bare = mapYue2Params(params, adapterWith('bare', { style_template: 'bare' })).halves.template;
    const noTrigger = mapYue2Params({ ...params, yue2LmAdapterTrigger: false }, adapterWith('off', { style_template: 'upstream' })).halves.template;
    const noAdapter = mapYue2Params(params, pick).halves.template;
    console.log('template stamp:', { upstream, bare, noTrigger, noAdapter });
    assert.equal(upstream, 'upstream');
    assert.equal(bare, 'bare');
    assert.equal(noTrigger, undefined, 'trigger off: no template was applied');
    assert.equal(noAdapter, undefined, 'no adapter: no template was applied');
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
