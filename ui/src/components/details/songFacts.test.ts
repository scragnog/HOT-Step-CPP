import assert from 'node:assert/strict';
import test from 'node:test';
import { BACKEND_LABELS, buildFactGroups, buildTrackChips, songBackend, yue2Score } from './songFacts';
import { normalizeSong } from '@/services/api';
import type { Song } from '@/types';

test('HeartMuLa details use the saved backend and actual model pick', () => {
  const song = normalizeSong({ backend: 'heartmula', generation_params: JSON.stringify({
    backend: 'heartmula', ditModel: 'stale-ace', bpm: 100,
    heartmulaRequest: { variant: '3B', global_type: 'Q8_0', local_type: 'Q4_K_M', flow_type: 'Q8_0', scalar_decoder_type: 'F16' },
    heartmulaResult: { pick: { variant: '3B', global: 'F16', local: 'Q4_K_M', flow: 'Q8_0', scalar_decoder: 'F16' } },
  }) });
  assert.equal(BACKEND_LABELS[songBackend(song)], 'HeartMuLa');
  const facts = buildFactGroups(song).flatMap(g => g.facts);
  assert.equal(facts.find(f => f.label === 'Global model')?.value, 'F16');
  assert.equal(facts.find(f => f.label === 'Local model')?.value, 'Q4_K_M');
  assert.ok(!facts.some(f => f.value.includes('stale-ace')));
  assert.deepEqual(buildTrackChips(song), []);
  assert.equal(songBackend({ backend: 'heartmula' } as Song), 'heartmula');
  const requestOnly = buildFactGroups({ generationParams: { backend: 'heartmula',
    heartmulaRequest: { variant: '3B', global_type: 'Q8_0', seed: 0 } } } as unknown as Song).flatMap(g => g.facts);
  assert.equal(requestOnly.find(f => f.label === 'Global model')?.value, 'Q8_0');
  assert.equal(requestOnly.find(f => f.label === 'Seed')?.value, '0');
});

test('YuE2 details name Flash as the renderer in place of YuE2\'s own', () => {
  const facts = (gp: object) => Object.fromEntries(buildFactGroups(normalizeSong({ backend: 'yue2',
    generation_params: JSON.stringify({ backend: 'yue2', yue2OdeSteps: 32, yue2VaeVariant: 'standard', ...gp }) }))
    .flatMap(g => g.facts).map(f => [f.label, f.value]));
  const flash = facts({ yue2: { flash: { dit: 'dit.gguf', decoder: 'dec.gguf', sampler: 'midpoint', steps: 0, guidance: 1 } } });
  assert.deepEqual([flash.Renderer, flash['Flash DiT'], flash['Flash decoder']], ['Flash', 'dit.gguf', 'dec.gguf']);
  assert.deepEqual([flash['ODE steps'], flash.VAE], [undefined, undefined]);
  const own = facts({ yue2: { ode_steps: 32, vae_variant: 'standard' } });
  assert.deepEqual([own.Renderer, own['ODE steps'], own.VAE], [undefined, '32', 'Standard']);
});

test('Flash details show the solver, sampling and the files that rendered it', () => {
  const facts = (gp: object) => Object.fromEntries(buildFactGroups(normalizeSong({ backend: 'flash',
    generation_params: JSON.stringify({ backend: 'flash', seed: 7, flashDepth: 2, ...gp }) }))
    .flatMap(g => g.facts).map(f => [f.label, f.value]));
  const sampling = { flashPlanTemperature: 1, flashPlanTopK: 30, flashPlanTopP: 0.9, flashPlanPenalty: 1, flashPlanWindow: 0,
    flashAbcTemperature: 0.7, flashAbcTopK: 30, flashAbcTopP: 0.9, flashAbcPenalty: 1.005, flashAbcWindow: 100 };
  const now = facts({ flashSampler: 'midpoint', flashSteps: 0, flashAbc: false, flashLoopGuard: false, flashStream: true, flashRedo: '32',
    flashLm: 'flash-lm-Q8_0.gguf', flashDit: 'dit.gguf', flashDecoder: 'decoder.gguf', ...sampling });
  assert.equal(now['DiT steps'], '16');
  assert.equal(now.Score, 'Skipped');
  assert.equal(now['Loop guard'], 'Off');
  assert.equal(now['Seam redo'], '32 frames');
  assert.equal(now['Plan sampling'], 'T 1 · K 30 · P 0.9 · penalty 1 / 0');
  assert.equal(now['Score sampling'], undefined, 'no score, no score sampling');
  assert.equal(now.LM, 'flash-lm-Q8_0.gguf');
  assert.equal(now.Decoder, 'decoder.gguf');
  // A song saved before these settings existed shows only what it recorded.
  const old = facts({ flashStream: false, flashLm: 'lm.gguf' });
  assert.equal(old.Solver, undefined);
  assert.equal(old['DiT steps'], undefined);
  assert.equal(old['Seam redo'], undefined);
  assert.equal(old['Loop guard'], undefined);
  assert.equal(old.Guidance, undefined);
  assert.equal(facts({ flashGuidance: 1 }).Guidance, undefined, '1 is off');
  assert.equal(facts({ flashGuidance: 2.5 }).Guidance, '2.5');
  assert.equal(old.LM, 'lm.gguf');
});

test('saved musical metadata wins and only ACE-Step falls back to request values (#344)', () => {
  for (const backend of ['ace', 'yue2', 'minimax-m3', 'sa3']) {
    const raw = { backend: 'ace', bpm: 0, key_scale: '', time_signature: '',
      generation_params: JSON.stringify({ backend, bpm: 80, keyScale: 'D major', timeSignature: '4/4' }) };
    const facts = (song: Song) => Object.fromEntries(buildTrackChips(song).map(f => [f.label, f.value]));
    const empty = normalizeSong(raw);
    assert.equal(empty.bpm, 0, 'normalization preserves empty saved columns');
    assert.deepEqual(facts(empty), backend === 'ace'
      ? { Tempo: '80 bpm', Key: 'D major', Time: '4/4' } : {});
    assert.deepEqual(facts(normalizeSong({ ...raw, bpm: 68, key_scale: 'A minor', time_signature: '2/4' })),
      { Tempo: '68 bpm', Key: 'A minor', Time: '2/4' });
    assert.deepEqual(facts(normalizeSong({ ...raw, bpm: undefined, key_scale: undefined, time_signature: undefined })),
      backend === 'ace' ? { Tempo: '80 bpm', Key: 'D major', Time: '4/4' } : {});
  }
});

test('Cover Studio facts retain source identity, choices and covering tag', () => {
  const groups = buildFactGroups({ backend: 'yue2', generationParams: {
    artistName: 'iteration 0.9', yue2Cover: { sourceId: '/references/source.wav', sourceLabel: 'source.wav',
      voices: 'both', keepChords: false, tempo: 90, key: 'Dm', keyShift: -2, cfgScale: 0 },
  } } as unknown as Song);
  const facts = groups.find(g => g.title === 'Cover Studio')?.facts;
  assert.ok(facts, 'cover provenance must be visible');
  const values = Object.fromEntries(facts.map(f => [f.label, f.value]));
  assert.equal(values['Source'], 'source.wav');
  assert.equal(values['Source ID'], '/references/source.wav');
  assert.equal(values['Covering band'], 'iteration 0.9');
  assert.equal(values['Keep chords'], 'Off');
  assert.equal(values['Tempo'], '90 bpm');
  assert.equal(values['Key shift'], '-2 semitones');
  assert.equal(values['Cover CFG'], '0');
});

test('MusicXML provenance does not invent source audio; ordinary tracks have no cover group', () => {
  const facts = buildFactGroups({ backend: 'yue2', generation_params: {
    yue2Cover: { sourceKind: 'musicxml', sourceLabel: 'score.musicxml' },
  } } as Song).find(g => g.title === 'Cover Studio')!.facts;
  assert.equal(facts.find(f => f.label === 'Source type')?.value, 'MusicXML');
  assert.equal(facts.find(f => f.label === 'Source ID'), undefined);
  assert.equal(buildFactGroups({ generationParams: { seed: 1 } } as Song).some(g => g.title === 'Cover Studio'), false);
  assert.equal(buildFactGroups({ backend: 'ace', generationParams: { yue2Cover: { sourceId: 'stale' } } } as Song)
    .some(g => g.title === 'Cover Studio'), false);
});

test('ACE cover facts use its own source and preserve zero strengths', () => {
  const facts = buildFactGroups({ backend: 'ace', generationParams: {
    source: 'cover-studio', sourceAudioUrl: '/references/recording.wav', audioCoverStrength: 0,
    coverNoiseStrength: 0, yue2Cover: { sourceId: 'stale' },
  } } as Song).find(g => g.title === 'Cover Studio')!.facts;
  assert.equal(facts.find(f => f.label === 'Source ID')?.value, '/references/recording.wav');
  assert.equal(facts.find(f => f.label === 'Structure fidelity')?.value, '0');
  assert.equal(facts.find(f => f.label === 'Source preservation')?.value, '0');
});

function planStage(yue2: Record<string, unknown>, yue2Request?: Record<string, unknown>): string | undefined {
  const song = { backend: 'yue2', generationParams: { backend: 'yue2', yue2, yue2Request } } as unknown as Song;
  const outcome = buildFactGroups(song).find(g => g.title === 'Outcome');
  return outcome?.facts.find(f => f.label === 'Plan stage')?.value;
}

test('an app-planned score does not read as a plan stage that never ran (#271)', () => {
  const stage_end_reasons = { plan: 'skipped', semantic: 'eos' };
  assert.equal(planStage({ abc_supplied: false, abc_planned: true, stage_end_reasons }), 'Planned by the app');
  assert.equal(planStage({ abc_supplied: true, stage_end_reasons }), undefined, 'a supplied score drops the row');
  assert.equal(planStage({ abc_supplied: false, abc_planned: true, stage_end_reasons }, { abc: 'X:1', cot: 'full' }), 'Planned by the app',
    'the persisted request carries the planned abc; the flag still wins');
  assert.equal(planStage({ abc_supplied: false, stage_end_reasons }), 'Not run', 'cot off still reads Not run');
});

test('MM3 facts show the launder recipe including a zero seed', () => {
  const groups = buildFactGroups({ backend: 'minimax-m3', generationParams: {
    mm3PlankPath: 'source.mm3plank', mm3PlankSemanticOnly: true,
    mm3PlankLaundered: true, mm3PlankLaunderSteps: 40,
    mm3PlankLaunderSeed: 0, mm3PlankLaunderCaption: 'acoustic guitar and vocals',
  } } as unknown as Song);
  const facts = groups.flatMap(g => g.facts);
  assert.equal(facts.find(f => f.label === 'Launder steps')?.value, '40');
  assert.equal(facts.find(f => f.label === 'Launder seed')?.value, '0');
  assert.equal(facts.find(f => f.label === 'Source caption')?.value, 'acoustic guitar and vocals');
});

test('MM3 Flow CFG hides float32 noise in saved tracks', () => {
  const flowCfg = (cfg_flow: unknown) => buildFactGroups({ backend: 'minimax-m3', generationParams: {
    mm3: { cfg_flow },
  } } as Song).flatMap(g => g.facts).find(f => f.label === 'Flow CFG')?.value;

  assert.equal(flowCfg(1.7000000476837158), '1.7');
  assert.equal(flowCfg(1.625), '1.625');
  assert.equal(flowCfg(0), '0');
  assert.equal(flowCfg(undefined), undefined);
});

test('the saved lead sheet uses YuE2 ABC only, including older request records', () => {
  const saved = 'X:1\nK:D\nD|';
  const older = 'X:1\nK:G\nG|';
  const score = (backend: string, fields: object) => yue2Score(normalizeSong({
    backend, generation_params: JSON.stringify(fields),
  }));
  assert.equal(score('yue2', { yue2Abc: saved, yue2Request: { abc: older } }), saved);
  assert.equal(score('yue2', { yue2Abc: ' ', yue2Request: { abc: older } }), older);
  assert.equal(score('yue2', {}), '');
  assert.equal(score('ace', { yue2Abc: saved }), '');
});

function styleTemplateRow(backend: string, yue2Adapters?: Record<string, unknown>): string | undefined {
  const song = { backend, generationParams: { backend, yue2: {}, yue2Adapters } } as unknown as Song;
  const adapters = buildFactGroups(song).find(g => g.title === 'Adapters');
  return adapters?.facts.find(f => f.label === 'Style template')?.value;
}

test('a YuE2 take names the style template that wrote its style prompt', () => {
  const nar = { path: 'albumA.safetensors', trigger: 'albumA', scales: {} };
  const ar = { ...nar, path: '' };
  const rows = {
    upstream: styleTemplateRow('yue2', { ar, nar, template: 'upstream' }),
    bare: styleTemplateRow('yue2', { ar, nar, template: 'bare' }),
    absent: styleTemplateRow('yue2', { ar, nar }),
    notYue2: styleTemplateRow('ace', { ar, nar, template: 'upstream' }),
  };
  console.log('style template rows:', rows);
  assert.equal(rows.upstream, 'upstream');
  assert.equal(rows.bare, 'bare');
  assert.equal(rows.absent, undefined, 'an older row has no template to show');
  assert.equal(rows.notYue2, undefined, 'a non-YuE2 take shows no row');
});
