import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {
  YUE2_JOINT_PREVIEW_DEFAULTS,
  listYue2JointPreviews, parseYue2JointPreviewOptions, recordYue2JointPreview,
  pruneYue2JointPreviews, renderYue2JointPreview, resolveYue2JointPreview, Yue2PreviewCleanupError, yue2JointPreviewMp3, yue2PreviewTrack, yue2SourcePreviewTrack,
} from './yue2JointPreview.js';
import { getFFmpegPath } from '../../config.js';
import type { TrainingSample } from './types.js';
import { checkpointRecords } from './yue2AitkRuns.js';

test('preview options default off and clamp bounded values', () => {
  const d = parseYue2JointPreviewOptions(undefined, 50);
  assert.equal(d.enabled, false);
  assert.equal(d.everySteps, 50);
  assert.equal(d.arScale, 0.6);
  for (const arScale of [-1, NaN, Infinity, '0.8', null]) assert.equal(parseYue2JointPreviewOptions({ arScale }, 50).arScale, 0.6);
  const p = parseYue2JointPreviewOptions({ enabled: true, everySteps: 10, seconds: 999,
    previewMaxFrames: 9000, seed: 3, caption: '  song  ' }, 50);
  assert.deepEqual({ enabled: true, everySteps: 10, seconds: 90,
    previewMaxFrames: 9000, seed: 3, baseline: false, control: false,
    caption: 'song', arScale: 0.6 }, p);
});

test('preview catalogue is durable and rejects traversal', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'yue2-preview-'));
  const now = Date.now();
  recordYue2JointPreview(root, { id: 'p1', step: 10, kind: 'artist', status: 'done',
    file: 'step-10-artist.wav', seconds: 40, seed: 424242, previewMaxFrames: 1000,
    createdAt: now, updatedAt: now });
  assert.equal(listYue2JointPreviews(root)[0]?.id, 'p1');
  assert.equal(resolveYue2JointPreview(root, 'step-10-artist.wav'), null);
  fs.mkdirSync(path.join(root, 'previews'), { recursive: true });
  fs.writeFileSync(path.join(root, 'previews', 'step-10-artist.wav'), 'RIFF');
  assert.equal(resolveYue2JointPreview(root, 'step-10-artist.wav') !== null, true);
});

test('checkpoint catalogue scans only the known segment layout', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'yue2-segments-'));
  const dir = path.join(root, 'segments', 'segment-000001', 'checkpoint-step5');
  fs.mkdirSync(dir, { recursive: true });
  for (const name of ['adapter.safetensors', 'optimizer.resume', 'native-ar.safetensors', 'native-nar.safetensors']) fs.writeFileSync(path.join(dir, name), 'x');
  fs.mkdirSync(path.join(root, 'random', 'checkpoint-step99'), { recursive: true });
  assert.deepEqual(checkpointRecords(root).map(c => c.step), [5]);
});

function previewFixture() {
  const output = fs.mkdtempSync(path.join(os.tmpdir(), 'yue2-render-'));
  const dataset = path.join(output, 'dataset.json');
  fs.writeFileSync(dataset, JSON.stringify({ items: [
    { id: 'other', style: 'wrong', lyrics: 'wrong' },
    { id: 'chosen', style: 'chosen style', lyrics: 'chosen lyrics' },
  ] }));
  return { output, dataset };
}

function mockDeps(overrides: Record<string, unknown> = {}) {
  const calls: Array<{ name: string; value?: unknown }> = [];
  const deps = {
    select: async (value: unknown) => { calls.push({ name: 'select', value }); return {}; },
    warm: async (value: unknown) => { calls.push({ name: 'warm', value }); return { warm: true }; },
    synth: async (value: unknown) => { calls.push({ name: 'synth', value }); return { job_id: 'preview-job' }; },
    poll: async () => ({ status: 'done' }),
    result: async () => new Response(Buffer.from('RIFF-test')),
    detail: async () => ({}),
    cancel: async (value: unknown) => { calls.push({ name: 'cancel', value }); },
    unload: async () => { calls.push({ name: 'unload' }); return { unloaded: true }; },
    persisted: () => ({ lm: 'base-lm', vae_variant: 'standard', adapters: {
      ar: { path: '', scales: { global: 1, attn: 1, mlp: 1, early: 1, mid: 1, late: 1 } },
      nar: { path: '', scales: { global: 1, attn: 1, mlp: 1, early: 1, mid: 1, late: 1 } },
    } }),
    ...overrides,
  };
  return { deps: deps as any, calls };
}

test('renderer uses selected style/lyrics, writes audio, and restores selection', async () => {
  const f = previewFixture();
  const { deps, calls } = mockDeps();
  const record = await renderYue2JointPreview({ output: f.output, dataset: f.dataset, step: 4,
    options: { ...YUE2_JOINT_PREVIEW_DEFAULTS, enabled: true, previewSongId: 'chosen' },
    arAdapter: 'ar.safetensors', narAdapter: 'nar.safetensors', deps });
  assert.equal(record.status, 'done');
  assert.deepEqual((calls.find(c => c.name === 'synth')?.value as any).lyrics, 'chosen lyrics');
  assert.equal((calls.find(c => c.name === 'synth')?.value as any).style, 'chosen style');
  assert.equal(calls.filter(c => c.name === 'unload').length, 1);
  assert.equal(calls.at(-1)?.name, 'select');
  // Files carry the seed (takes at one step never overwrite each other).
  // (plus `-p<planSeed>` when a plan was recorded).
  assert.ok(fs.readdirSync(path.join(f.output, 'previews')).some(n => n.startsWith(`step-4-artist-s${YUE2_JOINT_PREVIEW_DEFAULTS.seed}`) && n.endsWith('.wav')));
});

test('a take planned by another rung records arStep and gets its own file', async () => {
  const f = previewFixture();
  const { deps, calls } = mockDeps();
  try {
    const mixed = await renderYue2JointPreview({ output: f.output, dataset: f.dataset, step: 250,
      options: { ...YUE2_JOINT_PREVIEW_DEFAULTS, enabled: true, previewSongId: 'chosen' },
      arAdapter: 'ar-80.safetensors', narAdapter: 'nar-250.safetensors', arStep: 80, deps });
    assert.equal(mixed.arStep, 80);
    assert.match(mixed.file!, /^step-250-artist-s\d+.*-ar80\.wav$/);
    const adapters = (calls.find(c => c.name === 'select')?.value as { lm_adapter: Array<{ path: string }> }).lm_adapter.map(a => a.path);
    assert.deepEqual(adapters, ['ar-80.safetensors', 'nar-250.safetensors']);
    const own = await renderYue2JointPreview({ output: f.output, dataset: f.dataset, step: 250,
      options: { ...YUE2_JOINT_PREVIEW_DEFAULTS, enabled: true, previewSongId: 'chosen' },
      arAdapter: 'ar-250.safetensors', narAdapter: 'nar-250.safetensors', arStep: 250, deps });
    assert.equal(own.arStep, undefined);
    assert.doesNotMatch(own.file!, /-ar\d+/);
  } finally {
    fs.rmSync(f.output, { recursive: true, force: true });
  }
});

test('preview selects the run checkpoint for every take and restores the Create LM', async () => {
  const f = previewFixture();
  const { deps, calls } = mockDeps();
  const createLm = 'rs-ftw-4.6b-bf16';
  const persisted = deps.persisted();
  deps.persisted = () => ({ ...persisted, lm: createLm });
  const runOptions = { checkpoint: String.raw`D:\models\yue2\yue2-lm-bf16.gguf` };
  try {
    await renderYue2JointPreview({ output: f.output, dataset: f.dataset, step: 4,
      options: { ...YUE2_JOINT_PREVIEW_DEFAULTS, baseline: true, control: true },
      ...runOptions, arAdapter: 'ar.safetensors', narAdapter: 'nar.safetensors', deps });
    const picks = calls.filter(c => c.name === 'select').map(c => (c.value as { lm: string }).lm);
    assert.deepEqual(picks, ['bf16', 'bf16', 'bf16', createLm]);
  } finally {
    fs.rmSync(f.output, { recursive: true, force: true });
  }
});

test('preview can recover an imported run base from the adapter header', async () => {
  const f = previewFixture();
  const { deps, calls } = mockDeps();
  const arAdapter = path.join(f.output, 'ar.safetensors');
  const metadata = Buffer.from(JSON.stringify({
    __metadata__: { base_sha: '/models/yue2_rs_ftw_4.6b_int8_convrot.safetensors' },
  }));
  const headerSize = Buffer.alloc(8);
  headerSize.writeBigUInt64LE(BigInt(metadata.length));
  try {
    fs.writeFileSync(arAdapter, Buffer.concat([headerSize, metadata]));
    await renderYue2JointPreview({ output: f.output, dataset: f.dataset, step: 4,
      options: { ...YUE2_JOINT_PREVIEW_DEFAULTS }, arAdapter, narAdapter: 'nar.safetensors', deps });
    const picks = calls.filter(c => c.name === 'select').map(c => (c.value as { lm: string }).lm);
    assert.deepEqual(picks, ['rs-ftw-4.6b-convrot', 'base-lm']);
  } finally {
    fs.rmSync(f.output, { recursive: true, force: true });
  }
});

test('preview track resolves flattened names in the parent audio cache and keeps an instrumental lyric empty', async () => {
  const f = previewFixture();
  try {
    const prepared = path.join(f.output, 'aitk-prepared');
    fs.mkdirSync(prepared);
    const dataset = path.join(prepared, 'dataset.json');
    const audioPath = path.join(f.output, 'disc2', 'track.wav');
    const track = { sampleId: 'chosen', filename: 'track.wav', relPath: 'disc2/track.wav',
      audioPath, excluded: false, fileMissing: false } as TrainingSample;
    fs.writeFileSync(path.join(f.output, '_staged_audio.sources.json'), JSON.stringify([
      { name: 'disc2__track.wav', source: audioPath, relPath: track.relPath },
    ]));
    fs.writeFileSync(dataset, JSON.stringify({ items: [
      { id: 'wrong.wav', style: 'first style', lyrics: 'first lyrics' },
      { id: 'disc2__track.wav', style: 'chosen style', lyrics: '[Instrumental]', instrumental: true },
    ] }));
    assert.equal(yue2PreviewTrack(dataset, [track], 'unknown'), null);
    assert.deepEqual(yue2SourcePreviewTrack([{ ...track, caption: 'dry drums', isInstrumental: true }], track.sampleId, 'trigger', true),
      { caption: 'trigger, dry drums', lyrics: '', name: track.relPath });
    const prompt = yue2PreviewTrack(dataset, [track], track.sampleId);
    assert.deepEqual(prompt, { caption: 'chosen style', lyrics: '', name: track.relPath });
    const { deps, calls } = mockDeps({ detail: async () => ({ abc: 'X:1' }) });
    for (const step of [4, 8]) {
      const record = await renderYue2JointPreview({ output: f.output, dataset, step,
        options: { ...YUE2_JOINT_PREVIEW_DEFAULTS, previewSampleId: track.sampleId, alternateTrack: prompt!.name,
          caption: prompt!.caption, lyrics: prompt!.lyrics, seed: 0, fixedTakes: 1, fixedRenderSeed: true },
        arAdapter: 'ar.safetensors', narAdapter: 'nar.safetensors', deps });
      assert.equal(record.alternateTrack, 'disc2/track.wav');
      assert.equal(record.seed, 0);
      assert.equal(record.seedKind, 'fixed');
      assert.notEqual(record.plan?.seed, record.seed);
    }
    const requests = calls.filter(c => c.name === 'synth').map(c => c.value as {
      plan_only?: boolean; style: string; lyrics: string; seed: number; noise_seed?: number;
    });
    const plans = requests.filter(req => req.plan_only);
    assert.deepEqual(requests.filter(req => !req.plan_only).map(req => [req.seed, req.noise_seed]), [[0, 0], [0, 0]]);
    assert.equal(plans.length, 20);
    assert.deepEqual(plans.slice(0, 10), plans.slice(10));
    assert.ok(plans.every(req => req.style === 'chosen style' && req.lyrics === ''));
  } finally {
    fs.rmSync(f.output, { recursive: true, force: true });
  }
});

test('only the optional baseline and control takes use the preview cap', async () => {
  const f = previewFixture();
  const { deps, calls } = mockDeps();
  await renderYue2JointPreview({ output: f.output, dataset: f.dataset, step: 4,
    options: { ...YUE2_JOINT_PREVIEW_DEFAULTS, enabled: true, baseline: true, control: true, previewMaxFrames: 3750 },
    arAdapter: 'ar.safetensors', narAdapter: 'nar.safetensors', deps });
  const renders = calls.filter(c => c.name === 'synth')
    .map(c => c.value as { plan_only?: boolean; preview_max_frames?: number })
    .filter(request => !request.plan_only);
  assert.deepEqual(renders.map(request => request.preview_max_frames), [undefined, 3750, 3750]);
});

test('previews decode with the picked VAE (rs-x3), not a forced Standard, and restore it', async () => {
  const f = previewFixture();
  const { deps, calls } = mockDeps();
  const persisted = deps.persisted();
  deps.persisted = () => ({ ...persisted, vae_variant: 'rs-x3' });
  await renderYue2JointPreview({ output: f.output, dataset: f.dataset, step: 4,
    options: { ...YUE2_JOINT_PREVIEW_DEFAULTS, enabled: true }, arAdapter: 'ar.safetensors', narAdapter: 'nar.safetensors', deps });
  const picks = calls.filter(c => c.name === 'select' || c.name === 'warm').map(c => (c.value as any).vae_variant);
  assert.ok(picks.length >= 3);
  assert.deepEqual([...new Set(picks)], ['rs-x3']);
  // The render request itself names it: the engine decodes a request without one on Standard.
  const renders = calls.filter(c => c.name === 'synth' && !(c.value as any).plan_only).map(c => (c.value as any).vae_variant);
  assert.ok(renders.length >= 1);
  assert.deepEqual([...new Set(renders)], ['rs-x3']);
});

test('previews render with the sampler snapshot, and junk keys are dropped', async () => {
  const opts = parseYue2JointPreviewOptions({ sampler: { yue2PlanTemperature: 0.7, yue2SemRepPenalty: 1.1,
    yue2CfgScale: '1.5', ditModel: 'x', yue2SemTopK: Infinity } }, 50);
  assert.deepEqual(opts.sampler, { yue2PlanTemperature: 0.7, yue2SemRepPenalty: 1.1, yue2CfgScale: '1.5' });
  const f = previewFixture();
  const { deps, calls } = mockDeps();
  await renderYue2JointPreview({ output: f.output, dataset: f.dataset, step: 4,
    options: { ...YUE2_JOINT_PREVIEW_DEFAULTS, enabled: true, sampler: opts.sampler },
    arAdapter: 'ar.safetensors', narAdapter: 'nar.safetensors', deps });
  const synths = calls.filter(c => c.name === 'synth').map(c => c.value as any);
  assert.ok(synths.length >= 2);  // the plan and the render
  for (const s of synths) {
    assert.equal(s.plan_temperature, 0.7);
    assert.equal(s.semantic_repetition_penalty, 1.1);
    assert.equal(s.cfg_scale, 1.5);
  }
});

test('previews clamp composer temperature to 1.0 when Top-K is unlimited', async () => {
  const f = previewFixture();
  const { deps, calls } = mockDeps();
  await renderYue2JointPreview({ output: f.output, dataset: f.dataset, step: 4,
    options: { ...YUE2_JOINT_PREVIEW_DEFAULTS, enabled: true, sampler: { yue2SemTopK: 0, yue2SemTemperature: 1.4 } },
    arAdapter: 'ar.safetensors', narAdapter: 'nar.safetensors', deps });
  const synths = calls.filter(c => c.name === 'synth').map(c => c.value as any);
  assert.ok(synths.length >= 1);
  for (const s of synths) {
    assert.equal(s.semantic_top_k, 0);
    assert.equal(s.semantic_temperature, 1);
  }
});

test('with no song picked, renderer skips an instrumental first track', async () => {
  const f = previewFixture();
  fs.writeFileSync(f.dataset, JSON.stringify({ items: [
    { id: 'intro', style: 'intro style', lyrics: '', instrumental: true },
    { id: 'song', style: 'song style', lyrics: 'sung lyrics' },
  ] }));
  const { deps, calls } = mockDeps();
  await renderYue2JointPreview({ output: f.output, dataset: f.dataset, step: 4,
    options: { ...YUE2_JOINT_PREVIEW_DEFAULTS, enabled: true },
    arAdapter: 'ar.safetensors', narAdapter: 'nar.safetensors', deps });
  const synth = calls.find(c => c.name === 'synth')?.value as any;
  assert.equal(synth.lyrics, 'sung lyrics');
  assert.equal(synth.style, 'song style');
});

function twoWavBatch(): Response {
  const body = Buffer.from('--B\r\nContent-Type: audio/wav\r\n\r\nRIFF-one\r\n--B\r\nContent-Type: audio/wav\r\n\r\nRIFF-two\r\n--B--\r\n');
  return new Response(body, { headers: { 'content-type': 'multipart/mixed; boundary=B' } });
}

test('shared sheet: both takes render in one batch, fixed seeds, first rung falls back to its own plan', async () => {
  const f = previewFixture();
  const { deps, calls } = mockDeps({ result: async () => twoWavBatch() });
  await renderYue2JointPreview({ output: f.output, dataset: f.dataset, step: 10,
    options: { ...YUE2_JOINT_PREVIEW_DEFAULTS, enabled: true, takes: 2, sharedSheet: true },
    arAdapter: 'ar', narAdapter: 'nar', deps });
  const synths = calls.filter(c => c.name === 'synth').map(c => c.value as any);
  const plans = synths.filter(s => s.plan_only);
  assert.deepEqual(plans.map(s => s.seed).slice(0, 3), [424242, 424242 + 7919, 424242 + 2 * 7919]);
  const render = synths.find(s => s.songs);
  assert.equal(render.songs.length, 2);
  assert.equal(render.songs[1].seed, 424243);
  const recs = listYue2JointPreviews(f.output).filter(r => r.step === 10);
  assert.equal(recs.length, 2);
  // The empty mock plan is never accepted, so no shared sheet is written.
  assert.equal(recs.every(r => r.sheet === 'own' && r.status === 'done'), true);
  assert.equal(fs.existsSync(path.join(f.output, 'previews', 'shared-sheet.json')), false);
});

test('shared sheet: a later rung renders take 2 from the ladder sheet', async () => {
  const f = previewFixture();
  fs.mkdirSync(path.join(f.output, 'previews'), { recursive: true });
  fs.writeFileSync(path.join(f.output, 'previews', 'shared-sheet.json'), JSON.stringify({ step: 10, seed: 424242, abc: 'SHEET' }));
  const { deps, calls } = mockDeps({ result: async () => twoWavBatch() });
  await renderYue2JointPreview({ output: f.output, dataset: f.dataset, step: 20,
    options: { ...YUE2_JOINT_PREVIEW_DEFAULTS, enabled: true, takes: 2, sharedSheet: true },
    arAdapter: 'ar', narAdapter: 'nar', deps });
  const render = calls.map(c => c.value as any).find(v => v?.songs);
  assert.equal(render.songs[1].abc, 'SHEET');
  const shared = listYue2JointPreviews(f.output).find(r => r.step === 20 && r.sheet === 'shared');
  assert.equal(shared?.sheetStep, 10);
  assert.ok(shared?.file?.endsWith('-shared.wav'));
  assert.equal(fs.readFileSync(path.join(f.output, 'previews', shared!.file!), 'utf8'), 'RIFF-two');
});

test('two takes: take 1 on the fixed seed, take 2 on a fresh random seed', async () => {
  const seedsFor = async (step: number, fixedTakes?: number) => {
    const f = previewFixture();
    const { deps } = mockDeps();
    await renderYue2JointPreview({ output: f.output, dataset: f.dataset, step,
      options: { ...YUE2_JOINT_PREVIEW_DEFAULTS, enabled: true, takes: 2, ...(fixedTakes !== undefined ? { fixedTakes } : {}) },
      arAdapter: 'ar', narAdapter: 'nar', deps });
    return listYue2JointPreviews(f.output).filter(r => r.step === step).sort((a, b) => a.createdAt - b.createdAt || Number(a.seedKind === 'random') - Number(b.seedKind === 'random'));
  };
  const a = await seedsFor(10), b = await seedsFor(20);
  for (const recs of [a, b]) assert.deepEqual(recs.map(r => r.seedKind), ['fixed', 'random']);
  assert.equal(a[0].seed, 424242);
  assert.equal(b[0].seed, 424242);
  assert.notEqual(a[1].seed, 424242);
  assert.notEqual(a[1].seed, b[1].seed);
  // A rung that already has its fixed take: Render adds random takes only.
  assert.deepEqual((await seedsFor(30, 0)).map(r => r.seedKind), ['random', 'random']);
});

test('renderer cancels a polling job on render failure and still unloads', async () => {
  const f = previewFixture();
  let polls = 0;
  const { deps, calls } = mockDeps({ poll: async () => { if (polls++ === 0) throw new Error('poll broke'); return { status: 'cancelled' }; } });
  await assert.rejects(() => renderYue2JointPreview({ output: f.output, dataset: f.dataset, step: 5,
    options: { ...YUE2_JOINT_PREVIEW_DEFAULTS, enabled: true }, arAdapter: 'ar', narAdapter: 'nar', deps }), /poll broke/);
  assert.equal(calls.some(c => c.name === 'cancel'), true);
  assert.equal(calls.some(c => c.name === 'unload'), true);
  assert.equal(listYue2JointPreviews(f.output)[0]?.status, 'failed');
});

test('renderer aborts before synth and reports cleanup failure', async () => {
  const f = previewFixture();
  const controller = new AbortController(); controller.abort();
  const { deps, calls } = mockDeps({ unload: async () => { calls.push({ name: 'unload' }); return null; } });
  await assert.rejects(() => renderYue2JointPreview({ output: f.output, dataset: f.dataset, step: 6,
    options: { ...YUE2_JOINT_PREVIEW_DEFAULTS, enabled: true }, arAdapter: 'ar', narAdapter: 'nar', signal: controller.signal, deps }),
    (err: unknown) => err instanceof Yue2PreviewCleanupError);
  assert.equal(calls.some(c => c.name === 'synth'), false);
  assert.equal(calls.some(c => c.name === 'unload'), true);
});

test('a preview gets one cached MP3 beside its WAV, and pruning removes both', async () => {
  if (!getFFmpegPath()) return;
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'yue2-mp3-'));
  fs.mkdirSync(path.join(root, 'previews'));
  const rate = 48000, frames = rate / 2;
  const wav = Buffer.alloc(44 + frames * 2);
  wav.write('RIFF', 0); wav.writeUInt32LE(36 + frames * 2, 4); wav.write('WAVEfmt ', 8);
  wav.writeUInt32LE(16, 16); wav.writeUInt16LE(1, 20); wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(rate, 24); wav.writeUInt32LE(rate * 2, 28); wav.writeUInt16LE(2, 32); wav.writeUInt16LE(16, 34);
  wav.write('data', 36); wav.writeUInt32LE(frames * 2, 40);
  const file = path.join(root, 'previews', 'step-10-artist.wav');
  fs.writeFileSync(file, wav);
  const [a, b] = await Promise.all([yue2JointPreviewMp3(file), yue2JointPreviewMp3(file)]);
  assert.equal(a, file.replace(/\.wav$/, '.mp3'));
  assert.equal(b, a);
  assert.ok(fs.statSync(a!).size > 0);
  recordYue2JointPreview(root, { id: 'p1', step: 10, kind: 'artist', status: 'done', file: 'step-10-artist.wav', seconds: 1, seed: 1, previewMaxFrames: 25, createdAt: 1, updatedAt: 1 } as Parameters<typeof recordYue2JointPreview>[1]);
  pruneYue2JointPreviews(root, 20);
  assert.equal(fs.existsSync(file), false);
  assert.equal(fs.existsSync(a!), false);
  fs.rmSync(root, { recursive: true, force: true });
});


test('preview AR scale defaults to 0.6 and reaches adapter selection with NAR at unity', async () => {
  for (const arScale of [undefined, 0, 0.85]) {
    const f = previewFixture();
    const { deps, calls } = mockDeps();
    const options = parseYue2JointPreviewOptions({ enabled: true, arScale }, 50);
    await renderYue2JointPreview({ output: f.output, dataset: f.dataset, step: 4,
      options, arAdapter: 'ar.safetensors', narAdapter: 'nar.safetensors', deps });
    const selected = calls.find(c => c.name === 'select')?.value as { lm_adapter: Array<{ path: string; scales: Record<string, number> }> };
    const unity = { global: 1, attn: 1, mlp: 1, early: 1, mid: 1, late: 1 };
    assert.deepEqual(selected.lm_adapter, [
      { path: 'ar.safetensors', scales: { ...unity, global: arScale ?? 0.6 } },
      { path: 'nar.safetensors', scales: unity },
    ]);
  }
});
