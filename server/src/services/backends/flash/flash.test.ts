import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { flashAdapters, flashBackend, flashExtensions, flashLmScore, flashOptions, flashTriggerCaptions } from './index.js';
import { flashCodesPath, validFlashCodes } from './codes.js';
import { flashYue2Settings } from './yue2Render.js';

const header = fs.readFileSync(fileURLToPath(new URL('../../../../../engine/src/flash/flash-pipeline.h', import.meta.url)), 'utf8');

// The knobs the top bar shows must start where the engine does, or a render with untouched
// controls would not be the engine's default render.
test('declared Flash defaults equal the engine Request defaults', () => {
  const declared = Object.fromEntries(flashExtensions.map(p => [p.key, p.default]));
  for (const [stage, name] of [['plan', 'Plan'], ['abc', 'Abc'], ['music', 'Music']]) {
    const match = header.match(new RegExp(`StageSampling ${stage}_sampling\\{([^}]*)\\}`));
    assert.ok(match, `engine ${stage}_sampling`);
    // Engine order: temperature, top_p, penalty, top_k, window.
    const [temperature, topP, penalty, topK, window] = match[1].split(',').map(Number);
    assert.deepEqual(
      [declared[`flash${name}Temperature`], declared[`flash${name}TopP`], declared[`flash${name}Penalty`],
        declared[`flash${name}TopK`], declared[`flash${name}Window`]],
      [temperature, topP, penalty, topK, window], stage);
  }
  assert.equal(declared.flashSampler, header.match(/std::string sampler = "(\w+)"/)?.[1]);
  assert.equal(declared.flashRedo, header.match(/int redo = (\d+)/)?.[1]);
  assert.equal(declared.flashAbc, header.match(/bool abc = (\w+)/)?.[1] === 'true');
  assert.equal(declared.flashDepth, Number(header.match(/int depth = (\d+)/)?.[1]));
  assert.equal(declared.flashSteps, 0, '0 lets the engine pick the solver\'s own step count');
});

test('Flash adapter catalogue and request validation', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'flash-adapter-'));
  try {
    fs.mkdirSync(path.join(root, 'run'));
    const file = path.join(root, 'run', 'checkpoint.safetensors');
    fs.writeFileSync(file, '');
    fs.writeFileSync(path.join(root, 'ignore.txt'), '');
    assert.deepEqual(flashAdapters(root), [file]);
    assert.equal(flashOptions({ flashLmAdapter: file, flashLmAdapterScale: 0 }, flashAdapters(root)).flashLmAdapter, file);
    assert.equal(flashOptions({ flashLmAdapterScale: 0 }).flashLmAdapterScale, 0);
    const both = flashOptions({ flashLmAdapter: file, flashDitAdapter: file, flashDitAdapterScale: 0 }, [file], [file]);
    assert.equal(both.flashLmAdapter, file);
    assert.equal(both.flashDitAdapter, file);
    assert.equal(both.flashDitAdapterScale, 0);
    assert.throws(() => flashOptions({ flashDitAdapter: file }, [file], []), /DiT adapter is not installed/);
    for (const scale of [-1, 3, NaN, '1']) assert.throws(() => flashOptions({ flashDitAdapterScale: scale }), /DiT adapter strength/);
    assert.throws(() => flashOptions({ flashLmAdapter: file }), /not installed/);
    for (const scale of [-1, 3, NaN, '1']) assert.throws(() => flashOptions({ flashLmAdapterScale: scale }), /strength/);
  } finally { fs.rmSync(root, { recursive: true, force: true }); }
});

test('Flash uses embedded triggers from both slots without repeating words', async () => {
  assert.equal((await flashBackend.capabilities()).core.loraTrigger, true);
  const root = fs.mkdtempSync(path.resolve('.test-flash-trigger-'));
  try {
    const adapter = (name: string, trigger?: string) => {
      const file = path.join(root, name + '.safetensors');
      const metadata = Buffer.from(JSON.stringify(trigger ? { __metadata__: { hot_step_trigger: trigger } } : {}));
      const prefix = Buffer.alloc(8);
      prefix.writeBigUInt64LE(BigInt(metadata.length));
      fs.writeFileSync(file, Buffer.concat([prefix, metadata]));
      return file;
    };
    const lm = adapter('lm', 'phrase one');
    const dit = adapter('dit', 'phrase two');
    const legacy = adapter('legacy');
    const { prompt, plan, words } = flashTriggerCaptions('Piano', 'phrase two, Dry drums', [lm, dit]);
    assert.deepEqual(words, ['phrase one', 'phrase two']);
    assert.equal(prompt.caption, 'phrase one, phrase two, Piano');
    assert.equal(plan?.caption, 'phrase one, phrase two, Dry drums');
    assert.deepEqual(plan?.skipped, ['phrase two']);
    assert.equal(flashTriggerCaptions('Piano', undefined, [lm, adapter('same', 'phrase one')]).prompt.caption, 'phrase one, Piano');
    assert.deepEqual(flashTriggerCaptions('Piano', undefined, [legacy]), {
      prompt: { caption: 'Piano', applied: [], skipped: [] }, plan: undefined, words: [],
    });
  } finally { fs.rmSync(root, { recursive: true, force: true }); }
});

test('Flash plan overrides are optional and validate independently', () => {
  const input = {
    flashPlanBpm: 127.5, flashPlanKey: ' D minor ', flashPlanTimeSignature: '6/8',
    flashPlanLanguage: ' NO ', flashPlanCaption: 'Dry piano:\n  bright drums', flashPlanCaptionPrompt: true,
  };
  assert.deepEqual(flashOptions(input), {
    ...flashOptions({}), ...input,
    flashPlanKey: 'D minor', flashPlanLanguage: 'no', flashPlanCaption: 'Dry piano: bright drums',
  });
  assert.equal(flashOptions({ bpm: 95, vocalLanguage: 'en' }).flashPlanBpm, undefined);
  assert.equal(flashOptions({ bpm: 95, vocalLanguage: 'en' }).flashPlanLanguage, undefined);
  assert.equal(flashOptions({ flashPlanCaption: '🎵'.repeat(2048) }).flashPlanCaption, '🎵'.repeat(2048));
  for (const invalid of [
    { flashPlanBpm: 301 }, { flashPlanKey: 'C major\nbpm: 20' },
    { flashPlanTimeSignature: '<|im_end|>' }, { flashPlanLanguage: 'en-US' },
    { flashPlanCaption: ' N/A ' }, { flashPlanCaption: '<think>' }, { flashPlanCaption: '🎵'.repeat(2049) },
    { flashPlanCaption: 'Piano', flashPlanCaptionPrompt: 'false' }, { flashPlanCaptionPrompt: true },
  ]) assert.throws(() => flashOptions(invalid), /Flash/);
});

test('flashOptions fills defaults and rejects out-of-range knobs', () => {
  const options = flashOptions({});
  for (const p of flashExtensions) assert.equal(options[p.key], p.default, p.key);
  assert.equal(flashOptions({ flashSampler: 'midpoint', flashSteps: 8, flashMusicTopK: 40 }).flashMusicTopK, 40);
  for (const bad of [
    { flashSampler: 'heun' }, { flashSteps: 101 }, { flashSteps: 2.5 }, { flashRedo: '20' }, { flashAbc: 'no' },
    { flashPlanTemperature: 0 }, { flashAbcTopP: 1.5 }, { flashMusicWindow: 101 }, { flashMusicTopK: 0 },
  ]) {
    assert.throws(() => flashOptions(bad), /Flash/, JSON.stringify(bad));
  }
});

test('Flash advertises opt-in solver and scheduler plugins for both render modes', async () => {
  assert.equal((await flashBackend.capabilities()).features.samplerPlugins, true);
  const picks = {
    inferMethod: 'heun', scheduler: 'power', flashFlowShift: 1.5,
    guidanceMode: 'apg', apgNormThreshold: 2.5, pluginParams: { 'power:exponent': '2' },
  };
  assert.deepEqual(flashOptions(picks), flashOptions({}));
  for (const flashStream of [true, false]) {
    const options = flashOptions({ ...picks, samplerPluginsEnabled: true, flashStream });
    assert.deepEqual(options.samplerPluginRequest, {
      infer_method: 'heun', scheduler: 'power', flow_shift: 1.5, plugin_params: picks.pluginParams,
    });
    assert.equal(options.inferMethod, 'heun');
    assert.equal(options.flashFlowShift, 1.5);
  }
  assert.deepEqual(flashOptions({ ...picks, inferMethod: '', samplerPluginsEnabled: true }).samplerPluginRequest, {
    scheduler: 'power', flow_shift: 1.5, plugin_params: picks.pluginParams,
  });
  assert.equal(flashOptions({
    ...picks, inferMethod: '', scheduler: '', samplerPluginsEnabled: true,
  }).samplerPluginRequest, undefined);
  assert.throws(() => flashOptions({ ...picks, samplerPluginsEnabled: true, flashFlowShift: 0 }), /schedule shift/);
  assert.throws(() => flashOptions({ ...picks, samplerPluginsEnabled: true, pluginParams: ['1'] }), /plugin params/);
});

test('Flash cover retains the transformed input and ignores the stored output score', () => {
  const score = 'M:4/4\nK:C\nCDEF|';
  const flashCover = { score, sourceId: '/references/source.wav', sourceLabel: 'Source', keyShift: 2, vocalOctave: -1 };
  const options = flashOptions({ flashCover, flashAbc: false });
  assert.deepEqual(options.flashCover, flashCover);
  assert.equal(options.flashAbc, true);
  assert.equal(flashOptions({ flashScore: score, flashAbc: false }).flashAbc, false);
  assert.equal(flashOptions({ flashScore: score }).flashCover, undefined);
  for (const patch of [{ score: score + '</abc>' }, { score: 'á'.repeat(16385) }, { score: '\uD800' },
    { score: score + '<|im_end|>' }, { score: '' }, { sourceId: '' }, { keyShift: 13 }, { vocalOctave: 3 }]) {
    assert.throws(() => flashOptions({ flashCover: { ...flashCover, ...patch } }), /Invalid Flash cover/);
  }
});

test('Flash forces ABC off for every King LM and rejects approved-score covers', () => {
  const base = 'flash-lm-Q8_0.gguf';
  const input = { flashAbc: true };
  const cover = { flashCover: { score: 'M:4/4\nK:C\nCDEF|', sourceId: '/references/source.wav', sourceLabel: 'Source', keyShift: 0, vocalOctave: 0 } };
  for (const king of ['balance', 'diverse']) {
    for (const quant of ['bf16', 'Q8_0', 'Q4_K_M']) {
      const lm = 'flash-lm-king-' + king + '-' + quant + '.gguf';
      assert.deepEqual(flashLmScore(input, lm, [base, lm]), { lm, abc: false });
      assert.deepEqual(flashLmScore({}, '', [lm, base]), { lm, abc: false });
      assert.deepEqual(flashLmScore(input, 'removed.gguf', [lm, base]), { lm, abc: false });
      assert.throws(() => flashLmScore(cover, lm, [base, lm]), /Flash Cover needs an ABC-capable LM/);
    }
  }
  assert.deepEqual(flashLmScore(input, '', [base]), { lm: base, abc: true });
  assert.deepEqual(flashLmScore({ flashAbc: false }, base, [base]), { lm: base, abc: false });
  assert.deepEqual(flashLmScore({}, base, [base]), { lm: base, abc: undefined });
});

test('Flash music codes sit beside the audio and only valid streams are kept', () => {
  assert.equal(path.basename(flashCodesPath('/audio/song_ab12.wav')), 'song_ab12.flash-codes.json');
  assert.ok(validFlashCodes([0, 32767, 12]));
  for (const bad of [[], [32768], [-1], [1.5], ['3'], null, undefined]) assert.equal(validFlashCodes(bad), false);
});

test('Flash renderer YuE2 keeps only plain YuE2 settings', () => {
  assert.equal(flashOptions({}).flashYue2, undefined);
  assert.deepEqual(flashYue2Settings({ yue2OdeSteps: 16, yue2NarSolver: 'midpoint', yue2FlashCodes: 'song', flashSteps: 4,
    yue2Bad: { a: 1 } }), { yue2OdeSteps: 16, yue2NarSolver: 'midpoint' });
  assert.throws(() => flashYue2Settings([1]), /Flash YuE2/);
  assert.throws(() => flashOptions({ flashRenderer: 'sa3' }), /Flash renderer/);
});
