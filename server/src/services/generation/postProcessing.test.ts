import { test } from 'node:test';
import assert from 'node:assert/strict';
import { normalizePpParams } from './postProcessing.js';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { config } from '../../config.js';
import { aceClient } from '../aceClient.js';
import { encodeWav, readWav } from './audioLevel.js';
import { runPostProcessingChain, scoreRawTracks } from './postProcessing.js';
import { requestedPpStages, startRePostProcess } from './rePostProcess.js';

test('raw scoring returns one result per track and tolerates missing audio', t => {
  const dir = fs.mkdtempSync(path.resolve('.tmp-raw-quality-'));
  t.mock.getter(config.data, 'audioDir', () => dir);
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  fs.writeFileSync(path.join(dir, 'raw.wav'), encodeWav({ channels: [new Float32Array(4096).fill(0.1)],
    sampleRate: 44100, numChannels: 1, sourceFormat: 's16' }, 's16'));
  const scores = scoreRawTracks(['/audio/raw.wav', '/audio/missing.wav'], () => {});
  assert.equal(typeof scores[0].unmastered?.score, 'number');
  assert.deepEqual(scores[1], {});
});

// The ONNX StableStep backend is retired: a saved 'onnx' must load as 'auto'
// (GGML), so no request built from an old profile can ask the engine for ONNX.
test('normalizePpParams: stableStepBackend keeps only gguf, everything else is auto', () => {
  const backend = (v: unknown) => normalizePpParams({ stableStepBackend: v }, []).stableStepBackend;
  assert.equal(backend('onnx'), 'auto');
  assert.equal(backend('gguf'), 'gguf');
  assert.equal(backend('auto'), 'auto');
  assert.equal(backend(undefined), 'auto');
  assert.equal(backend('trt'), 'auto');
});

test('refiner settings normalize and re-process identifies the GPU stage', () => {
  const defaults = normalizePpParams({}, []);
  assert.equal(defaults.mm3RefinerEnabled, false);
  assert.equal(defaults.mm3RefinerSteps, 32);
  const saved = normalizePpParams({ mm3RefinerEnabled: true, mm3RefinerWindowSeconds: 0,
    mm3RefinerOverlapSeconds: 0, mm3RefinerMix: 0.5 }, []);
  assert.equal(saved.mm3RefinerWindowSeconds, 0);
  assert.equal(saved.mm3RefinerOverlapSeconds, 0);
  assert.equal(requestedPpStages(saved)[0], 'MM3 refiner');
  assert.ok(!requestedPpStages({ ...saved, mm3RefinerMix: 0 }).includes('MM3 refiner'));
});

test('refiner processes only a copy, ahead of the existing chain; bypasses are byte-exact', async t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'mm3-refiner-chain-'));
  t.mock.getter(config.data, 'audioDir', () => dir);
  t.mock.getter(config.vst, 'chainFile', () => path.join(dir, 'empty-vst-chain.json'));
  t.after(() => { fs.rmSync(dir, { recursive: true, force: true }); });
  const source = encodeWav({ channels: [new Float32Array(129).fill(0.1)], sampleRate: 44100,
    numChannels: 1, sourceFormat: 's16' }, 's16');
  fs.writeFileSync(path.join(dir, 'raw.wav'), source);
  let called = 0;
  const refined = encodeWav({ channels: [new Float32Array(129).fill(0.2)], sampleRate: 44100,
    numChannels: 1, sourceFormat: 'f32' }, 'f32');
  t.mock.method(aceClient, 'submitMm3Refine', async () => { called++; return 'refine-job'; });
  t.mock.method(aceClient, 'pollJob', async () => ({ status: 'done' }));
  t.mock.method(aceClient, 'getJobResult', async () => new Response(refined));
  for (const params of [{ postProcessingEnabled: false, mm3RefinerEnabled: true },
    { mm3RefinerEnabled: false }, { mm3RefinerEnabled: true, mm3RefinerMix: 0 }]) {
    const result = await runPostProcessingChain(['/audio/raw.wav'], params, 1, 'test', () => {}, () => {});
    assert.deepEqual(result.masteredUrls, ['']);
    assert.deepEqual(fs.readFileSync(path.join(dir, 'raw.wav')), source);
  }
  assert.equal(called, 0);
  const result = await runPostProcessingChain(['/audio/raw.wav'], { mm3RefinerEnabled: true },
    1, 'test', () => {}, () => {});
  assert.deepEqual(result.masteredUrls, ['/audio/raw_mastered.wav']);
  assert.deepEqual(fs.readFileSync(path.join(dir, 'raw_mastered.wav')), refined);
  assert.deepEqual(fs.readFileSync(path.join(dir, 'raw.wav')), source);
  assert.equal(called, 1);
  const lifter = t.mock.method(aceClient, 'submitSpectralLifter', async (input: Buffer) => {
    assert.deepEqual(input, refined, 'the next stage must consume the refined copy');
    return input;
  });
  await runPostProcessingChain(['/audio/raw.wav'], { mm3RefinerEnabled: true, spectralLifterEnabled: true },
    1, 'test', () => {}, () => {});
  assert.equal(lifter.mock.callCount(), 1);
  t.mock.method(aceClient, 'submitMm3Refine', async () => { throw new Error('501: no style source'); });
  const skipped = await runPostProcessingChain(['/audio/raw.wav'], { mm3RefinerEnabled: true },
    1, 'test', () => {}, () => {});
  assert.deepEqual(skipped.masteredUrls, ['']);
  assert.match(skipped.warnings?.[0] ?? '', /501: no style source/);
  assert.deepEqual(fs.readFileSync(path.join(dir, 'raw.wav')), source);
  const reprocess = startRePostProcess({ id: 'refiner-fixture', audio_url: '/audio/raw.wav',
    generation_params: '{}' }, { mm3RefinerEnabled: true });
  const deadline = Date.now() + 2000;
  while ((reprocess.status === 'pending' || reprocess.status === 'running') && Date.now() < deadline) {
    await new Promise(resolve => setTimeout(resolve, 10));
  }
  assert.equal(reprocess.status, 'succeeded', reprocess.error);
  assert.match(reprocess.warnings?.[0] ?? '', /501: no style source/);
  assert.equal(reprocess.masteredAudioUrl, undefined);
  assert.deepEqual(fs.readFileSync(path.join(dir, 'raw.wav')), source);
});

test('Hissyfilter runs first, strength 0 skips it, missing weights only warn', async t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hissy-chain-'));
  t.mock.getter(config.data, 'audioDir', () => dir);
  t.mock.getter(config.vst, 'chainFile', () => path.join(dir, 'empty-vst-chain.json'));
  t.after(() => { fs.rmSync(dir, { recursive: true, force: true }); });
  const source = encodeWav({ channels: [new Float32Array(129).fill(0.1)], sampleRate: 48000,
    numChannels: 1, sourceFormat: 's16' }, 's16');
  const filtered = encodeWav({ channels: [new Float32Array(129).fill(0.05)], sampleRate: 48000,
    numChannels: 1, sourceFormat: 'f32' }, 'f32');
  fs.writeFileSync(path.join(dir, 'raw.wav'), source);
  const strengths: number[] = [];
  const hissy = t.mock.method(aceClient, 'submitHissyfilter', async (input: Buffer, strength: number) => {
    assert.deepEqual(input, source, 'Hissyfilter must see the raw render');
    strengths.push(strength);
    return { status: 200, body: filtered };
  });
  const lifter = t.mock.method(aceClient, 'submitSpectralLifter', async (input: Buffer) => {
    assert.deepEqual(input, filtered, 'the next stage must consume the filtered copy');
    return input;
  });
  const params = { hissyEnabled: true, hissyStrength: 2, spectralLifterEnabled: true };
  assert.deepEqual(requestedPpStages(params).slice(0, 2), ['Hissyfilter', 'Spectral Lifter']);
  const result = await runPostProcessingChain(['/audio/raw.wav'], params, 1, 'test', () => {}, () => {});
  assert.deepEqual(result.masteredUrls, ['/audio/raw_mastered.wav']);
  assert.deepEqual(strengths, [1.5], 'strength is clamped to 1.5');
  assert.equal(lifter.mock.callCount(), 1);

  const off = await runPostProcessingChain(['/audio/raw.wav'], { hissyEnabled: true, hissyStrength: 0 },
    1, 'test', () => {}, () => {});
  assert.deepEqual(off.masteredUrls, ['']);
  assert.deepEqual(requestedPpStages({ hissyEnabled: true, hissyStrength: 0 }), []);
  assert.equal(hissy.mock.callCount(), 1);

  t.mock.method(aceClient, 'submitHissyfilter', async () => ({ status: 501, body: 'not installed' }));
  const missing = await runPostProcessingChain(['/audio/raw.wav'], { hissyEnabled: true },
    1, 'test', () => {}, () => {});
  assert.deepEqual(missing.masteredUrls, ['']);
  assert.match(missing.warnings?.[0] ?? '', /weights are not installed/);
  assert.deepEqual(fs.readFileSync(path.join(dir, 'raw.wav')), source);
});

test('Hissyfilter filters the untrimmed render, then repeats the trim; real failures surface', async t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hissy-trim-'));
  t.mock.getter(config.data, 'audioDir', () => dir);
  t.mock.getter(config.vst, 'chainFile', () => path.join(dir, 'empty-vst-chain.json'));
  t.after(() => { fs.rmSync(dir, { recursive: true, force: true }); });
  const wav = (n: number) => encodeWav({ channels: [new Float32Array(n).fill(0.5)], sampleRate: 48000,
    numChannels: 1, sourceFormat: 's16' }, 's16');
  const untrimmed = wav(960);
  fs.writeFileSync(path.join(dir, 'raw.wav'), wav(600));
  fs.writeFileSync(path.join(dir, 'raw.wav.prehissy.wav'), untrimmed);
  let seen: Buffer | undefined;
  t.mock.method(aceClient, 'submitHissyfilter', async (input: Buffer) => { seen = input; return { status: 200, body: input }; });
  const pre = { source: path.join(dir, 'raw.wav.prehissy.wav'), trimSample: 600, fadeSamples: 100 };
  // A request field of the same name is ignored: the untrimmed source is server-internal.
  const ignored = await runPostProcessingChain(['/audio/raw.wav'], { hissyEnabled: true, hissyPreTrim: [pre] } as any,
    1, 'test', () => {}, () => {});
  assert.equal(seen?.length, fs.readFileSync(path.join(dir, 'raw.wav')).length, 'request fields never pick the input');
  assert.equal(readWav(path.join(dir, 'raw_mastered.wav')).channels[0].length, 600);
  assert.equal(ignored.masteredUrls[0], '/audio/raw_mastered.wav');
  fs.rmSync(path.join(dir, 'raw_mastered.wav'), { force: true });
  const result = await runPostProcessingChain(['/audio/raw.wav'], { hissyEnabled: true },
    1, 'test', () => {}, () => {}, undefined, { hissyPreTrim: [pre] });
  assert.deepEqual(seen, untrimmed, 'Hissyfilter must see the untrimmed render');
  const out = readWav(path.join(dir, 'raw_mastered.wav'));
  assert.equal(result.masteredUrls[0], '/audio/raw_mastered.wav');
  assert.equal(out.channels[0].length, 600, 'the trim is repeated on the filtered copy');
  assert.ok(Math.abs(out.channels[0][499] - 0.5) < 1e-3 && Math.abs(out.channels[0][599]) < 0.05, 'and so is the fade');
  assert.ok(!fs.readdirSync(dir).some(f => f.endsWith('.hissy.tmp.wav')), 'no staged file left');

  // A trim that throws must not leave the overlength filtered audio as the master.
  fs.rmSync(path.join(dir, 'raw_mastered.wav'), { force: true });
  t.mock.method(aceClient, 'submitHissyfilter', async () => ({ status: 200, body: Buffer.from('not a wav') }));
  const broken = await runPostProcessingChain(['/audio/raw.wav'], { hissyEnabled: true },
    1, 'test', () => {}, () => {}, undefined, { hissyPreTrim: [pre] });
  assert.deepEqual(broken.masteredUrls, ['']);
  assert.match(broken.errors?.[0] ?? '', /Hissyfilter/);

  fs.rmSync(path.join(dir, 'raw_mastered.wav'), { force: true });
  t.mock.method(aceClient, 'submitHissyfilter', async () => ({ status: 500, body: 'graph allocation failed' }));
  const failed = await runPostProcessingChain(['/audio/raw.wav'], { hissyEnabled: true }, 1, 'test', () => {}, () => {});
  assert.deepEqual(failed.masteredUrls, ['']);
  assert.equal(failed.warnings, undefined);
  assert.match(failed.errors?.[0] ?? '', /graph allocation failed/);
  const reprocess = startRePostProcess({ id: 'hissy-fixture', audio_url: '/audio/raw.wav',
    generation_params: '{}' }, { hissyEnabled: true });
  const deadline = Date.now() + 2000;
  while ((reprocess.status === 'pending' || reprocess.status === 'running') && Date.now() < deadline) {
    await new Promise(resolve => setTimeout(resolve, 10));
  }
  assert.equal(reprocess.status, 'failed');
  assert.match(reprocess.error ?? '', /graph allocation failed/);
});
