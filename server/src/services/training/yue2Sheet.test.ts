import './testTrainingDir.js';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test, { beforeEach } from 'node:test';
import { listBackends } from '../backends/registry.js';
import { runYue2CoverSheetJob } from './yue2ArTrainRunner.js';
import { createJob, type TrainingJob } from './labelingQueue.js';
import { gpuLaneOwner, runOnGpuLane } from '../generation/gpuLane.js';
import { _setEvictionBackends } from '../generation/residency.js';
import { type RelayState, runYue2AceTrain } from './yue2TrainRunner.js';
import {
  buildYue2SheetArgs, readYue2AbcStatus, readYue2CoverAbc, setSheetTranscriberSource, writeYue2CoverSheetManifest, yue2SheetsDone,
  type ResolvedYue2SheetOptions,
} from './yue2Sheet.js';

beforeEach(t => {
  assert.ok('mock' in t);
  // The runner is mocked below, but fallback also evicts other backends.
  // Stub those releases so a unit test cannot unload the dev engine's models.
  for (const backend of listBackends()) {
    if (backend.releaseVram) t.mock.method(backend as Required<typeof backend>, 'releaseVram', async () => {});
  }
  const network = t.mock.method(globalThis, 'fetch', async () => {
    throw new Error('SheetSage unit tests must not contact the network');
  });
  // Some clients swallow fetch errors, so throwing alone cannot enforce isolation.
  t.after(() => assert.equal(network.mock.callCount(), 0, 'SheetSage tests made no network requests'));
});

const trainingOptions: ResolvedYue2SheetOptions = {
  manifest: 'training.json', only: '', force: false, fast: false, datasetSlug: 'fixture',
};

// The fallback path evicts the other families before it retries. These tests
// are about the engine stop and the queue, and no engine is listening here, so
// give the eviction nothing to free instead of timing out on HTTP.
_setEvictionBackends(() => []);

test('dataset sheet arguments keep the full-score default', () => {
  const args = buildYue2SheetArgs(trainingOptions);
  assert.equal(args.includes('--melody-only'), false);
  assert.deepEqual(buildYue2SheetArgs({ ...trainingOptions, melodyOnly: false }), args);
});

test('cover sheet arguments request melody-only notation', () => {
  const args = buildYue2SheetArgs({ ...trainingOptions, melodyOnly: true });
  assert.equal(args.filter(arg => arg === '--melody-only').length, 1);
});

test('SheetSage2-Refined arguments: --refined, and --key-mode only with it', () => {
  assert.equal(buildYue2SheetArgs(trainingOptions).includes('--refined'), false);
  assert.deepEqual(buildYue2SheetArgs({ ...trainingOptions, refined: true, keyMode: true }).slice(-2), ['--refined', '--key-mode']);
  assert.equal(buildYue2SheetArgs({ ...trainingOptions, keyMode: true }).includes('--key-mode'), false);
});

test('labelling and the AR sheet stage follow the stored transcriber choice', () => {
  setSheetTranscriberSource(() => ({ refined: true, keyMode: true }));
  try {
    // No refined field: the Models dropdown's stored choice decides.
    assert.deepEqual(buildYue2SheetArgs(trainingOptions).slice(-2), ['--refined', '--key-mode']);
    assert.equal(buildYue2SheetArgs({ ...trainingOptions, refined: false }).includes('--refined'), false);
  } finally {
    setSheetTranscriberSource(() => ({ refined: false, keyMode: false }));
  }
});

// docs/audits/COVER_VOCAL_12ST_AUDIT_1224.md Item 2: the engine's Refined +12
// lift has a register gate, and the server had no way to ask for it.
test('Refined register gate: --octave-register-gate [--register-floor N], only with --refined', () => {
  const gate = (o: Partial<ResolvedYue2SheetOptions>) => {
    const a = buildYue2SheetArgs({ ...trainingOptions, ...o });
    const i = a.indexOf('--octave-register-gate');
    const f = a.indexOf('--register-floor');
    return { gate: i >= 0, floor: f >= 0 ? a[f + 1] : null, afterRefined: i > a.indexOf('--refined') };
  };
  // Default off: unchanged argv.
  assert.deepEqual(gate({ refined: true }), { gate: false, floor: null, afterRefined: false });
  assert.deepEqual(gate({ refined: true, registerGate: true }), { gate: true, floor: null, afterRefined: true });
  assert.deepEqual(gate({ refined: true, registerGate: true, registerFloor: 67 }), { gate: true, floor: '67', afterRefined: true });
  // The engine rejects the gate without --refined and a floor without the gate.
  assert.deepEqual(gate({ refined: false, registerGate: true, registerFloor: 67 }), { gate: false, floor: null, afterRefined: false });
  assert.deepEqual(gate({ refined: true, registerFloor: 67 }), { gate: false, floor: null, afterRefined: false });
  // The engine accepts a floor of 0-127 only; a bad value fails here, not minutes into a cover.
  for (const bad of [128, -1, 60.5, Number.NaN]) {
    assert.throws(() => buildYue2SheetArgs({ ...trainingOptions, refined: true, registerGate: true, registerFloor: bad }), RangeError, String(bad));
  }
  // The stored transcriber choice carries the gate too.
  setSheetTranscriberSource(() => ({ refined: true, keyMode: false, registerGate: true, registerFloor: 64 }));
  try {
    assert.deepEqual(buildYue2SheetArgs(trainingOptions).slice(-4), ['--refined', '--octave-register-gate', '--register-floor', '64']);
  } finally {
    setSheetTranscriberSource(() => ({ refined: false, keyMode: false }));
  }
});

test('a cover source gets a private one-source manifest and usable ABC', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'yue2-cover-sheet-'));
  try {
    const audio = path.join(root, 'source.wav');
    fs.writeFileSync(audio, 'audio fixture');
    const { manifest, name } = writeYue2CoverSheetManifest(audio, path.join(root, 'job'));
    assert.deepEqual(JSON.parse(fs.readFileSync(manifest, 'utf8')), {
      sources: [{ name: 'source.wav', source: audio }],
    });
    fs.writeFileSync(manifest, JSON.stringify({ sources: [{ name, source: audio, abc: 'X:1\nK:C' }] }));
    assert.equal(readYue2CoverAbc(manifest, name), 'X:1\nK:C');
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
});

test('abc_error fails cover transcription even when ABC is present', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'yue2-cover-error-'));
  try {
    const manifest = path.join(root, 'cover.json');
    fs.writeFileSync(manifest, JSON.stringify({ sources: [{ name: 'source', abc: 'X:1', abc_error: 'notation failed' }] }));
    assert.throws(() => readYue2CoverAbc(manifest, 'source'), /notation failed/);
    fs.writeFileSync(manifest, JSON.stringify({ sources: [{ name: 'source', abc: 'X:1', abc_error: '  ' }] }));
    assert.throws(() => readYue2CoverAbc(manifest, 'source'), /unknown notation error/);
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
});

test('blank ABC fails cover transcription', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'yue2-cover-blank-'));
  try {
    const manifest = path.join(root, 'cover.json');
    fs.writeFileSync(manifest, JSON.stringify({ sources: [{ name: 'source', abc: '   ' }] }));
    assert.throws(() => readYue2CoverAbc(manifest, 'source'), /returned no ABC/);
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
});

function coverRunFixture() {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'yue2-cover-fallback-'));
  const audio = path.join(root, 'source.wav');
  const jobDir = path.join(root, 'job');
  fs.writeFileSync(audio, 'audio fixture');
  const job = createJob('yue2-sheet', 'cover:test', [], {});
  const writeAbc = () => fs.writeFileSync(path.join(jobDir, 'cover-sheet.json'),
    JSON.stringify({ sources: [{ name: 'source.wav', source: audio, abc: 'X:1\nK:C\nC|' }] }));
  return { root, audio, jobDir, job, writeAbc };
}

type CoverRun = typeof runYue2AceTrain;
function mockCoverRun(action: (call: number, stopEngine: boolean, args: string[],
  onLine: (line: string, st: RelayState) => void, st: RelayState) => Promise<void>): CoverRun {
  let calls = 0;
  return async <S extends RelayState>(
    _job: TrainingJob, _kind: string, args: string[], _idleMs: number,
    _verify: () => string | null, onLine: (line: string, st: S) => void,
    st: S, _env?: NodeJS.ProcessEnv, stopEngine: boolean | 'held' = true,
  ): Promise<S> => {
    await action(++calls, stopEngine === true, args, onLine as (line: string, st: RelayState) => void, st);
    return st;
  };
}

test('successful cover transcription keeps the engine and never takes the generation lane', async () => {
  const f = coverRunFixture();
  try {
    let calls = 0;
    const run = mockCoverRun(async (_call, stopEngine, args) => {
      calls++;
      assert.equal(stopEngine, false);
      assert.equal(args.includes('--melody-only'), false);
      assert.equal(gpuLaneOwner(), null);
      f.writeAbc();
    });
    assert.equal(await runYue2CoverSheetJob(f.job, f.audio, f.jobDir,
      { missingModels: () => [], run }), 'X:1\nK:C\nC|');
    assert.equal(calls, 1);
  } finally { fs.rmSync(f.root, { recursive: true, force: true }); }
});

test('only a SheetSage2 load failure retries with the engine stopped inside the generation lane', async () => {
  const f = coverRunFixture();
  try {
    const stops: boolean[] = [];
    const run = mockCoverRun(async (call, stopEngine, args, onLine, st) => {
      stops.push(stopEngine);
      if (call === 1) {
        onLine('[yue2-sheet] SheetSage2 load failed (model): backend buffer allocation failed', st);
        throw new Error(st.fatalMessage);
      }
      assert.equal(gpuLaneOwner()?.family, 'yue2');
      assert.equal(args.includes('--force'), false);
      f.writeAbc();
    });
    assert.equal(await runYue2CoverSheetJob(f.job, f.audio, f.jobDir,
      { missingModels: () => [], run }), 'X:1\nK:C\nC|');
    assert.deepEqual(stops, [false, true]);
    assert.equal(gpuLaneOwner(), null);
  } finally { fs.rmSync(f.root, { recursive: true, force: true }); }
});

test('other cover failures neither retry nor stop the engine', async () => {
  const f = coverRunFixture();
  try {
    let calls = 0;
    const run = mockCoverRun(async (_call, stopEngine, _args, onLine, st) => {
      calls++;
      assert.equal(stopEngine, false);
      onLine('[yue2-sheet] cannot decode source', st);
      throw new Error('cannot decode source');
    });
    await assert.rejects(runYue2CoverSheetJob(f.job, f.audio, f.jobDir,
      { missingModels: () => [], run }), /cannot decode source/);
    assert.equal(calls, 1);
    assert.equal(gpuLaneOwner(), null);
  } finally { fs.rmSync(f.root, { recursive: true, force: true }); }
});

for (const retryThrows of [false, true]) {
  test(`a render queued during fallback waits for engine restart (${retryThrows ? 'retry throws' : 'retry succeeds'})`, async () => {
    const f = coverRunFixture();
    try {
      let enterRetry!: () => void;
      const retryEntered = new Promise<void>(resolve => { enterRetry = resolve; });
      let completeRestart!: () => void;
      const restart = new Promise<void>(resolve => { completeRestart = resolve; });
      let engineStopped = false;
      const run = mockCoverRun(async (call, stopEngine, _args, onLine, st) => {
        if (call === 1) {
          assert.equal(stopEngine, false);
          onLine('[yue2-sheet] SheetSage2 load failed (model): backend buffer allocation failed', st);
          throw new Error(st.fatalMessage);
        }
        assert.equal(stopEngine, true);
        engineStopped = true;
        enterRetry();
        await restart; // Models runYue2AceTrain resolving only after its restart finally.
        engineStopped = false;
        if (retryThrows) throw new Error('retry failed');
        f.writeAbc();
      });
      const cover = runYue2CoverSheetJob(f.job, f.audio, f.jobDir,
        { missingModels: () => [], run });
      await retryEntered;
      let rendered = false;
      const render = runOnGpuLane(async () => {
        assert.equal(engineStopped, false);
        rendered = true;
      }, { family: 'yue2', label: 'queued render' });
      await Promise.resolve();
      assert.equal(rendered, false);
      completeRestart();
      if (retryThrows) await assert.rejects(cover, /retry failed/);
      else assert.equal(await cover, 'X:1\nK:C\nC|');
      await render;
      assert.equal(rendered, true);
    } finally { fs.rmSync(f.root, { recursive: true, force: true }); }
  });
}

test('development fallback hook reruns a completed cover with force', async () => {
  const f = coverRunFixture();
  const oldDev = process.env.HOT_STEP_DEV;
  const oldForce = process.env.HOTSTEP_YUE2_COVER_FORCE_FALLBACK;
  try {
    process.env.HOT_STEP_DEV = '1';
    process.env.HOTSTEP_YUE2_COVER_FORCE_FALLBACK = '1';
    const stops: boolean[] = [];
    const run = mockCoverRun(async (_call, stopEngine, args) => {
      stops.push(stopEngine);
      assert.equal(args.includes('--force'), stopEngine);
      if (!stopEngine) f.writeAbc();
    });
    assert.equal(await runYue2CoverSheetJob(f.job, f.audio, f.jobDir,
      { missingModels: () => [], run }), 'X:1\nK:C\nC|');
    assert.deepEqual(stops, [false, true]);
  } finally {
    if (oldDev === undefined) delete process.env.HOT_STEP_DEV; else process.env.HOT_STEP_DEV = oldDev;
    if (oldForce === undefined) delete process.env.HOTSTEP_YUE2_COVER_FORCE_FALLBACK;
    else process.env.HOTSTEP_YUE2_COVER_FORCE_FALLBACK = oldForce;
    fs.rmSync(f.root, { recursive: true, force: true });
  }
});

test('lead sheets count as done from per-source state even when the root abc_present flag is gone', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'sheets-done-'));
  const file = path.join(dir, 'yue2_preprocess.json');
  try {
    // A latent re-cut rewrote the root (no abc_present); sources keep their sheets.
    fs.writeFileSync(file, JSON.stringify({ codec_ids_present: false, sources: [{ name: 'a', abc: 'X:1' }, { name: 'b', abc_error: 'no beats' }] }));
    assert.equal(yue2SheetsDone(readYue2AbcStatus(file)), true);
    fs.writeFileSync(file, JSON.stringify({ abc_present: true, sources: [{ name: 'a', abc: 'X:1' }, { name: 'b' }] }));
    assert.equal(yue2SheetsDone(readYue2AbcStatus(file)), false, 'an untouched source is not done');
    assert.equal(yue2SheetsDone(null), false);
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});
