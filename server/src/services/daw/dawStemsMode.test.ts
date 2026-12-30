// DAW generate mode 'stems': keep or remove named stems from a source clip, ACE only.
// The server maps it to the engine's extract task, one call per kept stem, and returns one take per
// stem. Validation: 400 for an unknown or empty pick, 400 for a non-ACE backend.
// Upstream is stubbed; no engine, no GPU.
// Run: npx tsx --test src/services/daw/dawStemsMode.test.ts
import test from 'node:test';
import assert from 'node:assert/strict';
import { __setCaller, __setPollMs, __test, getJob, submitGenerate } from './dawFacade.js';
import { DawError, parseDawRequest, toGenerateParams } from './dawSchema.js';
import { STEM_TRACK_NAMES } from '../../contracts/stemSeparation.js';

function status(fn: () => unknown): number | string {
  try { fn(); return 'no error'; } catch (e) { return e instanceof DawError ? e.status : `other: ${(e as Error).message}`; }
}
function message(fn: () => unknown): string {
  try { fn(); return ''; } catch (e) { return (e as Error).message; }
}

test('parse: stems keep and remove are accepted and normalised', () => {
  const k = parseDawRequest({ mode: 'stems', caption: '', stems: { op: 'keep', names: ['vocals', 'drums', 'vocals'] } });
  const r = parseDawRequest({ mode: 'stems', caption: '', stems: { op: 'remove', names: ['vocals'] } });
  console.log('keep:', JSON.stringify(k.stems), 'remove:', JSON.stringify(r.stems));
  assert.deepEqual(k.stems, { op: 'keep', names: ['vocals', 'drums'] });
  assert.deepEqual(r.stems, { op: 'remove', names: ['vocals'] });
});

test('parse: an empty pick, an unknown name, a bad op and removing everything are 400 with a clear message', () => {
  const cases: Array<[string, unknown]> = [
    ['no stems field', undefined],
    ['empty names', { op: 'keep', names: [] }],
    ['unknown name', { op: 'keep', names: ['kazoo'] }],
    ['bad op', { op: 'solo', names: ['vocals'] }],
    ['names not an array', { op: 'keep', names: 'vocals' }],
    ['remove all', { op: 'remove', names: [...STEM_TRACK_NAMES] }],
  ];
  const got = cases.map(([label, stems]) => {
    const body: any = { mode: 'stems', caption: '' };
    if (stems !== undefined) body.stems = stems;
    return `${label}: ${status(() => parseDawRequest(body))} "${message(() => parseDawRequest(body))}"`;
  });
  console.log(got.join('\n'));
  for (const [label, stems] of cases) {
    const body: any = { mode: 'stems', caption: '' };
    if (stems !== undefined) body.stems = stems;
    assert.equal(status(() => parseDawRequest(body)), 400, label);
  }
  assert.match(message(() => parseDawRequest({ mode: 'stems', caption: '', stems: { op: 'keep', names: [] } })), /at least one stem/);
  assert.match(message(() => parseDawRequest({ mode: 'stems', caption: '', stems: { op: 'keep', names: ['kazoo'] } })), /kazoo.*vocals/s);
});

test('params: stems goes to the engine as the extract task and takes the source clip', () => {
  const req = parseDawRequest({ mode: 'stems', caption: '', stems: { op: 'keep', names: ['bass'] } });
  const p = toGenerateParams(req, 'C:/tmp/src.wav');
  console.log('params:', JSON.stringify({ taskType: p.taskType, skipLm: p.skipLm, sourceAudioUrl: p.sourceAudioUrl }));
  assert.equal(p.taskType, 'extract');
  assert.equal(p.skipLm, true);
  assert.equal(p.sourceAudioUrl, 'C:/tmp/src.wav');
  assert.equal('stems' in p, false, 'the DAW-only field is not forwarded upstream');
});

function upstream(backend: string) {
  const posts: any[] = [];
  const caller = async (method: string, route: string, body?: any) => {
    if (route === '/api/backends') return { status: 200, data: { activeId: backend } };
    if (route.startsWith('/api/capabilities')) return { status: 200, data: { core: { batch: { max: 1 } } } };
    if (method === 'POST' && route === '/api/generate') { posts.push(body); return { status: 200, data: { jobId: `up${posts.length - 1}` } }; }
    const s = /^\/api\/generate\/status\/(up\d+)$/.exec(route);
    if (s) return { status: 200, data: { status: 'succeeded', result: { audioUrls: [`/audio/${s[1]}.flac`], durations: [12] } } };
    return { status: 404, data: { error: route } };
  };
  return { caller, posts };
}

async function run(id: string, backend: string, raw: any) {
  const up = upstream(backend);
  const prevC = __setCaller(up.caller); const prevP = __setPollMs(1);
  try {
    const req = parseDawRequest(raw);
    await submitGenerate(id, req, toGenerateParams(req, 'C:/tmp/src.wav'));
    await __test.getJob(id)!.seq?.done;
    return { up, job: await getJob(id) as any };
  } finally { __setCaller(prevC); __setPollMs(prevP); }
}

test('keep: one engine extract call per kept stem, one labelled take per stem', async () => {
  const { up, job } = await run('stems-keep', 'ace', { mode: 'stems', caption: '', stems: { op: 'keep', names: ['drums', 'bass', 'vocals'] } });
  console.log('posts:', up.posts.length, 'tracks:', JSON.stringify(up.posts.map((p) => p.trackName)), 'task:', JSON.stringify(up.posts.map((p) => p.taskType)),
    'state:', job.state, 'takes:', job.takes.length, 'stems:', JSON.stringify(job.takes.map((t: any) => t.stem)));
  assert.equal(up.posts.length, 3);
  assert.deepEqual(up.posts.map((p) => p.trackName), ['drums', 'bass', 'vocals']);
  assert.ok(up.posts.every((p) => p.taskType === 'extract' && p.batchSize === 1 && p.sourceAudioUrl === 'C:/tmp/src.wav'));
  assert.ok(up.posts.every((p) => p.seed === up.posts[0].seed && p.randomSeed === false));
  assert.equal(job.state, 'done');
  assert.equal(job.takes.length, 3);
  assert.deepEqual(job.takes.map((t: any) => t.stem), ['drums', 'bass', 'vocals']);
});

test('remove: the engine is called for the complement, in engine order', async () => {
  const { up, job } = await run('stems-remove', 'ace', { mode: 'stems', caption: '', stems: { op: 'remove', names: ['vocals', 'drums'] } });
  const want = STEM_TRACK_NAMES.filter((n) => n !== 'vocals' && n !== 'drums');
  console.log('posts:', up.posts.length, 'want:', want.length, 'tracks:', JSON.stringify(up.posts.map((p) => p.trackName)));
  assert.equal(up.posts.length, 10);
  assert.deepEqual(up.posts.map((p) => p.trackName), want);
  assert.deepEqual(job.takes.map((t: any) => t.stem), want);
});

test('a non-ACE backend is refused with 400 before any engine call', async () => {
  for (const backend of ['sa3', 'yue2', 'minimax']) {
    const up = upstream(backend);
    const prev = __setCaller(up.caller);
    try {
      const req = parseDawRequest({ mode: 'stems', caption: '', stems: { op: 'keep', names: ['vocals'] } });
      let err: any;
      try { await submitGenerate(`stems-${backend}`, req, toGenerateParams(req, 'C:/tmp/src.wav')); } catch (e) { err = e; }
      console.log(backend, '->', err?.status, `"${err?.message}"`, 'posts:', up.posts.length);
      assert.ok(err instanceof DawError);
      assert.equal(err.status, 400);
      assert.match(err.message, /ACE/);
      assert.equal(up.posts.length, 0);
    } finally { __setCaller(prev); }
  }
});
