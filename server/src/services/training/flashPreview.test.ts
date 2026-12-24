import test, { after } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

const root = fs.mkdtempSync(path.join(process.cwd(), '.test-flash-preview-'));
process.env.TRAINING_DIR = path.join(root, 'training');
process.env.DATA_DIR = path.join(root, 'library');
const { resolveFlashPreviewPrompt, writeFlashScores } = await import('./flashPreview.js');
const { PUSHED_PREVIEW_LYRICS } = await import('./yue2JointTrainRunner.js');
after(() => fs.rmSync(root, { recursive: true, force: true }));

const sample = (over: Record<string, unknown>) => ({
  sampleId: 'a', filename: 'a.wav', tagTitle: '', caption: '', genre: '', isInstrumental: false, lyrics: '',
  excluded: false, fileMissing: false, ...over,
}) as any;
const samples = [
  sample({ sampleId: 'i', filename: 'intro.wav', caption: 'ambient intro', isInstrumental: true }),
  sample({ sampleId: 's', filename: 'song.wav', tagTitle: 'Song', caption: 'loud rock', lyrics: '[verse]\nla', language: 'fr' }),
];

test('no track picked: the first sung track\'s caption with Lyric Studio lyrics, else the track\'s own', () => {
  const withGen = fs.mkdtempSync(path.join(root, 'gen-'));
  fs.writeFileSync(path.join(withGen, PUSHED_PREVIEW_LYRICS), JSON.stringify({ id: 7, title: 'New One', lyrics: '[chorus]\nnew words' }));
  assert.deepEqual(resolveFlashPreviewPrompt({ sourceDir: withGen }, samples, {}),
    { songId: 's', title: 'New One', caption: 'loud rock', lyrics: '[chorus]\nnew words', generationId: 7 });
  assert.deepEqual(resolveFlashPreviewPrompt({ sourceDir: withGen }, samples, { lyricsSource: 'dataset' }),
    { songId: 's', title: 'Song', caption: 'loud rock', lyrics: '[verse]\nla', language: 'fr' }, 'dataset lyrics keep their language');
  assert.deepEqual(resolveFlashPreviewPrompt({ sourceDir: path.join(root, 'none') }, samples, {}),
    { songId: 's', title: 'Song', caption: 'loud rock', lyrics: '[verse]\nla', language: 'fr' }, 'no generation falls back to the track');
  assert.deepEqual(resolveFlashPreviewPrompt({ sourceDir: withGen }, samples, { songId: 'i' }),
    { songId: 'i', title: 'intro.wav', caption: 'ambient intro', lyrics: '[Instrumental]' }, 'a picked track gives both');
});

test('a Plan check sends its songs as one job and keeps a failed one apart', async t => {
  const sent: Array<Record<string, unknown>> = [];
  t.mock.method(globalThis, 'fetch', async (url: string, init?: RequestInit) => {
    if (new URL(url).pathname === '/flash/synth') {
      sent.push(JSON.parse(String(init?.body)));
      return Response.json({ job_id: 'j1' });
    }
    return Response.json({ status: 'done', flash_plan: { cases: [{ abc: 'K:C', bpm: '120' }, { error: 'no plan' }, { abc: '', bpm: '90' }] } });
  });
  const songs = [1000, 1001, 1002].map(seed => ({ prompt: { songId: 'x', caption: 'rock', lyrics: 'la' }, own: {}, seed }));
  const written = await writeFlashScores('lm.gguf', 2, songs, 'plan.safetensors', new AbortController().signal, 0.65);
  assert.deepEqual(written, [{ abc: 'K:C', bpm: '120' }, undefined, { abc: '', bpm: '90' }]);
  assert.deepEqual(sent, [{ lm: 'lm.gguf', depth: 2, cases: [1000, 1001, 1002].map(seed => ({ caption: 'rock', lyrics: 'la', seed })),
    abc: true, score_only: true, stream: false, plan_lora: 'plan.safetensors', plan_lora_scale: 0.65 }]);
});
