import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

// Submit snapshots Flash's saved file picks, which live in the settings table.
process.env.DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), 'yue2-flash-render-'));
(await import('../../../db/database.js')).initDb();
const { yue2Backend } = await import('./index.js');
const { yue2MayShareBatch } = await import('./generate.js');
const { FLASH_MAX_CODES, flashRenderRequest, flashRendersYue2, prepareFlashRender, yue2FlashSong } = await import('./flashRender.js');
const { flashYue2Settings } = await import('../flash/yue2Render.js');

const song = { prompt: 'a folk song', lyrics: '[Verse]\nwords', yue2Renderer: 'flash' };
const optionsOf = (input: Record<string, unknown>) => yue2Backend.resolveRequest!(input).options as Record<string, any>;

test('the choice and Flash settings are frozen on the job, and a build or a Flash song ignores them', () => {
  assert.deepEqual(optionsOf({ ...song, yue2Flash: { flashSampler: 'ab3', flashGuidance: 2 } }).yue2Flash,
    { models: { lm: '', dit: '', decoder: '' }, sampler: 'ab3', steps: 0, guidance: 2 });
  assert.equal(optionsOf({ prompt: 'a folk song' }).yue2Flash, undefined);
  assert.throws(() => optionsOf({ ...song, yue2Renderer: 'other' }), /renderer must be/);
  assert.throws(() => optionsOf({ ...song, yue2Flash: { flashSampler: 'other' } }), /solver must be/);
  assert.equal(flashRendersYue2(song), true);
  assert.equal(yue2MayShareBatch(song), false);
  for (const own of [{ yue2Build: { session: 's' } }, { yue2FlashCodes: 'id' }, { yue2Renderer: 'yue2' }]) {
    assert.equal(flashRendersYue2({ ...song, ...own }), false);
  }
  // Flash composing with Renderer: YuE2 must not come back to Flash.
  assert.deepEqual(flashYue2Settings({ yue2OdeSteps: 32, yue2Renderer: 'flash' }), { yue2OdeSteps: 32 });
});

test('a cover or continuation keeps its renderer when a Flash song ID is left in its params', () => {
  const cover = { ...song, yue2Cover: { sourceId: 'rec' }, yue2Abc: 'X:1\nM:4/4\nL:1/4\nK:C\nV: Vocal\nCDEF|' };
  const continuation = { ...song, yue2Continuation: { sourceAudioUrl: '/references/a.wav', start: 0, end: 10 } };
  for (const source of [cover, continuation]) {
    const stale = { ...source, yue2FlashCodes: 'id' };
    assert.equal(yue2FlashSong(stale), undefined);
    assert.equal(flashRendersYue2(stale), true);
    assert.equal(optionsOf(stale).yue2Flash.sampler, 'midpoint');  // what the render reads is captured too
  }
  assert.equal(yue2FlashSong({ ...song, yue2FlashCodes: 'id' }), 'id');
  assert.equal(yue2FlashSong({ yue2FlashCodes: 'id', yue2Build: { session: 's' } }), undefined);
});

test('a song longer than Flash renders is capped before composing, and missing files stop it there', async () => {
  const req = { style: 'a folk song', cot: 'full', semantic_max_tokens: 22500, synth_batch_size: 2 } as any;
  const notes: string[] = [];
  const dit = { models: {}, sampler: 'midpoint', steps: 0, guidance: 1 };
  await assert.rejects(prepareFlashRender(dit, req, '', text => notes.push(text)), /needs the Flash LM, DiT and decoder/);
  assert.equal(req.semantic_max_tokens, FLASH_MAX_CODES);
  assert.equal(req.synth_batch_size, undefined);
  assert.equal(notes.length, 2);
  await assert.rejects(prepareFlashRender(dit, { style: '' } as any, ' ', () => {}), /style caption/);
});

test('Flash reads the plan off the score YuE2 composed from', () => {
  const flash = { files: { lm: 'l', dit: 'd', decoder: 'v' }, sampler: 'midpoint', steps: 0, guidance: 1, caption: 'a folk song' };
  const track = { song: 0, variation: 0, seed: '18446744073709551615', noise_seed: '4294967301', semantic_ids: [1, 2],
    abc: 'X:1\nM:2/4\nL:1/16\nQ:1/4=86\nK:Bbm\nabc' };
  const params = { bpm: 120, keyScale: 'A minor' };
  const wire = flashRenderRequest(flash, track, { lyrics: '[Verse]\nwords' } as any, params);
  assert.deepEqual([wire.bpm, wire.keyscale, wire.timesignature, wire.seed], [86, 'B♭ minor', '2', 5]);
  assert.deepEqual([wire.dit, wire.music_codes, wire.caption, wire.lyrics], ['d', [1, 2], 'a folk song', '[Verse]\nwords']);
  // No score: the song's own fields.
  const bare = flashRenderRequest(flash, { ...track, abc: undefined }, {} as any, { bpm: 0, keyScale: 'Eb major' });
  assert.deepEqual([bare.bpm, bare.keyscale, bare.timesignature], [undefined, 'E♭ major', undefined]);
});
