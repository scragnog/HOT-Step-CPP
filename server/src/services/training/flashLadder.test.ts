// flashLadder.test.ts — what deleting a run keeps, and that a late take never brings a deleted run back.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';

test('deleting a run keeps its scores, and a late take does not recreate the folder', async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'flash-ladder-'));
  process.env.DATA_DIR = root;
  process.env.TRAINING_DIR = path.join(root, 'training');
  process.env.ACESTEPCPP_ADAPTERS = path.join(root, 'adapters');
  const { initDb, closeDb } = await import('../../db/database.js');
  const { FLASH_RECIPE_DEFAULTS, FLASH_PREVIEW_DEFAULTS } = await import('../../contracts/flashTraining.js');
  const { insertDataset, getDataset } = await import('./datasetsRepo.js');
  const runs = await import('./flashRuns.js');
  const review = await import('./flashReview.js');
  const preview = await import('./flashPreview.js');
  const train = await import('./flashTrain.js');
  const ladder = await import('./flashLadder.js');
  try {
    initDb();
    const at = '2026-01-01T00:00:00.000Z';
    insertDataset({ id: 'ds1', slug: 'albumx', name: 'An album', sourceDir: 'x', recursive: false, customTag: '', tagPosition: 'prepend',
      genreRatio: 0, defaultArtist: '', defaultAlbum: '', defaultGenre: '', defaultLanguage: 'en', sampleCount: 1, labeledCount: 1,
      excludedCount: 0, status: 'built', builtAt: at, datasetJsonPath: '', albumName: '', createdAt: at, updatedAt: at });
    const ds = getDataset('ds1')!;
    const run = 'albumx-20261215-101500';
    const dir = train.flashRunDir(run);
    fs.mkdirSync(dir, { recursive: true });
    runs.writeFlashManifest(dir, { version: 1, run, datasetId: 'ds1', datasetSlug: 'albumx', datasetName: 'An album', createdAt: 1,
      recipe: { ...FLASH_RECIPE_DEFAULTS, steps: 100, saveEvery: 50 }, preview: FLASH_PREVIEW_DEFAULTS, previewMode: 'off', lm: 'x' });
    fs.writeFileSync(train.flashAdapterFile(dir, 50), 'a');
    const info = runs.readFlashRun(run)!;
    review.scoreFlashRung(ds, info, { step: 50, likeness: 4, corruption: 2, notes: 'good' });
    review.scoreFlashAlbum(ds, run, { score: 3 });

    await ladder.deleteFlashRun('ds1', run);
    assert.ok(!fs.existsSync(dir), 'the run folder is gone');
    assert.equal(review.listFlashRungScores('ds1', run).length, 1, 'the rung score stays');
    assert.equal(review.listFlashRungScores('ds1', run)[0].likeness, 4);
    assert.equal(review.getFlashAlbumScore(run)?.score, 3, 'the album score stays');

    // A render that finishes after the delete cannot bring the folder back.
    const take = { wav: Buffer.from('RIFF'), record: { id: 't', step: 50, base: false, file: '', seconds: 1, seed: 1, caption: 'c', ms: 1, ts: 1, extra: false, endedOnItsOwn: true } };
    assert.throws(() => preview.saveFlashTake(dir, take), /run folder is gone/);
    assert.ok(!fs.existsSync(dir));
  } finally {
    closeDb();
    fs.rmSync(root, { recursive: true, force: true });
  }
});
