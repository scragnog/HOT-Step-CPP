import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import yauzl from 'yauzl';
import express from 'express';
import type { TrainingDatasetRow } from './types.js';

const testRoot = fs.mkdtempSync(path.join(process.cwd(), '.test-dataset-export-'));
process.env.DATA_DIR = path.join(testRoot, 'data');
process.env.TRAINING_DIR = path.join(testRoot, 'training');

test('adoption refuses a manifest with a missing audio file', async () => {
  const root = fs.mkdtempSync(path.join(process.cwd(), '.test-stale-manifest-'));
  try {
    const { adoptExistingDatasetJson } = await import('./datasetBuilder.js');
    fs.writeFileSync(path.join(root, 'dataset.json'), JSON.stringify({
      metadata: {}, samples: [{ audio_path: path.join(root, 'missing.wav') }],
    }));
    const row = { sourceDir: root, builtAt: '', datasetJsonPath: '' } as TrainingDatasetRow;
    let updated = false;
    assert.equal(adoptExistingDatasetJson(row, () => { updated = true; }), row);
    assert.equal(updated, false);
  } finally { fs.rmSync(root, { recursive: true, force: true }); }
});

test('export, extract, create and rebuild preserves moved manifest data', async () => {
  const root = testRoot;
  const { initDb, closeDb } = await import('../../db/database.js');
  const repo = await import('./datasetsRepo.js');
  const { createDatasetFromFolder } = await import('./datasetCreate.js');
  const { buildDataset, adoptExistingDatasetJson } = await import('./datasetBuilder.js');
  const { datasetSampleId } = await import('./paths.js');
  const { default: exportRouter } = await import('../../routes/datasetExport.js');
  const { buildSamples } = await import('./datasetScan.js');
  initDb();
  const app = express();
  app.use('/api/training', exportRouter);
  const server = app.listen(0, '127.0.0.1');
  await new Promise<void>(resolve => server.once('listening', resolve));
  try {
    const source = path.join(root, 'source');
    fs.mkdirSync(source);
    const audio = path.join(source, 'track.wav');
    fs.writeFileSync(audio, 'fixture');
    fs.writeFileSync(path.join(source, 'track.yue2.txt'), 'style');
    fs.mkdirSync(path.join(source, '.cache'));
    fs.writeFileSync(path.join(source, '.cache', 'latent.bin'), 'cache');
    const id = datasetSampleId('track.wav');
    const manifest = { metadata: { custom_tag: 'test' }, samples: [{ id, audio_path: audio,
      caption: 'original caption', lyrics: 'original lyric', raw_lyrics: 'original lyric',
      formatted_lyrics: '[verse]\noriginal lyric', extra: 'kept' }] };
    fs.writeFileSync(path.join(source, 'dataset.json'), JSON.stringify(manifest));
    const original = await createDatasetFromFolder({ name: 'Source', sourceDir: source });
    const url = `http://127.0.0.1:${(server.address() as { port: number }).port}/api/training/datasets`;
    assert.equal((await fetch(`${url}/missing/export`)).status, 404);
    const response = await fetch(`${url}/${original.id}/export`);
    assert.equal(response.status, 200);
    assert.equal(response.headers.get('content-type'), 'application/zip');
    const zip = path.join(root, 'dataset.zip');
    fs.writeFileSync(zip, Buffer.from(await response.arrayBuffer()));
    const destination = path.join(root, 'extracted');
    fs.mkdirSync(destination);
    await new Promise<void>((resolve, reject) => {
      yauzl.open(zip, { lazyEntries: true }, (err, archive) => {
        if (err || !archive) return reject(err);
        archive.on('error', reject);
        archive.on('end', resolve);
        archive.on('entry', entry => {
          archive.openReadStream(entry, (error, input) => {
            if (error || !input) return reject(error);
            const target = path.join(destination, entry.fileName);
            fs.mkdirSync(path.dirname(target), { recursive: true });
            const out = fs.createWriteStream(target);
            input.on('error', reject);
            out.on('error', reject);
            out.on('close', () => archive.readEntry());
            input.pipe(out);
          });
        });
        archive.readEntry();
      });
    });
    assert.deepEqual(JSON.parse(fs.readFileSync(path.join(destination, 'dataset.json'), 'utf8')), manifest);
    assert.equal(fs.readFileSync(path.join(destination, 'track.yue2.txt'), 'utf8'), 'style');
    assert.equal(fs.existsSync(path.join(destination, '.cache')), false);
    const imported = await createDatasetFromFolder({ name: 'Imported', sourceDir: destination });
    let adopted = false;
    const afterAdopt = adoptExistingDatasetJson(imported, () => { adopted = true; });
    assert.equal(adopted, false, 'the source file still exists, but belongs to the old folder');
    assert.equal(afterAdopt.builtAt, '');
    await buildDataset(imported, await buildSamples(imported), path.join(destination, 'dataset.json'));
    const rebuilt = JSON.parse(fs.readFileSync(path.join(destination, 'dataset.json'), 'utf8'));
    assert.equal(rebuilt.samples[0].id, id);
    assert.equal(rebuilt.samples[0].audio_path, path.join(destination, 'track.wav'));
    assert.equal(rebuilt.samples[0].caption, 'original caption');
    assert.equal(rebuilt.samples[0].lyrics, 'original lyric');
    assert.equal(rebuilt.samples[0].formatted_lyrics, '[verse]\noriginal lyric');
    assert.equal(rebuilt.samples[0].extra, 'kept');
    await buildDataset(imported, await buildSamples(imported), path.join(destination, 'dataset.json'));
    const rebuiltAgain = JSON.parse(fs.readFileSync(path.join(destination, 'dataset.json'), 'utf8'));
    assert.equal(rebuiltAgain.samples[0].caption, 'original caption');
    assert.equal(rebuiltAgain.samples[0].lyrics, 'original lyric');
    assert.ok(repo.getDataset(imported.id));
  } finally {
    await new Promise<void>(resolve => server.close(() => resolve()));
    closeDb();
    fs.rmSync(root, { recursive: true, force: true });
  }
});
