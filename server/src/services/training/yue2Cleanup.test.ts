import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'fs';
import os from 'os';
import path from 'path';
const root = fs.mkdtempSync(path.join(process.cwd(), '.test-yue2-cleanup-'));
process.env.DATA_DIR = root;
process.env.TRAINING_DIR = path.join(root, 'training');
process.env.ACESTEPCPP_ADAPTERS = root;
const { dirBytes, freedBytes, planYue2Cleanup, runYue2Cleanup, sameYue2Weight } = await import('./yue2Cleanup.js');
const { initDb, closeDb } = await import('../../db/database.js');
const { recordYue2AitkRun, checkpointRecords, withYue2RunLock } = await import('./yue2AitkRuns.js');
const { readYue2Linked, refreshYue2PresetsForJointCheckpoint } = await import('./lyricStudioExport.js');

test.after(() => {
  closeDb();
  fs.rmSync(root, { recursive: true, force: true });
});

test('freedBytes credits a hard-linked file only when every link is deleted', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'yue2-cleanup-'));
  try {
    const [keep, a, b] = ['keep', 'a', 'b'].map(name => { const d = path.join(root, name); fs.mkdirSync(d); return d; });
    fs.writeFileSync(path.join(a, 'ar.safetensors'), Buffer.alloc(1000));
    fs.linkSync(path.join(a, 'ar.safetensors'), path.join(b, 'ar.safetensors'));
    fs.writeFileSync(path.join(a, 'nar.safetensors'), Buffer.alloc(10));
    fs.writeFileSync(path.join(b, 'nar.safetensors'), Buffer.alloc(10));
    assert.equal(dirBytes(a) + dirBytes(b), 2020);              // dirBytes: every name, as before
    assert.equal(freedBytes([a, b]), 1020);                     // another run: both links go, one inode freed
    assert.equal(freedBytes([a]), 10);                          // b still holds the AR
    fs.linkSync(path.join(a, 'ar.safetensors'), path.join(keep, 'ar.safetensors'));
    assert.equal(freedBytes([a, b]), 20);                       // the kept rung's link survives
    assert.equal(freedBytes([a, a, b]), 20);                    // a folder named twice is walked once
  } finally { fs.rmSync(root, { recursive: true, force: true }); }
});

test('split cleanup keeps the selected weights as one discoverable pair and counts released inodes', async t => {
  initDb();
  for (const samePlanner of [false, true]) {
    await t.test(samePlanner ? 'NAR rung already links to the chosen AR' : 'chosen AR needs a new link in the NAR rung', async () => {
      const slug = samePlanner ? 'shared' : 'split';
      const ds = { id: slug, slug, sourceDir: path.join(root, slug) };
      fs.mkdirSync(ds.sourceDir);
      const output = path.join(root, 'yue2-joint-adapters', slug);
      const rung = (step: number) => {
        const dir = path.join(output, `checkpoint-step${step}`);
        fs.mkdirSync(dir, { recursive: true });
        return { dir, ar: path.join(dir, 'native-ar.safetensors'), nar: path.join(dir, 'native-nar.safetensors') };
      };
      const a = rung(10), b = rung(20), c = rung(30);
      fs.writeFileSync(a.ar, Buffer.alloc(100));
      fs.linkSync(a.ar, c.ar);
      if (samePlanner) fs.linkSync(a.ar, b.ar);
      else fs.writeFileSync(b.ar, Buffer.alloc(200));
      fs.writeFileSync(a.nar, Buffer.alloc(10));
      fs.writeFileSync(b.nar, Buffer.alloc(20));
      fs.writeFileSync(c.nar, Buffer.alloc(30));
      const optimizer = path.join(b.dir, 'optimizer.resume');
      fs.writeFileSync(optimizer, Buffer.alloc(50));
      const originalAr = fs.statSync(a.ar, { bigint: true });
      recordYue2AitkRun({ version: 1, jobId: slug, datasetId: ds.id, datasetSlug: ds.slug, method: 'aitk',
        output, options: { method: 'base-matched' }, status: 'done', createdAt: 1, updatedAt: 2, checkpoints: [] });

      const previewsDir = path.join(output, 'previews');
      fs.mkdirSync(previewsDir);
      const previews = [10, 20, 30].map(step => {
        const file = `preview-${step}.wav`;
        fs.writeFileSync(path.join(previewsDir, file), Buffer.alloc(step));
        return { step, file, id: file, seconds: 10, seed: 1, kind: 'artist', status: 'done' };
      });
      fs.writeFileSync(path.join(previewsDir, 'index.json'), JSON.stringify(previews));

      const steps = { arStep: 10, narStep: 20 };
      assert.equal(refreshYue2PresetsForJointCheckpoint(ds, c.ar, c.nar).linked, true);
      const originalLink = readYue2Linked()[slug];
      const skipped = await runYue2Cleanup(ds, slug, 30, {}, steps);
      assert.equal(skipped.freedBytes, 0);
      assert.deepEqual(readYue2Linked()[slug], originalLink);
      fs.rmSync(path.join(output, 'finished'));

      const plan = planYue2Cleanup(ds, slug, 30, steps);
      assert.equal(plan.keep, b.dir);
      const expected = samePlanner ? 40 : 290;
      assert.deepEqual(plan.otherCheckpoints, { count: 2, bytes: expected });
      assert.deepEqual(plan.otherPreviews, { count: 2, bytes: 40 });

      // Validation must run after the earlier run mutation completes.
      let checked = false;
      const prior = withYue2RunLock(slug, async () => {
        await Promise.resolve();
        checked = true;
      });
      await assert.rejects(runYue2Cleanup(ds, slug, 30, { otherCheckpoints: true }, {
        ...steps, revalidate: () => { assert.ok(checked); throw new Error('stale revision'); },
      }), /stale revision/);
      await prior;
      assert.ok(sameYue2Weight(a.ar, c.ar));
      await assert.rejects(runYue2Cleanup(ds, slug, 30, { otherCheckpoints: true }, { ...steps, narStep: 99 }), /step 99/);
      assert.ok(fs.existsSync(c.nar));

      const result = await runYue2Cleanup(ds, slug, 30, { otherCheckpoints: true, otherPreviews: true }, steps);
      assert.equal(result.finishError, undefined);
      assert.equal(result.freedBytes, expected + 40);
      assert.deepEqual(fs.readdirSync(previewsDir).sort(), ['index.json', 'preview-20.wav']);
      assert.equal(fs.existsSync(a.dir), false);
      assert.equal(fs.existsSync(c.dir), false);
      assert.equal(fs.existsSync(optimizer), samePlanner);
      assert.equal(fs.statSync(b.ar, { bigint: true }).ino, originalAr.ino);
      assert.equal(fs.statSync(b.nar).size, 20);
      assert.deepEqual(checkpointRecords(output).map(c => [c.step, c.arPath, c.narPath]), [[20, b.ar, b.nar]]);
      const finished = JSON.parse(fs.readFileSync(path.join(output, 'finished'), 'utf8'));
      assert.deepEqual([finished.pickedStep, finished.arStep, finished.narStep], [30, 10, 20]);
      const link = readYue2Linked()[slug];
      assert.equal(link.arPath, b.ar);
      assert.equal(link.narPath, b.nar);
    });
  }
});
