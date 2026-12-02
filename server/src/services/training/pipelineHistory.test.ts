import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

// TRAINING_DIR must be set before config.ts loads, hence the dynamic import.
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'pipeline-history-'));
process.env.TRAINING_DIR = tmp;
const runner = await import('./pipelineRunner.js');
const dir = path.join(tmp, 'pipelines');

function seed(id: string, status: string): void {
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, `${id}.json`), JSON.stringify({
    id, status, stages: ['label'], createdAt: 1, finishedAt: 2,
    items: [{ sourceDir: '/x', name: 'x', datasetId: '', reusedExisting: false, status, currentStage: null, stages: [], error: null }],
  }));
}

test('delete removes an ended record, refuses an active one', () => {
  seed('a', 'failed'); seed('b', 'running');
  assert.equal(runner.deletePipeline('a').result, 'ok');
  assert.equal(fs.existsSync(path.join(dir, 'a.json')), false);
  assert.equal(runner.deletePipeline('a').result, 'not_found');
  assert.equal(runner.deletePipeline('b').result, 'active');
  assert.equal(fs.existsSync(path.join(dir, 'b.json')), true);
});

test('clear-failed removes only failed records', () => {
  seed('f1', 'failed'); seed('f2', 'failed'); seed('d', 'done'); seed('c', 'cancelled');
  assert.equal(runner.clearFailedPipelines(['f1', 'f2', 'd', 'c']), 2);   // only failed ones, only the listed ids
  assert.deepEqual(fs.readdirSync(dir).sort(), ['b.json', 'c.json', 'd.json']);
});

test('log of an unknown pipeline is null; of a known one with no logs is a note', () => {
  assert.equal(runner.pipelineLogText('nope'), null);
  assert.match(runner.pipelineLogText('d') ?? '', /no log files/);
});

test.after(() => fs.rmSync(tmp, { recursive: true, force: true }));
