// A throwaway git repo with check-docs.mjs copied in (ROOT is script-relative), for
// the tests that need to run the checker over a tree they control.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const SCRIPT = path.join(path.dirname(fileURLToPath(import.meta.url)), 'check-docs.mjs');

export function sandbox() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'check-docs-'));
  const git = (...a) =>
    assert.equal(spawnSync('git', a, { cwd: dir }).status, 0, `git ${a.join(' ')}`);
  fs.mkdirSync(path.join(dir, 'tools/docs'), { recursive: true });
  fs.mkdirSync(path.join(dir, 'ui/src/components'), { recursive: true });
  fs.mkdirSync(path.join(dir, '.claude/skills'), { recursive: true });
  fs.copyFileSync(SCRIPT, path.join(dir, 'tools/docs/check-docs.mjs'));
  // Stub: the generated-table check is out of scope for these tests.
  fs.writeFileSync(path.join(dir, 'tools/docs/build-docs.mjs'), '');
  fs.writeFileSync(path.join(dir, '.claude/skills/README.md'), '');
  fs.writeFileSync(path.join(dir, 'keep.md'), 'hi\n');
  git('init', '-q');
  git('add', '-A');
  git('-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-qm', 'init');
  const run = () => spawnSync('node', ['tools/docs/check-docs.mjs'], { cwd: dir, encoding: 'utf8' });
  return { dir, run, cleanup: () => fs.rmSync(dir, { recursive: true, force: true }) };
}
