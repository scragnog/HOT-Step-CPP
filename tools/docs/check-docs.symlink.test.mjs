// node --test tools/docs/check-docs.symlink.test.mjs
// check-docs skips an untracked dangling symlink .md, but a missing tracked doc must still fail.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { sandbox } from './test-sandbox.mjs';

test('untracked dangling symlink is skipped with a warning', (t) => {
  const s = sandbox();
  t.after(s.cleanup);
  try { fs.symlinkSync(path.join(s.dir, 'nowhere.md'), path.join(s.dir, 'dangling.md')); }
  catch (e) { if (e.code === 'EPERM') return t.skip('symlinks need privileges here'); throw e; }
  const r = s.run();
  assert.match(r.stdout + r.stderr, /dangling\.md: unreadable \(skipped - broken symlink\)/);
  assert.doesNotMatch(r.stderr, /ENOENT/);
  assert.equal(r.status, 0, r.stdout + r.stderr);
});

test('missing tracked doc fails with a named problem, not a stack trace', (t) => {
  const s = sandbox();
  t.after(s.cleanup);
  fs.rmSync(path.join(s.dir, 'keep.md'));
  const r = s.run();
  assert.notEqual(r.status, 0);
  // The failure is reported as a problem in the check's own list: a raw ENOENT
  // stack trace used to abort the run before the other sections had run.
  assert.match(r.stderr, /keep\.md: tracked in the index but missing from the worktree/);
  assert.doesNotMatch(r.stderr, /at Object\.readFileSync/);
});
