// node --test tools/docs/check-docs.format.test.mjs
// check-docs fails a page that breaks the formatting rules in docs/dev/docs-contributing.md.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { sandbox } from './test-sandbox.mjs';

const page = (dir, name, body) => fs.writeFileSync(path.join(dir, name), body);

test('a padded table and a trailing space fail with the line named', (t) => {
  const s = sandbox();
  t.after(s.cleanup);
  page(s.dir, 'page.md', '# Page\n\n| a | b |\n| --- | --- |\n| one | two | \n');
  const r = s.run();
  assert.notEqual(r.status, 0);
  assert.match(r.stderr, /page\.md:4: padded table separator/);
  assert.match(r.stderr, /page\.md:5: trailing whitespace/);
});

test('a table row with a different cell count from its header fails', (t) => {
  const s = sandbox();
  t.after(s.cleanup);
  page(s.dir, 'page.md', '# Page\n\n| a | b |\n|---|---|\n| one | two | three |\n');
  const r = s.run();
  assert.notEqual(r.status, 0);
  assert.match(r.stderr, /page\.md:5: table row has 3 cells, the header has 2/);
});

test('compact tables pass, and an escaped pipe is one cell', (t) => {
  const s = sandbox();
  t.after(s.cleanup);
  page(s.dir, 'page.md', '# Page\n\n| a | b |\n|---|---|\n| one \\| two | three |\n');
  const r = s.run();
  assert.equal(r.status, 0, r.stdout + r.stderr);
});

test('a fenced block keeps its own formatting rules', (t) => {
  const s = sandbox();
  t.after(s.cleanup);
  page(s.dir, 'page.md', '# Page\n\n```make\n\ttarget: dep \n```\n');
  const r = s.run();
  assert.equal(r.status, 0, r.stdout + r.stderr);
});
