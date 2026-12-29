// What this guards: every template that binds the server beyond loopback (SERVER_HOST=0.0.0.0) also tells
// its user about HOTSTEP_REMOTE_KEY. Without it the server refuses every remote caller, so a Docker or
// RunPod user would get a UI that loads and an API that answers 401.
// Run: npx tsx --test src/services/netTemplates.test.ts
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', '..');
const read = (rel: string) => fs.readFileSync(path.join(root, rel), 'utf8');

test('.env.docker binds 0.0.0.0 and carries a HOTSTEP_REMOTE_KEY entry, with no key baked in', () => {
  const env = read('.env.docker');
  const binds = /^SERVER_HOST=0\.0\.0\.0\s*$/m.test(env);
  const entry = env.match(/^HOTSTEP_REMOTE_KEY=(.*)$/m);
  console.log('.env.docker: binds 0.0.0.0', binds, '| HOTSTEP_REMOTE_KEY entry', entry ? JSON.stringify(entry[1].trim()) : 'missing');
  assert.ok(binds);
  assert.ok(entry, 'HOTSTEP_REMOTE_KEY entry missing');
  assert.equal(entry[1].trim(), '', 'a shared default key must never ship in the template');
});

test('the runpod image stage explains the key and does not set one', () => {
  const docker = read('Dockerfile');
  const stage = docker.slice(docker.indexOf('AS runpod'), docker.indexOf('AS runtime\n'));
  console.log('Dockerfile runpod stage mentions HOTSTEP_REMOTE_KEY:', /HOTSTEP_REMOTE_KEY/.test(stage));
  assert.match(stage, /SERVER_HOST=0\.0\.0\.0/);
  assert.match(stage, /HOTSTEP_REMOTE_KEY/);
  assert.doesNotMatch(stage, /^\s*HOTSTEP_REMOTE_KEY=/m);
});

test('the RunPod and config docs name the key and where the user enters it', () => {
  for (const rel of ['docs/dev/runpod.md', 'docs/dev/config.md']) {
    const text = read(rel);
    console.log(rel, 'mentions key:', /HOTSTEP_REMOTE_KEY/.test(text), 'and Settings > Remote key:', /Settings > Remote key/.test(text));
    assert.match(text, /HOTSTEP_REMOTE_KEY/);
    assert.match(text, /Settings > Remote key/);
  }
});
