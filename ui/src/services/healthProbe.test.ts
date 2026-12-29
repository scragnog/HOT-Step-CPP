// healthProbe.test.ts - a key-required 401 is not an outage.
//   (cd server && node --import tsx --test ../ui/src/services/healthProbe.test.ts)

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { healthMeansOffline } from './healthProbe.js';

test('only a real failure counts as offline; a 401 means the server is up and wants its key', () => {
  const rows = [200, 204, 401, 403, 404, 500, 502, 503, 0].map((s) => `${s}:${healthMeansOffline(s)}`);
  console.log(rows.join(' '));
  assert.equal(healthMeansOffline(200), false);
  assert.equal(healthMeansOffline(401), false);
  for (const s of [403, 404, 500, 502, 503, 0]) assert.equal(healthMeansOffline(s), true, `status ${s}`);
});
