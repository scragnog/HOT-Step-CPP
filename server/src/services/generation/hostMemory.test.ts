// hostMemory.test.ts — the reader the ACE admission check trusts.
//
// MemAvailable is the number that can actually be handed to a new allocation on
// Linux (it counts reclaimable page cache), which is the machine WSL died on.
// Everywhere else the reading is an estimate, and the estimate must be the
// conservative one.
//
//   (cd server && npx tsx --test src/services/generation/hostMemory.test.ts)

import test from 'node:test';
import assert from 'node:assert/strict';
import { parseMemAvailable, readHostMemory } from './hostMemory.js';

const GiB = 2 ** 30;

test('MemAvailable is read from kB into bytes', () => {
  const meminfo = [
    'MemTotal:       32715312 kB',
    'MemFree:          512000 kB',
    'MemAvailable:   25165824 kB',
    'Buffers:           10240 kB',
  ].join('\n');
  assert.equal(parseMemAvailable(meminfo), 25165824 * 1024);
});

test('a meminfo without MemAvailable is not read as zero', () => {
  assert.equal(parseMemAvailable('MemTotal: 1000 kB\nMemFree: 10 kB\n'), null);
  assert.equal(parseMemAvailable(''), null);
});

test('linux prefers MemAvailable over os.freemem', () => {
  const memory = readHostMemory({
    platform: 'linux',
    readMeminfo: () => 'MemAvailable: 6291456 kB\n',
    freemem: () => 1,
    totalmem: () => 32 * GiB,
  });
  assert.deepEqual(memory, { availableBytes: 6 * GiB, totalBytes: 32 * GiB, source: 'meminfo' });
});

test('an unreadable meminfo falls back to the estimate instead of throwing', () => {
  const memory = readHostMemory({
    platform: 'linux',
    readMeminfo: () => {
      throw new Error('ENOENT');
    },
    freemem: () => 3 * GiB,
    totalmem: () => 16 * GiB,
  });
  assert.deepEqual(memory, { availableBytes: 3 * GiB, totalBytes: 16 * GiB, source: 'os' });
});

test('platforms without procfs use os.freemem', () => {
  const memory = readHostMemory({
    platform: 'darwin',
    readMeminfo: () => 'MemAvailable: 999999 kB\n',
    freemem: () => 2 * GiB,
    totalmem: () => 16 * GiB,
  });
  assert.equal(memory.source, 'os');
  assert.equal(memory.availableBytes, 2 * GiB);
});
