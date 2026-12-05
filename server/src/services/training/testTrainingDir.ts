// Test-only side-effect import: list it FIRST in a test file that calls createJob.
// config reads TRAINING_DIR once at import, so job records land in a throwaway dir, not the live data root.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';

const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'training-test-'));
process.env.TRAINING_DIR = dir;
test.after(() => fs.rmSync(dir, { recursive: true, force: true }));
