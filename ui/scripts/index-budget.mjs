#!/usr/bin/env node
// index-budget.mjs — the ratchet for the two compiler-flag pilots
// (`noUncheckedIndexedAccess` and `exactOptionalPropertyTypes`).
//
// Neither flag is on for the app: `noUncheckedIndexedAccess` reports 680 errors
// across `src/`, and `exactOptionalPropertyTypes` would surface every deliberate
// `undefined` write in the stores at once. A flag that ships hundreds of errors
// is a flag nobody can keep green, so each starts as a pilot folder whose wave
// is measured once and then may only fall:
//
//   utils   noUncheckedIndexedAccess       0 errors (159 on 2026-12-09)
//   stores  exactOptionalPropertyTypes     0 errors (42 across 12 files on
//                                          2026-12-09; the fix was to say
//                                          `| undefined` on the store records
//                                          that clear a field by writing it)
//
// Each pilot is its own project (`tsconfig.index-pilot.json`,
// `tsconfig.exact-pilot.json`) because TypeScript has no per-file flag. A pilot
// project also pulls in what its folder imports, so the counts only include
// errors inside the pilot's own directory — the server contracts those modules
// reach are somebody else's item.
//
//   node scripts/index-budget.mjs            # check against the baseline
//   node scripts/index-budget.mjs --update   # re-record after a fix
//   node scripts/index-budget.mjs --json     # machine-readable report
//
// Rules match lint-baseline.json: only lower a number.
// Raising it to get a change green is the thing the budget exists to prevent —
// narrow the site, or record the exception and why.
//
// See docs/dev/frontend-architecture.md for the two pilots.

import { execFileSync } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join, relative } from 'node:path';

const here = dirname(fileURLToPath(import.meta.url));
const ui = join(here, '..');
const baselinePath = join(ui, 'index-baseline.json');
const tsc = join(ui, 'node_modules/typescript/bin/tsc');

/** One folder, one flag, one budget. Extend only when a wave is planned. */
const PILOTS = [
  {
    flag: 'noUncheckedIndexedAccess',
    folder: 'utils',
    dir: 'src/utils/',
    project: 'tsconfig.index-pilot.json',
  },
  {
    flag: 'exactOptionalPropertyTypes',
    folder: 'stores',
    dir: 'src/stores/',
    project: 'tsconfig.exact-pilot.json',
  },
];

function measure(pilot) {
  let out = '';
  try {
    out = execFileSync(process.execPath, [tsc, '-p', join(ui, pilot.project), '--noEmit', '--pretty', 'false'], {
      cwd: ui,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe'],
    });
  } catch (e) {
    // `tsc` exits non-zero when it reports errors; the output is the report.
    out = `${e.stdout ?? ''}${e.stderr ?? ''}`;
  }
  const byFile = new Map();
  for (const line of out.split('\n')) {
    if (!line.includes('error TS')) continue;
    const file = line.slice(0, line.indexOf('('));
    if (file.startsWith(pilot.dir)) byFile.set(file, (byFile.get(file) ?? 0) + 1);
  }
  const count = [...byFile.values()].reduce((a, b) => a + b, 0);
  return { count, byFile };
}

const baseline = JSON.parse(readFileSync(baselinePath, 'utf8'));
const update = process.argv.includes('--update');
const json = process.argv.includes('--json');
const next = structuredClone(baseline);
const results = [];
let grew = false;
const improvements = [];

for (const pilot of PILOTS) {
  const { count, byFile } = measure(pilot);
  const budget = Number(baseline[pilot.flag]?.[pilot.folder] ?? 0);
  next[pilot.flag] = { ...(next[pilot.flag] ?? {}), [pilot.folder]: count };
  results.push({ ...pilot, count, budget, byFile });
  if (count > budget) grew = true;
  else if (count < budget) improvements.push(`${pilot.flag} ${pilot.folder}: ${budget} -> ${count}`);
}

if (update) {
  writeFileSync(baselinePath, `${JSON.stringify(next, null, 2)}\n`);
  console.log(
    `index baseline updated: ${results.map((r) => `${r.folder} ${r.count}`).join(', ')}`,
  );
  process.exit(0);
}

if (json) {
  const plain = results.map((r) => ({
    flag: r.flag,
    folder: r.folder,
    count: r.count,
    budget: r.budget,
    files: Object.fromEntries(r.byFile),
  }));
  console.log(JSON.stringify({ results: plain, ok: !grew }, null, 2));
  process.exit(grew ? 1 : 0);
}

if (improvements.length) {
  console.log('Improved since the baseline (run `npm run check:index -- --update` to lock it in):');
  for (const line of improvements) console.log(`  ${line}`);
}

for (const r of results) {
  const top = [...r.byFile.entries()].sort((a, b) => b[1] - a[1]).slice(0, 3);
  console.log(`  ${r.flag} / ${r.folder}: ${r.count} in ${r.byFile.size} files`);
  for (const [file, n] of top) console.log(`    ${String(n).padStart(4)}  ${relative(ui, join(ui, file))}`);
}

console.log(
  `index budget ${grew ? 'FAILED' : 'ok'}: ${results
    .map((r) => `${r.folder} ${r.count}/${r.budget}`)
    .join(', ')} errors under the pilot flags`,
);
process.exit(grew ? 1 : 0);
