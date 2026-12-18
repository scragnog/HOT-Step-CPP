#!/usr/bin/env node
// lint-budget.mjs — the ratchet for the ESLint backlog.
//
// `npm run lint` fails while any finding remains, so it cannot gate a PR yet.
// This script does the next best thing: it records each rule's count in
// lint-baseline.json and fails when one grows. Debt can only go down.
//
//   node scripts/lint-budget.mjs            # check against the baseline
//   node scripts/lint-budget.mjs --update   # re-record after a fix
//
// Only lower the baseline. Raising it to get a change green is exactly the
// thing the baseline exists to prevent — fix the finding, or record a
// deliberate, reviewed exception in the config.

import { spawnSync } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const uiRoot = join(dirname(fileURLToPath(import.meta.url)), '..');
const baselinePath = join(uiRoot, 'lint-baseline.json');

const lint = spawnSync('npx', ['eslint', '.', '-f', 'json'], {
  cwd: uiRoot,
  encoding: 'utf8',
  maxBuffer: 128 * 1024 * 1024,
});

// ESLint exits 1 whenever findings exist, which is the normal state here: only a
// crash or a config error leaves us without JSON to parse.
if (!lint.stdout || !lint.stdout.trimStart().startsWith('[')) {
  console.error('eslint produced no JSON report.');
  console.error(lint.stderr || lint.error || '');
  process.exit(2);
}

const counts = {};
let errors = 0;
let warnings = 0;
for (const file of JSON.parse(lint.stdout)) {
  for (const message of file.messages) {
    const rule = message.ruleId ?? 'parse-error';
    counts[rule] = (counts[rule] ?? 0) + 1;
    if (message.severity === 2) errors += 1;
    else warnings += 1;
  }
}
const sortByCount = (object) => Object.fromEntries(
  Object.entries(object).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])),
);
const current = { errors, warnings, rules: sortByCount(counts) };

if (process.argv.includes('--update')) {
  writeFileSync(baselinePath, `${JSON.stringify(current, null, 2)}\n`);
  console.log(`lint baseline updated: ${errors} errors, ${warnings} warnings, ${Object.keys(counts).length} rules`);
  process.exit(0);
}

let baseline;
try {
  baseline = JSON.parse(readFileSync(baselinePath, 'utf8'));
} catch {
  console.error(`No baseline at ${baselinePath}. Run: npm run lint:budget -- --update`);
  process.exit(2);
}

/** A rule that was not in the baseline at all, or one that grew. */
const regressions = [];
for (const [rule, now] of Object.entries(current.rules)) {
  const before = baseline.rules[rule] ?? 0;
  if (now > before) regressions.push({ rule, before, now, isNew: before === 0 });
}

const reductions = Object.entries(current.rules)
  .filter(([rule, now]) => now < (baseline.rules[rule] ?? 0))
  .map(([rule, now]) => ({ rule, before: baseline.rules[rule], now }));

const removed = Object.keys(baseline.rules).filter(rule => !(rule in current.rules));

if (reductions.length || removed.length) {
  console.log('Improved since the baseline (run `npm run lint:budget -- --update` to lock it in):');
  for (const { rule, before, now } of reductions) console.log(`  ${rule}: ${before} -> ${now}`);
  for (const rule of removed) console.log(`  ${rule}: ${baseline.rules[rule]} -> 0`);
  console.log('');
}

if (regressions.length) {
  console.error('Lint budget exceeded:');
  for (const { rule, before, now, isNew } of regressions) {
    console.error(`  ${rule}: ${isNew ? 'new rule' : `${before} ->`} ${now}`);
  }
  console.error('');
  console.error('Fix the new findings; do not raise lint-baseline.json to pass.');
  process.exit(1);
}

console.log(`lint budget ok: ${errors} errors, ${warnings} warnings (${Object.keys(current.rules).length} rules at or below baseline)`);
