#!/usr/bin/env node
// check-docs.mjs — fail when the docs have drifted from the code.
//
//   node tools/docs/check-docs.mjs
//
// Checks:
//   1. generated tables are current (delegates to build-docs.mjs --check)
//   2. every UI studio folder has a user page (STUDIO_PAGES below)
//   3. every skill folder is listed in .claude/skills/README.md
//   4. every relative link and image in a tracked .md resolves (gitignored targets warn)
//   5. FEATURES.md links to every studio page
//   6. no new native <select> / checkbox under ui/src outside shells (docs/dev/ui-design.md); the
//      files that still have them are listed in ui-primitives-baseline.json, which
//      only shrinks: --update-ui-baseline rewrites it after a conversion
//   7. page formatting: compact tables, no alignment padding, no trailing whitespace or
//      tabs, a newline at the end (docs/dev/docs-contributing.md § Rules for every page)
// Exit 1 on any failure. Node builtins only.

import fs from 'node:fs';
import path from 'node:path';
import { execFileSync, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const rel = (p) => path.relative(ROOT, p).replaceAll('\\', '/');
const exists = (p) => fs.existsSync(path.join(ROOT, p));
const fail = [];
const warn = [];

// UI component folder -> the user page that documents it. Shared/plumbing folders map to the
// page that covers them. Add a row when you add a studio; the check fails until you do.
const STUDIO_PAGES = {
  'insta-gen': 'docs/user/studios/insta-gen.md',
  create: 'docs/user/studios/create.md',
  library: 'docs/user/studios/library.md',
  player: 'docs/user/studios/library.md',
  playlist: 'docs/user/studios/library.md',
  details: 'docs/user/studios/library.md',
  'lyric-studio': 'docs/user/studios/lyric-studio.md',
  'cover-studio': 'docs/user/studios/cover-studio.md',
  'repaint-studio': 'docs/user/studios/repaint-studio.md',
  'stem-studio': 'docs/user/studios/stem-studio.md',
  'stem-builder': 'docs/user/studios/stem-builder.md',
  'song-builder': 'docs/user/studios/song-builder.md',
  storm: 'docs/user/studios/storm.md',
  'midi-studio': 'docs/user/studios/midi-studio.md',
  'training-studio': 'docs/user/studios/training-studio.md',
  'compare-studio': 'docs/user/studios/compare-studio.md',
  settings: 'docs/user/studios/settings.md',
  terminal: 'docs/user/studios/settings.md',
  'model-manager': 'docs/user/studios/model-manager.md',
  assistant: 'docs/user/studios/assistant.md',
  'global-bar': 'docs/user/generation.md',
  sidebar: null, // navigation only
  shared: null,
};

// 1. generated tables
const gen = spawnSync(process.execPath, [path.join(ROOT, 'tools/docs/build-docs.mjs'), '--check'], { encoding: 'utf8' });
if (gen.status !== 0) fail.push((gen.stderr || gen.stdout).trim());

// 2. studio pages
for (const dir of fs.readdirSync(path.join(ROOT, 'ui/src/components'), { withFileTypes: true }).filter((e) => e.isDirectory()).map((e) => e.name)) {
  if (!(dir in STUDIO_PAGES)) fail.push(`ui/src/components/${dir} has no entry in STUDIO_PAGES (tools/docs/check-docs.mjs): write its docs/user page and add the row`);
  else if (STUDIO_PAGES[dir] && !exists(STUDIO_PAGES[dir])) fail.push(`ui/src/components/${dir} maps to ${STUDIO_PAGES[dir]}, which does not exist`);
}

// 3. skills index
const skillsReadme = fs.readFileSync(path.join(ROOT, '.claude/skills/README.md'), 'utf8');
for (const s of fs.readdirSync(path.join(ROOT, '.claude/skills'), { withFileTypes: true }).filter((e) => e.isDirectory()).map((e) => e.name)) {
  // Local integrations can install gitignored skills that are not part of the release.
  if (spawnSync('git', ['check-ignore', '-q', '--', `.claude/skills/${s}/`], { cwd: ROOT }).status === 0) continue;
  if (!skillsReadme.includes(`${s}/SKILL.md`)) fail.push(`.claude/skills/${s} is not listed in .claude/skills/README.md`);
}

// 4. links
const tracked = execFileSync('git', ['ls-files', '*.md', '**/*.md'], { cwd: ROOT, encoding: 'utf8' }).split(/\r?\n/).filter((f) => f && !f.startsWith('node_modules/'));
const untrackedNew = execFileSync('git', ['ls-files', '--others', '--exclude-standard', '*.md', '**/*.md'], { cwd: ROOT, encoding: 'utf8' }).split(/\r?\n/).filter(Boolean);
// A skip-worktree file may contain local injected links absent from the committed copy.
let skipWorktree = new Set();
try {
  skipWorktree = new Set(execFileSync('git', ['ls-files', '-v', '*.md', '**/*.md'], { cwd: ROOT, encoding: 'utf8' })
    .split(/\r?\n/).filter((line) => line.startsWith('S ')).map((line) => line.slice(2)));
} catch { /* Without git metadata, read the working files as before. */ }
const trackedSet = new Set(tracked);
const isDanglingSymlink = (p) => { try { return fs.lstatSync(p).isSymbolicLink() && !fs.existsSync(p); } catch { return false; } };
const linkRe = /!?\[[^\]]*\]\(([^)\s]+)(?:\s+"[^"]*")?\)/g;
for (const file of [...tracked, ...untrackedNew]) {
  // Scratch snapshots are not documentation sources.
  if (file.startsWith('.tmp/') || /(^|\/)\.hotstep-/.test(file)) continue;
  let raw;
  try {
    raw = skipWorktree.has(file)
      ? execFileSync('git', ['show', `:${file}`], { cwd: ROOT, encoding: 'utf8' })
      : fs.readFileSync(path.join(ROOT, file), 'utf8');
  } catch (e) {
    // Only an untracked dangling symlink is skipped; a missing tracked doc is a real failure.
    if (e.code === 'ENOENT' && !trackedSet.has(file) && isDanglingSymlink(path.join(ROOT, file))) { warn.push(`${file}: unreadable (skipped - broken symlink)`); continue; }
    // A tracked doc deleted from the worktree is a real failure, but reporting it beats crashing
    // the whole check with a stack trace before the other sections have run.
    if (e.code === 'ENOENT' && trackedSet.has(file)) { fail.push(`${file}: tracked in the index but missing from the worktree — commit the deletion, or restore the file`); continue; }
    throw e;
  }
  const text = raw.replace(/```[\s\S]*?```/g, '').replace(/`[^`\n]*`/g, '');
  for (const m of text.matchAll(linkRe)) {
    let target = m[1];
    if (/^(https?:|mailto:|#|data:)/.test(target)) continue;
    const encoded = target.split('#')[0];
    try {
      target = decodeURIComponent(encoded);
    } catch {
      fail.push(`${file}: malformed percent-encoding in link ${m[1]}`);
      continue;
    }
    if (!target) continue;
    const resolved = path.resolve(path.dirname(path.join(ROOT, file)), target);
    if (fs.existsSync(resolved)) continue;
    // Agent-only files can exist locally but be absent from CI and public checkouts.
    if (spawnSync('git', ['check-ignore', '-q', '--', rel(resolved)], { cwd: ROOT }).status === 0) {
      warn.push(`${file}: gitignored link target missing ${m[1]}`);
      continue;
    }
    // A missing screenshot that the page already flags with <!-- screenshot: needed --> is a
    // known gap, reported but not fatal, so CI does not block on images only a human can take.
    if (m[0].startsWith('!') && raw.includes('screenshot: needed')) warn.push(`${file}: screenshot missing ${m[1]}`);
    else fail.push(`${file}: broken link ${m[1]}`);
  }
}

// 5. FEATURES.md reaches every studio page
if (exists('FEATURES.md')) {
  const features = fs.readFileSync(path.join(ROOT, 'FEATURES.md'), 'utf8');
  for (const page of new Set(Object.values(STUDIO_PAGES).filter(Boolean))) {
    if (!features.includes(page.replace(/^docs\//, ''))) fail.push(`FEATURES.md does not link to ${page}`);
  }
}

// 6. UI primitives (docs/dev/ui-design.md)
{
  const BASELINE = 'tools/docs/ui-primitives-baseline.json';
  const counts = {};
  const walk = (dir) => {
    for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
      const p = path.join(dir, e.name);
      // Shells follow docs/dev/skins.md and can't import StyledSelect or Toggle.
      if (e.isDirectory()) { if (rel(p) !== 'ui/src/shells') walk(p); }
      else if (e.name.endsWith('.tsx')) {
        // Comments off first: the shared components describe the native widgets they replace.
        const src = fs.readFileSync(p, 'utf8').replace(/\/\*[\s\S]*?\*\//g, '').replace(/^\s*\/\/.*$/gm, '');
        const n = (src.match(/<select[\s>]/g) || []).length + (src.match(/type=["']checkbox["']/g) || []).length;
        if (n) counts[rel(p)] = n;
      }
    }
  };
  walk(path.join(ROOT, 'ui/src'));
  const baseline = exists(BASELINE) ? JSON.parse(fs.readFileSync(path.join(ROOT, BASELINE), 'utf8')) : {};
  if (process.argv.includes('--update-ui-baseline')) {
    // Only shrink: a file that is not in the baseline is never added here.
    const next = Object.fromEntries(Object.keys(baseline).sort().flatMap((k) => {
      const n = Math.min(counts[k] ?? 0, baseline[k]);
      return n > 0 ? [[k, n]] : [];
    }));
    fs.writeFileSync(path.join(ROOT, BASELINE), JSON.stringify(next, null, 2) + '\n');
    console.log(`[check-docs] ${BASELINE}: ${Object.keys(next).length} file(s), ${Object.values(next).reduce((a, b) => a + b, 0)} native control(s) still allowed`);
  } else {
    for (const [file, n] of Object.entries(counts)) {
      const allowed = baseline[file] ?? 0;
      if (n > allowed) fail.push(`${file}: ${n} native <select>/checkbox(es), baseline allows ${allowed} — use StyledSelect / Toggle (docs/dev/ui-design.md)`);
      else if (n < allowed) warn.push(`${file}: baseline allows ${allowed} native control(s) but ${n} remain — run check-docs.mjs --update-ui-baseline`);
    }
    for (const file of Object.keys(baseline)) if (!(file in counts)) warn.push(`${file}: in ui-primitives-baseline.json but clean — run check-docs.mjs --update-ui-baseline`);
  }
}

// 7. Page formatting (docs/dev/docs-contributing.md § Rules for every page).
// Tables are compact (|---|), prose is hand-wrapped at about 80 columns, and no line
// carries trailing whitespace. Prettier formats the TypeScript, not the pages: it pads
// every table column, which a cell of 250 characters turns into a 1000-character row.
// Fenced blocks are skipped, because a Makefile recipe or a bibtex entry has its own rules.
{
  // A pipe escaped as \| and a pipe inside inline code are content, not a column break.
  const countCells = (line) =>
    Math.max(0, line.replace(/\\\|/g, 'ESC').replace(/`[^`]*`/g, 'CODE').split('|').length - 2);
  for (const file of [...tracked, ...untrackedNew]) {
    if (file.startsWith('.tmp/') || /(^|\/)\.hotstep-/.test(file)) continue;
    let raw;
    try {
      raw = skipWorktree.has(file)
        ? execFileSync('git', ['show', `:${file}`], { cwd: ROOT, encoding: 'utf8' })
        : fs.readFileSync(path.join(ROOT, file), 'utf8');
    } catch (e) {
      // A tracked page missing from the worktree is section 4's failure, not this one.
      if (e.code === 'ENOENT') continue;
      throw e;
    }
    const lines = raw.split('\n');
    if (raw && !raw.endsWith('\n')) fail.push(`${file}: no newline at end of file`);
    let fenced = false;
    let cols = null;
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      if (/^\s*(```|~~~)/.test(line)) { fenced = !fenced; cols = null; continue; }
      if (fenced) continue;
      if (line !== line.trimEnd()) fail.push(`${file}:${i + 1}: trailing whitespace`);
      if (line.includes('\t')) fail.push(`${file}:${i + 1}: tab outside a code block`);
      if (!line.startsWith('|')) { cols = null; continue; }
      const n = countCells(line);
      if (cols === null) cols = n;
      else if (n !== cols) fail.push(`${file}:${i + 1}: table row has ${n} cells, the header has ${cols}`);
      if (/^\|\s+-{3,}/.test(line)) fail.push(`${file}:${i + 1}: padded table separator, use |---|---|`);
      const cells = line.replace(/\\\|/g, 'ESC').replace(/`[^`]*`/g, 'CODE').split('|').slice(1, -1);
      if (cells.some((cell) => /\S {2,}\S/.test(cell.trim()))) fail.push(`${file}:${i + 1}: table cell padded for alignment, cells are single-spaced`);
    }
  }
}

if (warn.length) console.log(`[check-docs] ${warn.length} warning(s):\n- ${warn.join('\n- ')}`);
if (fail.length) {
  console.error(`[check-docs] ${fail.length} problem(s):\n- ${fail.join('\n- ')}`);
  process.exit(1);
}
console.log('[check-docs] ok');
