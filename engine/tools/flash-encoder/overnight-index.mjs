// Build one page that links the blind sheets an overnight-queue run made.
//   node overnight-index.mjs <listening folder> <status.json> [<status.json> ...]
// Writes <listening folder>/2026-12-14-overnight-index.html. A sheet is linked when its folder is in
// the listening folder (copy a remote PC's sheets there first); other albums show their state.
import fs from 'node:fs';
import path from 'node:path';

const [listening, ...files] = process.argv.slice(2);
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const rows = [];
for (const f of files) {
  const status = JSON.parse(fs.readFileSync(f, 'utf8'));
  for (const [id, s] of Object.entries(status)) rows.push({ id, ...s });
}
const body = rows.map((r) => {
  const folder = `2026-12-14-${r.id}-flash-dit-lora`;
  const has = fs.existsSync(path.join(listening, folder, 'index.html'));
  const cell = has ? `<a href="${esc(folder)}/index.html">Open the blind sheet</a>` : esc(r.error ?? r.state ?? 'not run');
  const min = (x) => (x ? `${Math.round(x / 60)} min` : '');
  return `<tr><td>${esc(r.artist)}</td><td>${esc(r.id)}</td><td>${esc(r.songs)}</td><td>${esc(r.state)}</td><td>${min(r.latentsSec)}</td><td>${min(r.trainSec)}</td><td>${cell}</td></tr>`;
}).join('\n');
const html = `<!doctype html><meta charset="utf-8"><title>Flash DiT LoRA overnight sheets</title>
<style>body{font:15px system-ui;margin:2rem;max-width:60rem}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #8884;padding:.4rem .6rem;text-align:left}</style>
<h1>Flash DiT LoRA, one adapter per album</h1>
<p>Each sheet is blind: base DiT and the adapter after 500, 1000 and 2000 steps, shuffled per tab and loudness-matched. Tabs 1 to 5 are in the album's style, tabs 6 and 7 are other genres. Score the sheet, then compare with the named artist's record.</p>
<table><tr><th>Artist</th><th>Dataset</th><th>Songs</th><th>State</th><th>Refine</th><th>Train</th><th>Sheet</th></tr>
${body}
</table>`;
fs.writeFileSync(path.join(listening, '2026-12-14-overnight-index.html'), html);
console.log(`${rows.length} albums -> ${path.join(listening, '2026-12-14-overnight-index.html')}`);
