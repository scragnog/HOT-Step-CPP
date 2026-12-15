// This script is the sole writer of the server library and the embedded UI copy.
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

export function extractSections(examples) {
  const counts = new Map();
  for (const example of examples) {
    for (const match of (example.lyrics ?? '').matchAll(/\[([^\]\r\n]+)\]/g)) {
      const [section, ...rest] = match[1].split(' - ');
      if (!rest.length || !section.trim()) continue;
      for (const part of rest.join(' - ').split(',').map(s => s.trim()).filter(Boolean)) {
        const key = JSON.stringify([section.trim(), part]);
        counts.set(key, (counts.get(key) ?? 0) + 1);
      }
    }
  }
  return [...counts].map(([key, count]) => { const [section, part] = JSON.parse(key); return { section, part, count }; })
    .sort((a, b) => a.section.localeCompare(b.section) || a.part.localeCompare(b.part));
}

export function updateEmbeddedNotes(source, rows) {
  const text = source.replace(/\r\n/g, '\n');
  const data = JSON.stringify(rows.map(({ section, part, count }) => [section.replace(/\s+\d+$/, ''), part, count]));
  const pattern = /(?<=\/\/ BEGIN ARRANGEMENT NOTES\n)[\s\S]*?(?=\n\/\/ END ARRANGEMENT NOTES)/;
  if (!pattern.test(text)) throw new Error('Arrangement note markers missing');
  return text.replace(pattern, `const arrangementNotes: [string, string, number][] = ${data};`);
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  const input = process.argv[2];
  if (!input) throw new Error('Usage: node tools/extract-flash-arrangement-notes.mjs <examples.json>');
  const rows = extractSections(JSON.parse(readFileSync(input, 'utf8')));
  writeFileSync(new URL('../server/src/data/flash-arrangement-notes.json', import.meta.url), JSON.stringify(rows, null, 2) + '\n');
  const source = new URL('../ui-next/src/app/parts/LyricSheet.tsx', import.meta.url);
  writeFileSync(source, updateEmbeddedNotes(readFileSync(source, 'utf8'), rows));
}
