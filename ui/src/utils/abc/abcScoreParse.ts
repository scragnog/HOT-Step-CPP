// abcScoreParse.ts — an ABC score read as groups of bars.
//
// Split out of abcSectionMove: the parse model (a `V:` line and one line of
// bars per voice, with `% label` markers between groups) is what every
// section-editing helper reads, and `abcRebar`/`abcChart` import it directly.

export interface Bar { text: string; start: number; count: number }
// pre: the lines before this part's music since the last part (its V: line,
// if it has one); header: the V: line governing it, own or inherited.
export interface Part { pre: string[]; line: string; header: string | null; voice: string; bars: Bar[] }
export interface Group { parts: Part[]; firstBar: number; bars: number }
export type Item = { kind: 'line'; text: string } | { kind: 'marker'; text: string } | { kind: 'group'; group: Group };

export const isMarker = (line: string) => line.trim().startsWith('%') && !line.trim().startsWith('%%') && !!line.trim().slice(1).trim();
const voiceOf = (line: string) => line.trim().slice(2).trim().split(/\s+/)[0] ?? '';
export const isVocal = (line: string) => /vocal/i.test(voiceOf(line)) || /name="Vocal/i.test(line);

/** A music line's bars, splitting on `|` outside chord quotes. */
export function barsOf(line: string, offset: number): Bar[] {
  const bars: Bar[] = [];
  let start = 0, quoted = false;
  for (let i = 0; i <= line.length; i++) {
    const c = line[i];
    if (c === '"') quoted = !quoted;
    if (i < line.length && (c !== '|' || quoted)) continue;
    const text = line.slice(start, i);
    if (text.trim()) {
      const multi = text.trim().replace(/"[^"]*"/g, '').match(/^Z(\d*)$/);
      bars.push({ text, start: offset + start, count: multi ? Math.max(1, Number(multi[1] || 1)) : 1 });
    }
    start = i + 1;
  }
  return bars;
}

export function parseScore(abc: string): { items: Item[]; groups: Group[] } | string {
  const lines = abc.replace(/\r\n?/g, '\n').split('\n');
  const keyLine = lines.findIndex(line => /^K:/.test(line.trim()));
  if (keyLine < 0) return 'The score has no K: line.';
  if (lines.some(line => /\|:|:\||\|\||\[\|/.test(line) && !line.trim().startsWith('%')))
    return 'Repeats and double bar lines are not supported here; move the section in the ABC text.';
  const voiced = lines.some((line, i) => i > keyLine && /^V:/.test(line.trim()));
  const items: Item[] = [], groups: Group[] = [];
  const parts: Part[] = [];
  let header: string | null = null, group: Group | null = null, vocalBars = 0, offset = 0;
  let pending: string[] = [];
  const flush = () => { pending.forEach(text => items.push({ kind: 'line', text })); pending = []; };
  lines.forEach((line, i) => {
    const lineStart = offset;
    offset += line.length + 1;
    const text = line.trim();
    if (i <= keyLine) { items.push({ kind: 'line', text: line }); return; }
    if (isMarker(line)) { flush(); group = null; items.push({ kind: 'marker', text: line }); return; }
    if (!text || text.startsWith('%') || /^[A-Za-z]:/.test(text)) {
      if (/^V:/.test(text)) header = line;
      pending.push(line);
      return;
    }
    const voice = header ? voiceOf(header) : '';
    if (!group || group.parts.some(part => part.voice === voice)) {
      group = { parts: [], firstBar: vocalBars + 1, bars: 0 };
      groups.push(group);
      items.push({ kind: 'group', group });
    }
    const part: Part = { pre: pending, line, header, voice, bars: barsOf(line, lineStart) };
    pending = [];
    group.parts.push(part);
    parts.push(part);
    const count = part.bars.reduce((sum, bar) => sum + bar.count, 0);
    if (!voiced || (header && isVocal(header))) { group.bars = count; vocalBars += count; }
  });
  flush();
  if (voiced && !parts.some(part => part.header && isVocal(part.header))) return 'The score has no Vocal voice.';
  return { items, groups };
}

/** The score bar (1-based, Vocal numbering) that the element at `char`
 *  belongs to, or null when it is not in a bar. A multi-bar rest gives its
 *  first bar. */
