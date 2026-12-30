import { transposeAbc } from '../../../../server/src/services/backends/yue2/abcTranspose';
import { splitYue2Tail } from '../../../../server/src/services/backends/yue2/style';
import abcjs from 'abcjs';
import { abcSectionMarks, lyricAlignmentBlocks, sectionAtChar } from '../../utils/abc/abcSections';

export { transposeAbc };

type Slurs = { startSlur?: unknown[]; endSlur?: unknown[] };
type LyricEvent = Slurs & { el_type: string; startChar: number; pitches?: Array<Slurs & { endTie?: boolean }>; rest?: unknown; lyric?: Array<{ syllable: string; divider: string }> };
const isAttack = (event: LyricEvent) => event.el_type === 'note' && !!event.pitches?.length && !event.pitches.every(p => p.endTie);

export function requestedScoreKey(key: string | undefined, caption: string | undefined): string {
  return key?.trim() || splitYue2Tail(caption ?? '').key;
}

/** Shortest pitch shift to a requested major/minor key, when the modes agree. */
export function shiftToRequestedKey(abc: string, requested: string): number {
  const score = /^K:\s*([A-Ga-g])([#b]?)(maj(?:or)?|m(?:in(?:or)?)?)?(?:\s|%|$)/m.exec(abc);
  const target = /^\s*([A-Ga-g])([#b♯♭]?)\s*(major|minor|maj|m|min)?\s*$/i.exec(requested);
  if (!score || !target) throw new Error('A recognised score key and requested key are required.');
  const minor = (mode: string | undefined) => !!mode && /^m(?!aj)/i.test(mode);
  if (minor(score[3]) !== minor(target[3])) throw new Error('The score and requested key have different modes.');
  const pitch = (letter: string, accidental: string) => {
    const value = [0, 2, 4, 5, 7, 9, 11]['CDEFGAB'.indexOf(letter.toUpperCase())];
    return (value + (accidental === '#' || accidental === '♯' ? 1 : accidental === 'b' || accidental === '♭' ? -1 : 0) + 12) % 12;
  };
  const up = (pitch(target[1], target[2]) - pitch(score[1], score[2]) + 12) % 12;
  return up > 6 ? up - 12 : up;
}

/** A deliberately approximate vowel-group split. Existing hyphens mark syllables. */
function syllables(lines: string[]): string[] {
  const result: string[] = [];
  let pending = '';
  for (const line of lines) {
    const words = line.split(/\s+/).filter(Boolean);
    const start = result.length;
    let prefix = '';
    for (const word of words) {
      if (!/[\p{L}\p{N}]/u.test(word)) {
        const punctuation = word.replace(/[~*_\\|]/g, '').replace(/-/g, '\\-');
        if (result.length > start) result[result.length - 1] += punctuation;
        else prefix += punctuation;
        continue;
      }
      const letters = [...word.matchAll(/\p{L}/gu)].map(m => m[0]);
      const letter = letters[0] ?? '';
      const loneConsonant = !word.includes('-') && /^[\p{L}\p{P}]+$/u.test(word) && letters.length === 1
        && /^[\p{Script=Latin}\p{Script=Cyrillic}]$/u.test(letter)
        && !/[аеиоуыэюяіїє]/i.test(letter)
        && !(/\p{Script=Latin}/u.test(letter) && /^[aeiouy]/i.test(letter.normalize('NFD')));
      if (loneConsonant) { pending += word; continue; }
      const parts = splitWord(word);
      if (parts.length) { parts[0] = prefix + pending + parts[0]; prefix = ''; pending = ''; result.push(...parts); }
    }
  }
  if (pending) {
    if (result.length) result[result.length - 1] += pending;
    else result.push(pending);
  }
  return result;
}

function splitWord(word: string): string[] {
    const safe = word.replace(/[~*_\\|]/g, '');
    if (!safe) return [];
    const explicit = safe.split('-').filter(Boolean);
    // Classify Latin accents without decomposing Cyrillic й into a vowel.
    // Latin vowel runs stay together; each Cyrillic vowel starts a syllable.
    const shadow = Array.from(safe, char => {
      if (/[аеиоуыэюяіїє]/i.test(char)) return '1';
      if (/\p{Script=Latin}/u.test(char) && /^[aeiouy]/i.test(char.normalize('NFD'))) return 'a';
      return 'x'.repeat(char.length);
    }).join('');
    let offset = 0;
    const estimated = (shadow.match(/[^a1]*(?:a+|1)(?:[^a1]*(?=[^a1]*[a1])|[^a1]*$)/g) ?? [shadow])
      .map(part => { const original = safe.slice(offset, offset + part.length); offset += part.length; return original; });
    let parts = explicit.length > 1 ? explicit : estimated;
    if (explicit.length <= 1 && /\p{Script=Cyrillic}/u.test(safe)) {
      const vowels = [...safe.matchAll(/[аеиоуыэюяіїє]/gi)].map(match => match.index!);
      const boundaries: number[] = [];
      for (let i = 1; i < vowels.length; i++) {
        const begin = vowels[i - 1] + 1, end = vowels[i];
        let onset = begin;
        if (onset + 1 < end && /й/i.test(safe[onset])) onset++;
        // Count consonants without treating soft signs as separate consonants.
        const letters = [...safe.slice(onset, end).matchAll(/[бвгґджзклмнпрстфхцчшщ]/gi)];
        if (letters.length > 1) {
          onset += letters[0].index! + 1;
          if (/[ьъ]/i.test(safe[onset] ?? '')) onset++;
        }
        boundaries.push(onset);
      }
      parts = boundaries.map((end, i) => safe.slice(i ? boundaries[i - 1] : 0, end));
      parts.push(safe.slice(boundaries.at(-1) ?? 0));
    }
    if (explicit.length === 1 && parts.length > 1 && /^e[.!?,;:]*$/i.test(parts[parts.length - 1])) parts[parts.length - 2] += parts.pop();
    return parts.map((part, i) => part + (i < parts.length - 1 ? '-' : ''));
}

function alignmentLabel(label: string): string {
  const normal = label.trim().toLowerCase();
  return normal.match(/^(intro|verse|pre[ -]?chorus|chorus|post[ -]?chorus|bridge|outro|instrumental|interlude|solo|hook|refrain)(?:\s+\d+)?(?:\s+[-–—:]\s+.+)?$/)?.[1].replace(/[ -]/g, '') ?? normal;
}

/** Add editable w: lines, consuming lyric blocks in order for each section label. */
export function alignLyrics(abc: string, lyrics: string, instrumentalSections: number[] = []) {
  if (/^\s*w:/im.test(abc)) throw new Error('Remove existing w: lines before estimating an alignment.');
  const { blocks, untagged } = lyricAlignmentBlocks(lyrics);
  if (untagged) throw new Error(`Lyric line ${untagged.number} is above the first tag ("${untagged.text}"). Add a section tag above it.`);

  const normalized = abc.replace(/\r\n?/g, '\n');
  const marks = abcSectionMarks(normalized);
  const byLabel = new Map<string, Array<{ label: string; index: number; words: string[] }>>();
  blocks.forEach(({ label, lines }, index) => {
    const key = alignmentLabel(label);
    const queue = byLabel.get(key) ?? [];
    queue.push({ label, index, words: syllables(lines) });
    byLabel.set(key, queue);
  });
  const matched = marks.map(({ label }) => byLabel.get(alignmentLabel(label))?.shift()?.words);
  const unmatched = [...byLabel.values()].flat().filter(block => block.words.length)
    .sort((a, b) => a.index - b.index).map(({ label, index }) => `${index + 1}. ${label}`);
  const tune = abcjs.parseOnly(normalized)[0] as any;
  if (!tune) throw new Error('Could not parse the score.');
  const notes = new Map<number, LyricEvent>();
  for (const line of tune.lines ?? []) for (const staff of line.staff ?? [])
    for (const voice of staff.voices ?? []) for (const event of voice)
      if (event.el_type === 'note' && event.startChar >= 0)
        notes.set(event.startChar, event);
  let offset = 0, section = -1, active = '';
  let slurDepth = 0, held = false;
  const aligned = new Set<number>();
  const out: string[] = [];
  for (const line of normalized.split('\n')) {
    if (marks[section + 1]?.offset === offset) { section++; slurDepth = 0; held = false; }
    const voice = /^\s*V:\s*(\S+)/i.exec(line);
    if (voice) active = voice[1].toLowerCase();
    out.push(line);
    const block = matched[section];
    if (block && active === 'vocal' && !voice && !/^\s*(?:[A-Za-z]:|%)/.test(line)) {
      const starts = [...notes].filter(([pos]) => pos >= offset && pos < offset + line.length).sort((a, b) => a[0] - b[0]);
      let rests = 0;
      const words = starts.flatMap(([, event]) => {
        if (!event.pitches?.length) { rests++; return []; }
        const count = (kind: 'startSlur' | 'endSlur') => event[kind]?.length ?? Math.max(0, ...(event.pitches ?? []).map(p => p[kind]?.length ?? 0));
        const opening = count('startSlur'), closing = count('endSlur');
        let word: string;
        if (!isAttack(event)) word = '*';
        else if (slurDepth > 0) word = held ? '_' : '*';
        else { word = block.shift() ?? '*'; held = word !== '*'; }
        slurDepth = Math.max(0, slurDepth + opening - closing);
        if (!slurDepth) held = false;
        const output = word === '_' || word === '*' ? [...Array(rests).fill('*'), word] : [word];
        rests = 0;
        return output;
      });
      if (words.some(word => word !== '*')) {
        aligned.add(section);
        out.push(`w:${words.join(' ')}`);
      }
    }
    offset += line.length + 1;
  }
  return {
    abc: aligned.size ? out.join(abc.includes('\r\n') ? '\r\n' : '\n') : abc,
    remaining: matched.reduce((n, block) => n + (block?.length ?? 0), 0),
    skipped: marks.flatMap(({ label }, i) => aligned.has(i) || instrumentalSections.includes(i) || /\binstrumental\b/i.test(label) ? [] : [`${i + 1}. ${label}`]),
    unmatched,
  };
}

type LyricLine = { line: number; section: number; events: LyricEvent[]; words: number[] };
type LyricToken = { text: string; rendered: string };
const emptyLyric = '';
const renderedLyric = (event: LyricEvent, verse: number) => {
  const lyric = event.lyric?.[verse];
  return lyric?.syllable ? `${lyric.syllable}\u0000${lyric.divider}` : emptyLyric;
};

function scoreLines(abc: string) {
  const normalized = abc.replace(/\r\n?/g, '\n');
  const lines = normalized.split('\n');
  const marks = abcSectionMarks(normalized);
  const tune = abcjs.parseOnly(normalized)[0] as any;
  if (!tune) throw new Error('Could not parse the score.');
  const events: LyricEvent[] = [];
  for (const line of tune.lines ?? []) for (const staff of line.staff ?? [])
    for (const voice of staff.voices ?? []) for (const event of voice)
      if ((event.el_type === 'note' || event.el_type === 'bar') && event.startChar >= 0) events.push(event);
  const groups: LyricLine[] = [];
  let offset = 0, vocal = false;
  lines.forEach((line, index) => {
    const voice = /^\s*V:\s*(\S+)/i.exec(line);
    if (voice) vocal = voice[1].toLowerCase() === 'vocal';
    if (vocal && !voice && !/^\s*(?:[A-Za-z]:|%|$)/.test(line)) {
      const notes = events.filter(event => event.startChar >= offset && event.startChar < offset + line.length)
        .sort((a, b) => a.startChar - b.startChar);
      const words: number[] = [];
      for (let j = index + 1; j < lines.length && /^\s*w:/i.test(lines[j]); j++) words.push(j);
      if (notes.some(event => event.el_type === 'note')) groups.push({ line: index, section: sectionAtChar(marks, offset), events: notes, words });
    }
    offset += line.length + 1;
  });
  return { lines, groups };
}

/** Source note offsets for each editable verse, in the normalized ABC. */
export function lyricAttachments(abc: string) {
  try {
    const { groups } = scoreLines(abc);
    return groups.flatMap((group, index) => group.events.filter(isAttack).flatMap(event =>
      (event.lyric ?? []).flatMap((lyric, verse) => {
        if (!lyric.syllable || group.words[verse] === undefined) return [];
        let first = index, last = index;
        while (first > 0 && groups[first - 1].section === group.section && groups[first - 1].words[verse] !== undefined) first--;
        while (last + 1 < groups.length && groups[last + 1].section === group.section && groups[last + 1].words[verse] !== undefined) last++;
        const domain = groups.slice(first, last + 1).flatMap(part => part.events.filter(isAttack).map(note => note.startChar));
        return [{ char: event.startChar, verse, text: lyric.syllable, domain }];
      })));
  } catch { return []; }
}

function readTokens(text: string): string[] {
  const body = text.replace(/^\s*w:\s*/i, '').trim();
  const unsupported = () => new Error('This verse uses unsupported lyric controls; edit its w: text.');
  if (/[\\%]/.test(body) || /(^|\s)-|--/.test(body)) throw unsupported();
  const tokens: string[] = [];
  for (const part of body.split(/\s+/).filter(Boolean)) {
    const pieces = part.match(/[*_|]|[^*_|-]+-?/g) ?? [];
    if (pieces.join('') !== part || pieces.some(piece => /^~|~-?$|~~/.test(piece))) throw unsupported();
    tokens.push(...pieces);
  }
  return tokens;
}

const trailingStars = (tokens: string[], end = tokens.length) => {
  let n = 0;
  while (tokens[end - 1 - n] === '*') n++;
  return n;
};

/** Reads one w: line the way abcjs's addWords spends it: a note or rest takes
 *  `*` and `_` (a rest takes no word), and `|` holds everything up to a bar line.
 *  `keep` values are how many `*` the source wrote before leaving the rest
 *  implicit, so a rewrite stays as short as the original. */
function readVerse(events: LyricEvent[], text: string) {
  const words = readTokens(text);
  const slots: Array<{ event: LyricEvent; token: LyricToken; text: string }> = [];
  const tied = new Map<LyricEvent, string>();
  const bars = new Map<LyricEvent, number>();
  let at = 0, absorbed = 0, short = false;
  for (const event of events) {
    const next = words[at];
    if (event.el_type === 'bar') {
      if (next === '|') { bars.set(event, absorbed ? trailingStars(words, at) : Infinity); at++; }
      absorbed = 0;
      continue;
    }
    if (next === '|') absorbed++;
    if (!event.pitches?.length) {
      if (next === '_') throw new Error('This verse uses a melisma across a rest; edit its w: text.');
      if (next === '*') at++;
      continue;
    }
    const word = next === '|' ? '*' : next ?? '*';
    if (next === undefined) short = true;
    else if (next !== '|') at++;
    if (!isAttack(event)) {
      if (word !== '*' && word !== '_') throw new Error('This verse uses tied-note lyrics; edit its w: text.');
      tied.set(event, word);
    } else slots.push({ event, text: word, token: { text: word, rendered: emptyLyric } });
  }
  let tail: number | undefined;
  if (at === words.length - 1 && words[at] === '|') tail = absorbed ? trailingStars(words, at) : Infinity;
  else if (at < words.length) throw new Error('This verse has words beyond its notes; edit its w: text.');
  return { slots, tied, bars, tail, end: short ? trailingStars(words) : Infinity };
}

const blankToken = (text = '*'): LyricToken => ({ text, rendered: emptyLyric });
const joinTokens = (first: LyricToken, second: LyricToken): LyricToken => ({
  // A hyphen would split the two onto separate notes again.
  text: `${first.text.replace(/-$/, '')}~${second.text}`,
  rendered: `${first.rendered.split('\u0000')[0]}\u00a0${second.rendered}`,
});

/** `ripple` and `single` move a syllable `delta` notes. The other two are the
 *  explicit melisma/stacking actions: `join` acts on the note `delta` away,
 *  `extend` counts `delta` from the end of the syllable's current melisma. */
export type LyricMove = 'ripple' | 'single' | 'join' | 'extend';

/** Edit one syllable within a section. A refused edit returns the original ABC. */
export function moveLyric(abc: string, char: number, verse: number, delta: number, mode: LyricMove): { abc: string; message?: string; focusChar?: number } {
  try {
    if (!Number.isInteger(delta) || (!delta && mode !== 'join')) return { abc };
    const { lines, groups } = scoreLines(abc);
    const selected = groups.findIndex(group => group.events.some(event => event.startChar === char && isAttack(event)) && group.words[verse] !== undefined);
    if (selected < 0) throw new Error('This lyric cannot be moved; edit its w: text.');
    const section = groups[selected].section;
    let first = selected, last = selected;
    while (first > 0 && groups[first - 1].section === section && groups[first - 1].words[verse] !== undefined) first--;
    while (last + 1 < groups.length && groups[last + 1].section === section && groups[last + 1].words[verse] !== undefined) last++;
    const domain = groups.slice(first, last + 1);
    const verses = domain.map(group => readVerse(group.events, lines[group.words[verse]]));
    const slots = verses.flatMap(part => part.slots);
    for (const slot of slots) {
      const rendered = renderedLyric(slot.event, verse);
      if ((slot.text === '*' || slot.text === '_') !== !rendered) throw new Error('This verse uses unsupported lyric controls; edit its w: text.');
      slot.token.rendered = rendered;
    }
    const index = slots.findIndex(slot => slot.event.startChar === char);
    const tokens = slots.map(slot => slot.token);
    if (index < 0 || !tokens[index].rendered) throw new Error('Select a syllable to move.');
    let held = 0;
    while (tokens[index + held + 1]?.text === '_') held++;
    const offset = mode === 'extend' ? held + delta : delta;
    const target = index + offset;
    if (target < 0 || target >= slots.length) throw new Error('No free notes left in this section.');
    let focus = target;
    if (mode === 'join' || mode === 'extend') {
      if (offset >= 0 && offset <= held) {
        for (let i = target + 1; i <= index + held; i++) tokens[i] = blankToken();
        if (!offset) tokens[index] = { ...tokens[index], rendered: tokens[index].rendered.replace(/\u0000_$/, '\u0000 ') };
        focus = index;
      } else {
        const stack = !!tokens[target].rendered;
        if (offset < 0 && tokens[target].text === '*') throw new Error('No syllable to join there.');
        if (held && (stack || offset < 0)) throw new Error('Occupied note: move blocked.');
        if (!stack && tokens[target].text !== '*') throw new Error('Occupied note: move blocked.');
        for (let i = Math.min(target, index + held) + 1; i < Math.max(target, index); i++)
          if (tokens[i].text !== '*') throw new Error('Occupied note: move blocked.');
        if (stack) {
          tokens[target] = offset > 0 ? joinTokens(tokens[index], tokens[target]) : joinTokens(tokens[target], tokens[index]);
          tokens[index] = blankToken();
        } else {
          for (let i = index + held + 1; i <= target; i++) tokens[i] = blankToken('_');
          focus = index;
        }
      }
    } else if (mode === 'single') {
      if (held) throw new Error('A melisma cannot be moved alone; remove it first.');
      const step = Math.sign(delta);
      for (let i = index + step; step > 0 ? i <= target : i >= target; i += step)
        if (tokens[i].text !== '*') throw new Error('Occupied note: move blocked.');
      tokens[target] = tokens[index]; tokens[index] = blankToken();
    } else if (delta > 0) {
      if (tokens.slice(-delta).some(token => token.text !== '*')) throw new Error('No free notes left in this section.');
      tokens.splice(index, 0, ...Array.from({ length: delta }, () => blankToken()));
      tokens.splice(-delta);
    } else {
      if (tokens.slice(target, index).some(token => token.text !== '*')) throw new Error('Occupied note: move blocked.');
      tokens.splice(target, -delta);
      tokens.push(...Array.from({ length: -delta }, () => blankToken()));
    }
    let slot = 0;
    domain.forEach((group, part) => {
      const { tied, bars, tail, end } = verses[part];
      const before = slot;
      const output: string[] = [];
      let rests = 0, barStart = 0, glue = false;
      // Drop `*` that a following `|`, or the end of the line, makes redundant.
      const trim = (keep: number, floor: number) => {
        for (let n = trailingStars(output); n > keep && output.length > floor; n--) output.pop();
      };
      for (const event of group.events) {
        if (event.el_type === 'bar') {
          const keep = bars.get(event);
          if (keep !== undefined) { trim(keep, barStart); output.push('|'); rests = 0; }
          barStart = output.length;
          continue;
        }
        if (!event.pitches?.length) { rests++; continue; }
        const token = isAttack(event) ? tokens[slot++] : undefined;
        const text = token ? token.text : tied.get(event)!;
        if (text === '*' || text === '_') output.push(...Array(rests).fill('*'));
        // `la_` and `la _` draw differently, so a glued extender stays glued.
        if (text === '_' && !rests && glue) output[output.length - 1] += '_';
        else output.push(text);
        glue = !!token?.rendered.endsWith('\u0000_');
        rests = 0;
      }
      if (tail !== undefined) { trim(tail, barStart); output.push('|'); }
      // Only under the last verse: abcjs numbers verses per note, so a short line above another shifts it.
      else if (verse === group.words.length - 1) trim(end, 0);
      if (tokens.slice(before, slot).some((token, i) => token.text !== slots[before + i].text))
        lines[group.words[verse]] = `w:${output.join(' ') || '*'}`;
    });
  const result = lines.join(abc.includes('\r\n') ? '\r\n' : '\n');
    const checked = scoreLines(result).groups;
    const after = checked.slice(first, last + 1).flatMap(group => group.events.filter(isAttack));
    if (after.length !== slots.length || after.some((event, i) => renderedLyric(event, verse) !== tokens[i].rendered))
      throw new Error('This verse uses unsupported lyric controls; edit its w: text.');
    if (checked.length !== groups.length || groups.some((group, i) => {
      const next = checked[i];
      return !next || next.events.length !== group.events.length || group.events.some((event, j) => {
        const other = next.events[j];
        const count = Math.max(event.lyric?.length ?? 0, other.lyric?.length ?? 0);
        return Array.from({ length: count }, (_, v) => v).some(v =>
          (v !== verse || i < first || i > last) && renderedLyric(event, v) !== renderedLyric(other, v));
      });
    })) throw new Error('This verse uses unsupported lyric controls; edit its w: text.');
    return { abc: result, focusChar: after[focus].startChar };
  } catch (error) { return { abc, message: error instanceof Error ? error.message : String(error) }; }
}
