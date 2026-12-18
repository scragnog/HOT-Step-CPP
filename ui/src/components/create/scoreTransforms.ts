import { transposeAbc } from '../../../../server/src/contracts/abcTranspose';
import { splitYue2Tail } from '../../../../server/src/contracts/yue2Tail';
import abcjs from 'abcjs';
import { abcSectionMarks, lyricAlignmentBlocks } from '../../utils/abc/abcSections';

export { transposeAbc };

interface AbcNoteEvent {
  el_type?: string;
  pitches?: Array<{ endTie?: boolean }>;
  startChar?: number;
}

interface AbcTune {
  lines?: Array<{ staff?: Array<{ voices?: Array<Array<AbcNoteEvent>> }> }>;
}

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
function syllables(text: string): string[] {
  return text.split(/\s+/).filter(Boolean).flatMap(word => {
    const safe = word.replace(/[~*_\\|]/g, '');
    if (!safe) return [];
    const explicit = safe.split('-').filter(Boolean);
    const parts = explicit.length > 1 ? explicit : (safe.match(/[^aeiouyAEIOUY]*[aeiouyAEIOUY]+(?:[^aeiouyAEIOUY]*(?=[^aeiouyAEIOUY]*[aeiouyAEIOUY])|[^aeiouyAEIOUY]*$)/g) ?? [safe]);
    if (explicit.length === 1 && parts.length > 1 && /^e[.!?,;:]*$/i.test(parts[parts.length - 1])) parts[parts.length - 2] += parts.pop();
    return parts.map((part, i) => part + (i < parts.length - 1 ? '-' : ''));
  });
}

function alignmentLabel(label: string): string {
  const normal = label.trim().toLowerCase();
  return normal.match(/^(intro|verse|pre[ -]?chorus|chorus|post[ -]?chorus|bridge|outro|instrumental|interlude|solo|hook|refrain)(?:\s+\d+)?(?:\s+[-–—:]\s+.+)?$/)?.[1].replace(/[ -]/g, '') ?? normal;
}

/** Add editable w: lines, consuming lyric blocks in order for each section label. */
export function alignLyrics(abc: string, lyrics: string) {
  if (/^\s*w:/im.test(abc)) throw new Error('Remove existing w: lines before estimating an alignment.');
  const { blocks, untagged } = lyricAlignmentBlocks(lyrics);
  if (untagged) throw new Error(`Lyric line ${untagged.number} is above the first tag ("${untagged.text}"). Add a section tag above it.`);

  const normalized = abc.replace(/\r\n?/g, '\n');
  const marks = abcSectionMarks(normalized);
  const byLabel = new Map<string, Array<{ label: string; index: number; words: string[] }>>();
  blocks.forEach(({ label, lines }, index) => {
    const key = alignmentLabel(label);
    const queue = byLabel.get(key) ?? [];
    queue.push({ label, index, words: syllables(lines.join(' ')) });
    byLabel.set(key, queue);
  });
  const matched = marks.map(({ label }) => byLabel.get(alignmentLabel(label))?.shift()?.words);
  const unmatched = [...byLabel.values()].flat().filter(block => block.words.length)
    .sort((a, b) => a.index - b.index).map(({ label, index }) => `${index + 1}. ${label}`);
  const tune = abcjs.parseOnly(normalized)[0] as unknown as AbcTune | undefined;
  if (!tune) throw new Error('Could not parse the score.');
  const notes = new Map<number, boolean>();
  for (const line of tune.lines ?? []) for (const staff of line.staff ?? [])
    for (const voice of staff.voices ?? []) for (const event of voice)
      if (event.el_type === 'note' && event.pitches?.length && event.startChar !== undefined && event.startChar >= 0)
        notes.set(event.startChar, event.pitches.every((p) => !!p.endTie));
  let offset = 0, section = -1, active = '';
  const aligned = new Set<number>();
  const out: string[] = [];
  for (const line of normalized.split('\n')) {
    if (marks[section + 1]?.offset === offset) section++;
    const voice = /^\s*V:\s*(\S+)/i.exec(line);
    if (voice) active = voice[1].toLowerCase();
    out.push(line);
    const block = matched[section];
    if (block?.length && active === 'vocal' && !voice && !/^\s*(?:[A-Za-z]:|%)/.test(line)) {
      const starts = [...notes].filter(([pos]) => pos >= offset && pos < offset + line.length).sort((a, b) => a[0] - b[0]);
      const words = starts.map(([, tied]) => tied ? '*' : block.shift() ?? '*');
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
    skipped: marks.flatMap(({ label }, i) => aligned.has(i) ? [] : [`${i + 1}. ${label}`]),
    unmatched,
  };
}
