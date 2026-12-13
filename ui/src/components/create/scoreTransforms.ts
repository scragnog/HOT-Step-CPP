import { transposeAbc } from '../../../../server/src/services/backends/yue2/abcTranspose';
import { splitYue2Tail } from '../../../../server/src/services/backends/yue2/style';
import abcjs from 'abcjs';
import { sectionPairingError } from '../../utils/abc/abcSections';

export { transposeAbc };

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

/** Add editable w: lines to a score with matching section tags. */
export function alignLyrics(abc: string, lyrics: string): { abc: string; remaining: number } {
  if (/^\s*w:/im.test(abc)) throw new Error('Remove existing w: lines before estimating an alignment.');
  const normalized = abc.replace(/\r\n?/g, '\n');
  const lines = normalized.split('\n');
  const labels = lines.filter(l => /^\s*%(?!%)/.test(l)).map(l => l.trim().slice(1).trim());
  const mismatch = sectionPairingError(labels, lyrics);
  if (mismatch) throw new Error(mismatch);
  const blocks = lyrics.split(/^\s*\[[^\]\n]+\]\s*$/m).slice(1).map(syllables);
  const tune = abcjs.parseOnly(normalized)[0] as any;
  if (!tune) throw new Error('Could not parse the score.');
  const notes = new Map<number, boolean>();
  for (const line of tune.lines ?? []) for (const staff of line.staff ?? [])
    for (const voice of staff.voices ?? []) for (const event of voice)
      if (event.el_type === 'note' && event.pitches?.length && event.startChar >= 0)
        notes.set(event.startChar, event.pitches.every((p: { endTie?: boolean }) => !!p.endTie));
  let offset = 0, section = -1, active = '', sawVocal = false, added = 0;
  const out: string[] = [];
  for (const line of lines) {
    if (/^\s*%(?!%)/.test(line)) section++;
    const voice = /^\s*V:\s*(\S+)/i.exec(line);
    if (voice) active = voice[1].toLowerCase();
    out.push(line);
    if (active === 'vocal' && !voice && section >= 0 && !/^\s*(?:[A-Za-z]:|%)/.test(line)) {
      const starts = [...notes].filter(([pos]) => pos >= offset && pos < offset + line.length).sort((a, b) => a[0] - b[0]);
      if (starts.length) {
        sawVocal = true;
        const words = starts.map(([, tied]) => {
          if (tied) return '*';
          const word = blocks[section]?.shift();
          if (word) added++;
          return word ?? '*';
        });
        out.push(`w:${words.join(' ')}`);
      }
    }
    offset += line.length + 1;
  }
  if (!sawVocal || !added) throw new Error('No matching Vocal notes and lyric syllables were found.');
  return { abc: out.join(abc.includes('\r\n') ? '\r\n' : '\n'), remaining: blocks.reduce((n, b) => n + b.length, 0) };
}
