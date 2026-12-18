// Bar shape, partwise conversion and repeat/navigation resolution.

import { MusicXmlImportError } from './types';
import { child, children, descendants } from './xml';

export interface Bar {
  body: string;
  rest: boolean;
}

/** Convert the timewise container into the partwise shape used by the parser. */
export function partwise(doc: Document): Element[] {
  const root = doc.documentElement;
  if (root.localName === 'score-partwise') return children(root, 'part');
  if (root.localName !== 'score-timewise')
    throw new MusicXmlImportError('Only score-partwise or score-timewise MusicXML is supported');
  const ids = children(child(root, 'part-list') ?? root, 'score-part').map(
    (p) => p.getAttribute('id') ?? '',
  );
  const parts = ids.map((id) => {
    const part = doc.createElement('part');
    part.setAttribute('id', id);
    for (const measure of children(root, 'measure')) {
      const source = children(measure, 'part').find((p) => p.getAttribute('id') === id);
      const copy = doc.createElement('measure');
      for (const attr of Array.from(measure.attributes)) copy.setAttribute(attr.name, attr.value);
      for (const item of Array.from(source?.children ?? [])) copy.appendChild(item.cloneNode(true));
      part.appendChild(copy);
    }
    return part;
  });
  return parts;
}

/** Resolve written navigation before assigning score time. A finite play count and
 * cycle guard keep malformed repeat instructions from looping indefinitely. */
export function playOrder(measures: Element[], warnings: Set<string>): number[] {
  const left = (m: Element) =>
    children(m, 'barline').filter((b) => b.getAttribute('location') !== 'right');
  const right = (m: Element) =>
    children(m, 'barline').filter((b) => b.getAttribute('location') !== 'left');
  const hasRepeat = (bars: Element[], direction: string) =>
    bars.some((b) => children(b, 'repeat').some((r) => r.getAttribute('direction') === direction));
  const ending = (bars: Element[]) => bars.flatMap((b) => children(b, 'ending'));
  const start = measures.map((m) => hasRepeat(left(m), 'forward'));
  const back = measures.map((m) =>
    right(m)
      .flatMap((b) => children(b, 'repeat'))
      .find((r) => r.getAttribute('direction') === 'backward'),
  );
  const allowed: (Set<number> | null)[] = [];
  let current: Set<number> | null = null;
  for (let i = 0; i < measures.length; i++) {
    for (const e of ending(left(measures[i])))
      if (e.getAttribute('type') === 'start')
        current = new Set((e.getAttribute('number') ?? '').split(/[,\s-]+/).map(Number));
    allowed.push(current);
    for (const e of ending(right(measures[i])))
      if (e.getAttribute('type') === 'stop' || e.getAttribute('type') === 'discontinue')
        current = null;
  }
  const directions = measures.map((m) => descendants(m, 'direction'));
  const sound = (i: number, attr: string) =>
    directions[i].some((d) => descendants(d, 'sound').some((s) => s.hasAttribute(attr)));
  const words = (i: number) =>
    directions[i]
      .flatMap((d) => descendants(d, 'words'))
      .map((w) => w.textContent ?? '')
      .join(' ')
      .toLowerCase();
  const segno = measures.findIndex(
    (_, i) => sound(i, 'segno') || directions[i].some((d) => descendants(d, 'segno').length),
  );
  const coda = measures.findIndex(
    (_, i) => sound(i, 'coda') || directions[i].some((d) => descendants(d, 'coda').length),
  );
  const order: number[] = [];
  const visits = new Map<number, number>();
  let repeatStart = 0,
    pass = 1,
    jumped = false,
    codaJumped = false,
    i = 0;
  while (i < measures.length && order.length < 2048) {
    if (start[i] && (!visits.has(i) || pass === 1)) repeatStart = i;
    // `allowed` is the set of passes the measure is written for (null = every
    // pass). A measure inside the active ending plays; one outside it is skipped,
    // so the first ending must not play on the second pass and vice versa.
    if (allowed[i] === null || allowed[i]!.has(pass)) order.push(i);
    visits.set(i, (visits.get(i) ?? 0) + 1);
    const backward = back[i];
    if (backward && pass < Math.max(2, Number(backward.getAttribute('times')) || 2)) {
      pass++;
      i = repeatStart;
      continue;
    }
    if (backward && !allowed[i + 1]?.has(pass)) pass = 1;
    const cue = words(i);
    const ds = sound(i, 'dalsegno') || /d\.?\s?s\.?\s?(?:al|to|$)/i.test(cue);
    const dc = sound(i, 'dacapo') || /d\.?\s?c\.?\s?(?:al|to|$)/i.test(cue);
    if (!jumped && (ds || dc)) {
      jumped = true;
      i = ds && segno >= 0 ? segno : 0;
      continue;
    }
    if (jumped && !codaJumped && coda >= 0 && (sound(i, 'tocoda') || /to\s*coda/i.test(cue))) {
      codaJumped = true;
      i = coda;
      continue;
    }
    if (jumped && (sound(i, 'fine') || /\bfine\b/i.test(cue))) break;
    if (
      ending(right(measures[i])).some((e) =>
        e
          .getAttribute('number')
          ?.split(/[,\s-]+/)
          .includes(String(pass)),
      )
    )
      pass = 1;
    i++;
  }
  if (order.length >= 2048)
    warnings.add('Navigation exceeds 2,048 played measures; the score is cut there');
  return order;
}

// Chord symbols use YuE2's chord set (upstream abc_tools.QUALITIES); MusicXML
