// MusicXML import entry: unzip/read the file, list parts and run the converter.

import { unzipSync, strFromU8 } from 'fflate';
import { isPresent } from '@/utils/guards';
import { MusicXmlImportError, type MusicXmlResult } from './types';
import { MAX_ENTRIES, MAX_FILE, MAX_XML, clean, descendants, value, xml } from './xml';
import { partwise } from './navigation';
import { convert } from './convert';

export type { MusicXmlPart, MusicXmlResult } from './types';
export { MusicXmlImportError } from './types';

export async function importMusicXml(
  file: Blob,
  fileName: string,
  opts: { partId?: string; staff?: number; verse?: string } = {},
): Promise<MusicXmlResult> {
  if (!/\.(musicxml|xml|mxl)$/i.test(fileName))
    throw new MusicXmlImportError('Choose a .musicxml, .xml or .mxl file');
  if (file.size > MAX_FILE) throw new MusicXmlImportError('MusicXML file is too large');
  let source: string;
  if (/\.mxl$/i.test(fileName)) {
    let entries: Record<string, Uint8Array>;
    let count = 0,
      totalSize = 0;
    try {
      entries = unzipSync(new Uint8Array(await file.arrayBuffer()), {
        filter: (e) => {
          totalSize += e.originalSize;
          if (++count > MAX_ENTRIES || e.originalSize > MAX_XML || totalSize > 32 * 1024 * 1024)
            throw new MusicXmlImportError('MXL archive exceeds limits');
          return (
            e.name === 'META-INF/container.xml' ||
            e.name.endsWith('.xml') ||
            e.name.endsWith('.musicxml')
          );
        },
      });
    } catch {
      throw new MusicXmlImportError('Invalid MXL archive');
    }
    if (
      Object.keys(entries).length > MAX_ENTRIES ||
      Object.values(entries).some((e) => e.length > MAX_XML)
    )
      throw new MusicXmlImportError('MXL archive exceeds limits');
    const container = entries['META-INF/container.xml'];
    if (!container) throw new MusicXmlImportError('MXL container.xml is missing');
    const root = xml(strFromU8(container)).querySelector('rootfile')?.getAttribute('full-path');
    if (!root || root.includes('..') || root.startsWith('/') || !entries[root])
      throw new MusicXmlImportError('MXL rootfile is missing');
    source = strFromU8(entries[root]);
  } else source = await file.text();
  const doc = xml(source);
  const nodes = partwise(doc);
  const parts = nodes.map((p) => {
    const id = p.getAttribute('id') ?? '';
    const info = descendants(doc.documentElement, 'score-part').find(
      (x) => x.getAttribute('id') === id,
    );
    return {
      id,
      name: info ? value(info, 'part-name') : id,
      staves: Math.max(
        1,
        ...descendants(p, 'staves').map((x) => Number(x.textContent) || 1),
        ...descendants(p, 'staff').map((x) => Number(x.textContent) || 1),
      ),
      voices: new Set(descendants(p, 'voice').map((x) => x.textContent?.trim())).size || 1,
      hasLyrics: descendants(p, 'lyric').length > 0,
      verses: [...new Set(descendants(p, 'lyric').map((x) => x.getAttribute('number') ?? ''))],
    };
  });
  if (!parts.length) throw new MusicXmlImportError('No parts found');
  const title = clean(doc.querySelector('work-title, movement-title')?.textContent ?? '');
  const selected = opts.partId
    ? nodes.find((p) => p.getAttribute('id') === opts.partId)
    : nodes.length === 1
      ? nodes[0]
      : undefined;
  if (opts.partId && !selected) throw new MusicXmlImportError('Selected part was not found');
  if (!selected)
    return { abc: '', title, lyrics: '', chords: null, parts, partId: null, warnings: [] };
  const warnings = new Set<string>();
  const info = parts.find((p) => p.id === selected.getAttribute('id'))!;
  const staff = opts.staff ?? 1;
  if (staff < 1 || staff > info.staves)
    throw new MusicXmlImportError('Selected staff was not found');
  const verse =
    opts.verse !== undefined && info.verses.includes(opts.verse)
      ? opts.verse
      : info.verses.includes('1')
        ? '1'
        : (info.verses[0] ?? '');
  if (info.voices > 1)
    warnings.add('Multiple voices: the first voice on the chosen staff is imported');
  const result = convert(
    selected,
    nodes.filter((p) => p !== selected),
    warnings,
    staff,
    verse,
  );
  if (result.abc.length > 5120) {
    const playedBars = [...result.abc.matchAll(/^V: Vocal\n([^\n]+)/gm)].flatMap((m) =>
      m[1].split('|').filter(isPresent),
    ).length;
    const near = Math.max(1, Math.floor((5120 / result.abc.length) * playedBars));
    warnings.add(
      `This score may pass YuE2's 5,120-token limit and be cut near played bar ${near} (estimated from ABC length); check the final bars`,
    );
  }
  return { ...result, title, parts, partId: info.id, warnings: [...warnings] };
}
