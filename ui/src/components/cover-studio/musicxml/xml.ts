// XML reading helpers shared by the MusicXML importer.

import { MusicXmlImportError } from './types';

export const MAX_FILE = 8 * 1024 * 1024;
export const MAX_XML = 16 * 1024 * 1024;
export const MAX_ENTRIES = 256;
export const child = (node: Element, name: string) =>
  Array.from(node.children).find((e) => e.localName === name);
export const children = (node: Element, name: string) =>
  Array.from(node.children).filter((e) => e.localName === name);
export const value = (node: Element, name: string) => child(node, name)?.textContent?.trim() ?? '';
export const descendants = (node: Element, name: string) => Array.from(node.getElementsByTagName(name));
export const clean = (s: string) =>
  s
    .replace(/[\r\n]+/g, ' ')
    .replace(/[:\\]/g, ' ')
    .trim();

export function xml(text: string): Document {
  if (text.length > MAX_XML) throw new MusicXmlImportError('MusicXML is too large');
  if (/<!ENTITY/i.test(text)) throw new MusicXmlImportError('DTD entities are not supported');
  const doctype =
    /<!DOCTYPE\s+score-(?:partwise|timewise)\s+PUBLIC\s+"-\/\/Recordare\/\/DTD MusicXML [\d.]+ (?:Partwise|Timewise)\/\/EN"\s+"https?:\/\/www\.musicxml\.org\/dtds\/(?:partwise|timewise)\.dtd"\s*(?:\[\s*\])?\s*>/i;
  const withoutKnownDtd = text.replace(doctype, '');
  if (/<!DOCTYPE/i.test(withoutKnownDtd)) throw new MusicXmlImportError('Unsupported DTD');
  const doc = new DOMParser().parseFromString(withoutKnownDtd, 'application/xml');
  if (doc.querySelector('parsererror')) throw new MusicXmlImportError('Invalid MusicXML');
  return doc;
}

// YuE2's native score (upstream skills/yue2-music/instrumental/references/abc-repair.md):
