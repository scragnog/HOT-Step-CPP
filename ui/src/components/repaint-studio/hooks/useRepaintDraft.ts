// useRepaintDraft.ts — what the repaint studio remembers between visits.
//
// Two copies of the same ten fields: one in this browser's storage, so a reload
// comes back to the track and region you left, and one in the revisioned server
// draft, so another machine can be handed the setup. `RepaintStudio.tsx` had
// ten persist effects and ten `Object.hasOwn` branches inline, which is most of
// what made the component hard to read around the actual generation flow.
//
// `restore()` lives here too, because seeding state from the same prefix is the
// other half of the same agreement.

import { useEffect, useRef } from 'react';

import { useAuth } from '@/context/AuthContext';
import { useStudioDraftMirror } from '@/hooks/useStudioDraftMirror';
import { readJson, writeJson } from '@/utils/storage/storageJson';
import type { Song } from '@/types';

const PREFIX = 'hs-repaint-';

/** The fields this studio persists, in the order the draft picker shows them. */
export interface RepaintDraftFields {
  sourceSong: Song | null;
  sourceAssetId: string;
  sourceAudioUrl: string;
  sourceName: string;
  regionStart: number;
  regionEnd: number;
  lyrics: string;
  repaintMode: string;
  crossfadeFrames: number;
  styleCaption: string;
}

export type RepaintDraftSetters = {
  [K in keyof RepaintDraftFields]: (value: RepaintDraftFields[K]) => void;
};

/** Storage key → field name. One table, so a field cannot be persisted and then
 *  forgotten by the draft loader. */
const KEYS = {
  sourceSong: 'hs-repaint-sourceSong',
  sourceAssetId: 'hs-repaint-sourceAssetId',
  sourceAudioUrl: 'hs-repaint-sourceAudioUrl',
  sourceName: 'hs-repaint-sourceName',
  regionStart: 'hs-repaint-regionStart',
  regionEnd: 'hs-repaint-regionEnd',
  lyrics: 'hs-repaint-lyrics',
  repaintMode: 'hs-repaint-repaintMode',
  crossfadeFrames: 'hs-repaint-crossfadeFrames',
  styleCaption: 'hs-repaint-styleCaption',
} as const satisfies Record<keyof RepaintDraftFields, string>;

const FIELDS = Object.keys(KEYS) as (keyof RepaintDraftFields)[];

function persist(field: keyof RepaintDraftFields, value: unknown) {
  try {
    writeJson(PREFIX + field, value);
  } catch {
    /* best-effort cleanup; nothing to report */
  }
}

export function restore<T>(field: keyof RepaintDraftFields, fallback: T): T {
  return readJson(PREFIX + field, fallback);
}

export function useRepaintDraft(fields: RepaintDraftFields, setters: RepaintDraftSetters) {
  const { token } = useAuth();

  // One effect over the whole record, and it writes only what moved: the diff is
  // against the values this hook last persisted, so a keystroke in one field
  // still costs exactly one storage write. Ten per-field effects said the same
  // thing with ten subscriptions.
  const persisted = useRef<Partial<Record<keyof RepaintDraftFields, unknown>>>({});
  useEffect(() => {
    for (const field of FIELDS) {
      if (persisted.current[field] === fields[field]) continue;
      persist(field, fields[field]);
      persisted.current[field] = fields[field];
    }
  });

  const draft = useStudioDraftMirror(
    'repaint',
    token,
    {
      'hs-repaint-sourceSong': fields.sourceSong,
      'hs-repaint-sourceAssetId': fields.sourceAssetId,
      'hs-repaint-sourceAudioUrl': fields.sourceAudioUrl,
      'hs-repaint-sourceName': fields.sourceName,
      'hs-repaint-regionStart': fields.regionStart,
      'hs-repaint-regionEnd': fields.regionEnd,
      'hs-repaint-lyrics': fields.lyrics,
      'hs-repaint-repaintMode': fields.repaintMode,
      'hs-repaint-crossfadeFrames': fields.crossfadeFrames,
      'hs-repaint-styleCaption': fields.styleCaption,
    },
    fields.sourceAssetId ? { sourceAssetId: fields.sourceAssetId } : {},
  );

  // Loading a draft sets the same state the controls edit; nothing is generated.
  // A draft only carries the fields it changed, so anything absent keeps the
  // value already on screen.
  const applyDraft = (body: { fields: Record<string, unknown> }) => {
    for (const [field, key] of Object.entries(KEYS) as [keyof RepaintDraftFields, string][]) {
      if (!Object.hasOwn(body.fields, key)) continue;
      (setters[field] as (value: unknown) => void)(body.fields[key]);
    }
  };

  return { draft, applyDraft };
}
