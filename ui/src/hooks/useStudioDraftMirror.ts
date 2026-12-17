// useStudioDraftMirror.ts - the React side of the studio draft mirror: debounce
// the autosave, list/load/save named drafts, and ask the shared confirm dialog
// before a load replaces unsaved edits.
//
// The mirror itself (revisioning, 409 recovery, pointer) is the pure service
// `services/studioDraftMirror.ts`, so it stays testable without React and the
// service layer keeps its "no React, no stores" rule.
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { StudioDraftBody } from '../../../server/src/contracts/studioDrafts';
import { studioDraftsApi } from '@/services/studioDraftsApi';
import { readJson, writeJson } from '@/utils/storage/storageJson';
import { errorMessage } from '@/utils/format/errorMessage';
import { confirmAction } from '@/stores/confirmStore';
import {
  createDraftMirror,
  draftNameKey,
  type DraftMirrorDeps,
  type DraftPointer,
  type StudioDraftControl,
} from '@/services/studioDraftMirror';

const messageOf = (err: unknown) => errorMessage(err);

const pointerKey = (studio: string) => `hs-studioDraft:${studio}`;

function localPointer(studio: StudioDraftBody['studio']): DraftMirrorDeps['pointer'] {
  return {
    read() {
      const value = readJson<DraftPointer | null>(pointerKey(studio), null);
      return value && typeof value.id === 'string' && Number.isInteger(value.revision)
        ? value
        : null;
    },
    write(value) {
      writeJson(pointerKey(studio), value);
    },
  };
}

/** Mirror `fields` into this editor's draft for `studio`. */
export function useStudioDraftMirror(
  studio: StudioDraftBody['studio'],
  token: string | null | undefined,
  fields: Record<string, unknown>,
  identity: Omit<StudioDraftBody, 'studio' | 'fields'> = {},
): StudioDraftControl {
  const [error, setError] = useState('');
  const mirror = useMemo(
    () =>
      createDraftMirror({ api: studioDraftsApi, pointer: localPointer(studio), onError: setError }),
    [studio],
  );
  useEffect(() => () => mirror.cancelLoad(), [mirror, token]);
  // The body is keyed by its own string: every caller builds `fields` and
  // `identity` fresh, so the string is what changes when a field does. Parsing
  // it back once gives the timer and the load comparison one stable object
  // instead of a parse at each use.
  const body = JSON.stringify({ studio, fields, ...identity });
  const bodyData = useMemo(() => JSON.parse(body) as StudioDraftBody, [body]);
  const timer = useRef<number | undefined>(undefined);
  useEffect(() => {
    if (!token) return;
    timer.current = window.setTimeout(() => {
      void mirror.save(bodyData);
    }, 1000);
    return () => window.clearTimeout(timer.current);
  }, [mirror, token, bodyData]);
  const list = useCallback(
    async () => (token ? (await studioDraftsApi.list(studio)).documents : []),
    [token, studio],
  );
  const load = useCallback(
    async (
      id: string,
      apply: (draft: StudioDraftBody) => void,
      refuse?: (draft: StudioDraftBody) => string,
    ) => {
      if (!token) return false;
      return mirror.load(id, {
        get: studioDraftsApi.get,
        current: () => bodyData,
        refuse,
        confirm: (message) =>
          confirmAction({
            title: 'Load the saved draft?',
            message,
            confirmLabel: 'Replace',
            danger: true,
          }),
        apply: (draft) => {
          window.clearTimeout(timer.current);
          apply(draft);
        },
      });
    },
    [token, mirror, bodyData],
  );
  const saveNamed = useCallback(
    async (name: string) => {
      if (!token || !name.trim()) return false;
      try {
        const current = bodyData;
        await studioDraftsApi.create({
          ...current,
          fields: { ...current.fields, [draftNameKey(studio)]: name.trim() },
        });
        setError('');
        return true;
      } catch (err) {
        setError(`Draft not saved: ${messageOf(err)}`);
        return false;
      }
    },
    [token, studio, bodyData],
  );
  return { error, list, load, saveNamed };
}
