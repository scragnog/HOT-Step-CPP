import { useEffect } from 'react';
import { useReferenceTracks } from '../../../../skin-api';
import { defineService } from '../../app/register/services.ts';
import type { ReferencesService } from '../../app/services/references.ts';

const subscribers = new Set<() => void>();
let names: readonly string[] = [];
let upload: ReturnType<typeof useReferenceTracks>['upload'] | undefined;

const references: ReferencesService = {
  list: () => names,
  // Selecting an existing reference does not change the server catalogue.
  remember() {},
  subscribe(listener) {
    subscribers.add(listener);
    return () => subscribers.delete(listener);
  },
  async upload(file) {
    if (!upload) throw new Error('Reference uploads are unavailable.');
    return (await upload(file)).name;
  },
};

export function registerReferences(): void {
  defineService('references', references);
}

export function useReferencesBridge(): void {
  const { references: tracks, upload: uploadTrack } = useReferenceTracks();
  useEffect(() => {
    upload = uploadTrack;
    return () => { upload = undefined; };
  }, [uploadTrack]);

  useEffect(() => {
    const next = tracks.map(track => track.name);
    if (next.length === names.length && next.every((name, index) => name === names[index])) return;
    names = next;
    subscribers.forEach(listener => listener());
  }, [tracks]);
}
