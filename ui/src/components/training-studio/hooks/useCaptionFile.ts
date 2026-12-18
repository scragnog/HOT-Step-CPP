// useCaptionFile.ts — one sample caption file (MM3 or YuE2) as an editor seed.

import { useState } from 'react';
import { hashKey, useQuery, useQueryClient } from '@tanstack/react-query';
import type { trainingQueries } from '@/queries/training-data/queries';

/**
 * Query owns the read (and cancels it when the drawer moves to another sample
 * or worker), but the editor is seeded only by the first answer fetched on
 * each visit to a key: never a cached copy, and never a later refetch that
 * could write over the user's typing. Returning to a sample is a new visit,
 * so it seeds again from that visit's fresh answer.
 */
export function useCaptionFile(
  options: ReturnType<typeof trainingQueries.sampleMm3>,
  enabled: boolean,
) {
  const client = useQueryClient();
  const query = useQuery({ ...options, enabled, refetchOnReconnect: false });
  const [text, setText] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  // The last value the server confirmed. Read by the editor (to show the
  // "no caption yet" hint and to revert on Escape), so it is state, not a ref.
  const [savedText, setSavedText] = useState('');
  const hash = hashKey(options.queryKey);
  // Which visit the editor was last seeded for. A visit is identified by the
  // key hash, and returning to a key is a new visit that seeds again.
  const [seededHash, setSeededHash] = useState<string | null>(null);
  // A new visit clears the editor and the seed marker. Render-time, keyed on
  // the hash, so the reset and the seeding below land in the same pass.
  const [visitHash, setVisitHash] = useState(hash);
  if (visitHash !== hash) {
    setVisitHash(hash);
    setSeededHash(null);
    setText(null);
    setError(null);
  }
  // Seed from this visit's own answer, once. The marker is the hash, not a
  // ref, so the guard is part of the render that consumes it.
  if (seededHash !== hash && query.isFetchedAfterMount && !query.isFetching) {
    setSeededHash(hash);
    if (query.data) {
      setSavedText(query.data.text);
      setText(query.data.text);
    } else {
      setText('');
      setSavedText('');
      setError(query.error?.message ?? null);
    }
  }
  /** A confirmed write: the cache takes the server's answer. */
  const saved = (value: string) => {
    setSavedText(value);
    client.setQueryData(options.queryKey, { text: value });
  };
  return { text, setText, error, setError, savedText, saved };
}
