// The bridge: the skin-api hooks feed the plain-object services (the page's services are not hooks). Mounted once in
// the shell root. Each real service has one feed line here.

import { useEffect } from 'react';
import { useBackends, useQueue, useRecentSongs } from '../../../skin-api';
import { feedGenerate } from './services/generate.ts';
import { useAdaptersBridge } from './services/adapters.ts';
import { useListsBridge } from './services/lists.ts';
import { useLogsBridge } from './services/logs.ts';
import { useModelsBridge } from './services/models.ts';
import { useRecordingBridge } from './services/recording.ts';
import { useReferencesBridge } from './services/references.ts';
import { mountPlayer } from './player.ts';

export function Bridge(): null {
  const { items } = useQueue();
  const { songs, loading } = useRecentSongs('create');
  const { activeId } = useBackends();
  useEffect(() => { feedGenerate(items, songs, loading, activeId); }, [items, songs, loading, activeId]);
  useModelsBridge(); useListsBridge(); useAdaptersBridge(); useLogsBridge();
  useReferencesBridge(); useRecordingBridge();
  useEffect(() => mountPlayer(), []);
  return null;
}
