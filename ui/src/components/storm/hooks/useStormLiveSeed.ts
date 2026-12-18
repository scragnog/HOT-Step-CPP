import React from 'react';
import { randomWildcardSeed } from '@/utils/wildcardUtils';
import type { StormStreamAudio } from '../liveControlsContext';

export function useStormLiveSeed(opts: {
  sa: StormStreamAudio;
  onStreamSeedChange: (v: number) => void;
}) {
  const { sa, onStreamSeedChange } = opts;
  const [seedEditRaw, setSeedEditRaw] = React.useState('');
  const [editingSeed, setEditingSeed] = React.useState(false);
  const [seedDrawerOpen, setSeedDrawerOpen] = React.useState(false);

  const commitSeedEdit = (raw: string) => {
    const parsed = parseInt(raw, 10);
    if (!isNaN(parsed) && parsed >= 0) {
      onStreamSeedChange(parsed);
      sa.sendControl('seed', parsed);
    }
    setEditingSeed(false);
  };

  const randomizeSeed = () => {
    const s = randomWildcardSeed();
    onStreamSeedChange(s);
    sa.sendControl('seed', s);
  };

  const handleSeedLoad = React.useCallback(
    (seed: number) => {
      onStreamSeedChange(seed);
      sa.sendControl('seed', seed);
      setSeedDrawerOpen(false);
    },
    [onStreamSeedChange, sa],
  );

  const handleSeedLoadRandom = React.useCallback(
    (seed: number) => {
      onStreamSeedChange(seed);
      sa.sendControl('seed', seed);
    },
    [onStreamSeedChange, sa],
  );

  return {
    seedEditRaw,
    setSeedEditRaw,
    editingSeed,
    setEditingSeed,
    seedDrawerOpen,
    setSeedDrawerOpen,
    commitSeedEdit,
    randomizeSeed,
    handleSeedLoad,
    handleSeedLoadRandom,
  };
}
