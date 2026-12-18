import { SettingsRow } from './SettingsRow';
import { useBuildState } from './hooks/useBuildState';
import { BuildTopBar } from './parts/BuildTopBar';
import { BuildSourceBar } from './parts/BuildSourceBar';
import { BuildSongBar } from './parts/BuildSongBar';
import { BuildLyricsColumn } from './parts/BuildLyricsColumn';
import { BuildTakesColumn } from './parts/BuildTakesColumn';
import type { PageProps } from './buildPageTypes';

/** Build by section: a song timeline, the next sections' lyrics, and their
 *  takes to compare, keep or delete. */
export const Yue2BuildPage: React.FC<PageProps> = (p) => {
  const b = useBuildState(p);

  return (
    <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
      {b.player.element}
      {/* Top bar: what is being built and how. */}
      <BuildTopBar p={p} b={b} />

      <SettingsRow
        value={p.settings}
        onApply={p.onSettings}
        build={!!b.s}
        kept={!!b.s?.kept.length}
        disabled={!b.editable}
        keyLabel={p.keyLabel}
        sourceBpm={p.sourceBpm}
        cover={p.coverSettings !== false}
      />

      {/* Source bar: the score as it is. Song bar: what the output will be, kept occurrences first. */}
      <div className="border-b border-zinc-200 dark:border-white/10 px-4 py-3 space-y-2">
        <BuildSourceBar p={p} b={b} />
        <BuildSongBar p={p} b={b} />
      </div>

      {/* The next sections: their lyrics, and their takes. */}
      <div className="flex-1 min-h-0 grid grid-cols-[minmax(240px,1fr)_minmax(320px,1.4fr)] overflow-hidden">
        <BuildLyricsColumn p={p} b={b} />
        <BuildTakesColumn p={p} b={b} />
      </div>
    </div>
  );
};
