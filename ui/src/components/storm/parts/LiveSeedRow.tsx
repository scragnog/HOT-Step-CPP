import { HintButton } from '@/components/shared/controls/HintButton';
import type { StormLiveCtx } from '../liveControlsContext';

export function LiveSeedRow({ ctx }: { ctx: StormLiveCtx }) {
  const {
    t,
    sa,
    playing,
    streamSeed,
    streamSeedLock,
    onStreamSeedLockChange,
    editingSeed,
    setEditingSeed,
    seedEditRaw,
    setSeedEditRaw,
    commitSeedEdit,
    randomizeSeed,
    seedDrawerOpen,
    setSeedDrawerOpen,
  } = ctx;
  return (
    <>
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
        <span className="text-[10px] text-zinc-500 shrink-0">🎲 Seed</span>
        {editingSeed ? (
          <input
            type="number"
            min={0}
            max={2147483647}
            value={seedEditRaw}
            onChange={(e) => setSeedEditRaw(e.target.value)}
            onBlur={() => commitSeedEdit(seedEditRaw)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') commitSeedEdit(seedEditRaw);
              if (e.key === 'Escape') setEditingSeed(false);
            }}
            autoFocus
            className="w-28 min-w-0 text-[10px] bg-white dark:bg-zinc-700 border border-pink-500/60 rounded px-1.5 py-0.5 text-zinc-900 dark:text-zinc-200 outline-none tabular-nums"
          />
        ) : (
          <span
            data-tooltip="Click to set seed"
            onClick={() => {
              setEditingSeed(true);
              setSeedEditRaw(String(streamSeed));
            }}
            className="min-w-0 max-w-full truncate text-[10px] tabular-nums cursor-text rounded px-1.5 py-0.5 transition-colors select-none"
          >
            <span className="text-zinc-600 dark:text-zinc-400">{streamSeed}</span>
            {sa.isPlaying && playing > 0 && (
              <span className="text-zinc-600 ml-1">
                → <span className="text-green-600 dark:text-green-400/80">{streamSeed + playing}</span>
              </span>
            )}
          </span>
        )}
        <div className="flex items-center gap-1 shrink-0">
        <HintButton
          onClick={randomizeSeed}
          label={t('storm.live.randomizeSeed', 'Randomize seed')}
          info={t('storm.live.randomizeSeedInfo', 'Picks a new random seed for the next slot.')}
          ariaLabel={t('storm.live.randomizeSeed', 'Randomize seed')}
          className="text-[11px] px-1.5 py-0.5 rounded hover:bg-zinc-200 dark:hover:bg-zinc-700 text-zinc-500 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-white transition-colors"
        >
          🎲
        </HintButton>
        <HintButton
          onClick={() => setSeedDrawerOpen((v) => !v)}
          label={t('storm.live.seedManager', 'Seed manager')}
          info={t(
            'storm.live.seedManagerInfo',
            'Save the current stream seed or load a saved one.',
          )}
          ariaLabel={t('storm.live.seedManager', 'Seed manager')}
          className={`text-[11px] px-1.5 py-0.5 rounded transition-colors ${seedDrawerOpen ? 'bg-pink-500/15 text-pink-700 dark:text-pink-300' : 'text-zinc-500 dark:text-zinc-400 hover:bg-zinc-200 dark:hover:bg-zinc-700 hover:text-zinc-900 dark:hover:text-zinc-200'}`}
        >
          💾
        </HintButton>
        <button
          onClick={() => {
            const v = !streamSeedLock;
            onStreamSeedLockChange(v);
            sa.sendControl('seed_lock', v);
          }}
          data-tooltip={streamSeedLock ? 'Seed locked' : 'Seed unlocked'}
          className={`text-[11px] px-1.5 py-0.5 rounded transition-colors ${streamSeedLock ? 'bg-pink-500/15 text-pink-700 dark:text-pink-300' : 'text-zinc-500 dark:text-zinc-400 hover:bg-zinc-200 dark:hover:bg-zinc-700 hover:text-zinc-900 dark:hover:text-zinc-200'}`}
        >
          {streamSeedLock ? '🔒' : '🔓'}
        </button>
        </div>
      </div>
    </>
  );
}
