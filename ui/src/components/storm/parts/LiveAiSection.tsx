import { Loader2 } from 'lucide-react';
import { HintButton } from '@/components/shared/controls/HintButton';
import type { StormLiveCtx } from '../liveControlsContext';

export function LiveAiSection({ ctx }: { ctx: StormLiveCtx }) {
  const {
    t,
    aiContinueEnabled,
    setAiContinueEnabled,
    aiStatus,
    aiContinueInterval,
    setAiContinueInterval,
    aiContinueDir,
    setAiContinueDir,
    aiContinuePending,
    aiWarnDisabled,
    setAiWarnDisabled,
    aiFailuresRef,
    setPresetModalOpen,
    isCustomTemplate,
    recentPresets,
    handlePresetFire,
  } = ctx;
  return (
    <div className="space-y-1">
      <div className="flex items-center gap-1.5">
        <button
          onClick={() => {
            setAiContinueEnabled(!aiContinueEnabled);
            setAiWarnDisabled(false);
            aiFailuresRef.current = 0;
          }}
          data-tooltip={
            aiWarnDisabled
              ? '3 failures — click to re-enable'
              : aiContinueEnabled
                ? 'Disable AI continuation'
                : 'Enable AI lyric continuation'
          }
          className={`flex items-center gap-1 text-[9px] px-1.5 py-0.5 rounded font-medium transition-colors ${
            aiWarnDisabled
              ? 'bg-amber-500/15 text-amber-700 dark:text-amber-400 border border-amber-500/40'
              : aiContinueEnabled
                ? 'bg-violet-600 text-white'
                : 'text-zinc-500 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-zinc-200 hover:bg-zinc-200 dark:hover:bg-zinc-800'
          }`}
        >
          {aiContinuePending ? (
            <Loader2 size={9} className="animate-spin" />
          ) : aiWarnDisabled ? (
            '⚠'
          ) : (
            '🤖'
          )}{' '}
          AI ↻
        </button>
        {aiContinueEnabled && (
          <>
            <span className="text-[9px] text-zinc-500 dark:text-zinc-400">every</span>
            {([1, 2, 4] as const).map((n) => (
              <button
                key={n}
                onClick={() => setAiContinueInterval(n)}
                className={`text-[9px] w-5 h-4 rounded font-medium transition-colors ${
                  aiContinueInterval === n
                    ? 'bg-violet-500 text-white'
                    : 'text-zinc-500 dark:text-zinc-400 hover:bg-zinc-200 dark:hover:bg-zinc-800 hover:text-zinc-900 dark:hover:text-zinc-200'
                }`}
              >
                {n}
              </button>
            ))}
            <span className="text-[9px] text-zinc-500 dark:text-zinc-400">slots</span>
          </>
        )}
        <HintButton
          onClick={() => setPresetModalOpen(true)}
          label={t('storm.live.aiPresets', 'AI presets & template')}
          info={t(
            'storm.live.aiPresetsInfo',
            'Manage the built-in and saved continuation presets, and edit the prompt template sent to the LLM.',
          )}
          ariaLabel={t('storm.live.aiPresets', 'AI presets & template')}
          rootClassName="ml-auto"
          className={`text-[9px] px-1.5 py-0.5 rounded transition-colors flex items-center gap-0.5 ${isCustomTemplate ? 'text-violet-600 dark:text-violet-400 hover:text-violet-500 hover:bg-zinc-200 dark:hover:bg-zinc-800' : 'text-zinc-500 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-zinc-200 hover:bg-zinc-200 dark:hover:bg-zinc-800'}`}
        >
          ⚙
          {isCustomTemplate && (
            <span className="text-[7px] text-violet-400 font-bold">CUSTOM</span>
          )}
        </HintButton>
      </div>
      {aiContinueEnabled && (
        <input
          type="text"
          value={aiContinueDir}
          onChange={(e) => setAiContinueDir(e.target.value)}
          placeholder="direction hint: darker, bridge, outro…"
          className="w-full px-2 py-0.5 rounded bg-zinc-50 dark:bg-zinc-900 border border-zinc-300 dark:border-zinc-800 text-[9px] text-zinc-700 dark:text-zinc-400 placeholder:text-zinc-400 dark:placeholder:text-zinc-700 outline-none focus:border-violet-500/50 transition-colors"
        />
      )}
      {recentPresets.length > 0 && (
        <div className="flex flex-wrap gap-1">
          {recentPresets.map((p) => (
            <button
              key={p.id}
              onClick={() =>
                handlePresetFire(
                  p,
                  p.id.startsWith('bl-') || p.id.includes('lyric') ? 'lyric' : 'style',
                )
              }
              className="text-[8px] px-1.5 py-0.5 rounded bg-zinc-100 dark:bg-zinc-800 text-violet-600 dark:text-violet-400 hover:bg-violet-600 hover:text-white transition-colors font-medium"
            >
              {p.label}
            </button>
          ))}
          <button
            onClick={() => setPresetModalOpen(true)}
            className="text-[8px] px-1.5 py-0.5 rounded bg-zinc-100 dark:bg-zinc-800 text-zinc-500 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-zinc-200 transition-colors"
          >
            more…
          </button>
        </div>
      )}
      {recentPresets.length === 0 && (
        <button
          onClick={() => setPresetModalOpen(true)}
          className="text-[8px] text-zinc-500 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-zinc-200 transition-colors"
        >
          ⚙ presets & template
        </button>
      )}
      {/* AI status feedback */}
      {aiStatus.type !== 'idle' && (
        <div
          className={`text-[9px] px-2 py-0.5 rounded leading-tight ${
            aiStatus.type === 'ok'
              ? 'text-green-700 dark:text-green-400 bg-green-500/10'
              : aiStatus.type === 'err'
                ? 'text-red-700 dark:text-red-400 bg-red-500/10'
                : aiStatus.type === 'warn'
                  ? 'text-amber-700 dark:text-amber-400 bg-amber-500/10'
                  : aiStatus.type === 'pending'
                    ? 'text-violet-700 dark:text-violet-400 bg-violet-500/10 animate-pulse'
                    : 'text-zinc-500'
          }`}
        >
          {aiStatus.msg}
        </div>
      )}
    </div>
  );
}
