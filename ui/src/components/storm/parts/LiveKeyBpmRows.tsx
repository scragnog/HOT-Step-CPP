import type { StormLiveCtx } from '../liveControlsContext';

export function LiveKeyBpmRows({ ctx }: { ctx: StormLiveCtx }) {
  const {
    sa,
    hideAceControls,
    sliderVals,
    setSliderVals,
    fireControl,
    keyMode,
    setKeyMode,
    manualKey,
    setManualKey,
    bpmMode,
    setBpmMode,
  } = ctx;
  return (
    <>
      {/* Key control row — ACE only */}
      {!hideAceControls && (
        <div className="flex items-center gap-2">
          <span className="text-[10px] text-zinc-500 w-14">🎹 Key</span>
          <button
            onClick={() => setKeyMode(keyMode === 'auto' ? 'manual' : 'auto')}
            className={`text-[8px] px-1.5 py-0.5 rounded font-medium transition-colors shrink-0 ${
              keyMode === 'auto'
                ? 'bg-violet-500/15 text-violet-700 dark:text-violet-300'
                : 'bg-zinc-100 dark:bg-zinc-800 text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-300'
            }`}
          >
            {keyMode === 'auto' ? 'AUTO' : 'MAN'}
          </button>
          {keyMode === 'auto' ? (
            <span
              className={`flex-1 text-[10px] tabular-nums px-1.5 py-0.5 rounded ${sa.detectedKey ? 'text-violet-600 dark:text-violet-400' : 'text-zinc-400 dark:text-zinc-600 italic'}`}
            >
              {sa.detectedKey || (sa.isPlaying ? 'detecting…' : '—')}
            </span>
          ) : (
            <input
              type="text"
              value={manualKey}
              onChange={(e) => setManualKey(e.target.value)}
              onBlur={() => {
                if (manualKey.trim()) sa.sendControl('key', manualKey.trim());
              }}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && manualKey.trim())
                  sa.sendControl('key', manualKey.trim());
              }}
              placeholder="e.g. Cm, F#, Bbm"
              className="flex-1 text-[10px] bg-zinc-50 dark:bg-zinc-800 border border-zinc-300 dark:border-zinc-700 rounded px-1.5 py-0.5 text-zinc-900 dark:text-zinc-200 placeholder:text-zinc-400 dark:placeholder:text-zinc-600 outline-none focus:border-violet-500/40 transition-colors"
            />
          )}
        </div>
      )}

      {/* BPM auto row — ACE only */}
      {!hideAceControls && (
        <div className="flex items-center gap-2">
          <span className="text-[10px] text-zinc-500 w-14">🥁 BPM</span>
          <button
            onClick={() => setBpmMode(bpmMode === 'auto' ? 'manual' : 'auto')}
            className={`text-[8px] px-1.5 py-0.5 rounded font-medium transition-colors shrink-0 ${
              bpmMode === 'auto'
                ? 'bg-pink-500/15 text-pink-700 dark:text-pink-300'
                : 'bg-zinc-100 dark:bg-zinc-800 text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-300'
            }`}
          >
            {bpmMode === 'auto' ? 'AUTO' : 'MAN'}
          </button>
          {bpmMode === 'auto' ? (
            <span
              className={`flex-1 text-[10px] tabular-nums px-1.5 py-0.5 rounded ${sa.detectedBpm > 0 ? 'text-orange-600 dark:text-orange-400' : 'text-zinc-400 dark:text-zinc-600 italic'}`}
            >
              {sa.detectedBpm > 0 ? `♩${sa.detectedBpm}` : sa.isPlaying ? 'detecting…' : '—'}
            </span>
          ) : (
            <>
              <input
                type="range"
                min={60}
                max={200}
                step={1}
                value={sliderVals['bpm']}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  setSliderVals((p) => ({ ...p, bpm: v }));
                  fireControl('bpm', v);
                  sa.setBpm(v);
                }}
                className="flex-1 accent-pink-500 h-1"
              />
              <span className="text-[10px] text-orange-600 dark:text-orange-400 w-8 text-right tabular-nums">
                {sliderVals['bpm']}
              </span>
            </>
          )}
        </div>
      )}
    </>
  );
}
