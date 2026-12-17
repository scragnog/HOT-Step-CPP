import { formatPercent } from '@/utils/format/format';
import { DeckPanel } from '../deck/DeckPanel';
import type { useStormPageState } from '../hooks/useStormPageState';

type State = ReturnType<typeof useStormPageState>;

export function StormDjModePanel({ sp }: { sp: State }) {
  const {
    mode, camelotA, camelotB, djCompat, xfader, setXfader, gainA, gainB, deckARef, deckBRef, bpm,
    setDeckAKey, setDeckBKey,
  } = sp;
  return (
    <>
        {/* ── DJ Mode ── */}
        {mode === 'dj' && (
          <div className="flex-1 flex overflow-y-auto xl:overflow-hidden p-4">
            <div className="flex flex-col xl:flex-row gap-4 w-full xl:h-full">
              {/* Deck A */}
              <DeckPanel
                id="deck-a"
                label="Deck A"
                otherCamelot={camelotB}
                crossfadeGain={gainA}
                onRegister={(sa) => {
                  deckARef.current = sa;
                  setDeckAKey(sa.detectedKey);
                }}
              />

              {/* Crossfader center column */}
              <div className="flex flex-col items-center justify-start pt-4 gap-4 w-full xl:w-48 shrink-0">
                {/* Camelot compatibility */}
                {camelotA && camelotB && (
                  <div
                    className={`text-center px-3 py-2 rounded-lg border text-xs font-medium ${
                      djCompat === 'compat'
                        ? 'border-green-500/40 bg-green-500/10 text-green-700 dark:text-green-400'
                        : djCompat === 'adjacent'
                          ? 'border-yellow-500/40 bg-yellow-500/10 text-yellow-700 dark:text-yellow-400'
                          : 'border-red-500/40 bg-red-500/10 text-red-700 dark:text-red-400'
                    }`}
                  >
                    {camelotA} ↔ {camelotB}
                    <div className="text-[9px] mt-0.5">
                      {djCompat === 'compat'
                        ? '✓ Compatible'
                        : djCompat === 'adjacent'
                          ? '~ Adjacent'
                          : '✗ Clash'}
                    </div>
                  </div>
                )}

                {/* Crossfader */}
                <div className="flex flex-col items-center gap-2 w-full">
                  <div className="flex justify-between w-full text-[9px] text-zinc-500 px-1">
                    <span>A</span>
                    <span>B</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.01}
                    value={xfader}
                    onChange={(e) => setXfader(Number(e.target.value))}
                    className="w-full accent-pink-500"
                  />
                  <div className="text-[9px] text-zinc-500 tabular-nums">
                    {formatPercent(gainA)} A / {formatPercent(gainB)} B
                  </div>
                </div>

                {/* Center cut buttons */}
                <div className="flex gap-1">
                  <button
                    onClick={() => setXfader(0)}
                    className="text-[9px] px-2 py-1 rounded bg-zinc-100 dark:bg-zinc-800 text-zinc-600 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-white hover:bg-zinc-200 dark:hover:bg-zinc-700 transition-colors"
                  >
                    A
                  </button>
                  <button
                    onClick={() => setXfader(0.5)}
                    className="text-[9px] px-2 py-1 rounded bg-zinc-100 dark:bg-zinc-800 text-zinc-600 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-white hover:bg-zinc-200 dark:hover:bg-zinc-700 transition-colors"
                  >
                    ⊙
                  </button>
                  <button
                    onClick={() => setXfader(1)}
                    className="text-[9px] px-2 py-1 rounded bg-zinc-100 dark:bg-zinc-800 text-zinc-600 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-white hover:bg-zinc-200 dark:hover:bg-zinc-700 transition-colors"
                  >
                    B
                  </button>
                </div>
                <div className="space-y-1.5">
                  <div className="text-[8px] text-zinc-500 dark:text-zinc-400 text-center uppercase tracking-wider">
                    Sync
                  </div>
                  <button
                    onClick={() => {
                      // Quantized start: start deck B on next beat boundary of deck A
                      const saA = deckARef.current;
                      const saB = deckBRef.current;
                      if (!saA || !saB || !saA.isPlaying) return;
                      const nextBeat = saA.getNextBeatTime(
                        saA.detectedBpm > 0 ? saA.detectedBpm : bpm,
                      );
                      // shiftNextSlot on B to align with A's next beat
                      saB.shiftNextSlot((nextBeat - Date.now() / 1000) * 1000);
                    }}
                    className="w-full text-[9px] py-0.5 rounded bg-zinc-100 dark:bg-zinc-800 text-zinc-600 dark:text-zinc-400 hover:bg-violet-500/15 hover:text-violet-700 dark:hover:text-violet-300 border border-zinc-300 dark:border-zinc-700 transition-colors"
                  >
                    ⊙ Quantize A→B
                  </button>
                </div>
                <div className="text-[9px] text-zinc-500 dark:text-zinc-400 text-center">Nudge</div>
                {/* Nudge — deck A */}
                <div className="space-y-1.5">
                  <div className="text-[8px] text-zinc-500 dark:text-zinc-400 text-center uppercase tracking-wider">
                    Nudge A
                  </div>
                  <div className="flex gap-1 justify-center">
                    <button
                      onClick={() => deckARef.current?.shiftNextSlot(-200)}
                      className="text-[9px] px-2 py-0.5 rounded bg-zinc-100 dark:bg-zinc-800 text-zinc-600 dark:text-zinc-400 hover:bg-zinc-200 dark:hover:bg-zinc-700 transition-colors"
                    >
                      ◂◂
                    </button>
                    <button
                      onClick={() => deckARef.current?.shiftNextSlot(-50)}
                      className="text-[9px] px-2 py-0.5 rounded bg-zinc-100 dark:bg-zinc-800 text-zinc-600 dark:text-zinc-400 hover:bg-zinc-200 dark:hover:bg-zinc-700 transition-colors"
                    >
                      ◂
                    </button>
                    <button
                      onClick={() => deckARef.current?.shiftNextSlot(50)}
                      className="text-[9px] px-2 py-0.5 rounded bg-zinc-100 dark:bg-zinc-800 text-zinc-600 dark:text-zinc-400 hover:bg-zinc-200 dark:hover:bg-zinc-700 transition-colors"
                    >
                      ▸
                    </button>
                    <button
                      onClick={() => deckARef.current?.shiftNextSlot(200)}
                      className="text-[9px] px-2 py-0.5 rounded bg-zinc-100 dark:bg-zinc-800 text-zinc-600 dark:text-zinc-400 hover:bg-zinc-200 dark:hover:bg-zinc-700 transition-colors"
                    >
                      ▸▸
                    </button>
                  </div>
                </div>
                {/* Nudge — deck B */}
                <div className="space-y-1.5">
                  <div className="text-[8px] text-zinc-500 dark:text-zinc-400 text-center uppercase tracking-wider">
                    Nudge B
                  </div>
                  <div className="flex gap-1 justify-center">
                    <button
                      onClick={() => deckBRef.current?.shiftNextSlot(-200)}
                      className="text-[9px] px-2 py-0.5 rounded bg-zinc-100 dark:bg-zinc-800 text-zinc-600 dark:text-zinc-400 hover:bg-zinc-200 dark:hover:bg-zinc-700 transition-colors"
                    >
                      ◂◂
                    </button>
                    <button
                      onClick={() => deckBRef.current?.shiftNextSlot(-50)}
                      className="text-[9px] px-2 py-0.5 rounded bg-zinc-100 dark:bg-zinc-800 text-zinc-600 dark:text-zinc-400 hover:bg-zinc-200 dark:hover:bg-zinc-700 transition-colors"
                    >
                      ◂
                    </button>
                    <button
                      onClick={() => deckBRef.current?.shiftNextSlot(50)}
                      className="text-[9px] px-2 py-0.5 rounded bg-zinc-100 dark:bg-zinc-800 text-zinc-600 dark:text-zinc-400 hover:bg-zinc-200 dark:hover:bg-zinc-700 transition-colors"
                    >
                      ▸
                    </button>
                    <button
                      onClick={() => deckBRef.current?.shiftNextSlot(200)}
                      className="text-[9px] px-2 py-0.5 rounded bg-zinc-100 dark:bg-zinc-800 text-zinc-600 dark:text-zinc-400 hover:bg-zinc-200 dark:hover:bg-zinc-700 transition-colors"
                    >
                      ▸▸
                    </button>
                  </div>
                </div>
              </div>

              {/* Deck B */}
              <DeckPanel
                id="deck-b"
                label="Deck B"
                otherCamelot={camelotA}
                crossfadeGain={gainB}
                onRegister={(sa) => {
                  deckBRef.current = sa;
                  setDeckBKey(sa.detectedKey);
                }}
              />
            </div>
          </div>
        )}
    </>
  );
}
