import { KEY_TO_CAMELOT } from '../model/camelot';
import { BOX_CLR, BOX_CLS, BOX_LBL, boxState } from '../model/deckState';
import { formatDecimal } from '@/utils/format/format';
import type { useStormPageState } from '../hooks/useStormPageState';

type State = ReturnType<typeof useStormPageState>;

export function StormTimelineStrip({ sp }: { sp: State }) {
  const { sa, selectedSlot, setSelectedSlot, slotMeta } = sp;
  const received = sa.currentSlot || 0;
  const playing = sa.playingSlot || 0;
  const slotCount = Math.max(received + 3, 7);
  const allSlots = Array.from({ length: slotCount }, (_, i) => i);
  return (
    <>
                {/* ── Timeline strip ──────────────────────────────────── */}
                <div className="shrink-0 border-b border-zinc-200 dark:border-zinc-800/60 bg-zinc-50 dark:bg-zinc-950/80">
                  <div className="flex gap-1.5 px-4 py-2">
                    {allSlots.map((slot) => {
                      const s = boxState(slot, playing, received);
                      const isSelected = selectedSlot === slot;
                      return (
                        <button
                          key={slot}
                          onClick={() => setSelectedSlot(isSelected ? null : slot)}
                          className={`flex-1 rounded-md px-1 py-1.5 border transition-all text-center focus:outline-none ${BOX_CLS[s]} ${isSelected ? 'ring-2 ring-pink-500/50 dark:ring-white/30 scale-[1.04]' : 'hover:brightness-110 dark:hover:brightness-125'}`}
                        >
                          <div className="text-[9px] text-zinc-500 tabular-nums">{slot}</div>
                          <div className={`text-[8px] leading-tight font-medium ${BOX_CLR[s]}`}>
                            {BOX_LBL[s]}
                          </div>
                          {s === 'rendering' && (
                            <div className="flex justify-center mt-0.5">
                              <span className="w-1 h-1 rounded-full bg-amber-500 animate-pulse" />
                            </div>
                          )}
                        </button>
                      );
                    })}
                  </div>
                  {/* Slot metadata panel — expands on click */}
                  {selectedSlot !== null &&
                    (() => {
                      const meta = slotMeta.get(selectedSlot);
                      const slotState = boxState(selectedSlot, playing, received);
                      return (
                        <div className="flex flex-wrap items-start gap-x-4 gap-y-1 px-4 py-2 border-t border-zinc-200 dark:border-zinc-800/60 bg-white dark:bg-zinc-900/60 text-[11px]">
                          <span className="text-zinc-500 shrink-0 font-medium">
                            Slot {selectedSlot}
                          </span>
                          <span className={`font-medium shrink-0 ${BOX_CLR[slotState]}`}>
                            {BOX_LBL[slotState] || 'waiting'}
                          </span>
                          {meta ? (
                            <>
                              {meta.detectedBpm && (
                                <span className="text-orange-600 dark:text-orange-400 tabular-nums">
                                  ♩ {Math.round(meta.detectedBpm)} BPM
                                </span>
                              )}
                              {meta.detectedKey && (
                                <span className="text-cyan-700 dark:text-cyan-400">
                                  {meta.detectedKey} · {KEY_TO_CAMELOT[meta.detectedKey] || '—'}
                                </span>
                              )}
                              {meta.seed !== undefined && (
                                <span className="text-zinc-500 tabular-nums font-mono text-[10px]">
                                  🎲 {meta.seed}
                                </span>
                              )}
                              {meta.guidance !== undefined && (
                                <span className="text-blue-600 dark:text-blue-400">
                                  cfg {formatDecimal(meta.guidance, 1)}
                                </span>
                              )}
                              {meta.steps !== undefined && (
                                <span className="text-yellow-600 dark:text-yellow-400">steps {meta.steps}</span>
                              )}
                              {meta.duration !== undefined && (
                                <span className="text-green-600 dark:text-green-400">{Math.round(meta.duration)}s</span>
                              )}
                              {meta.solver && (
                                <span
                                  className="text-cyan-400 truncate max-w-[140px]"
                                  data-tooltip={meta.solver}
                                >
                                  ⚙ {meta.solver}
                                </span>
                              )}
                              {meta.scheduler && (
                                <span
                                  className="text-teal-700 dark:text-teal-400 truncate max-w-[140px]"
                                  data-tooltip={meta.scheduler}
                                >
                                  📅 {meta.scheduler}
                                </span>
                              )}
                              {meta.guidanceMode && (
                                <span
                                  className="text-indigo-600 dark:text-indigo-400 truncate max-w-[140px]"
                                  data-tooltip={meta.guidanceMode}
                                >
                                  🎯 {meta.guidanceMode}
                                </span>
                              )}
                              {meta.style && (
                                <span
                                  className="text-pink-600 dark:text-pink-400 truncate max-w-[200px]"
                                  data-tooltip={meta.style}
                                >
                                  🎨 {meta.style.slice(0, 60)}
                                  {meta.style.length > 60 ? '…' : ''}
                                </span>
                              )}
                              {meta.lyrics && (
                                <span
                                  className="text-violet-600 dark:text-violet-400 truncate max-w-[200px]"
                                  data-tooltip={meta.lyrics}
                                >
                                  🎤 {meta.lyrics.split('\n')[0].slice(0, 50)}
                                </span>
                              )}
                            </>
                          ) : (
                            <span className="text-zinc-500 dark:text-zinc-400 text-[10px]">
                              no metadata yet — plays first
                            </span>
                          )}
                          <button
                            onClick={() => setSelectedSlot(null)}
                            className="text-zinc-500 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-zinc-200 ml-auto shrink-0"
                          >
                            ✕
                          </button>
                        </div>
                      );
                    })()}
                </div>
    </>
  );
}
