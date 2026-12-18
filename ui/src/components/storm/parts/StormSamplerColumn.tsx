import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { fmtBuf } from '../model/deckState';
import { StormYue2ExtControls } from './StormYue2ExtControls';
import { StormAceSamplerControls } from './StormAceSamplerControls';
import type { useStormPageState } from '../hooks/useStormPageState';

type State = ReturnType<typeof useStormPageState>;

export function StormSamplerColumn({ sp }: { sp: State }) {
  const {
    isYue2, isSa3, xfadeBeats, setXfadeBeats, sa, maxBuffer, setMaxBufferState, bufMode,
    setBufMode, bufSlots, setBufSlots,
  } = sp;
  return (
    <>
                  <div className="w-full xl:w-[300px] xl:min-w-[200px] xl:shrink xl:overflow-y-auto hide-scrollbar p-4 space-y-2.5 border-b xl:border-b-0 xl:border-r border-zinc-200 dark:border-zinc-800/60">
                    <span className="text-[10px] text-zinc-500 uppercase tracking-wider">
                      {isYue2 ? 'YuE2 NAR' : isSa3 ? 'Stable Audio 3' : 'Sampler'}
                    </span>
      <StormYue2ExtControls sp={sp} />
      <StormAceSamplerControls sp={sp} />
                    {/* XFade */}
                    <div className="flex items-center gap-2">
                      <ParamLabel
                        label="XFade"
                        className="text-[10px] text-zinc-500"
                        rootClassName="w-20 shrink-0"
                        info="Crossfade length between slots, in beats."
                        onReset={
                          xfadeBeats !== 4
                            ? () => {
                                setXfadeBeats(4);
                                sa.setXfadeBeats(4);
                              }
                            : undefined
                        }
                      />
                      <input
                        type="range"
                        min={0}
                        max={64}
                        step={1}
                        value={xfadeBeats}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          setXfadeBeats(v);
                          sa.setXfadeBeats(v);
                        }}
                        className="flex-1 accent-pink-500 h-1"
                      />
                      <span className="text-[11px] text-zinc-700 dark:text-zinc-300 w-9 text-right tabular-nums">
                        {xfadeBeats}b
                      </span>
                    </div>
                    {/* Max Buf */}
                    <div className="flex items-center gap-2">
                      <label className="text-[10px] text-zinc-500 w-20 shrink-0 flex items-center gap-1">
                        <ParamLabel
                          label="MaxBuf"
                          className="text-[10px] text-zinc-500"
                          info="How far ahead of playback the client is allowed to buffer, in minutes or in slot multiples (toggle with the clock/note icon). The engine pauses rendering once the buffer fills and resumes once playback catches up."
                        />
                        {sa.bufferPaused && (
                          <span className="w-1.5 h-1.5 rounded-full bg-amber-500 animate-pulse inline-block" />
                        )}
                        <span className="flex gap-0.5 ml-0.5">
                          <button
                            onClick={() => setBufMode('time')}
                            className={`text-[8px] px-0.5 rounded transition-colors ${bufMode === 'time' ? 'bg-pink-600 text-white' : 'text-zinc-400 dark:text-zinc-600'}`}
                          >
                            ⏱
                          </button>
                          <button
                            onClick={() => setBufMode('slots')}
                            className={`text-[8px] px-0.5 rounded transition-colors ${bufMode === 'slots' ? 'bg-pink-600 text-white' : 'text-zinc-400 dark:text-zinc-600'}`}
                          >
                            🎵
                          </button>
                        </span>
                      </label>
                      {bufMode === 'time' ? (
                        <>
                          <input
                            type="range"
                            min={60}
                            max={3600}
                            step={60}
                            value={maxBuffer}
                            onChange={(e) => {
                              const v = Number(e.target.value);
                              setMaxBufferState(v);
                              sa.setMaxBuffer(v);
                            }}
                            className="flex-1 accent-pink-500 h-1"
                          />
                          <span className="text-[11px] text-zinc-700 dark:text-zinc-300 w-9 text-right tabular-nums">
                            {fmtBuf(maxBuffer)}
                          </span>
                        </>
                      ) : (
                        <>
                          <input
                            type="range"
                            min={1}
                            max={8}
                            step={1}
                            value={bufSlots}
                            onChange={(e) => {
                              const v = Number(e.target.value);
                              setBufSlots(v);
                              const s = v * (sa.estimatedSlotDuration || 180);
                              setMaxBufferState(s);
                              sa.setMaxBuffer(s);
                            }}
                            className="flex-1 accent-pink-500 h-1"
                          />
                          <span className="text-[11px] text-zinc-700 dark:text-zinc-300 w-9 text-right tabular-nums">
                            {bufSlots}✕/{fmtBuf(bufSlots * (sa.estimatedSlotDuration || 180))}
                          </span>
                        </>
                      )}
                    </div>
                  </div>
    </>
  );
}
