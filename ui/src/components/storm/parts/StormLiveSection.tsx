import { StormLiveControls } from '../StormLiveControls';
import type { StormMode } from '../model/stormPage';
import type { useStormPageState } from '../hooks/useStormPageState';

type State = ReturnType<typeof useStormPageState>;

export function StormLiveSection({ sp, mode }: { sp: State; mode: StormMode }) {
  const {
    sa, lyrics, caption, streamPrompt, setStreamPrompt, streamLyricsNS, setStreamLyricsNS,
    persistStyle, setPersistStyle, persistLyrics, setPersistLyrics, streamSeed, setStreamSeed,
    streamSeedLock, setStreamSeedLock, gp, bpm, duration, lyricsMode, setLiveParams, handleStop,
    liveInferMethod, pluginRegistry, liveScheduler, liveGuidanceMode, isYue2, isSa3, setSlotMeta,
  } = sp;
  return (
    <>
                  {/* Right — Live Controls */}
                  <div className="min-w-0 xl:flex-1 xl:min-w-[220px] xl:overflow-y-auto hide-scrollbar p-4">
                    <StormLiveControls
                      sa={sa}
                      lyrics={lyrics}
                      caption={caption}
                      streamPrompt={streamPrompt}
                      onStreamPromptChange={setStreamPrompt}
                      streamLyrics={streamLyricsNS}
                      onStreamLyricsChange={setStreamLyricsNS}
                      persistStyle={persistStyle}
                      onPersistStyleChange={setPersistStyle}
                      persistLyrics={persistLyrics}
                      onPersistLyricsChange={setPersistLyrics}
                      streamSeed={streamSeed}
                      onStreamSeedChange={setStreamSeed}
                      streamSeedLock={streamSeedLock}
                      onStreamSeedLockChange={setStreamSeedLock}
                      onStreamSend={() => {}}
                      gpGuidanceScale={gp.guidanceScale ?? 7}
                      gpInferenceSteps={gp.inferenceSteps ?? 8}
                      gpBpm={bpm}
                      gpDuration={duration}
                      showMiniPlayer={mode === 'continuous'}
                      alwaysShowControls={true}
                      lyricsMode={lyricsMode}
                      onParamsChange={setLiveParams}
                      onStop={handleStop}
                      activeSolver={
                        liveInferMethod
                          ? (pluginRegistry.solvers.find((p) => p.name === liveInferMethod)
                              ?.display ?? liveInferMethod.replace(/^md_/, '').replace(/_/g, ' '))
                          : undefined
                      }
                      activeScheduler={
                        liveScheduler
                          ? (pluginRegistry.schedulers.find((p) => p.name === liveScheduler)
                              ?.display ?? liveScheduler.replace(/^md_/, '').replace(/_/g, ' '))
                          : undefined
                      }
                      activeGuidanceMode={
                        liveGuidanceMode
                          ? (pluginRegistry.guidance.find((p) => p.name === liveGuidanceMode)
                              ?.display ?? liveGuidanceMode.replace(/^md_/, '').replace(/_/g, ' '))
                          : undefined
                      }
                      hideAceControls={isYue2 || isSa3}
                      onSlotMetaUpdate={setSlotMeta}
                    />
                  </div>
    </>
  );
}
