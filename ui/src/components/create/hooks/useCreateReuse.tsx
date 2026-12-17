import { useEffect, useRef } from 'react';
import { toast } from 'react-toastify';
import { useBackendStore } from '@/stores/backendStore';
import { setBackendParamFor, useGlobalParamsStore } from '@/stores/globalParamsStore';
import { useTranslation } from 'react-i18next';
import {
  createYue2AdapterSelection,
  createYue2Replay,
  missingYue2AdapterFolder,
} from '../createContent';
import { YUE2_BACKEND_ID } from '@/utils/lyrics/yue2CaptionSource';
import type { Song } from '@/types';
import type { Yue2Continuation as ContinuationSection } from '../../../../../server/src/contracts/yue2Continuation';

/** Reuse data (Edit) — restores ALL generation params for full reproducibility.
 *  The timestamp is the reuse event. Guarding on it keeps the complete
 *  dependency list honest: a language change (a new `t`) or any other re-render
 *  must not re-apply the last reused song over edits made since. */
export function useCreateReuse(opts: {
  reuseData?: { song: Song; timestamp: number; scoreOnly?: boolean } | null;
  setCaption: (value: string) => void;
  setLyrics: (value: string) => void;
  setInstrumental: (value: boolean) => void;
  setTitle: (value: string) => void;
  setArtist: (value: string) => void;
  setSubject: (value: string) => void;
  setBpm: (value: number) => void;
  setKeyScale: (value: string) => void;
  setTimeSignature: (value: string) => void;
  setDuration: (value: number) => void;
  setVocalLanguage: (value: string) => void;
  setContinuation: (value: ContinuationSection | undefined) => void;
  t: ReturnType<typeof useTranslation>['t'];
}): void {
  const {
    reuseData,
    setCaption,
    setLyrics,
    setInstrumental,
    setTitle,
    setArtist,
    setSubject,
    setBpm,
    setKeyScale,
    setTimeSignature,
    setDuration,
    setVocalLanguage,
    setContinuation,
    t,
  } = opts;
  const appliedReuse = useRef<number | null>(null);
  useEffect(() => {
    if (!reuseData || appliedReuse.current === reuseData.timestamp) return;
    appliedReuse.current = reuseData.timestamp;
    // Read the store here rather than through the render-scope `gp`: the effect
    // writes it, so depending on that object would re-run on its own write.
    const gp = useGlobalParamsStore.getState();
    const gpData = reuseData.song.generationParams;
    if (!gpData) return;
    const reuseBackend = reuseData.song.backend ?? gpData.backend;
    const yue2Reuse = reuseBackend === YUE2_BACKEND_ID;
    if (reuseBackend === 'flash') {
      const saved = Object.fromEntries(Object.entries(gpData));
      for (const key of [
        'flashPlanBpm',
        'flashPlanKey',
        'flashPlanTimeSignature',
        'flashPlanLanguage',
        'flashPlanCaption',
        'flashPlanCaptionPrompt',
      ]) {
        setBackendParamFor('flash', key, saved[key]);
      }
    }

    // Style Description field ← user's original style input from generation_params
    // Priority: gpData.caption (original user input) → song.style (DB column)
    setCaption(gpData.caption || reuseData.song.style || '');
    // Lyrics
    setLyrics(gpData.lyrics || reuseData.song.lyrics || '');
    if (yue2Reuse && gpData.instrumental !== undefined) setInstrumental(gpData.instrumental);
    // Song info metadata
    if (gpData.title || reuseData.song.title) setTitle(gpData.title || reuseData.song.title || '');
    if (gpData.artist) setArtist(gpData.artist);
    if (gpData.subject) setSubject(gpData.subject);
    // Metadata
    if (gpData.bpm) setBpm(gpData.bpm);
    if (gpData.keyScale) setKeyScale(gpData.keyScale);
    if (gpData.timeSignature) setTimeSignature(gpData.timeSignature);
    if (gpData.duration)
      setDuration(
        typeof gpData.duration === 'string' ? parseFloat(gpData.duration) : gpData.duration,
      );
    if (gpData.vocalLanguage) setVocalLanguage(gpData.vocalLanguage);
    // Engine params — full reproducibility
    if (gpData.inferenceSteps) gp.setInferenceSteps(gpData.inferenceSteps);
    if (gpData.guidanceScale !== undefined) gp.setGuidanceScale(gpData.guidanceScale);
    if (gpData.cfgIntervalStart !== undefined) gp.setCfgIntervalStart(gpData.cfgIntervalStart);
    if (gpData.cfgIntervalEnd !== undefined) gp.setCfgIntervalEnd(gpData.cfgIntervalEnd);
    if (gpData.retakeSeed !== undefined) gp.setRetakeSeed(gpData.retakeSeed);
    if (gpData.retakeVariance !== undefined) gp.setRetakeVariance(gpData.retakeVariance);
    if (gpData.cfgCutoffRatio !== undefined) gp.setCfgCutoffRatio(gpData.cfgCutoffRatio);
    if (gpData.lmCfgCutoffRatio !== undefined) gp.setLmCfgCutoffRatio(gpData.lmCfgCutoffRatio);
    if (gpData.cacheRatio !== undefined) gp.setCacheRatio(gpData.cacheRatio);
    // baseSeed (the typed seed) over the rendered one, so reusing variation
    // 2.1 does not shift the base by one and re-roll the wildcard expansion.
    if (yue2Reuse && gpData.seed !== undefined) gp.setSeed(gpData.seed);
    else if (gpData.baseSeed !== undefined) gp.setSeed(gpData.baseSeed);
    else if (gpData.seed !== undefined) gp.setSeed(gpData.seed);
    if (yue2Reuse && gpData.seed !== undefined) gp.setRandomSeed(false);
    else if (gpData.randomSeed !== undefined) gp.setRandomSeed(gpData.randomSeed);
    if (gpData.lmSeed !== undefined) gp.setLmSeed(gpData.lmSeed);
    if (gpData.lmSeedFollowsDit !== undefined) gp.setLmSeedFollowsDit(gpData.lmSeedFollowsDit);
    if (gpData.shift !== undefined) gp.setShift(gpData.shift);
    if (gpData.inferMethod) gp.setInferMethod(gpData.inferMethod);
    if (gpData.scheduler) gp.setScheduler(gpData.scheduler);
    if (gpData.guidanceMode) gp.setGuidanceMode(gpData.guidanceMode);
    if (yue2Reuse) {
      const replay = createYue2Replay(gpData);
      setContinuation(replay.continuation);
      // Planning and composing share an engine RNG. Replay the same path:
      // an engine-planned track must plan again before composing.
      for (const [key, value] of Object.entries(replay.shared)) {
        setBackendParamFor(YUE2_BACKEND_ID, key, value);
      }
      // Older rows have these provenance flags but no explicit origin.
      // With neither, conservatively rerun the engine planner.
      // Reuse score: supply the stored ABC so the plan stage is skipped.
      const scoreOrigin = reuseData.scoreOnly
        ? 'supplied'
        : (gpData.yue2ScoreOrigin ??
          (gpData.yue2?.abc_supplied || gpData.yue2?.abc_planned ? 'supplied' : 'engine'));
      setBackendParamFor(YUE2_BACKEND_ID, 'yue2ScoreOrigin', scoreOrigin);
      setBackendParamFor(YUE2_BACKEND_ID, 'yue2AutoReplan', gpData.yue2AutoReplan !== false);
      setBackendParamFor(
        YUE2_BACKEND_ID,
        'yue2Abc',
        scoreOrigin === 'supplied' ? (gpData.yue2Abc ?? gpData.yue2Request?.abc ?? '') : '',
      );
      setBackendParamFor(
        YUE2_BACKEND_ID,
        'yue2NoiseSeed',
        gpData.yue2NoiseSeed ?? gpData.yue2Request?.noise_seed ?? gpData.seed,
      );
      setBackendParamFor(YUE2_BACKEND_ID, 'yue2BatchSize', 1);
      setBackendParamFor(YUE2_BACKEND_ID, 'yue2Variations', 1);
      // The adapter picks and Planner/Composer/NAR strengths live in the global
      // bar, not in the replay: put the saved ones back so the reuse renders
      // with the adapter it was made with.
      const adapterSelection = createYue2AdapterSelection(gpData);
      if (adapterSelection) {
        void useBackendStore
          .getState()
          .selectModels(adapterSelection, YUE2_BACKEND_ID)
          .then((ok) => {
            // The picker lists adapters from the training index and the one scan
            // folder. A saved adapter from another folder renders fine but is
            // missing from the list; offer the folder, never switch it silently.
            if (!ok) return;
            const known = useBackendStore.getState().models[YUE2_BACKEND_ID]?.lmAdapters ?? [];
            const folder = missingYue2AdapterFolder(adapterSelection, known);
            if (!folder) return;
            toast.info(
              <div className="flex flex-col gap-1">
                <span className="break-all">
                  {t(
                    'createPanel.yue2AdapterOutsideFolder',
                    'The adapter of this song is outside the scanned adapter folder, so the picker does not list it: {{folder}}',
                    { folder },
                  )}
                </span>
                <button
                  className="self-start text-sm font-medium text-pink-500 hover:text-pink-400 underline"
                  onClick={() => {
                    void useBackendStore
                      .getState()
                      .selectModels({ lmAdapterFolder: folder }, YUE2_BACKEND_ID);
                  }}
                >
                  {t('createPanel.yue2AdapterUseFolder', 'Scan this folder')}
                </button>
              </div>,
              { autoClose: false },
            );
          });
      }
      gp.setBatchSize(1);
    } else if (gpData.batchSize) gp.setBatchSize(gpData.batchSize);
    if (gpData.useCotCaption !== undefined) gp.setUseCotCaption(gpData.useCotCaption);
    if (gpData.skipLm !== undefined) gp.setSkipLm(gpData.skipLm);
    // Adapter
    const reuseAdapter = gpData.adapter || gpData.loraPath;
    if (reuseAdapter) gp.setAdapter(reuseAdapter);
    const reuseAdapterScale = gpData.adapterScale ?? gpData.loraScale;
    if (reuseAdapterScale) gp.setAdapterScale(reuseAdapterScale);
    if (gpData.adapterGroupScales) gp.setAdapterGroupScales(gpData.adapterGroupScales);
    if (gpData.adapterMode) gp.setAdapterMode(gpData.adapterMode);
    // Model selection
    if (gpData.ditModel) gp.setDitModel(gpData.ditModel);
    if (gpData.lmModel) gp.setLmModel(gpData.lmModel);
    if (gpData.vaeModel) gp.setVaeModel(gpData.vaeModel);
    // DCW
    if (gpData.dcwEnabled !== undefined) gp.setDcwEnabled(gpData.dcwEnabled);
    if (gpData.dcwMode) gp.setDcwMode(gpData.dcwMode);
    if (gpData.dcwLowScaler !== undefined) gp.setDcwLowScaler(gpData.dcwLowScaler);
    if (gpData.dcwHighScaler !== undefined) gp.setDcwHighScaler(gpData.dcwHighScaler);
    // Post-processing
    if (gpData.postProcessingEnabled !== undefined)
      gp.setPostProcessingEnabled(gpData.postProcessingEnabled);
    if (gpData.masteringEnabled !== undefined) gp.setMasteringEnabled(gpData.masteringEnabled);
    if (gpData.masteringReference !== undefined)
      gp.setMasteringReference(gpData.masteringReference);
    // Songs from before the dial, or rendered without a reference, carry no value: 1 is the old behaviour.
    gp.setTimbreReferenceStrength(
      typeof gpData.timbreReferenceStrength === 'number' ? gpData.timbreReferenceStrength : 1,
    );
  }, [
    reuseData,
    setArtist,
    setBpm,
    setCaption,
    setDuration,
    setInstrumental,
    setKeyScale,
    setLyrics,
    setSubject,
    setTimeSignature,
    setTitle,
    setVocalLanguage,
    setContinuation,
    t,
  ]);
}
