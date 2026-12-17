import React, { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { studioPluginsOptions } from '@/queries/studios/shared';
import { useShallow } from 'zustand/react/shallow';
import { useGlobalParamsStore } from '@/stores/globalParamsStore';
import { usePersistedState } from '@/hooks/usePersistedState';
import { useStreamAudio } from '@/hooks/useStreamAudio';
import type { LyricsMode, SlotMeta } from '../StormLiveControls';
import { expandWildcards, hasWildcards } from '@/utils/wildcardUtils';
import { useBackendStore } from '@/stores/backendStore';
import type { BackendExtensionParam } from '@/stores/backendStore';
import { useCapabilities } from '@/hooks/useCapabilities';
import { readAppSettings } from '@/app/appSettings';
import { useLatest } from '@/hooks/useLatest';
import { KEY_TO_CAMELOT, keyCompat } from '../model/camelot';
import type { StormMode, StormPageProps } from '../model/stormPage';
import { readJson } from '@/utils/storage/storageJson';
import { SOLVER_EXTRA_PARAMS } from '../model/solverExtraParams';
import { SCHEDULER_PARAMS } from '../model/schedulerParams';
import { GUIDER_PARAMS } from '../model/guiderParams';

export function useStormPageState(onGenerate: StormPageProps['onGenerate']) {
  const gp = useGlobalParamsStore(
    useShallow((s) => ({
      getGlobalParams: s.getGlobalParams,
      guidanceMode: s.guidanceMode,
      guidanceScale: s.guidanceScale,
      inferMethod: s.inferMethod,
      inferenceSteps: s.inferenceSteps,
      pluginParams: s.pluginParams,
      scheduler: s.scheduler,
    })),
  );
  const [mode, setMode] = usePersistedState<StormMode>('hs-storm-page-mode', 'continuous');

  // Seq/Cont stream state
  const sa = useStreamAudio('storm-main');

  // Stop stream when leaving the page — prevents orphan GPU renders
  const mainStreamRef = useLatest(sa);
  React.useEffect(
    () => () => {
      mainStreamRef.current.stop();
    },
    [mainStreamRef],
  );
  const [streamPrompt, setStreamPrompt] = React.useState('');
  const [streamLyricsNS, setStreamLyricsNS] = React.useState('');
  const [persistStyle, setPersistStyle] = React.useState(true);
  const [persistLyrics, setPersistLyrics] = React.useState(true);
  // A lazy initializer, not a random value in the argument: the default is
  // evaluated on every render otherwise, which is impure and pointless.
  const [seedDefault] = React.useState(() => Math.floor(Math.random() * 2147483647));
  const [streamSeed, setStreamSeed] = usePersistedState('hs-storm-seed', seedDefault);
  const [streamSeedLock, setStreamSeedLock] = usePersistedState('hs-storm-seed-lock', false);
  const [caption, setCaption] = usePersistedState('hs-storm-caption', '');
  const [lyrics, setLyrics] = usePersistedState('hs-storm-lyrics', '');
  const [negPrompt, setNegPrompt] = usePersistedState('hs-storm-neg', '');
  const [autoExpand, setAutoExpand] = usePersistedState('hs-storm-auto-expand', true);
  const [loraTrigger, setLoraTrigger] = usePersistedState('hs-storm-lora', '');
  const [beatIntro, setBeatIntro] = usePersistedState('hs-storm-beat-intro', false);
  const [introBars, setIntroBars] = usePersistedState('hs-storm-intro-bars', 2);
  const [instrumental, setInstrumental] = usePersistedState('hs-storm-instrumental', false);
  const [bpm] = usePersistedState('hs-storm-bpm', 120);
  const [duration] = usePersistedState('hs-storm-duration-v2', 120);
  const [lyricsMode, setLyricsMode] = React.useState<LyricsMode>('loop');
  const [lssStrength, setLssStrength] = usePersistedState('hs-storm-lss', 0.65);
  const [xfadeBeats, setXfadeBeats] = usePersistedState('hs-storm-xfade', 4);
  const [maxBuffer, setMaxBufferState] = usePersistedState('hs-storm-maxbuf', 900);
  const [bufMode, setBufMode] = React.useState<'time' | 'slots'>('slots');
  const [bufSlots, setBufSlots] = React.useState(2);
  // Real STORM plugin params matching storm_sampler_core.lua
  const [stiffnessThreshold, setStiffnessThreshold] = usePersistedState('hs-storm-stiffness', 0.15);
  const [lookBackLambda, setLookBackLambda] = usePersistedState('hs-storm-lb-lambda', 0.15);
  const [lookBackSnrPower, setLookBackSnrPower] = usePersistedState('hs-storm-lb-snr', 1.5);
  const [rkOrder, setRkOrder] = usePersistedState('hs-storm-rk-order', 'auto');
  const [cacheDepth, setCacheDepth] = usePersistedState('hs-storm-cache-depth', 5);
  // C++ side params (top-level, not plugin_params)
  const [cacheRatio, setCacheRatio] = usePersistedState('hs-storm-cache-ratio', 0);
  const [cfgCutoffRatio, setCfgCutoffRatio] = usePersistedState('hs-storm-cfg-cutoff', 1.0);
  // Live solver / scheduler / guider — mirrors GlobalParams at start, overridable mid-stream
  const [liveInferMethod, setLiveInferMethod] = usePersistedState(
    'hs-storm-infer-method',
    gp.inferMethod ?? '',
  );
  const [liveScheduler, setLiveScheduler] = usePersistedState(
    'hs-storm-scheduler',
    gp.scheduler ?? '',
  );
  const [liveGuidanceMode, setLiveGuidanceMode] = usePersistedState(
    'hs-storm-guidance-mode',
    gp.guidanceMode ?? '',
  );
  // Plugin registry for dropdowns
  const pluginsQuery = useQuery({
    ...studioPluginsOptions(),
    refetchInterval: false,
    select: (registry) => ({
      solvers: registry.solvers.map((p) => ({ name: p.name, display: p.display ?? p.name })),
      schedulers: registry.schedulers.map((p) => ({ name: p.name, display: p.display ?? p.name })),
      guidance: registry.guidance.map((p) => ({ name: p.name, display: p.display ?? p.name })),
    }),
  });
  const pluginRegistry = pluginsQuery.data ?? { solvers: [], schedulers: [], guidance: [] };
  // Live params from StormLiveControls (shared between seq + cont)
  const [liveParams, setLiveParams] = React.useState({
    guidance_scale: gp.guidanceScale ?? 7,
    inference_steps: gp.inferenceSteps ?? 20,
    duration: 120,
    bpm: 120,
  });
  const [selectedSlot, setSelectedSlot] = React.useState<number | null>(null);
  const [slotMeta, setSlotMeta] = React.useState<Map<number, SlotMeta>>(new Map());
  const [extraSolverParams, setExtraSolverParams] = usePersistedState<Record<string, number>>(
    'hs-storm-solver-extra',
    {},
  );
  const [extraSchedulerParams, setExtraSchedulerParams] = usePersistedState<
    Record<string, number | string>
  >('hs-storm-scheduler-extra', {});
  const [extraGuiderParams, setExtraGuiderParams] = usePersistedState<
    Record<string, number | string>
  >('hs-storm-guider-extra', {});

  // Backend detection for YuE2 control set
  const gpBackendParams =
    useGlobalParamsStore((s) => s.backendParams as Record<string, unknown>) ?? {};
  const gpSetBackendParam = useGlobalParamsStore(
    (s) => s.setBackendParam as (key: string, v: unknown) => void,
  );
  const activeBackendId = useBackendStore((s) => s.activeBackendId);
  const { capabilities } = useCapabilities();
  const isYue2 = activeBackendId === 'yue2';
  const isSa3 = activeBackendId === 'sa3';
  // YuE2 extension params from capabilities manifest (solver/scheduler/wasserstein/nar)
  const yue2Extensions: BackendExtensionParam[] =
    capabilities?.extensions?.filter((e) =>
      [
        'yue2OdeSteps',
        'yue2NarCacheRatio',
        'yue2NarSolver',
        'yue2NarScheduler',
        'yue2WassTau',
        'yue2WassSpectral',
        'yue2WassRmsWeight',
        'yue2WassRmsTarget',
        'yue2WassGate',
        'yue2WassIterations',
        'yue2WassProject',
        'yue2WassLatentRms',
        'yue2HtKinetic',
        'yue2HtDamping',
        'yue2HtCritical',
        'yue2HtIntensity',
        'yue2HtWell',
        'yue2HtFloor',
        'yue2HtPoly',
        'yue2HtBlend',
        'yue2HtSmooth',
        'yue2HtDense',
        'yue2HtShift',
      ].includes(e.key),
    ) ?? [];

  // DJ deck refs (for nudge + quantized start)
  const deckARef = React.useRef<ReturnType<typeof useStreamAudio> | null>(null);
  const deckBRef = React.useRef<ReturnType<typeof useStreamAudio> | null>(null);
  // DJ crossfader
  const [xfader, setXfader] = useState(0.5); // 0=all A, 1=all B
  const gainA = Math.cos((xfader * Math.PI) / 2);
  const gainB = Math.sin((xfader * Math.PI) / 2);

  // DJ deck camelot
  const [deckAKey, setDeckAKey] = useState('');
  const [deckBKey, setDeckBKey] = useState('');
  const camelotA = KEY_TO_CAMELOT[deckAKey] || '';
  const camelotB = KEY_TO_CAMELOT[deckBKey] || '';
  const djCompat = keyCompat(camelotA, camelotB);

  const handleStart = () => {
    const beatText = beatIntro
      ? `, with a clean ${introBars}-bar percussive intro and outro for DJ mixing`
      : '';
    const loraText = loraTrigger.trim() ? `${loraTrigger.trim()}, ` : '';
    const expandedCaption =
      autoExpand && hasWildcards(caption) ? expandWildcards(caption, streamSeed, 0) : caption;
    const fullCaption = `${loraText}${expandedCaption}${beatText}`;
    const params = {
      ...gp.getGlobalParams(),
      caption: fullCaption,
      lyrics: instrumental
        ? '[Instrumental]'
        : autoExpand && hasWildcards(lyrics)
          ? expandWildcards(lyrics, streamSeed, 0)
          : lyrics,
      ...(negPrompt.trim()
        ? {
            negative_prompt:
              autoExpand && hasWildcards(negPrompt)
                ? expandWildcards(negPrompt.trim(), streamSeed, 0)
                : negPrompt.trim(),
          }
        : {}),
      ...(lssStrength > 0 ? { lssStrength } : {}),
      seed: streamSeed,
      randomSeed: false,
      bpm,
      duration,
      taskType: 'text2music',
      // Bake current live values into baseParams — ctrl overrides will layer on top
      ...(liveInferMethod ? { inferMethod: liveInferMethod } : {}),
      ...(liveScheduler ? { scheduler: liveScheduler } : {}),
      ...(liveGuidanceMode ? { guidanceMode: liveGuidanceMode } : {}),
      pluginParams: {
        ...gp.pluginParams,
        ...extraSolverParams,
        ...extraSchedulerParams,
        ...extraGuiderParams,
        stiffness_threshold: stiffnessThreshold,
        look_back_lambda: lookBackLambda,
        look_back_snr_power: lookBackSnrPower,
        rk_order: rkOrder,
        cache_depth: cacheDepth,
      },
      ...(cacheRatio > 0 ? { cacheRatio } : {}),
      ...(cfgCutoffRatio < 1.0 ? { cfgCutoffRatio } : {}),
      coResident: readAppSettings().coResident,
    };
    if (mode === 'sequential') {
      onGenerate({
        ...params,
        guidanceScale: liveParams.guidance_scale,
        inferenceSteps: liveParams.inference_steps,
        duration: liveParams.duration,
        bpm: liveParams.bpm,
      });
    } else if (mode === 'continuous' || mode === 'drift') {
      sa.setXfadeBeats(xfadeBeats); // sync xfadeBeatsRef before stream starts
      if (mode === 'drift') {
        // Read persisted drift pressure from localStorage
        const driftPressure = readJson<Record<string, unknown>>('hs-storm-drift-pressure', {});
        sa.start({ ...params, drift: driftPressure });
      } else {
        sa.start(params);
      }
    }
  };

  const handleStop = async () => {
    await sa.stop();
  };

  const activeSolverKey = liveInferMethod
    ? (Object.keys(SOLVER_EXTRA_PARAMS).find((k) => liveInferMethod.toLowerCase().includes(k)) ??
      null)
    : 'storm';
  const activeSolverParams = activeSolverKey ? (SOLVER_EXTRA_PARAMS[activeSolverKey] ?? []) : [];

  const activeSchedulerKey = liveScheduler
    ? (Object.keys(SCHEDULER_PARAMS).find((k) => liveScheduler.toLowerCase().includes(k)) ?? null)
    : null;
  const activeSchedulerParams = activeSchedulerKey
    ? (SCHEDULER_PARAMS[activeSchedulerKey] ?? [])
    : [];

  const activeGuiderKey = liveGuidanceMode
    ? (Object.keys(GUIDER_PARAMS).find((k) => liveGuidanceMode.toLowerCase().includes(k)) ?? null)
    : null;
  const activeGuiderParams = activeGuiderKey ? (GUIDER_PARAMS[activeGuiderKey] ?? []) : [];

  return {
    gp, mode, setMode, sa, streamPrompt, setStreamPrompt, streamLyricsNS, setStreamLyricsNS,
    persistStyle, setPersistStyle, persistLyrics, setPersistLyrics, streamSeed, setStreamSeed,
    streamSeedLock, setStreamSeedLock, caption, setCaption, lyrics, setLyrics, negPrompt,
    setNegPrompt, autoExpand, setAutoExpand, loraTrigger, setLoraTrigger, beatIntro, setBeatIntro,
    introBars, setIntroBars, instrumental, setInstrumental, bpm, duration, lyricsMode,
    setLyricsMode, lssStrength, setLssStrength, xfadeBeats, setXfadeBeats, maxBuffer,
    setMaxBufferState, bufMode, setBufMode, bufSlots, setBufSlots, stiffnessThreshold,
    setStiffnessThreshold, lookBackLambda, setLookBackLambda, lookBackSnrPower, setLookBackSnrPower,
    rkOrder, setRkOrder, cacheDepth, setCacheDepth, cacheRatio, setCacheRatio, cfgCutoffRatio,
    setCfgCutoffRatio, liveInferMethod, setLiveInferMethod, liveScheduler, setLiveScheduler,
    liveGuidanceMode, setLiveGuidanceMode, pluginsQuery, pluginRegistry, liveParams, setLiveParams,
    selectedSlot, setSelectedSlot, slotMeta, setSlotMeta, extraSolverParams, setExtraSolverParams,
    extraSchedulerParams, setExtraSchedulerParams, extraGuiderParams, setExtraGuiderParams,
    gpBackendParams, gpSetBackendParam, activeBackendId, isYue2, isSa3, yue2Extensions, deckARef,
    deckBRef, xfader, setXfader, gainA, gainB, deckAKey, setDeckAKey, deckBKey, setDeckBKey,
    camelotA, camelotB, djCompat, handleStart, handleStop, activeSolverKey, activeSolverParams,
    activeSchedulerKey, activeSchedulerParams, activeGuiderKey, activeGuiderParams,
  };
}
