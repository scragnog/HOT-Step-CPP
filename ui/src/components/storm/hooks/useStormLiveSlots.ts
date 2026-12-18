import React from 'react';
import { useTimeout } from '@/hooks/useTimeout';
import { useLatest } from '@/hooks/useLatest';
import { APPLIED_FLASH_MS, CONTROL_DEBOUNCE_MS } from '../model/liveTimings';
import { NEXT_SLOT_PARAMS, type PendingItem, type SlotKey } from '../model/liveSlotParams';
import type { SlotMeta } from '../model/liveControlsTypes';
import type { StormStreamAudio } from '../liveControlsContext';

export function useStormLiveSlots(opts: {
  sa: StormStreamAudio;
  received: number;
  playing: number;
  streamSeed: number;
  gpGuidanceScale: number;
  gpInferenceSteps: number;
  gpBpm: number;
  gpDuration: number;
  onParamsChange?: (p: {
    guidance_scale: number;
    inference_steps: number;
    duration: number;
    bpm: number;
  }) => void;
  activeSolver?: string;
  activeScheduler?: string;
  activeGuidanceMode?: string;
  onSlotMetaUpdate?: (meta: Map<number, SlotMeta>) => void;
}) {
  const {
    sa,
    received,
    playing,
    streamSeed,
    gpGuidanceScale,
    gpInferenceSteps,
    gpBpm,
    gpDuration,
    onParamsChange,
    activeSolver,
    activeScheduler,
    activeGuidanceMode,
    onSlotMetaUpdate,
  } = opts;

  // ── Slider state ─────────────────────────────────────────────────────────
  const initSliderVals = () => ({
    guidance_scale: gpGuidanceScale,
    inference_steps: gpInferenceSteps,
    duration: gpDuration,
    bpm: gpBpm,
  });
  const [sliderVals, setSliderVals] = React.useState<Record<SlotKey, number>>(initSliderVals);
  // Report params to parent on mount + change
  const onParamsChangeRef = useLatest(onParamsChange);
  React.useEffect(() => {
    // Project only the four params the parent subscribes to, inferred from its prop type.
    onParamsChangeRef.current?.({
      guidance_scale: sliderVals.guidance_scale,
      inference_steps: sliderVals.inference_steps,
      duration: sliderVals.duration,
      bpm: sliderVals.bpm,
    });
  }, [onParamsChangeRef, sliderVals]);
  const [editingKey, setEditingKey] = React.useState<SlotKey | null>(null);
  const [keyMode, setKeyMode] = React.useState<'auto' | 'manual'>('auto');
  const [manualKey, setManualKey] = React.useState('');
  const [bpmMode, setBpmMode] = React.useState<'auto' | 'manual'>('manual');
  const [editRaw, setEditRaw] = React.useState('');
  const debounceTimers = React.useRef<Record<string, ReturnType<typeof setTimeout>>>({});

  const fireControl = (key: SlotKey, val: number) => {
    // Debounce sendControl — update pill immediately, but only POST after 150ms idle
    const meta = NEXT_SLOT_PARAMS.find((x) => x.key === key)!;
    const targetSlot = received + 2;
    setPendingItems((prev) => {
      const filtered = prev.filter((i) => !(i.id === key && i.targetSlot === targetSlot));
      return [
        ...filtered,
        {
          id: key,
          label: meta.label,
          value: meta.fmt(val),
          emoji: meta.emoji,
          color: meta.color,
          targetSlot,
        },
      ];
    });
    if (debounceTimers.current[key]) clearTimeout(debounceTimers.current[key]);
    debounceTimers.current[key] = setTimeout(() => {
      sa.sendControl(key, val);
    }, CONTROL_DEBOUNCE_MS);
  };

  const commitEdit = (key: SlotKey, raw: string, min: number, max: number, step: number) => {
    const parsed = parseFloat(raw);
    if (!isNaN(parsed)) {
      const snapped = Math.round(Math.min(max, Math.max(min, parsed)) / step) * step;
      setSliderVals((p) => ({ ...p, [key]: snapped }));
      fireControl(key, snapped);
    }
    setEditingKey(null);
  };

  // ── Pending items ─────────────────────────────────────────────────────────
  const [pendingItems, setPendingItems] = React.useState<PendingItem[]>([]);
  const [, setAppliedItems] = React.useState<PendingItem[]>([]); // history kept for display
  const [slotMeta, setSlotMeta] = React.useState<Map<number, SlotMeta>>(new Map());
  const [appliedFlash, setAppliedFlash] = React.useState<number | null>(null);
  const [stuckStyle, setStuckStyle] = React.useState<string | null>(null);
  const [stuckLyrics, setStuckLyrics] = React.useState<string | null>(null);

  // A slot becomes PLAYING when the stream clock moves past the last one we
  // stamped. This is a transition, not server state: adjust it during render
  // (React's documented prop-change pattern) so the stamp lands in the same
  // paint as the highlight. The outward notification is an effect below; it
  // only calls a parent callback and sets no state.
  const [seenPlayingSlot, setSeenPlayingSlot] = React.useState(0);
  if (playing > seenPlayingSlot) {
    setSeenPlayingSlot(playing);
    const nowApplied = pendingItems.filter((i) => i.targetSlot <= playing);
    if (nowApplied.length > 0) {
      setAppliedFlash(playing);
      setAppliedItems((prev) => [...prev, ...nowApplied].slice(-20));
    }
    setSlotMeta((prev) => {
      const next = new Map(prev);
      next.set(playing, {
        seed: streamSeed + playing,
        detectedKey: sa.detectedKey || undefined,
        detectedBpm: sa.detectedBpm > 0 ? sa.detectedBpm : undefined,
        guidance: sliderVals['guidance_scale'],
        steps: sliderVals['inference_steps'],
        duration: sliderVals['duration'],
        bpm: sliderVals['bpm'],
        // pull style/lyrics from most recent applied item for this slot
        style: nowApplied.find((i) => i.id === 'style')?.detail,
        lyrics: nowApplied.find((i) => i.id === 'lyrics')?.detail,
        solver: activeSolver || undefined,
        scheduler: activeScheduler || undefined,
        guidanceMode: activeGuidanceMode || undefined,
      });
      // Keep only last 20 slots
      if (next.size > 20) next.delete(Math.min(...next.keys()));
      return next;
    });
    setPendingItems((p) => p.filter((i) => i.targetSlot > playing));
  }

  // Tell the parent when the map changes. Kept out of the render adjustment so
  // a state updater stays pure.
  React.useEffect(() => {
    if (slotMeta.size > 0) onSlotMetaUpdate?.(slotMeta);
  }, [slotMeta, onSlotMetaUpdate]);

  // The "applied" flash is a two-second timer over the slot that just landed.
  useTimeout(() => setAppliedFlash(null), APPLIED_FLASH_MS, appliedFlash !== null);

  // A stopped stream drops the queued next-slot items and the per-slot stamps.
  // Render-time, keyed on the transition, so the stop is in the same paint
  // instead of one frame later.
  const [streamStoppedSeen, setStreamStoppedSeen] = React.useState(!sa.isPlaying);
  if (!sa.isPlaying && !streamStoppedSeen) {
    setStreamStoppedSeen(true);
    setPendingItems([]);
    setAppliedItems([]);
    setSlotMeta(new Map());
    setStuckStyle(null);
    setStuckLyrics(null);
    setSeenPlayingSlot(0);
  } else if (sa.isPlaying && streamStoppedSeen) {
    setStreamStoppedSeen(false);
  }

  return {
    sliderVals,
    setSliderVals,
    editingKey,
    setEditingKey,
    editRaw,
    setEditRaw,
    commitEdit,
    fireControl,
    keyMode,
    setKeyMode,
    manualKey,
    setManualKey,
    bpmMode,
    setBpmMode,
    pendingItems,
    setPendingItems,
    slotMeta,
    appliedFlash,
    stuckStyle,
    setStuckStyle,
    stuckLyrics,
    setStuckLyrics,
  };
}
