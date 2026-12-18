// DriftPanel.tsx -- Directed Drift controls for StormPage (Slice 3)
// MDMAchine / A&E Concepts 2026

import { useState, useEffect, useRef, useCallback } from 'react';
import { useQuery } from '@tanstack/react-query';
import { usePersistedState } from '@/hooks/usePersistedState';
import { stormDriftOptions } from '@/queries/shell-queue/queue';
import { apiClient } from '@/services/httpClient';
import type { useStreamAudio } from '@/hooks/useStreamAudio';
import { Toggle } from '@/components/shared/controls/Toggle';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { QueryError } from '@/components/shared/feedback/QueryError';
import { formatDecimal } from '@/utils/format/format';
import { isPresent } from '@/utils/guards';
import {
  ACE_PARAM_SPECS,
  YUE2_PARAM_SPECS,
  SA3_PARAM_SPECS,
  PARAM_LABELS,
  PARAM_INFO,
  MOOD_PRESETS,
  defaultPressure,
  fmtVal,
  type DriftPressure,
  type SeedMode,
} from './model/driftModel';
import { DriftLeftColumn } from './parts/DriftLeftColumn';
import { SliderRow, TagWeightBar } from './parts/DriftRows';

// ---------------------------------------------------------------------------
// DriftPanel
// ---------------------------------------------------------------------------

export interface DriftPanelProps {
  sa: ReturnType<typeof useStreamAudio>;
  isYue2: boolean;
  isSa3?: boolean;
  streamId?: string;
}

export function DriftPanel({ sa, isYue2, isSa3, streamId = 'default' }: DriftPanelProps) {
  const specs = isYue2 ? YUE2_PARAM_SPECS : isSa3 ? SA3_PARAM_SPECS : ACE_PARAM_SPECS;

  // Persisted pressure
  const [pressure, setPressure] = usePersistedState<DriftPressure>(
    'hs-storm-drift-pressure',
    defaultPressure(),
  );

  // Live snapshot from GET /storm/control, polled only while streaming.
  const driftQuery = useQuery({
    ...stormDriftOptions(streamId),
    enabled: sa.isPlaying,
    refetchInterval: 2000,
    refetchIntervalInBackground: true,
  });
  const snapshot = sa.isPlaying ? (driftQuery.data?.drift ?? null) : null;

  // Custom tag set editing
  const [newSetName, setNewSetName] = useState('');
  const [newSetTags, setNewSetTags] = useState('');

  // Target caption textarea
  const [captionInput, setCaptionInput] = useState(pressure.targetCaption.join(', '));

  // Debounce POST
  const debounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const postPressure = useCallback(
    (p: DriftPressure) => {
      if (debounceRef.current) clearTimeout(debounceRef.current);
      debounceRef.current = setTimeout(() => {
        // Silent: a dropped control tick is replaced by the next one; a toast per
        // failure while dragging a slider would be noise.
        void apiClient
          .post('/generate/storm/control', { streamId, drift: p }, { silent: true })
          .catch(() => {});
      }, 400);
    },
    [streamId],
  );

  // Ref for one-slot pull restore: stores prevPull + slot counter at press time.
  // Cleared after the restore fires.
  const pullRestoreRef = useRef<{ prevPull: number; slotAtPress: number } | null>(null);

  // Pull-now: set pull=1 locally and on server for one slot, then restore.
  // One-slot restore: watches the snapshot slot counter -- when it advances
  // past slotAtPress the pull is restored. Chosen over the simple local-only
  // approach because the snapshot exposes a slot counter.
  const pullNow = useCallback(() => {
    if (debounceRef.current) clearTimeout(debounceRef.current);
    const prevPull = pressure.pull;
    const slotAtPress = snapshot?.slot ?? -1;
    // Update local state so UI and server agree immediately.
    setPressure((prev) => ({ ...prev, pull: 1 }));
    void apiClient
      .post('/generate/storm/control', { streamId, drift: { pull: 1 } }, { silent: true })
      .catch(() => {});
    pullRestoreRef.current = { prevPull, slotAtPress };
  }, [streamId, pressure, snapshot, setPressure]);

  // Watch snapshot slot counter; restore pull after the slot at press advances.
  // Guard: if slotAtPress is -1 (no snapshot existed at press time), wait until
  // the slot counter is at least 1 before restoring -- otherwise slot 0 fires
  // the restore immediately and the pull-now has no effect on any real slot.
  useEffect(() => {
    if (!snapshot || !pullRestoreRef.current) return;
    const { prevPull, slotAtPress } = pullRestoreRef.current;
    const threshold = slotAtPress < 0 ? 0 : slotAtPress;
    if (snapshot.slot > threshold) {
      pullRestoreRef.current = null;
      setPressure((prev) => ({ ...prev, pull: prevPull }));
      void apiClient
        .post('/generate/storm/control', { streamId, drift: { pull: prevPull } }, { silent: true })
        .catch(() => {});
    }
  }, [snapshot, streamId, setPressure]);

  // Update pressure + trigger debounced POST
  const update = useCallback(
    (patch: Partial<DriftPressure>) => {
      setPressure((prev) => {
        const next = { ...prev, ...patch };
        postPressure(next);
        return next;
      });
    },
    [setPressure, postPressure],
  );

  // Commit caption input on blur or Enter
  const commitCaption = useCallback(() => {
    const tags = captionInput
      .split(',')
      .map((t) => t.trim())
      .filter(isPresent);
    update({
      targetCaption: tags,
      captionPool: Array.from(new Set([...pressure.captionPool, ...tags])),
    });
  }, [captionInput, pressure.captionPool, update]);

  // Anchor: snapshot current live values into targets
  const anchor = useCallback(() => {
    if (!snapshot) return;
    const newTargets: Record<string, number> = {};
    for (const spec of specs) {
      if (snapshot.pos[spec.key] !== undefined) {
        newTargets[spec.key] = snapshot.pos[spec.key];
      }
    }
    const newCaption = snapshot.captionWeights
      ? Object.entries(snapshot.captionWeights)
          .filter(([, w]) => w > 0.5)
          .map(([t]) => t)
      : pressure.targetCaption;
    update({ targets: newTargets, targetCaption: newCaption });
    setCaptionInput(newCaption.join(', '));
  }, [snapshot, specs, pressure.targetCaption, update]);

  // Energy macro: push guidance + bpm up, add energetic tags
  const applyEnergy = useCallback(() => {
    const cfgKey = isYue2 ? 'yue2CfgScale' : 'guidanceScale';
    const bpmKey = 'bpm';
    const spec = specs.find((s) => s.key === cfgKey);
    const bpmSpec = specs.find((s) => s.key === bpmKey);
    const targets = { ...pressure.targets };
    if (spec) targets[cfgKey] = Math.min(1, (targets[cfgKey] ?? 0.5) + 0.25);
    if (bpmSpec) targets[bpmKey] = Math.min(1, (targets[bpmKey] ?? 0.5) + 0.2);
    const energyTags = ['energetic', 'driving', 'powerful', 'fast'];
    const merged = Array.from(new Set([...pressure.targetCaption, ...energyTags]));
    update({ targets, targetCaption: merged });
    setCaptionInput(merged.join(', '));
  }, [isYue2, specs, pressure, update]);

  // Mood macro: replace target caption with preset tags
  const applyMood = useCallback(
    (preset: string) => {
      const all = MOOD_PRESETS[preset] ?? [];
      const custom = (pressure.customTagSets ?? {})[preset] ?? [];
      const merged = Array.from(new Set([...all, ...custom]));
      update({
        targetCaption: merged,
        captionPool: Array.from(new Set([...pressure.captionPool, ...merged])),
      });
      setCaptionInput(merged.join(', '));
    },
    [pressure, update],
  );

  // Genre macro: set caption to whatever is typed (user sets targetCaption manually)
  const [genreInput, setGenreInput] = useState('');
  const applyGenre = useCallback(() => {
    if (!genreInput.trim()) return;
    const tags = genreInput
      .split(',')
      .map((t) => t.trim())
      .filter(isPresent);
    update({
      targetCaption: tags,
      captionPool: Array.from(new Set([...pressure.captionPool, ...tags])),
    });
    setCaptionInput(tags.join(', '));
  }, [genreInput, pressure.captionPool, update]);

  // Add custom tag set
  const addCustomSet = useCallback(() => {
    if (!newSetName.trim() || !newSetTags.trim()) return;
    const tags = newSetTags
      .split(',')
      .map((t) => t.trim())
      .filter(isPresent);
    const customTagSets = { ...(pressure.customTagSets ?? {}), [newSetName.trim()]: tags };
    update({ customTagSets });
    setNewSetName('');
    setNewSetTags('');
  }, [newSetName, newSetTags, pressure, update]);

  // Target slider change
  const setTarget = useCallback(
    (key: string, u: number) => {
      update({ targets: { ...pressure.targets, [key]: u } });
    },
    [pressure, update],
  );

  // ---------------------------------------------------------------------------
  // Render
  // ---------------------------------------------------------------------------

  const sectionCls = 'space-y-2 bg-zinc-50 dark:bg-zinc-900/50 border border-zinc-200 dark:border-zinc-800 rounded-lg p-3';
  const labelCls = 'text-[10px] font-semibold text-zinc-500 uppercase tracking-wider mb-1.5';

  return (
    <div className="flex-1 flex overflow-hidden">
      {/* Single-column narrow / two-column wide */}
      <div className="flex-1 overflow-y-auto p-4">
        {sa.isPlaying && driftQuery.isError && (
          <QueryError
            error={driftQuery.error}
            onRetry={() => void driftQuery.refetch()}
            className="mb-3 max-w-4xl mx-auto"
          />
        )}
        <div className="grid gap-4 grid-cols-1 min-[900px]:grid-cols-2 max-w-4xl mx-auto">
          <DriftLeftColumn
            sectionCls={sectionCls}
            labelCls={labelCls}
            pressure={pressure}
            captionInput={captionInput}
            setCaptionInput={setCaptionInput}
            commitCaption={commitCaption}
            pullNow={pullNow}
            anchor={anchor}
            hasSnapshot={!!snapshot}
            applyEnergy={applyEnergy}
            applyMood={applyMood}
            genreInput={genreInput}
            setGenreInput={setGenreInput}
            applyGenre={applyGenre}
            newSetName={newSetName}
            setNewSetName={setNewSetName}
            newSetTags={newSetTags}
            setNewSetTags={setNewSetTags}
            addCustomSet={addCustomSet}
            update={update}
          />

          {/* ── Column 2 ── */}
          <div className="space-y-4">
            {/* Drift controls */}
            <div className={sectionCls}>
              <div className={labelCls}>Drift controls</div>
              <div className="space-y-2.5">
                <SliderRow
                  label="Pull"
                  info="How strongly each slot moves toward your targets. Zero lets it wander; one pulls directly toward the targets."
                  value={pressure.pull}
                  onChange={(v) => update({ pull: v })}
                  fmt={(v) => formatDecimal(v, 2)}
                />
                <SliderRow
                  label="Rate"
                  info="How far parameters and caption weights move per slot. Higher values change the stream faster."
                  value={pressure.rate}
                  onChange={(v) => update({ rate: v })}
                  fmt={(v) => formatDecimal(v, 2)}
                />
                <SliderRow
                  label="Jitter"
                  info="Random variation added to each slot's drift. Higher values make the path less predictable."
                  value={pressure.jitter}
                  onChange={(v) => update({ jitter: v })}
                  fmt={(v) => formatDecimal(v, 2)}
                />
              </div>
            </div>

            {/* Per-param targets + locks */}
            <div className={sectionCls}>
              <div className={labelCls}>Param targets</div>
              <div className="space-y-2">
                {specs.map((spec) => {
                  const locked = !!pressure.locks[spec.key];
                  const targetU = pressure.targets[spec.key] ?? 0.5;
                  const currentU = snapshot?.pos[spec.key];
                  return (
                    <div key={spec.key} className="space-y-0.5">
                      <div className="flex items-center gap-2">
                        <ParamLabel
                          label={PARAM_LABELS[spec.key] ?? spec.key}
                          info={`${PARAM_INFO[spec.key]} Turn on the lock to exclude this parameter from drift and use its stream setting.`}
                          meta={`Range ${spec.min} to ${spec.max}`}
                          rootClassName="!w-24 shrink-0"
                          className={`text-[11px] ${locked ? 'text-zinc-400 dark:text-zinc-600' : 'text-zinc-700 dark:text-zinc-300'}`}
                        />
                        <Toggle
                          size="sm"
                          accent="amber"
                          checked={locked}
                          onChange={(checked) =>
                            update({ locks: { ...pressure.locks, [spec.key]: checked } })
                          }
                          aria-label={`Lock ${PARAM_LABELS[spec.key] ?? spec.key}`}
                        />
                        {!locked && (
                          <input
                            type="range"
                            aria-label={`${PARAM_LABELS[spec.key] ?? spec.key} target`}
                            min={0}
                            max={1}
                            step={0.01}
                            value={targetU}
                            onChange={(e) => setTarget(spec.key, Number(e.target.value))}
                            className="flex-1 h-1 accent-violet-500"
                          />
                        )}
                        {!locked && (
                          <span className="text-[11px] text-zinc-600 dark:text-zinc-400 w-10 text-right tabular-nums shrink-0">
                            {fmtVal(spec, targetU)}
                          </span>
                        )}
                      </div>
                      {/* Live current -> target readout */}
                      {!locked && currentU !== undefined && (
                        <div className="flex items-center gap-1 pl-26 ml-[6.5rem]">
                          <span className="text-[10px] text-zinc-500 dark:text-zinc-400 tabular-nums">
                            now {fmtVal(spec, currentU)}
                          </span>
                          <span className="text-[10px] text-zinc-400 dark:text-zinc-600">-&gt;</span>
                          <span className="text-[10px] text-violet-700 dark:text-violet-400 tabular-nums">
                            {fmtVal(spec, targetU)}
                          </span>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Seed mode */}
            <div className={sectionCls}>
              <ParamLabel
                label="Seed evolution"
                info="Lock leaves the stream seed unchanged. Walk advances it each slot, with larger jumps at higher jitter. Jump occasionally picks a random seed; higher jitter makes jumps more likely."
                className={labelCls}
              />
              <div className="flex gap-2">
                {(['lock', 'walk', 'jump'] as SeedMode[]).map((m) => (
                  <button
                    key={m}
                    onClick={() => update({ seedMode: m })}
                    className={`flex-1 text-xs rounded-md py-1.5 capitalize transition-colors ${
                      pressure.seedMode === m
                        ? 'bg-violet-600 text-white'
                        : 'bg-zinc-100 dark:bg-zinc-800 text-zinc-600 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-zinc-200'
                    }`}
                  >
                    {m}
                  </button>
                ))}
              </div>
              {snapshot && (
                <div className="mt-1.5 text-[10px] text-zinc-500 dark:text-zinc-400 tabular-nums">
                  seed {snapshot.seed} &nbsp; slot {snapshot.slot}
                </div>
              )}
            </div>

            {/* Plugin drift toggle */}
            <div className={sectionCls}>
              <div className="flex items-center gap-3">
                <Toggle
                  size="sm"
                  accent="purple"
                  checked={!!pressure.pluginDrift}
                  onChange={(checked) => update({ pluginDrift: checked })}
                  label="Drift plugin choice (solver/scheduler/guidance)"
                  info="Allow random solver, scheduler or guidance changes on supported backends. The chance per slot increases with jitter and rate."
                />
              </div>
              {pressure.pluginDrift && (
                <p className="text-[10px] text-zinc-500 dark:text-zinc-400 mt-1">
                  Solver, scheduler, or guidance may jump at low probability per slot (p = 0.1 x
                  jitter x rate).
                </p>
              )}
            </div>
          </div>
        </div>

        {/* ── Caption tag weight bars (full width below columns) ── */}
        {snapshot && Object.keys(snapshot.captionWeights).length > 0 && (
          <div className={`${sectionCls} max-w-4xl mx-auto mt-4`}>
            <div className={labelCls}>Caption tag weights (live)</div>
            <div className="grid grid-cols-1 min-[600px]:grid-cols-2 gap-1">
              {Object.entries(snapshot.captionWeights)
                .sort((a, b) => b[1] - a[1])
                .map(([tag, w]) => (
                  <TagWeightBar key={tag} tag={tag} weight={w} />
                ))}
            </div>
          </div>
        )}

        {/* Not playing notice */}
        {!sa.isPlaying && (
          <div className="max-w-4xl mx-auto mt-6 text-center text-sm text-zinc-500 dark:text-zinc-400">
            Start the stream above to enable drift. Pressure settings are saved and will apply when
            the stream starts.
          </div>
        )}
      </div>
    </div>
  );
}
