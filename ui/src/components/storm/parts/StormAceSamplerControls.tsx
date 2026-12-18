import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { formatDecimal } from '@/utils/format/format';
import type { useStormPageState } from '../hooks/useStormPageState';

type State = ReturnType<typeof useStormPageState>;

export function StormAceSamplerControls({ sp }: { sp: State }) {
  const {
    isYue2, isSa3, activeSolverParams, activeSolverKey, stiffnessThreshold, setStiffnessThreshold,
    lookBackLambda, setLookBackLambda, lookBackSnrPower, setLookBackSnrPower, cacheDepth,
    setCacheDepth, extraSolverParams, setExtraSolverParams, sa, rkOrder, setRkOrder, cacheRatio,
    setCacheRatio, cfgCutoffRatio, setCfgCutoffRatio, lssStrength, setLssStrength, liveInferMethod,
    setLiveInferMethod, pluginRegistry, liveScheduler, setLiveScheduler, liveGuidanceMode,
    setLiveGuidanceMode, activeSchedulerParams, extraSchedulerParams, setExtraSchedulerParams,
    activeGuiderParams, extraGuiderParams, setExtraGuiderParams,
  } = sp;
  return (
    <>
                    {/* ACE-only sampler controls */}
                    {!isYue2 && !isSa3 && (
                      <>
                        {activeSolverParams.map((s) => {
                          const isStormParam = activeSolverKey === 'storm';
                          const stormSetters: Record<string, (v: number) => void> = {
                            stiffness_threshold: setStiffnessThreshold,
                            look_back_lambda: setLookBackLambda,
                            look_back_snr_power: setLookBackSnrPower,
                            cache_depth: setCacheDepth,
                          };
                          const stormVals: Record<string, number> = {
                            stiffness_threshold: stiffnessThreshold,
                            look_back_lambda: lookBackLambda,
                            look_back_snr_power: lookBackSnrPower,
                            cache_depth: cacheDepth,
                          };
                          const val = isStormParam
                            ? (stormVals[s.key] ?? s.default)
                            : (extraSolverParams[s.key] ?? s.default);
                          const setVal = (v: number) => {
                            if (isStormParam && stormSetters[s.key]) stormSetters[s.key](v);
                            else setExtraSolverParams((p) => ({ ...p, [s.key]: v }));
                            if (sa.isPlaying) sa.sendControl('plugin_params', { [s.key]: v });
                          };
                          return (
                            <div key={s.key} className="flex items-center gap-2">
                              <ParamLabel
                                label={s.label}
                                info={s.title}
                                meta={s.meta}
                                className="text-[10px] text-zinc-500"
                                rootClassName="w-20 shrink-0"
                                onReset={val !== s.default ? () => setVal(s.default) : undefined}
                              />
                              <input
                                type="range"
                                min={s.min}
                                max={s.max}
                                step={s.step}
                                value={val}
                                onChange={(e) => setVal(Number(e.target.value))}
                                className="flex-1 accent-pink-500 h-1"
                              />
                              <span
                                className={`text-[11px] w-9 text-right tabular-nums ${s.color}`}
                              >
                                {s.fmt(val)}
                              </span>
                            </div>
                          );
                        })}
                        {activeSolverKey === null && (
                          <p className="text-[10px] text-zinc-500 dark:text-zinc-600 py-1">
                            No extra params for this solver.
                          </p>
                        )}
                        {/* Precision */}
                        <div className="flex items-center gap-2">
                          <ParamLabel
                            label="Precision"
                            className="text-[10px] text-zinc-500"
                            rootClassName="w-20 shrink-0"
                            info="RK solver order (auto, 2 to 5). Auto ramps up as the STORM cache fills. Applies from the next Start, not live."
                            onReset={rkOrder !== 'auto' ? () => setRkOrder('auto') : undefined}
                          />
                          <div className="flex gap-0.5 flex-1">
                            {['auto', '2', '3', '4', '5'].map((o) => (
                              <button
                                key={o}
                                onClick={() => setRkOrder(o)}
                                className={`flex-1 text-[9px] py-0.5 rounded font-medium transition-colors ${rkOrder === o ? 'bg-pink-600 text-white' : 'bg-zinc-100 dark:bg-zinc-800 text-zinc-500 hover:bg-zinc-200 dark:hover:bg-zinc-700 hover:text-zinc-900 dark:hover:text-zinc-300'}`}
                              >
                                {o === 'auto' ? 'auto' : `RK${o}`}
                              </button>
                            ))}
                          </div>
                        </div>
                        {/* C++ params divider */}
                        <div className="border-t border-zinc-200 dark:border-zinc-800/60 pt-2 space-y-2">
                          {[
                            {
                              label: 'Cache Ratio',
                              min: 0,
                              max: 0.9,
                              step: 0.05,
                              val: cacheRatio,
                              set: setCacheRatio,
                              default: 0,
                              fmt: (v: number) => (v > 0 ? v.toFixed(2) : 'off'),
                              title: 'Skip redundant DiT steps. 0=off. Restart to apply.',
                            },
                            {
                              label: 'CFG Cutoff',
                              min: 0.1,
                              max: 1.0,
                              step: 0.05,
                              val: cfgCutoffRatio,
                              set: setCfgCutoffRatio,
                              default: 1.0,
                              fmt: (v: number) => (v < 1 ? v.toFixed(2) : 'off'),
                              title:
                                'Skip unconditional pass after ratio. 1.0=off. Restart to apply.',
                            },
                          ].map((s) => (
                            <div key={s.label} className="flex items-center gap-2">
                              <ParamLabel
                                label={s.label}
                                info={s.title}
                                className="text-[10px] text-zinc-500"
                                rootClassName="w-20 shrink-0"
                                onReset={s.val !== s.default ? () => s.set(s.default) : undefined}
                              />
                              <input
                                type="range"
                                min={s.min}
                                max={s.max}
                                step={s.step}
                                value={s.val}
                                onChange={(e) => s.set(Number(e.target.value))}
                                className="flex-1 accent-pink-500 h-1"
                              />
                              <span className="text-[11px] text-zinc-700 dark:text-zinc-300 w-9 text-right tabular-nums">
                                {s.fmt(s.val)}
                              </span>
                            </div>
                          ))}
                          <div className="flex items-center gap-2">
                            <ParamLabel
                              label="LSS"
                              className="text-[10px] text-zinc-500"
                              rootClassName="w-20 shrink-0"
                              info="Latent self-similarity strength, live-adjustable while streaming."
                              onReset={
                                lssStrength !== 0.65
                                  ? () => {
                                      setLssStrength(0.65);
                                      if (sa.isPlaying) sa.sendControl('lss_strength', 0.65);
                                    }
                                  : undefined
                              }
                            />
                            <input
                              type="range"
                              min={0}
                              max={1}
                              step={0.05}
                              value={lssStrength}
                              onChange={(e) => {
                                const v = Number(e.target.value);
                                setLssStrength(v);
                                if (sa.isPlaying) sa.sendControl('lss_strength', v);
                              }}
                              className="flex-1 accent-pink-500 h-1"
                            />
                            <span className="text-[11px] text-zinc-700 dark:text-zinc-300 w-9 text-right tabular-nums">
                              {formatDecimal(lssStrength, 2)}
                            </span>
                          </div>
                        </div>
                        {(cacheRatio > 0 || cfgCutoffRatio < 1.0) && !sa.isPlaying && (
                          <p className="text-[8px] text-amber-600 dark:text-amber-500/70">
                            Cache Ratio / CFG Cutoff apply on next Start
                          </p>
                        )}
                        {/* Solver / Scheduler / Guider */}
                        <div className="border-t border-zinc-200 dark:border-zinc-800/60 pt-2 space-y-1.5">
                          {[
                            {
                              label: 'Solver',
                              val: liveInferMethod,
                              set: setLiveInferMethod,
                              ctrlKey: 'infer_method',
                              opts: pluginRegistry.solvers,
                            },
                            {
                              label: 'Scheduler',
                              val: liveScheduler,
                              set: setLiveScheduler,
                              ctrlKey: 'scheduler',
                              opts: pluginRegistry.schedulers,
                            },
                            {
                              label: 'Guider',
                              val: liveGuidanceMode,
                              set: setLiveGuidanceMode,
                              ctrlKey: 'guidance_mode',
                              opts: pluginRegistry.guidance,
                            },
                          ].map((row) => (
                            <div key={row.label} className="flex items-center gap-1.5">
                              <ParamLabel
                                label={row.label}
                                className="text-[10px] text-zinc-500"
                                rootClassName="w-14 shrink-0"
                                info={`Overrides the stream's solver, noise scheduler or guidance mode. "— inherit global —" uses whatever is set in the global bar. Changing this while a stream plays sends the change live.`}
                              />
                              <StyledSelect
                                accent="pink"
                                size="sm"
                                value={row.val}
                                onChange={(v) => {
                                  row.set(v);
                                  if (sa.isPlaying && v) sa.sendControl(row.ctrlKey, v);
                                }}
                                title={row.val || '— inherit global —'}
                                options={[
                                  { value: '', label: '— inherit global —' },
                                  ...row.opts.map((p) => ({ value: p.name, label: p.display })),
                                ]}
                                className="flex-1 min-w-0"
                              />
                              {sa.isPlaying && row.val && (
                                <span className="text-[8px] text-pink-400 shrink-0">live</span>
                              )}
                            </div>
                          ))}
                        </div>
                        {/* Scheduler params */}
                        {activeSchedulerParams.length > 0 && (
                          <div className="border-t border-zinc-200 dark:border-zinc-800/60 pt-2 space-y-2">
                            <span className="text-[9px] text-zinc-600 uppercase tracking-wider">
                              Scheduler params
                            </span>
                            {activeSchedulerParams.map((s) => (
                              <div key={s.key} className="flex items-center gap-2">
                                <ParamLabel
                                  label={s.label}
                                  info={s.title}
                                  meta={s.meta}
                                  className="text-[10px] text-zinc-500"
                                  rootClassName="w-20 shrink-0"
                                  onReset={
                                    s.default !== undefined &&
                                    extraSchedulerParams[s.key] !== undefined &&
                                    extraSchedulerParams[s.key] !== s.default
                                      ? () => {
                                          const d = s.default as number | string;
                                          setExtraSchedulerParams((p) => ({ ...p, [s.key]: d }));
                                          if (sa.isPlaying)
                                            sa.sendControl('plugin_params', { [s.key]: d });
                                        }
                                      : undefined
                                  }
                                />
                                {s.type === 'select' ? (
                                  <StyledSelect
                                    accent="pink"
                                    size="sm"
                                    value={String(extraSchedulerParams[s.key] ?? s.default)}
                                    onChange={(v) => {
                                      setExtraSchedulerParams((p) => ({ ...p, [s.key]: v }));
                                      if (sa.isPlaying)
                                        sa.sendControl('plugin_params', { [s.key]: v });
                                    }}
                                    options={(s.options ?? []).map((o) => ({
                                      value: o.value,
                                      label: o.label,
                                    }))}
                                    className="flex-1 min-w-0"
                                  />
                                ) : (
                                  <>
                                    <input
                                      type="range"
                                      min={s.min}
                                      max={s.max}
                                      step={s.step}
                                      value={Number(extraSchedulerParams[s.key] ?? s.default)}
                                      onChange={(e) => {
                                        const v = Number(e.target.value);
                                        setExtraSchedulerParams((p) => ({ ...p, [s.key]: v }));
                                        if (sa.isPlaying)
                                          sa.sendControl('plugin_params', { [s.key]: v });
                                      }}
                                      className="flex-1 accent-pink-500 h-1"
                                    />
                                    <span
                                      className={`text-[11px] w-9 text-right tabular-nums ${s.color}`}
                                    >
                                      {(s.fmt ?? String)(
                                        Number(extraSchedulerParams[s.key] ?? s.default),
                                      )}
                                    </span>
                                  </>
                                )}
                              </div>
                            ))}
                          </div>
                        )}
                        {/* Guider params */}
                        {activeGuiderParams.length > 0 && (
                          <div className="border-t border-zinc-200 dark:border-zinc-800/60 pt-2 space-y-2">
                            <span className="text-[9px] text-zinc-600 uppercase tracking-wider">
                              Guider params
                            </span>
                            {activeGuiderParams.map((s) => (
                              <div key={s.key} className="flex items-center gap-2">
                                <ParamLabel
                                  label={s.label}
                                  info={s.title}
                                  meta={s.meta}
                                  className="text-[10px] text-zinc-500"
                                  rootClassName="w-20 shrink-0"
                                  onReset={
                                    s.default !== undefined &&
                                    extraGuiderParams[s.key] !== undefined &&
                                    extraGuiderParams[s.key] !== s.default
                                      ? () => {
                                          const d = s.default as number | string;
                                          setExtraGuiderParams((p) => ({ ...p, [s.key]: d }));
                                          if (sa.isPlaying)
                                            sa.sendControl('plugin_params', { [s.key]: d });
                                        }
                                      : undefined
                                  }
                                />
                                {s.type === 'select' ? (
                                  <StyledSelect
                                    accent="pink"
                                    size="sm"
                                    value={String(extraGuiderParams[s.key] ?? s.default)}
                                    onChange={(v) => {
                                      setExtraGuiderParams((p) => ({ ...p, [s.key]: v }));
                                      if (sa.isPlaying)
                                        sa.sendControl('plugin_params', { [s.key]: v });
                                    }}
                                    options={(s.options ?? []).map((o) => ({
                                      value: o.value,
                                      label: o.label,
                                    }))}
                                    className="flex-1 min-w-0"
                                  />
                                ) : (
                                  <>
                                    <input
                                      type="range"
                                      min={s.min}
                                      max={s.max}
                                      step={s.step}
                                      value={Number(extraGuiderParams[s.key] ?? s.default)}
                                      onChange={(e) => {
                                        const v = Number(e.target.value);
                                        setExtraGuiderParams((p) => ({ ...p, [s.key]: v }));
                                        if (sa.isPlaying)
                                          sa.sendControl('plugin_params', { [s.key]: v });
                                      }}
                                      className="flex-1 accent-pink-500 h-1"
                                    />
                                    <span
                                      className={`text-[11px] w-9 text-right tabular-nums ${s.color}`}
                                    >
                                      {(s.fmt ?? String)(
                                        Number(extraGuiderParams[s.key] ?? s.default),
                                      )}
                                    </span>
                                  </>
                                )}
                              </div>
                            ))}
                          </div>
                        )}
                      </>
                    )}
    </>
  );
}
