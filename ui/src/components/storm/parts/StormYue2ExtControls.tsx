import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { Toggle } from '@/components/shared/controls/Toggle';
import type { useStormPageState } from '../hooks/useStormPageState';

type State = ReturnType<typeof useStormPageState>;

export function StormYue2ExtControls({ sp }: { sp: State }) {
  const { isYue2, gpBackendParams, yue2Extensions, gpSetBackendParam } = sp;
  return (
    <>
                    {/* YuE2-specific controls */}
                    {isYue2 &&
                      (() => {
                        const bpVal = gpBackendParams;
                        const visibleExts = yue2Extensions.filter((e) => {
                          if (!e.visible_when) return true;
                          const current = String(bpVal[e.visible_when.key] ?? '');
                          return current === e.visible_when.equals;
                        });
                        // Primary sliders and dropdowns: ode_steps, nar_cache_ratio, solver, scheduler first
                        const PRIMARY_KEYS = [
                          'yue2OdeSteps',
                          'yue2NarCacheRatio',
                          'yue2NarSolver',
                          'yue2NarScheduler',
                        ];
                        const primaryExts = yue2Extensions.filter((e) =>
                          PRIMARY_KEYS.includes(e.key),
                        );
                        return (
                          <div className="space-y-2">
                            {primaryExts.map((e) => {
                              const val = bpVal[e.key];
                              const defVal = e.default ?? (e.type === 'slider' ? (e.min ?? 0) : '');
                              const current = val !== undefined ? val : defVal;
                              if (e.type === 'slider') {
                                return (
                                  <div key={e.key} className="flex items-center gap-2">
                                    <ParamLabel
                                      label={e.label}
                                      info={e.hint}
                                      className="text-[10px] text-zinc-500"
                                      rootClassName="w-20 shrink-0"
                                    />
                                    <input
                                      type="range"
                                      min={e.min}
                                      max={e.max}
                                      step={e.step}
                                      value={Number(current)}
                                      onChange={(ev) =>
                                        gpSetBackendParam(e.key, Number(ev.target.value))
                                      }
                                      className="flex-1 accent-pink-500 h-1"
                                    />
                                    <span className="text-[11px] text-zinc-700 dark:text-zinc-300 w-9 text-right tabular-nums">
                                      {Number(current).toFixed((e.step ?? 1) < 1 ? 2 : 0)}
                                    </span>
                                  </div>
                                );
                              }
                              if (e.type === 'select' && e.options) {
                                return (
                                  <div key={e.key} className="flex items-center gap-1.5">
                                    <ParamLabel
                                      label={e.label}
                                      info={e.hint}
                                      className="text-[10px] text-zinc-500"
                                      rootClassName="w-20 shrink-0"
                                    />
                                    <StyledSelect
                                      accent="pink"
                                      size="sm"
                                      value={String(current)}
                                      onChange={(v) => gpSetBackendParam(e.key, v)}
                                      options={e.options.map((o) => ({
                                        value: o.value,
                                        label: o.label,
                                      }))}
                                      className="flex-1 min-w-0"
                                    />
                                  </div>
                                );
                              }
                              return null;
                            })}
                            {/* Wasserstein / HT V3 conditional params */}
                            {visibleExts
                              .filter((e) => !PRIMARY_KEYS.includes(e.key))
                              .map((e) => {
                                const val = bpVal[e.key];
                                const defVal =
                                  e.default ??
                                  (e.type === 'slider'
                                    ? (e.min ?? 0)
                                    : e.type === 'toggle'
                                      ? false
                                      : '');
                                const current = val !== undefined ? val : defVal;
                                if (e.type === 'toggle') {
                                  return (
                                    <div key={e.key} className="flex items-center gap-2">
                                      <ParamLabel
                                        label={e.label}
                                        info={e.hint}
                                        className="text-[10px] text-zinc-500"
                                        rootClassName="w-20 shrink-0"
                                      />
                                      <Toggle
                                        accent="pink"
                                        size="sm"
                                        checked={Boolean(current)}
                                        onChange={(v) => gpSetBackendParam(e.key, v)}
                                        label=""
                                      />
                                    </div>
                                  );
                                }
                                if (e.type === 'slider') {
                                  return (
                                    <div key={e.key} className="flex items-center gap-2">
                                      <ParamLabel
                                        label={e.label}
                                        info={e.hint}
                                        className="text-[10px] text-zinc-500"
                                        rootClassName="w-20 shrink-0"
                                      />
                                      <input
                                        type="range"
                                        min={e.min}
                                        max={e.max}
                                        step={e.step}
                                        value={Number(current)}
                                        onChange={(ev) =>
                                          gpSetBackendParam(e.key, Number(ev.target.value))
                                        }
                                        className="flex-1 accent-pink-500 h-1"
                                      />
                                      <span className="text-[11px] text-zinc-700 dark:text-zinc-300 w-9 text-right tabular-nums">
                                        {Number(current).toFixed((e.step ?? 1) < 1 ? 2 : 0)}
                                      </span>
                                    </div>
                                  );
                                }
                                return null;
                              })}
                          </div>
                        );
                      })()}
    </>
  );
}
