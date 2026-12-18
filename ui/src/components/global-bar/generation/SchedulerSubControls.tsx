// SchedulerSubControls.tsx — the parameters of the parameterized schedules.
//
// Beta, Power and Composite encode their knobs in the scheduler string
// (`beta:0.50:0.70`), so they are not store fields and have no descriptor row:
// each panel parses the string, re-emits it on change, and resets by writing the
// string it started from. Split out of GenerationDropdown (items 6 and 72).
import React from 'react';
import { ChevronDown, RotateCcw } from 'lucide-react';
import { Slider } from '@/components/shared/controls/Slider';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { usePersistedState } from '@/hooks/usePersistedState';
import { usePluginRegistry } from '@/hooks/usePluginRegistry';
import { useGlobalParamsSlice } from '@/stores/globalParamsStore';
import { formatDecimal } from '@/utils/format/format';
import { accordionHeader } from '../accordionHeader';
import { selectClasses } from '../fieldStyles';

const SCHEDULER_KEYS = ['scheduler', 'setScheduler'] as const;

export const SchedulerSubControls: React.FC = () => {
  const gp = useGlobalParamsSlice(SCHEDULER_KEYS);
  const { registry } = usePluginRegistry();
  const [compositeOpen, setCompositeOpen] = usePersistedState('hs-genAccordion-composite', false);

  return (
    <>
      {/* ── Beta (Custom) Sub-Controls ── */}
      {gp.scheduler.startsWith('beta:') &&
        (() => {
          const parts = gp.scheduler.split(':');
          const alpha = parseFloat(parts[1] || '0.5');
          const betaParam = parseFloat(parts[2] || '0.7');
          const updateBeta = (a: number, b: number) => {
            gp.setScheduler(`beta:${formatDecimal(a, 2)}:${formatDecimal(b, 2)}`);
          };
          return (
            <div className="rounded-xl border border-teal-500/20 bg-teal-500/5 p-3 space-y-3 transition-all">
              <div className="flex items-center justify-between">
                <ParamLabel
                  label="Beta Distribution"
                  underline={false}
                  className="text-[10px] font-semibold text-teal-400 uppercase tracking-wider"
                  info="Lower alpha puts more density at the edges. Lower beta front-loads the schedule, favouring structure over detail."
                />
                <button
                  type="button"
                  onClick={() => updateBeta(0.5, 0.7)}
                  className="flex items-center gap-1 text-[10px] text-teal-400 hover:text-teal-300 transition-colors"
                >
                  <RotateCcw size={10} /> Reset
                </button>
              </div>
              <Slider
                label="Alpha (α)"
                value={alpha}
                onChange={(v) => updateBeta(v, betaParam)}
                min={0.1}
                max={2.0}
                step={0.05}
                showInput
                defaultValue={0.5}
                infoMeta="default 0.5 · range 0.1-2.0"
                info="Shape of the beta distribution used to space schedule steps. Lower values put more steps at the edges of the schedule (start and end); higher values spread them more evenly."
              />
              <Slider
                label="Beta (β)"
                value={betaParam}
                onChange={(v) => updateBeta(alpha, v)}
                min={0.1}
                max={2.0}
                step={0.05}
                showInput
                defaultValue={0.7}
                infoMeta="default 0.7 · range 0.1-2.0"
                info="Second shape parameter of the beta distribution. Lower values front-load the schedule toward structure; higher values shift steps toward the detail end."
              />
            </div>
          );
        })()}

      {/* ── Power Sub-Controls ── */}
      {gp.scheduler.startsWith('power:') &&
        (() => {
          const exponent = parseFloat(gp.scheduler.split(':')[1] || '2.0');
          return (
            <div className="rounded-xl border border-orange-500/20 bg-orange-500/5 p-3 space-y-3 transition-all">
              <div className="flex items-center justify-between">
                <ParamLabel
                  label="Power Law"
                  underline={false}
                  className="text-[10px] font-semibold text-orange-400 uppercase tracking-wider"
                  info="Above 1 front-loads the schedule (structure). At 1 it is linear. Below 1 it back-loads (detail)."
                />
                <button
                  type="button"
                  onClick={() => gp.setScheduler('power:2.00')}
                  className="flex items-center gap-1 text-[10px] text-orange-400 hover:text-orange-300 transition-colors"
                >
                  <RotateCcw size={10} /> Reset
                </button>
              </div>
              <Slider
                label="Exponent"
                value={exponent}
                onChange={(v) => gp.setScheduler(`power:${formatDecimal(v, 2)}`)}
                min={0.25}
                max={4.0}
                step={0.05}
                showInput
                defaultValue={2.0}
                infoMeta="default 2.0 · range 0.25-4.0"
                info="Exponent of the power-law schedule. Above 1 front-loads steps toward the noisy end, favouring structure; at 1 the schedule is linear; below 1 it back-loads toward the clean end, favouring detail."
              />
            </div>
          );
        })()}

      {/* ── Composite Sub-Controls (Accordion) ── */}
      {gp.scheduler.startsWith('composite') &&
        (() => {
          const parts = gp.scheduler.split(':');
          const schedulerPair = (parts[1] || 'bong_tangent+linear').split('+');
          const stageA = schedulerPair[0] || 'bong_tangent';
          const stageB = schedulerPair[1] || 'linear';
          const crossover = parseFloat(parts[2] || '0.5');
          const split = parseFloat(parts[3] || '0.5');
          const update = (a: string, b: string, c: number, s: number) => {
            gp.setScheduler(`composite:${a}+${b}:${formatDecimal(c, 2)}:${formatDecimal(s, 2)}`);
          };
          return (
            <div className="rounded-xl border border-purple-500/20 bg-purple-500/5 transition-all overflow-hidden">
              <div
                {...accordionHeader(compositeOpen, () => setCompositeOpen(!compositeOpen))}
                className="w-full flex items-center justify-between px-3 py-2 hover:bg-purple-500/5 transition-colors cursor-pointer"
              >
                <div className="flex items-center gap-2">
                  <ChevronDown
                    size={12}
                    className={`text-purple-400 transition-transform duration-200 ${compositeOpen ? 'rotate-180' : ''}`}
                  />
                  <span className="text-[10px] font-semibold text-purple-400 uppercase tracking-wider">
                    Composite (2-Stage)
                  </span>
                </div>
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    update('bong_tangent', 'linear', 0.5, 0.5);
                  }}
                  className="flex items-center gap-1 text-[10px] text-purple-400 hover:text-purple-300 transition-colors"
                >
                  <RotateCcw size={10} /> Reset
                </button>
              </div>
              {compositeOpen && (
                <div className="px-3 pb-3 space-y-3">
                  <div className="grid grid-cols-2 gap-3">
                    <div>
                      <ParamLabel
                        label="Stage A"
                        className="text-[10px] text-purple-400"
                        rootClassName="flex mb-1"
                        info="The scheduler that runs before the crossover point."
                        onReset={
                          stageA !== 'bong_tangent'
                            ? () => update('bong_tangent', stageB, crossover, split)
                            : undefined
                        }
                      />
                      <StyledSelect
                        accent="purple"
                        className={selectClasses}
                        value={stageA}
                        onChange={(v: string) => update(v, stageB, crossover, split)}
                        options={
                          registry.schedulers.length > 0
                            ? registry.schedulers.map((s) => ({ value: s.name, label: s.display }))
                            : [
                                { value: 'linear', label: 'Linear' },
                                { value: 'cosine', label: 'Cosine' },
                                { value: 'ddim_uniform', label: 'DDIM' },
                                { value: 'sgm_uniform', label: 'SGM' },
                                { value: 'bong_tangent', label: 'Tangent' },
                                { value: 'linear_quadratic', label: 'Lin-Quad' },
                              ]
                        }
                      />
                    </div>
                    <div>
                      <ParamLabel
                        label="Stage B"
                        className="text-[10px] text-purple-400"
                        rootClassName="flex mb-1"
                        info="The scheduler that runs after the crossover point."
                        onReset={
                          stageB !== 'linear'
                            ? () => update(stageA, 'linear', crossover, split)
                            : undefined
                        }
                      />
                      <StyledSelect
                        accent="purple"
                        className={selectClasses}
                        value={stageB}
                        onChange={(v: string) => update(stageA, v, crossover, split)}
                        options={
                          registry.schedulers.length > 0
                            ? registry.schedulers.map((s) => ({ value: s.name, label: s.display }))
                            : [
                                { value: 'linear', label: 'Linear' },
                                { value: 'cosine', label: 'Cosine' },
                                { value: 'ddim_uniform', label: 'DDIM' },
                                { value: 'sgm_uniform', label: 'SGM' },
                                { value: 'bong_tangent', label: 'Tangent' },
                                { value: 'linear_quadratic', label: 'Lin-Quad' },
                              ]
                        }
                      />
                    </div>
                  </div>
                  <Slider
                    label="Crossover"
                    value={crossover}
                    onChange={(v) => update(stageA, stageB, v, split)}
                    min={0.1}
                    max={0.9}
                    step={0.05}
                    showInput
                    defaultValue={0.5}
                    infoMeta="default 0.5 · range 0.1-0.9"
                    info="How gradually the schedule blends from Stage A to Stage B around the split point. Lower is a harder cut; higher blends more steps between the two schedulers."
                  />
                  <Slider
                    label="Split"
                    value={split}
                    onChange={(v) => update(stageA, stageB, crossover, v)}
                    min={0.1}
                    max={0.9}
                    step={0.05}
                    showInput
                    defaultValue={0.5}
                    infoMeta="default 0.5 · range 0.1-0.9"
                    info="Where in the step sequence the schedule crosses from Stage A to Stage B, as a fraction of the total steps."
                  />
                </div>
              )}
            </div>
          );
        })()}
    </>
  );
};
