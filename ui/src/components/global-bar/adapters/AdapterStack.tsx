// AdapterStack.tsx — advanced mode: the selected stack, its per-adapter rows,
// the Sum/Blend choice, the timestep windows and the per-section hint.
//
// Sum/Blend only exists with two or more adapters: one adapter has a plain
// "Strength". Windows are shown as % of denoising while the store keeps
// flow-matching t, so the conversion goes through the callbacks this component
// is given rather than being repeated here.
import React from 'react';
import { useTranslation } from 'react-i18next';
import { Tag, X } from 'lucide-react';
import { Slider } from '@/components/shared/controls/Slider';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { paramReset } from '@/stores/globalParamsStore';
import { ParamSlider } from '../params/ParamSlider';
import { ADAPTER_PARAMS } from '../params/descriptors';
import type { StackEntry } from './adapterMath';

interface TriggerInfo {
  words: string;
  useFilename: boolean;
  placement: string;
}

export interface AdapterStackProps {
  stack: StackEntry[];
  multiStack: boolean;
  isBlend: boolean;
  onSetMode: (mode: 'sum' | 'blend') => void;
  onSetScale: (path: string, value: number) => void;
  onToggle: (path: string) => void;
  onClearAll: () => void;
  onSetWindow: (path: string, startPct: number, endPct: number) => void;
  winStartPct: (entry: { stepEnd?: number }) => number;
  winEndPct: (entry: { stepStart?: number }) => number;
  hasWindows: boolean;
  fileLabel: (path: string) => string;
  effectiveScale: (weight: number) => number;
  trigger: TriggerInfo;
}

export const AdapterStack: React.FC<AdapterStackProps> = ({
  stack,
  multiStack,
  isBlend,
  onSetMode,
  onSetScale,
  onToggle,
  onClearAll,
  onSetWindow,
  winStartPct,
  winEndPct,
  hasWindows,
  fileLabel,
  effectiveScale,
  trigger,
}) => {
  const { t } = useTranslation();
  if (stack.length === 0) return null;

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between">
        <span className="text-[10px] font-semibold text-zinc-600 dark:text-zinc-400 uppercase tracking-wider">
          {t('adapter.adapterStack', 'Adapter Stack')} ({stack.length})
        </span>
        <button
          type="button"
          onClick={onClearAll}
          className="text-[10px] text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300 transition-colors"
        >
          {t('adapter.clearAll', 'Clear all')}
        </button>
      </div>

      {/* Sum / Blend toggle — only meaningful with 2+ adapters */}
      {multiStack && (
        <>
          <ParamLabel
            label="Stack Mode"
            rootClassName="flex"
            className="text-[10px] font-semibold text-zinc-500 uppercase tracking-wider"
            info={
              isBlend
                ? 'Per-adapter sliders are relative weights; effective scales are normalised so they sum to the combined strength below. Total strength stays constant as you add adapters.'
                : 'Per-adapter sliders are absolute scales, summed directly. The total can exceed 1 to deliberately over-drive the stack.'
            }
            onReset={paramReset('adapterStackMode')}
          />
          <div className="flex rounded-xl overflow-hidden border border-zinc-300 dark:border-white/10">
            <button
              type="button"
              onClick={() => onSetMode('blend')}
              className={`flex-1 px-2.5 py-1.5 text-xs font-medium transition-colors ${
                isBlend
                  ? 'bg-emerald-600 text-white'
                  : 'bg-white dark:bg-zinc-900 text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300'
              }`}
            >
              Blend
            </button>
            <button
              type="button"
              onClick={() => onSetMode('sum')}
              className={`flex-1 px-2.5 py-1.5 text-xs font-medium transition-colors ${
                !isBlend
                  ? 'bg-amber-600 text-white'
                  : 'bg-white dark:bg-zinc-900 text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300'
              }`}
            >
              Sum
            </button>
          </div>

          {/* Combined strength budget (blend mode only) */}
          {isBlend && (
            <ParamSlider
              descriptor={ADAPTER_PARAMS.adapterStackBudget}
              label={t('adapter.combinedStrength', 'Combined Strength (Σ)')}
            />
          )}
        </>
      )}

      {stack.map((entry, i) => (
        <div
          key={entry.path}
          className="px-3 py-2 rounded-xl bg-emerald-500/10 border border-emerald-500/20 space-y-1.5"
        >
          <div className="flex items-center gap-2">
            <span className="text-[10px] text-zinc-500 flex-shrink-0">{i + 1}.</span>
            <span
              className="text-xs text-emerald-400 font-medium truncate flex-1"
              data-tooltip={entry.path}
            >
              {fileLabel(entry.path)}
            </span>
            {multiStack && isBlend && (
              <ParamLabel
                label={t('adapter.effectiveScale', 'Effective scale')}
                info={t(
                  'adapter.effectiveScaleInfo',
                  'The scale actually sent to the engine after group scaling and blend mode.',
                )}
              >
                <span className="text-[10px] text-zinc-500 font-mono flex-shrink-0">
                  → {effectiveScale(entry.scale).toFixed(3)}
                </span>
              </ParamLabel>
            )}
            <button
              onClick={() => onToggle(entry.path)}
              className="text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300 transition-colors flex-shrink-0"
              aria-label={t('adapter.deselectAdapter')} data-tooltip={t('adapter.deselectAdapter')}
            >
              <X size={12} />
            </button>
          </div>
          <Slider
            label={
              !multiStack
                ? t('adapter.strength', 'Strength')
                : isBlend
                  ? t('adapter.weight', 'Weight')
                  : t('adapter.adapterScale', 'Adapter Scale')
            }
            value={entry.scale}
            onChange={(v) => onSetScale(entry.path, v)}
            min={0}
            max={4}
            step={0.05}
            showInput
          />
          {/* Timestep window (interval experts): which slice of denoising this
              adapter is active in. 0% = first step (structure), 100% = last
              (texture/detail). Any non-full window forces runtime mode. */}
          <div
            className="flex items-center gap-1.5"
            data-tooltip={t(
              'adapter.timestepWindowHint',
              'Active slice of the denoising process. Early steps shape structure/rhythm, late steps shape timbre/detail. Windows crossfade where adapters meet. Forces runtime mode.',
            )}
          >
            <span className="text-[10px] text-zinc-500 flex-shrink-0">
              {t('adapter.timestepWindow', 'Active phase')}
            </span>
            <input
              type="number"
              min={0}
              max={100}
              step={5}
              value={winStartPct(entry)}
              onChange={(e) => onSetWindow(entry.path, Number(e.target.value), winEndPct(entry))}
              className="w-12 px-1 py-0.5 text-[10px] text-right rounded bg-white dark:bg-black/30 border border-zinc-200 dark:border-white/10 text-zinc-700 dark:text-zinc-300"
            />
            <span className="text-[10px] text-zinc-500">–</span>
            <input
              type="number"
              min={0}
              max={100}
              step={5}
              value={winEndPct(entry)}
              onChange={(e) => onSetWindow(entry.path, winStartPct(entry), Number(e.target.value))}
              className="w-12 px-1 py-0.5 text-[10px] text-right rounded bg-white dark:bg-black/30 border border-zinc-200 dark:border-white/10 text-zinc-700 dark:text-zinc-300"
            />
            <span className="text-[10px] text-zinc-500">%</span>
            {(entry.stepStart !== undefined || entry.stepEnd !== undefined) && (
              <button
                type="button"
                onClick={() => onSetWindow(entry.path, 0, 100)}
                className="text-[10px] text-amber-400/80 hover:text-amber-300 flex-shrink-0"
                data-tooltip={t('adapter.timestepWindowReset', 'Reset to always active')}
              >
                ⏱ {t('adapter.timestepWindowClear', 'clear')}
              </button>
            )}
          </div>
        </div>
      ))}

      {hasWindows && (
        <div className="px-2.5 py-1.5 rounded-lg bg-amber-500/10 border border-amber-500/20">
          <p className="text-[10px] text-amber-400/90 leading-relaxed m-0">
            {t(
              'adapter.timestepWindowVram',
              'Timestep windows force Runtime mode: each adapter holds its own full-size deltas in VRAM. Set Adapter VRAM below to Q8 ½ or Q4 ¼ to keep this affordable.',
            )}
          </p>
        </div>
      )}

      {trigger.useFilename && trigger.words && (
        <div className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-pink-500/10 border border-pink-500/20">
          <Tag size={10} className="text-pink-400 flex-shrink-0" />
          <span className="text-[10px] text-pink-400 font-medium">{trigger.words}</span>
          <span className="text-[10px] text-zinc-500">({trigger.placement})</span>
        </div>
      )}

      {/* Per-section masking hint (2+ adapters) */}
      {multiStack && (
        <div className="px-2.5 py-2 rounded-lg bg-sky-500/5 border border-sky-500/15 space-y-1">
          <ParamLabel
            label="Per-section influence"
            underline={false}
            className="text-[10px] font-semibold text-sky-300/80 uppercase tracking-wider"
            info="Vary each adapter by lyric section — add a directive after a section header, keyed by trigger word. Forces runtime mode."
          />
          <pre className="text-[9px] text-zinc-400 font-mono whitespace-pre-wrap leading-snug bg-black/20 rounded p-1.5 m-0">{`[Verse]{${trigger.words
            .split(', ')
            .map((w, i) => `${w}=${i === 0 ? '1' : '0'}`)
            .join('; ')}}
[Chorus]{${trigger.words
            .split(', ')
            .map((w, i) => `${w}=${i === 0 ? '0' : '1'}`)
            .join('; ')}}`}</pre>

          <div className="pt-1 space-y-2">
            <ParamSlider descriptor={ADAPTER_PARAMS.adapterSectionAlignAt} />
            <p className="text-[9px] text-zinc-500 leading-relaxed -mt-1">
              When section boundaries snap to the model's real timing. Earlier locks section
              identity sooner (less first-adapter bias); too early = fuzzier boundaries.
            </p>
          </div>
        </div>
      )}
    </div>
  );
};
