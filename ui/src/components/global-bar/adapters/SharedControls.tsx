// SharedControls.tsx — the controls that apply to whichever adapter is loaded:
// the simple-mode scale, the optional no-adapter reference render, the loading
// mode and what it costs in VRAM, Adapter VRAM, and basin re-base.
//
// Visibility is the point of this file. Adapter Scale exists only in simple
// mode (the stack has per-row scales). Merge VRAM exists only in merge mode.
// Adapter VRAM exists in the two runtime modes and also whenever timestep
// windows are set, because windows force runtime mode server-side.
import React from 'react';
import { useTranslation } from 'react-i18next';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { ParamSlider } from '../params/ParamSlider';
import { ADAPTER_PARAMS } from '../params/descriptors';
import { ModelSelect } from '../ModelSelect';
import { formatDitModel } from '@/utils/format/modelLabels';
import { paramReset, type GlobalParamsState } from '@/stores/globalParamsStore';

export interface SharedControlsProps {
  advanced: boolean;
  noAdapterRender: boolean;
  onNoAdapterRender: (value: boolean) => void;
  mode: GlobalParamsState['adapterMode'];
  onMode: (mode: GlobalParamsState['adapterMode']) => void;
  mergeLowVram: boolean;
  onMergeLowVram: (value: boolean) => void;
  runtimeQuant: GlobalParamsState['adapterRuntimeQuant'];
  onRuntimeQuant: (quant: GlobalParamsState['adapterRuntimeQuant']) => void;
  /** Runtime modes, or any stack row with a timestep window. */
  showQuant: boolean;
  rebaseSource: string;
  onRebaseSource: (source: string) => void;
  /** SafeTensors DiT models only — the nudge reads F32 weights. */
  rebaseOptions: string[];
}

export const SharedControls: React.FC<SharedControlsProps> = ({
  advanced,
  noAdapterRender,
  onNoAdapterRender,
  mode,
  onMode,
  mergeLowVram,
  onMergeLowVram,
  runtimeQuant,
  onRuntimeQuant,
  showQuant,
  rebaseSource,
  onRebaseSource,
  rebaseOptions,
}) => {
  const { t } = useTranslation();

  return (
    <>
      {/* Adapter Scale — simple mode only; the advanced stack has per-row scales */}
      {!advanced && <ParamSlider descriptor={ADAPTER_PARAMS.adapterScale} />}

      {/* No-adapter reference render — optional 3rd output per generation */}
      <div className="flex items-center justify-between gap-2 px-3 py-2 rounded-xl bg-zinc-100/50 dark:bg-zinc-800/50 border border-zinc-200 dark:border-white/5">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <ParamLabel
              label={t('adapter.noAdapterRender', 'No-adapter reference')}
              info={t(
                'adapter.noAdapterRenderHint',
                'Adds a raw 20-step render with the DiT adapter bypassed (LM adapter kept, no post-processing) — hear the song without the adapter via the playbar switch.',
              )}
              className="text-xs font-medium text-zinc-700 dark:text-zinc-300"
              onReset={paramReset('noAdapterRender')}
            />
            {noAdapterRender && (
              <span
                className="w-1.5 h-1.5 rounded-full bg-pink-400"
                data-tooltip="Reference render active"
              />
            )}
          </div>
        </div>
        <button
          type="button"
          role="switch"
          aria-checked={noAdapterRender}
          onClick={() => onNoAdapterRender(!noAdapterRender)}
          className={`relative w-9 h-5 rounded-full transition-colors flex-shrink-0 ${
            noAdapterRender ? 'bg-pink-500' : 'bg-zinc-300 dark:bg-zinc-700'
          }`}
        >
          <span
            className={`absolute top-0.5 left-0.5 w-4 h-4 rounded-full bg-white transition-transform ${
              noAdapterRender ? 'translate-x-4' : ''
            }`}
          />
        </button>
      </div>

      {/* Loading Mode */}
      <div>
        <ParamLabel
          label={t('adapter.loadingMode')}
          rootClassName="flex mb-1.5"
          className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
          info={
            mode === 'runtime_lowrank'
              ? 'Applies raw adapter factors per step instead of full deltas, the lowest VRAM option for LoRA and LoKr. DoRA magnitudes are skipped here unless Runtime DoRA magnitudes is on, which builds full-size deltas. Basin re-base still works.'
              : mode === 'runtime'
                ? 'Keeps base weights intact and applies the adapter per step. Same quality, slower inference, saves VRAM.'
                : 'Merges the adapter at F32 precision. Best quality and fast inference, but uses more VRAM during synthesis.'
          }
          onReset={paramReset('adapterMode')}
        />
        <div className="flex rounded-xl overflow-hidden border border-zinc-300 dark:border-white/10">
          <button
            type="button"
            onClick={() => onMode('merge')}
            className={`flex-1 px-2.5 py-1.5 text-xs font-medium transition-colors ${
              mode === 'merge'
                ? 'bg-amber-600 text-white'
                : 'bg-white dark:bg-zinc-900 text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300'
            }`}
          >
            Merge
          </button>
          <button
            type="button"
            onClick={() => onMode('runtime')}
            className={`flex-1 px-2.5 py-1.5 text-xs font-medium transition-colors ${
              mode === 'runtime'
                ? 'bg-pink-600 text-white'
                : 'bg-white dark:bg-zinc-900 text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300'
            }`}
          >
            Runtime ⚡
          </button>
          <button
            type="button"
            onClick={() => onMode('runtime_lowrank')}
            className={`flex-1 px-2.5 py-1.5 text-xs font-medium transition-colors ${
              mode === 'runtime_lowrank'
                ? 'bg-pink-500 text-white'
                : 'bg-white dark:bg-zinc-900 text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300'
            }`}
          >
            Low-Rank 🪶
          </button>
        </div>
      </div>

      {/* Merge VRAM — merge mode only (storage precision of the merged weights) */}
      {mode === 'merge' && (
        <div>
          <ParamLabel
            label={t('adapter.mergeVram', 'Merge VRAM')}
            rootClassName="flex mb-1.5"
            className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
            info="HQ keeps merged weights at F32, which grows a Q8 base by roughly 4x in VRAM. Low re-encodes them back to the base's native quant — base-model VRAM, one extra quantization round trip. FP4 bases always take the low path."
            onReset={paramReset('adapterMergeLowVram')}
          />
          <div className="flex rounded-xl overflow-hidden border border-zinc-300 dark:border-white/10">
            {(
              [
                {
                  v: false,
                  label: 'HQ',
                  sub: 'Merged weights stored as F32 (best quality, ~4× VRAM on a Q8 base)',
                },
                {
                  v: true,
                  label: 'Low ¼',
                  sub: "Merged weights re-encoded to the base's native quant",
                },
              ] as const
            ).map((opt) => (
              <button
                key={String(opt.v)}
                type="button"
                onClick={() => onMergeLowVram(opt.v)}
                data-tooltip={opt.sub}
                className={`flex-1 px-2.5 py-1.5 text-xs font-medium transition-colors ${
                  mergeLowVram === opt.v
                    ? 'bg-sky-600 text-white'
                    : 'bg-white dark:bg-zinc-900 text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Adapter Quantization — runtime modes (quantizes the in-VRAM full-size
          deltas; in Low-Rank mode that's the re-base correction + Conv1d fallbacks).
          Also shown when timestep windows are set: windows force runtime mode
          server-side, so this knob governs VRAM even from Merge/Low-Rank. */}
      {showQuant && (
        <div>
          <ParamLabel
            label={t('adapter.runtimeQuant', 'Adapter VRAM')}
            rootClassName="flex mb-1.5"
            className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
            info="Quantizes the runtime adapter deltas in VRAM; nothing is written to disk. Q8 halves and Q4 quarters the VRAM per adapter, which lets more stacked adapters fit. Small quality cost, and safe when the base model is already 4-bit (NVFP4)."
            onReset={paramReset('adapterRuntimeQuant')}
          />
          <div className="flex rounded-xl overflow-hidden border border-zinc-300 dark:border-white/10">
            {(
              [
                { v: 'bf16', label: 'Full', sub: 'BF16' },
                { v: 'q8_0', label: 'Q8 ½', sub: 'Q8_0' },
                { v: 'q4_0', label: 'Q4 ¼', sub: 'Q4_0' },
              ] as const
            ).map((opt) => (
              <button
                key={opt.v}
                type="button"
                onClick={() => onRuntimeQuant(opt.v)}
                data-tooltip={opt.sub}
                className={`flex-1 px-2.5 py-1.5 text-xs font-medium transition-colors ${
                  runtimeQuant === opt.v
                    ? 'bg-sky-600 text-white'
                    : 'bg-white dark:bg-zinc-900 text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Basin re-base (cross-base adapter support) — merge AND runtime modes
          (runtime folds the nudge into the delta sum; per-section masking skips it).
          Home base must be a SafeTensors model (nudge reads F32 weights), so
          the selector is filtered to safetensors DiT models only. */}
      <div className="rounded-xl bg-zinc-100/50 dark:bg-zinc-800/50 border border-zinc-200 dark:border-white/5 p-3 space-y-2">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <span className="text-[10px] font-semibold text-zinc-600 dark:text-zinc-400 uppercase tracking-wider">
              Basin Re-base
            </span>
            {rebaseSource && (
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" data-tooltip="Re-base active" />
            )}
          </div>
          {rebaseSource && (
            <button
              type="button"
              onClick={() => onRebaseSource('')}
              className="text-[10px] text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300 transition-colors"
            >
              Off
            </button>
          )}
        </div>
        <label className="block text-[10px] text-zinc-500">{t('adapter.homeBase', 'Adapter trained on (home base)')}</label>
        <ModelSelect
          id="rebase-source-select"
          value={rebaseSource}
          onChange={onRebaseSource}
          options={rebaseOptions}
          formatLabel={formatDitModel}
          placeholder="Off — apply adapter as-is"
        />
        {rebaseSource && <ParamSlider descriptor={ADAPTER_PARAMS.rebaseBeta} />}
      </div>
    </>
  );
};
