import { useQuery } from '@tanstack/react-query';
import { backendModelsOptions } from '@/queries/global-models/options';
import { QueryError } from '@/components/shared/feedback/QueryError';
// BackendModelsDropdown.tsx — model picker for backends whose model choice is
// ENGINE STATE rather than a per-request parameter.
//
// ACE passes model file names on every generate call, so its picker
// (ModelsDropdown.tsx) writes to globalParams and nothing is posted until you
// hit generate. MiniMax-Music3 is the opposite: the engine loads one quant of
// each role and holds it resident, so choosing a model is a POST that evicts
// the old weights. That difference — not the backend's name — is what this
// component keys off: it renders whenever the catalogue reports
// `selectable: true`, and renders whatever buckets it is handed.
//
// Buckets are backend-shaped by design (plan §2 principle 2): MM3 reports
// { lm, synth }, a future backend may report something else entirely. Nothing
// here hardcodes a bucket name beyond a label lookup with a sane fallback.

import React, { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { Download } from 'lucide-react';
import { useBackendStore } from '@/stores/backendStore';
import { useCapabilities } from '@/hooks/useCapabilities';
import { useGlobalParamsSlice } from '@/stores/globalParamsStore';
import { ModelManagerModal } from '@/components/model-manager/ModelManagerModal';
import { VariantModelSelect } from './ModelSelect';
import { splitModel } from '@/utils/format/modelLabels';
import type { Mm3DitRuntime } from './Mm3RendererRow';
import { Mm3RendererRow } from './Mm3RendererRow';
import { snapshotOptions } from '@/queries/cover-lyrics/reads';
import type { Yue2CoverReadiness } from '@/services/yue2CoverApi';
import {
  useSheetTranscriber,
  type SheetTranscriber,
} from '@/components/cover-studio/lyrics/sheetTranscriber';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { Toggle } from '@/components/shared/controls/Toggle';
import { formatBytes } from '@/utils/format/format';
import { isPresent } from '@/utils/guards';

/** The lead-sheet transcriber: SheetSage2 or SheetSage2-Refined, and Refined's
 *  modal keys. Stored on the server; covers, the AR sheet stage and labelling
 *  all use it. */
const Yue2SheetTranscriberRow: React.FC = () => {
  const { t } = useTranslation();
  const { choice, set: setSheetTranscriberChoice } = useSheetTranscriber();
  const { data: readiness } = useQuery(
    snapshotOptions<Yue2CoverReadiness>('cover', '/yue2-cover/readiness'),
  );
  const refinedInstalled = readiness?.refined === true;
  const refined = choice.transcriber === 'sheetsage2-refined';
  return (
    <div className="border-t border-zinc-200 dark:border-white/5 pt-3">
      <label htmlFor="yue2-sheet-transcriber">
        <ParamLabel
          label={t('globalBar.yue2SheetTranscriber', 'Lead-sheet transcriber')}
          info={t(
            'globalBar.yue2SheetTranscriberInfo',
            'Writes the ABC lead sheets that YuE2 covers follow, that the AR sheet stage trains on and that labelling saves beside each track. SheetSage2-Refined (anime-song) reads odd meters, slash chords and tension chords that SheetSage2 writes as 4/4 and plain triads. It needs SheetSage2 installed too: it reuses its encoder.',
          )}
          className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
          rootClassName="block mb-1.5"
        />
      </label>
      <StyledSelect<SheetTranscriber>
        id="yue2-sheet-transcriber"
        value={choice.transcriber}
        onChange={(v) => setSheetTranscriberChoice({ transcriber: v })}
        options={[
          { value: 'sheetsage2', label: 'SheetSage2' },
          {
            value: 'sheetsage2-refined',
            label: `SheetSage2-Refined${refinedInstalled ? '' : ' (not installed)'}`,
            disabled: !refinedInstalled && !refined,
          },
        ]}
        className="w-full"
      />
      {refined && (
        <Toggle
          className="mt-2"
          checked={choice.keyMode}
          onChange={(v) => setSheetTranscriberChoice({ keyMode: v })}
          label={t('globalBar.yue2SheetKeyMode', 'Keys with modes (dorian, mixolydian, ...)')}
        />
      )}
      {refined && !refinedInstalled && (
        <p className="text-[10px] text-amber-500 mt-1.5">
          {t(
            'globalBar.yue2SheetRefinedMissing',
            'Not installed: get yue2-sheetsage2-refined-f16 in Model Manager.',
          )}
        </p>
      )}
    </div>
  );
};

/** Friendly names for the buckets we know about. Unknown buckets fall back to
 *  their raw key rather than being hidden — a backend that grows a bucket
 *  should show up in the UI without a matching edit here. */
// YuE2 ConvRot LM types: 'convrot' (the 3B) or '<variant>-convrot'.
const isConvRot = (opt: string) => opt === 'convrot' || opt.endsWith('-convrot');
const convRotLabel = (opt: string): string | undefined =>
  !isConvRot(opt)
    ? undefined
    : opt === 'convrot'
      ? 'INT8 ConvRot (CUDA)'
      : `${opt.slice(0, -'-convrot'.length)} INT8 ConvRot (CUDA)`;

const BUCKET_LABELS: Record<string, string> = {
  lm: 'Language Model',
  synth: 'Synth / Flow Model',
  dit: 'Flow DiT',
  depth: 'Depth Decoder',
  cond: 'Condition Encoder',
  voc: 'Vocoder',
  vae: 'VAE Decoder',
  embedding: 'Text Encoder',
  variant: 'Model variant',
  global: 'Global language model',
  local: 'Local decoder',
  flow: 'Codec flow model',
  scalar_decoder: 'Waveform decoder',
  decoder: 'Audio decoder',
};

const MODEL_PARAM_KEYS = ['backendParams', 'setBackendParam'] as const;

export const BackendModelsDropdown: React.FC = () => {
  const { t } = useTranslation();
  const activeBackendId = useBackendStore((s) => s.activeBackendId);
  const {
    data: catalogue,
    isError,
    error,
    refetch,
  } = useQuery(backendModelsOptions(activeBackendId));
  const selectModels = useBackendStore((s) => s.selectModels);
  // Same path the Generation dropdown's old Renderer hint used to read
  // dit_runtime off of: the active backend's capability manifest (see the
  // `core.dit_runtime` passthrough in backends/minimax/index.ts capabilities()).
  const { capabilities } = useCapabilities();
  const ditRuntime = (capabilities?.core as { dit_runtime?: Mm3DitRuntime } | undefined)
    ?.dit_runtime;
  const { backendParams, setBackendParam } = useGlobalParamsSlice(MODEL_PARAM_KEYS) as {
    backendParams: Record<string, unknown> | undefined;
    setBackendParam: (key: string, v: unknown) => void;
  };
  // Unset = "TensorRT when available", which is what the server resolves too.
  const ditBackend =
    (backendParams?.mm3DitBackend as 'ggml' | 'tensorrt' | undefined) ??
    (ditRuntime?.available ? 'tensorrt' : 'ggml');

  const [busy, setBusy] = useState<string | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const [showModelManager, setShowModelManager] = useState(false);

  const buckets = Object.entries(catalogue?.buckets ?? {}).filter(([, opts]) => opts.length > 0);

  const onPick = async (bucket: string, value: string) => {
    if (!catalogue) return;
    setBusy(bucket);
    setNote(null);
    // Post the WHOLE selection, not just the changed bucket: the engine's
    // select-model contract is idempotent and takes both roles, so sending
    // the full picture avoids a partial state if two changes race.
    const selection: Record<string, string> = {};
    for (const [key] of Object.entries(catalogue.buckets)) {
      selection[key] = String(catalogue.defaults?.[key] ?? '');
    }
    selection[bucket] = value;

    const ok = await selectModels(selection, activeBackendId);
    setBusy(null);
    setNote(
      ok
        ? 'Switched — the next generation reloads weights (adds a warm-up).'
        : 'Could not switch model; the previous one is still loaded.',
    );
  };

  if (isError && !catalogue) {
    return <QueryError error={error} onRetry={() => void refetch()} />;
  }

  if (!catalogue) {
    return <p className="text-[11px] text-zinc-500">{t('globalBar.loadingModels', 'Loading models…')}</p>;
  }

  if (buckets.length === 0) {
    return (
      <div className="space-y-3">
        <p className="text-[11px] text-zinc-500 leading-relaxed">
          No model files found for this backend. Download them from the Model Manager.
        </p>
        <button
          onClick={() => setShowModelManager(true)}
          className="w-full px-3 py-2 rounded-xl bg-pink-500/10 border border-pink-500/20
                     text-sm text-pink-400 hover:bg-pink-500/20 hover:text-pink-300
                     transition-colors flex items-center justify-center gap-2"
        >
          <Download size={14} />
          Get Models
        </button>
        {showModelManager && <ModelManagerModal onClose={() => setShowModelManager(false)} />}
      </div>
    );
  }

  return (
    <div className="space-y-3">
      {isError && <QueryError error={error} onRetry={() => void refetch()} compact />}
      {buckets.map(([bucket, options]) => {
        const current = String(catalogue.defaults?.[bucket] ?? '');
        const meta = catalogue.meta?.[bucket] ?? {};
        return (
          <div key={bucket}>
            <label htmlFor={`backend-model-${bucket}`}>
              <ParamLabel
                label={t(`globalBar.modelBucket.${bucket}`, BUCKET_LABELS[bucket] ?? bucket)}
                info={t(
                  'globalBar.modelBucketInfo',
                  'Selects the weights for this component. Different quantizations trade memory use for precision. Incompatible files cannot be selected.',
                )}
                className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
                rootClassName="block mb-1.5"
              />
            </label>
            <VariantModelSelect
              id={`backend-model-${bucket}`}
              value={current}
              onChange={(v) => void onPick(bucket, v)}
              options={options}
              formatOf={(opt) =>
                activeBackendId === 'yue2' && bucket === 'lm' && isConvRot(opt)
                  ? 'safetensors'
                  : 'gguf'
              }
              // Short, fixed list — a filter box would be furniture.
              filterable={false}
              disabled={busy !== null || !catalogue.selectable}
              disabledReason={(opt) => meta[opt]?.disabledReason}
              formatLabel={(opt) =>
                `${convRotLabel(opt) ?? opt}${meta[opt]?.bytes ? ` — ${formatBytes(meta[opt].bytes)}` : ''}`
              }
              placeholder={busy === bucket ? 'Switching…' : 'Select model…'}
              variantLabel={(v) =>
                v === '' ? t('globalBar.standardVariant', 'Standard') : (convRotLabel(v) ?? v)
              }
              quantLabel={(opt) =>
                `${splitModel(opt).quant || (isConvRot(opt) ? 'INT8' : opt)}${meta[opt]?.bytes ? ` — ${formatBytes(meta[opt].bytes)}` : ''}`
              }
            />
            {meta[current]?.label && (
              <p className="text-[10px] text-zinc-500 mt-1.5 font-mono truncate">
                {meta[current].label}
              </p>
            )}
            {bucket === 'dit' && ditRuntime && (
              <Mm3RendererRow
                ditRuntime={ditRuntime}
                value={ditBackend}
                onChange={(v) => setBackendParam('mm3DitBackend', v)}
                precision={backendParams?.mm3DitPrecision === 'bf16' ? 'bf16' : 'fp8'}
                onPrecisionChange={(v) => setBackendParam('mm3DitPrecision', v)}
                onOpenModelManager={() => setShowModelManager(true)}
              />
            )}
          </div>
        );
      })}

      {activeBackendId === 'yue2' && <Yue2SheetTranscriberRow />}

      {note && <p className="text-[10px] text-zinc-500 leading-relaxed">{note}</p>}

      <div className="border-t border-zinc-200 dark:border-white/5 pt-3 mt-1">
        <button
          onClick={() => setShowModelManager(true)}
          className="w-full px-3 py-2 rounded-xl bg-pink-500/10 border border-pink-500/20
                     text-sm text-pink-400 hover:bg-pink-500/20 hover:text-pink-300
                     transition-colors flex items-center justify-center gap-2"
        >
          <Download size={14} />
          Get More Models
        </button>
      </div>

      {showModelManager && <ModelManagerModal onClose={() => setShowModelManager(false)} />}
    </div>
  );
};

/** Summary badge — the quant of each bucket currently in force. */
export const BackendModelsBadge: React.FC = () => {
  const catalogue = useBackendStore((s) => s.models[s.activeBackendId] ?? null);
  const parts = Object.keys(catalogue?.buckets ?? {})
    .map((k) => String(catalogue?.defaults?.[k] ?? ''))
    .filter(isPresent);
  return (
    <span className="text-[10px] text-zinc-500 font-mono truncate">
      {parts.length ? parts.join(' · ') : '—'}
    </span>
  );
};
