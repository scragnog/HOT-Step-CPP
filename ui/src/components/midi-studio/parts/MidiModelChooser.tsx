import { CheckCircle2, Download, Loader2 } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { Toggle } from '@/components/shared/controls/Toggle';
import { formatDecimal } from '@/utils/format/format';
import {
  BEAT_MODEL,
  type MidiModel,
  type MidiStudioStatus,
} from '@/services/midiStudioApi';
import { MidiProgramSelect } from '../MidiTrackControls';
import { MODEL_INFO } from '../modelInfo';

interface Props {
  model: MidiModel;
  onModelChange: (model: MidiModel) => void;
  status?: MidiStudioStatus;
  onDownload: (model: MidiModel | typeof BEAT_MODEL) => void;
  repair: boolean;
  onRepairChange: (repair: boolean) => void;
  electricGuitarProgram: number;
  onElectricGuitarProgramChange: (program: number) => void;
  speculative: boolean;
  onSpeculativeChange: (speculative: boolean) => void;
}

/** The model picker, its weight downloads and the per-model tuning switches. */
export function MidiModelChooser({
  model,
  onModelChange,
  status,
  onDownload,
  repair,
  onRepairChange,
  electricGuitarProgram,
  onElectricGuitarProgramChange,
  speculative,
  onSpeculativeChange,
}: Props) {
  const { t } = useTranslation();
  const beatState = status?.models?.[BEAT_MODEL];
  const fmtGB = (b: number) => `${formatDecimal(b / 1e9, 2)} GB`;

  return (
    <div className="mt-4">
      <div className="text-xs font-medium text-zinc-500 dark:text-zinc-400 mb-2">
        {t('midiStudio.model')}
      </div>
      <div className="grid grid-cols-2 gap-2">
        {MODEL_INFO.map((mi) => {
          const ms = status?.models?.[mi.id];
          const pct =
            ms?.downloading && ms.totalBytes > 0
              ? Math.round((100 * ms.receivedBytes) / ms.totalBytes)
              : 0;
          return (
            <div
              key={mi.id}
              onClick={() => onModelChange(mi.id)}
              className={`px-3 py-2 rounded-lg text-xs border cursor-pointer transition-colors min-w-0 ${
                model === mi.id
                  ? 'border-pink-500/60 bg-pink-500/10 text-pink-600 dark:text-pink-300'
                  : 'border-zinc-200 dark:border-white/10 text-zinc-600 dark:text-zinc-400 hover:border-zinc-300 dark:hover:border-white/20'
              }`}
            >
              <span className="font-semibold capitalize">{mi.id}</span>
              <span className="opacity-60 ml-1.5">{mi.params}</span>
              <span className="block text-[10px] opacity-60 mt-0.5">
                {t(`midiStudio.model_${mi.id}`)}
              </span>
              {ms?.downloaded ? (
                <span className="flex items-center gap-1 text-[10px] text-emerald-600 dark:text-emerald-400 mt-1">
                  <CheckCircle2 size={10} /> {t('midiStudio.modelReady')} (
                  {fmtGB(ms.sizeBytes)})
                </span>
              ) : ms?.downloading ? (
                <span className="block mt-1">
                  <span className="flex items-center gap-1 text-[10px] text-pink-500">
                    <Loader2 size={10} className="animate-spin" />
                    {t('midiStudio.downloading')} {pct}% ({fmtGB(ms.receivedBytes)}
                    {ms.totalBytes ? ` / ${fmtGB(ms.totalBytes)}` : ''})
                  </span>
                  <span className="block h-1 mt-1 rounded bg-zinc-200 dark:bg-white/10 overflow-hidden">
                    <span
                      className="block h-full bg-pink-500 transition-all"
                      style={{ width: `${pct}%` }}
                    />
                  </span>
                </span>
              ) : (
                <button
                  onClick={(e) => {
                    e.stopPropagation();
                    onDownload(mi.id);
                  }}
                  className="flex items-center gap-1 text-[10px] text-pink-600 dark:text-pink-400 hover:underline mt-1"
                >
                  <Download size={10} /> {t('midiStudio.downloadModel')}
                </button>
              )}
              {ms?.error && !ms.downloading && (
                <span className="block text-[10px] text-red-500 dark:text-red-400 mt-1 max-w-[200px]">
                  {ms.gated ? t('midiStudio.gatedHint') + ' ' : ''}
                  {ms.error.slice(0, 120)}
                </span>
              )}
            </div>
          );
        })}
      </div>
      <p className="text-[11px] text-zinc-400 dark:text-zinc-500 mt-2">
        {t(model === 'dettato' ? 'midiStudio.firstRunNoteDettato' : 'midiStudio.firstRunNote')}
      </p>

      {/* Beat This!: optional, gives the MIDI tempo, time signature and bar lines */}
      <div className="mt-3 flex items-center gap-2 flex-wrap text-xs">
        <ParamLabel label={t('midiStudio.tempoModel')} info={t('midiStudio.tempoModelInfo')} />
        {beatState?.downloaded ? (
          <span className="flex items-center gap-1 text-[11px] text-emerald-600 dark:text-emerald-400">
            <CheckCircle2 size={11} /> {t('midiStudio.tempoModelReady')}
          </span>
        ) : beatState?.downloading ? (
          <span className="flex items-center gap-1 text-[11px] text-pink-500">
            <Loader2 size={11} className="animate-spin" />
            {t('midiStudio.downloading')}{' '}
            {beatState.totalBytes
              ? Math.round((100 * beatState.receivedBytes) / beatState.totalBytes)
              : 0}
            %
          </span>
        ) : (
          <button
            onClick={() => onDownload(BEAT_MODEL)}
            className="flex items-center gap-1 text-[11px] text-pink-600 dark:text-pink-400 hover:underline"
          >
            <Download size={11} /> {t('midiStudio.tempoModelDownload')}
          </button>
        )}
        {beatState?.error && !beatState.downloading && (
          <span className="text-[11px] text-red-500 dark:text-red-400">
            {beatState.error.slice(0, 120)}
          </span>
        )}
      </div>

      {/* dettato's repairer: on by default, can be skipped for the raw transcriber notes */}
      {model === 'dettato' && (
        <div className="mt-3 flex items-center gap-2 flex-wrap text-xs">
          <Toggle
            size="sm"
            accent="pink"
            checked={repair}
            onChange={onRepairChange}
            label={t('midiStudio.repair')}
            info={t('midiStudio.repairInfo')}
          />
          <MidiProgramSelect
            defaultRemap
            value={electricGuitarProgram}
            onChange={onElectricGuitarProgramChange}
          />
        </div>
      )}

      {/* Speculative decoding: only the large model gains from it */}
      {model === 'large' && (
        <div className="mt-3 flex items-center gap-2 flex-wrap text-xs">
          <Toggle
            size="sm"
            accent="pink"
            checked={speculative}
            onChange={onSpeculativeChange}
            label={t('midiStudio.speculative')}
            info={t('midiStudio.speculativeInfo')}
          />
          {speculative && !status?.models?.small?.downloaded && (
            <span className="text-[11px] text-zinc-400 dark:text-zinc-500">
              {t('midiStudio.speculativeNeedsSmall')}
            </span>
          )}
        </div>
      )}
    </div>
  );
}
