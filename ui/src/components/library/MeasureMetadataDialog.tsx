import React, { useState } from 'react';
import ReactDOM from 'react-dom';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Loader2, X } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import type { MetadataMeasurementBackends, MetadataMeasurementResult } from '../../../../server/src/contracts/preferences';
import { SelectRow } from '../settings/SettingsPrimitives';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { usePersistedState } from '@/hooks/usePersistedState';
import { songApi } from '../../services/api';
import { apiClient, ApiError } from '../../services/httpClient';
import { songOptions } from '../../queries/shell-queue/songs';
import { events, writeAndInvalidate } from '../../queries/writes';
import { measuredMetadata } from './measuredMetadata';

const DEFAULT_METADATA_BACKENDS: MetadataMeasurementBackends = {
  bpmBackend: 'beat-this',
  keyBackend: 'sheetsage2',
};

const backendNames = { 'beat-this': 'Beat This!', sheetsage2: 'SheetSage2', essentia: 'Essentia' };
const BPM_BACKEND_OPTIONS = (['beat-this', 'essentia'] as const).map(value => ({ value, label: backendNames[value] }));
const KEY_BACKEND_OPTIONS = (['sheetsage2', 'essentia'] as const).map(value => ({ value, label: backendNames[value] }));

function useMetadataMeasurementDefaults() {
  return usePersistedState('hs-metadata-measurement-backends', DEFAULT_METADATA_BACKENDS, stored => ({
    bpmBackend: stored?.bpmBackend === 'essentia' ? 'essentia' : DEFAULT_METADATA_BACKENDS.bpmBackend,
    keyBackend: stored?.keyBackend === 'essentia' ? 'essentia' : DEFAULT_METADATA_BACKENDS.keyBackend,
  }));
}

export function MetadataMeasurementSettings() {
  const { t } = useTranslation();
  const [measurementDefaults, setMeasurementDefaults] = useMetadataMeasurementDefaults();
  return (
    <>
      <SelectRow id="measure-default-bpm" label={t('metadata.measureBpmFrom', 'BPM from')}
        description={t('metadata.measureBpmDesc', 'Choose the detector for tempo. Essentia is used if Beat This! cannot measure it.')}
        value={measurementDefaults.bpmBackend} options={BPM_BACKEND_OPTIONS}
        defaultValue={DEFAULT_METADATA_BACKENDS.bpmBackend}
        onChange={value => setMeasurementDefaults(prev => ({ ...prev, bpmBackend: value === 'essentia' ? 'essentia' : 'beat-this' }))} />
      <SelectRow id="measure-default-key" label={t('metadata.measureKeyFrom', 'Key from')}
        description={t('metadata.measureKeyDesc', 'Choose the detector for key. Essentia is used if SheetSage2 cannot measure it.')}
        value={measurementDefaults.keyBackend} options={KEY_BACKEND_OPTIONS}
        defaultValue={DEFAULT_METADATA_BACKENDS.keyBackend}
        onChange={value => setMeasurementDefaults(prev => ({ ...prev, keyBackend: value === 'essentia' ? 'essentia' : 'sheetsage2' }))} />
    </>
  );
}

/** Measurement is a command. Opening the dialog never analyzes or saves audio. */
export const MeasureMetadataDialog: React.FC<{ songId: string; onClose: () => void }> = ({ songId, onClose }) => {
  const { t } = useTranslation();
  const client = useQueryClient();
  const { data, isPending, error: songError, refetch } = useQuery({ ...songOptions(songId), staleTime: 0 });
  const [defaults] = useMetadataMeasurementDefaults();
  const [backends, setBackends] = useState(defaults);
  const measure = useMutation({
    mutationFn: async (selection: MetadataMeasurementBackends) => {
      const { song } = (await refetch({ throwOnError: true })).data!;
      const audioUrl = song.audioUrl || song.audio_url;
      if (!audioUrl) throw new Error(t('metadata.measureNoAudio', 'This track has no audio to measure.'));
      const raw = await apiClient.post<MetadataMeasurementResult>(
        '/analyze', { audioUrl, ...selection }, { silent: true, timeout: 10 * 60_000 });
      const patch = measuredMetadata(raw);
      if (!patch) throw new Error(t('metadata.measureNoResult', 'No BPM or key could be measured. No metadata was saved.'));
      return { song, patch, bpmBackend: raw.bpmBackend, keyBackend: raw.keyBackend };
    },
  });
  const save = useMutation({
    mutationFn: async () => {
      const result = measure.data;
      if (!result) return;
      // A later manual edit must be reviewed, rather than silently replaced.
      const { song } = (await refetch({ throwOnError: true })).data!;
      if (song.bpm !== result.song.bpm || song.key_scale !== result.song.key_scale || song.audioUrl !== result.song.audioUrl) {
        throw new Error(t('metadata.measureChanged', 'This track changed during measurement. Measure again to review its current values.'));
      }
      await writeAndInvalidate(client, () => songApi.update(result.song.id, result.patch), events('song:written'));
    },
    onSuccess: onClose,
  });
  const busy = measure.isPending || save.isPending;
  const result = measure.data;
  const error = measure.error || (save.error instanceof ApiError ? null : save.error);
  const changeBackends = (next: MetadataMeasurementBackends) => {
    setBackends(next);
    measure.reset();
    save.reset();
  };
  const unknown = t('metadata.measureUnknown', 'Not available');

  return ReactDOM.createPortal(
    <div data-portal-layer className="fixed inset-0 z-[150] flex items-center justify-center bg-black/50 backdrop-blur-sm p-4"
      onClick={e => { e.stopPropagation(); if (!busy) onClose(); }}>
      <section role="dialog" aria-modal="true" aria-labelledby="measure-metadata-title"
        className="w-full max-w-lg max-h-[88vh] overflow-y-auto rounded-2xl bg-white dark:bg-zinc-900 border border-zinc-200 dark:border-white/10 p-5 space-y-4 shadow-2xl"
        onClick={e => e.stopPropagation()} onKeyDown={e => { e.stopPropagation(); if (e.key === 'Escape' && !busy) onClose(); }}>
        <div className="flex items-center justify-between gap-3">
          <h2 id="measure-metadata-title" className="font-bold text-zinc-900 dark:text-white">{t('metadata.measure', 'Measure BPM and key')}</h2>
          <button type="button" autoFocus disabled={busy} onClick={onClose} aria-label={t('common.close', 'Close')}
            className="p-1 text-zinc-500 hover:text-zinc-800 dark:hover:text-white disabled:opacity-50"><X size={18} /></button>
        </div>
        <p className="text-sm text-zinc-700 dark:text-zinc-300">{result?.song.title || data?.song.title}</p>
        <p className="text-sm text-zinc-500">{t('metadata.measureHint', 'Measure the original audio and review the estimates before replacing saved metadata.')}</p>
        <div className="grid grid-cols-2 gap-3">
          <div className="space-y-1">
            <ParamLabel label={t('metadata.measureBpmFrom', 'BPM from')} info={t('metadata.measureBpmDesc', 'Choose the detector for tempo. Essentia is used if Beat This! cannot measure it.')} />
            <StyledSelect className="w-full" accent="cyan" aria-label={t('metadata.measureBpmFrom', 'BPM from')}
              value={backends.bpmBackend} options={BPM_BACKEND_OPTIONS} disabled={busy}
              onChange={bpmBackend => changeBackends({ ...backends, bpmBackend })} />
          </div>
          <div className="space-y-1">
            <ParamLabel label={t('metadata.measureKeyFrom', 'Key from')} info={t('metadata.measureKeyDesc', 'Choose the detector for key. Essentia is used if SheetSage2 cannot measure it.')} />
            <StyledSelect className="w-full" accent="cyan" aria-label={t('metadata.measureKeyFrom', 'Key from')}
              value={backends.keyBackend} options={KEY_BACKEND_OPTIONS} disabled={busy}
              onChange={keyBackend => changeBackends({ ...backends, keyBackend })} />
          </div>
        </div>
        {error && <p role="alert" className="text-sm text-red-600 dark:text-red-400">{error.message}</p>}
        {result && <table className="w-full text-sm text-left text-zinc-700 dark:text-zinc-300">
          <thead><tr><th></th><th className="p-2">{t('metadata.measureSaved', 'Saved')}</th><th className="p-2">{t('metadata.measureNew', 'Measured')}</th><th className="p-2">{t('metadata.measureBackend', 'Measured by')}</th></tr></thead>
          <tbody>
            <tr><th className="p-2">{t('metadata.bpm', 'BPM')}</th><td className="p-2">{result.song.bpm || unknown}</td><td className="p-2">{result.patch.bpm ?? unknown}</td><td className="p-2">{result.bpmBackend ? backendNames[result.bpmBackend] : unknown}</td></tr>
            <tr><th className="p-2">{t('metadata.key', 'Key')}</th><td className="p-2">{result.song.key_scale || unknown}</td><td className="p-2">{result.patch.key_scale || unknown}</td><td className="p-2">{result.keyBackend ? backendNames[result.keyBackend] : unknown}</td></tr>
          </tbody>
        </table>}
        {result && <p className="text-xs text-zinc-500">{t('metadata.measureConfirmHint', 'Replace saved values also replaces manual edits. Unavailable measurements keep the saved value. Cancel saves nothing.')}</p>}
        <div className="flex flex-wrap justify-end gap-2">
          <button type="button" disabled={busy} onClick={onClose}
            className="px-3 py-2 rounded-lg text-sm text-zinc-600 dark:text-zinc-300 hover:bg-black/5 dark:hover:bg-white/5 disabled:opacity-50">{t('common.cancel', 'Cancel')}</button>
          <button type="button" disabled={busy || isPending || !!songError} onClick={() => { save.reset(); measure.mutate(backends); }}
            className="flex items-center gap-2 px-3 py-2 rounded-lg text-sm bg-zinc-100 dark:bg-zinc-800 text-zinc-800 dark:text-zinc-200 disabled:opacity-50">
            {measure.isPending && <Loader2 size={15} className="animate-spin" />}
            {measure.isPending ? t('metadata.measuring', 'Measuring...') : result ? t('metadata.measureAgain', 'Measure again') : t('metadata.measure', 'Measure BPM and key')}
          </button>
          {result && <button type="button" disabled={busy || measure.isError} onClick={() => save.mutate()}
            className="flex items-center gap-2 px-3 py-2 rounded-lg text-sm font-semibold bg-cyan-600 hover:bg-cyan-500 text-white disabled:opacity-50">
            {save.isPending && <Loader2 size={15} className="animate-spin" />}{t('metadata.measureReplace', 'Replace saved values')}
          </button>}
        </div>
      </section>
    </div>, document.body);
};
