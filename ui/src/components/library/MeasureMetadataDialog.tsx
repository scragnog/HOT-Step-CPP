import React, { useEffect, useRef, useState } from 'react';
import { skipToken, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Loader2, X } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import type { MetadataMeasurementBackends } from '../../../../server/src/contracts/preferences';
import { notify } from '@/components/shared/feedback/Toast';
import { SelectRow } from '../settings/SettingsPrimitives';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { Modal } from '@/components/shared/overlays/Modal';
import { songApi } from '../../services/api';
import { ApiError } from '../../services/httpClient';
import { songOptions } from '../../queries/shell-queue/songs';
import { events, writeAndInvalidate } from '../../queries/writes';
import {
  measurementKeyFor,
  runMeasurement,
  type Measurement,
} from '@/services/measureMetadataJob';
import {
  BPM_BACKEND_OPTIONS,
  DEFAULT_METADATA_BACKENDS,
  backendNames,
  KEY_BACKEND_OPTIONS,
  useMeasurementDeviceControl,
  useMetadataMeasurementDefaults,
} from './measureMetadataControls';

export function MetadataMeasurementSettings() {
  const { t } = useTranslation();
  const [measurementDefaults, setMeasurementDefaults] = useMetadataMeasurementDefaults();
  const deviceControl = useMeasurementDeviceControl();
  return (
    <>
      <SelectRow
        id="measure-default-bpm"
        label={t('metadata.measureBpmFrom', 'BPM from')}
        description={t(
          'metadata.measureBpmDesc',
          'Choose the detector for tempo. Essentia is used if Beat This! cannot measure it.',
        )}
        value={measurementDefaults.bpmBackend}
        options={BPM_BACKEND_OPTIONS}
        defaultValue={DEFAULT_METADATA_BACKENDS.bpmBackend}
        onChange={(value) =>
          setMeasurementDefaults((prev) => ({
            ...prev,
            bpmBackend: value === 'essentia' ? 'essentia' : 'beat-this',
          }))
        }
      />
      <SelectRow
        id="measure-default-key"
        label={t('metadata.measureKeyFrom', 'Key from')}
        description={t(
          'metadata.measureKeyDesc',
          'Choose the detector for key. Essentia is used if SheetSage2 cannot measure it.',
        )}
        value={measurementDefaults.keyBackend}
        options={KEY_BACKEND_OPTIONS}
        defaultValue={DEFAULT_METADATA_BACKENDS.keyBackend}
        onChange={(value) =>
          setMeasurementDefaults((prev) => ({
            ...prev,
            keyBackend: value === 'essentia' ? 'essentia' : 'sheetsage2',
          }))
        }
      />
      <SelectRow
        id="measure-default-device"
        {...deviceControl}
        value={measurementDefaults.device}
        defaultValue={DEFAULT_METADATA_BACKENDS.device}
        onChange={(value) =>
          setMeasurementDefaults((prev) => ({
            ...prev,
            device: value === 'cpu' || value === 'gpu' ? value : 'auto',
          }))
        }
      />
    </>
  );
}

/** Measurement is a command. Opening the dialog never analyzes or saves audio. */
export const MeasureMetadataDialog: React.FC<{ songId: string; onClose: () => void }> = ({
  songId,
  onClose,
}) => {
  const { t } = useTranslation();
  const client = useQueryClient();
  const deviceControl = useMeasurementDeviceControl();
  const songQuery = songOptions(songId);
  const { data, isPending, error: songError, refetch } = useQuery({ ...songQuery, staleTime: 0 });
  const [defaults] = useMetadataMeasurementDefaults();
  // One derivation of the key: the job writes into the same entry this reads.
  const measurementKey = measurementKeyFor(songId);
  const {
    data: measurement,
    error: measureError,
    isFetching: measuring,
  } = useQuery<Measurement>({
    queryKey: measurementKey,
    queryFn: skipToken,
    gcTime: 30 * 60_000,
  });
  const [backends, setBackends] = useState(measurement?.selection ?? defaults);
  const visible = useRef(true);
  useEffect(() => {
    visible.current = true;
    return () => {
      visible.current = false;
    };
  }, []);
  const result = measurement?.result;
  const save = useMutation({
    mutationFn: async () => {
      if (!result) return;
      // A later manual edit must be reviewed, rather than silently replaced.
      const { song } = (await refetch({ throwOnError: true })).data!;
      if (
        song.bpm !== result.song.bpm ||
        song.key_scale !== result.song.key_scale ||
        (song.audioUrl || song.audio_url) !== (result.song.audioUrl || result.song.audio_url)
      ) {
        throw new Error(
          t(
            'metadata.measureChanged',
            'This track changed during measurement. Measure again to review its current values.',
          ),
        );
      }
      await writeAndInvalidate(
        client,
        () => songApi.update(result.song.id, result.patch),
        events('song:written'),
      );
    },
    onSuccess: () => {
      void client.resetQueries({ queryKey: measurementKey, exact: true });
      onClose();
    },
  });

  const startMeasurement = async () => {
    save.reset();
    try {
      const done = await runMeasurement({ client, songId, backends, t });
      if (!visible.current) {
        notify(
          t(
            'metadata.measureReady',
            'BPM and key estimates for {{title}} are ready. Reopen Measure BPM and key to review them.',
            { title: done.song.title },
          ),
          'success',
        );
      }
    } catch (err) {
      if (!visible.current) {
        notify(
          t(
            'metadata.measureBackgroundError',
            'Could not measure BPM and key for {{title}}. {{error}}',
            { title: data?.song.title, error: (err as Error).message },
          ),
          'error',
        );
      }
    }
  };
  const close = () => {
    if (save.isPending) return;
    visible.current = false;
    if (!measuring) void client.resetQueries({ queryKey: measurementKey, exact: true });
    onClose();
  };
  const busy = measuring || save.isPending;
  const error = measureError || (save.error instanceof ApiError ? null : save.error);
  const changeBackends = (next: MetadataMeasurementBackends) => {
    setBackends(next);
    void client.resetQueries({ queryKey: measurementKey, exact: true });
    save.reset();
  };
  const progress = measurement?.progress;
  const progressLabel =
    progress?.status === 'queued'
      ? progress.ahead === null
        ? t('metadata.measureQueued', 'Waiting for the GPU queue')
        : t('metadata.measureQueuePosition', 'Waiting for the GPU queue (position {{position}})', {
            position: progress.ahead + 1,
          })
      : t('metadata.measuring', 'Measuring...');
  const unknown = t('metadata.measureUnknown', 'Not available');

  return (
    <Modal onClose={close} labelledBy="measure-metadata-title" busy={save.isPending}>
        <div className="flex items-center justify-between gap-3">
          <h2 id="measure-metadata-title" className="font-bold text-zinc-900 dark:text-white">
            {t('metadata.measure', 'Measure BPM and key')}
          </h2>
          <button
            type="button"
            autoFocus
            disabled={save.isPending}
            onClick={close}
            aria-label={t('common.close', 'Close')}
            className="p-1 text-zinc-500 hover:text-zinc-800 dark:hover:text-white disabled:opacity-50"
          >
            <X size={18} />
          </button>
        </div>
        <p className="text-sm text-zinc-700 dark:text-zinc-300">
          {result?.song.title || data?.song.title}
        </p>
        <p className="text-sm text-zinc-500">
          {t(
            'metadata.measureHint',
            'Measure the original audio and review the estimates before replacing saved metadata.',
          )}
        </p>
        <div className="grid grid-cols-2 gap-3">
          <div className="space-y-1">
            <ParamLabel
              label={t('metadata.measureBpmFrom', 'BPM from')}
              info={t(
                'metadata.measureBpmDesc',
                'Choose the detector for tempo. Essentia is used if Beat This! cannot measure it.',
              )}
            />
            <StyledSelect
              className="w-full"
              accent="cyan"
              aria-label={t('metadata.measureBpmFrom', 'BPM from')}
              value={backends.bpmBackend}
              options={BPM_BACKEND_OPTIONS}
              disabled={busy}
              onChange={(bpmBackend) => changeBackends({ ...backends, bpmBackend })}
            />
          </div>
          <div className="space-y-1">
            <ParamLabel
              label={t('metadata.measureKeyFrom', 'Key from')}
              info={t(
                'metadata.measureKeyDesc',
                'Choose the detector for key. Essentia is used if SheetSage2 cannot measure it.',
              )}
            />
            <StyledSelect
              className="w-full"
              accent="cyan"
              aria-label={t('metadata.measureKeyFrom', 'Key from')}
              value={backends.keyBackend}
              options={KEY_BACKEND_OPTIONS}
              disabled={busy}
              onChange={(keyBackend) => changeBackends({ ...backends, keyBackend })}
            />
          </div>
          <div className="space-y-1">
            <ParamLabel label={deviceControl.label} info={deviceControl.description} />
            <StyledSelect
              className="w-full"
              accent="cyan"
              aria-label={deviceControl.label}
              value={backends.device}
              options={deviceControl.options}
              disabled={busy}
              onChange={(device) => changeBackends({ ...backends, device })}
            />
          </div>
        </div>
        {measuring && (
          <p
            role="status"
            className="flex items-center gap-2 text-sm text-zinc-600 dark:text-zinc-300"
          >
            <Loader2 size={15} className="animate-spin" />
            {progressLabel}
          </p>
        )}
        {error && (
          <p role="alert" className="text-sm text-red-600 dark:text-red-400">
            {error.message}
          </p>
        )}
        {result && (
          <table className="w-full text-sm text-left text-zinc-700 dark:text-zinc-300">
            <thead>
              <tr>
                <th></th>
                <th className="p-2">{t('metadata.measureSaved', 'Saved')}</th>
                <th className="p-2">{t('metadata.measureNew', 'Measured')}</th>
                <th className="p-2">{t('metadata.measureBackend', 'Measured by')}</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th className="p-2">{t('metadata.bpm', 'BPM')}</th>
                <td className="p-2">{result.song.bpm || unknown}</td>
                <td className="p-2">{result.patch.bpm ?? unknown}</td>
                <td className="p-2">
                  {result.bpmBackend ? backendNames[result.bpmBackend] : unknown}
                </td>
              </tr>
              <tr>
                <th className="p-2">{t('metadata.key', 'Key')}</th>
                <td className="p-2">{result.song.key_scale || unknown}</td>
                <td className="p-2">{result.patch.key_scale || unknown}</td>
                <td className="p-2">
                  {result.keyBackend ? backendNames[result.keyBackend] : unknown}
                </td>
              </tr>
            </tbody>
          </table>
        )}
        {result && (
          <p className="text-xs text-zinc-500">
            {t(
              'metadata.measureConfirmHint',
              'Replace saved values also replaces manual edits. Unavailable measurements keep the saved value. Cancel saves nothing.',
            )}
          </p>
        )}
        <div className="flex flex-wrap justify-end gap-2">
          <button
            type="button"
            disabled={save.isPending}
            onClick={close}
            className="px-3 py-2 rounded-lg text-sm text-zinc-600 dark:text-zinc-300 hover:bg-black/5 dark:hover:bg-white/5 disabled:opacity-50"
          >
            {measuring
              ? t('metadata.measureBackground', 'Continue in background')
              : t('common.cancel', 'Cancel')}
          </button>
          <button
            type="button"
            disabled={busy || isPending || !!songError}
            onClick={() => void startMeasurement()}
            className="flex items-center gap-2 px-3 py-2 rounded-lg text-sm bg-zinc-100 dark:bg-zinc-800 text-zinc-800 dark:text-zinc-200 disabled:opacity-50"
          >
            {result
              ? t('metadata.measureAgain', 'Measure again')
              : t('metadata.measure', 'Measure BPM and key')}
          </button>
          {result && (
            <button
              type="button"
              disabled={busy || !!measureError}
              onClick={() => save.mutate()}
              className="flex items-center gap-2 px-3 py-2 rounded-lg text-sm font-semibold bg-cyan-600 hover:bg-cyan-500 text-white disabled:opacity-50"
            >
              {save.isPending && <Loader2 size={15} className="animate-spin" />}
              {t('metadata.measureReplace', 'Replace saved values')}
            </button>
          )}
        </div>
    </Modal>
  );
};
