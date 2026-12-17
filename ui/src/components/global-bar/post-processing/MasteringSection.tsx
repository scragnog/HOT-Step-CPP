// MasteringSection.tsx — reference-track mastering: upload/pick a reference and
// optionally feed it to the timbre pipeline as well.
import React, { useCallback } from 'react';
import { useTranslation } from 'react-i18next';
import { AudioWaveform, Music2, Trash2, Upload } from 'lucide-react';
import { useAuth } from '@/context/AuthContext';
import { useReferenceTracks } from '@/queries/global-models/hooks';
import { useGlobalParamsSlice, paramReset } from '@/stores/globalParamsStore';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { formatBytes } from '@/utils/format/format';
import { baseName } from '@/utils/paths/baseName';
import { Accordion } from '../AccordionSection';
import { ToggleSwitch } from '../BarSection';
import { formatReferenceName } from '@/utils/format/modelLabels';
import { MASTERING_KEYS } from './keys';

const MasteringContent: React.FC<{ timbreOk: boolean }> = ({ timbreOk }) => {
  const gp = useGlobalParamsSlice(MASTERING_KEYS);
  const { t } = useTranslation();
  const { token } = useAuth();
  const { references, upload: uploadMut, remove: deleteMut } = useReferenceTracks();
  const uploading = uploadMut.isPending;

  const handleUpload = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0];
      if (!file || !token) return;
      uploadMut.mutate(file, { onSuccess: (result) => gp.setMasteringReference(result.name) });
      e.target.value = '';
    },
    [token, uploadMut, gp],
  );

  const handleDelete = useCallback(
    (name: string) => {
      if (!token) return;
      deleteMut.mutate(name, {
        onSuccess: () => {
          if (gp.masteringReference === name) gp.setMasteringReference('');
        },
      });
    },
    [token, deleteMut, gp],
  );

  if (!gp.masteringEnabled) {
    return (
      <div className="text-xs text-zinc-500 italic text-center py-2 mt-2">
        {t('mastering.enableToggle')}
      </div>
    );
  }

  return (
    <div className="space-y-3 mt-2">
      {/* Reference selector */}
      <div>
        <ParamLabel
          label={t('mastering.referenceTrack')}
          rootClassName="mb-1.5"
          className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
          info={t(
            'mastering.referenceTrackInfo',
            'The track Mastering matches level, frequency balance and dynamics against. Upload one below, then pick it here.',
          )}
          onReset={paramReset('masteringReference')}
        />
        {references.length > 0 ? (
          <StyledSelect
            accent="amber"
            value={gp.masteringReference}
            onChange={gp.setMasteringReference}
            options={references.map((r) => ({
              value: r.name,
              label: `${r.name} (${formatBytes(r.size)})`,
            }))}
            placeholder={t('mastering.selectReference')}
            className="w-full"
          />
        ) : (
          <div className="text-xs text-zinc-500 italic px-1">{t('mastering.noReferencesYet')}</div>
        )}
      </div>

      {/* Selected reference info + delete */}
      {gp.masteringReference && (
        <div className="flex items-center gap-2 px-2 py-1.5 rounded-lg bg-amber-500/5 border border-amber-500/10">
          <Music2 size={14} className="text-amber-400 flex-shrink-0" />
          <span className="text-xs text-amber-300 truncate flex-1">{gp.masteringReference}</span>
          <button
            onClick={() => handleDelete(gp.masteringReference)}
            className="p-1 rounded hover:bg-red-500/10 text-zinc-500 hover:text-red-400 transition-colors flex-shrink-0"
            aria-label={t('mastering.deleteReference')} data-tooltip={t('mastering.deleteReference')}
          >
            <Trash2 size={12} />
          </button>
        </div>
      )}

      {/* Upload button */}
      <div className="flex items-center gap-2">
        <input
          type="file"
          accept="audio/*"
          id="mastering-ref-upload-pp"
          className="hidden"
          onChange={handleUpload}
        />
        <label
          htmlFor="mastering-ref-upload-pp"
          className={`flex items-center gap-2 px-3 py-2 text-xs font-semibold rounded-xl border cursor-pointer transition-all ${
            uploading
              ? 'bg-zinc-100 dark:bg-zinc-800 text-zinc-500 border-zinc-200 dark:border-white/5 cursor-wait'
              : 'bg-zinc-100 dark:bg-zinc-800 text-zinc-600 dark:text-zinc-400 border-zinc-300 dark:border-white/10 hover:border-amber-500/30 hover:text-amber-400'
          }`}
        >
          {uploading ? (
            <>
              <span className="w-3 h-3 border-2 border-zinc-500 border-t-transparent rounded-full animate-spin" />{' '}
              Uploading...
            </>
          ) : (
            <>
              <Upload size={14} /> {t('mastering.uploadReference')}
            </>
          )}
        </label>
      </div>

      {/* Timbre reference toggle */}
      {timbreOk &&
        gp.masteringReference &&
        (gp.timbreAudioPath ? (
          <div className="flex items-center gap-1.5 mt-1 px-2 py-1.5 rounded-lg bg-teal-500/5 border border-teal-500/10">
            <Music2 size={14} className="text-teal-400" />
            <span className="text-[10px] text-teal-400">
              Timbre: using dedicated reference ({baseName(gp.timbreAudioPath)})
            </span>
          </div>
        ) : (
          <div className="flex items-center justify-between mt-1">
            <div className="flex items-center gap-1.5">
              <Music2 size={14} className="text-teal-400" />
              <ParamLabel
                label={t('mastering.alsoTimbreRef')}
                className="text-sm text-zinc-600 dark:text-zinc-400"
                info="Also VAE-encodes the reference track and feeds it into the timbre conditioning pipeline, guiding the generation's tone and texture to match the reference."
                onReset={paramReset('timbreReference')}
              />
            </div>
            <ToggleSwitch
              checked={gp.timbreReference}
              onChange={gp.setTimbreReference}
              accentColor="amber"
            />
          </div>
        ))}
    </div>
  );
};

// ── Main Dropdown ───────────────────────────────────────────────

// Every post-processing stage knob the dropdown renders (mastering lives in

export const MasteringSection: React.FC<{ aceCoupledOk: boolean }> = ({ aceCoupledOk }) => {
  const { t } = useTranslation();
  const gp = useGlobalParamsSlice(MASTERING_KEYS);
  return (
    <Accordion
      icon={<AudioWaveform size={14} />}
      label={t('pp.mastering')}
      info="Matches the RMS level, frequency spectrum and dynamic characteristics of a reference track."
      accentColor="amber"
      persistKey="hs-ppAccordion-master"
      toggle={{ checked: gp.masteringEnabled, onChange: gp.setMasteringEnabled }}
      onReset={paramReset('masteringEnabled')}
      badge={
        gp.masteringEnabled && gp.masteringReference ? (
          <span className="text-[10px] text-amber-400/60 font-mono truncate max-w-[100px]">
            {formatReferenceName(gp.masteringReference)}
          </span>
        ) : undefined
      }
    >
      <MasteringContent timbreOk={aceCoupledOk} />
    </Accordion>
  );
};
