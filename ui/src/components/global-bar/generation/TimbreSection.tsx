// TimbreSection.tsx — the timbre reference: which track, how strong, and the
// upload that adds one.
//
// The file list comes from the reference-tracks query; the choice and the
// strength live in the global params store. Split out of GenerationDropdown
// (items 6 and 72).
import React, { useCallback } from 'react';
import { useTranslation } from 'react-i18next';
import { ChevronDown, Music2, Trash2, Upload } from 'lucide-react';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { usePersistedState } from '@/hooks/usePersistedState';
import { useAuth } from '@/context/AuthContext';
import { useReferenceTracks } from '@/queries/global-models/hooks';
import { paramReset, useGlobalParamsSlice } from '@/stores/globalParamsStore';
import { formatBytes } from '@/utils/format/format';
import { formatReferenceName } from '@/utils/format/modelLabels';
import { GEN_PARAMS } from '../params/descriptors';
import { ParamSlider } from '../params/ParamSlider';

const TIMBRE_KEYS = [
  'timbreAudioPath',
  'setTimbreAudioPath',
  'timbreReference',
  'masteringReference',
] as const;

export const TimbreSection: React.FC = () => {
  const gp = useGlobalParamsSlice(TIMBRE_KEYS);
  const { t } = useTranslation();
  const [open, setOpen] = usePersistedState('hs-genAccordion-timbre', false);
  const { token } = useAuth();
  const { references: timbreRefs, upload: timbreUploadMut } = useReferenceTracks();
  const timbreUploading = timbreUploadMut.isPending;

  const handleTimbreUpload = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0];
      if (!file || !token) return;
      timbreUploadMut.mutate(file, { onSuccess: (result) => gp.setTimbreAudioPath(result.name) });
      e.target.value = '';
    },
    [token, gp, timbreUploadMut],
  );

  return (
    <div
      className={`rounded-xl border transition-all overflow-hidden ${gp.timbreAudioPath ? 'border-teal-500/20 bg-teal-500/5' : 'border-zinc-200 dark:border-white/10 bg-zinc-100/30 dark:bg-zinc-800/30'}`}
    >
      <button
        type="button"
        onClick={() => setOpen(!open)}
        className="w-full flex items-center justify-between px-3 py-2 hover:bg-teal-500/5 transition-colors"
      >
        <div className="flex items-center gap-2">
          <ChevronDown
            size={12}
            className={`text-teal-400 transition-transform duration-200 ${open ? 'rotate-180' : ''}`}
          />
          <Music2 size={14} className={gp.timbreAudioPath ? 'text-teal-400' : 'text-zinc-500'} />
          <ParamLabel
            label="Timbre Reference"
            underline={false}
            className="text-[10px] font-semibold text-teal-400 uppercase tracking-wider"
            info="A dedicated audio track for timbre conditioning. The reference is VAE-encoded and fed into the DiT during synthesis, guiding tone and texture. With none set, the mastering reference is used instead whenever the timbre toggle is on."
          />
        </div>
        {gp.timbreAudioPath ? (
          <span className="text-[10px] text-teal-400/60 font-mono truncate max-w-[120px]">
            {formatReferenceName(gp.timbreAudioPath)}
          </span>
        ) : gp.timbreReference && gp.masteringReference ? (
          <span className="text-[10px] text-zinc-500 font-mono">{t('gen.masteringRef', 'Mastering ref')}</span>
        ) : (
          <span className="text-[10px] text-zinc-600 font-mono">None</span>
        )}
      </button>
      {open && (
        <div className="px-3 pb-3 space-y-3 border-t border-zinc-200 dark:border-white/5">
          {/* Reference selector */}
          {timbreRefs.length > 0 ? (
            <div>
              <ParamLabel
                label="Reference Track"
                className="text-[10px] text-teal-400"
                rootClassName="flex mb-1"
                info="Which uploaded track feeds the DiT's timbre conditioning. None uses the mastering reference instead, when Mastering is on and its 'Also use as timbre reference' switch is on."
                onReset={paramReset('timbreAudioPath')}
              />
              <StyledSelect
                accent="teal"
                className="w-full"
                value={gp.timbreAudioPath}
                onChange={gp.setTimbreAudioPath}
                options={[
                  { value: '', label: 'None (use mastering ref if enabled)' },
                  ...timbreRefs.map((r) => ({
                    value: r.name,
                    label: `${r.name} (${formatBytes(r.size)})`,
                  })),
                ]}
              />
            </div>
          ) : (
            <div className="text-xs text-zinc-500 italic px-1">
              No reference tracks uploaded yet
            </div>
          )}

          {/* Selected file info + clear */}
          {gp.timbreAudioPath && (
            <div className="flex items-center gap-2 px-2 py-1.5 rounded-lg bg-teal-500/5 border border-teal-500/10">
              <Music2 size={14} className="text-teal-400 flex-shrink-0" />
              <span className="text-xs text-teal-300 truncate flex-1">{gp.timbreAudioPath}</span>
              <button
                onClick={() => gp.setTimbreAudioPath('')}
                className="p-1 rounded hover:bg-red-500/10 text-zinc-500 hover:text-red-400 transition-colors flex-shrink-0"
                aria-label={t('gen.clearTimbreRef')} data-tooltip={t('gen.clearTimbreRef')}
              >
                <Trash2 size={12} />
              </button>
            </div>
          )}

          {(gp.timbreAudioPath || (gp.timbreReference && gp.masteringReference)) && (
            <ParamSlider descriptor={GEN_PARAMS.timbreReferenceStrength} />
          )}

          {/* Upload button */}
          <div className="flex items-center gap-2">
            <input
              type="file"
              accept="audio/*"
              id="timbre-ref-upload-gen"
              className="hidden"
              onChange={handleTimbreUpload}
            />
            <label
              htmlFor="timbre-ref-upload-gen"
              className={`flex items-center gap-2 px-3 py-2 text-xs font-semibold rounded-xl border cursor-pointer transition-all ${
                timbreUploading
                  ? 'bg-zinc-100 dark:bg-zinc-800 text-zinc-500 border-zinc-200 dark:border-white/5 cursor-wait'
                  : 'bg-zinc-100 dark:bg-zinc-800 text-zinc-600 dark:text-zinc-400 border-zinc-300 dark:border-white/10 hover:border-teal-500/30 hover:text-teal-400'
              }`}
            >
              {timbreUploading ? (
                <>
                  <span className="w-3 h-3 border-2 border-zinc-500 border-t-transparent rounded-full animate-spin" />{' '}
                  Uploading...
                </>
              ) : (
                <>
                  <Upload size={14} /> {t('gen.uploadReference')}
                </>
              )}
            </label>
          </div>
        </div>
      )}
    </div>
  );
};
