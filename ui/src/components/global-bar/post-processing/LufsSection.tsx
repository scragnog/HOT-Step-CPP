// LufsSection.tsx — the last audio-modifying stage: integrated loudness plus a
// look-ahead limiter, independent of the mastering stage above it.
import React from 'react';
import { useTranslation } from 'react-i18next';
import { AudioWaveform } from 'lucide-react';
import {
  useGlobalParamsSlice,
  paramReset,
  GLOBAL_PARAM_DEFAULTS,
} from '@/stores/globalParamsStore';
import { EditableSlider } from '@/components/shared/controls/EditableSlider';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { formatDecimal } from '@/utils/format/format';
import { Accordion } from '../AccordionSection';
import { LUFS_KEYS } from './keys';

// LUFS normalization presets
const LUFS_PRESETS = [
  { id: 'spotify', label: 'Spotify / YouTube Music', lufs: -14 },
  { id: 'apple', label: 'Apple Music / Tidal', lufs: -16 },
  { id: 'ebu', label: 'EBU R128 (Broadcast)', lufs: -23 },
  { id: 'club', label: 'Club / DJ Playback', lufs: -8 },
  { id: 'custom', label: 'Custom', lufs: null },
] as const;

export const LufsSection: React.FC = () => {
  const { t } = useTranslation();
  const gp = useGlobalParamsSlice(LUFS_KEYS);
  return (
    <>
      {/* 3.5. Final Normalizer — the last audio-modifying stage, independent
           of the mastering stage above: it runs after the VST chain and after
           mastering, whichever of those are on. */}
      <Accordion
        icon={<AudioWaveform size={14} />}
        label={t('pp.lufsNormalize')}
        info="Runs LAST, after the VST chain and after mastering. Measures integrated loudness (ITU-R BS.1770-4) and adjusts gain to hit the target, boosting quiet tracks and pulling down loud ones, so every render lands on the same loudness. A look-ahead limiter holds the peak at the ceiling, and the resulting true peak is measured and reported in the generation log."
        accentColor="amber"
        persistKey="hs-ppAccordion-lufs"
        toggle={{ checked: gp.lufsEnabled, onChange: gp.setLufsEnabled }}
        onReset={paramReset('lufsEnabled')}
        badge={
          gp.lufsEnabled ? (
            <span className="text-[10px] text-amber-400/60 font-mono">{gp.lufsTarget} LUFS</span>
          ) : undefined
        }
      >
        <div className="space-y-3 mt-2">
          {gp.lufsEnabled && (
            <div className="space-y-2 pt-1">
              {/* Preset selector */}
              <div>
                <ParamLabel
                  label={t('pp.lufsPreset')}
                  rootClassName="mb-1.5"
                  className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
                  info={t(
                    'pp.lufsPresetInfo',
                    'Which loudness target the Final Normalizer aims for. Pick the platform you are mastering for, or Custom to set your own target below.',
                  )}
                  onReset={paramReset('lufsPreset')}
                />
                <StyledSelect
                  accent="amber"
                  value={gp.lufsPreset}
                  onChange={gp.setLufsPreset}
                  options={LUFS_PRESETS.map((p) => ({
                    value: p.id as string,
                    label: `${p.label}${p.lufs !== null ? ` (${p.lufs} LUFS)` : ''}`,
                  }))}
                  className="w-full"
                />
              </div>

              {/* Custom slider — only when preset is 'custom' */}
              {gp.lufsPreset === 'custom' && (
                <EditableSlider
                  label={t('pp.lufsTarget')}
                  value={gp.lufsTarget}
                  min={-30}
                  max={-5}
                  step={0.5}
                  onChange={gp.setLufsTarget}
                  defaultValue={GLOBAL_PARAM_DEFAULTS.lufsTarget}
                  formatDisplay={(v) => `${formatDecimal(v, 1)} LUFS`}
                  tooltip="Target integrated loudness. Lower = quieter, higher = louder."
                />
              )}

              {/* Peak ceiling for the look-ahead limiter. Worth lowering
                    when a VST maximizer upstream already sits near full
                    scale; -1 dBFS is the streaming convention. */}
              <EditableSlider
                label={t('pp.lufsCeiling')}
                value={gp.lufsCeilingDb}
                min={-6}
                max={0}
                step={0.1}
                onChange={gp.setLufsCeilingDb}
                defaultValue={GLOBAL_PARAM_DEFAULTS.lufsCeilingDb}
                formatDisplay={(v) => `${formatDecimal(v, 1)} dBFS`}
                tooltip="Peak ceiling held by the look-ahead limiter after the loudness gain is applied. Lower this if a maximizer earlier in the chain is already close to full scale."
              />

              {/* Info about current target */}
              <div className="flex items-center gap-2 px-2 py-1.5 rounded-lg bg-amber-500/5 border border-amber-500/10">
                <AudioWaveform size={14} className="text-amber-400 flex-shrink-0" />
                <span className="text-[10px] text-amber-300">
                  Target: {gp.lufsTarget} LUFS &middot; Peak ceiling:{' '}
                  {formatDecimal(gp.lufsCeilingDb, 1)} dBFS
                </span>
              </div>
            </div>
          )}
        </div>
      </Accordion>
    </>
  );
};
