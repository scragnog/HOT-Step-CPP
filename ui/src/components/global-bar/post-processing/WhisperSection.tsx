// WhisperSection.tsx — transcription settings for the render's sung lyrics.
import React from 'react';
import { Mic2 } from 'lucide-react';
import {
  useGlobalParamsSlice,
  paramReset,
  GLOBAL_PARAM_DEFAULTS,
} from '@/stores/globalParamsStore';
import { EditableSlider } from '@/components/shared/controls/EditableSlider';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { Accordion } from '../AccordionSection';
import { ToggleSwitch } from '../BarSection';
import { WHISPER_KEYS } from './keys';

export const WhisperSection: React.FC<{ whisperOk: boolean }> = ({ whisperOk }) => {
  const gp = useGlobalParamsSlice(WHISPER_KEYS);
  return (
    <>
      {/* Whisper Lyrics Transcription — backend-agnostic (whisper-cli reads the
          rendered file and resamples internally). */}
      {whisperOk && (
        <Accordion
          icon={<Mic2 size={14} />}
          label="Whisper Lyrics"
          info="Transcribes the actual sung lyrics with Whisper, at word-level timestamps, using the source lyrics as a spelling guide. Those timings are what the lyric editor edits, so with this enabled a render gets an Edit control in its Lyrics strip. Retranscribe Lyrics does the same for tracks that already exist. Needs a Whisper model from the Model Manager."
          accentColor="sky"
          persistKey="hs-ppAccordion-whisper"
          toggle={{ checked: gp.whisperLyricsEnabled, onChange: gp.setWhisperLyricsEnabled }}
          onReset={paramReset('whisperLyricsEnabled')}
        >
          <div className="space-y-3 mt-2">
            {gp.whisperLyricsEnabled && (
              <div className="space-y-2 pt-1">
                {/* Model selector */}
                <div>
                  <ParamLabel
                    label="Model"
                    rootClassName="mb-1"
                    className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
                    info="Which Whisper model transcribes the render. Larger models are more accurate but slower; Large v3 Turbo is the recommended balance. Needs the matching model downloaded in the Model Manager."
                    onReset={paramReset('whisperModel')}
                  />
                  <StyledSelect
                    accent="sky"
                    value={gp.whisperModel}
                    onChange={gp.setWhisperModel}
                    options={[
                      { value: '', label: 'Auto-detect' },
                      { value: 'ggml-large-v3-turbo.bin', label: 'Large v3 Turbo (recommended)' },
                      { value: 'ggml-large-v3.bin', label: 'Large v3 (best accuracy)' },
                      { value: 'ggml-medium.bin', label: 'Medium' },
                      { value: 'ggml-base.bin', label: 'Base (fastest)' },
                    ]}
                    className="w-full"
                  />
                </div>
                {/* Language */}
                <div>
                  <ParamLabel
                    label="Language"
                    rootClassName="mb-1"
                    className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
                    info="The language Whisper expects the vocals to be sung in. Auto-detect works for most tracks; pick a language directly if it keeps mis-detecting one."
                    onReset={paramReset('whisperLanguage')}
                  />
                  <StyledSelect
                    accent="sky"
                    value={gp.whisperLanguage}
                    onChange={gp.setWhisperLanguage}
                    options={[
                      { value: 'auto', label: 'Auto-detect' },
                      { value: 'en', label: 'English' },
                      { value: 'ja', label: 'Japanese' },
                      { value: 'zh', label: 'Chinese' },
                      { value: 'ko', label: 'Korean' },
                      { value: 'es', label: 'Spanish' },
                      { value: 'fr', label: 'French' },
                      { value: 'de', label: 'German' },
                      { value: 'ru', label: 'Russian' },
                    ]}
                    className="w-full"
                  />
                </div>
                {/* Beam size */}
                <EditableSlider
                  label="Beam Size"
                  value={gp.whisperBeamSize}
                  min={1}
                  max={10}
                  step={1}
                  onChange={gp.setWhisperBeamSize}
                  defaultValue={GLOBAL_PARAM_DEFAULTS.whisperBeamSize}
                  formatDisplay={(v) => (v === 1 ? 'Greedy' : `${v} beams`)}
                  tooltip="Higher = more accurate but slower. 5 is recommended."
                />
                {/* Vocal isolation toggle */}
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-1.5">
                    <Mic2 size={14} className="text-sky-400" />
                    <ParamLabel
                      label="Isolate vocals first"
                      className="text-sm text-zinc-600 dark:text-zinc-400"
                      info={
                        gp.stableStepOn
                          ? "Shares StableStep's stem split — vocals are isolated once and used by both."
                          : 'Runs stem separation to isolate vocals before transcription. May improve accuracy on busy mixes.'
                      }
                      onReset={paramReset('whisperIsolateVocals')}
                    />
                  </div>
                  <ToggleSwitch
                    checked={gp.whisperIsolateVocals}
                    onChange={gp.setWhisperIsolateVocals}
                    accentColor="sky"
                  />
                </div>
                {!gp.whisperIsolateVocals && gp.stableStepOn && (
                  <p className="text-[10px] text-sky-400/60 leading-relaxed">
                    StableStep is enabled — transcription automatically uses its isolated vocal stem
                    (no extra split).
                  </p>
                )}
              </div>
            )}
          </div>
        </Accordion>
      )}
    </>
  );
};
