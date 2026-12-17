// AitkAdvancedSettings.tsx — the collapsed Advanced section of the joint
// training card: optimizer, base-matched knobs, legacy knobs and planner gate.

import type { Dispatch, SetStateAction } from 'react';
import { useTranslation } from 'react-i18next';
import type { Yue2JointTrainRequest } from '@/services/trainingApi';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { Yue2OptimizerFields } from '@/components/training-studio/panels/Yue2OptimizerFields';
import { DEFAULT_FORM } from '../yue2AitkModel';
import { BASE_MATCHED_DEFAULTS } from '../yue2AitkPresets';
import { AitkLegacyKnobs } from './AitkLegacyKnobs';
import { AitkPlannerGate } from './AitkPlannerGate';

export function AitkAdvancedSettings({
  form,
  setForm,
  set,
  input,
  busy,
  resumeChoice,
  active,
  starting,
  preparing,
  yue2RunAllActive,
  gate,
  gateResuming,
  holdoutQuery,
  narBeforeGate,
}: {
  form: Yue2JointTrainRequest;
  setForm: Dispatch<SetStateAction<Yue2JointTrainRequest>>;
  set: <K extends keyof Yue2JointTrainRequest>(
    key: K,
    value: Yue2JointTrainRequest[K],
  ) => void;
  input: string;
  busy: boolean;
  resumeChoice: string;
  active: boolean;
  starting: boolean;
  preparing: boolean;
  yue2RunAllActive: boolean;
  gate: Yue2JointTrainRequest['plannerGate'];
  gateResuming: boolean;
  holdoutQuery: {
    isError: boolean;
    error: unknown;
    data?: {
      error?: string;
      holdoutIds: string[];
      songs: number;
      training: number;
    } | null;
  };
  narBeforeGate: { current: number | undefined };
}) {
  const { t } = useTranslation();
  return (
      <details className="mt-3 rounded-lg border border-zinc-300/70 dark:border-white/10 bg-white/40 dark:bg-black/5 p-3">
        <summary className="cursor-pointer text-[10px] font-medium text-zinc-500 uppercase tracking-wider">
          {t('trainingStudio.yue2.method.advancedSettings', 'Advanced')}
        </summary>
        <div className="mt-2 mb-3 max-w-md">
          {resumeChoice ? (
            <p className="text-xs text-zinc-500">
              {t(
                'trainingStudio.yue2.method.optimizerRestored',
                'Optimizer: {{optimizer}} (restored from the selected run)',
                { optimizer: form.optimizer ?? 'adamw-lm' },
              )}
            </p>
          ) : (
            <Yue2OptimizerFields
              joint
              value={{
                optimizer: form.optimizer ?? 'adamw-lm',
                prodigyD0: form.prodigyD0 ?? 1e-6,
                muonLrScale: form.muonLrScale ?? 1,
                muonNsSteps: form.muonNsSteps ?? 5,
                cautious: form.cautious === true,
              }}
              onChange={(patch) => setForm((previous) => ({ ...previous, ...patch }))}
            />
          )}
        </div>
        {form.method === 'tuned' && (
          <p className="mt-1 text-[11px] text-amber-700 dark:text-amber-300">
            {t(
              'trainingStudio.yue2.method.legacyKnobsHint',
              "Legacy runs the previous recipe: a blank field below uses that recipe's own value, not the grey one.",
            )}
          </p>
        )}
        <p className="mt-1 text-[11px] text-zinc-500">
          {t(
            'trainingStudio.yue2.method.baseMatchedKnobsHint',
            "Blank uses the default shown in grey. The report does not state a fine-tuning learning rate or the dropout rates, so those defaults are agreed guesses; the rest are the report's own values.",
          )}
        </p>
        <div className="grid grid-cols-3 md:grid-cols-6 gap-3 mt-2">
          {(
            [
              [
                'lr',
                t('trainingStudio.yue2.method.lr', 'Learning rate'),
                t(
                  'trainingStudio.yue2.method.bmLrInfo',
                  'AdamW peak learning rate for both halves. The report gives full-model rates only (3e-4 joint, annealed to 3e-5), which do not transfer to an adapter; 1e-4 is the agreed default.',
                ),
                'default 1e-4',
              ],
              [
                'warmup',
                t('trainingStudio.yue2.method.warmup', 'Warmup steps'),
                t(
                  'trainingStudio.yue2.method.warmupInfo',
                  "Linear warmup to the peak rate, then cosine decay to a 0.1x floor at the step count. Blank = 3% of the steps, the base's own joint-phase warmup share.",
                ),
                'default 3% of steps',
              ],
              [
                'weightDecay',
                t('trainingStudio.yue2.method.weightDecay', 'Weight decay'),
                t(
                  'trainingStudio.yue2.method.bmWeightDecayInfo',
                  "Decoupled weight decay, as the base's joint phase used.",
                ),
                'default 0.1 (report)',
              ],
              [
                'gradAccum',
                t('trainingStudio.yue2.method.gradAccum', 'Songs per update'),
                t(
                  'trainingStudio.yue2.method.gradAccumInfo',
                  "Gradients of this many songs are averaged before each optimizer update, so one step sees more than one song, as the base's batch of 256 did. Each update takes this many times longer. Fast and Balanced use 4 (about 17 s an update on the 5090 with 60 s decoder crops, 28 s with whole songs), Thorough 8 (about twice that). 1 updates on every song.",
                ),
                'default 4',
              ],
              [
                'arLossWeight',
                t('trainingStudio.yue2.method.arLossWeight', 'Planner loss weight'),
                t(
                  'trainingStudio.yue2.method.arLossWeightInfo',
                  "The planner's cross-entropy is weighted by this against the decoder's flow loss before the shared gradient clip, so it sets how much of the clip the planner takes. The report trains the base at 0.25; 1.0 is the tuned recipe.",
                ),
                'default 0.25 (report)',
              ],
              [
                'beta2',
                t('trainingStudio.yue2.method.beta2', 'Adam beta2'),
                t(
                  'trainingStudio.yue2.method.beta2Info',
                  "How long the optimizer's second moment remembers. The report's joint phase used 0.95; torch's 0.999 is what the tuned recipe uses.",
                ),
                'default 0.95 (report)',
              ],
              [
                'textDropout',
                t('trainingStudio.yue2.method.textDropout', 'Text dropout'),
                t(
                  'trainingStudio.yue2.method.textDropoutInfo',
                  'Share of steps trained with the style text (trigger included) removed and the lyrics kept. The report drops text and lyrics separately or together for guidance but gives no rates; 0.1 is the agreed default.',
                ),
                'default 0.1',
              ],
              [
                'lyricDropout',
                t('trainingStudio.yue2.method.lyricDropout', 'Lyric dropout'),
                t(
                  'trainingStudio.yue2.method.lyricDropoutInfo',
                  'Share of steps trained with the lyrics removed and the style kept, written the way the official instrumental tooling sends a lyric-free request.',
                ),
                'default 0.1',
              ],
              [
                'bothDropout',
                t('trainingStudio.yue2.method.bothDropout', 'Uncond. dropout'),
                t(
                  'trainingStudio.yue2.method.bothDropoutInfo',
                  "Share of steps trained on the bare instruction with no style or lyrics: exactly the prompt the runtime's guidance uses as its unconditional branch.",
                ),
                'default 0.1',
              ],
              [
                'abcDropout',
                t('trainingStudio.yue2.method.abcDropout', 'ABC dropout'),
                t(
                  'trainingStudio.yue2.method.bmAbcDropoutInfo',
                  "Share of steps trained without the lead sheet, matching the report's balanced mix of tasks with and without a score.",
                ),
                'default 0.5 (report)',
              ],
              [
                'narCropFrames',
                t('trainingStudio.yue2.method.narCropFrames', 'Decoder crop (frames)'),
                t(
                  'trainingStudio.yue2.method.bmNarCropInfo',
                  'The decoder trains on this many frames per song (25 per second). 0 trains on the whole song, as the base did (about 12 GB of VRAM and 11-15 s a step on a 4-minute song). Every preset uses 1500, a 60 s crop: about 40% faster, and it scored as well as whole songs in a blind test.',
                ),
                'presets 1500',
              ],
              [
                'arCropFrames',
                t('trainingStudio.yue2.method.arCropFrames', 'Planner crop (frames)'),
                t(
                  'trainingStudio.yue2.method.arCropInfo',
                  'The planner trains on only the first this-many frames of each song (25 per second) instead of the whole song. The planner backward is the largest cost of an update, so this is the biggest speed lever, but the planner then never trains on the rest of the song or its ending, and whole songs are what fixed endings and structure in this recipe. It only applies while the decoder crop is on (not 0), and a song shorter than the decoder crop still trains whole. Untested by ear. 0 or blank trains whole songs.',
                ),
                'default 0 (whole song)',
              ],
            ] as const
          ).map(([key, label, info, meta]) => (
            <label key={key} className="flex flex-col gap-1">
              <ParamLabel
                label={label}
                info={info}
                meta={meta}
                className="text-[10px] font-medium text-zinc-500 uppercase tracking-wider"
                onReset={
                  busy
                    ? undefined
                    : // gradAccum and narCropFrames are NOT blank-default knobs — DEFAULT_FORM
                      // populates both (4, 1500), so an untouched Balanced form already has a
                      // value here and a blanket reset-to-undefined would both show an arrow
                      // on a form nobody touched and, for narCropFrames, flip the preset to
                      // Custom by clearing the decoder crop (activePreset checks it against
                      // 0). The other nine fields are genuinely blank by default.
                      key === 'gradAccum' || key === 'narCropFrames'
                      ? form[key] !== DEFAULT_FORM[key]
                        ? () => set(key, DEFAULT_FORM[key])
                        : undefined
                      : form[key] !== undefined
                        ? () => set(key, undefined)
                        : undefined
                }
              />
              <input
                className={`${input} placeholder:text-zinc-500`}
                type="number"
                step="any"
                placeholder={String(
                  key === 'warmup'
                    ? Math.max(
                        1,
                        Math.round(
                          (Number(form.steps) || 0) * BASE_MATCHED_DEFAULTS.warmupFraction,
                        ),
                      )
                    : BASE_MATCHED_DEFAULTS[key],
                )}
                value={form[key] ?? ''}
                disabled={active || starting || preparing || yue2RunAllActive}
                onChange={(event) =>
                  set(key, event.target.value === '' ? undefined : Number(event.target.value))
                }
              />
            </label>
          ))}
        </div>
        {/* Legacy (tuned) recipe knobs. The server forces its own values under
            base-matched, so the block stays visible but locked there. */}
        <AitkLegacyKnobs form={form} setForm={setForm} set={set} input={input} busy={busy} />
        <AitkPlannerGate
          form={form}
          setForm={setForm}
          set={set}
          input={input}
          busy={busy}
          gate={gate}
          gateResuming={gateResuming}
          holdoutQuery={holdoutQuery}
          narBeforeGateRef={narBeforeGate}
        />
      </details>
  );
}
