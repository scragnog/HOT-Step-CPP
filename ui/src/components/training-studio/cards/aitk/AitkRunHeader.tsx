// AitkRunHeader.tsx — the resume picker, auto-caption controls, calibration
// toggle and the notices under them on the joint training card.

import type { Dispatch, SetStateAction } from 'react';
import { useTranslation } from 'react-i18next';
import { Loader2 } from 'lucide-react';
import type {
  TrainingJobSummary,
  Yue2AitkRunRecord,
  Yue2JointTrainRequest,
} from '@/services/trainingApi';
import { formatDateTime } from '@/utils/format/dateUtils';
import { formatLoss } from '@/utils/format/format';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { Toggle } from '@/components/shared/controls/Toggle';

export function AitkRunHeader({
  form,
  setForm,
  set,
  resumeChoice,
  selectResume,
  aitkRuns,
  active,
  preparing,
  starting,
  yue2RunAllActive,
  autoCaption,
  captionDefault,
  captionProvider,
  gemini,
  mossOk,
  captioning,
  lyricTiming,
  cursorReady,
}: {
  form: Yue2JointTrainRequest;
  setForm: Dispatch<SetStateAction<Yue2JointTrainRequest>>;
  set: <K extends keyof Yue2JointTrainRequest>(
    key: K,
    value: Yue2JointTrainRequest[K],
  ) => void;
  resumeChoice: string;
  selectResume: (value: string) => void;
  aitkRuns: Yue2AitkRunRecord[];
  active: boolean;
  preparing: boolean;
  starting: boolean;
  yue2RunAllActive: boolean;
  autoCaption: { provider: 'gemini' | 'moss'; model?: string } | null;
  captionDefault: 'gemini' | 'moss' | null;
  captionProvider: 'gemini' | 'moss' | null;
  gemini?: { models: string[]; defaultModel: string };
  mossOk: boolean;
  captioning: TrainingJobSummary | null;
  lyricTiming: boolean;
  cursorReady: boolean;
}) {
  const { t } = useTranslation();
  return (
    <>
      <div className="mt-4 grid grid-cols-1 md:grid-cols-2 gap-4 items-start">
        <div>
          <label className="flex flex-col gap-1">
            <ParamLabel
              rootClassName="flex items-center h-4"
              label={t('trainingStudio.yue2.method.resumePrevious', 'Resume a previous run')}
              className="text-[10px] font-medium text-zinc-500 uppercase tracking-wider"
              info={t(
                'trainingStudio.yue2.method.resumePreviousInfo',
                'Continues an earlier run from a saved optimizer checkpoint, with the original dataset, base, optimizer and adapter settings restored. Pick "Start a new run" to train from scratch instead; a run with no saved optimizer state, or one still running, cannot be resumed.',
              )}
            />
            <StyledSelect
              accent="amber"
              value={resumeChoice}
              disabled={active || preparing || starting || yue2RunAllActive}
              onChange={selectResume}
              placeholder={t('trainingStudio.yue2.method.resumeStartNew', 'Start a new run')}
              className="w-full"
              options={[
                {
                  value: '',
                  label: t('trainingStudio.yue2.method.resumeStartNew', 'Start a new run'),
                },
                ...aitkRuns.flatMap((run) =>
                  run.checkpoints
                    .filter((checkpoint) => !!checkpoint.optimizerPath)
                    .map((checkpoint) => ({
                      value: `${run.jobId}|${checkpoint.step}`,
                      label: `${formatDateTime(run.createdAt)} · step ${checkpoint.step}${checkpoint.loss !== undefined ? ` · 20-step ${checkpoint.decoderOnly ? 'decoder ' : ''}mean loss ${formatLoss(checkpoint.loss)}` : ''} · ${run.status}${run.resumeError ? ` — ${run.resumeError}` : ''}${run.live ? ' — running' : ''}`,
                      disabled: !!run.resumeError || run.live,
                    })),
                ),
                ...aitkRuns
                  .filter(
                    (run) => !run.checkpoints.some((checkpoint) => !!checkpoint.optimizerPath),
                  )
                  .map((run) => ({
                    value: `unavailable:${run.jobId}`,
                    label: `${formatDateTime(run.createdAt)} · ${run.resumeError || 'No saved optimizer checkpoint'}`,
                    disabled: true,
                  })),
              ]}
            />
          </label>
          {!resumeChoice && (
            <input
              className="mt-2 w-full px-3 py-2 rounded-xl bg-zinc-100 dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 text-sm text-zinc-800 dark:text-zinc-200 placeholder:text-zinc-500 outline-none focus:border-amber-500/50 focus:ring-1 focus:ring-amber-500/20 disabled:opacity-50"
              value={form.resume ?? ''}
              disabled={active || starting || preparing || yue2RunAllActive}
              onChange={(event) => set('resume', event.target.value)}
              placeholder={t(
                'trainingStudio.yue2.method.resumeManual',
                'Or paste a resume record path (optional)',
              )}
              data-tooltip={t(
                'trainingStudio.yue2.method.resumeInfo',
                'The saved resume record of a previous run, to continue it without picking it from the Resume list above. Leave blank to start a new run.',
              )}
            />
          )}
          {resumeChoice && (
            <p className="mt-1 text-[11px] text-zinc-500">
              The server restores the original dataset, base, optimizer and adapter settings. Set
              Steps to the total step you want to reach.
            </p>
          )}
        </div>
        <div className="flex flex-col gap-1">
          <div className="flex items-center gap-2 h-4">
            <Toggle
              size="sm"
              accent="amber"
              checked={!!autoCaption}
              disabled={
                !captionDefault ||
                !!resumeChoice ||
                active ||
                preparing ||
                starting ||
                yue2RunAllActive
              }
              onChange={(checked) =>
                setForm((previous) => ({
                  ...previous,
                  autoCaption: checked ? { provider: captionProvider ?? 'gemini' } : false,
                }))
              }
              aria-label={t(
                'trainingStudio.yue2.method.autoCaption',
                'Caption tracks that have no YuE2 caption',
              )}
            />
            <ParamLabel
              label={t(
                'trainingStudio.yue2.method.autoCaption',
                'Caption tracks that have no YuE2 caption',
              )}
              className="text-[10px] font-medium text-zinc-500 uppercase tracking-wider"
              info={
                captionDefault
                  ? t(
                      'trainingStudio.yue2.method.autoCaptionHint',
                      'Before training, tracks without a .yue2.txt are re-captioned from the audio (ACE, MM3 and YuE2 captions; lyrics and BPM are left alone). Skipped when every track has one. Off: trains on the long ACE caption for those tracks instead.',
                    )
                  : t(
                      'trainingStudio.yue2.method.autoCaptionNone',
                      'No captioner available: add a Gemini key in Settings → AI Services or install MOSS. Tracks without a .yue2.txt train on the long ACE caption.',
                    )
              }
            />
          </div>
          {autoCaption && (
            <div className="flex flex-col gap-2 ml-6">
              <StyledSelect
                accent="amber"
                value={autoCaption.provider}
                disabled={active || preparing || starting || yue2RunAllActive}
                onChange={(value) =>
                  setForm((previous) => ({ ...previous, autoCaption: { provider: value } }))
                }
                options={[
                  ...(gemini
                    ? [
                        {
                          value: 'gemini' as const,
                          label: t(
                            'trainingStudio.yue2.method.captionGemini',
                            'Gemini (cloud, hears the audio)',
                          ),
                        },
                      ]
                    : []),
                  ...(mossOk
                    ? [
                        {
                          value: 'moss' as const,
                          label: t(
                            'trainingStudio.yue2.method.captionMoss',
                            'MOSS (local, hears the audio)',
                          ),
                        },
                      ]
                    : []),
                ]}
                className="w-full"
              />
              {autoCaption.provider === 'gemini' && gemini && gemini.models.length > 0 && (
                <StyledSelect
                  accent="amber"
                  value={autoCaption.model || gemini.defaultModel}
                  disabled={active || preparing || starting || yue2RunAllActive}
                  onChange={(value) =>
                    setForm((previous) => ({
                      ...previous,
                      autoCaption: { provider: 'gemini', model: value },
                    }))
                  }
                  options={gemini.models.map((m) => ({ value: m, label: m }))}
                  className="w-full"
                />
              )}
            </div>
          )}
          {form.method === 'base-matched' && (
            <div className="flex items-center gap-2 h-4">
              <Toggle
                size="sm"
                accent="amber"
                checked={form.calibrated === true}
                disabled={!!resumeChoice || active || preparing || starting || yue2RunAllActive}
                onChange={(checked) =>
                  setForm((previous) => ({ ...previous, calibrated: checked }))
                }
                aria-label={t(
                  'trainingStudio.yue2.method.calibrated',
                  'Dataset-Calibrated Training',
                )}
              />
              <ParamLabel
                label={t('trainingStudio.yue2.method.calibrated', 'Dataset-Calibrated Training')}
                className="text-[10px] font-medium text-zinc-500 uppercase tracking-wider"
                info={t(
                  'trainingStudio.yue2.method.calibratedInfo',
                  "Experimental. Scales updates and the preset checkpoint interval by the dataset's audio minutes divided by 45, between 0.6 and 2 times. A checkpoint interval you enter stays as entered. Applies to new base-matched runs, including batches.",
                )}
              />
            </div>
          )}
        </div>
      </div>
      {captioning && (
        <p className="mt-2 text-[11px] text-amber-700 dark:text-amber-300 flex items-center gap-1.5">
          <Loader2 size={12} className="animate-spin" />
          {t(
            'trainingStudio.yue2.method.captioning',
            'Captioning tracks without a YuE2 caption: {{done}} / {{total}}',
            { done: captioning.done, total: captioning.total },
          )}
        </p>
      )}
      {lyricTiming && !cursorReady && (
        <p className="mt-2 text-[11px] text-amber-700 dark:text-amber-300">
          {t(
            'trainingStudio.yue2.method.lyricTimingNeedsAlignment',
            'Run vocal stems and lyric alignment above before starting with timing supervision enabled.',
          )}
        </p>
      )}
    </>
  );
}
