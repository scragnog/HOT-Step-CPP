// AitkPlannerGate.tsx — the held-out planner gate controls inside the joint
// card's Advanced section.

import type { Dispatch, SetStateAction } from 'react';
import { useTranslation } from 'react-i18next';
import type { Yue2JointTrainRequest } from '@/services/trainingApi';
import { errorMessage } from '@/utils/format/errorMessage';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { Toggle } from '@/components/shared/controls/Toggle';

export function AitkPlannerGate({
  form,
  setForm,
  set,
  input,
  busy,
  gate,
  gateResuming,
  holdoutQuery,
  narBeforeGateRef,
}: {
  form: Yue2JointTrainRequest;
  setForm: Dispatch<SetStateAction<Yue2JointTrainRequest>>;
  set: <K extends keyof Yue2JointTrainRequest>(
    key: K,
    value: Yue2JointTrainRequest[K],
  ) => void;
  input: string;
  busy: boolean;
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
  narBeforeGateRef: { current: number | undefined };
}) {
  const { t } = useTranslation();
  return (
    <>
        {(() => {
          const label = 'text-[10px] font-medium text-zinc-500 uppercase tracking-wider';
          const locked = busy || gateResuming;
          const gateNum = (
            key: 'every' | 'minEpochs' | 'patience' | 'epsilon' | 'evalSeed',
            name: string,
            info: string,
            meta: string,
          ) => (
            <label key={key} className="flex flex-col gap-1">
              <ParamLabel label={name} info={info} meta={meta} className={label} />
              <input
                className={input}
                type="number"
                step="any"
                placeholder={meta.replace('default ', '')}
                value={String(gate?.[key] ?? '')}
                disabled={locked}
                onChange={(event) =>
                  setForm((previous) => ({
                    ...previous,
                    plannerGate: {
                      ...previous.plannerGate,
                      [key]: event.target.value === '' ? undefined : Number(event.target.value),
                    },
                  }))
                }
              />
            </label>
          );
          const pick = holdoutQuery.data;
          return (
            <div className="mt-4 pt-3 border-t border-zinc-300/70 dark:border-white/10">
              <span className={label}>
                {t('trainingStudio.yue2.method.gateTitle', 'Held-out planner gate')}
              </span>
              <Toggle
                accent="amber"
                className="mt-2"
                checked={!!gate}
                disabled={locked}
                onChange={(checked) => {
                  if (checked) {
                    narBeforeGateRef.current = form.narExtraSteps;
                    setForm((previous) => ({
                      ...previous,
                      plannerGate: {},
                      narExtraSteps:
                        (previous.narExtraSteps ?? 0) > 0 ? previous.narExtraSteps : 250,
                    }));
                  } else
                    setForm((previous) => ({
                      ...previous,
                      plannerGate: undefined,
                      narExtraSteps: narBeforeGateRef.current,
                    }));
                }}
                label={t(
                  'trainingStudio.yue2.method.gateEnable',
                  'Freeze the planner when held-out loss stops improving',
                )}
                info={t(
                  'trainingStudio.yue2.method.gateEnableInfo',
                  'Holds a few songs out of training and scores the planner on them every few updates. Once the minimum epochs have passed, a run of readings that do not beat the best by the epsilon freezes the planner where it is (no rollback); the decoder then trains on for its own budget. Off by default.',
                )}
              />
              {gate && (
                <>
                  <p className="mt-1 text-[11px] text-zinc-500">
                    {t(
                      'trainingStudio.yue2.method.gateStarting',
                      'These are starting settings, not validated ones.',
                    )}{' '}
                    {t(
                      'trainingStudio.yue2.method.gateCost',
                      'Each reading takes about 4 s for 5 held-out songs; checking every 10 updates adds about 25% to the joint phase.',
                    )}
                  </p>
                  <div className="grid grid-cols-3 md:grid-cols-6 gap-3 mt-2">
                    {gateNum(
                      'every',
                      t('trainingStudio.yue2.method.gateEvery', 'Check every'),
                      t(
                        'trainingStudio.yue2.method.gateEveryInfo',
                        'Optimiser updates between held-out readings. Lower reacts sooner and costs more time.',
                      ),
                      'default 10',
                    )}
                    {gateNum(
                      'minEpochs',
                      t('trainingStudio.yue2.method.gateMinEpochs', 'Min epochs'),
                      t(
                        'trainingStudio.yue2.method.gateMinEpochsInfo',
                        'The planner cannot freeze before this many passes over the training songs (the held-out ones do not count).',
                      ),
                      'default 5',
                    )}
                    {gateNum(
                      'patience',
                      t('trainingStudio.yue2.method.gatePatience', 'Patience'),
                      t(
                        'trainingStudio.yue2.method.gatePatienceInfo',
                        'How many readings in a row may fail to beat the best before the planner freezes.',
                      ),
                      'default 3',
                    )}
                    {gateNum(
                      'epsilon',
                      t('trainingStudio.yue2.method.gateEpsilon', 'Epsilon'),
                      t(
                        'trainingStudio.yue2.method.gateEpsilonInfo',
                        'A reading counts as better only if it is below the best by more than this, in absolute cross-entropy.',
                      ),
                      'default 0.001',
                    )}
                    {gateNum(
                      'evalSeed',
                      t('trainingStudio.yue2.method.gateSeed', 'Eval seed'),
                      t(
                        'trainingStudio.yue2.method.gateSeedInfo',
                        'Seeds both the choice of held-out songs and the readings, so every reading scores the same draws.',
                      ),
                      'default 42',
                    )}
                    <label className="flex flex-col gap-1">
                      <ParamLabel
                        label={t(
                          'trainingStudio.yue2.method.gateNarSteps',
                          'Decoder steps after freeze',
                        )}
                        className={label}
                        info={t(
                          'trainingStudio.yue2.method.gateNarStepsInfo',
                          'The most steps the decoder trains alone after the planner freezes. Must be above 0. Updates caps the run as well.',
                        )}
                        meta="default 250"
                      />
                      <input
                        className={input}
                        type="number"
                        step="1"
                        value={String(form.narExtraSteps ?? '')}
                        disabled={locked}
                        onChange={(event) =>
                          set(
                            'narExtraSteps',
                            event.target.value === '' ? undefined : Number(event.target.value),
                          )
                        }
                      />
                    </label>
                  </div>
                  {gateResuming ? (
                    <p className="mt-2 text-[11px] text-zinc-500">
                      {t(
                        'trainingStudio.yue2.method.gateResume',
                        "Resuming keeps the run's own gate settings, held-out songs and decoder budget; no new songs are held out.",
                      )}
                    </p>
                  ) : holdoutQuery.isError ? (
                    <p className="mt-2 text-[11px] text-red-600 dark:text-red-400">
                      {errorMessage(holdoutQuery.error)}
                    </p>
                  ) : pick?.error ? (
                    <p className="mt-2 text-[11px] text-red-600 dark:text-red-400">{pick.error}</p>
                  ) : pick ? (
                    <p className="mt-2 text-[11px] text-zinc-600 dark:text-zinc-400">
                      {t(
                        'trainingStudio.yue2.method.gateHoldout',
                        'Holding out {{count}} of {{songs}} songs ({{training}} left to train on): {{ids}}',
                        {
                          count: pick.holdoutIds.length,
                          songs: pick.songs,
                          training: pick.training,
                          ids: pick.holdoutIds.join(', '),
                        },
                      )}
                    </p>
                  ) : (
                    <p className="mt-2 text-[11px] text-zinc-500">
                      {t('trainingStudio.yue2.method.gateLoading', 'Choosing held-out songs…')}
                    </p>
                  )}
                  {(form.narExtraSteps ?? 0) <= 0 && (
                    <p className="mt-1 text-[11px] text-red-600 dark:text-red-400">
                      {t(
                        'trainingStudio.yue2.method.gateNeedsNar',
                        "Set Decoder steps after freeze above 0: the gate needs the decoder's budget.",
                      )}
                    </p>
                  )}
                </>
              )}
            </div>
          );
        })()}
    </>
  );
}
