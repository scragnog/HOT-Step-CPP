// EnhancePanel.tsx — optional cloud enhancement steps
//
// Genius lyrics + LLM caption rewrite. Each button is replaced by a hint row
// when its capability is missing — nothing leaves the machine unless pressed.

import React, { useState } from 'react';
import { ChevronDown, ChevronRight, Cloud, ListChecks, Loader2, Sparkles } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { Toggle } from '@/components/shared/controls/Toggle';
import { useTrainingStore } from '@/stores/trainingStore';
import { useTrainingCapabilities } from '@/queries/training-data/hooks';
import { CARD } from '@/components/training-studio/lib/yue2CardUi';

interface EnhancePanelProps {
  /** Restrict the run to the grid selection when non-empty. */
  selectedSampleIds: string[];
  disabled: boolean;
  /** A trainer owns the engine: MOSS captioning is blocked, cloud captioning
   *  and Genius still run (network lane). */
  engineBusy?: boolean;
}

export const EnhancePanel: React.FC<EnhancePanelProps> = ({
  selectedSampleIds,
  disabled,
  engineBusy = false,
}) => {
  const { t } = useTranslation();
  const { data: caps } = useTrainingCapabilities();
  const startGenius = useTrainingStore((s) => s.startGenius);
  const startNormaliseLyrics = useTrainingStore((s) => s.startNormaliseLyrics);
  const startCaption = useTrainingStore((s) => s.startCaption);
  const startYue2Caption = useTrainingStore((s) => s.startYue2Caption);

  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState<'genius' | 'caption' | 'yue2' | 'normalise' | null>(null);
  // Untagged lyrics get sections from the audio (Music Flamingo) — needs the card.
  const [retag, setRetag] = useState(true);
  const flamingoOk = !!caps?.flamingo?.available;
  const [provider, setProvider] = useState('');
  const [model, setModel] = useState('');

  // MOSS is not an LLM provider — no API key, no model list — but it belongs in
  // the same dropdown because it answers the same question the user is asking:
  // who writes the caption? Listed first because it is the only option that
  // actually hears the track rather than rewriting the local analysis.
  //
  // It does NOT become the default just by being available: `defaultProvider`
  // still wins if it resolves, so an existing Gemini setup is left alone. MOSS
  // is only auto-selected when nothing else is configured.
  const mossProvider = caps?.moss.available
    ? {
        id: 'moss',
        name: 'MOSS-Music 8B — local, hears the audio',
        available: true,
        models: [] as string[],
        defaultModel: '',
      }
    : null;
  const flamingoProvider = caps?.flamingo?.available
    ? {
        id: 'flamingo',
        name: 'Music Flamingo — local, hears the audio',
        available: true,
        models: [] as string[],
        defaultModel: '',
      }
    : null;
  const providers = [
    ...(mossProvider ? [mossProvider] : []),
    ...(flamingoProvider ? [flamingoProvider] : []),
    ...(caps?.llm.providers.filter((p) => p.available) ?? []),
  ];
  const activeProvider =
    providers.find((p) => p.id === (provider || caps?.llm.defaultProvider)) ?? providers[0];
  // "Moss" here means any local audio model: same card needs, no model list,
  // no text-only modes.
  const isMoss = activeProvider?.id === 'moss' || activeProvider?.id === 'flamingo';

  const scoped = selectedSampleIds.length > 0 ? { sampleIds: selectedSampleIds } : {};

  const runGenius = async () => {
    setBusy('genius');
    try {
      await startGenius({ ...scoped });
    } finally {
      setBusy(null);
    }
  };

  const runNormalise = async () => {
    setBusy('normalise');
    try {
      await startNormaliseLyrics({ ...scoped, retag: retag && flamingoOk });
    } finally {
      setBusy(null);
    }
  };

  const runCaption = async () => {
    setBusy('caption');
    try {
      await startCaption({
        ...scoped,
        provider: activeProvider?.id,
        model: model || activeProvider?.defaultModel,
      });
    } finally {
      setBusy(null);
    }
  };

  // Text-only rewrite of the label facts + ACE caption into the planner's
  // one-sentence shape. Any chat provider; MOSS has no such mode.
  const runYue2Caption = async () => {
    setBusy('yue2');
    try {
      await startYue2Caption({
        ...scoped,
        provider: activeProvider?.id,
        model: model || activeProvider?.defaultModel,
      });
    } finally {
      setBusy(null);
    }
  };

  const btn =
    'flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition-colors disabled:opacity-40 disabled:cursor-not-allowed';

  return (
    <div className={CARD}>
      <button
        onClick={() => setOpen((o) => !o)}
        className="w-full flex items-center gap-2 text-left"
      >
        {open ? (
          <ChevronDown size={14} className="text-zinc-500" />
        ) : (
          <ChevronRight size={14} className="text-zinc-500" />
        )}
        <Cloud size={15} className="text-sky-500" />
        <span className="text-sm font-bold text-zinc-900 dark:text-white flex-1">
          {t('trainingStudio.enhance.title')}
        </span>
      </button>

      {open && (
        <div className="mt-3 flex flex-col gap-4">
          <p className="text-xs text-zinc-600 dark:text-zinc-400">
            {t('trainingStudio.enhance.subtitle')}
          </p>

          {/* Lyric tags: one vocabulary for every source */}
          <div className="flex flex-col gap-1.5">
            <button
              onClick={() => void runNormalise()}
              disabled={disabled || busy !== null || (engineBusy && retag && flamingoOk)}
              data-tooltip={
                engineBusy && retag && flamingoOk
                  ? t(
                      'trainingStudio.enhance.normaliseBlocked',
                      'Recovering sections from audio needs the card, which the running training job owns. Turn it off or wait.',
                    )
                  : undefined
              }
              className={`${btn} self-start bg-emerald-500/10 border border-emerald-500/20 text-emerald-500 hover:bg-emerald-500/20`}
            >
              {busy === 'normalise' ? (
                <Loader2 size={13} className="animate-spin" />
              ) : (
                <ListChecks size={13} />
              )}
              {t('trainingStudio.enhance.normaliseLyrics', 'Normalise lyric tags')}
            </button>
            <span className="text-[11px] text-zinc-500">
              {t(
                'trainingStudio.enhance.normaliseLyricsHint',
                'Rewrites every section tag to [Intro] [Verse] [Pre-Chorus] [Chorus] [Post-Chorus] [Bridge] [Breakdown] [Interlude] [Instrumental] [Outro], unnumbered. Speaker tags and stage directions go; the words stay. Each changed sidecar is backed up first.',
              )}
            </span>
            <Toggle
              accent="amber"
              checked={retag && flamingoOk}
              disabled={!flamingoOk}
              onChange={setRetag}
              label={t(
                'trainingStudio.enhance.retag',
                'Recover missing sections from the audio (Music Flamingo)',
              )}
              info={t(
                'trainingStudio.enhance.retagInfo',
                'For lyrics with no section tags at all: Music Flamingo transcribes the track with tags, the transcript is lined up with your lyrics word by word, and the section starts are copied across. Your words are kept. About 5 seconds a track on the GPU.',
              )}
              defaultValue={true}
            />
          </div>

          {/* Genius */}
          <div className="flex flex-col gap-1.5">
            {caps?.genius.configured ? (
              <>
                <button
                  onClick={() => void runGenius()}
                  disabled={disabled || busy !== null}
                  className={`${btn} self-start bg-pink-500/10 border border-pink-500/20 text-pink-500 hover:bg-pink-500/20`}
                >
                  {busy === 'genius' ? (
                    <Loader2 size={13} className="animate-spin" />
                  ) : (
                    <Sparkles size={13} />
                  )}
                  {t('trainingStudio.enhance.genius')}
                </button>
                <span className="text-[11px] text-zinc-500">
                  {t('trainingStudio.enhance.geniusHint')}
                </span>
              </>
            ) : (
              <div className="text-[11px] text-zinc-500 px-3 py-2 rounded-lg border border-zinc-200 dark:border-white/5 bg-zinc-50 dark:bg-black/20">
                {t('trainingStudio.enhance.geniusMissing')}
              </div>
            )}
          </div>

          {/* LLM caption */}
          <div className="flex flex-col gap-1.5">
            {/* MOSS needs no credentials, so `llm.configured` must not gate the
                whole block — otherwise the one provider that works offline is
                hidden precisely when no API key is set. */}
            {(caps?.llm.configured || caps?.moss.available) && activeProvider ? (
              <>
                <div className="flex items-end gap-2 flex-wrap">
                  <div className="flex flex-col gap-1 min-w-40">
                    <span className="text-[11px] font-semibold text-zinc-600 dark:text-zinc-400">
                      {t('trainingStudio.enhance.provider')}
                    </span>
                    <StyledSelect
                      accent="amber"
                      size="sm"
                      value={activeProvider.id}
                      onChange={(v) => {
                        setProvider(v);
                        setModel('');
                      }}
                      options={providers.map((p) => ({ value: p.id, label: p.name }))}
                    />
                    {/* Same reason as LabelPanel: the server knows whether the
                        binary or the weights are missing, and silently dropping
                        that leaves the user hunting for a provider that cannot
                        appear. */}
                    {!caps?.moss.available && caps?.moss.missing && (
                      <span className="text-[10px] text-zinc-500">
                        MOSS (local) unavailable: {caps.moss.missing}
                      </span>
                    )}
                  </div>
                  {/* MOSS is one fixed local model — an empty picker beside it
                      reads as "still loading", so it is omitted entirely. */}
                  {!isMoss && (
                    <div className="flex flex-col gap-1 min-w-48">
                      <span className="text-[11px] font-semibold text-zinc-600 dark:text-zinc-400">
                        {t('trainingStudio.enhance.model')}
                      </span>
                      <StyledSelect
                        accent="amber"
                        size="sm"
                        value={model || activeProvider.defaultModel}
                        onChange={(v) => setModel(v)}
                        options={activeProvider.models.map((m) => ({ value: m, label: m }))}
                        searchPlaceholder="Filter models…"
                      />
                    </div>
                  )}
                  <button
                    onClick={() => void runCaption()}
                    disabled={disabled || busy !== null || (engineBusy && isMoss)}
                    data-tooltip={
                      engineBusy && isMoss
                        ? t(
                            'trainingStudio.label.mossBlocked',
                            'MOSS needs the engine, which the running training job owns. Pick a cloud captioner or wait.',
                          )
                        : undefined
                    }
                    className={`${btn} bg-violet-500/10 border border-violet-500/20 text-violet-500 hover:bg-violet-500/20`}
                  >
                    {busy === 'caption' ? (
                      <Loader2 size={13} className="animate-spin" />
                    ) : (
                      <Sparkles size={13} />
                    )}
                    {t('trainingStudio.enhance.caption')}
                  </button>
                  <button
                    onClick={() => void runYue2Caption()}
                    disabled={disabled || busy !== null || isMoss}
                    data-tooltip={
                      isMoss
                        ? t(
                            'trainingStudio.enhance.yue2CaptionMossBlocked',
                            'The YuE2 caption is a text rewrite of the existing label; pick a chat provider (MOSS has no such mode).',
                          )
                        : t(
                            'trainingStudio.enhance.yue2CaptionTitle',
                            "Write <stem>.yue2.txt: one sentence in the YuE2 planner's order — language, genre, vocal, instruments, mood, production, BPM",
                          )
                    }
                    className={`${btn} bg-cyan-500/10 border border-cyan-500/20 text-cyan-600 dark:text-cyan-400 hover:bg-cyan-500/20`}
                  >
                    {busy === 'yue2' ? (
                      <Loader2 size={13} className="animate-spin" />
                    ) : (
                      <Sparkles size={13} />
                    )}
                    {t('trainingStudio.enhance.yue2Caption', 'YuE2 caption')}
                  </button>
                </div>
                <span className="text-[11px] text-zinc-500">
                  {t('trainingStudio.enhance.captionHint')}
                </span>
                <span className="text-[11px] text-zinc-500">
                  {t(
                    'trainingStudio.enhance.yue2CaptionHint',
                    'YuE2 caption: the caption run above already writes one per track — this button backfills tracks labeled before it, or rewrites them. Preprocess with clip captions set to the YuE2 mode to train on them.',
                  )}
                </span>
              </>
            ) : (
              <div className="text-[11px] text-zinc-500 px-3 py-2 rounded-lg border border-zinc-200 dark:border-white/5 bg-zinc-50 dark:bg-black/20">
                {t('trainingStudio.enhance.captionMissing')}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};

