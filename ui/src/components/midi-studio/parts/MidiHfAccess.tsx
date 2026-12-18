import { CheckCircle2, ExternalLink, KeyRound, Loader2 } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import {
  HF_MODEL_URLS,
  HF_TOKEN_SETTINGS_URL,
  type MidiStudioStatus,
  type MuscriptorModel,
} from '@/services/midiStudioApi';

interface Props {
  status: MidiStudioStatus;
  showTokenEditor: boolean;
  onShowTokenEditor: (show: boolean) => void;
  tokenInput: string;
  onTokenInputChange: (value: string) => void;
  tokenError: string;
  saving: boolean;
  onSave: (token: string) => void;
}

/** Hugging Face model access: the card collapses to a slim row once a token is saved. */
export function MidiHfAccess({
  status,
  showTokenEditor,
  onShowTokenEditor,
  tokenInput,
  onTokenInputChange,
  tokenError,
  saving,
  onSave,
}: Props) {
  const { t } = useTranslation();
  return (
    <>
      {status.hfTokenSet && !showTokenEditor && (
        <div className="rounded-xl border border-zinc-200 dark:border-white/5 bg-white dark:bg-zinc-900 px-4 py-2.5 flex items-center gap-3 flex-wrap text-xs">
          <span className="flex items-center gap-2 font-semibold text-zinc-900 dark:text-white">
            <KeyRound size={14} className="text-pink-500 dark:text-pink-400" />
            {t('midiStudio.hfAccessTitle')}
          </span>
          <span className="flex items-center gap-1 font-medium text-emerald-600 dark:text-emerald-400">
            <CheckCircle2 size={12} /> {t('midiStudio.hfTokenSaved')}
          </span>
          <span className="flex-1" />
          <button
            onClick={() => onShowTokenEditor(true)}
            className="text-zinc-500 dark:text-zinc-400 hover:text-pink-600 dark:hover:text-pink-400 hover:underline"
          >
            {t('midiStudio.hfChangeToken')}
          </button>
        </div>
      )}
      {(!status.hfTokenSet || showTokenEditor) && (
        <div className="rounded-xl border border-zinc-200 dark:border-white/5 bg-white dark:bg-zinc-900 p-4">
          <div className="text-sm font-semibold text-zinc-900 dark:text-white mb-1 flex items-center gap-2">
            <KeyRound size={15} className="text-pink-500 dark:text-pink-400" />
            {t('midiStudio.hfAccessTitle')}
            {status.hfTokenSet && (
              <span className="flex items-center gap-1 text-[11px] font-medium text-emerald-600 dark:text-emerald-400">
                <CheckCircle2 size={12} /> {t('midiStudio.hfTokenSaved')}
              </span>
            )}
          </div>
          <p className="text-xs text-zinc-500 dark:text-zinc-400 leading-relaxed">
            {t('midiStudio.hfAccessBody')}
          </p>
          <div className="flex flex-wrap gap-x-4 gap-y-1 mt-2 text-xs">
            {(Object.keys(HF_MODEL_URLS) as MuscriptorModel[]).map((m) => (
              <a
                key={m}
                href={HF_MODEL_URLS[m]}
                target="_blank"
                rel="noreferrer"
                className="flex items-center gap-1 text-pink-600 dark:text-pink-400 hover:underline capitalize"
              >
                <ExternalLink size={11} /> {m}
              </a>
            ))}
            <a
              href={HF_TOKEN_SETTINGS_URL}
              target="_blank"
              rel="noreferrer"
              className="flex items-center gap-1 text-pink-600 dark:text-pink-400 hover:underline"
            >
              <ExternalLink size={11} /> {t('midiStudio.hfGetToken')}
            </a>
          </div>
          <div className="mt-3 flex items-center gap-2 flex-wrap">
            <input
              type="password"
              value={tokenInput}
              onChange={(e) => onTokenInputChange(e.target.value)}
              placeholder={t('midiStudio.hfTokenPlaceholder')}
              className="flex-1 min-w-0 px-3 py-2 rounded-lg text-xs bg-zinc-100 dark:bg-black/30 border border-zinc-200 dark:border-white/10 text-zinc-900 dark:text-white placeholder-zinc-400 outline-none focus:border-pink-500/40"
            />
            <button
              onClick={() => onSave(tokenInput)}
              disabled={saving || !tokenInput.trim()}
              className="px-4 py-2 rounded-lg text-xs font-semibold bg-pink-500 hover:bg-pink-400 text-white disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
            >
              {saving ? (
                <Loader2 size={13} className="animate-spin" />
              ) : (
                t('midiStudio.hfTokenSave')
              )}
            </button>
            {status.hfTokenSet && (
              <button
                onClick={() => onSave('')}
                disabled={saving}
                className="px-3 py-2 rounded-lg text-xs font-medium text-zinc-500 dark:text-zinc-400 hover:text-red-500 border border-zinc-200 dark:border-white/10 transition-colors"
              >
                {t('midiStudio.hfTokenClear')}
              </button>
            )}
          </div>
          {tokenError && (
            <div className="mt-2 text-xs text-red-500 dark:text-red-400">{tokenError}</div>
          )}
          <p className="text-[11px] text-zinc-400 dark:text-zinc-500 mt-2">
            {t('midiStudio.hfTokenNote')}
          </p>
        </div>
      )}
    </>
  );
}
