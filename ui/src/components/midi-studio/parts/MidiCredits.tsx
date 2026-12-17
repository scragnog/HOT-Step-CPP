import { ExternalLink } from 'lucide-react';
import { useTranslation } from 'react-i18next';

/** Attribution for the MuScriptor model the native MIDI engine ports. */
export function MidiCredits() {
  const { t } = useTranslation();
  return (
    <div className="rounded-xl border border-zinc-200 dark:border-white/5 bg-zinc-50 dark:bg-black/20 p-4 text-xs text-zinc-500 dark:text-zinc-400 leading-relaxed">
      <div className="font-semibold text-zinc-700 dark:text-zinc-300 mb-1">
        {t('midiStudio.creditsTitle')}
      </div>
      <p>
        {t('midiStudio.creditsBody')}{' '}
        <span className="text-zinc-700 dark:text-zinc-300">
          Simon Rouard, Michael Krause, Axel Roebel, Carl-Johann Simon-Gabriel, Alexandre Défossez
        </span>
        .
      </p>
      <div className="flex flex-wrap gap-x-4 gap-y-1 mt-2">
        <a
          href="https://github.com/muscriptor/muscriptor"
          target="_blank"
          rel="noreferrer"
          className="flex items-center gap-1 text-pink-600 dark:text-pink-400 hover:underline"
        >
          <ExternalLink size={11} /> GitHub
        </a>
        <a
          href="https://arxiv.org/abs/2607.08168"
          target="_blank"
          rel="noreferrer"
          className="flex items-center gap-1 text-pink-600 dark:text-pink-400 hover:underline"
        >
          <ExternalLink size={11} /> {t('midiStudio.paper')}
        </a>
        <a
          href="https://muscriptor.kyutai.org/"
          target="_blank"
          rel="noreferrer"
          className="flex items-center gap-1 text-pink-600 dark:text-pink-400 hover:underline"
        >
          <ExternalLink size={11} /> {t('midiStudio.demo')}
        </a>
      </div>
      <p className="mt-2 opacity-80">{t('midiStudio.licenseNote')}</p>
    </div>
  );
}
