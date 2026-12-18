import { useTranslation } from 'react-i18next';
import { MidiGridPlaceholder } from '../MidiExportPanel';
import { MidiSoundFontPicker } from '../MidiSoundFontPicker';
import { MidiFullVelocity } from '../MidiTrackControls';

/** The right-hand column before a job is picked: the same chrome, disabled. */
export function MidiEmptyWorkspace() {
  const { t } = useTranslation();
  return (
    <>
      <div className="min-h-64 min-w-0 rounded-xl border border-zinc-200 dark:border-white/5 bg-white dark:bg-zinc-900 p-6 flex items-center justify-center text-center text-sm text-zinc-500 dark:text-zinc-400">
        {t('midiStudio.emptyWorkspace')}
      </div>
      <fieldset disabled className="min-w-0 flex flex-col gap-4 opacity-50">
        <MidiGridPlaceholder />
        <div className="rounded-xl border border-zinc-200 dark:border-white/5 bg-white dark:bg-zinc-900 p-4">
          <MidiFullVelocity checked={false} disabled onChange={() => {}} />
        </div>
        <div className="rounded-xl border border-zinc-200 dark:border-white/5 bg-white dark:bg-zinc-900 p-4">
          <MidiSoundFontPicker />
        </div>
        <button
          disabled
          className="rounded-lg bg-pink-500 px-4 py-2 text-sm font-semibold text-white"
        >
          {t('midiStudio.downloadMid')}
        </button>
      </fieldset>
    </>
  );
}
