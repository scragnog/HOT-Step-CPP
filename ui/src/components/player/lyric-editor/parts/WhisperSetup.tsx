// WhisperSetup.tsx — the dead end after a missing `whisper-cli`, made
// actionable.
//
// The aligner needs Whisper for *when* and the CTC weights for *where*, and on
// Linux and WSL nothing downloads Whisper. A run then answers with a build
// instruction and the editor has no timings to offer: the actor is left holding
// an error string. This panel repeats the server's own reason — it names every
// path that was searched — and then the three steps that end the dead end, with
// the troubleshooting page as the long form.
//
// The test that recognises the failure is `model/alignRun.ts`'s
// `isWhisperMissing`: the run's error wording belongs with the run's model.
import React from 'react';
import { ExternalLink, Wrench } from 'lucide-react';
import { useTranslation } from 'react-i18next';

/** The long form: docs/user/troubleshooting.md, § Whisper lyrics finds no executable. */
const TROUBLESHOOTING_URL =
  'https://github.com/scragnog/HOT-Step-CPP/blob/master/docs/user/troubleshooting.md#whisper-lyrics-finds-no-executable';

export const WhisperSetup: React.FC<{ reason: string }> = ({ reason }) => {
  const { t } = useTranslation();
  return (
    <div
      role="alert"
      className="shrink-0 border-t border-amber-500/40 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-900 dark:text-amber-200"
    >
      <div className="flex items-center gap-1 font-semibold">
        <Wrench size={12} />
        {t(
          'lyrics.editor.whisperMissing',
          'Whisper is not installed, so the aligner cannot hear this track',
        )}
      </div>
      {/* The server's own reason, unchanged: it lists the exact binary path it
          looked for, which is the only value anyone can act on. */}
      <p className="mt-1 select-text opacity-80">{reason}</p>
      <ol className="mt-1 list-decimal space-y-0.5 pl-4 opacity-80">
        <li>
          {t(
            'lyrics.editor.whisperStepBuild',
            'Build whisper.cpp once for this platform: cmake -B build -DGGML_CUDA=1 -DBUILD_SHARED_LIBS=OFF, then cmake --build build -j --config Release.',
          )}
        </li>
        <li>
          {t(
            'lyrics.editor.whisperStepPlace',
            'Copy build/bin/whisper-cli into the data folder’s tools/whisper/, or set WHISPER_EXE in its settings/.env to the binary’s absolute path.',
          )}
        </li>
        <li>
          {t(
            'lyrics.editor.whisperStepRetry',
            'Run Align my lyrics again. A copied binary is found on the next request; a changed WHISPER_EXE takes effect when the setting is saved.',
          )}
        </li>
      </ol>
      <a
        href={TROUBLESHOOTING_URL}
        target="_blank"
        rel="noreferrer"
        className="mt-1 inline-flex items-center gap-1 underline underline-offset-2 hover:opacity-80"
      >
        {t('lyrics.editor.whisperGuide', 'Open the troubleshooting guide')}
        <ExternalLink size={10} />
      </a>
    </div>
  );
};
