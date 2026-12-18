import { useTranslation } from 'react-i18next';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { SectionPlayPopup } from '@/components/cover-studio/lyrics/SectionPlayback';
import { IMPROV_BARS, IMPROV_COLOUR } from '../yue2BuildModel';
import type { PageProps } from '../buildPageTypes';
import type { useBuildState } from '../hooks/useBuildState';

export function BuildSourceBar({
  p,
  b,
}: {
  p: PageProps;
  b: ReturnType<typeof useBuildState>;
}) {
  const { t } = useTranslation();
  const {
    items,
    nextSource,
    sourcePopup,
    editable,
    colours,
    bars,
    add,
    selectAddedRef,
    edit,
    improvBars,
    setImprovBars,
    section,
    sourceLoop,
    setSourceLoop,
    stop,
    sourceBars,
  } = b;
  return (
    <>
      <div className="flex items-center gap-2 text-xs text-zinc-500">
        <span className="font-semibold uppercase tracking-wide">Source</span>
        <span className="ml-auto">
          Click a section to add it to the end of the song; repeat it as often as you like.
        </span>
        <span
          className="flex items-center rounded-md border-t-4"
          style={{ borderColor: IMPROV_COLOUR, backgroundColor: `${IMPROV_COLOUR}22` }}
        >
          <button
            type="button"
            disabled={!editable}
            onClick={() => {
              selectAddedRef.current = true;
              edit({ improv: improvBars });
            }}
            data-tooltip="Adds bars the model makes up itself to the end of the song: its takes compose them without the score or the lyrics, then the next section follows the score again."
            className="px-2 py-1 text-[11px] font-semibold text-zinc-800 dark:text-zinc-100 disabled:opacity-40"
          >
            + Improv
          </button>
          <div className="w-24">
            <StyledSelect
              accent="purple"
              size="sm"
              aria-label="Improv length in bars"
              value={improvBars}
              disabled={!editable}
              onChange={(v) => setImprovBars(Number(v))}
              options={IMPROV_BARS.map((n) => ({ value: n, label: `${n} bars` }))}
            />
          </div>
        </span>
      </div>
      <div className="flex gap-1 select-none" aria-label="Source sections">
        {p.sections.map((src, i) => {
          const uses = items.filter((x) => x.section === i).length;
          const upNext = i === nextSource;
          return (
            <div
              key={`${src.label}-${src.startBar}`}
              className="flex min-w-0"
              style={{ flexGrow: Math.max(1, bars(i)), flexBasis: 0 }}
              onMouseEnter={(e) => sourcePopup.show(i, e.currentTarget)}
              onMouseLeave={sourcePopup.close}
            >
              <button
                type="button"
                disabled={!editable}
                onClick={() => add(i)}
                aria-label={`Add ${src.label} to the end of the song`}
                style={{ borderColor: colours[i], backgroundColor: `${colours[i]}22` }}
                className={`w-full min-w-0 rounded-md border-t-4 px-1.5 py-1 text-left disabled:opacity-40 ${upNext ? 'outline-dashed outline-1 outline-offset-1 outline-pink-500' : ''}`}
              >
                <p className="truncate text-[11px] font-semibold text-zinc-800 dark:text-zinc-100">
                  {src.label}
                </p>
                <p className="truncate text-[10px] text-zinc-500">
                  {upNext ? (
                    <span className="text-pink-600 dark:text-pink-400">{t('cover.build.nextInSource', 'next in source · ')}</span>
                  ) : (
                    ''
                  )}
                  {bars(i)} bars{uses > 1 ? ` · used ${uses}×` : ''}
                </p>
              </button>
              {sourcePopup.open?.key === i && (
                <SectionPlayPopup
                  anchorRef={sourcePopup.anchorRef}
                  onClose={sourcePopup.hide}
                  name={src.label}
                  onMouseEnter={sourcePopup.keep}
                  onMouseLeave={sourcePopup.close}
                  onHearScore={() => {
                    stop();
                    void section.hearScore(...sourceBars(i), sourceLoop);
                  }}
                  onHearRecording={() => {
                    stop();
                    section.hearRecording(...sourceBars(i), sourceLoop);
                  }}
                  recordingDisabled={!section.canHearRecording}
                  recordingTitle={
                    section.canHearRecording
                      ? "Plays the source recording from one bar before the section to its end, by the score's own tempo, so it can drift."
                      : 'Not available: there is no recording, or a cut means the score no longer follows it.'
                  }
                  playing={section.playing !== null}
                  onStop={section.stop}
                  loop={sourceLoop}
                  onLoop={setSourceLoop}
                />
              )}
            </div>
          );
        })}
      </div>
    </>
  );
}
