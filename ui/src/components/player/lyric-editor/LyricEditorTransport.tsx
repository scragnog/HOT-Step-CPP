// LyricEditorTransport.tsx — the Play scope: play, seek, speed, volume, Follow,
// Auto shift and the export, along the bottom like a DAW's transport.
//
// The row is one scope in the same gutter as every other control row. Inside it
// the buttons are clustered the way they are used: transport and time first,
// then the doubtful-word walk, then the playback settings, then the switches,
// with Export at the far right as the row's terminal action.
//
// The audio is the app's single player element, so this row talks to the engine
// itself instead of being handed four pass-through callbacks and three copies of
// the same state: it is the transport, and what it does here is what the player
// bar does. Its own numbers — how far a seek button jumps, the speeds offered —
// are constants in this file, where the buttons that use them are.

import React, { useSyncExternalStore } from 'react';
import { ChevronLeft, ChevronRight, Pause, Play, Search, Sparkles, Volume2 } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import {
  getSnapshot as getEngineSnapshot,
  seek,
  setRate,
  setVolume,
  subscribe as subscribeEngine,
  toggle,
} from '@/audio/engine';
import { HintButton } from '@/components/shared/controls/HintButton';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { Toggle } from '@/components/shared/controls/Toggle';
import { BTN, DIVIDER, ICON_BTN, ROW, ROW_BODY, ROW_LABEL } from './editorStyles';
import { fmt } from './timingModel';

/** One second for the coarse buttons, a tenth for the fine pair. */
const SEEK_SEC = 1;
const FINE_SEEK_SEC = 0.1;
/** Half speed widens a syllable enough to hear where it starts. */
const PLAYBACK_RATES = [0.5, 0.75, 1];

export interface LyricEditorTransportProps {
  currentTime: number;
  total: number;
  follow: boolean;
  onFollow: (follow: boolean) => void;
  autoShift: boolean;
  onAutoShift: (autoShift: boolean) => void;
  /** The File cluster, rendered at the row's right end after a divider. */
  right?: React.ReactNode;
  /** Words the aligner was unsure of; the queue the buttons walk. */
  doubtfulCount: number;
  /** 0-based place in the doubtful queue, or -1 when the selection is elsewhere. */
  doubtfulIndex?: number;
  /** Human pointer for the current doubtful word, e.g. line and word text. */
  doubtfulCurrentLabel?: string;
  onPreviousDoubtful?: () => void;
  onCheckDoubtful: () => void;
  /** Re-align the lines spanning the doubtful queue, as a normal ranged preview. */
  onAutoAlignDoubtful?: () => void;
  autoAlignDoubtfulDisabled?: boolean;
}

export const LyricEditorTransport: React.FC<LyricEditorTransportProps> = ({
  currentTime,
  total,
  follow,
  onFollow,
  autoShift,
  onAutoShift,
  doubtfulCount,
  doubtfulIndex = -1,
  doubtfulCurrentLabel,
  onPreviousDoubtful,
  onCheckDoubtful,
  onAutoAlignDoubtful,
  autoAlignDoubtfulDisabled,
  right,
}) => {
  const { t } = useTranslation();
  const engine = useSyncExternalStore(subscribeEngine, getEngineSnapshot);

  return (
    <div className={ROW}>
      <span className={ROW_LABEL}>{t('lyrics.editor.scopePlay', 'Play')}</span>
      <div className={ROW_BODY}>
        <HintButton
          label={t('player.playPause', 'Play or pause')}
          info={t(
            'lyrics.editor.playInfo',
            'Plays the same audio as the player bar, from the playhead. Space does the same anywhere in the editor, including while a word is selected, so it never scrolls the pane instead.',
          )}
          className={ICON_BTN}
          onClick={() => toggle()}
          ariaLabel={t('player.playPause', 'Play or pause')}
        >
          {engine.playing ? <Pause size={13} /> : <Play size={13} />}
        </HintButton>
        <HintButton
          label={t('lyrics.editor.back1', 'Back 1 second')}
          info={t(
            'lyrics.editor.back1Info',
            'Moves the playhead one second earlier. Each click is one second; hold nothing, the loop is what repeats.',
          )}
          className={BTN}
          onClick={() => seek(Math.max(0, currentTime - SEEK_SEC))}
        >
          <ChevronLeft size={12} />
          {SEEK_SEC}s
        </HintButton>
        <HintButton
          label={t('lyrics.editor.backTenth', 'Back 0.1 second')}
          info={t(
            'lyrics.editor.backTenthInfo',
            'Moves the playhead a tenth of a second earlier, the finest seek offered. Useful for landing on a transient before nudging a word onto it.',
          )}
          className={BTN}
          onClick={() => seek(Math.max(0, currentTime - FINE_SEEK_SEC))}
        >
          -{FINE_SEEK_SEC}s
        </HintButton>
        <HintButton
          label={t('lyrics.editor.forwardTenth', 'Forward 0.1 second')}
          info={t(
            'lyrics.editor.forwardTenthInfo',
            'Moves the playhead a tenth of a second later.',
          )}
          className={BTN}
          onClick={() => seek(currentTime + FINE_SEEK_SEC)}
        >
          +{FINE_SEEK_SEC}s
        </HintButton>
        <HintButton
          label={t('lyrics.editor.forward1', 'Forward 1 second')}
          info={t('lyrics.editor.forward1Info', 'Moves the playhead one second later.')}
          className={BTN}
          onClick={() => seek(currentTime + SEEK_SEC)}
        >
          {SEEK_SEC}s<ChevronRight size={12} />
        </HintButton>
        <span className="ml-1 font-mono tabular-nums">
          {fmt(currentTime)} / {fmt(total)}
        </span>
        {doubtfulCount > 0 && (
          <>
            <span className={DIVIDER} />
            <HintButton
              label={t('lyrics.editor.prevDoubtful', 'Previous doubtful word')}
              info={t(
                'lyrics.editor.prevDoubtfulInfo',
                'Walks back to the doubtful word before this one, wrapping to the last. With none selected it starts at the last doubtful word before the playhead.',
              )}
              className={ICON_BTN}
              onClick={onPreviousDoubtful}
              ariaLabel={t('lyrics.editor.prevDoubtful', 'Previous doubtful word')}
            >
              <ChevronLeft size={13} />
            </HintButton>
            <HintButton
              label={t('lyrics.editor.checkDoubtful', 'Doubtful word')}
              info={t(
                'lyrics.editor.checkDoubtfulInfo',
                'The aligner reported {{count}} words it was less than sure of, and they are underlined on the timeline. This selects the next one, seeks just before it and scrolls to it, so checking the track becomes a list of places to listen instead of a hunt. The arrows step back and forward; the counter shows where the selection is in the queue. Words it reported no confidence for are not counted.',
                { count: doubtfulCount },
              )}
              className={BTN}
              onClick={onCheckDoubtful}
            >
              <Search size={12} /> {t('lyrics.editor.checkDoubtful', 'Doubtful word')} (
              {doubtfulCount})
            </HintButton>
            <HintButton
              label={t('lyrics.editor.nextDoubtful', 'Next doubtful word')}
              info={t(
                'lyrics.editor.nextDoubtfulInfo',
                'Walks forward to the next doubtful word, wrapping to the first. With none selected it starts at the first doubtful word at or after the playhead.',
              )}
              className={ICON_BTN}
              onClick={onCheckDoubtful}
              ariaLabel={t('lyrics.editor.nextDoubtful', 'Next doubtful word')}
            >
              <ChevronRight size={13} />
            </HintButton>
            <ParamLabel
              label={t('lyrics.editor.doubtfulCounter', 'Doubtful word counter')}
              info={
                doubtfulCurrentLabel ??
                t(
                  'lyrics.editor.doubtfulCounterInfo',
                  'Shows where the selected doubtful word sits in the queue. Use the arrows or Check doubtful to step through the words the aligner was less sure of.',
                )
              }
              rootClassName="min-w-[4.5ch]"
            >
              <span
                className={`text-center font-mono tabular-nums ${
                  doubtfulIndex >= 0 ? 'font-semibold text-amber-500' : 'opacity-60'
                }`}
              >
                {doubtfulIndex >= 0 ? `${doubtfulIndex + 1} / ${doubtfulCount}` : `0 / ${doubtfulCount}`}
              </span>
            </ParamLabel>
            {onAutoAlignDoubtful && (
              <HintButton
                label={t('lyrics.editor.autoAlignDoubtful', 'Auto-align doubtful')}
                info={t(
                  'lyrics.editor.autoAlignDoubtfulInfo',
                  'Runs selection alignment over the lines that hold the doubtful words, first one to last: Whisper and the forced aligner re-time only that span, and the statistics pass uses repeated lines, repeated words in other sections with a matching sound profile, and nearby voiced onsets. It opens a preview diff, so nothing is written until you accept it.',
                )}
                className={BTN}
                onClick={onAutoAlignDoubtful}
                disabled={autoAlignDoubtfulDisabled}
              >
                <Sparkles size={12} /> {t('lyrics.editor.autoAlignDoubtful', 'Auto-align doubtful')}
              </HintButton>
            )}
          </>
        )}
        <span className={DIVIDER} />
        {/* No hover card here: the card is anchored over the trigger and the
            speed menu opens under it, so the tooltip covered the options and the
            only way to change speed was to move the mouse away first. */}
        <div className="flex items-center gap-1">
          <span className="opacity-60">{t('lyrics.editor.speed', 'Speed')}</span>
          <StyledSelect
            accent="pink"
            size="sm"
            value={engine.rate}
            onChange={(r) => setRate(Number(r))}
            options={PLAYBACK_RATES.map((r) => ({ value: r, label: `${r}×` }))}
          />
        </div>
        <ParamLabel
          label={t('lyrics.editor.volume', 'Volume')}
          info={t(
            'lyrics.editor.volumeInfo',
            'The shared player volume. Lower it against the track rather than muting: a quiet syllable is easier to place when you can still hear its neighbour.',
          )}
        >
          <label className="flex items-center gap-1">
            <Volume2 size={12} />
            <input
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={engine.volume}
              onChange={(e) => setVolume(Number(e.target.value))}
              className="w-20 accent-pink-500"
              aria-label={t('lyrics.editor.volume', 'Volume')}
            />
          </label>
        </ParamLabel>
        <span className={DIVIDER} />
        <Toggle
          size="sm"
          accent="pink"
          checked={follow}
          onChange={onFollow}
          label={t('lyrics.editor.follow', 'Follow')}
          info={t(
            'lyrics.editor.followHint',
            'Keeps the timeline on the playhead while the track plays. Off: the view stays where you put it. The choice is remembered for the next time the editor opens. Dragging the timeline switches it off for you, with a toast saying Follow has been disabled, so a pan is never snapped back. The paging arrows do the same.',
          )}
        />
        <Toggle
          size="sm"
          accent="pink"
          checked={autoShift}
          onChange={onAutoShift}
          label={t('lyrics.editor.autoShift', 'Auto shift')}
          info={t(
            'lyrics.editor.autoShiftHint',
            'What happens when a word is made longer than the gap before the next one. On: the words after it move later by the overhang, so the spacing you set survives and nothing overlaps. Off: the word stops at the next word instead. Either way two words can never share an instant, and a save repairs any overlap the same way.',
          )}
        />
        {right && (
          // The right end of the row: the File cluster, with Export last.
          <span className="ml-auto flex flex-wrap items-center gap-1.5">
            <span className={DIVIDER} />
            {right}
          </span>
        )}
      </div>
    </div>
  );
};

