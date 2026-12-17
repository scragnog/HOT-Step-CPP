// useScoreTransforms.ts — score preview transpose and lyric-alignment actions.

import { useState } from 'react';
import type { TFunction } from 'i18next';
import { alignLyrics, shiftToRequestedKey, transposeAbc } from './scoreTransforms';

export function useScoreTransforms({
  abc,
  lyrics,
  requestedKey,
  onAbcChange,
  t,
}: {
  abc?: string;
  lyrics: string;
  requestedKey?: string;
  onAbcChange: (abc: string) => void;
  t: TFunction;
}) {
  const [shiftText, setShiftText] = useState('0');
  const [message, setMessage] = useState('');
  const shiftValid = /^[+-]?0*(?:[0-9]|1[0-2])$/.test(shiftText);
  const key = requestedKey?.trim();

  const transform = (fn: () => { abc: string; message?: string }) => {
    try {
      const result = fn();
      if (result.abc !== abc) onAbcChange(result.abc);
      setMessage(result.message ?? '');
    } catch (e) {
      setMessage(e instanceof Error ? e.message : String(e));
    }
  };

  const transpose = () => {
    if (!abc || !shiftValid) return;
    transform(() => ({ abc: transposeAbc(abc, Number(shiftText)) }));
  };

  const toRequestedKey = () => {
    if (!abc || !key) return;
    transform(() => ({ abc: transposeAbc(abc, shiftToRequestedKey(abc, key)) }));
  };

  const align = () => {
    if (!abc) return;
    transform(() => {
      const result = alignLyrics(abc, lyrics);
      const messages = [
        result.abc !== abc
          ? t('createPanel.scoreAligned', 'Estimated alignment added. You can edit the w: lines.')
          : result.remaining
            ? t(
                'createPanel.scoreNoVocalNotes',
                'No lyrics were added. The matching sections have no singable Vocal notes.',
              )
            : result.unmatched.length
              ? t(
                  'createPanel.scoreNoMatchingTags',
                  'No lyrics were added. No lyric tags with words match a score section.',
                )
              : t(
                  'createPanel.scoreNoLyrics',
                  'No lyrics were added. Enter words within a tagged lyric section.',
                ),
      ];
      if (result.remaining) {
        messages.push(
          t('createPanel.scoreRemaining', '{{count}} syllables did not fit.', {
            count: result.remaining,
          }),
        );
      }
      if (result.skipped.length) {
        messages.push(
          t(
            'createPanel.scoreSkippedSections',
            'Score sections left without words ({{sections}}).',
            { sections: result.skipped.join(', ') },
          ),
        );
      }
      if (result.unmatched.length) {
        messages.push(
          t(
            'createPanel.scoreUnmatchedTags',
            'Lyric tags with words and no matching score section ({{tags}}).',
            { tags: result.unmatched.join(', ') },
          ),
        );
      }
      return { abc: result.abc, message: messages.join(' ') };
    });
  };

  return {
    shiftText,
    setShiftText,
    shiftValid,
    message,
    clearMessage: () => setMessage(''),
    requestedKey: key,
    transpose,
    toRequestedKey,
    align,
  };
}
