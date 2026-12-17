import React from 'react';
import { expandInPlace, expandWildcards } from '@/utils/wildcardUtils';
import { SEND_FLASH_MS } from '../model/liveTimings';
import type { PendingItem } from '../model/liveSlotParams';
import type { StormStreamAudio } from '../liveControlsContext';

export function useStormLivePrompt(opts: {
  sa: StormStreamAudio;
  received: number;
  playing: number;
  streamSeed: number;
  streamPrompt: string;
  onStreamPromptChange: (v: string) => void;
  streamLyrics: string;
  onStreamLyricsChange: (v: string) => void;
  persistStyle: boolean;
  persistLyrics: boolean;
  onStreamSend: () => void;
  setPendingItems: React.Dispatch<React.SetStateAction<PendingItem[]>>;
  setStuckStyle: React.Dispatch<React.SetStateAction<string | null>>;
  setStuckLyrics: React.Dispatch<React.SetStateAction<string | null>>;
}) {
  const {
    sa,
    received,
    playing,
    streamSeed,
    streamPrompt,
    onStreamPromptChange,
    streamLyrics,
    onStreamLyricsChange,
    persistStyle,
    persistLyrics,
    onStreamSend,
    setPendingItems,
    setStuckStyle,
    setStuckLyrics,
  } = opts;
  const [sendFlash, setSendFlash] = React.useState<'idle' | 'sent'>('idle');
  const [promptTab, setPromptTab] = React.useState<'style' | 'lyrics'>('style');
  const [loraTrigger, setLoraTrigger] = React.useState('');
  const [beatIntroOutro, setBeatIntroOutro] = React.useState(false);
  const [introOutroBars, setIntroOutroBars] = React.useState(2);
  const [autoExpand, setAutoExpand] = React.useState(true);
  const styleTextareaRef = React.useRef<HTMLTextAreaElement>(null);
  const lyricsTextareaRef = React.useRef<HTMLTextAreaElement>(null);

  const handleSend = () => {
    const targetSlot = received + 2;
    const newItems: PendingItem[] = [];
    const expandSeed = streamSeed ^ (playing || 0);
    if (streamPrompt.trim()) {
      const beatText = beatIntroOutro
        ? `, with a clean ${introOutroBars}-bar percussive intro and outro for DJ mixing`
        : '';
      const loraText = loraTrigger.trim() ? `${loraTrigger.trim()}, ` : '';
      const resolvedPrompt = autoExpand
        ? expandWildcards(streamPrompt, expandSeed, playing || 0)
        : streamPrompt;
      const fullPrompt = `${loraText}${resolvedPrompt}${beatText}`;
      sa.sendControl('prompt', fullPrompt);
      // Auto-stick when pin is ON — pin controls persistence
      if (persistStyle) {
        sa.sendControl('stick_prompt', fullPrompt);
        setStuckStyle(streamPrompt);
      }
      newItems.push({
        id: 'style',
        label: 'Style',
        value:
          (loraTrigger.trim() ? '🔌 ' : '') +
          (beatIntroOutro ? '🥁 ' : '') +
          (persistStyle ? '📌 ' : '') +
          streamPrompt.slice(0, 12) +
          (streamPrompt.length > 12 ? '…' : ''),
        detail: streamPrompt,
        emoji: '🎨',
        color: 'text-pink-600 dark:text-pink-400',
        targetSlot,
      });
    }
    // Only send lyrics if the user explicitly typed something in the live lyrics field.
    // Do NOT fall back to main compose lyrics — causes unintended lyric pushes on style-only Sends.
    const rawLyrics = streamLyrics.trim();
    const lyricsToSend =
      rawLyrics && autoExpand ? expandWildcards(rawLyrics, expandSeed, playing || 0) : rawLyrics;
    if (lyricsToSend) {
      sa.sendControl('lyrics', lyricsToSend);
      if (persistLyrics) {
        sa.sendControl('stick_lyrics', lyricsToSend);
        setStuckLyrics(lyricsToSend.split('\n')[0].slice(0, 20));
      }
      const preview =
        (persistLyrics ? '📌 ' : '') +
        lyricsToSend.split('\n')[0].slice(0, 16) +
        (lyricsToSend.length > 16 ? '…' : '');
      newItems.push({
        id: 'lyrics',
        label: 'Lyrics',
        value: preview,
        detail: lyricsToSend,
        emoji: '🎤',
        color: 'text-violet-600 dark:text-violet-400',
        targetSlot,
      });
    }
    if (newItems.length)
      setPendingItems((prev) => [
        ...prev.filter(
          (i) => !newItems.find((n) => n.id === i.id && n.targetSlot === i.targetSlot),
        ),
        ...newItems,
      ]);
    setSendFlash('sent');
    setTimeout(() => setSendFlash('idle'), SEND_FLASH_MS);
    if (!persistStyle) onStreamPromptChange('');
    if (!persistLyrics) onStreamLyricsChange('');
    onStreamSend();
  };

  const handleUnstick = (field: 'style' | 'lyrics') => {
    if (field === 'style') {
      sa.sendControl('stick_prompt', null);
      setStuckStyle(null);
    } else {
      sa.sendControl('stick_lyrics', null);
      setStuckLyrics(null);
    }
  };

  const handleExpandWildcards = React.useCallback(
    (field: 'style' | 'lyrics') => {
      const expandSeed = streamSeed ^ (playing || 0);
      const ref = field === 'style' ? styleTextareaRef : lyricsTextareaRef;
      if (ref.current) {
        const { value, selectionStart, selectionEnd } = expandInPlace(
          ref.current,
          expandSeed,
          playing || 0,
        );
        if (field === 'style') {
          onStreamPromptChange(value);
          requestAnimationFrame(() => {
            ref.current?.setSelectionRange(selectionStart, selectionEnd);
            ref.current?.focus();
          });
        } else {
          onStreamLyricsChange(value);
          requestAnimationFrame(() => {
            ref.current?.setSelectionRange(selectionStart, selectionEnd);
            ref.current?.focus();
          });
        }
      } else {
        if (field === 'style')
          onStreamPromptChange(expandWildcards(streamPrompt, expandSeed, playing || 0));
        else onStreamLyricsChange(expandWildcards(streamLyrics, expandSeed, playing || 0));
      }
    },
    [streamSeed, playing, streamPrompt, streamLyrics, onStreamPromptChange, onStreamLyricsChange],
  );

  return {
    sendFlash,
    promptTab,
    setPromptTab,
    loraTrigger,
    setLoraTrigger,
    beatIntroOutro,
    setBeatIntroOutro,
    introOutroBars,
    setIntroOutroBars,
    autoExpand,
    setAutoExpand,
    styleTextareaRef,
    lyricsTextareaRef,
    handleSend,
    handleUnstick,
    handleExpandWildcards,
  };
}
