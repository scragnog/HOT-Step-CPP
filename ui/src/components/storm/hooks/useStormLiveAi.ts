import React from 'react';
import { logDebug, logWarn } from '@/utils/log';
import { runLlmInspire } from '@/services/inspireApi';
import { readJsonString } from '@/utils/storage/storageJson';
import { errorMessage } from '@/utils/format/errorMessage';
import {
  DEFAULT_TEMPLATE,
  loadTemplate,
  type AiPreset,
  type PresetCategory,
} from '../aiContinuePresetModel';
import { AI_STATUS_ERR_MS, AI_STATUS_OK_MS, AI_TIMEOUT_MS } from '../model/liveTimings';
import type { PendingItem } from '../model/liveSlotParams';
import type { SlotMeta } from '../model/liveControlsTypes';
import type { StormStreamAudio } from '../liveControlsContext';

export function useStormLiveAi(opts: {
  sa: StormStreamAudio;
  received: number;
  playing: number;
  lyrics: string;
  caption: string;
  slotMeta: Map<number, SlotMeta>;
  setPendingItems: React.Dispatch<React.SetStateAction<PendingItem[]>>;
}) {
  const { sa, received, playing, lyrics, caption, slotMeta, setPendingItems } = opts;
  const [aiContinueEnabled, setAiContinueEnabled] = React.useState(false);
  const [aiStatus, setAiStatus] = React.useState<{
    msg: string;
    type: 'idle' | 'pending' | 'ok' | 'err' | 'warn';
  }>({ msg: '', type: 'idle' });
  const [aiContinueInterval, setAiContinueInterval] = React.useState(1);
  const [aiContinueDir, setAiContinueDir] = React.useState('');
  const [aiContinuePending, setAiContinuePending] = React.useState(false);
  const [aiWarnDisabled, setAiWarnDisabled] = React.useState(false);
  const [presetModalOpen, setPresetModalOpen] = React.useState(false);
  const [aiTemplate, setAiTemplate] = React.useState(() => loadTemplate());
  const isCustomTemplate = aiTemplate.trim() !== DEFAULT_TEMPLATE.trim();
  // AI can optionally prefix response with [meta: bpm=128, key=Cm, duration=90, seed=42069]
  const [recentPresets, setRecentPresets] = React.useState<AiPreset[]>([]);
  const aiFailuresRef = React.useRef(0);
  const slotsSinceAiRef = React.useRef(0);
  const prevPlayingForAi = React.useRef(0);

  const triggerAiContinuation = React.useCallback(
    async (targetSlot: number) => {
      const provider = readJsonString('hs-customgen-ai-provider');
      const model = readJsonString('hs-customgen-ai-model');
      if (!provider) {
        setAiStatus({
          msg: 'No AI provider configured — set one in AI Generate settings',
          type: 'warn',
        });
        logWarn('StormLiveControls', '[AI ↻] no provider configured');
        return;
      }

      // Use most recently played slot lyrics as context — the static `lyrics` prop
      // is the original compose textarea and goes stale immediately after stream start.
      const recentSlotLyrics = (() => {
        let latest: string | undefined;
        let latestSlot = -1;
        for (const [slot, meta] of slotMeta) {
          if (meta.lyrics && slot > latestSlot) {
            latestSlot = slot;
            latest = meta.lyrics;
          }
        }
        return latest;
      })();
      const contextLyrics = recentSlotLyrics || lyrics;

      if (!contextLyrics.trim()) {
        setAiStatus({ msg: 'No lyrics to continue — add lyrics first', type: 'warn' });
        return;
      }
      logDebug(
        'StormLiveControls',
        `[AI ↻] firing for slot ${targetSlot}, provider=${provider}, lyrics from ${recentSlotLyrics ? `slot meta` : 'compose'}`,
      );
      setAiStatus({ msg: `Generating… (slot ${targetSlot})`, type: 'pending' });
      setAiContinuePending(true);
      try {
        const result = await Promise.race([
          runLlmInspire({
            provider,
            model: model || undefined,
            genres: caption ? [caption] : ['any genre'],
            subject: caption || 'song continuation',
            language: 'en',
            systemPrompt: aiTemplate
              .replace('{direction}', aiContinueDir ? `\n\nDirection: ${aiContinueDir}.` : '')
              .replace('{lyrics}', contextLyrics)
              .replace('{style}', caption),
          }),
          new Promise<never>((_, r) => setTimeout(() => r(new Error('AI timeout')), AI_TIMEOUT_MS)),
        ]);
        if (result?.lyrics) {
          // Parse optional meta tags: [meta: bpm=128, key=Cm, duration=90, seed=42069]
          let lyricsText: string = result.lyrics;
          const metaMatch = lyricsText.match(/^\[meta:\s*([^\]]+)\]\s*\n?/i);
          if (metaMatch) {
            lyricsText = lyricsText.slice(metaMatch[0].length).trim();
            const metaStr = metaMatch[1];
            const parseMeta = (key: string) => {
              const m = metaStr.match(new RegExp(`${key}\\s*=\\s*([\\w#.]+)`, 'i'));
              return m ? m[1] : null;
            };
            const mBpm = parseMeta('bpm');
            const mKey = parseMeta('key');
            const mDur = parseMeta('duration');
            const mSeed = parseMeta('seed');
            if (mBpm && !isNaN(Number(mBpm))) {
              sa.sendControl('bpm', Number(mBpm));
              logDebug('StormLiveControls', '[AI ↻] meta bpm:', mBpm);
            }
            if (mKey) {
              sa.sendControl('key', mKey);
              logDebug('StormLiveControls', '[AI ↻] meta key:', mKey);
            }
            if (mDur && !isNaN(Number(mDur))) {
              sa.sendControl('next_duration', Number(mDur));
              logDebug('StormLiveControls', '[AI ↻] meta duration:', mDur);
            }
            if (mSeed && !isNaN(Number(mSeed))) {
              sa.sendControl('seed', Number(mSeed));
              logDebug('StormLiveControls', '[AI ↻] meta seed:', mSeed);
            }
          }
          logDebug('StormLiveControls', '[AI ↻] got lyrics, queuing for slot', targetSlot);
          sa.sendControl('lyrics', lyricsText);
          setAiStatus({ msg: `✓ lyrics queued for slot ${targetSlot}`, type: 'ok' });
          setTimeout(() => setAiStatus({ msg: '', type: 'idle' }), AI_STATUS_OK_MS);
          setPendingItems((prev) => [
            ...prev.filter((i) => i.id !== 'ai-lyrics'),
            {
              id: 'ai-lyrics',
              label: 'AI Lyrics',
              value: 'AI continuation…',
              emoji: '🤖',
              color: 'text-violet-600 dark:text-violet-400',
              targetSlot,
            },
          ]);
          aiFailuresRef.current = 0;
        } else {
          logWarn(
            'StormLiveControls',
            '[AI ↻] result had no lyrics field — full result:',
            JSON.stringify(result),
          );
          setAiStatus({ msg: 'AI returned no lyrics — check console', type: 'err' });
          setTimeout(() => setAiStatus({ msg: '', type: 'idle' }), AI_STATUS_ERR_MS);
        }
      } catch (e: unknown) {
        const msg = errorMessage(e);
        logWarn('StormLiveControls', '[AI ↻] failed:', msg);
        setAiStatus({ msg: `Failed: ${msg.slice(0, 40)}`, type: 'err' });
        setTimeout(() => setAiStatus({ msg: '', type: 'idle' }), AI_STATUS_ERR_MS);
        aiFailuresRef.current += 1;
        if (aiFailuresRef.current >= 3) {
          setAiContinueEnabled(false);
          setAiWarnDisabled(true);
          aiFailuresRef.current = 0;
          setAiStatus({ msg: '3 failures — re-enable to retry', type: 'err' });
        }
      } finally {
        setAiContinuePending(false);
      }
    },
    [
      aiContinueDir,
      aiTemplate,
      caption,
      lyrics,
      sa,
      setAiContinueEnabled,
      setAiWarnDisabled,
      slotMeta,
      setPendingItems,
    ],
  );

  React.useEffect(() => {
    if (!sa.isPlaying || !aiContinueEnabled || aiWarnDisabled) return;
    if (playing <= prevPlayingForAi.current) return;
    prevPlayingForAi.current = playing;
    slotsSinceAiRef.current += 1;
    if (slotsSinceAiRef.current >= aiContinueInterval) {
      slotsSinceAiRef.current = 0;
      if (!aiContinuePending) {
        // Start off the effect tick: the trigger writes its progress into state
        // immediately, and doing that synchronously here would cascade a render
        // out of this effect.
        queueMicrotask(() => void triggerAiContinuation(received + 2));
      } else {
        logDebug('StormLiveControls', '[AI ↻] interval hit but LLM still pending — skipping');
      }
    }
  }, [
    aiContinueEnabled,
    aiContinueInterval,
    aiContinuePending,
    aiWarnDisabled,
    playing,
    received,
    sa.isPlaying,
    triggerAiContinuation,
  ]);

  // A stop clears the AI rotation's counters and the "3 failures" latch.
  // Render-time, keyed on the transition, for the same one-paint reason.
  const [aiStoppedSeen, setAiStoppedSeen] = React.useState(!sa.isPlaying);
  if (!sa.isPlaying && !aiStoppedSeen) {
    setAiStoppedSeen(true);
    setAiWarnDisabled(false);
  } else if (sa.isPlaying && aiStoppedSeen) {
    setAiStoppedSeen(false);
  }
  // The counter refs reset in an effect, never during render.
  React.useEffect(() => {
    if (sa.isPlaying) return;
    slotsSinceAiRef.current = 0;
    prevPlayingForAi.current = 0;
    aiFailuresRef.current = 0;
  }, [sa.isPlaying]);

  const handlePresetFire = React.useCallback(
    (preset: AiPreset, category: PresetCategory) => {
      setRecentPresets((prev) => [preset, ...prev.filter((p) => p.id !== preset.id)].slice(0, 3));
      const targetSlot = received + 2;
      const provider = readJsonString('hs-customgen-ai-provider');
      const model = readJsonString('hs-customgen-ai-model');
      if (!provider) return;
      // Use most recent slot lyrics for lyric presets, same as triggerAiContinuation
      const recentSlotLyrics = (() => {
        let latest: string | undefined;
        let latestSlot = -1;
        for (const [slot, meta] of slotMeta) {
          if (meta.lyrics && slot > latestSlot) {
            latestSlot = slot;
            latest = meta.lyrics;
          }
        }
        return latest;
      })();
      const contextLyrics = category === 'lyric' ? recentSlotLyrics || lyrics : caption;
      const continuationPrompt = aiTemplate
        .replace('{direction}', `\n\nDirection: ${preset.value}.`)
        .replace('{lyrics}', contextLyrics)
        .replace('{style}', caption);
      setAiContinuePending(true);
      Promise.race([
        runLlmInspire({
          provider,
          model: model || undefined,
          genres: caption ? [caption] : ['any genre'],
          subject: caption || 'song continuation',
          language: 'en',
          systemPrompt: continuationPrompt,
        }),
        new Promise<never>((_, r) => setTimeout(() => r(new Error('timeout')), AI_TIMEOUT_MS)),
      ])
        .then((result) => {
          if (result?.lyrics) {
            sa.sendControl(category === 'lyric' ? 'lyrics' : 'prompt', result.lyrics);
            setPendingItems((prev) => [
              ...prev.filter((i) => i.id !== 'ai-preset'),
              {
                id: 'ai-preset',
                label: preset.label,
                value: preset.label,
                emoji: category === 'style' ? '🎨' : '🎤',
                color: 'text-violet-600 dark:text-violet-400',
                targetSlot,
              },
            ]);
          }
        })
        .catch(() => {})
        .finally(() => setAiContinuePending(false));
    },
    [aiTemplate, lyrics, caption, sa, received, slotMeta, setPendingItems],
  );

  return {
    aiContinueEnabled,
    setAiContinueEnabled,
    aiStatus,
    aiContinueInterval,
    setAiContinueInterval,
    aiContinueDir,
    setAiContinueDir,
    aiContinuePending,
    aiWarnDisabled,
    setAiWarnDisabled,
    aiFailuresRef,
    presetModalOpen,
    setPresetModalOpen,
    aiTemplate,
    setAiTemplate,
    isCustomTemplate,
    recentPresets,
    handlePresetFire,
  };
}
