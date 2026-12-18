/**
 * streaming/stream.ts — the live text pane and the three standalone operations
 * that write to it. The queue's follower reuses these same writers so a batched
 * run streams into the same panel.
 *
 * Split out of `lyricStreamStore.ts`.
 */
import { skipThinking } from '@/services/lireekApi';
import { runLyricOperation } from '@/services/lyricWorkflowApi';
import { errorMessage } from '@/utils/format/errorMessage';
import { MAX_STREAM_TEXT, emit, emitThrottled, state } from './core';

export function resetStream(label: string): void {
  state.text = '';
  state.phase = '';
  state.done = false;
  state.visible = true;
  state.currentLabel = label;
  emit();
}

export function appendChunk(text: string): void {
  state.text += text;
  // Trim to trailing window if text exceeds cap (prevents OOM from thinking models)
  if (state.text.length > MAX_STREAM_TEXT) {
    state.text = '…(earlier output trimmed)…\n' + state.text.slice(-MAX_STREAM_TEXT);
  }
  emitThrottled();
}

export function setPhase(phase: string): void {
  state.phase = phase;
  state.text += `\n--- ${phase} ---\n`;
  emitThrottled();
}

export function finishStream(): void {
  state.done = true;
  emit();
}

// ── Standalone streaming (non-queue, immediate) ──────────────────────────────

export async function startStreamBuildProfile(
  lyricsSetId: number,
  req: { provider: string; model?: string },
  onComplete?: () => void,
): Promise<void> {
  resetStream('Building profile…');
  try {
    await runLyricOperation(
      { type: 'profile', targetId: lyricsSetId, provider: req.provider, model: req.model },
      { onChunk: appendChunk, onPhase: setPhase, onResult: () => onComplete?.() },
    );
  } catch (err) {
    state.text += `\n⚠ Error: ${errorMessage(err)}`;
    emit();
    throw err;
  } finally {
    finishStream();
  }
}

export async function startStreamGenerate(
  _profileId: number,
  req: {
    profile_id: number;
    provider: string;
    model?: string;
    extra_instructions?: string;
    user_subject?: string;
    no_think?: boolean;
    count?: number;
  },
  onComplete?: () => void,
): Promise<void> {
  resetStream('Generating lyrics…');
  try {
    await runLyricOperation(
      {
        type: 'generate',
        targetId: req.profile_id,
        provider: req.provider,
        model: req.model,
        extraInstructions: req.extra_instructions,
        userSubject: req.user_subject,
        noThink: req.no_think,
        count: req.count,
      },
      { onChunk: appendChunk, onPhase: setPhase, onResult: () => onComplete?.() },
    );
  } catch (err) {
    state.text += `\n⚠ Error: ${errorMessage(err)}`;
    emit();
    throw err;
  } finally {
    finishStream();
  }
}

export async function startStreamRefine(
  generationId: number,
  req: { provider: string; model?: string },
  onComplete?: () => void,
): Promise<void> {
  resetStream('Refining lyrics…');
  try {
    await runLyricOperation(
      { type: 'refine', targetId: generationId, provider: req.provider, model: req.model },
      { onChunk: appendChunk, onPhase: setPhase, onResult: () => onComplete?.() },
    );
  } catch (err) {
    state.text += `\n⚠ Error: ${errorMessage(err)}`;
    emit();
    throw err;
  } finally {
    finishStream();
  }
}

export function doSkipThinking(): void {
  skipThinking().catch(() => {});
}
