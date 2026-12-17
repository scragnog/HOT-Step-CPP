// edit.ts — crop and fade mode.
//
// Part of the playback store split. One mode for both ends of the track: pick Intro or
// Outro; a drag on the waveform sets where that end is cut, and a fade length
// and curve shape it from the cut inwards. Each end keeps its own settings, so
// both can be set before Done writes them. While the mode is on the player
// follows the edit: silent where it would be cut, faded where it would fade.

import * as engine from '@/audio/engine';
import {
  endEditGainAt,
  type EndEdit,
  type FadeCurve,
  type FadeKind,
} from '../../../../server/src/contracts/fade';
import type { PlaybackState } from './types';

/** No crop and no fade, keeping the last curves picked. */
export function clearedEdit(e: EndEdit): EndEdit {
  return { ...e, cropIn: 0, cropOut: null, fadeIn: 0, fadeOut: 0 };
}

export interface EditHost {
  state(): PlaybackState;
  set(patch: Partial<PlaybackState>): void;
}

export interface Edit {
  setEditMode(on: boolean): void;
  setEditEnd(end: FadeKind): void;
  setEndCrop(timeSec: number): void;
  setEndFade(lengthSec: number): void;
  setEndCurve(curve: FadeCurve): void;
}

export function createEdit(host: EditHost): Edit {
  engine.setGainShape((t, duration) => {
    const { editMode, endEdit } = host.state();
    return editMode ? endEditGainAt(endEdit, duration, t) : 1;
  });

  function currentDuration(): number {
    return engine.getSnapshot().duration || host.state().duration;
  }

  function setEditMode(on: boolean): void {
    host.set({ editMode: on, endEdit: clearedEdit(host.state().endEdit) });
  }

  function setEditEnd(end: FadeKind): void {
    host.set({ editEnd: end });
  }

  /** A click or drag on the waveform: move the active end's cut to the pointer.
   *  At least a second is always kept between the two cuts. */
  function setEndCrop(timeSec: number): void {
    const { editEnd, endEdit: e } = host.state();
    const duration = currentDuration();
    const MIN_KEEP = 1;
    if (editEnd === 'in') {
      const limit = (e.cropOut ?? duration) - MIN_KEEP;
      host.set({ endEdit: { ...e, cropIn: Math.max(0, Math.min(limit, timeSec)) } });
    } else {
      const out = Math.min(duration, Math.max(e.cropIn + MIN_KEEP, timeSec));
      // Dragged to the very end means no cut there.
      host.set({ endEdit: { ...e, cropOut: out >= duration - 0.05 ? null : out } });
    }
  }

  function setEndFade(lengthSec: number): void {
    const e = host.state().endEdit;
    const v = Math.max(0, lengthSec);
    host.set({
      endEdit: host.state().editEnd === 'in' ? { ...e, fadeIn: v } : { ...e, fadeOut: v },
    });
  }

  function setEndCurve(curve: FadeCurve): void {
    const e = host.state().endEdit;
    host.set({
      endEdit: host.state().editEnd === 'in' ? { ...e, curveIn: curve } : { ...e, curveOut: curve },
    });
  }

  return { setEditMode, setEditEnd, setEndCrop, setEndFade, setEndCurve };
}
