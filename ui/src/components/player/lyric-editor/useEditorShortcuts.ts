import { useKeyboardShortcuts } from '@/hooks/useKeyboardShortcuts';
import { toggle } from '@/audio/engine';
import { ZOOM_FACTOR } from './timingModel';

interface Args {
  requestClose: () => void;
  undoEdit: () => void;
  redoEdit: () => void;
  stepSelection: (dir: 1 | -1) => void;
  pageBy: (dir: 1 | -1) => void;
  zoomBy: (factor: number) => void;
  hasSelection: boolean;
  wordStep: (dir: 1 | -1) => void;
  resizeWordBy: (dir: 1 | -1) => void;
}

export function useEditorShortcuts({
  requestClose,
  undoEdit,
  redoEdit,
  stepSelection,
  pageBy,
  zoomBy,
  hasSelection,
  wordStep,
  resizeWordBy,
}: Args) {
  // Declared as bindings rather than one switch, so every key names what it
  // does. Unspecified modifiers may be either; `false` means the key must not be
  // held, which is what separates Ctrl+Z from Ctrl+Shift+Z. The first match
  // wins, so the more specific binding comes first.
  useKeyboardShortcuts([
    // Escape works inside the step box too: it closes, it does not edit.
    { key: 'Escape', allowInField: true, run: requestClose },
    { key: 'z', ctrl: true, shift: false, run: undoEdit },
    { key: 'z', ctrl: true, shift: true, run: redoEdit },
    { key: 'y', ctrl: true, run: redoEdit },
    // Ctrl with the arrows walks the words; plain arrows nudge the selected one,
    // so the two jobs stay one modifier apart.
    { key: 'ArrowLeft', ctrl: true, alt: false, shift: false, run: () => stepSelection(-1) },
    { key: 'ArrowRight', ctrl: true, alt: false, shift: false, run: () => stepSelection(1) },
    // Page keys move the window, not the playhead: the same page the arrows by
    // the timeline's edge do, for a keyboard that has no reason to reach for a
    // mouse to look further along the track.
    { key: 'PageUp', run: () => pageBy(-1) },
    { key: 'PageDown', run: () => pageBy(1) },
    { key: '+', ctrl: true, run: () => zoomBy(ZOOM_FACTOR) },
    { key: '=', ctrl: true, run: () => zoomBy(ZOOM_FACTOR) },
    { key: '-', ctrl: true, run: () => zoomBy(1 / ZOOM_FACTOR) },
    { key: '_', ctrl: true, run: () => zoomBy(1 / ZOOM_FACTOR) },
    // Space is the transport everywhere else in the app, and a focused word
    // chip must not swallow it into a click or scroll the pane.
    { code: 'Space', run: () => toggle() },
    {
      key: 'ArrowLeft',
      ctrl: false,
      alt: false,
      shift: false,
      when: () => hasSelection,
      run: () => wordStep(-1),
    },
    {
      key: 'ArrowRight',
      ctrl: false,
      alt: false,
      shift: false,
      when: () => hasSelection,
      run: () => wordStep(1),
    },
    {
      key: 'ArrowLeft',
      ctrl: false,
      alt: false,
      shift: true,
      when: () => hasSelection,
      run: () => resizeWordBy(-1),
    },
    {
      key: 'ArrowRight',
      ctrl: false,
      alt: false,
      shift: true,
      when: () => hasSelection,
      run: () => resizeWordBy(1),
    },
  ]);
}
