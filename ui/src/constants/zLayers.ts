// zLayers.ts — the stacking order, named once.
//
// Overlay components used to pick their own value: 55, 59, 60, 70, 100, 120,
// 140, 150, 160, 200, 210, 9998, 9999, 10000, 16000 and 2147483647 all appear
// in the tree, so which layer won depended on which class string a component
// happened to copy.
//
// The rule: a component picks a *name* from this scale, never a number, and a
// new name is added only when a new band is genuinely needed — the values here
// are the ones already in flight, so adopting a token never moves a window.
// Tailwind's own steps (`z-10`…`z-50`, 38 uses) are a named scale already and
// are left as classnames; these are the arbitrary values that had no name.
//
// Tailwind scans this file like any other source, so the literals stay here.
export const Z = {
  /** Inside a local stacking context: above a sibling background, no screen layer. */
  local: 'z-[1]',
  /** A panel anchored to the global bar, over page content but under a dialog. */
  barPanel: 'z-[55]',
  /** The scrim under a bottom sheet: one step below the sheet itself. */
  sheetScrim: 'z-[59]',
  /** A bottom sheet, a banner notice or a small form dialog: over app chrome. */
  overChrome: 'z-[60]',
  /** A picker opened from chrome — file browser, model manager. */
  picker: 'z-[70]',
  /** A full-screen overlay over the page, under the dialogs above it. */
  overlay: 'z-[100]',
  /** A floating status notice: queue migration, restore, post-process. */
  notice: 'z-[120]',
  /** A side drawer. */
  drawer: 'z-[140]',
  /** A dialog that owns the screen. */
  modal: 'z-[150]',
  /** A dialog over a dialog (confirmation on top of an editor). */
  modalTop: 'z-[160]',
  /** A boot gate or server overlay: the screen behind it is unusable. */
  gate: 'z-[200]',
  /** The command palette, over every dialog. */
  command: 'z-[210]',
  /** The click-catching layer under a floating menu. */
  menuScrim: 'z-[9998]',
  /** A floating menu, tooltip or select list. */
  menu: 'z-[9999]',
  /** A dialog that must clear a menu or tooltip (score preview, import tracks). */
  topModal: 'z-[10000]',
  /** A popover opened from a menu — the word-repair panel. */
  popover: 'z-[16000]',
  /** Last resort: a hover card clears everything, including a popover. */
  aboveAll: 'z-[2147483647]',
} as const;
