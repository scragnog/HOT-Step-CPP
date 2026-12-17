// The style presets, for a shell's caption box.
//
// A shell may reach the app only through skin-api, so the classic preset table,
// store and manager are re-exported here rather than imported from
// `components/create/` (which the shell fence refuses, and rightly). The Tiers
// pack's presets popover is the caller: it lists the user's saved presets, names
// the built-ins and offers the manager's save/rename/delete.

export { STYLE_PRESETS, type StylePreset } from '../components/create/stylePresetData';
export { stylePresetCollection, useStylePresets } from '../components/create/stylePresetStore';
export { StylePresetManager } from '../components/create/stylePresetManager';
