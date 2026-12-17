// skin-api version 0 (unstable). The only module a shell skin may import from the app
// (besides its own folder, react, lucide-react and the kit). Explicit named exports only,
// never `export *`: adding a name is a minor change, removing or renaming one is a major bump.
// Reference and rules: docs/dev/skins.md#shell-skins.

export const SKIN_API_VERSION = '0.1';

export {
  useTheme,
  useThemeSkin,
  useLanguage,
  openInStudio,
  openClassic,
  useSkinStorage,
  skinStorage,
  SKIN_STORAGE_LIMIT,
} from './misc';
export { useParam, useParamMeta, params, useParamHistory } from './params';
export { useSongs, useRecentSongs, useQueue, generate, generateIntent, cancel } from './library';
export { intentKit } from './intent';
export {
  useBackends,
  useActiveBackend,
  backend,
  useCapabilities,
  useBackendModels,
  useVram,
  useEngineLog,
} from './engine';
export {
  usePlugins,
  useVstPlugins,
  useVstChain,
  useAdapterFiles,
  vocalLanguages,
} from './catalogue';
export { useReferenceTracks, uploadRecording, yue2 } from './workflows';
export { savedSeeds, savedProfiles } from './savedRecords';
export type {
  SkinRecording,
  SkinReferenceTrack,
  Yue2CoverSourceInput,
  Yue2ScorePlan,
  Yue2BuildSession,
  Yue2BuildTake,
  Yue2Arrangement,
} from './workflows';
export { STYLE_PRESETS, stylePresetCollection, useStylePresets } from './presets';
export { StylePresetManager } from './presets';
export type { StylePreset } from './presets';
export { ClassicPage } from '../app/ClassicPage';

export type { ClassicPageView } from '../app/ClassicPage';
export type {
  ThemeMode,
  ParamId,
  ParamOption,
  ParamMeta,
  ParamHistoryStep,
  SkinSong,
  QueueState,
  SkinQueueItem,
  GenerateRequest,
  SkinBackend,
  SkinCapabilities,
  SkinModelCatalogue,
  SkinVram,
  SkinLogLine,
  StudioKind,
  SkinIntent,
  IntentKit,
  SkinJson,
  SkinLanguage,
  SkinOption,
  SkinPlugin,
  SkinPlugins,
  SkinVstPlugin,
  SkinVstChainEntry,
  SkinAdapterFile,
} from './types';
