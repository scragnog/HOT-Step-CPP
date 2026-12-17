// modelKeys.ts — the model-selection fields shared by the models dropdown,
// its badge and the bar's auto-select effect. Module-level arrays keep
// `useGlobalParamsSlice` subscriptions stable.
export const MODEL_SELECTION_KEYS = [
  'ditModel',
  'lmModel',
  'vaeModel',
  'embeddingModel',
  'setDitModel',
  'setLmModel',
  'setVaeModel',
  'setEmbeddingModel',
] as const;

export const MODEL_BADGE_KEYS = ['ditModel', 'lmModel', 'vaeModel'] as const;
