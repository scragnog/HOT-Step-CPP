// index.ts — barrel for the Training Studio API client. `services/trainingApi`
// re-exports this, so every existing import keeps working.
// `client` is deliberately narrow: transport internals stay inside the folder.
export { getTrainingWorker, setTrainingWorker } from './client';
export type { TrainingTarget } from './client';
export * from './engines';
export * from './flash';
export * from './shared';
export * from './stream';
export * from './mm3-types';
export * from './mm3-estimates';
export * from './mm3';
export * from './yue2-types';
export * from './yue2-run-types';
export * from './yue2-ar-types';
export * from './yue2-ar-request-types';
export * from './yue2';
export * from './datasets';
export * from './labels';
export * from './train-lm-types';
export * from './train-dit-types';
export * from './training-jobs';
export * from './pipeline';
export * from './batches';
export * from './workers';
