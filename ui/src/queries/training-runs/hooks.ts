// hooks.ts — the training-run hooks, kept as one import path.
//
// The three concerns live beside this file: the stream (stream.ts), the
// selected job's reads (jobs.ts) and selection/reload (selection.ts). Every
// caller imports from here, so the split did not touch them.

export * from './stream';
export * from './jobs';
export * from './selection';
