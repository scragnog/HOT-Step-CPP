// timingModel.ts — the lyric editor's data and the rules for changing it.
//
// Everything here is a pure function over `EditLine[]`: no React, no DOM, no
// audio engine. The modal renders what these return, the hooks store it, and
// the test beside this file exercises it without a browser. That split is what
// makes the clamps testable at all: "a word cannot overlap its neighbour" is a
// statement about this module, not about a pointer event.
//
// The rules live in `model/`, one file per concern, and this file re-exports
// them so the editor's twenty importers keep one path:
//
//   types      the shapes (`EditLine`, `EditWord`, `SelectionSpan`, …)
//   constants  every number, named, and its clamp helpers
//   lines      the line as a unit: bounds, sections, splits, merges
//   words      the word edits and the no-overlap rule
//   selection  which words are selected, and moving them as a block
//   review     the doubt queue and the rows a re-align proposes
//   geometry   ruler spacing and paging targets
export * from './model/types';
export * from './model/constants';
export * from './model/lines';
export * from './model/words';
export * from './model/lineText';
export * from './model/selection';
export * from './model/review';
export * from './model/geometry';
