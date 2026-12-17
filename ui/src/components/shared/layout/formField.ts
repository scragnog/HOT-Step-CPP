// formField.ts — the class recipes one labelled form row uses.
//
// `TrainDitForm`, `TrainLmForm` and `PreprocessOptionsForm` each grew the same
// three strings. They have to agree: a row that is a box and a row that is a
// checkbox sit next to each other, and a caption that changes weight between
// them reads as a different kind of field.
//
// These are whole class names: Tailwind only keeps classes it can see in the
// source, so no caller may build one by concatenation.

/** An input, select or textarea body. */
export const FIELD =
  'rounded-lg px-3 py-2 text-sm bg-zinc-100 dark:bg-black/20 border border-zinc-300 dark:border-white/10 text-zinc-800 dark:text-zinc-200 focus:outline-none focus:border-amber-500 disabled:opacity-50 disabled:cursor-not-allowed';

/** The caption above a box. */
export const LABEL = 'text-xs font-semibold text-zinc-600 dark:text-zinc-400';

/** Checkbox-row caption: the size of the row it sits in, not of a field
 *  label, so a hoverable caption does not change weight beside a plain one. */
export const CHECK_LABEL = 'text-xs text-zinc-700 dark:text-zinc-300';
