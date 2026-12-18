// AdvancedSection.tsx — the bordered "Advanced" drawer the two trainers open
// their side-step knobs in.
//
// Split out of `TrainDitForm` and `TrainLmForm`, which each carried the same
// `<details>`/`<summary>` pair with only the title differing. The chrome is what
// tells a user which half of a form is a shipping default and which half is an
// experiment, so it has to look the same in both — one copy is the only way to
// promise that.
//
// A native `<details>` on purpose: no open state to persist or thread, and it
// keeps working with keyboard and find-in-page.

import React from 'react';

export type AdvancedSectionProps = {
  /** Not `title`: that reads to the debt census as a native tooltip, and this
   *  is the drawer's caption, not hover text on a control. */
  heading: string;
  children: React.ReactNode;
};

export const AdvancedSection: React.FC<AdvancedSectionProps> = ({ heading, children }) => (
  <details className="rounded-lg border border-zinc-200 dark:border-white/5 px-3 py-2">
    <summary className="cursor-pointer text-xs font-semibold text-zinc-600 dark:text-zinc-400 select-none">
      {heading}
    </summary>
    {children}
  </details>
);
