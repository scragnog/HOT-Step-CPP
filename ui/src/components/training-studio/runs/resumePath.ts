// resumePath.ts — the run folder a pasted resume record names.
// Split out of Mm3RunsPanel.tsx so that file exports components only
// (react-refresh/only-export-components).

import { isPresent } from '@/utils/guards';

/** The run folder a pasted resume record names: the folder itself, or the
 *  folder of its resume-state.bin / .json or hotstep-run.json. */
export function runNameFromResumePath(p: string): string {
  const parts = p
    .trim()
    .replace(/^["']|["']$/g, '')
    .split(/[\\/]+/)
    .filter(isPresent);
  if (
    parts.length &&
    /^(resume-state\.(bin|json)|hotstep-run\.json)$/i.test(parts[parts.length - 1])
  )
    parts.pop();
  return parts[parts.length - 1] ?? '';
}
