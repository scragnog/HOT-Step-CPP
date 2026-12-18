// CoverBuildTabs.tsx — Cover Studio view part.

import type { CoverStudioState } from '../hooks/useCoverStudio';

export function CoverBuildTabs({ sp }: { sp: CoverStudioState }) {
  const {
  yue2Mode, buildMode, setBuildMode,
  } = sp;
  return (
    <>
        {yue2Mode && (
          <div className="flex items-center gap-1 border-b border-zinc-200 dark:border-white/10 px-4 pt-2">
            {(
              [
                [false, 'Prepare'],
                [true, 'Build'],
              ] as const
            ).map(([on, label]) => (
              <button
                key={label}
                type="button"
                aria-pressed={buildMode === on}
                onClick={() => setBuildMode(on)}
                className={`-mb-px border-b-2 px-3 py-1.5 text-xs font-semibold ${
                  buildMode === on
                    ? 'border-pink-500 text-pink-700 dark:text-pink-300'
                    : 'border-transparent text-zinc-500 hover:text-zinc-800 dark:hover:text-zinc-200'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        )}
    </>
  );
}
