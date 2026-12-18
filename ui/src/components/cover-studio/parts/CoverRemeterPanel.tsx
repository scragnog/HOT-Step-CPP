// CoverRemeterPanel.tsx — Cover Studio view part.

import type { CoverStudioState } from '../hooks/useCoverStudio';
import { Toggle } from '@/components/shared/controls/Toggle';
import { AbcChart } from '../lyrics/AbcChart';

export function CoverRemeterPanel({ sp }: { sp: CoverStudioState }) {
  const {
  setRemeter, remeterOpen, previewRemeter, applyRemeter,
  } = sp;
  if (!remeterOpen) return null;
  return (
    <>
                          <div className="space-y-2 rounded-lg border border-cyan-500/30 p-2">
                            <Toggle
                              size="sm"
                              accent="cyan"
                              checked={remeterOpen.pickup}
                              label="First bar is a pickup"
                              info="Keep bar 1 as a 2/4 bar and pair the bars from bar 2. Turn it on when the preview puts the downbeats in the middle of the 4/4 bars."
                              onChange={(pickup) => void previewRemeter(pickup)}
                            />
                            {remeterOpen.error ? (
                              <p role="alert" className="text-xs text-red-500">
                                This score cannot be converted: {remeterOpen.error}
                              </p>
                            ) : !remeterOpen.abc ? (
                              <p className="text-xs text-zinc-500">Converting…</p>
                            ) : (
                              <>
                                <p className="text-xs text-zinc-500">
                                  {remeterOpen.twoFourBars
                                    ? `${remeterOpen.twoFourBars} bar${remeterOpen.twoFourBars > 1 ? 's stay' : ' stays'} in 2/4: a pickup, a bar before a new section or meter, or the last bar. `
                                    : ''}
                                  Applying replaces this cover's score (the dataset files are not
                                  changed) and can be undone above; the structure then needs
                                  confirming again.
                                </p>
                                <AbcChart
                                  abc={remeterOpen.abc}
                                  disabled
                                  height={240}
                                  playingBar={null}
                                  onAbcChange={() => {}}
                                />
                              </>
                            )}
                            <div className="flex gap-3">
                              <button
                                type="button"
                                onClick={applyRemeter}
                                disabled={!remeterOpen.abc}
                                className="text-xs text-cyan-700 dark:text-cyan-300 disabled:opacity-40"
                              >
                                Apply 4/4
                              </button>
                              <button
                                type="button"
                                onClick={() => setRemeter(null)}
                                className="text-xs text-zinc-500"
                              >
                                Cancel
                              </button>
                            </div>
                          </div>
    </>
  );
}
