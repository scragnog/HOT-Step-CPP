// PlannerAdapter.tsx — the LM half of the panel: a song-structure adapter on the
// 5 Hz planner, which pairs with the DiT adapter above and shares its trigger.
//
// The strength slider is always visible, because it also governs planner
// adapters supplied by album presets.
import React from 'react';
import { useTranslation } from 'react-i18next';
import { Circle, RotateCcw, X } from 'lucide-react';
import { ParamSlider } from '../params/ParamSlider';
import { ADAPTER_PARAMS } from '../params/descriptors';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { HintButton } from '@/components/shared/controls/HintButton';
import { formatBytes } from '@/utils/format/format';
import type { LmAdapterEntry } from '../../../../../server/src/contracts/adapters';

export interface PlannerAdapterProps {
  folder: string;
  onFolder: (folder: string) => void;
  adapters: LmAdapterEntry[];
  activePath: string;
  onSelect: (path: string) => void;
  onRescan: () => void;
}

export const PlannerAdapter: React.FC<PlannerAdapterProps> = ({
  folder,
  onFolder,
  adapters,
  activePath,
  onSelect,
  onRescan,
}) => {
  const { t } = useTranslation();
  const activeName = adapters.find((a) => a.path === activePath)?.name || activePath;

  return (
    <div className="space-y-2 pt-2 border-t border-zinc-200 dark:border-white/5">
      <div className="flex items-center justify-between">
        <ParamLabel
          label="Planner Adapter (LM)"
          underline={false}
          className="text-[10px] font-semibold text-violet-400 uppercase tracking-wider"
          info="An artist-trained song-structure adapter applied to the planner LM at runtime. Pairs with the matching DiT adapter, which carries timbre — same trigger word."
        />
        <HintButton
          label={t('adapter.rescanPlanner', 'Rescan adapters/lm')}
          info={t(
            'adapter.rescanPlannerInfo',
            'Looks for new planner adapters in the LM adapter folder.',
          )}
          ariaLabel={t('adapter.rescan', 'Rescan')}
          onClick={onRescan}
          className="text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300 transition-colors"
        >
          <RotateCcw size={12} />
        </HintButton>
      </div>
      <input
        type="text"
        value={folder}
        onChange={(e) => onFolder(e.target.value)}
        placeholder="Scan folder (empty = adapters/lm)"
        className="w-full px-3 py-1.5 rounded-lg bg-zinc-100 dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 text-[11px] text-zinc-700 dark:text-zinc-300 placeholder-zinc-500 focus:border-violet-500/50 outline-none transition-colors"
      />
      {adapters.length === 0 ? (
        <p className="text-[10px] text-zinc-600 px-1">
          None found in adapters/lm — train one with Side-Step's lm-train.
        </p>
      ) : (
        <div
          className="rounded-xl bg-zinc-50/80 dark:bg-zinc-900/50 border border-zinc-200 dark:border-white/5 overflow-hidden"
          style={{ maxHeight: '160px', overflowY: 'auto' }}
        >
          {adapters.map((a) => {
            const isActive = activePath === a.path;
            return (
              <button
                key={a.path}
                onClick={() => onSelect(isActive ? '' : a.path)}
                className={`w-full flex items-center gap-2 px-3 py-2 text-left transition-colors ${
                  isActive
                    ? 'bg-violet-500/10 border-l-2 border-violet-500'
                    : 'hover:bg-white/5 border-l-2 border-transparent'
                }`}
              >
                {isActive ? (
                  <Circle size={8} fill="currentColor" className="text-violet-500 flex-shrink-0" />
                ) : (
                  <Circle size={8} className="text-zinc-600 flex-shrink-0" />
                )}
                <span
                  className={`text-xs truncate flex-1 ${isActive ? 'text-violet-400 font-medium' : 'text-zinc-600 dark:text-zinc-400'}`}
                >
                  {a.name}
                </span>
                {/* Per-base + per-run layout: names are unsuffixed, the parent
                    lm-* folder carries the size and each training run sits in a
                    stamped subfolder — show both so same-artist entries stay
                    distinguishable. */}
                {a.run && (
                  <span
                    className="text-zinc-500 flex-shrink-0 font-mono"
                    style={{ fontSize: '9px' }}
                    data-tooltip={a.run}
                  >
                    {a.run.slice(0, 10)}
                  </span>
                )}
                {/* Artist-match eval score (hot_step_eval.json) — LOWER =
                    closer to the artist. Green when the verdict was 'toward'. */}
                {typeof a.evalScore === 'number' && (
                  <span
                    className={`flex-shrink-0 font-mono ${
                      a.evalVerdict === 'toward'
                        ? 'text-emerald-500'
                        : a.evalVerdict === 'away'
                          ? 'text-red-400'
                          : 'text-zinc-500'
                    }`}
                    style={{ fontSize: '9px' }}
                    data-tooltip={`Artist-match score (lower = closer) — verdict: ${a.evalVerdict || 'n/a'}`}
                  >
                    {a.evalScore.toFixed(3)}
                  </span>
                )}
                {a.lmSize && (
                  <span
                    className="text-violet-400/70 flex-shrink-0 font-mono"
                    style={{ fontSize: '10px' }}
                  >
                    {a.lmSize}
                  </span>
                )}
                <span className="text-zinc-600 flex-shrink-0" style={{ fontSize: '10px' }}>
                  {formatBytes(a.size)}
                </span>
              </button>
            );
          })}
        </div>
      )}
      {activePath && (
        <div className="px-3 py-2 rounded-xl bg-violet-500/10 border border-violet-500/20">
          <div className="flex items-center gap-2">
            <span
              className="text-xs text-violet-400 font-medium truncate flex-1"
              data-tooltip={activePath}
            >
              {activeName}
            </span>
            <HintButton
              label={t('adapter.unloadPlanner', 'Unload planner adapter')}
              info={t(
                'adapter.unloadPlannerInfo',
                'Clears the planner adapter from this session. The adapter file stays on disk.',
              )}
              ariaLabel={t('adapter.unload', 'Unload')}
              onClick={() => onSelect('')}
              rootClassName="flex-shrink-0"
              className="text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300 transition-colors flex-shrink-0"
            >
              <X size={12} />
            </HintButton>
          </div>
        </div>
      )}
      {/* Global planner strength — ALWAYS visible: like the DiT Adapter Scale,
          it also governs planner adapters supplied by Album Presets. */}
      <ParamSlider descriptor={ADAPTER_PARAMS.lmAdapterScale} />
      <p className="text-[9px] text-zinc-500 leading-relaxed -mt-1">
        Applies to the adapter above AND album-preset planner adapters. 1.0 = as trained; above ~1.4
        risks repetitive planning — prefer more training epochs over slider overdrive.
      </p>
    </div>
  );
};
