// QualitySection.tsx — which render the quality evaluator scores.
import React from 'react';
import { useTranslation } from 'react-i18next';
import { BarChart3 } from 'lucide-react';
import { useGlobalParamsSlice, paramReset } from '@/stores/globalParamsStore';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { Accordion } from '../AccordionSection';
import { QUALITY_KEYS } from './keys';

export const QualitySection: React.FC = () => {
  const { t } = useTranslation();
  const gp = useGlobalParamsSlice(QUALITY_KEYS);
  return (
    <>
      {/* 5. Quality Evaluator */}
      <Accordion
        icon={<BarChart3 size={14} />}
        label={t('pp.qualityEval')}
        accentColor="emerald"
        persistKey="hs-ppAccordion-quality"
        toggle={{ checked: gp.qualityEvalEnabled, onChange: gp.setQualityEvalEnabled }}
        onReset={paramReset('qualityEvalEnabled')}
        badge={
          gp.qualityEvalEnabled ? (
            <span className="text-[10px] text-emerald-400/60 font-mono">
              {gp.qualityEvalTarget === 'both'
                ? 'Raw+Master'
                : gp.qualityEvalTarget === 'mastered'
                  ? 'Mastered'
                  : 'Unmastered'}
            </span>
          ) : undefined
        }
      >
        <div className="space-y-3 py-2">
          <p className="text-xs text-zinc-500 leading-relaxed">{t('pp.qualityEvalDesc')}</p>
          <div>
            <ParamLabel
              label={t('pp.qualityEvalTarget')}
              rootClassName="mb-1.5"
              className="text-[11px] font-medium text-zinc-500"
              onReset={paramReset('qualityEvalTarget')}
            />
            <div className="flex rounded-lg border border-zinc-200 dark:border-white/10 overflow-hidden">
              {(['unmastered', 'mastered', 'both'] as const).map((opt) => (
                <button
                  key={opt}
                  onClick={() => gp.setQualityEvalTarget(opt)}
                  className={`
                    flex-1 px-2 py-1.5 text-[11px] font-semibold transition-all
                    ${
                      gp.qualityEvalTarget === opt
                        ? 'bg-emerald-500/15 text-emerald-400 border-emerald-500/30'
                        : 'text-zinc-500 hover:text-zinc-300 hover:bg-white/5'
                    }
                    ${opt !== 'unmastered' ? 'border-l border-zinc-200 dark:border-white/10' : ''}
                  `}
                >
                  {t(`pp.qualityEval${opt.charAt(0).toUpperCase() + opt.slice(1)}`)}
                </button>
              ))}
            </div>
          </div>
        </div>
      </Accordion>
    </>
  );
};
