// BarSections.tsx — the desktop row of five clusters, each a hover-to-expand
// BarSection wrapped in its pulse.
//
// The visibility flags come from `useBarVisibility`; a hidden cluster renders an
// inert spacer so the survivors keep their width. The LM and post-processing
// headers carry switches, so their values arrive as props rather than being read
// here. Moved out of GlobalParamBar.
import React from 'react';
import { useTranslation } from 'react-i18next';
import { AudioWaveform, Brain, Cpu, Plug, Sliders } from 'lucide-react';
import { DiscoPulseWrapper } from '@/components/shared/DiscoPulseWrapper';
import { BarSection, ToggleSwitch } from '../BarSection';
import { ModelsBadge, ModelsDropdown } from '../ModelsDropdown';
import { BackendModelsBadge, BackendModelsDropdown } from '../BackendModelsDropdown';
import { AdaptersBadge, AdaptersDropdown } from '../AdaptersDropdown';
import { Sa3AdapterBadge, Sa3AdapterDropdown } from '../Sa3AdapterDropdown';
import { HeartmulaAdapterBadge, HeartmulaAdapterDropdown } from '../HeartmulaAdapterDropdown';
import { Yue2LmAdapterBadge, Yue2LmAdapterDropdown } from '../Yue2LmAdapterDropdown';
import { FlashLmAdapterBadge, FlashLmAdapterDropdown } from '../FlashLmAdapterDropdown';
import { Mm3LmAdapterBadge, Mm3LmAdapterDropdown } from '../Mm3LmAdapterDropdown';
import { GenerationDropdown } from '../GenerationDropdown';
import { GenerationBadge } from '../generation/GenerationBadge';
import { BackendGenerationBadge, BackendGenerationDropdown } from '../BackendGenerationDropdown';
import { LmThinkingBadge, LmThinkingDropdown } from '../LmThinkingDropdown';
import { BackendLmBadge, BackendLmDropdown } from '../BackendLmDropdown';
import { PostProcessingBadge, PostProcessingDropdown } from '../PostProcessingDropdown';
import type { SectionId } from '../model/barKeys';
import type { BarVisibility } from './useBarVisibility';
import { NotYetPanel, SectionSpacer, UnsupportedBadge } from './SectionChrome';

export interface BarSectionsProps {
  view: BarVisibility;
  openSection: SectionId;
  onOpen: (id: SectionId) => void;
  onClose: (id: SectionId) => void;
  activeBackendId?: string;
  skipLm: boolean;
  onSkipLm: (skip: boolean) => void;
  postProcessingEnabled: boolean;
  onTogglePostProcessing: (on: boolean) => void;
}

export const BarSections: React.FC<BarSectionsProps> = ({
  view,
  openSection,
  onOpen,
  onClose,
  activeBackendId,
  skipLm,
  onSkipLm,
  postProcessingEnabled,
  onTogglePostProcessing,
}) => {
  const { t } = useTranslation();

  return (
    <div className="flex-1 flex items-stretch divide-x divide-white/5">
      {view.showModels && (
        <DiscoPulseWrapper hue={0} stem="snare" className="flex-1 min-w-0">
          <BarSection
            id="models"
            label={t('globalBar.models')}
            icon={<Cpu size={14} />}
            badge={view.useBackendModelPicker ? <BackendModelsBadge /> : <ModelsBadge />}
            accentColor="pink"
            isOpen={openSection === 'models'}
            onOpen={() => onOpen('models')}
            onClose={() => onClose('models')}
          >
            {view.useBackendModelPicker ? (
              <BackendModelsDropdown key={activeBackendId} />
            ) : (
              <ModelsDropdown />
            )}
          </BarSection>
        </DiscoPulseWrapper>
      )}
      {!view.showModels && <SectionSpacer />}

      {view.showAdapters && (
        <DiscoPulseWrapper hue={72} stem="snare" className="flex-1 min-w-0">
          <BarSection
            id="adapters"
            label={t('globalBar.adapters')}
            icon={<Plug size={14} />}
            badge={
              view.isSa3 ? (
                <Sa3AdapterBadge />
              ) : view.adaptersSupported ? (
                <AdaptersBadge />
              ) : view.heartmulaAdapters ? (
                <HeartmulaAdapterBadge />
              ) : view.lmAdaptersAreEngineState ? (
                <Yue2LmAdapterBadge />
              ) : view.lmAdaptersSupported && view.catalogueAdapters ? (
                <FlashLmAdapterBadge />
              ) : view.lmAdaptersSupported ? (
                <Mm3LmAdapterBadge />
              ) : (
                <UnsupportedBadge />
              )
            }
            accentColor="emerald"
            isOpen={openSection === 'adapters'}
            onOpen={() => onOpen('adapters')}
            onClose={() => onClose('adapters')}
          >
            {view.isSa3 ? (
              <Sa3AdapterDropdown />
            ) : view.adaptersSupported ? (
              <AdaptersDropdown />
            ) : view.heartmulaAdapters ? (
              <HeartmulaAdapterDropdown />
            ) : view.lmAdaptersAreEngineState ? (
              <Yue2LmAdapterDropdown />
            ) : view.lmAdaptersSupported && view.catalogueAdapters ? (
              <FlashLmAdapterDropdown />
            ) : view.lmAdaptersSupported ? (
              <Mm3LmAdapterDropdown />
            ) : (
              <NotYetPanel feature="Adapters" />
            )}
          </BarSection>
        </DiscoPulseWrapper>
      )}

      {view.showGeneration && (
        <DiscoPulseWrapper hue={144} stem="snare" className="flex-1 min-w-0">
          <BarSection
            id="generation"
            label={t('globalBar.generation')}
            icon={<Sliders size={14} />}
            badge={view.useBackendGenPicker ? <BackendGenerationBadge /> : <GenerationBadge />}
            accentColor="sky"
            isOpen={openSection === 'generation'}
            onOpen={() => onOpen('generation')}
            onClose={() => onClose('generation')}
          >
            {view.useBackendGenPicker ? <BackendGenerationDropdown /> : <GenerationDropdown />}
          </BarSection>
        </DiscoPulseWrapper>
      )}
      {!view.showGeneration && <SectionSpacer />}

      {view.showLm && (
        <DiscoPulseWrapper hue={216} stem="snare" className="flex-1 min-w-0">
          <BarSection
            id="lm"
            label={t('globalBar.lm')}
            icon={<Brain size={14} />}
            badge={view.aceLm ? <LmThinkingBadge /> : <BackendLmBadge />}
            accentColor="pink"
            isOpen={openSection === 'lm'}
            onOpen={() => onOpen('lm')}
            onClose={() => onClose('lm')}
            headerToggle={
              view.aceLm ? (
                <ToggleSwitch
                  checked={!skipLm}
                  onChange={(on) => onSkipLm(!on)}
                  accentColor="pink"
                />
              ) : undefined
            }
          >
            {view.aceLm ? <LmThinkingDropdown /> : <BackendLmDropdown />}
          </BarSection>
        </DiscoPulseWrapper>
      )}
      {!view.showLm && <SectionSpacer />}

      {view.showPostProcessing && (
        <DiscoPulseWrapper hue={288} stem="snare" className="flex-1 min-w-0">
          <BarSection
            id="postprocessing"
            label={t('globalBar.postProcessing')}
            icon={<AudioWaveform size={14} />}
            badge={view.postProcessingSupported ? <PostProcessingBadge /> : <UnsupportedBadge />}
            accentColor="amber"
            isOpen={openSection === 'postprocessing'}
            onOpen={() => onOpen('postprocessing')}
            onClose={() => onClose('postprocessing')}
            headerToggle={
              view.postProcessingSupported ? (
                <ToggleSwitch
                  checked={postProcessingEnabled}
                  onChange={onTogglePostProcessing}
                  accentColor="amber"
                />
              ) : undefined
            }
          >
            {view.postProcessingSupported ? (
              <PostProcessingDropdown />
            ) : (
              <NotYetPanel feature="Post-processing" />
            )}
          </BarSection>
        </DiscoPulseWrapper>
      )}
    </div>
  );
};
