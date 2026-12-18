// MobileSettingsSheet.tsx — the full-height settings overlay on narrow screens.
//
// The same five clusters as the desktop row, as inline accordions instead of
// hover-expanding bars. Kept as its own file rather than sharing one section
// table with BarSections: the two differ in wrapper, in badge mount point and in
// open-state model, and item 75 only asks for the bar to stop being one file.
import React from 'react';
import { useTranslation } from 'react-i18next';
import { AudioWaveform, Brain, Cpu, Plug, Settings, Sliders, X } from 'lucide-react';
import { Drawer } from '@/components/shared/overlays/Drawer';
import { ToggleSwitch } from '../BarSection';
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
import { NotYetPanel, SheetSection, UnsupportedBadge } from './SectionChrome';

export interface MobileSettingsSheetProps {
  view: BarVisibility;
  activeBackendId?: string;
  openSection: SectionId;
  onToggleSection: (id: SectionId) => void;
  onClose: () => void;
  skipLm: boolean;
  onSkipLm: (skip: boolean) => void;
  postProcessingEnabled: boolean;
  onTogglePostProcessing: (on: boolean) => void;
}

export const MobileSettingsSheet: React.FC<MobileSettingsSheetProps> = ({
  view,
  activeBackendId,
  openSection,
  onToggleSection,
  onClose,
  skipLm,
  onSkipLm,
  postProcessingEnabled,
  onTogglePostProcessing,
}) => {
  const { t } = useTranslation();

  return (
    <Drawer onClose={onClose} ariaLabel={t('globalBar.mobileSettingsTitle')}>
      {/* Header */}
      <div className="flex items-center gap-3 px-4 py-3 border-b border-zinc-200 dark:border-white/10 flex-shrink-0">
        <Settings size={16} className="text-zinc-500" />
        <span className="flex-1 text-[13px] font-semibold text-zinc-800 dark:text-zinc-200">
          {t('globalBar.mobileSettingsTitle')}
        </span>
        <button
          onClick={onClose}
          className="p-1.5 rounded-lg hover:bg-zinc-100 dark:hover:bg-white/10 text-zinc-500 transition-colors"
          aria-label={t('globalBar.mobileSettingsClose')}
        >
          <X size={16} />
        </button>
      </div>
      {/* Sections — scrollable */}
      <div className="flex-1 overflow-y-auto p-4 space-y-3">
        {view.showModels && (
          <SheetSection
            label={t('globalBar.models')}
            icon={<Cpu size={14} />}
            badge={view.useBackendModelPicker ? <BackendModelsBadge /> : <ModelsBadge />}
            accentColor="pink"
            isOpen={openSection === 'models'}
            onToggle={() => onToggleSection('models')}
          >
            {view.useBackendModelPicker ? (
              <BackendModelsDropdown key={activeBackendId} />
            ) : (
              <ModelsDropdown />
            )}
          </SheetSection>
        )}
        <SheetSection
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
          onToggle={() => onToggleSection('adapters')}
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
        </SheetSection>
        {view.showGeneration && (
          <SheetSection
            label={t('globalBar.generation')}
            icon={<Sliders size={14} />}
            badge={view.useBackendGenPicker ? <BackendGenerationBadge /> : <GenerationBadge />}
            accentColor="sky"
            isOpen={openSection === 'generation'}
            onToggle={() => onToggleSection('generation')}
          >
            {view.useBackendGenPicker ? <BackendGenerationDropdown /> : <GenerationDropdown />}
          </SheetSection>
        )}
        {view.showLm && (
          <SheetSection
            label={t('globalBar.lm')}
            icon={<Brain size={14} />}
            badge={view.aceLm ? <LmThinkingBadge /> : <BackendLmBadge />}
            accentColor="pink"
            isOpen={openSection === 'lm'}
            onToggle={() => onToggleSection('lm')}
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
          </SheetSection>
        )}
        {view.showPostProcessing && (
          <SheetSection
            label={t('globalBar.postProcessing')}
            icon={<AudioWaveform size={14} />}
            badge={view.postProcessingSupported ? <PostProcessingBadge /> : <UnsupportedBadge />}
            accentColor="amber"
            isOpen={openSection === 'postprocessing'}
            onToggle={() => onToggleSection('postprocessing')}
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
          </SheetSection>
        )}
      </div>
    </Drawer>
  );
};
