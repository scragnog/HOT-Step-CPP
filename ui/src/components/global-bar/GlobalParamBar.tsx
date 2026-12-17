import { useQuery } from '@tanstack/react-query';
import { aceModelsOptions } from '@/queries/global-models/options';
import { LANDSCAPE_DESKTOP_QUERY, useMediaQuery } from '@/hooks/useMediaQuery';
// GlobalParamBar.tsx — Horizontal top bar with hover-to-expand engine config sections
//
// Renders 5 sections: Models, Adapters, Generation, LM/Thinking, Post-Processing.
// Each section shows a summary badge and expands on hover to reveal controls.
// Sits full-width at the top of the entire window (above sidebar).
//
// Composition only since item 75: which clusters a backend shows is
// bar/useBarVisibility, the desktop row is bar/BarSections, the narrow layout is
// bar/MobileBar + bar/MobileSettingsSheet, and the placeholder/spacer/accordion
// chrome is bar/SectionChrome. What stays here is bar state, the model
// auto-select and models-missing side effects, and the modal mounts.

import React, { useState, useCallback, useEffect, useRef } from 'react';
import { useTimeout } from '@/hooks/useTimeout';
import { Bookmark } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { useGlobalParamsSlice } from '@/stores/globalParamsStore';
import { ModelManagerModal } from '@/components/model-manager/ModelManagerModal';
import { MonitorBar } from './MonitorBar';
import { useVstChainStore } from '@/stores/vstChainStore';
import { ProfilesModal } from './ProfilesModal';
import { QueryError } from '@/components/shared/feedback/QueryError';
import { healthOptions } from '../../queries/shell-queue/settings';
import { engineNotice, noModelsRefetchInterval } from '@/components/shared/status/noModelsPoll';
import { usePlaylist } from '../../stores/playlistStore';
import { useBarVisibility } from './bar/useBarVisibility';
import { BarSections } from './bar/BarSections';
import { MobileBar } from './bar/MobileBar';
import { MobileSettingsSheet } from './bar/MobileSettingsSheet';
import { ModelsMissingBanner } from './bar/ModelsMissingBanner';
import { BAR_KEYS, type SectionId } from './model/barKeys';
import { MODEL_SELECTION_KEYS } from './model/modelKeys';
import { dismissModelManagerAutoOpen, wasModelManagerDismissed } from './model/modelManagerDismissed';

export const GlobalParamBar: React.FC<{
  onOpenMobileNav?: () => void;
  onOpenMobilePlaylist?: () => void;
}> = ({ onOpenMobileNav, onOpenMobilePlaylist }) => {
  const { t } = useTranslation();
  const { items: playlistItems } = usePlaylist();
  const [openSection, setOpenSection] = useState<SectionId>(null);
  const gp = useGlobalParamsSlice(BAR_KEYS);
  const modelsGp = useGlobalParamsSlice(MODEL_SELECTION_KEYS);
  const monitoring = useVstChainStore((s) => s.monitoring);
  const { visibility, activeBackendId, modelsMissing } = useBarVisibility();

  // ── Auto-select models when engine becomes ready ────────────────
  // Polls the engine until it returns a model list, then auto-selects
  // the first available model for any empty slot. Runs independently
  // of the Model Manager modal state.
  const [showModelManager, setShowModelManager] = useState(false);
  const [showProfiles, setShowProfiles] = useState(false);
  const [showMobileSettings, setShowMobileSettings] = useState(false);
  const [sheetOpenSection, setSheetOpenSection] = useState<SectionId>(null);

  // Crossing into the desktop layout closes the sheet, whose opener is hidden
  // there. `useMediaQuery` owns the listener, and the close is a render-time
  // adjustment rather than an effect: the render that first sees the desktop
  // layout is the one that must not draw the sheet. A second state is not
  // needed — the condition tests the sheet's own flag, so it re-renders once
  // and stays closed (returning to a narrow viewport must not resurrect it).
  const desktopLayout = useMediaQuery(LANDSCAPE_DESKTOP_QUERY);
  if (desktopLayout && showMobileSettings) setShowMobileSettings(false);

  const modelsQuery = useQuery(aceModelsOptions());
  const healthQuery = useQuery({ ...healthOptions(), refetchInterval: noModelsRefetchInterval });
  const notice = engineNotice(healthQuery.data?.engine);
  const availableModels = modelsQuery.data;
  useEffect(() => {
    const models = availableModels?.models;
    if (!models) return;
    if (models.dit?.length && !modelsGp.ditModel) modelsGp.setDitModel(models.dit[0]);
    if (models.lm?.length && !modelsGp.lmModel) modelsGp.setLmModel(models.lm[0]);
    if (models.vae?.length && !modelsGp.vaeModel) modelsGp.setVaeModel(models.vae[0]);
    if (models.embedding?.length && !modelsGp.embeddingModel)
      modelsGp.setEmbeddingModel(models.embedding[0]);
  }, [availableModels, modelsGp]);

  // ── Auto-open Model Manager on first launch ──────────────────────
  // Separate from auto-select — only opens the modal if, after giving
  // the engine time to start, there are genuinely no models available.
  useTimeout(
    () => setShowModelManager(true),
    8000,
    notice === 'no-models' && !wasModelManagerDismissed(),
  );

  // The banner's dismissal is per backend: re-arm on ANY switch, so a dismissal
  // on one backend doesn't stick forever after moving to another whose models
  // also happen to be missing.
  const [bannerDismissed, setBannerDismissed] = useState(false);
  const lastBackendRef = useRef<string | undefined>(undefined);
  const missingBackend = modelsMissing?.backend;
  useEffect(() => {
    if (missingBackend !== lastBackendRef.current) setBannerDismissed(false);
    lastBackendRef.current = missingBackend;
  }, [missingBackend]);

  const handleOpen = useCallback((id: SectionId) => {
    setOpenSection(id);
  }, []);

  // Only close if the requesting section is still the one that's open.
  // Prevents the leaving section's delayed close from killing a newly-opened neighbour.
  const handleClose = useCallback((id: SectionId) => {
    setOpenSection((prev) => (prev === id ? null : prev));
  }, []);

  const toggleSheetSection = useCallback((id: SectionId) => {
    setSheetOpenSection((prev) => (prev === id ? null : id));
  }, []);

  return (
    <div
      className="flex-shrink-0 relative z-40 bg-white/95 dark:bg-zinc-900/95 border-b border-zinc-200 dark:border-white/5"
      style={{ backdropFilter: 'blur(20px)' }}
    >
      {modelsQuery.isError && (
        <div className="px-3 pt-1.5">
          <QueryError
            error={modelsQuery.error}
            onRetry={() => void modelsQuery.refetch()}
            compact
          />
        </div>
      )}

      <MobileBar
        onOpenNav={onOpenMobileNav}
        onOpenPlaylist={onOpenMobilePlaylist}
        playlistCount={playlistItems.length}
        onOpenSettings={() => setShowMobileSettings(true)}
      />

      {/* Desktop bar — full 5-section layout (hidden < 1024px) */}
      <div className="flex max-[1023px]:hidden portrait:hidden items-stretch">
        {/* Logo */}
        <div className="flex items-center justify-center flex-shrink-0 border-r border-zinc-200 dark:border-white/5 w-[199px] bg-black">
          <img
            src="/logo.webp"
            alt="HOT-Step"
            style={{ width: '140px' }}
            className="h-auto object-contain"
            draggable={false}
          />
        </div>

        <BarSections
          view={visibility}
          openSection={openSection}
          onOpen={handleOpen}
          onClose={handleClose}
          activeBackendId={activeBackendId}
          skipLm={gp.skipLm}
          onSkipLm={gp.setSkipLm}
          postProcessingEnabled={gp.postProcessingEnabled}
          onTogglePostProcessing={gp.setPostProcessingEnabled}
        />

        {/* Right — MonitorBar when active, otherwise Profiles (VRAM lives in the Terminal box) */}
        <div
          className={`flex items-center gap-2 flex-shrink-0 px-3 border-l border-zinc-200 dark:border-white/5 transition-all overflow-hidden ${monitoring ? 'w-[300px]' : 'w-auto'}`}
        >
          {monitoring ? (
            <MonitorBar />
          ) : (
            <>
              {/* Mini version of the BarSection tabs to the left */}
              <button
                onClick={() => setShowProfiles(true)}
                data-tooltip={t('globalBar.profiles')}
                className="group flex items-center gap-1.5 px-2 py-1.5 rounded-lg hover:bg-pink-500/10 transition-colors duration-150"
              >
                <Bookmark
                  size={13}
                  className="flex-shrink-0 text-zinc-500 group-hover:text-pink-400 transition-colors duration-150"
                />
                <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-600 dark:text-zinc-400 group-hover:text-zinc-800 dark:group-hover:text-zinc-200 transition-colors duration-150">
                  {t('globalBar.profiles')}
                </span>
              </button>
            </>
          )}
        </div>
      </div>

      {modelsMissing && !bannerDismissed && (
        <ModelsMissingBanner
          missing={modelsMissing}
          onOpenManager={() => setShowModelManager(true)}
          onDismiss={() => setBannerDismissed(true)}
        />
      )}

      {/* Parameter Profiles Modal */}
      {showProfiles && <ProfilesModal onClose={() => setShowProfiles(false)} />}

      {/* Model Manager Modal — rendered here (always mounted) so auto-open works */}
      {showModelManager && (
        <ModelManagerModal
          onClose={() => {
            setShowModelManager(false);
            dismissModelManagerAutoOpen();
          }}
        />
      )}

      {showMobileSettings && (
        <MobileSettingsSheet
          view={visibility}
          activeBackendId={activeBackendId}
          openSection={sheetOpenSection}
          onToggleSection={toggleSheetSection}
          onClose={() => setShowMobileSettings(false)}
          skipLm={gp.skipLm}
          onSkipLm={gp.setSkipLm}
          postProcessingEnabled={gp.postProcessingEnabled}
          onTogglePostProcessing={gp.setPostProcessingEnabled}
        />
      )}
    </div>
  );
};
