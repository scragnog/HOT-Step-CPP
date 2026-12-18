// AdaptersDropdown.tsx — adapter configuration for the global param bar.
//
// Composition only since item 73: the panel's queries, folder scan and stack
// maths are `adapters/useAdapterPanel`, and each visual section is its own file
// under `adapters/`. What is left here is the mode switch, the order the
// sections appear in, and the file browser, which is shared by both modes.
//
// Self-contained with Simple and Advanced modes, file browser and group scales.
import React from 'react';
import { useTranslation } from 'react-i18next';
import { QueryError } from '@/components/shared/feedback/QueryError';
import { FileBrowserModal } from '@/components/shared/overlays/FileBrowserModal';
import { Toggle } from '@/components/shared/controls/Toggle';
import { usePersistedState } from '@/hooks/usePersistedState';
import { useGlobalParamsSlice, GLOBAL_PARAM_DEFAULTS } from '@/stores/globalParamsStore';
import { DEFAULT_SETTINGS, type AppSettings } from '@/components/settings/SettingsPanel';
import { getModelFormat } from '@/utils/format/modelLabels';
import { useAdapterPanel } from './adapters/useAdapterPanel';
import { ModeToggle } from './adapters/ModeToggle';
import { SimpleAdapter } from './adapters/SimpleAdapter';
import { AdapterFolder } from './adapters/AdapterFolder';
import { AdapterStack } from './adapters/AdapterStack';
import { PlannerAdapter } from './adapters/PlannerAdapter';
import { SharedControls } from './adapters/SharedControls';
import { GroupScales } from './adapters/GroupScales';

export { AdaptersBadge } from './adapters/AdaptersBadge';

const ADAPTER_KEYS = ['adapterRuntimeDora', 'setAdapterRuntimeDora'] as const;

export const AdaptersDropdown: React.FC = () => {
  const { t } = useTranslation();
  const [settings] = usePersistedState<AppSettings>('ace-settings', DEFAULT_SETTINGS);
  const { adapterRuntimeDora, setAdapterRuntimeDora } = useGlobalParamsSlice(ADAPTER_KEYS);
  const panel = useAdapterPanel();
  const { gp } = panel;
  const showQuant =
    gp.adapterMode === 'runtime' || gp.adapterMode === 'runtime_lowrank' || panel.hasWindows;

  return (
    <div className="space-y-3">
      {panel.lmQuery.isError && (
        <QueryError
          error={panel.lmQuery.error}
          onRetry={() => void panel.lmQuery.refetch()}
          compact
        />
      )}
      <Toggle
        size="sm"
        checked={adapterRuntimeDora === true}
        onChange={setAdapterRuntimeDora}
        defaultValue={GLOBAL_PARAM_DEFAULTS.adapterRuntimeDora}
        label={t('adapter.runtimeDora')}
        info={t('adapter.runtimeDoraInfo')}
      />

      <ModeToggle advanced={gp.advancedAdapters} onChange={gp.setAdvancedAdapters} />

      {/* ═══ SIMPLE MODE ═══ */}
      {!gp.advancedAdapters && (
        <SimpleAdapter
          path={gp.adapter}
          filename={panel.adapterFilename}
          triggerWord={panel.triggerWord}
          triggerUseFilename={settings.triggerUseFilename}
          triggerPlacement={settings.triggerPlacement}
          onPath={gp.setAdapter}
          onBrowse={() => panel.setFileBrowserOpen(true)}
          onClear={() => gp.setAdapter('')}
        />
      )}

      {/* ═══ ADVANCED MODE ═══ */}
      {gp.advancedAdapters && (
        <>
          <AdapterFolder
            folder={gp.adapterFolder}
            onFolder={gp.setAdapterFolder}
            onScan={() => panel.handleScan()}
            onBrowse={() => panel.setFileBrowserOpen(true)}
            scanning={panel.scanning}
            scanError={panel.scanError}
            files={panel.adapterFiles}
            activePaths={panel.stack.map((e) => e.path)}
            onToggleFile={(path) => gp.toggleAdapterInStack(path, 1.0)}
          />
          <AdapterStack
            stack={panel.stack}
            multiStack={panel.multiStack}
            isBlend={panel.isBlend}
            onSetMode={gp.setAdapterStackMode}
            onSetScale={gp.setAdapterStackScale}
            onToggle={gp.toggleAdapterInStack}
            onClearAll={() => gp.setAdapterStack([])}
            onSetWindow={panel.setWindowPct}
            winStartPct={panel.winStartPct}
            winEndPct={panel.winEndPct}
            hasWindows={panel.hasWindows}
            fileLabel={panel.fileLabel}
            effectiveScale={panel.effectiveScale}
            trigger={{
              words: panel.stackTriggerWords,
              useFilename: settings.triggerUseFilename,
              placement: settings.triggerPlacement,
            }}
          />
        </>
      )}

      {/* ═══ PLANNER ADAPTER (LM) — song-structure LoRA on the 5Hz planner ═══ */}
      <PlannerAdapter
        folder={gp.lmAdapterFolder}
        onFolder={gp.setLmAdapterFolder}
        adapters={panel.lmAdapters}
        activePath={gp.lmAdapter}
        onSelect={gp.setLmAdapter}
        onRescan={panel.refreshLmAdapters}
      />

      {/* ═══ SHARED CONTROLS (when adapter selected) ═══ */}
      {panel.hasAdapter && (
        <>
          <SharedControls
            advanced={gp.advancedAdapters}
            noAdapterRender={gp.noAdapterRender}
            onNoAdapterRender={gp.setNoAdapterRender}
            mode={gp.adapterMode}
            onMode={gp.setAdapterMode}
            mergeLowVram={gp.adapterMergeLowVram}
            onMergeLowVram={gp.setAdapterMergeLowVram}
            runtimeQuant={gp.adapterRuntimeQuant}
            onRuntimeQuant={gp.setAdapterRuntimeQuant}
            showQuant={showQuant}
            rebaseSource={gp.rebaseSource}
            onRebaseSource={gp.setRebaseSource}
            rebaseOptions={panel.ditModels.filter((m) => getModelFormat(m) === 'safetensors')}
          />
          <GroupScales
            open={panel.showGroupScales}
            onToggleOpen={() => panel.setShowGroupScales(!panel.showGroupScales)}
            allDefault={panel.allDefault}
            scales={gp.adapterGroupScales}
            onChange={panel.handleGroupScaleChange}
            onReset={panel.resetGroupScales}
          />
        </>
      )}

      {/* File Browser Modal */}
      <FileBrowserModal
        open={panel.fileBrowserOpen}
        onClose={() => panel.setFileBrowserOpen(false)}
        onSelect={panel.handleBrowseSelect}
        mode={panel.fileBrowserMode}
        startPath={gp.advancedAdapters ? gp.adapterFolder : undefined}
        filter="adapters"
        title={
          gp.advancedAdapters ? t('adapter.selectAdapterFolder') : t('adapter.selectAdapterFile')
        }
      />
    </div>
  );
};
