// SettingsPanel.tsx — Application settings with persistent state
//
// All settings use localStorage via usePersistedState and survive page refreshes.
// Environment settings read from / write to the server's .env file.

import React, { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Zap, Settings2, Key, Database, Gauge, Bug, RefreshCw, Info } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import {
  engineWorkersOptions,
  healthOptions,
  updatesStatusOptions,
} from '../../queries/shell-queue/settings';
import { DEFAULT_SETTINGS, type AppSettings } from '../../app/appSettings';
import { themesFor } from '../../themes/registry';
import { useEnvSettingsForm } from './useEnvSettingsForm';
import { DataFolderPanel } from './DataFolderPanel';
import { WorkspaceArchivePanel } from './WorkspaceArchivePanel';
import { SettingsBackupPanel } from './SettingsBackupPanel';
import { UpdatesPanel } from './UpdatesPanel';
import { ReportIssuePanel } from './ReportIssuePanel';
import { StemStorage } from './StemStorage';
import { DangerZone } from './DangerZone';
import { FileBrowserModal } from '@/components/shared/overlays/FileBrowserModal';
import './SettingsPanel.css';
import { getCoverSet, type CoverSet } from '@/utils/storage/defaultCover';
import { GeneralSection } from './sections/GeneralSection';
import { EnvironmentSection } from './sections/EnvironmentSection';
import { AiServicesSection } from './sections/AiServicesSection';
import { PerformanceSection } from './sections/PerformanceSection';

// Defined in app/appSettings.ts so the studio shell can read them without this panel.
export { DEFAULT_SETTINGS, type AppSettings };

interface SettingsPanelProps {
  settings: AppSettings;
  onSettingsChange: (settings: AppSettings) => void;
  onNukeComplete?: () => void;
}

export const SettingsPanel: React.FC<SettingsPanelProps> = ({
  settings,
  onSettingsChange,
  onNukeComplete,
}) => {
  const { t } = useTranslation();
  const [coverSet, setCoverSetState] = useState<CoverSet>(getCoverSet);
  const classicSkins = themesFor('classic');
  const [skin, setSkin] = useState(() => {
    const id = document.documentElement.getAttribute('data-skin') ?? '';
    return classicSkins.some((t) => t.id === id) ? id : '';
  });
  // The release tag the server reports; a git checkout says "dev" (#185).
  const appVersion = String(useQuery(healthOptions()).data?.version || '');
  const updateStatus = useQuery({
    ...updatesStatusOptions(),
    refetchInterval: (q) => (q.state.data?.checking ? 2000 : false),
  }).data?.status;

  const update = <K extends keyof AppSettings>(key: K, value: AppSettings[K]) => {
    onSettingsChange({ ...settings, [key]: value });
  };

  // ── Environment (.env) form ─────────────────────────────────────
  // The hook owns the draft/seed/save lifecycle over envOptions(); the tabs
  // receive the whole form and the panel keeps only what the file browser
  // modal needs.
  const envForm = useEnvSettingsForm();
  const { values: envValues, change: handleEnvChange } = envForm;

  // Engine workers for the experimental multi-GPU section: observed and polled
  // while mounted, separate from the editable env form (read-only status).
  const engineWorkers = useQuery(engineWorkersOptions()).data ?? null;

  // Subsection open/close state
  const [openSections, setOpenSections] = useState<Record<string, boolean>>({
    engine: true,
    server: true,
    apiKeys: true,
    llmConfig: true,
    llmEndpoints: false,
    labeling: false,
    paths: true,
  });
  const toggleSection = (key: string) =>
    setOpenSections((prev) => ({ ...prev, [key]: !prev[key] }));

  // File browser modal state
  const [browseKey, setBrowseKey] = useState<string | null>(null);

  const handleBrowse = (key: string) => {
    setBrowseKey(key);
  };

  const handleBrowseSelect = (selectedPath: string) => {
    if (browseKey) {
      handleEnvChange(browseKey, selectedPath);
    }
    setBrowseKey(null);
  };

  type TabId =
    'general' | 'environment' | 'ai' | 'storage' | 'performance' | 'updates' | 'report' | 'about';
  const [activeTab, setActiveTab] = useState<TabId>('general');

  const tabs: Array<{ id: TabId; label: string; icon: React.ReactNode }> = [
    {
      id: 'general',
      label: t('settings.tabs.general'),
      icon: <Zap size={15} className="settings-tab-icon" />,
    },
    {
      id: 'environment',
      label: t('settings.tabs.environment'),
      icon: <Settings2 size={15} className="settings-tab-icon" />,
    },
    {
      id: 'ai',
      label: t('settings.tabs.ai'),
      icon: <Key size={15} className="settings-tab-icon" />,
    },
    {
      id: 'storage',
      label: t('settings.tabs.storage'),
      icon: <Database size={15} className="settings-tab-icon" />,
    },
    {
      id: 'performance',
      label: 'Performance',
      icon: <Gauge size={15} className="settings-tab-icon" />,
    },
    {
      id: 'updates',
      label: t('settings.tabs.updates', 'Updates'),
      icon: <RefreshCw size={15} className="settings-tab-icon" />,
    },
    {
      id: 'report',
      label: t('settings.tabs.report', 'Report an issue'),
      icon: <Bug size={15} className="settings-tab-icon" />,
    },
    {
      id: 'about',
      label: t('settings.tabs.about', 'About'),
      icon: <Info size={15} className="settings-tab-icon" />,
    },
  ];

  return (
    <div className="settings-panel">
      <div className="settings-header">
        <h1 className="settings-title">
          {t('settings.title')}
          {appVersion && (
            <span className="ml-3 align-middle text-xs font-normal text-zinc-500 dark:text-zinc-400">
              v{appVersion}
            </span>
          )}
        </h1>
        <p className="settings-subtitle">{t('settings.subtitle')}</p>
      </div>

      {/* ── Tab Navigation ── */}
      <div className="settings-tabs">
        {tabs.map((tab) => (
          <button
            key={tab.id}
            className={`settings-tab${activeTab === tab.id ? ' settings-tab--active' : ''}`}
            onClick={() => setActiveTab(tab.id)}
          >
            {tab.icon}
            {tab.label}
            {tab.id === 'updates' && updateStatus === 'update-available' && (
              <span
                className="settings-update-dot"
                aria-label={t('settings.updates.available', { version: '' })}
              />
            )}
          </button>
        ))}
      </div>

      {/* ═══════════════ ENVIRONMENT TAB ═══════════════ */}
      {activeTab === 'environment' && (
        <EnvironmentSection
          form={envForm}
          onBrowse={handleBrowse}
          openSections={openSections}
          onToggleSection={toggleSection}
          engineWorkers={engineWorkers}
        />
      )}

      {/* File Browser Modal for path settings */}
      <FileBrowserModal
        open={browseKey !== null}
        onClose={() => setBrowseKey(null)}
        onSelect={handleBrowseSelect}
        mode="folder"
        startPath={browseKey ? envValues[browseKey] || '' : ''}
        title={
          browseKey
            ? t('settings.env.selectFolderFor', { key: browseKey })
            : t('settings.env.selectFolder')
        }
      />

      {/* ═══════════════ AI SERVICES TAB ═══════════════ */}
      {activeTab === 'ai' && <AiServicesSection form={envForm} />}

      {/* ═══════════════ PERFORMANCE TAB ═══════════════ */}
      {activeTab === 'performance' && <PerformanceSection settings={settings} update={update} />}

      {/* ═══════════════ GENERAL TAB ═══════════════ */}
      {activeTab === 'general' && (
        <GeneralSection
          settings={settings}
          update={update}
          coverSet={coverSet}
          onCoverSetChange={setCoverSetState}
          skin={skin}
          onSkinChange={setSkin}
        />
      )}
      {activeTab === 'report' && <ReportIssuePanel />}
      {activeTab === 'updates' && <UpdatesPanel />}
      {activeTab === 'about' && (
        <section className="settings-section">
          <div className="settings-section-header">
            <Info size={16} className="settings-section-icon" />
            <h2 className="settings-section-title">{t('settings.tabs.about', 'About')} HOT-Step</h2>
          </div>
          <div className="setting-row">
            <div>
              <p className="setting-label">ACE Music Flash</p>
              <a
                className="text-sm underline"
                href="https://acemusic.ai"
                target="_blank"
                rel="noreferrer"
              >
                ACE Music
              </a>
            </div>
          </div>
        </section>
      )}

      {/* ═══════════════ STORAGE & DATA TAB ═══════════════ */}
      {activeTab === 'storage' && (
        <>
          <DataFolderPanel />
          <WorkspaceArchivePanel />
          <SettingsBackupPanel settings={settings} onSettingsChange={onSettingsChange} />
          <StemStorage />

          <DangerZone onNukeComplete={onNukeComplete} />
        </>
      )}
    </div>
  );
};
