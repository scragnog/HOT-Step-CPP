// EnvironmentSection.tsx — the Environment tab of the settings panel.
//
// The panel grew to 1,052 lines across seven tabs, so every settings change
// re-read the env form, the AI keys and the performance rows at once. Each tab
// is now its own section: the panel owns the form state and this file
// renders one tab. The GPU picker and the save bar derive from the form object
// the panel passes; no copy of the values lives here.

import { useTranslation } from 'react-i18next';
import { Loader2, Save, Settings2 } from 'lucide-react';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { settingsApi } from '@/services/api';
import type { EnvSettingsForm } from '../useEnvSettingsForm';
import { EnvPasswordRow, EnvPathRow, EnvSubsection, EnvTextRow, Toggle } from '../SettingsPrimitives';
import { EnvironmentGpuRows } from './EnvironmentGpuRows';

type EngineWorkers = Awaited<ReturnType<typeof settingsApi.getEngineWorkers>>;

interface EnvironmentSectionProps {
  form: EnvSettingsForm;
  onBrowse: (key: string) => void;
  openSections: Record<string, boolean>;
  onToggleSection: (key: string) => void;
  engineWorkers: EngineWorkers | null;
}

export const EnvironmentSection: React.FC<EnvironmentSectionProps> = ({
  form,
  onBrowse,
  openSections,
  onToggleSection,
  engineWorkers,
}) => {
  const { t } = useTranslation();
  const {
    values: envValues,
    loading: envLoading,
    status: envStatus,
    dirty: envDirty,
    saving: envSaving,
    restarting,
    pendingRestartKeys,
    change: handleEnvChange,
    save: handleEnvSave,
    restartNow: handleRestartNow,
  } = form;


  return (
            <div className="settings-section">
              <div className="settings-section-header">
                <Settings2 size={16} className="settings-section-icon" />
                <span className="settings-section-title">{t('settings.tabs.environment')}</span>
              </div>
    
              {envLoading ? (
                <div className="setting-row" style={{ justifyContent: 'center' }}>
                  <Loader2
                    size={16}
                    className="animate-spin"
                    style={{ color: 'rgba(255,255,255,0.4)' }}
                  />
                  <span
                    style={{ marginLeft: '8px', color: 'rgba(255,255,255,0.4)', fontSize: '0.8125rem' }}
                  >
                    {t('settings.env.loading')}
                  </span>
                </div>
              ) : (
                <>
                  {/* Engine */}
                  <EnvSubsection
                    title={t('settings.env.engine')}
                    isOpen={openSections.engine}
                    onToggle={() => onToggleSection('engine')}
                  >
                    <EnvPathRow
                      envKey="ACESTEPCPP_MODELS"
                      label={t('settings.env.modelsDir')}
                      description={t('settings.env.modelsDesc')}
                      value={envValues.ACESTEPCPP_MODELS || ''}
                      onChange={handleEnvChange}
                      onBrowse={onBrowse}
                    />
                    <EnvPathRow
                      envKey="ACESTEPCPP_ADAPTERS"
                      label={t('settings.env.adaptersDir')}
                      description={t('settings.env.adaptersDesc')}
                      value={envValues.ACESTEPCPP_ADAPTERS || ''}
                      onChange={handleEnvChange}
                      onBrowse={onBrowse}
                    />
                    <EnvTextRow
                      envKey="ACESTEPCPP_PORT"
                      label={t('settings.env.enginePort')}
                      description={t('settings.env.enginePortDesc')}
                      value={envValues.ACESTEPCPP_PORT || ''}
                      onChange={handleEnvChange}
                      type="number"
                      placeholder="8085"
                    />
                    <EnvTextRow
                      envKey="ACESTEPCPP_HOST"
                      label={t('settings.env.engineHost')}
                      description={t('settings.env.engineHostDesc')}
                      value={envValues.ACESTEPCPP_HOST || ''}
                      onChange={handleEnvChange}
                      placeholder="127.0.0.1"
                    />
                    <EnvTextRow
                      envKey="ACESTEPCPP_VAE_CHUNK"
                      label={t('settings.env.vaeChunk')}
                      description={t('settings.env.vaeChunkDesc')}
                      value={envValues.ACESTEPCPP_VAE_CHUNK || ''}
                      onChange={handleEnvChange}
                      type="number"
                      placeholder="1024"
                    />
                    <EnvTextRow
                      envKey="ACESTEPCPP_VAE_OVERLAP"
                      label={t('settings.env.vaeOverlap')}
                      description={t('settings.env.vaeOverlapDesc')}
                      value={envValues.ACESTEPCPP_VAE_OVERLAP || ''}
                      onChange={handleEnvChange}
                      type="number"
                      placeholder="64"
                    />
    
                    <EnvironmentGpuRows form={form} engineWorkers={engineWorkers} />
    
                    {/* Keep models in VRAM — passes --keep-loaded to the engine.
                      Restart-required (spawn-time flag). Default off (VRAM cost). */}
                    <div className="setting-row">
                      <div className="setting-info">
                        <ParamLabel
                          label="Keep Models in VRAM"
                          className="setting-label"
                          meta="default off · holds the loaded models in VRAM"
                          info="Keeps the loaded models (the DiT, adapters and VAE, and the YuE2 composer and its adapters, also on Mac Metal) resident between generations instead of loading them fresh each time. A repeat job with the same models and adapter settings then loads nothing; changing an adapter strength, clearing an adapter or switching quantisation reloads what changed, and an explicit unload clears everything. The cost is the VRAM those models hold, which depends on the model and quantisation you use. Off: frees that VRAM between renders, better on VRAM-tight GPUs. Requires a restart to take effect."
                        />
                      </div>
                      <Toggle
                        id="env-ACESTEPCPP_KEEP_LOADED"
                        checked={(envValues.ACESTEPCPP_KEEP_LOADED || '0') === '1'}
                        onChange={(v) => handleEnvChange('ACESTEPCPP_KEEP_LOADED', v ? '1' : '0')}
                      />
                    </div>
                  </EnvSubsection>
    
                  {/* Server */}
                  <EnvSubsection
                    title={t('settings.env.server')}
                    isOpen={openSections.server}
                    onToggle={() => onToggleSection('server')}
                  >
                    <EnvTextRow
                      envKey="SERVER_PORT"
                      label={t('settings.env.serverPort')}
                      description={t('settings.env.serverPortDesc')}
                      value={envValues.SERVER_PORT || ''}
                      onChange={handleEnvChange}
                      type="number"
                      placeholder="3001"
                    />
                    <EnvPathRow
                      envKey="DATA_DIR"
                      label={t('settings.env.dataDir')}
                      description={t('settings.env.dataDirDesc')}
                      value={envValues.DATA_DIR || ''}
                      onChange={handleEnvChange}
                      onBrowse={onBrowse}
                      placeholder="./data"
                    />
                    <EnvTextRow
                      fullWidth
                      envKey="TRAINING_WORKERS"
                      label={t('settings.env.trainingWorkers', 'Training workers')}
                      description={t(
                        'settings.env.trainingWorkersDesc',
                        'Other PCs running HOT-Step that this PC can train on, as Name=http://address:3001, comma-separated. They appear under "Train on" in the Training Studio.',
                      )}
                      value={envValues.TRAINING_WORKERS || ''}
                      onChange={handleEnvChange}
                      placeholder="LivingRoom=http://192.168.1.50:3001"
                    />
                    <EnvPasswordRow
                      envKey="TRAINING_WORKER_TOKEN"
                      label={t('settings.env.trainingWorkerToken', 'Training worker token')}
                      description={t(
                        'settings.env.trainingWorkerTokenDesc',
                        'Sent to the training workers above. Must match the Worker token set on each worker.',
                      )}
                      value={envValues.TRAINING_WORKER_TOKEN || ''}
                      onChange={handleEnvChange}
                    />
                    <EnvPasswordRow
                      envKey="WORKER_TOKEN"
                      label={t('settings.env.workerToken', 'Worker token (this PC as a worker)')}
                      description={t(
                        'settings.env.workerTokenDesc',
                        'Set only on a PC that trains for another. When set, API calls from other machines must carry this token.',
                      )}
                      value={envValues.WORKER_TOKEN || ''}
                      onChange={handleEnvChange}
                    />
                  </EnvSubsection>
    
                  {/* Dataset labeling throughput */}
                  <EnvSubsection
                    title={t('settings.env.labeling')}
                    isOpen={openSections.labeling}
                    onToggle={() => onToggleSection('labeling')}
                  >
                    <EnvTextRow
                      envKey="LABEL_ESSENTIA_CONCURRENCY"
                      label={t('settings.env.labelEssentiaConcurrency')}
                      description={t('settings.env.labelEssentiaConcurrencyDesc')}
                      value={envValues.LABEL_ESSENTIA_CONCURRENCY || ''}
                      onChange={handleEnvChange}
                      type="number"
                      placeholder="2"
                    />
                    <EnvTextRow
                      envKey="LABEL_GENIUS_CONCURRENCY"
                      label={t('settings.env.labelGeniusConcurrency')}
                      description={t('settings.env.labelGeniusConcurrencyDesc')}
                      value={envValues.LABEL_GENIUS_CONCURRENCY || ''}
                      onChange={handleEnvChange}
                      type="number"
                      placeholder="1"
                    />
                    <EnvTextRow
                      envKey="LABEL_GENIUS_MIN_INTERVAL_MS"
                      label={t('settings.env.labelGeniusInterval')}
                      description={t('settings.env.labelGeniusIntervalDesc')}
                      value={envValues.LABEL_GENIUS_MIN_INTERVAL_MS || ''}
                      onChange={handleEnvChange}
                      type="number"
                      placeholder="400"
                    />
                    <EnvTextRow
                      envKey="LABEL_CAPTION_CONCURRENCY"
                      label={t('settings.env.labelCaptionConcurrency')}
                      description={t('settings.env.labelCaptionConcurrencyDesc')}
                      value={envValues.LABEL_CAPTION_CONCURRENCY || ''}
                      onChange={handleEnvChange}
                      type="number"
                      placeholder="1"
                    />
                    <EnvTextRow
                      envKey="LABEL_CAPTION_MIN_INTERVAL_MS"
                      label={t('settings.env.labelCaptionInterval')}
                      description={t('settings.env.labelCaptionIntervalDesc')}
                      value={envValues.LABEL_CAPTION_MIN_INTERVAL_MS || ''}
                      onChange={handleEnvChange}
                      type="number"
                      placeholder="250"
                    />
                  </EnvSubsection>
    
                  {/* Paths */}
                  <EnvSubsection
                    title={t('settings.env.paths')}
                    isOpen={openSections.paths}
                    onToggle={() => onToggleSection('paths')}
                  >
                    <EnvPathRow
                      envKey="LYRICS_EXPORT_DIR"
                      label={t('settings.env.lyricsExportDir')}
                      description={t('settings.env.lyricsExportDirDesc')}
                      value={envValues.LYRICS_EXPORT_DIR || ''}
                      onChange={handleEnvChange}
                      onBrowse={onBrowse}
                    />
                    <EnvPathRow
                      envKey="DOWNLOAD_DIR"
                      label={t('settings.env.downloadDir')}
                      description={t('settings.env.downloadDirDesc')}
                      value={envValues.DOWNLOAD_DIR || ''}
                      onChange={handleEnvChange}
                      onBrowse={onBrowse}
                    />
                    <EnvPathRow
                      envKey="MUSCRIPTOR_MODELS_DIR"
                      label={t('settings.env.muscriptorModelsDir')}
                      description={t('settings.env.muscriptorModelsDirDesc')}
                      value={envValues.MUSCRIPTOR_MODELS_DIR || ''}
                      onChange={handleEnvChange}
                      onBrowse={onBrowse}
                    />
                  </EnvSubsection>
    
                  {/* Save bar */}
                  <div className="env-save-bar">
                    {envStatus && (
                      <span className={`env-save-status env-save-status--${envStatus.type}`}>
                        {envStatus.text}
                      </span>
                    )}
                    {pendingRestartKeys.length > 0 && (
                      <button
                        className="env-save-btn"
                        onClick={handleRestartNow}
                        disabled={restarting}
                        data-tooltip="Restart so the saved values take effect"
                      >
                        {restarting ? 'Restarting…' : 'Restart now'}
                      </button>
                    )}
                    <button
                      className="env-save-btn"
                      onClick={handleEnvSave}
                      disabled={!envDirty || envSaving}
                    >
                      {envSaving ? (
                        <span style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                          <Loader2 size={14} className="animate-spin" /> {t('settings.env.saving')}
                        </span>
                      ) : (
                        <span style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                          <Save size={14} /> {t('settings.env.saveEnvironment')}
                        </span>
                      )}
                    </button>
                  </div>
                </>
              )}
            </div>
  );
};
