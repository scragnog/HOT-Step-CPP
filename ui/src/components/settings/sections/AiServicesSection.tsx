// AiServicesSection.tsx — the AI services tab of the settings panel.
//
// The panel grew to 1,052 lines across seven tabs. Each tab is now its own
// section: the keys, the LLM config and the endpoints render here,
// and the env form state still arrives from the panel because the same form
// owns the save bar on the environment tab.

import { useTranslation } from 'react-i18next';
import { ChevronRight, Key, Loader2, Save, Settings2 } from 'lucide-react';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { EnvPasswordRow, EnvTextRow, Toggle } from '../SettingsPrimitives';
import type { EnvSettingsForm } from '../useEnvSettingsForm';

interface AiServicesSectionProps {
  form: EnvSettingsForm;
}

export const AiServicesSection: React.FC<AiServicesSectionProps> = ({ form }) => {
  const { t } = useTranslation();
  const {
    values: envValues,
    status: envStatus,
    dirty: envDirty,
    saving: envSaving,
    restarting,
    pendingRestartKeys,
    change: onEnvChange,
    save: onSave,
    restartNow: handleRestartNow,
  } = form;

  return (
            <>
              {/* API Keys Section */}
              <div className="settings-section">
                <div className="settings-section-header">
                  <Key size={16} className="settings-section-icon" />
                  <span className="settings-section-title">{t('settings.ai.apiKeys')}</span>
                </div>
                <EnvPasswordRow
                  envKey="GENIUS_ACCESS_TOKEN"
                  label={t('settings.ai.geniusToken')}
                  description={t('settings.ai.geniusDesc')}
                  value={envValues.GENIUS_ACCESS_TOKEN || ''}
                  onChange={onEnvChange}
                />
                <EnvPasswordRow
                  envKey="GEMINI_API_KEY"
                  label={t('settings.ai.geminiKey')}
                  description={t('settings.ai.geminiDesc')}
                  value={envValues.GEMINI_API_KEY || ''}
                  onChange={onEnvChange}
                />
                <EnvPasswordRow
                  envKey="OPENAI_API_KEY"
                  label={t('settings.ai.openaiKey')}
                  description={t('settings.ai.openaiDesc')}
                  value={envValues.OPENAI_API_KEY || ''}
                  onChange={onEnvChange}
                />
                <EnvPasswordRow
                  envKey="ANTHROPIC_API_KEY"
                  label={t('settings.ai.anthropicKey')}
                  description={t('settings.ai.anthropicDesc')}
                  value={envValues.ANTHROPIC_API_KEY || ''}
                  onChange={onEnvChange}
                />
              </div>
    
              {/* LLM Configuration Section */}
              <div className="settings-section">
                <div className="settings-section-header">
                  <Settings2 size={16} className="settings-section-icon" />
                  <span className="settings-section-title">{t('settings.ai.llmConfig')}</span>
                </div>
                <div className="setting-row setting-row--compact">
                  <div className="setting-info">
                    <ParamLabel
                      label={t('settings.ai.defaultProvider')}
                      className="setting-label"
                      info={t('settings.ai.defaultProviderDesc')}
                    />
                  </div>
                  <StyledSelect
                    id="env-DEFAULT_LLM_PROVIDER"
                    accent="emerald"
                    className="min-w-[180px] max-w-[360px]"
                    value={envValues.DEFAULT_LLM_PROVIDER || 'gemini'}
                    onChange={(v) => onEnvChange('DEFAULT_LLM_PROVIDER', v)}
                    options={[
                      { value: 'gemini', label: 'Gemini' },
                      { value: 'openai', label: 'OpenAI' },
                      { value: 'anthropic', label: 'Anthropic' },
                      { value: 'ollama', label: 'Ollama' },
                      { value: 'lmstudio', label: 'LM Studio' },
                      { value: 'llamacpp', label: 'llama.cpp' },
                      { value: 'unsloth', label: 'Unsloth' },
                      {
                        value: 'openai-compat',
                        label: envValues.OPENAI_COMPAT_NAME || 'OpenAI Compatible',
                      },
                    ]}
                  />
                </div>
                <EnvTextRow
                  envKey="LLM_TIMEOUT_MS"
                  label={t('settings.ai.llmTimeout')}
                  description={t('settings.ai.llmTimeoutDesc')}
                  value={envValues.LLM_TIMEOUT_MS || ''}
                  onChange={onEnvChange}
                  type="number"
                  placeholder="300000"
                />
                <EnvTextRow
                  envKey="GEMINI_MODEL"
                  label={t('settings.ai.geminiModel')}
                  description={t('settings.ai.geminiModelDesc')}
                  value={envValues.GEMINI_MODEL || ''}
                  onChange={onEnvChange}
                  placeholder="gemini-2.5-flash"
                />
                <EnvTextRow
                  envKey="OPENAI_MODEL"
                  label={t('settings.ai.openaiModel')}
                  description={t('settings.ai.openaiModelDesc')}
                  value={envValues.OPENAI_MODEL || ''}
                  onChange={onEnvChange}
                  placeholder="gpt-4o-mini"
                />
                <EnvTextRow
                  envKey="ANTHROPIC_MODEL"
                  label={t('settings.ai.anthropicModel')}
                  description={t('settings.ai.anthropicModelDesc')}
                  value={envValues.ANTHROPIC_MODEL || ''}
                  onChange={onEnvChange}
                  placeholder="claude-haiku-4-5-20251001"
                />
                <EnvTextRow
                  envKey="OLLAMA_MODEL"
                  label={t('settings.ai.ollamaModel')}
                  description={t('settings.ai.ollamaModelDesc')}
                  value={envValues.OLLAMA_MODEL || ''}
                  onChange={onEnvChange}
                  placeholder="llama3"
                />
                <EnvTextRow
                  envKey="LMSTUDIO_MODEL"
                  label={t('settings.ai.lmstudioModel')}
                  description={t('settings.ai.lmstudioModelDesc')}
                  value={envValues.LMSTUDIO_MODEL || ''}
                  onChange={onEnvChange}
                />
                <EnvTextRow
                  envKey="UNSLOTH_MODEL"
                  label={t('settings.ai.unslothModel')}
                  description={t('settings.ai.unslothModelDesc')}
                  value={envValues.UNSLOTH_MODEL || ''}
                  onChange={onEnvChange}
                />
                <EnvTextRow
                  envKey="LLAMACPP_MODEL"
                  label={t('settings.ai.llamacppModel')}
                  description={t('settings.ai.llamacppModelDesc')}
                  value={envValues.LLAMACPP_MODEL || ''}
                  onChange={onEnvChange}
                />
                <EnvTextRow
                  envKey="OPENAI_COMPAT_MODEL"
                  label={t('settings.ai.openaiCompatModel')}
                  description={t('settings.ai.openaiCompatModelDesc')}
                  value={envValues.OPENAI_COMPAT_MODEL || ''}
                  onChange={onEnvChange}
                  placeholder="auto-discovered"
                />
              </div>
    
              {/* LLM Endpoints Section */}
              <div className="settings-section">
                <div className="settings-section-header">
                  <ChevronRight size={16} className="settings-section-icon" />
                  <span className="settings-section-title">{t('settings.ai.llmEndpoints')}</span>
                </div>
                <EnvTextRow
                  envKey="OLLAMA_BASE_URL"
                  label={t('settings.ai.ollamaUrl')}
                  description={t('settings.ai.ollamaUrlDesc')}
                  value={envValues.OLLAMA_BASE_URL || ''}
                  onChange={onEnvChange}
                  placeholder="http://localhost:11434"
                />
                <EnvTextRow
                  envKey="LMSTUDIO_BASE_URL"
                  label={t('settings.ai.lmstudioUrl')}
                  description={t('settings.ai.lmstudioUrlDesc')}
                  value={envValues.LMSTUDIO_BASE_URL || ''}
                  onChange={onEnvChange}
                  placeholder="http://localhost:1234/v1"
                />
                <EnvPasswordRow
                  envKey="LMSTUDIO_API_KEY"
                  label={t('settings.ai.lmstudioApiKey')}
                  description={t('settings.ai.lmstudioApiKeyDesc')}
                  value={envValues.LMSTUDIO_API_KEY || ''}
                  onChange={onEnvChange}
                />
                <EnvTextRow
                  envKey="UNSLOTH_BASE_URL"
                  label={t('settings.ai.unslothUrl')}
                  description={t('settings.ai.unslothUrlDesc')}
                  value={envValues.UNSLOTH_BASE_URL || ''}
                  onChange={onEnvChange}
                  placeholder="http://127.0.0.1:8888"
                />
                <EnvTextRow
                  envKey="UNSLOTH_USERNAME"
                  label={t('settings.ai.unslothUsername')}
                  description={t('settings.ai.unslothUsernameDesc')}
                  value={envValues.UNSLOTH_USERNAME || ''}
                  onChange={onEnvChange}
                />
                <EnvPasswordRow
                  envKey="UNSLOTH_PASSWORD"
                  label={t('settings.ai.unslothPassword')}
                  description={t('settings.ai.unslothPasswordDesc')}
                  value={envValues.UNSLOTH_PASSWORD || ''}
                  onChange={onEnvChange}
                />
                <div className="setting-row">
                  <div className="setting-info">
                    <ParamLabel
                      label={t('settings.ai.unslothKeyless')}
                      className="setting-label"
                      info={t('settings.ai.unslothKeylessDesc')}
                    />
                  </div>
                  <Toggle
                    id="env-UNSLOTH_KEYLESS"
                    checked={(envValues.UNSLOTH_KEYLESS || '0') === '1'}
                    onChange={(v) => onEnvChange('UNSLOTH_KEYLESS', v ? '1' : '0')}
                  />
                </div>
                <EnvTextRow
                  envKey="LLAMACPP_BASE_URL"
                  label={t('settings.ai.llamacppUrl')}
                  description={t('settings.ai.llamacppUrlDesc')}
                  value={envValues.LLAMACPP_BASE_URL || ''}
                  onChange={onEnvChange}
                  placeholder="http://127.0.0.1:8080/v1"
                />
                <EnvTextRow
                  envKey="OPENAI_COMPAT_BASE_URL"
                  label={t('settings.ai.openaiCompatUrl')}
                  description={t('settings.ai.openaiCompatUrlDesc')}
                  value={envValues.OPENAI_COMPAT_BASE_URL || ''}
                  onChange={onEnvChange}
                  placeholder="http://mac-server:8000/v1"
                />
                <EnvPasswordRow
                  envKey="OPENAI_COMPAT_API_KEY"
                  label={t('settings.ai.openaiCompatApiKey')}
                  description={t('settings.ai.openaiCompatApiKeyDesc')}
                  value={envValues.OPENAI_COMPAT_API_KEY || ''}
                  onChange={onEnvChange}
                />
                <EnvTextRow
                  envKey="OPENAI_COMPAT_NAME"
                  label={t('settings.ai.openaiCompatName')}
                  description={t('settings.ai.openaiCompatNameDesc')}
                  value={envValues.OPENAI_COMPAT_NAME || ''}
                  onChange={onEnvChange}
                  placeholder="OpenAI Compatible"
                />
              </div>
    
              {/* Save bar for AI tab */}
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
                  onClick={onSave}
                  disabled={!envDirty || envSaving}
                >
                  {envSaving ? (
                    <span style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                      <Loader2 size={14} className="animate-spin" /> {t('settings.env.saving')}
                    </span>
                  ) : (
                    <span style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                      <Save size={14} /> {t('settings.env.saveChanges')}
                    </span>
                  )}
                </button>
              </div>
            </>
  );
};
