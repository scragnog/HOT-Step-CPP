// PerformanceSection.tsx — the Performance tab of the settings panel.
//
// The panel grew to 1,052 lines across seven tabs. Each tab is now its own
// section: the pipeline rows render here, and the persisted settings
// still arrive as props from the panel, which owns the settings object.

import { useTranslation } from 'react-i18next';
import { Gauge, Zap } from 'lucide-react';
import { DEFAULT_SETTINGS, type AppSettings } from '../../../app/appSettings';
import { SelectRow, SettingRow } from '../SettingsPrimitives';

interface PerformanceSectionProps {
  settings: AppSettings;
  update: <K extends keyof AppSettings>(key: K, value: AppSettings[K]) => void;
}

export const PerformanceSection: React.FC<PerformanceSectionProps> = ({ settings, update }) => {
  const { t } = useTranslation();

  return (
            <>
              {/* Pipeline Parallelism Section */}
              <div className="settings-section">
                <div className="settings-section-header">
                  <Gauge size={16} className="settings-section-icon" />
                  <span className="settings-section-title">Pipeline Parallelism</span>
                </div>
    
                <div className="setting-row setting-row--wide">
                  <div className="setting-info">
                    <div className="setting-description" style={{ marginTop: 0 }}>
                      Run independent pipeline stages concurrently instead of sequentially. Enable these
                      to reduce total generation time. Disable if you experience out-of-memory errors or
                      instability.
                    </div>
                  </div>
                </div>
    
                <SettingRow
                  id="setting-parallel-whisper"
                  label="Parallel Whisper Transcription"
                  description="Run lyrics transcription concurrently with post-processing. Whisper is CPU-only — no VRAM impact."
                  checked={settings.parallelWhisper}
                  onChange={(v) => update('parallelWhisper', v)}
                  defaultValue={DEFAULT_SETTINGS.parallelWhisper}
                  badges={[{ text: '~6s saved', type: 'speed' as const }]}
                />
    
                <SettingRow
                  id="setting-parallel-qe"
                  label="Parallel Quality Evaluation"
                  description="Run audio quality analysis concurrently with other stages. CPU-only — no VRAM impact."
                  checked={settings.parallelQualityEval}
                  onChange={(v) => update('parallelQualityEval', v)}
                  defaultValue={DEFAULT_SETTINGS.parallelQualityEval}
                  badges={[{ text: '~2s saved', type: 'speed' as const }]}
                />
    
                <SettingRow
                  id="setting-parallel-cover-art"
                  label="Parallel Cover Art"
                  description="Start cover art generation during post-processing instead of waiting until after. Uses GPU (Flux) — may need VRAM headroom."
                  checked={settings.parallelCoverArt}
                  onChange={(v) => update('parallelCoverArt', v)}
                  defaultValue={DEFAULT_SETTINGS.parallelCoverArt}
                  badges={[
                    { text: '~5s saved', type: 'speed' as const },
                    { text: 'GPU', type: 'vram' as const },
                  ]}
                />
              </div>
    
              {/* Existing Performance Settings */}
              <div className="settings-section">
                <div className="settings-section-header">
                  <Zap size={16} className="settings-section-icon" />
                  <span className="settings-section-title">Engine</span>
                </div>
    
                <SettingRow
                  id="setting-co-resident-perf"
                  label={t('settings.general.coResident')}
                  description={t('settings.general.coResidentDesc')}
                  checked={settings.coResident}
                  onChange={(v) => update('coResident', v)}
                  defaultValue={DEFAULT_SETTINGS.coResident}
                  badges={[
                    { text: '−13s', type: 'speed' as const },
                    { text: '+8GB VRAM', type: 'vram' as const },
                  ]}
                />
    
                <SettingRow
                  id="setting-cache-lm-perf"
                  label={t('settings.general.cacheLm')}
                  description={t('settings.general.cacheLmDesc')}
                  checked={settings.cacheLmCodes}
                  onChange={(v) => update('cacheLmCodes', v)}
                  defaultValue={DEFAULT_SETTINGS.cacheLmCodes}
                  badges={[{ text: '−12s', type: 'speed' as const }]}
                />
    
                <SelectRow
                  id="setting-gen-timeout"
                  label="Generation Timeout"
                  description="Maximum time to wait for a single generation before it's considered timed out. Increase if you use high step counts or have slower hardware. This is per track, not per batch — the clock starts when the engine picks a track up, so a 9-track batch gets this budget nine times over."
                  value={settings.generationTimeoutMinutes}
                  options={[
                    { value: 10, label: '10 minutes' },
                    { value: 15, label: '15 minutes' },
                    { value: 20, label: '20 minutes' },
                    { value: 30, label: '30 minutes (default)' },
                    { value: 45, label: '45 minutes' },
                    { value: 60, label: '60 minutes' },
                    { value: 90, label: '90 minutes' },
                    { value: 120, label: '120 minutes' },
                    { value: 180, label: '3 hours' },
                    { value: 240, label: '4 hours' },
                    { value: 360, label: '6 hours' },
                  ]}
                  onChange={(v) => update('generationTimeoutMinutes', parseInt(v))}
                  defaultValue={DEFAULT_SETTINGS.generationTimeoutMinutes}
                />
              </div>
            </>
  );
};
