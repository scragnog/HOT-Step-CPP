// GeneralSection.tsx — the General tab of the settings panel.
//
// The panel had grown to 1,313 lines across five tabs, so every settings change
// re-read a file that owned the environment form, the AI services form and this
// tab at once. Each tab is now its own section file: the panel keeps
// the tab row and the form state, and a section renders one tab's controls.
//
// Language, interface, skin, cover art, Disco Mode, downloads and the trigger
// adapters live here. The persisted settings arrive as props; this file keeps no
// state of its own, so a tab switch cannot leave a stale copy behind.

import { useTranslation } from 'react-i18next';
import { Disc3, Download, Gauge, Globe, Image as ImageIcon, Tag } from 'lucide-react';
import { FALLBACK_LANGUAGE, SUPPORTED_LANGUAGES } from '../../../i18n';
import { DEFAULT_SETTINGS, type AppSettings } from '../../../app/appSettings';
import { resolveShell, switchShell, type Shell } from '../../../app/shell';
import { SHELLS } from '../../../app/shellRegistry';
import { SKIN_KEY, themesFor } from '../../../themes/registry';
import { writeString } from '@/utils/storage/storageJson';
import { MidiSoundFontSettings } from '../MidiSoundFontSettings';
import { AdapterReferencesAction } from '../AdapterReferencesAction';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { SettingRow, SelectRow } from '../SettingsPrimitives';
import { MetadataMeasurementSettings } from '../../library/MeasureMetadataDialog';
import { COVER_SETS, FALLBACK_SET, setCoverSet, type CoverSet } from '@/utils/storage/defaultCover';

interface GeneralSectionProps {
  settings: AppSettings;
  update: <K extends keyof AppSettings>(key: K, value: AppSettings[K]) => void;
  coverSet: CoverSet;
  onCoverSetChange: (set: CoverSet) => void;
  skin: string;
  onSkinChange: (skin: string) => void;
}

export const GeneralSection: React.FC<GeneralSectionProps> = ({
  settings,
  update,
  coverSet,
  onCoverSetChange,
  skin,
  onSkinChange,
}) => {
  const { t, i18n } = useTranslation();
  const classicSkins = themesFor('classic');

  return (
    <>
      <div className="settings-section">
        <div className="settings-section-header">
          <Gauge size={16} className="settings-section-icon" />
          <span className="settings-section-title">
            {t('metadata.measure', 'Measure BPM and key')}
          </span>
        </div>
        <MetadataMeasurementSettings />
      </div>

      {/* Language Section */}
      <div className="settings-section">
        <div className="settings-section-header">
          <Globe size={16} className="settings-section-icon" />
          <span className="settings-section-title">{t('settings.general.language')}</span>
        </div>

        <SelectRow
          id="setting-language"
          label={t('settings.general.displayLanguage')}
          description={t('settings.general.displayLanguageDesc')}
          value={i18n.language?.split('-')[0] || FALLBACK_LANGUAGE}
          options={SUPPORTED_LANGUAGES.map((l) => ({
            value: l.code,
            label: `${l.flag} ${l.name}`,
          }))}
          onChange={(v) => i18n.changeLanguage(v)}
          defaultValue={FALLBACK_LANGUAGE}
        />

        <SelectRow
          id="setting-interface"
          label="Interface"
          description="Which layout the app starts with. Switching reloads the page. Studio is an unfinished preview."
          value={resolveShell()}
          options={[
            { value: 'classic', label: 'Classic' },
            ...SHELLS.map((s) => ({
              value: s.id,
              label: s.id === 'studio' ? 'Studio (preview)' : s.name,
            })),
          ]}
          onChange={(v) => switchShell(v as Shell)}
          defaultValue="classic"
        />

        {classicSkins.length > 0 && (
          <SelectRow
            id="setting-skin"
            label={t('settings.general.skin', 'Skin')}
            description={t(
              'settings.general.skinDesc',
              'A look for the classic layout. It applies at once and is remembered.',
            )}
            value={skin}
            options={[
              { value: '', label: t('settings.general.skinDefault', 'Default') },
              ...classicSkins.map((s) => ({ value: s.id, label: s.name })),
            ]}
            onChange={(v) => {
              const html = document.documentElement;
              if (v) html.setAttribute('data-skin', v);
              else html.removeAttribute('data-skin');
              // 'none' is the explicit "no skin" choice: classic then opens in
              // Skeuo unless a skin was picked.
              writeString(SKIN_KEY, v || 'none');
              onSkinChange(v);
            }}
            defaultValue=""
          />
        )}
      </div>

      {/* Generic cover art */}
      <div className="settings-section">
        <div className="settings-section-header">
          <ImageIcon size={16} className="settings-section-icon" />
          <span className="settings-section-title">Cover art</span>
        </div>

        <SelectRow
          id="setting-cover-set"
          label="Generic artwork"
          description="Which set of stand-in covers a track shows until it has one of its own. Each track keeps the same image within a set."
          value={coverSet}
          options={COVER_SETS.map((s) => ({ value: s.id, label: s.label }))}
          onChange={(v) => {
            onCoverSetChange(v as CoverSet);
            setCoverSet(v as CoverSet);
          }}
          defaultValue={FALLBACK_SET}
        />

        <div className="flex flex-wrap gap-1.5 mt-3">
          {[0, 7, 13, 21, 34, 42].map((n) => (
            <img
              key={n}
              src={`/covers/${coverSet}/${String(n).padStart(2, '0')}.webp`}
              alt=""
              loading="lazy"
              className="w-12 h-12 rounded-md object-cover border border-zinc-200 dark:border-white/10"
            />
          ))}
        </div>
      </div>

      {/* Disco Mode */}
      <div className="settings-section">
        <div className="settings-section-header">
          <Disc3 size={16} className="settings-section-icon" />
          <span className="settings-section-title">Disco Mode</span>
        </div>
        <SettingRow
          id="setting-disco-kick-extract"
          label="Extract drum stems for visualisations"
          description="After generation, extract kick, snare, and hi-hat stems for beat-reactive visual effects (rainbow borders, snare flash, hi-hat particles). Takes ~60-90s extra per song."
          checked={settings.discoKickExtract}
          onChange={(v) => update('discoKickExtract', v)}
          defaultValue={DEFAULT_SETTINGS.discoKickExtract}
        />
      </div>

      <MidiSoundFontSettings />

      {/* Downloads Section */}
      <div className="settings-section">
        <div className="settings-section-header">
          <Download size={16} className="settings-section-icon" />
          <span className="settings-section-title">{t('settings.general.downloads')}</span>
        </div>

        <SelectRow
          id="setting-dl-format"
          label={t('settings.general.defaultFormat')}
          description={t('settings.general.defaultFormatDesc')}
          value={settings.downloadFormat}
          options={[
            { value: 'wav', label: 'WAV (lossless)' },
            { value: 'flac', label: 'FLAC (lossless)' },
            { value: 'opus', label: 'Opus (lossy)' },
            { value: 'mp3', label: 'MP3 (lossy)' },
          ]}
          onChange={(v) => update('downloadFormat', v as AppSettings['downloadFormat'])}
          defaultValue={DEFAULT_SETTINGS.downloadFormat}
        />

        <SelectRow
          id="setting-dl-mp3-bitrate"
          label={t('settings.general.mp3Bitrate')}
          description={t('settings.general.mp3BitrateDesc')}
          value={settings.downloadMp3Bitrate}
          options={[
            { value: 128, label: '128 kbps' },
            { value: 192, label: '192 kbps' },
            { value: 256, label: '256 kbps' },
            { value: 320, label: '320 kbps' },
          ]}
          onChange={(v) => update('downloadMp3Bitrate', parseInt(v))}
          defaultValue={DEFAULT_SETTINGS.downloadMp3Bitrate}
        />

        <SelectRow
          id="setting-dl-opus-bitrate"
          label={t('settings.general.opusBitrate')}
          description={t('settings.general.opusBitrateDesc')}
          value={settings.downloadOpusBitrate}
          options={[
            { value: 96, label: '96 kbps' },
            { value: 128, label: '128 kbps' },
            { value: 192, label: '192 kbps' },
            { value: 256, label: '256 kbps' },
          ]}
          onChange={(v) => update('downloadOpusBitrate', parseInt(v))}
          defaultValue={DEFAULT_SETTINGS.downloadOpusBitrate}
        />

        <SelectRow
          id="setting-dl-version"
          label={t('settings.general.downloadVersion')}
          description={t('settings.general.downloadVersionDesc')}
          value={settings.downloadVersion}
          options={[
            { value: 'mastered', label: t('settings.general.versionMastered') },
            { value: 'original', label: t('settings.general.versionOriginal') },
            { value: 'both', label: t('settings.general.versionBoth') },
          ]}
          onChange={(v) => update('downloadVersion', v as AppSettings['downloadVersion'])}
          defaultValue={DEFAULT_SETTINGS.downloadVersion}
        />

        <SettingRow
          id="setting-dl-latent"
          label={t('settings.general.includeLatent')}
          description={t('settings.general.includeLatentDesc')}
          checked={settings.downloadIncludeLatent}
          onChange={(v) => update('downloadIncludeLatent', v)}
          defaultValue={DEFAULT_SETTINGS.downloadIncludeLatent}
        />

        <SettingRow
          id="setting-dl-enhanced-lrc"
          label={t('settings.general.enhancedLrc')}
          description={t('settings.general.enhancedLrcDesc')}
          checked={settings.downloadEnhancedLrc}
          onChange={(v) => update('downloadEnhancedLrc', v)}
          defaultValue={DEFAULT_SETTINGS.downloadEnhancedLrc}
        />
      </div>

      {/* Adapters Section (still in General tab) */}
      <div className="settings-section">
        <div className="settings-section-header">
          <Tag size={16} className="settings-section-icon" />
          <span className="settings-section-title">{t('settings.general.adapters')}</span>
        </div>

        <AdapterReferencesAction />

        <SettingRow
          id="setting-trigger-filename"
          label={t('settings.general.triggerFilename')}
          description={t('settings.general.triggerFilenameDesc')}
          checked={settings.triggerUseFilename}
          onChange={(v) => update('triggerUseFilename', v)}
          defaultValue={DEFAULT_SETTINGS.triggerUseFilename}
        />

        {settings.triggerUseFilename && (
          <div className="setting-row">
            <div className="setting-info">
              <ParamLabel
                label={t('settings.general.triggerPlacement')}
                className="setting-label"
                onReset={
                  settings.triggerPlacement !== DEFAULT_SETTINGS.triggerPlacement
                    ? () => update('triggerPlacement', DEFAULT_SETTINGS.triggerPlacement)
                    : undefined
                }
              />
              <div className="setting-description">
                {settings.triggerPlacement === 'prepend' && t('settings.general.triggerPrepend')}
                {settings.triggerPlacement === 'append' && t('settings.general.triggerAppend')}
                {settings.triggerPlacement === 'replace' && t('settings.general.triggerReplace')}
              </div>
            </div>
            <div className="placement-button-group">
              {(['prepend', 'append', 'replace'] as const).map((p) => (
                <button
                  key={p}
                  className={`placement-button ${settings.triggerPlacement === p ? 'placement-button--active' : ''}`}
                  onClick={() => update('triggerPlacement', p)}
                >
                  {p.charAt(0).toUpperCase() + p.slice(1)}
                </button>
              ))}
            </div>
          </div>
        )}
      </div>
    </>
  );
};
