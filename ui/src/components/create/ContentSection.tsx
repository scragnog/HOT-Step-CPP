// ContentSection.tsx — Caption + Lyrics input area with optional metadata fields
// Ported to Tailwind styling matching hot-step-9000.

import React from 'react';
import { Music, ChevronDown, ChevronRight, Plug, Drum } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { hasWildcards, expandInPlace, randomWildcardSeed } from '@/utils/wildcardUtils';
import { Toggle } from '@/components/shared/controls/Toggle';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { Fold } from '@/components/shared/controls/Fold';
import { usePersistedState } from '@/hooks/usePersistedState';
import { StylePresetSelect } from './StylePresetSelect';
import { StyleGenreSelect } from './StyleGenreSelect';
import { useBackendStore } from '../../stores/backendStore';
import { useCapabilities } from '../../hooks/useCapabilities';

// Prose captions past roughly this length make HeartMuLa sing gibberish (HOTSTEP-766); tag lists stay well under.
const HEARTMULA_TAG_WORD_LIMIT = 60;

interface ContentSectionProps {
  caption: string;
  onCaptionChange: (v: string) => void;
  lyrics: string;
  onLyricsChange: (v: string) => void;
  instrumental: boolean;
  onInstrumentalChange: (v: boolean) => void;
  // Optional metadata fields (auto-populated from Lyric Studio Send to Create)
  title: string;
  onTitleChange: (v: string) => void;
  artist: string;
  onArtistChange: (v: string) => void;
  subject: string;
  onSubjectChange: (v: string) => void;
  negativePrompt: string;
  onNegativePromptChange: (v: string) => void;
  // Compose-time caption helpers (MDMAchine)
  loraTrigger: string;
  onLoraTriggerChange: (v: string) => void;
  beatIntro: boolean;
  onBeatIntroChange: (v: boolean) => void;
  introBars: number;
  onIntroBarsChange: (v: number) => void;
  autoExpand: boolean;
  onAutoExpandChange: (v: boolean) => void;
  /** Seed for manual wildcard expansion; undefined = random per click */
  wildcardSeed?: number;
  /** Caption is resolved elsewhere and must not be typed over — currently the
   *  MM3 "caption source" control, which renders under a dataset track's own
   *  Structured Caption. Visibly dimmed, not merely inert. */
  captionReadOnly?: boolean;
  /** YuE2 layout: no auto-expand, trigger or Beat I/O controls (YuE2 adapters
   *  carry their trigger; the Adapters dropdown takes one for those that do
   *  not), and the negative prompt folded away. */
  yue2Mode?: boolean;
  /** Rendered directly under the Style Description (YuE2: Dataset Caption Options). */
  afterStyle?: React.ReactNode;
}

export const ContentSection: React.FC<ContentSectionProps> = ({
  caption,
  onCaptionChange,
  lyrics,
  onLyricsChange,
  instrumental,
  onInstrumentalChange,
  title,
  onTitleChange,
  artist,
  onArtistChange,
  subject,
  onSubjectChange,
  negativePrompt,
  onNegativePromptChange,
  loraTrigger,
  onLoraTriggerChange,
  beatIntro,
  onBeatIntroChange,
  introBars,
  onIntroBarsChange,
  autoExpand,
  onAutoExpandChange,
  wildcardSeed,
  captionReadOnly = false,
  yue2Mode = false,
  afterStyle,
}) => {
  const { t } = useTranslation();
  const tagsMode = useBackendStore((s) => s.activeBackendId === 'heartmula');
  const tagWordCount = caption.trim() ? caption.trim().split(/\s+/).length : 0;
  const { capabilities } = useCapabilities();
  const hasMetadata = !!(title || artist || subject);
  const [showMetadata, setShowMetadata] = usePersistedState('hs-create-fold-songInfo', hasMetadata);
  const styleRef = React.useRef<HTMLTextAreaElement>(null);
  const lyricsRef = React.useRef<HTMLTextAreaElement>(null);

  // Expand {a|b|c} wildcards in place, preserving the caret position
  const expandField = (
    ref: React.RefObject<HTMLTextAreaElement | null>,
    onChange: (v: string) => void,
  ) => {
    if (!ref.current) return;
    const seed = wildcardSeed ?? randomWildcardSeed();
    const { value, selectionStart, selectionEnd } = expandInPlace(ref.current, seed, 0);
    onChange(value);
    requestAnimationFrame(() => {
      ref.current?.setSelectionRange(selectionStart, selectionEnd);
      ref.current?.focus();
    });
  };

  const autoExpandBtn = (
    <button
      onClick={() => onAutoExpandChange(!autoExpand)}
      data-tooltip={autoExpand ? t('contentSection.autoExpandOn') : t('contentSection.autoExpandOff')}
      className={`text-[9px] px-1.5 py-0.5 rounded transition-colors ${
        autoExpand
          ? 'bg-amber-500/20 text-amber-600 dark:bg-amber-600/30 dark:text-amber-300 hover:bg-amber-500/30 dark:hover:bg-amber-600/50'
          : 'text-zinc-400 dark:text-zinc-600 hover:text-zinc-600 dark:hover:text-zinc-400 hover:bg-zinc-200 dark:hover:bg-zinc-800'
      }`}
    >
      ⚄ {t('contentSection.autoExpand')}
    </button>
  );

  // Auto-expand when metadata is populated (e.g. from Send to Create)
  React.useEffect(() => {
    if (hasMetadata && !showMetadata) setShowMetadata(true);
  }, [hasMetadata, setShowMetadata, showMetadata]);

  return (
    <div className="space-y-3">
      {/* Style / Caption */}
      <div>
        <div className="flex items-center justify-between mb-1.5">
          <label className="text-xs font-medium text-zinc-500 uppercase tracking-wider">
            <ParamLabel
              label={
                tagsMode
                  ? t('contentSection.heartmulaTags', 'Tags')
                  : t('contentSection.styleDescription')
              }
              className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
              info={
                tagsMode
                  ? t(
                      'contentSection.heartmulaTagsInfo',
                      'Comma-separated genre, mood, instruments and vocal style for HeartMuLa. Lyrics go in the Lyrics field below.',
                    )
                  : t('contentSection.styleDescriptionInfo')
              }
            />
          </label>
          <div className="flex flex-wrap items-center gap-1.5">
            {!captionReadOnly && hasWildcards(caption) && (
              <button
                onClick={() => expandField(styleRef, onCaptionChange)}
                className="text-[9px] px-1.5 py-0.5 rounded font-mono bg-pink-500/10 text-pink-600 dark:bg-pink-900/40 dark:text-pink-300 hover:bg-pink-500/20 dark:hover:bg-pink-700/60 transition-colors"
              >
                {'{·}'} {t('contentSection.expand')}
              </button>
            )}
            {!yue2Mode && !tagsMode && autoExpandBtn}
            {/* Style presets write an ensemble description straight into the caption. */}
            {!captionReadOnly && (
              <StylePresetSelect caption={caption} onCaptionChange={onCaptionChange} />
            )}
            {!captionReadOnly && !tagsMode && (
              <StyleGenreSelect caption={caption} onCaptionChange={onCaptionChange} />
            )}
          </div>
        </div>
        <textarea
          ref={styleRef}
          readOnly={captionReadOnly}
          className={`w-full px-3 py-2.5 rounded-xl border border-zinc-300 dark:border-white/10 text-sm placeholder:text-zinc-400 dark:placeholder:text-zinc-600 outline-none resize-vertical transition-colors ${
            captionReadOnly
              ? 'bg-zinc-100 dark:bg-zinc-900/50 text-zinc-500 dark:text-zinc-500 font-mono text-xs cursor-default'
              : 'bg-white dark:bg-zinc-900 text-zinc-800 dark:text-zinc-200 focus:border-pink-500/50 focus:ring-1 focus:ring-pink-500/20'
          }`}
          placeholder={
            tagsMode
              ? t(
                  'contentSection.heartmulaTagsPlaceholder',
                  'indie folk, acoustic guitar, warm, female vocals',
                )
              : 'Dreamy indie folk, warm acoustic guitar, soft female vocals, intricate fingerpicking...'
          }
          value={caption}
          onChange={(e) => onCaptionChange(e.target.value)}
          rows={captionReadOnly ? 8 : 3}
        />
        {tagsMode && tagWordCount > HEARTMULA_TAG_WORD_LIMIT && (
          <p className="mt-1 text-[11px] text-amber-600 dark:text-amber-400">
            {t(
              'contentSection.heartmulaTagsLong',
              'Long text ({{count}} words). HeartMuLa sings nonsense on prose captions. Use short comma-separated tags (under {{limit}} words).',
              { count: tagWordCount, limit: HEARTMULA_TAG_WORD_LIMIT },
            )}
          </p>
        )}
      </div>

      {afterStyle}

      {/* LoRA trigger word + Beat intro/outro — compose-time caption helpers */}
      {!yue2Mode && !tagsMode && (
        <div className="flex flex-col gap-2">
          {capabilities?.core.loraTrigger !== false && (
            <div className="flex items-center gap-2">
              <span className="flex items-center gap-1 text-[10px] text-zinc-500 shrink-0 w-20">
                <Plug size={11} />
                <ParamLabel
                  label={t('contentSection.loraTrigger')}
                  className="text-[10px] text-zinc-500"
                  info={t('contentSection.loraTriggerInfo')}
                />
              </span>
              <input
                type="text"
                value={loraTrigger}
                onChange={(e) => onLoraTriggerChange(e.target.value)}
                placeholder={t('contentSection.loraTriggerPlaceholder')}
                className="flex-1 min-w-0 px-2 py-1 rounded-lg bg-white dark:bg-zinc-900 border border-zinc-300 dark:border-white/10 text-xs text-zinc-700 dark:text-zinc-300 placeholder:text-zinc-400 dark:placeholder:text-zinc-600 outline-none focus:border-pink-500/30 transition-colors"
              />
            </div>
          )}
          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={() => onBeatIntroChange(!beatIntro)}
              data-tooltip={t('contentSection.beatIOTooltip')}
              className={`flex items-center gap-1 text-[10px] px-2 py-0.5 rounded font-medium transition-colors shrink-0 border ${
                beatIntro
                  ? 'bg-orange-500/15 text-orange-600 border-orange-500/40 dark:bg-orange-600/30 dark:text-orange-300 dark:border-orange-600/40'
                  : 'text-zinc-500 border-zinc-300 dark:border-zinc-700 hover:bg-zinc-200 dark:hover:bg-zinc-800 hover:text-zinc-700 dark:hover:text-zinc-300'
              }`}
            >
              <Drum size={11} /> {t('contentSection.beatIO')}
            </button>
            {beatIntro && (
              <div className="flex items-center gap-1">
                <span className="text-[9px] text-zinc-500 dark:text-zinc-600">
                  {t('contentSection.bars')}:
                </span>
                {([1, 2, 4, 8] as const).map((n) => (
                  <button
                    key={n}
                    onClick={() => onIntroBarsChange(n)}
                    className={`text-[9px] w-5 h-4 rounded font-medium transition-colors ${
                      introBars === n
                        ? 'bg-orange-500 text-white'
                        : 'text-zinc-500 dark:text-zinc-600 hover:bg-zinc-200 dark:hover:bg-zinc-800'
                    }`}
                  >
                    {n}
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      {/* Song Metadata (Title / Artist / Subject) — collapsible */}
      <div>
        <button
          onClick={() => setShowMetadata(!showMetadata)}
          className="flex items-center gap-1.5 text-xs font-medium text-zinc-500 uppercase tracking-wider hover:text-zinc-700 dark:hover:text-zinc-300 transition-colors mb-1.5"
        >
          {showMetadata ? (
            <ChevronDown size={12} className="text-zinc-500" />
          ) : (
            <ChevronRight size={12} className="text-zinc-500" />
          )}
          {t('contentSection.songInfo')}
          {hasMetadata && (
            <span className="text-[9px] text-pink-400/80 font-normal normal-case ml-1">
              {t('contentSection.populated')}
            </span>
          )}
        </button>

        {showMetadata && (
          <div className="space-y-2 pl-0.5">
            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="block text-[10px] text-zinc-600 mb-0.5">
                  <ParamLabel
                    label={t('contentSection.artist')}
                    className="text-[10px] text-zinc-600"
                    info={t('contentSection.artistInfo')}
                  />
                </label>
                <input
                  type="text"
                  className="w-full px-2.5 py-1.5 rounded-lg bg-white dark:bg-zinc-900 border border-zinc-300 dark:border-white/10 text-sm text-zinc-800 dark:text-zinc-200 placeholder:text-zinc-400 dark:placeholder:text-zinc-600 dark:text-zinc-400 dark:placeholder:text-zinc-600 focus:border-pink-500/50 focus:ring-1 focus:ring-pink-500/20 outline-none transition-colors"
                  placeholder={t('contentSection.artistPlaceholder')}
                  value={artist}
                  onChange={(e) => onArtistChange(e.target.value)}
                />
              </div>
              <div>
                <label className="block text-[10px] text-zinc-600 mb-0.5">
                  <ParamLabel
                    label={t('contentSection.title')}
                    className="text-[10px] text-zinc-600"
                    info={t('contentSection.titleInfo')}
                  />
                </label>
                <input
                  type="text"
                  className="w-full px-2.5 py-1.5 rounded-lg bg-white dark:bg-zinc-900 border border-zinc-300 dark:border-white/10 text-sm text-zinc-800 dark:text-zinc-200 placeholder:text-zinc-400 dark:placeholder:text-zinc-600 dark:text-zinc-400 dark:placeholder:text-zinc-600 focus:border-pink-500/50 focus:ring-1 focus:ring-pink-500/20 outline-none transition-colors"
                  placeholder={t('contentSection.titlePlaceholder')}
                  value={title}
                  onChange={(e) => onTitleChange(e.target.value)}
                />
              </div>
            </div>
            <div>
              <label className="block text-[10px] text-zinc-600 mb-0.5">
                <ParamLabel
                  label={t('contentSection.subject')}
                  className="text-[10px] text-zinc-600"
                  info={t('contentSection.subjectInfo')}
                />
              </label>
              <input
                type="text"
                className="w-full px-2.5 py-1.5 rounded-lg bg-white dark:bg-zinc-900 border border-zinc-300 dark:border-white/10 text-sm text-zinc-800 dark:text-zinc-200 placeholder:text-zinc-400 dark:placeholder:text-zinc-600 dark:text-zinc-400 dark:placeholder:text-zinc-600 focus:border-pink-500/50 focus:ring-1 focus:ring-pink-500/20 outline-none transition-colors"
                placeholder={t('contentSection.subjectPlaceholder')}
                value={subject}
                onChange={(e) => onSubjectChange(e.target.value)}
              />
            </div>
          </div>
        )}
      </div>

      {/* Instrumental toggle */}
      {capabilities?.core.vocals !== false && (
        <div className="flex items-center gap-1.5">
          <Music size={14} className="text-zinc-500" />
          <Toggle
            accent="pink"
            checked={instrumental}
            onChange={onInstrumentalChange}
            label={t('contentSection.instrumental')}
            info={t('contentSection.instrumentalInfo')}
            defaultValue={false}
          />
        </div>
      )}

      {/* Lyrics */}
      {capabilities?.core.vocals !== false && !instrumental && (
        <div>
          <div className="flex items-center justify-between mb-1.5">
            <label className="text-xs font-medium text-zinc-500 uppercase tracking-wider">
              <ParamLabel
                label={t('contentSection.lyrics')}
                className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
                info={t('contentSection.lyricsInfo')}
              />
            </label>
            <div className="flex items-center gap-1.5">
              {hasWildcards(lyrics) && (
                <button
                  onClick={() => expandField(lyricsRef, onLyricsChange)}
                  className="text-[9px] px-1.5 py-0.5 rounded font-mono bg-purple-500/10 text-purple-600 dark:bg-purple-900/40 dark:text-purple-300 hover:bg-purple-500/20 dark:hover:bg-purple-700/60 transition-colors"
                >
                  {'{·}'} {t('contentSection.expand')}
                </button>
              )}
              {!yue2Mode && autoExpandBtn}
            </div>
          </div>
          <textarea
            ref={lyricsRef}
            className="w-full px-3 py-2.5 rounded-xl bg-white dark:bg-zinc-900 border border-zinc-300 dark:border-white/10 text-sm text-zinc-800 dark:text-zinc-200 placeholder:text-zinc-400 dark:placeholder:text-zinc-600 dark:text-zinc-400 dark:placeholder:text-zinc-600 focus:border-pink-500/50 focus:ring-1 focus:ring-pink-500/20 outline-none resize-vertical transition-colors font-mono leading-relaxed"
            placeholder={`[Verse 1]\nWalking through the morning light\nEvery shadow fading bright\n\n[Chorus]\nWe're alive, we're alive tonight...`}
            value={lyrics}
            onChange={(e) => onLyricsChange(e.target.value)}
            rows={8}
          />
        </div>
      )}

      {/* Negative Prompt — folded away on YuE2 */}
      {capabilities?.core.negativePrompt === false ? null : yue2Mode ? (
        <Fold title="Negative Prompt" storageKey="hs-create-fold-negative">
          <textarea
            className="w-full px-3 py-2.5 rounded-xl bg-white dark:bg-zinc-900 border border-zinc-300 dark:border-white/10 text-sm text-zinc-800 dark:text-zinc-200 placeholder:text-zinc-400 dark:placeholder:text-zinc-600 focus:border-red-500/50 focus:ring-1 focus:ring-red-500/20 outline-none resize-none transition-colors"
            placeholder="jazz, acoustic, slow, ambient, piano, soft, classical..."
            value={negativePrompt}
            onChange={(e) => onNegativePromptChange(e.target.value)}
            rows={2}
          />
        </Fold>
      ) : (
        <div>
          <label className="block text-xs font-medium text-zinc-500 uppercase tracking-wider mb-1.5">
            <ParamLabel
              label="Negative Prompt"
              className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
              info='Free-text description of what to avoid in the output, for example "jazz, acoustic, slow, ambient, piano". Used by ACE-Step 1.5 only; the other backends ignore it.'
            />
          </label>
          <textarea
            className="w-full px-3 py-2.5 rounded-xl bg-white dark:bg-zinc-900 border border-zinc-300 dark:border-white/10 text-sm text-zinc-800 dark:text-zinc-200 placeholder:text-zinc-400 dark:placeholder:text-zinc-600 focus:border-red-500/50 focus:ring-1 focus:ring-red-500/20 outline-none resize-none transition-colors"
            placeholder="jazz, acoustic, slow, ambient, piano, soft, classical..."
            value={negativePrompt}
            onChange={(e) => onNegativePromptChange(e.target.value)}
            rows={2}
          />
        </div>
      )}
    </div>
  );
};
