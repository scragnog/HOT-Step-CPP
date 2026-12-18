// ProfileDetail.tsx — the expanded body of a profile row.
//
// Two shapes share the row: a sound profile carries the audio facts measured on
// the source set, a lyric profile carries the writing analysis. They live here
// so the tab stays a list of rows and each file stays inside the size budget.

import React from 'react';
import { useTranslation } from 'react-i18next';
import type { Profile } from '@/services/lireekApi';

type ProfileData = Profile['profile_data'];

/** A profile field arrives as one string or a list depending on the producer. */
const list = (value: string[] | string | undefined): string[] =>
  Array.isArray(value) ? value : value ? [value] : [];

const META_BADGE_COLORS: Record<string, string> = {
  // Light-first with the dark values kept as variants: the 300-weight text is
  // only legible on the dark surface, and a profile is read in both themes.
  pink: 'bg-pink-500/10 text-pink-800 border-pink-500/25 dark:bg-pink-500/20 dark:text-pink-300 dark:border-pink-500/20',
  blue: 'bg-blue-500/10 text-blue-800 border-blue-500/25 dark:bg-blue-500/20 dark:text-blue-300 dark:border-blue-500/20',
  purple:
    'bg-purple-500/10 text-purple-800 border-purple-500/25 dark:bg-purple-500/20 dark:text-purple-300 dark:border-purple-500/20',
  green:
    'bg-green-500/10 text-green-800 border-green-500/25 dark:bg-green-500/20 dark:text-green-300 dark:border-green-500/20',
  amber:
    'bg-amber-500/10 text-amber-800 border-amber-500/25 dark:bg-amber-500/20 dark:text-amber-300 dark:border-amber-500/20',
};

/** Module scope: defining it inside the render made React remount it per pass. */
const MetaBadge: React.FC<{ label: string; value: string; color: string }> = ({
  label,
  value,
  color,
}) => (
  <span
    className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-xs font-medium ${META_BADGE_COLORS[color] || META_BADGE_COLORS.pink}`}
  >
    {label}: {value}
  </span>
);

/** The measured audio facts a sound profile carries. */
const SoundProfileDetail: React.FC<{ data: ProfileData }> = ({ data }) => {
  const { t } = useTranslation();
  return (
    <div className="border-t border-zinc-200 dark:border-white/5 p-4 space-y-3 text-sm text-zinc-500">
      <p>
        {t('lyric.soundProfileFacts', 'Source tempo, keys, genres, signatures and duration range')}
      </p>
      <p>
        {data.audio_enrichment?.bpmMin}–{data.audio_enrichment?.bpmMax} BPM ·{' '}
        {data.audio_enrichment?.durationMin}–{data.audio_enrichment?.durationMax}s
      </p>
      <p>{data.audio_enrichment?.keys?.join(', ')}</p>
      <p>
        {data.audio_enrichment?.genres?.join(', ')} ·{' '}
        {data.audio_enrichment?.signatures?.join(', ')}
      </p>
      {(
        [
          ['captionExamples', 'ACE-Step'],
          ['mm3CaptionExamples', 'MM3'],
          ['yue2CaptionExamples', 'YuE2'],
        ] as const
      ).map(([format, label]) => (
        <details key={format}>
          <summary>{label}</summary>
          {((data.audio_enrichment?.[format] as string[] | undefined) ?? []).map((caption, i) => (
            <p key={`${i}-${String(caption).slice(0, 24)}`} className="whitespace-pre-wrap mt-2">
              {caption}
            </p>
          ))}
        </details>
      ))}
    </div>
  );
};

/** The writing analysis a lyric profile carries. */
const LyricProfileDetail: React.FC<{ data: ProfileData }> = ({ data }) => {
  const { t } = useTranslation();
  return (
    <div className="border-t border-zinc-200 dark:border-white/5 p-4 space-y-4">
      {/* Themes */}
      {list(data.themes).length > 0 && (
        <div>
          <span className="text-[10px] text-amber-700 dark:text-amber-400 uppercase tracking-wider font-semibold">
            {t('lyric.themes')}
          </span>
          <div className="flex flex-wrap gap-1.5 mt-1">
            {list(data.themes).map((theme, i) => (
              <span
                key={`${i}-${theme}`}
                className="px-2 py-0.5 rounded-md text-xs bg-amber-500/10 text-amber-800 border border-amber-500/25 dark:bg-amber-500/15 dark:text-amber-300 dark:border-amber-500/20"
              >
                {theme}
              </span>
            ))}
          </div>
        </div>
      )}

      {/* Common Subjects */}
      {list(data.common_subjects).length > 0 && (
        <div>
          <span className="text-[10px] text-green-700 dark:text-green-400 uppercase tracking-wider font-semibold">
            {t('lyric.commonSubjects')}
          </span>
          <div className="flex flex-wrap gap-1.5 mt-1">
            {list(data.common_subjects).map((s, i) => (
              <span
                key={`${i}-${s}`}
                className="px-2 py-0.5 rounded-md text-xs bg-green-500/10 text-green-800 border border-green-500/25 dark:bg-green-500/15 dark:text-green-300 dark:border-green-500/20"
              >
                {s}
              </span>
            ))}
          </div>
        </div>
      )}

      {/* Subject Categories */}
      {list(data.subject_categories).length > 0 && (
        <div>
          <span className="text-[10px] text-blue-700 dark:text-blue-400 uppercase tracking-wider font-semibold">
            {t('lyric.subjectCategories')}
          </span>
          <div className="flex flex-wrap gap-1.5 mt-1">
            {list(data.subject_categories).map((c, i) => (
              <span
                key={`${i}-${c}`}
                className="px-2 py-0.5 rounded-md text-xs bg-blue-500/10 text-blue-800 border border-blue-500/25 dark:bg-blue-500/15 dark:text-blue-300 dark:border-blue-500/20"
              >
                {c}
              </span>
            ))}
          </div>
        </div>
      )}

      {/* Stat badges */}
      <div className="flex flex-wrap gap-2">
        {(data.avg_verse_lines ?? 0) > 0 && (
          <MetaBadge label="Avg Verse" value={`${data.avg_verse_lines} lines`} color="blue" />
        )}
        {(data.avg_chorus_lines ?? 0) > 0 && (
          <MetaBadge label="Avg Chorus" value={`${data.avg_chorus_lines} lines`} color="pink" />
        )}
        {list(data.rhyme_schemes).length > 0 && (
          <MetaBadge
            label="Rhyme"
            value={list(data.rhyme_schemes).slice(0, 3).join(', ')}
            color="purple"
          />
        )}
        {data.perspective && (
          <MetaBadge
            label="Voice"
            value={
              typeof data.perspective === 'string' ? data.perspective.split('—')[0].trim() : ''
            }
            color="amber"
          />
        )}
      </div>

      {/* Text sections */}
      {[
        { label: 'Tone & Mood', value: data.tone_and_mood, color: 'text-pink-700 dark:text-pink-400' },
        { label: 'Vocabulary', value: data.vocabulary_notes, color: 'text-blue-700 dark:text-blue-400' },
        {
          label: 'Structural Patterns',
          value: data.structural_patterns,
          color: 'text-purple-700 dark:text-purple-400',
        },
        {
          label: 'Narrative Techniques',
          value: data.narrative_techniques,
          color: 'text-green-700 dark:text-green-400',
        },
        {
          label: 'Imagery Patterns',
          value: data.imagery_patterns,
          color: 'text-amber-700 dark:text-amber-400',
        },
        {
          label: 'Signature Devices',
          value: data.signature_devices,
          color: 'text-cyan-400',
        },
        { label: 'Emotional Arc', value: data.emotional_arc, color: 'text-rose-400' },
      ]
        .filter((s) => s.value)
        .map((section) => (
          <div key={section.label}>
            <span
              className={`text-[10px] uppercase tracking-wider font-semibold ${section.color}`}
            >
              {section.label}
            </span>
            <p className="text-sm text-zinc-700 dark:text-zinc-300 mt-1 leading-relaxed">
              {section.value}
            </p>
          </div>
        ))}

      {/* Song subjects */}
      {data.song_subjects && Object.keys(data.song_subjects).length > 0 && (
        <details>
          <summary className="text-[10px] text-amber-700 dark:text-amber-400 uppercase tracking-wider font-semibold cursor-pointer hover:text-amber-600 dark:hover:text-amber-300">
            Song Subjects ({Object.keys(data.song_subjects).length} songs)
          </summary>
          <div className="mt-2 space-y-1">
            {Object.entries(data.song_subjects).map(([title, subject]) => (
              <div key={title} className="flex gap-2 text-xs">
                <span
                  className="text-zinc-600 dark:text-zinc-400 font-medium shrink-0 w-32 truncate"
                  data-tooltip={title}
                >
                  {title}
                </span>
                <span className="text-zinc-500">{String(subject)}</span>
              </div>
            ))}
          </div>
        </details>
      )}

      {/* Detailed stats */}
      {(data.meter_stats ||
        data.vocabulary_stats ||
        data.repetition_stats ||
        data.rhyme_quality) && (
        <details>
          <summary className="text-[10px] text-zinc-500 uppercase tracking-wider cursor-pointer hover:text-zinc-700 dark:text-zinc-300">
            {t('lyric.detailedStats')}
          </summary>
          <div className="mt-2 grid grid-cols-2 gap-3">
            {data.meter_stats && (
              <div className="p-3 rounded-lg bg-white/5 border border-zinc-200 dark:border-white/5">
                <span className="text-[10px] text-blue-700 dark:text-blue-400 uppercase tracking-wider font-semibold">
                  Meter
                </span>
                <div className="text-xs text-zinc-600 dark:text-zinc-400 mt-1 space-y-0.5">
                  <div>Avg syllables: {data.meter_stats.avg_syllables_per_line}/line</div>
                  <div>σ = {data.meter_stats.syllable_std_dev}</div>
                  <div>Words: {data.meter_stats.avg_words_per_line}/line</div>
                </div>
              </div>
            )}
            {data.vocabulary_stats && (
              <div className="p-3 rounded-lg bg-white/5 border border-zinc-200 dark:border-white/5">
                <span className="text-[10px] text-green-700 dark:text-green-400 uppercase tracking-wider font-semibold">
                  Vocabulary
                </span>
                <div className="text-xs text-zinc-600 dark:text-zinc-400 mt-1 space-y-0.5">
                  <div>TTR: {data.vocabulary_stats.type_token_ratio}</div>
                  <div>
                    {data.vocabulary_stats.total_words} words (
                    {data.vocabulary_stats.unique_words} unique)
                  </div>
                  <div>Contractions: {data.vocabulary_stats.contraction_pct}%</div>
                </div>
              </div>
            )}
            {data.repetition_stats && (
              <div className="p-3 rounded-lg bg-white/5 border border-zinc-200 dark:border-white/5">
                <span className="text-[10px] text-pink-700 dark:text-pink-400 uppercase tracking-wider font-semibold">
                  Repetition
                </span>
                <div className="text-xs text-zinc-600 dark:text-zinc-400 mt-1 space-y-0.5">
                  <div>Chorus: {data.repetition_stats.chorus_repetition_pct}% repeated</div>
                  <div>Pattern: {data.repetition_stats.pattern}</div>
                </div>
              </div>
            )}
            {data.rhyme_quality && (
              <div className="p-3 rounded-lg bg-white/5 border border-zinc-200 dark:border-white/5">
                <span className="text-[10px] text-purple-700 dark:text-purple-400 uppercase tracking-wider font-semibold">
                  Rhyme Quality
                </span>
                <div className="text-xs text-zinc-600 dark:text-zinc-400 mt-1 space-y-0.5">
                  <div>Perfect: {data.rhyme_quality.perfect}</div>
                  <div>Slant: {data.rhyme_quality.slant}</div>
                  <div>Assonance: {data.rhyme_quality.assonance}</div>
                </div>
              </div>
            )}
          </div>
        </details>
      )}

      {/* Raw summary */}
      {data.raw_summary && (
        <details>
          <summary className="text-[10px] text-zinc-500 uppercase tracking-wider cursor-pointer hover:text-zinc-700 dark:text-zinc-300">
            {t('lyric.fullSummary')}
          </summary>
          <div className="mt-2 p-3 rounded-lg bg-black/20 dark:bg-black/40 border border-zinc-200 dark:border-white/5 text-sm text-zinc-700 dark:text-zinc-300 whitespace-pre-wrap leading-relaxed max-h-[40vh] overflow-y-auto">
            {data.raw_summary}
          </div>
        </details>
      )}
    </div>
  );
};

/** One profile's expanded body, shaped by what kind of profile it is. */
export const ProfileDetail: React.FC<{ data: ProfileData }> = ({ data }) =>
  data.instrumental ? <SoundProfileDetail data={data} /> : <LyricProfileDetail data={data} />;
