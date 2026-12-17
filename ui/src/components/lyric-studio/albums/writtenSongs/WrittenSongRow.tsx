// WrittenSongRow.tsx — one written song: the collapsed header (title, subject,
// status, the render actions) and the expanded editor (metadata, the three
// caption formats, actions and the lyrics).
//
// The row is presentational on purpose. Everything it changes goes through a
// handler from WrittenSongsTab, so the tab owns the mutations and the row does
// not grow its own copy of the delete/refine/save paths.

import React from 'react';
import { useTranslation } from 'react-i18next';
import {
  ChevronDown,
  ChevronRight,
  Copy,
  FileText,
  Headphones,
  Loader2,
  Pencil,
  Play,
  Send,
  Shuffle,
  Sparkles,
  Trash2,
} from 'lucide-react';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import type { Generation } from '@/services/lireekApi';
import type { Mm3CaptionSelection, Mm3SourceTrack } from '@/utils/lyrics/mm3CaptionSource';
import type { Yue2SourceTrack } from '@/utils/lyrics/yue2CaptionSource';
import { SectionedLyricsEditor } from '../SectionedLyricsEditor';
import { GenerationStatusBadge } from './GenerationStatusBadge';
import { Mm3CaptionField } from './Mm3CaptionField';
import { Yue2CaptionField } from './Yue2CaptionField';
import { Yue2PlannerCaptionField } from './Yue2PlannerCaptionField';

/** Everything the caption fields need, resolved once by the tab. */
interface CaptionContext {
  yue2Mode: boolean;
  datasetId: string;
  datasetName: string;
  hasAdapter: boolean;
  yue2Tracks: Yue2SourceTrack[];
  mm3Mode: boolean;
  mm3Tracks: Mm3SourceTrack[];
  mm3Selection: Mm3CaptionSelection;
  onMm3SelectionChange: (sel: Mm3CaptionSelection) => void;
}

export interface WrittenSongRowProps {
  gen: Generation;
  /** Position in the list, for the staggered entrance animation. */
  index: number;
  expanded: boolean;
  onToggleExpanded: () => void;
  onGenerateAudio: (gen: Generation) => void;
  onViewRecordings?: (genId: number) => void;
  onRenderAs?: (gen: Generation) => void;
  onSendToCreate?: (gen: Generation) => void;
  /** Copy every section of this song's lyrics to the clipboard. */
  onCopyLyrics?: (gen: Generation) => void;
  onRefine: (gen: Generation) => void;
  refining: boolean;
  onDelete: (gen: Generation) => void;
  onSaveField: (genId: number, field: string, value: string | number) => void;
  /** The refinement LLM a section is rewritten with; empty means none is picked. */
  refinement: { provider: string; model?: string };
  showToast: (msg: string) => void;
  captions: CaptionContext;
}

export const WrittenSongRow: React.FC<WrittenSongRowProps> = ({
  gen,
  index,
  expanded,
  onToggleExpanded,
  onGenerateAudio,
  onViewRecordings,
  onRenderAs,
  onSendToCreate,
  onCopyLyrics,
  onRefine,
  refining,
  onDelete,
  onSaveField,
  refinement,
  showToast,
  captions,
}) => {
  const { t } = useTranslation();
  const kept = (gen.download_count ?? 0) > 0;
  const instrumental = gen.lyrics?.trim() === '[Instrumental]';

  return (
    <div
      className={`rounded-xl border border-zinc-200 dark:border-white/5 hover:border-zinc-300 dark:border-white/10 overflow-hidden transition-colors ls2-card-in ls2-stagger-${Math.min(index + 1, 11)}`}
    >
      {/* Header */}
      <div
        role="button"
        tabIndex={0}
        className="w-full flex items-center gap-3 px-4 py-3 text-left hover:bg-white/[0.02] transition-colors cursor-pointer"
        onClick={onToggleExpanded}
        onKeyDown={(e) => {
          if (e.target === e.currentTarget && (e.key === 'Enter' || e.key === ' ')) {
            e.preventDefault();
            onToggleExpanded();
          }
        }}
      >
        {expanded ? (
          <ChevronDown className="w-4 h-4 text-zinc-500 flex-shrink-0" />
        ) : (
          <ChevronRight className="w-4 h-4 text-zinc-500 flex-shrink-0" />
        )}
        <div className="flex-1 min-w-0">
          <p className="text-sm font-medium text-zinc-800 dark:text-zinc-200 truncate">
            {gen.title || 'Untitled'}
          </p>
          <p className="text-xs text-zinc-500 mt-0.5">{gen.subject || 'No subject'}</p>
        </div>
        <div className="flex items-center gap-2 flex-shrink-0">
          <GenerationStatusBadge gen={gen} />
          {gen.parent_generation_id && (
            <span className="text-[10px] font-semibold px-1.5 py-0.5 rounded-full bg-purple-500/20 text-purple-300 flex items-center gap-0.5">
              <Sparkles className="w-2.5 h-2.5" /> {t('lyric.refined')}
            </span>
          )}
          {/* Still offered on a kept song — just played down, so the eye
              goes to the ones with nothing kept yet. */}
          <button
            onClick={(e) => {
              e.stopPropagation();
              onGenerateAudio(gen);
            }}
            className={`flex items-center gap-1 px-2 py-1 rounded-md text-[11px] transition-colors ${
              kept
                ? 'text-zinc-500 hover:text-emerald-400 hover:bg-emerald-500/10'
                : 'text-emerald-400 hover:bg-emerald-500/10'
            }`}
            data-tooltip={kept ? t('lyric.audioAgainHint') : t('lyric.audioHint')}
          >
            <Play className="w-3 h-3" />
            {t('lyric.audio')}
          </button>
          {onViewRecordings && (
            <button
              onClick={(e) => {
                e.stopPropagation();
                onViewRecordings(gen.id);
              }}
              className="flex items-center gap-1 px-2 py-1 rounded-md text-[11px] text-pink-400 hover:bg-pink-500/10 transition-colors"
              data-tooltip="View generated songs from these lyrics"
            >
              <Headphones className="w-3 h-3" />
              {t('lyric.songs')}
            </button>
          )}
          {gen.bpm ? (
            <span className="text-[11px] text-zinc-500 font-mono">{gen.bpm} BPM</span>
          ) : null}
          {gen.key ? <span className="text-[11px] text-zinc-500 font-mono">{gen.key}</span> : null}
        </div>
      </div>

      {/* Expanded content */}
      {expanded && (
        <div className="border-t border-zinc-200 dark:border-white/5">
          <div className="p-4 space-y-4">
            {/* Editable title */}
            <div className="flex items-center gap-3">
              <FileText className="w-5 h-5 text-green-400 flex-shrink-0" />
              <input
                className="flex-1 text-lg font-bold text-white bg-transparent border-b border-transparent hover:border-white/20 focus:border-pink-500/50 focus:outline-none transition-colors"
                defaultValue={gen.title || 'Untitled'}
                onBlur={(e) => {
                  if (e.target.value !== gen.title) onSaveField(gen.id, 'title', e.target.value);
                }}
              />
              <Pencil className="w-3.5 h-3.5 text-zinc-600" />
            </div>

            {/* Metadata grid */}
            <div className="grid grid-cols-2 gap-3">
              <div className="px-3 py-2 rounded-lg bg-white/5 border border-zinc-200 dark:border-white/5">
                <ParamLabel
                  label="Subject"
                  info="What the song is about. Generate Lyrics fills this in from the profile and the optional subject field above; edit it here to correct or retitle the topic after the fact."
                  className="text-[10px] text-zinc-500 uppercase tracking-wider"
                  rootClassName="block mb-1"
                />
                <input
                  className="w-full bg-transparent text-sm text-amber-300 focus:outline-none border-b border-transparent hover:border-white/20 focus:border-amber-500/50 transition-colors"
                  defaultValue={gen.subject || ''}
                  onBlur={(e) => {
                    if (e.target.value !== (gen.subject || ''))
                      onSaveField(gen.id, 'subject', e.target.value);
                  }}
                />
              </div>
              <div className="px-3 py-2 rounded-lg bg-white/5 border border-zinc-200 dark:border-white/5">
                <ParamLabel
                  label="BPM"
                  info="The song's tempo in beats per minute. Generation and refinement avoid repeating past BPMs for this artist; on YuE2 and MM3 it also picks which dataset track a caption source-picker offers as 'nearest tempo'. Edit it to correct a wrong guess or to steer that nearest-tempo pick."
                  className="text-[10px] text-zinc-500 uppercase tracking-wider"
                  rootClassName="block mb-1"
                />
                <input
                  type="number"
                  className="w-full bg-transparent text-sm text-pink-300 focus:outline-none border-b border-transparent hover:border-white/20 focus:border-pink-500/50 transition-colors"
                  defaultValue={gen.bpm || 0}
                  onBlur={(e) => {
                    const v = parseInt(e.target.value) || 0;
                    if (v !== gen.bpm) onSaveField(gen.id, 'bpm', v);
                  }}
                />
              </div>
              <div className="px-3 py-2 rounded-lg bg-white/5 border border-zinc-200 dark:border-white/5">
                <ParamLabel
                  label="Key"
                  info="The song's musical key. Generation and refinement avoid repeating past keys for this artist. It is free text (edit it if the model's guess is wrong) and carries through to Send to Custom-Gen."
                  className="text-[10px] text-zinc-500 uppercase tracking-wider"
                  rootClassName="block mb-1"
                />
                <input
                  className="w-full bg-transparent text-sm text-blue-300 focus:outline-none border-b border-transparent hover:border-white/20 focus:border-blue-500/50 transition-colors"
                  defaultValue={gen.key || ''}
                  onBlur={(e) => {
                    if (e.target.value !== (gen.key || ''))
                      onSaveField(gen.id, 'key', e.target.value);
                  }}
                />
              </div>
              <div className="px-3 py-2 rounded-lg bg-white/5 border border-zinc-200 dark:border-white/5">
                <ParamLabel
                  label="Duration (seconds)"
                  info="How long the rendered audio should run. Generation and refinement avoid repeating past durations for this artist; a wrong or estimated value here is what Generate Audio and Send to Custom-Gen use as the target length, so edit it before rendering if it looks off."
                  className="text-[10px] text-zinc-500 uppercase tracking-wider"
                  rootClassName="block mb-1"
                />
                <input
                  type="number"
                  className="w-full bg-transparent text-sm text-purple-300 focus:outline-none border-b border-transparent hover:border-white/20 focus:border-purple-500/50 transition-colors"
                  defaultValue={gen.duration || 0}
                  onBlur={(e) => {
                    const v = parseInt(e.target.value) || 0;
                    if (v !== gen.duration) onSaveField(gen.id, 'duration', v);
                  }}
                />
              </div>
            </div>

            {/* Editable caption — and on YuE2 the SOURCE control lives here
                rather than on the MM3 box below, because YuE2 renders from this
                caption. Its adapter was trained on whole songs under their own
                captions with half of them dropped, so every dataset caption is
                a prompt it has really seen and picking one steers toward that
                track. */}
            <Yue2CaptionField
              gen={gen}
              yue2Mode={captions.yue2Mode}
              datasetId={captions.datasetId}
              datasetName={captions.datasetName}
              hasAdapter={captions.hasAdapter}
              tracks={captions.yue2Tracks}
              onSave={(value) => onSaveField(gen.id, 'caption', value)}
            />

            {/* MM3 caption — a genuinely different caption, not a reformatting
                of the one above. MiniMax-Music3 was trained on a three-heading
                Structured Caption and lands off-genre when handed an ACE-Step
                caption instead. On MM3 it also carries a SOURCE control. */}
            <Mm3CaptionField
              gen={gen}
              mm3Mode={captions.mm3Mode}
              tracks={captions.mm3Tracks}
              selection={captions.mm3Selection}
              onSelectionChange={captions.onMm3SelectionChange}
              onSaveCustom={(value) => onSaveField(gen.id, 'caption_mm3', value)}
            />

            {/* YuE2 caption — the third format: one sentence in the planner's
                own field order. */}
            <Yue2PlannerCaptionField
              gen={gen}
              onSave={(value) => onSaveField(gen.id, 'caption_yue2', value)}
            />

            {/* Action buttons */}
            <div className="flex items-center gap-2 flex-wrap">
              <button
                onClick={() => onGenerateAudio(gen)}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-gradient-to-r from-pink-500/30 to-purple-500/30 text-white hover:from-pink-500/40 hover:to-purple-500/40 text-sm font-semibold transition-all border border-pink-500/20"
              >
                <Play className="w-3.5 h-3.5" />
                {t('lyric.generateAudio')}
              </button>
              {onRenderAs && (
                <button
                  onClick={() => onRenderAs(gen)}
                  data-tooltip={t(
                    'lyric.renderAsHint',
                    "Render these lyrics with another album's preset and caption source",
                  )}
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-pink-500/15 text-pink-300 hover:bg-pink-500/25 text-sm font-medium transition-colors border border-pink-500/20"
                >
                  <Shuffle className="w-3.5 h-3.5" />
                  {t('lyric.renderAsButton', 'Render as…')}
                </button>
              )}
              <button
                onClick={() => onRefine(gen)}
                disabled={refining || instrumental}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-purple-500/20 text-purple-300 hover:bg-purple-500/30 text-sm font-medium transition-colors disabled:opacity-50"
                data-tooltip={
                  instrumental
                    ? t(
                        'lyric.instrumentalNoRefine',
                        'Instrumental tracks have no lyrics to refine',
                      )
                    : t('lyric.refineHint', 'Refine these lyrics using the refinement LLM')
                }
              >
                {refining ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Sparkles className="w-3.5 h-3.5" />
                )}
                {t('lyric.refine')}
              </button>
              {onSendToCreate && (
                <button
                  onClick={() => onSendToCreate(gen)}
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-amber-500/20 text-amber-300 hover:bg-amber-500/30 text-sm font-medium transition-colors border border-amber-500/10"
                >
                  <Send className="w-3.5 h-3.5" />
                  {t('lyric.sendToCreate')}
                </button>
              )}
              {onCopyLyrics && gen.lyrics?.trim() && gen.lyrics.trim() !== '[Instrumental]' && (
                <button
                  onClick={() => onCopyLyrics(gen)}
                  data-tooltip={t('lyric.copyLyricsHint', 'Copy all sections of these lyrics to the clipboard')}
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-sky-500/20 text-sky-300 hover:bg-sky-500/30 text-sm font-medium transition-colors border border-sky-500/10"
                >
                  <Copy className="w-3.5 h-3.5" />
                  {t('lyric.copyLyrics', 'Copy lyrics')}
                </button>
              )}
              <div className="flex-1" />
              <button
                onClick={() => onDelete(gen)}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs text-red-400 hover:bg-red-500/10 transition-colors"
              >
                <Trash2 className="w-3 h-3" />
                {t('common.delete')}
              </button>
            </div>

            {/* Editable lyrics */}
            <div>
              {instrumental ? (
                <p className="text-sm text-zinc-500">
                  {t('lyric.instrumentalNoRefine', 'Instrumental tracks have no lyrics to refine')}
                </p>
              ) : (
                <>
                  <h3 className="text-sm font-semibold text-zinc-600 dark:text-zinc-400 uppercase tracking-wider mb-2">
                    {t('lyric.lyrics')}
                  </h3>
                  <SectionedLyricsEditor
                    genId={gen.id}
                    lyrics={gen.lyrics || ''}
                    provider={refinement.provider}
                    model={refinement.model}
                    onSave={(value) => onSaveField(gen.id, 'lyrics', value)}
                    showToast={showToast}
                  />
                </>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
