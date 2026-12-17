// ComposerPanel.tsx — the next section's form: direction, label, lyrics, length,
// seam, structural seed and the generate button.
//
// Shown only while no section is being auditioned. The draft (composer fields
// plus the derived bars/seconds and lyric sheet) is `useSongBuilderDraft`'s and
// arrives as one view object; generation and its progress are the studio's.
//

import React from 'react';
import type { Song } from '@/types';
import type { BuilderDirection, BuilderProject, BuilderSection } from '@/services/api';
import { Toggle } from '@/components/shared/controls/Toggle';
import { ClipPointField } from './ClipPointField';
import { GenerateFooter } from './GenerateFooter';
import { SeedPicker } from './SeedPicker';
import { SectionDraftFields } from './SectionDraftFields';
import { SectionLengthField } from './SectionLengthField';

/** The composer draft: `useSongBuilderDraft`'s fields plus its derived values. */
interface ComposerDraft {
  direction: BuilderDirection;
  nextLabel: string;
  nextLyrics: string;
  lengthMode: 'bars' | 'seconds';
  nextBars: number;
  nextLength: number;
  transitionOverlap: number;
  clipPoint: number | null;
  seedSectionId: string | null;
  seedStrength: number;
  previewMastering: boolean;
  setDirection: (value: BuilderDirection) => void;
  setNextLabel: (value: string) => void;
  setNextLyrics: (value: string) => void;
  setLengthMode: (value: 'bars' | 'seconds') => void;
  setNextBars: (value: number) => void;
  setNextLength: (value: number) => void;
  setTransitionOverlap: (value: number) => void;
  setClipPoint: (value: number | null) => void;
  setSeedSectionId: (value: string | null) => void;
  setSeedStrength: (value: number) => void;
  setPreviewMastering: (value: boolean) => void;
  /** Derived: the chosen bar count in seconds. */
  barsSeconds: number;
  /** Derived: sung lines in `nextLyrics`. */
  lyricLineCount: number;
  /** Derived: the full sheet sent to the model. */
  cumulativeLyrics: string;
  estimateBarsFromLyrics: () => void;
}

export interface ComposerPanelProps {
  draft: ComposerDraft;
  project: BuilderProject;
  /** Chosen sections in musical order, for the structural-seed picker. */
  timeline: BuilderSection[];
  headSong: Song | null;
  /** The head's duration, trusting the play bar when the saved one is 0. */
  headDuration: number;
  playingTrackId: string | null;
  playheadTime: number;
  isGenerating: boolean;
  /** 0–100. */
  progress: number;
  stage: string;
  sectionLenLabel: (section: BuilderSection) => string;
  onGenerate: () => void;
  onCancel: () => void;
  /** Load the head song into the global play bar so it can be scrubbed. */
  onPlayHead: () => void;
}

export const ComposerPanel: React.FC<ComposerPanelProps> = ({
  draft,
  project,
  timeline,
  headSong,
  headDuration,
  playingTrackId,
  playheadTime,
  isGenerating,
  progress,
  stage,
  sectionLenLabel,
  onGenerate,
  onCancel,
  onPlayHead,
}) => {
  const {
    direction,
    setDirection,
    nextLabel,
    setNextLabel,
    nextLyrics,
    setNextLyrics,
    lengthMode,
    setLengthMode,
    nextBars,
    setNextBars,
    nextLength,
    setNextLength,
    transitionOverlap,
    setTransitionOverlap,
    clipPoint,
    setClipPoint,
    seedSectionId,
    setSeedSectionId,
    seedStrength,
    setSeedStrength,
    previewMastering,
    setPreviewMastering,
    barsSeconds,
    lyricLineCount,
    cumulativeLyrics,
    estimateBarsFromLyrics,
  } = draft;

  const bpm = project.bpm || 0;
  const beatsPerBar = parseInt((project.time_signature || '').split('/')[0], 10) || 4;
  const variantCount = project.variant_count || 4;

  return (
    <div className="rounded-2xl border border-white/10 bg-white/[0.03] p-4">
      <SectionDraftFields
        direction={direction}
        hasHead={!!headSong}
        onDirection={setDirection}
        nextLabel={nextLabel}
        onNextLabel={setNextLabel}
        nextLyrics={nextLyrics}
        onNextLyrics={setNextLyrics}
      />

      <SectionLengthField
        lengthMode={lengthMode}
        onLengthMode={setLengthMode}
        nextBars={nextBars}
        onNextBars={setNextBars}
        nextLength={nextLength}
        onNextLength={setNextLength}
        bpm={bpm}
        beatsPerBar={beatsPerBar}
        timeSignature={project.time_signature || '4/4'}
        barsSeconds={barsSeconds}
        lyricLineCount={lyricLineCount}
        onEstimateFromLyrics={estimateBarsFromLyrics}
      />

      {direction !== 'first' && (
        <div
          className="flex items-center gap-3 mb-1"
          data-tooltip="Seconds of the existing audio the extension overwrites at the seam, regenerated as a transition. Higher = smoother blend but replaces more of the neighbouring section. 0 = hard seam."
        >
          <label className="text-xs text-zinc-400 whitespace-nowrap">Transition blend</label>
          <input
            type="range"
            min={0}
            max={10}
            step={1}
            value={transitionOverlap}
            onChange={(e) => setTransitionOverlap(Number(e.target.value))}
            className="flex-1 accent-pink-500"
          />
          <span className="text-xs text-pink-300 w-10 text-right">{transitionOverlap}s</span>
        </div>
      )}

      {/* Clip point — set where the extension attaches by scrubbing the global bar */}
      {direction !== 'first' && headSong && (
        <ClipPointField
          direction={direction}
          clipPoint={clipPoint}
          onClipPoint={setClipPoint}
          headDuration={headDuration}
          playheadTime={playheadTime}
          playingTrackId={playingTrackId}
          headSongId={headSong.id}
          onPlayHead={onPlayHead}
        />
      )}

      {/* Structural seed — follow an earlier section's chords/feel */}
      {direction !== 'first' && timeline.length > 0 && (
        <SeedPicker
          timeline={timeline}
          seedSectionId={seedSectionId}
          onSeedSection={setSeedSectionId}
          seedStrength={seedStrength}
          onSeedStrength={setSeedStrength}
          sectionLenLabel={sectionLenLabel}
        />
      )}

      <Toggle
        accent="pink"
        size="sm"
        checked={previewMastering}
        onChange={setPreviewMastering}
        className="mb-3"
        label="Apply mastering/post-processing to these variants"
        info="Runs the full mastering/post-processing chain (mastering, PP-VAE re-encode, StableStep, spectral lifter, LUFS normalization) on each variant as it generates, instead of skipping it mid-build for speed. Off (default): these steps run only once, on the finished track after your last chosen section — build faster, then master the result from the Library. On: each variant preview already sounds close to final, at the cost of slower generation. Cover art, Whisper lyric transcription, quality evaluation, auto-trim and LRC generation are always skipped mid-build regardless of this setting."
      />

      <GenerateFooter
        direction={direction}
        variantCount={variantCount}
        isGenerating={isGenerating}
        progress={progress}
        stage={stage}
        cumulativeLyrics={cumulativeLyrics}
        onGenerate={onGenerate}
        onCancel={onCancel}
      />
    </div>
  );
};
