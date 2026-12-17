import React from 'react';
import {
  CompareStudio,
  CoverStudio,
  LyricStudioV2,
  MidiStudio,
  RepaintStudio,
  SongBuilder,
  StemBuilder,
  StemStudio,
  StormPage,
  TrainingStudio,
} from './views';
import type { Song, GenerationParams } from '@/types';
import type { CreateIntent } from '../../../server/src/contracts/resolution';
import { DISCO, STUDIO_CONTENT } from './appChrome';

/** What a studio view can ask of the shell. */
type StudioShellProps = {
  coverSource: { song: Song; timestamp: number } | null;
  onGenerate: (params: Partial<GenerationParams>, intent?: CreateIntent) => void;
  activeJobCount: number;
};

export type StudioSpec = {
  hue: number;
  className: string;
  frame: (shell: StudioShellProps) => React.ReactNode;
};

// One row per studio: the only place its hue and layout live. Adding a view is
// a lazy import in app/views.tsx and a row here.
export const STUDIOS: Record<string, StudioSpec> = {
  'lyric-studio': {
    hue: DISCO.songGrid,
    className: STUDIO_CONTENT,
    frame: () => <LyricStudioV2 />,
  },
  'cover-studio': {
    hue: DISCO.activity,
    className: STUDIO_CONTENT,
    frame: ({ coverSource }) => <CoverStudio coverSource={coverSource} />,
  },
  'stem-studio': { hue: DISCO.assistant, className: STUDIO_CONTENT, frame: () => <StemStudio /> },
  'stem-builder': {
    hue: DISCO.assistant,
    className: STUDIO_CONTENT,
    frame: () => <StemBuilder />,
  },
  storm: {
    hue: DISCO.storm,
    className: STUDIO_CONTENT,
    frame: ({ onGenerate, activeJobCount }) => (
      <StormPage onGenerate={onGenerate} activeJobCount={activeJobCount} />
    ),
  },
  'midi-studio': {
    hue: DISCO.playlist,
    className: STUDIO_CONTENT,
    frame: () => <MidiStudio />,
  },
  'training-studio': {
    hue: DISCO.trainingStudio,
    className: STUDIO_CONTENT,
    frame: () => <TrainingStudio />,
  },
  'compare-studio': {
    hue: DISCO.playlist,
    className: STUDIO_CONTENT,
    frame: () => <CompareStudio />,
  },
  repaint: { hue: DISCO.createPanel, className: STUDIO_CONTENT, frame: () => <RepaintStudio /> },
  'song-builder': {
    hue: DISCO.createPanel,
    className: STUDIO_CONTENT,
    frame: () => <SongBuilder />,
  },
};
