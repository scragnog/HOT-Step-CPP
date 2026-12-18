import type { Yue2BuildSession } from '@/services/yue2CoverApi';
import type { BuildSettings, TakeCrop } from './yue2BuildModel';

/** What the build page is handed: the session it renders, and the settings and
 *  lyrics it starts from. */
export interface PageProps {
  session: Yue2BuildSession | null;
  /** The score's sections before a session exists; the session's after. */
  sections: Array<{ label: string; startBar: number }>;
  totalBars: number;
  /** The lyrics the build follows (the session's once it exists). */
  lyrics: string;
  /** The Prepare page's lyrics, which the build starts from until it is given its own. */
  prepareLyrics: string;
  /** Applies new lyrics to this build only; true when accepted. */
  onApplyLyrics: (text: string) => Promise<boolean>;
  /** A saved build is still loading, so its lyrics cannot be edited yet. */
  loading: boolean;
  /** The settings the build uses: the session's once it exists, else the Prepare page's. */
  settings: BuildSettings;
  /** Sets them: on the Prepare page before a build exists, on the build before its
   *  first keep, and through a fresh build after it. */
  onSettings: (settings: BuildSettings) => void;
  /** The score's key ('' when it has none) and tempo, for the pitch and BPM readouts. */
  keyLabel: string;
  sourceBpm: number;
  title: string;
  /** False for a build that is not a cover (Custom-Gen's): the voices, tempo and key shift controls do not show. Default true. */
  coverSettings?: boolean;
  /** The back button's label. Default "Prepare". */
  backLabel?: string;
  /** The score in source order, and the source recording ('' when there is none or a cut means the
   *  score no longer follows it), for the source bar's playback popup. */
  scoreAbc: string;
  recordingUrl: string;
  /** Why a build cannot start yet, or ''. */
  blocked: string;
  busy: boolean;
  error: string;
  /** The build's caption, which the caption field starts from for each section. */
  caption: string;
  /** `caption`, when non-empty, is these takes' own; `lyrics` (occurrence id to lines) is applied first. True once queued. */
  onGenerate: (
    to: number,
    count: number,
    caption: string,
    lyrics: Record<string, string>,
    newChords: boolean,
  ) => Promise<boolean>;
  /** Gives unbuilt occurrences their own lines, or (null) the build's again. */
  onOccurrenceLyrics: (edits: Record<string, string | null>) => void;
  /** Unbuilt occurrences' vocal octave: -1, 0 or 1. */
  onOccurrenceOctave?: (edits: Record<string, number>) => void;
  /** Sets what the unbuilt part of the output is: section ids (s0...) or upcoming occurrence ids (o3...). */
  onPlan: (upcoming: string[], finished: boolean) => void;
  onCancel: () => void;
  /** Keeps a take, with the crop set on it if any; `count` regenerates from a 'regenerate' cut at once. */
  onKeep: (take: string, crop?: TakeCrop, count?: number) => void;
  onDelete: (take: string) => void;
  onUndo: (section?: number) => void;
  /** Restores the last kept take's uncropped original (frame null). */
  onCrop?: (take: string, frame: number | null, mode?: 'regenerate' | 'advance') => void;
  /** Renders everything kept so far once, so Play build can play it. */
  onPreview: () => void;
  /** Where Save song starts the song: seconds into a first-section take, or null for the top. */
  onTrim?: (take: string, seconds: number | null) => void;
  onStartOver: () => void;
  /** Deletes the whole build on the server, then returns to the empty state. */
  onDeleteBuild: () => void;
  onSave: () => void;
  onBack: () => void;
}
