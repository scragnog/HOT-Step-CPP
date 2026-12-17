/** Wire shapes returned by the Lyric Studio API. */

export interface Artist {
  id: number;
  name: string;
  image_url?: string;
  genius_id?: number;
  lyrics_set_count?: number;
  created_at: string;
}

export interface LyricsSet {
  id: number;
  artist_id: number;
  artist_name: string;
  album: string | null;
  image_url?: string;
  songs: SongLyric[] | string;
  max_songs: number;
  total_songs?: number;
  created_at: string;
}

export interface SongLyric {
  source?: 'genius' | 'hf-genius' | 'lrclib';
  title: string;
  lyrics: string;
  instrumental?: boolean;
  duration?: number;
  url?: string;
  album?: string;
  /** Enriched fields from a Training Studio export (absent on plain Genius fetches). */
  caption?: string;
  /** MM3 Structured Caption (Global Metadata / Vocal Details / Arrangement), when a MOSS run wrote one. */
  mm3Caption?: string;
  /** YuE2 planner caption (one sentence, fixed order), when a YuE2 caption run wrote one. */
  yue2Caption?: string;
  genre?: string;
  bpm?: number;
  key?: string;
  signature?: string;
  language?: string;
}

/** The audio-derived facts a sound profile carries. */
interface ProfileAudioEnrichment {
  bpmMin?: number;
  bpmMax?: number;
  durationMin?: number;
  durationMax?: number;
  keys?: string[];
  genres?: string[];
  signatures?: string[];
  captionExamples?: string[];
  mm3CaptionExamples?: string[];
  yue2CaptionExamples?: string[];
}

/** The metre summary a lyric profile carries. */
interface ProfileMeterStats {
  avg_syllables_per_line?: number;
  syllable_std_dev?: number;
  avg_words_per_line?: number;
}

/** The vocabulary summary a lyric profile carries. */
interface ProfileVocabularyStats {
  type_token_ratio?: number;
  total_words?: number;
  unique_words?: number;
  contraction_pct?: number;
}

/** The repetition summary a lyric profile carries. */
interface ProfileRepetitionStats {
  chorus_repetition_pct?: number;
  pattern?: string;
}

/** The rhyme-quality summary a lyric profile carries. */
interface ProfileRhymeQuality {
  perfect?: number;
  slant?: number;
  assonance?: number;
}

/** Every field a generated profile writes. */
interface ProfileData {
  style_caption?: string;
  instrumental?: boolean;
  themes?: string[];
  audio_enrichment?: ProfileAudioEnrichment;
  meter_stats?: ProfileMeterStats;
  vocabulary_stats?: ProfileVocabularyStats;
  repetition_stats?: ProfileRepetitionStats;
  rhyme_quality?: ProfileRhymeQuality;
  avg_verse_lines?: number;
  avg_chorus_lines?: number;
  common_subjects?: string | string[];
  song_subjects?: string | string[];
  subject_categories?: string | string[];
  rhyme_schemes?: string | string[];
  perspective?: string;
  raw_summary?: string;
  tone_and_mood?: string;
  vocabulary_notes?: string;
  structural_patterns?: string;
  narrative_techniques?: string;
  imagery_patterns?: string;
  signature_devices?: string;
  emotional_arc?: string;
}

export interface Profile {
  id: number;
  lyrics_set_id: number;
  provider: string;
  model: string;
  profile_data: ProfileData;
  created_at: string;
}

export interface Generation {
  id: number;
  profile_id: number;
  provider: string;
  model: string;
  lyrics: string;
  title?: string;
  subject?: string;
  caption?: string;
  /** MiniMax-Music3 Structured Caption — a second, differently-formatted
   *  caption used when the MM3 backend is active. Empty on generations written
   *  before this field existed; consumers fall back to `caption`. */
  caption_mm3?: string;
  /** YuE2 planner caption — ONE sentence in the fixed order language → genre →
   *  vocal → instruments → mood → production → BPM. Empty on older
   *  generations; the YuE2 backend then falls back to the dataset-track pick
   *  or `caption`. */
  caption_yue2?: string;
  bpm?: number;
  key?: string;
  duration?: number;
  parent_generation_id?: number;
  system_prompt?: string;
  user_prompt?: string;
  extra_instructions?: string;
  created_at: string;
  /** How many times audio has been generated from these lyrics. Permanent —
   *  deleting the audio does not clear it. 0 / undefined = never generated. */
  audio_generated_count?: number;
  first_generated_at?: string;
  /** How many rendered versions of these lyrics have been downloaded. Permanent,
   *  and counted per track rather than per click. 0 / undefined = none kept. */
  download_count?: number;
  first_downloaded_at?: string;
  // Context fields (from /generations/all and /lyrics-sets/:id/rendered-as)
  artist_id?: number;
  artist_name?: string;
  album?: string;
  /** The lyrics' own album. */
  lyrics_set_id?: number;
}

export interface AlbumPreset {
  id: number;
  lyrics_set_id: number;
  adapter_path?: string;
  adapter_scale?: number;
  adapter_group_scales?: { self_attn: number; cross_attn: number; mlp: number; cond_embed: number };
  reference_track_path?: string;
  audio_cover_strength?: number;
  /** Planner-LM adapter (song structure; local HOT-Step feature) */
  lm_adapter_path?: string;
  lm_adapter_scale?: number;
  /** MM3 LM adapter weights file, relative to the mm3-lm-adapters root — the
   *  reference the mm3LmAdapter backend param carries (2026-09-11). */
  mm3_adapter_path?: string;
  /** YuE2's two halves, absolute paths (2026-09-15). Two columns because YuE2
   *  is two experts and a stack needs both — the AR plans, the NAR renders. */
  yue2_ar_adapter_path?: string;
  yue2_nar_adapter_path?: string;
  created_at: string;
}

/** One MM3 adapter checkpoint as the Album Preset modal lists it. */
export interface Mm3PresetAdapter {
  file: string;
  name?: string;
  run: string;
  ckpt: string;
  step: number;
  trainedSteps?: number;
  dataset?: string;
  mtime: number;
}

export interface AudioGeneration {
  id: number;
  generation_id: number;
  hotstep_job_id: string;
  audio_url?: string;
  cover_url?: string;
  mastered_audio_url?: string;
  duration?: number;
  created_at: string;
}

export interface RecentSong {
  ag_id: number;
  hotstep_job_id: string;
  audio_url?: string;
  cover_url?: string;
  ag_created_at: string;
  generation_id: number;
  song_title: string;
  subject?: string;
  caption?: string;
  lyrics?: string;
  duration?: number;
  lyrics_set_id: number;
  album?: string;
  album_image?: string;
  artist_id: number;
  artist_name: string;
  artist_image?: string;
  mastered_audio_url?: string;
}
