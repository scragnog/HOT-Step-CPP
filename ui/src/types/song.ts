import type { GenerationParams } from './generation';

/** Song stored in the library */
/** A backend's render stamp or wire request. These blobs are the engine's own
 *  JSON, so only the fields the details panel reads are declared; everything
 *  else stays `unknown` and is formatted, never computed. */
interface EngineSnapshot {
  [key: string]: unknown;
}

interface Yue2Snapshot extends EngineSnapshot {
  abc_supplied?: boolean;
  abc_planned?: boolean;
  score_health?: {
    verdict?: string;
    reason?: string;
    bars?: number;
    vocalShare?: number;
    tempo?: number;
    meter?: string;
    legibility?: { flags?: string[] };
  };
  auto_replan?: {
    attempts?: Array<{ verdict?: string; reason?: string; flags?: string[] }>;
    clean?: boolean;
  };
  stage_end_reasons?: Record<string, string>;
}

interface Yue2Request extends EngineSnapshot {
  cot?: string;
  abc?: string;
  ode_method?: string;
  scheduler?: string;
  ode_steps?: number;
  seed?: number | string;
  noise_seed?: number | string;
}

interface Yue2AdapterHalf {
  path?: string;
  trigger?: string;
  scales?: Record<string, number>;
}

interface Yue2CoverSnapshot extends EngineSnapshot {
  sourceKind?: string;
  sourceLabel?: string;
  sourceId?: string;
  voices?: string;
  keepChords?: boolean;
  tempo?: number | string;
  key?: string;
  keyShift?: number;
  cfgScale?: unknown;
}

interface Sa3Request extends EngineSnapshot {
  adapters?: Array<{ name?: string; scale?: number }>;
}

interface HeartmulaResult extends EngineSnapshot {
  pick?: {
    variant?: string;
    global?: string;
    local?: string;
    flow?: string;
    scalar_decoder?: string;
    adapter?: string;
  };
  seed?: unknown;
  noise_seed?: unknown;
}

interface HeartmulaRequest extends EngineSnapshot {
  variant?: string;
  seed?: unknown;
  noise_seed?: unknown;
  adapter?: unknown;
}

interface Mm3ForcePattern extends EngineSnapshot {
  prefixSeconds?: unknown;
  anchorEvery?: unknown;
  pinnedRanges?: number[][];
  invert?: unknown;
}

/** What a song stores in `generation_params`: the shared request contract as it
 *  was at submit time, **plus** the legacy and backend-specific keys that only
 *  ever exist in a stored snapshot. The flat backend keys stay `unknown` on
 *  purpose: the details panel formats them and never does arithmetic on them.
 *  This is why a song's params are not simply `GenerationParams`: a stored row
 *  can carry any of the spellings above. */
export type SongParams = Partial<GenerationParams> & {
  adapter?: string;
  adapterScale?: number;
  album?: string;
  artistName?: string;
  baseSeed?: number | string;
  dcwLowScaler?: number;
  sourceArtist?: string;
  heartmulaRequest?: HeartmulaRequest;
  heartmulaResult?: HeartmulaResult;
  mm3?: EngineSnapshot;
  mm3Request?: EngineSnapshot;
  mm3ForcePattern?: Mm3ForcePattern;
  mm3A2aHold?: unknown;
  mm3A2aSourceSeconds?: unknown;
  mm3A2aStrength?: unknown;
  mm3ArSeed?: unknown;
  mm3BaseSeed?: unknown;
  mm3BlendAmount?: unknown;
  mm3CoverMode?: unknown;
  mm3CoverPlank?: unknown;
  mm3ForceBias?: unknown;
  mm3GuideK?: unknown;
  mm3GuideProduct?: unknown;
  mm3GuideScale?: unknown;
  mm3GuideSeconds?: unknown;
  mm3GuideStateFix?: unknown;
  mm3LmAdapter?: unknown;
  mm3LmAdapterMode?: unknown;
  mm3LmAdapterScale?: unknown;
  mm3LmAdapterScaleAttn?: unknown;
  mm3LmAdapterScaleMlp?: unknown;
  mm3PlankLaunderCaption?: unknown;
  mm3PlankLaunderModels?: unknown;
  mm3PlankLaunderSeed?: unknown;
  mm3PlankLaunderSteps?: unknown;
  mm3PlankLaundered?: unknown;
  mm3PlankPath?: unknown;
  mm3PlankSemanticOnly?: unknown;
  mm3PlankTrimSeconds?: unknown;
  mm3Steps?: unknown;
  mm3Take?: unknown;
  mm3Takes?: unknown;
  sa3?: EngineSnapshot;
  sa3Request?: Sa3Request;
  yue2?: Yue2Snapshot;
  yue2Request?: Yue2Request;
  yue2Adapters?: { nar?: Yue2AdapterHalf; ar?: Yue2AdapterHalf };
  yue2AutoReplan?: boolean;
  /** Some rows store the build session id, newer ones the whole session. */
  yue2Build?: string | { session?: string };
  yue2CfgScale?: unknown;
  yue2Cot?: unknown;
  yue2Cover?: Yue2CoverSnapshot;
  yue2CoverDrift?: unknown;
  yue2NarCacheRatio?: unknown;
  yue2NarScheduler?: unknown;
  yue2NarSolver?: unknown;
  yue2NoiseSeed?: number | string;
  yue2OdeSteps?: unknown;
  yue2ScoreOrigin?: string;
  yue2VaeVariant?: unknown;
  yue2Variations?: unknown;
};

export interface Song {
  id: string;
  title: string;
  lyrics: string;
  style: string;
  caption: string;
  // Audio URL — components use audioUrl, DB uses audio_url
  audioUrl: string;
  audio_url?: string;
  // Cover URL
  coverUrl?: string;
  cover_url?: string;
  // Duration — can be number (seconds) or formatted string
  duration: string | number;
  bpm?: number;
  key_scale?: string;
  time_signature?: string;
  tags: string[];
  artistName?: string;
  is_public?: boolean;
  isPublic?: boolean;
  dit_model?: string;
  // Generation params: the DB column is a JSON string, which normalizeSong()
  // parses into the camelCase object. Read them through songParams()
  // (utils/songs/params.ts) instead of guessing which spelling is populated.
  generation_params?: string | Record<string, unknown>;
  generationParams?: SongParams;
  // User-edited embed-tag overrides (JSON string: { artist, album, year, comment }) (#60)
  metadata_overrides?: string;
  created_at?: string;
  createdAt?: Date | string;
  // UI state
  isGenerating?: boolean;
  // Mastered version
  masteredAudioUrl?: string;
  mastered_audio_url?: string;
  // No-adapter reference render (bare-DiT low-step output, no post-processing)
  noAdapterAudioUrl?: string;
  noadapter_audio_url?: string;
  kickStemUrl?: string;
  kick_stem_url?: string;
  snareStemUrl?: string;
  snare_stem_url?: string;
  hihatStemUrl?: string;
  hihat_stem_url?: string;
  discoDataUrl?: string;
  disco_data_url?: string;
  // Latent file
  latentUrl?: string;
  latent_url?: string;
  // Quality scores (JSON blob from DB)
  quality_scores?: string;
  // Cover art subject — custom prompt stored for "Regenerate Cover"
  cover_art_subject?: string;
  // Generation backend that produced this song ('ace', future: 'minimax-m3', ...)
  backend?: string;
  /** LIVE RENDER, not a saved row. A synthetic Song stood up by App.tsx while a
   *  MiniMax-Music3 stream is in flight, so the track appears in the generations
   *  grid and is playable the moment its first window lands. It carries no
   *  audioUrl — playback goes through mm3StreamStore — and it is replaced by the
   *  real row the instant the render is saved. */
  streamJobId?: string;
  /** Which take of that render this card is. An ensemble streams several
   *  different songs from one job, all buffering at once — selecting a card
   *  points the player at ITS take. 0 (or absent) for an ordinary render. */
  streamTake?: number;
}

/** Normalized recent song returned by /api/songs/recent — unified across all modes */
export interface UnifiedRecentSong {
  id: string;
  title: string;
  audio_url: string;
  mastered_audio_url: string;
  noadapter_audio_url?: string;
  latent_url: string;
  cover_url: string;
  duration: number;
  lyrics: string;
  caption: string;
  style: string;
  bpm: number;
  key_scale: string;
  source: string; // 'create' | 'lyric-studio' | 'cover-studio'
  created_at: string;
  artist_name: string;
  artist_image: string;
  album: string;
  generation_id: number | null;
}

/** Generation job status from the server */
export interface GenerationJob {
  jobId: string;
  status:
    'pending' | 'lm_running' | 'synth_running' | 'saving' | 'succeeded' | 'failed' | 'cancelled';
  stage?: string;
  progress?: number;
  result?: {
    audioUrls: string[];
    songIds: string[];
    bpm?: number;
    duration?: number;
    keyScale?: string;
    timeSignature?: string;
    masteredAudioUrl?: string;
    noAdapterAudioUrl?: string;
    /** Per-track, index-aligned with audioUrls. The scalars above are only ever
     *  track 0's, so a multi-take render needs these to give each take its own
     *  master / reference / length. '' or 0 = that track has none. */
    masteredAudioUrls?: string[];
    noAdapterAudioUrls?: string[];
    durations?: number[];
  };
  error?: string;
  /** MiniMax-Music3 live audio: true once the engine has confirmed it will
   *  serve this job on GET /api/generate/mm3/stream/:jobId. Absent on every
   *  other backend, and on any MM3 render that did not ask for streaming. */
  /** YuE2 queue coalescing: the jobs this one rendered with, lead first. */
  /** kind 'lm': ACE jobs that shared one LM pass and rendered one by one. */
  batch?: { lead: string; members: string[]; kind?: string } | null;
  mm3_streaming?: boolean;
  /** True when windows render while the planner runs (audio in seconds); false
   *  when the engine fell back to dispatching them after planning; null until
   *  it has decided. */
  mm3_interleaved?: boolean | null;
  /** Resolved render length in seconds — known before the first window exists,
   *  so a streaming card can show real progress rather than a spinner. */
  mm3_duration?: number | null;
  /** Ensemble takes this render is producing — the count the ENGINE accepted,
   *  so it is how many queue entries, cards and streams belong on screen.
   *  Present from the moment the engine has the job, i.e. long before any
   *  audio. 1 (or absent) is an ordinary render. */
  mm3_takes?: number | null;
  /** Each take's seed as a DECIMAL STRING. Strings because these are uint64:
   *  18226392072674864222 and its successors all collapse onto one float64,
   *  so a numeric seed cannot tell three takes apart. */
  mm3_take_seeds?: string[] | null;
  /** "Require natural ending" outcome. Null while the render is running (the
   *  count is only knowable once the engine has finished dropping candidates)
   *  and null entirely when the toggle was off. `dropped > 0` is why a render
   *  that planned three candidates produced fewer songs. */
  mm3_ending?: {
    planned: number;
    rendered: number;
    dropped: number;
    rounds: number;
  } | null;
}
