// grouping.ts — what the catalogue shows before it draws anything: the section
// lists per family, the per-role explainer copy, and the two groupings (DiT by
// scale/quant, LM by parameter count) plus the YuE2 quant ladder.
//
// Split out of `ModelCatalogueTab.tsx`. None of it touches React: it is the
// reason a file can be one row instead of forty, and it is testable on its own.

import type { DownloadJob, RegistryFile } from '@/types';
import type { FamilyTab, RoleTab } from '../modelFamilies';

/** The four download actions every catalogue row takes, passed straight through
 *  from `ModelManagerModal`. */
export type CatalogueRowActions = {
  downloadJobs: DownloadJob[];
  onDownload: (fileId: string) => void;
  onCancel: (jobId: string) => void;
  onResume: (jobId: string) => void;
  onDelete: (filename: string) => void;
};

/** The job still worth showing on a row: finished and cancelled ones are not. */
export function activeJobFor(jobs: DownloadJob[], fileId: string): DownloadJob | undefined {
  return jobs.find(
    (j) => j.fileId === fileId && j.status !== 'completed' && j.status !== 'cancelled',
  );
}

/** Role sections shown under each family tab, in display order. */
export const FAMILY_SECTIONS: Record<FamilyTab, { id: RoleTab; label: string }[]> = {
  'as1.5': [
    { id: 'dit', label: 'DiT Models' },
    { id: 'lm', label: 'Language Models' },
    { id: 'embedding', label: 'Text Encoder' },
    { id: 'vae', label: 'VAE' },
    { id: 'pp-vae', label: 'PP-VAE' },
  ],
  mm3: [{ id: 'mm3', label: 'MiniMax-Music3' }],
  yue2: [{ id: 'yue2', label: 'YuE2' }],
  sa3: [{ id: 'stablestep', label: 'Stable Audio 3' }],
  heartmula: [{ id: 'heartmula', label: 'HeartMuLa' }],
  flash: [{ id: 'flash', label: 'ACE Music Flash' }],
  shared: [
    { id: 'supersep', label: 'Stem Separation' },
    { id: 'whisper', label: 'Whisper' },
    { id: 'moss', label: 'Captioning' },
    { id: 'muscriptor', label: 'MIDI Transcription' },
  ],
};

const DIT_INFO: Record<string, string> = {
  'Standard (2B)':
    'Standard 2-billion parameter DiT models. Seven variants with different speed/quality trade-offs. Turbo is the fastest (8 steps), SFT has best lyric adherence (32-50 steps), Base offers maximum creative range (60-100 steps).',
  'XL (4B)':
    'XL 4-billion parameter DiT models — double the parameters for richer, more detailed audio. Same variant structure as Standard but with noticeably better quality.',
  'XL Merges (Task Arithmetic)':
    'Custom blended XL models created by merging two parent checkpoints using task arithmetic. The λ value controls the blend ratio. These use base-mode scheduling (60-100 steps).',
  'MXFP4 (Blackwell Optimized)':
    'Microscaling FP4 quantised models — 3.7x compression with native FP4 Tensor Core acceleration on RTX 5000 series GPUs. On older GPUs, they still work via software fallback with the same quality and compression.',
};

export const ROLE_INFO: Record<string, string> = {
  lm: 'The Language Model generates audio codes and musical structure from your text prompt. Larger models (4B) produce better quality but use more VRAM. The 4B Q8 is recommended for most users.',
  embedding:
    'The text encoder (Qwen3 Embedding) converts your caption and lyrics into embeddings for the DiT. It is architecturally locked — all DiT models were trained with this exact encoder. You need exactly one.',
  vae: "The VAE (Variational Autoencoder) decodes the DiT's latent output into audio waveforms. The standard VAE is required for all generation. ScragVAE is a fine-tuned decoder with improved high-frequency response — it's a drop-in replacement.",
  'pp-vae':
    'The Post-Processing VAE performs a neural audio polish pass — running generated audio through an encode→decode round-trip to smooth artifacts and improve tonal coherence. Optional but recommended. Use F32 for best quality.',
  stablestep:
    'Stable Audio 3 refiner models for the StableStep post-processing feature. StableStep re-renders the instrumental through Stable Audio 3 to replace VAE fizz with real detail; vocals are split out, cleaned with PP-VAE, and remixed. The GGML backend uses four GGUF weights (~5.8 GB) and three tokenizer files. It runs on CUDA, Vulkan or CPU. Powered by Stability AI.',
  supersep:
    'Native GGML stem separation models for Cover Studio. BS-Roformer splits audio into six stems, Mel-Band RoFormer separates lead and backing vocals, and MDX23C isolates drum components. Install the model files for the separation stages you use.',
  whisper:
    'OpenAI Whisper models for transcribing actual sung lyrics with word-level timestamps. Enable Whisper Lyrics in Post-Processing to use.',
  moss: 'Local captioners — models that ANALYSE audio rather than generate it. They caption your own tracks in the Training Studio, writing what they actually hear instead of rewriting a text analysis. MOSS-Music-8B (Apache 2.0) emits the ACE-Step caption format and MM3 Structured Captions from a single pass. NVIDIA Music Flamingo is the stronger lyric transcriber: it fills missing lyrics with section tags in the Training Studio and captions or transcribes MM3 cover sources in Cover Studio; its weights are non-commercial, academic use only (NVIDIA OneWay Noncommercial License). For either model, pick one LM (Q8_0 recommended) plus its audio encoder, which is required and never quantised. Nothing else in the app depends on these.',
  mm3: 'MiniMax-Music3 — a separate generation backend with its own models: a language model plus a 5-way split flow stack (depth decoder, condition encoder, DiT, vocoder — the LM and DiT are the two you must pick; the rest default to auto). All required roles load together, needing ~24 GB of VRAM. Switch to it with the engine picker at the top of the sidebar. A LICENSE file is fetched alongside automatically once a GGUF finishes downloading.',
  yue2: 'YuE2 — a third generation backend: a language model plus a VAE decoder, producing 48 kHz stereo audio from a freeform style + lyrics prompt (no headed caption template). Pick the LM plus at least one VAE: Standard, Legacy, RS x3 or RS x3 v2 (two retrained decoders by Ruach Studio: cleaner highs, more VRAM), switching between installed VAEs in the model picker. Switch to YuE2 with the engine picker at the top of the sidebar. YuE2 is licensed CC BY-NC 4.0, but its authors have clarified that individuals — creators, musicians, researchers — may use the model and its outputs freely, including commercially; only companies need a commercial licence (gezhang@umich.edu). A LICENSE file is fetched alongside automatically once a GGUF finishes downloading.',
  // mm3Trt is NOT here — unlike every other entry in this record, it's new
  // text (the reviewer flagged it for i18n), so it's translated at its one
  // call site via t('models.mm3Trt.info') instead of joining this
  // not-yet-translated table.
};

export const STABLESTEP_LICENSE_TEXT =
  "These weights are derived from Stability AI's Stable Audio 3 and are licensed under the " +
  'Stability AI Community License (free for individuals and organizations under $1M annual ' +
  'revenue; commercial use above that requires a license from Stability AI).';

export interface ModelGroup {
  name: string;
  info?: string;
  files: RegistryFile[];
}

/**
 * DiT models split four ways: Standard, XL, XL merges and MXFP4. The split is
 * by registry shape (`scale`, `variant` prefix, `quant`), not by name, so a new
 * checkpoint lands in the right group without a UI change.
 */
export function groupDitFiles(files: RegistryFile[]): ModelGroup[] {
  const ditFiles = files.filter((f) => f.role === 'dit');

  const standard = ditFiles.filter((f) => f.scale === 'standard' && f.quant !== 'MXFP4');
  const xl = ditFiles.filter(
    (f) => f.scale === 'xl' && !f.variant?.startsWith('merge-') && f.quant !== 'MXFP4',
  );
  const xlMerges = ditFiles.filter(
    (f) => f.scale === 'xl' && f.variant?.startsWith('merge-') && f.quant !== 'MXFP4',
  );
  const mxfp4 = ditFiles.filter((f) => f.quant === 'MXFP4');

  const groups: ModelGroup[] = [];
  if (standard.length)
    groups.push({ name: 'Standard (2B)', info: DIT_INFO['Standard (2B)'], files: standard });
  if (xl.length) groups.push({ name: 'XL (4B)', info: DIT_INFO['XL (4B)'], files: xl });
  if (xlMerges.length)
    groups.push({
      name: 'XL Merges (Task Arithmetic)',
      info: DIT_INFO['XL Merges (Task Arithmetic)'],
      files: xlMerges,
    });
  if (mxfp4.length)
    groups.push({
      name: 'MXFP4 (Blackwell Optimized)',
      info: DIT_INFO['MXFP4 (Blackwell Optimized)'],
      files: mxfp4,
    });
  return groups;
}

/** LMs grouped by parameter count, largest first. */
export function groupLmFiles(files: RegistryFile[]): ModelGroup[] {
  const lmFiles = files.filter((f) => f.role === 'lm');
  const sizes = ['4B', '1.7B', '0.6B'];
  return sizes
    .map((s) => ({
      name: `${s} Parameters`,
      files: lmFiles.filter((f) => f.variant === s),
    }))
    .filter((g) => g.files.length > 0);
}

// ── YuE2 quant ladder ─────────────────────────────────────────
//
// The registry only ships a BF16 LM today — the quant ladder entries land in
// a later step. Grouping is data-driven from role 'yue2' files by quant so
// each new quant just appears here once its registry entry exists, with no
// UI change required.

const YUE2_QUANT_ORDER = [
  'BF16',
  'Q8_0',
  'Q6_K',
  'Q5_K_M',
  'Q4_K_M-imat',
  'Q4_K_S-imat',
  'Q3_K_M-imat',
  'NVFP4',
  'MXFP4',
];

export const YUE2_QUANT_NOTES: Record<string, string> = {
  BF16: 'Reference precision — the source weights, no quantisation.',
  Q8_0: 'Near-lossless — indistinguishable from BF16 in practice, about half the size.',
  Q6_K: 'Close to source quality with a real size saving.',
  Q5_K_M: 'Close to source quality with a real size saving, smaller than Q6_K.',
  'Q4_K_M-imat':
    'Imatrix-guided — importance-weighted rounding keeps quality up at a noticeably smaller size.',
  'Q4_K_S-imat':
    'Imatrix-guided — importance-weighted rounding keeps quality up at a noticeably smaller size.',
  'Q3_K_M-imat': 'Imatrix-guided — the smallest quant considered usable.',
  NVFP4: 'Experimental — scores below the k-quants above in testing so far.',
  MXFP4: 'Experimental — scores below the k-quants above in testing so far.',
};

/** Quant names in ladder order; anything unknown sorts after, alphabetically. */
export function sortByQuantOrder(quants: string[]): string[] {
  return [...quants].sort((a, b) => {
    const ia = YUE2_QUANT_ORDER.indexOf(a);
    const ib = YUE2_QUANT_ORDER.indexOf(b);
    if (ia === -1 && ib === -1) return a.localeCompare(b);
    if (ia === -1) return 1;
    if (ib === -1) return -1;
    return ia - ib;
  });
}
