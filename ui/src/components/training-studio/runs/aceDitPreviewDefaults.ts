// aceDitPreviewDefaults.ts — the starting values for ACE-Step DiT checkpoint
// previews. Kept beside (not inside) AceDitPreviews.tsx so that file only
// exports components (fast refresh).
import type { AceDitPreviewOptions } from '@/services/trainingApi';

export const ACE_DIT_PREVIEW_DEFAULTS: AceDitPreviewOptions = {
  enabled: true,
  everySteps: 200,
  takes: 1,
  seconds: 120,
  seed: 424242,
  parallel: true,
  baseline: true,
};
