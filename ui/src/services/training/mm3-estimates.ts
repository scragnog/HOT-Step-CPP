// mm3-estimates.ts — pure VRAM arithmetic for the MM3 trainer. Every
// coefficient arrives from the server's measurement; nothing is hard-coded.
import type { Mm3VramModel } from './mm3-types';

/** Whether `m.flash` carries a real measurement. False for any server that
 *  has not fitted one yet — the card should show a "pending measurement"
 *  caveat next to the estimate rather than presenting it as calibrated. */
export function mm3FlashVramCalibrated(m: Mm3VramModel): boolean {
  return !!m.flash;
}

/** Peak VRAM in MB. The coefficients come from the server, which fitted them to
 *  measured configurations; this is only the arithmetic. */
/** Extra peak from a frozen KV prefix, MB. Linear, which is the whole point:
 *  the quadratic term above is the backward retaining attention scores, and a
 *  prefix has no backward. Mirrors estimateMm3PrefixMb server-side. */
export function estimateMm3PrefixMb(
  prefixFrames: number,
  maxFrames: number,
  m: Mm3VramModel,
  chunk = 256,
): number {
  if (!(prefixFrames > 0) || !m.prefixMbPerColumn) return 0;
  const qMax = m.promptTokens + prefixFrames;
  const sMax = m.promptTokens + maxFrames + 1; // +1: the window's lead frame
  const w = Math.max(sMax, chunk);
  const mask = ((qMax + w) * w * 4) / 1048576;
  return Math.round(m.prefixMbPerColumn * (qMax + sMax + chunk) + mask);
}

export function estimateMm3PeakMb(
  baseBytes: number,
  rank: number,
  maxFrames: number,
  m: Mm3VramModel,
  optimizer: 'muon' | 'adamw' | 'prodigy' = 'adamw',
  prefixFrames = 0,
  prefixChunk = 256,
  attn: 'exact' | 'flash' = 'exact',
): number {
  const loaded = baseBytes / 1048576 + m.loadedOverheadMb;
  const S = m.promptTokens + Math.max(0, maxFrames);
  // The S term is QUADRATIC — the backward retains [S, S, heads] attention
  // scores for the live checkpoint segment. Older coefficients had only the
  // linear part, which was exact around S ~ 2642 and 6 GB low at S ~ 5238.
  // Muon one momentum buffer, AdamW two, Prodigy four (m, v, s, x0). Each extra
  // buffer is one adamwPerRankMb. Measured at rank 128: 14.2 / 17.5 / 20.2 GB.
  const extraBuffers = optimizer === 'adamw' ? 1 : optimizer === 'prodigy' ? 3 : 0;
  const perRank = m.perRankMb + extraBuffers * (m.adamwPerRankMb ?? 0);
  // 'flash' with no calibrated m.flash falls back to the exact-mode term —
  // see MM3_VRAM_MODEL.flash server-side. Never invent a saving.
  if (attn === 'flash' && m.flash) {
    // Calibrated flash curve (2026-09-11): linear in S on its own floor. Mirrors the server.
    const lin = (m.flash.perTokenMb ?? m.perTokenMb) * S;
    return Math.round(
      loaded +
        perRank * rank +
        lin +
        m.flash.perTokenSqMb * S * S +
        m.constMb +
        (m.flash.constMb ?? 0) +
        estimateMm3PrefixMb(prefixFrames, maxFrames, m, prefixChunk),
    );
  }
  const sq = (m.perTokenSqMb ?? 0) * S * S;
  return Math.round(
    loaded +
      perRank * rank +
      m.perTokenMb * S +
      sq +
      m.constMb +
      estimateMm3PrefixMb(prefixFrames, maxFrames, m, prefixChunk),
  );
}
