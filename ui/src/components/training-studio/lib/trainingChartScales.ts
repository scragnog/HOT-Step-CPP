import { PAD_B, PAD_T, VB } from '@/components/training-studio/lib/chartPrimitives';
import type { Metric } from '@/components/training-studio/lib/trainingChartMetrics';
import { clamp01 } from '@/utils/format/clamp';

interface Args {
  metrics: Metric[];
  target: number;
  klTarget: number;
  hasTarget: boolean;
  xFor: (x: number) => number;
}

export function buildChartScales({ metrics, target, klTarget, hasTarget, xFor }: Args) {
  // ── per-metric scales ─────────────────────────────────────────────────
  // Each metric is normalised by its OWN extremes, which is the whole point:
  // a learning rate of 1.5e-4 and a loss of 5.0 both fill the band.
  const scales = new Map<string, { lo: number; hi: number }>();
  for (const m of metrics) {
    if (m.axis) continue;
    const vs = m.raw.concat(m.trend).map((p) => p.v);
    let lo = Math.min(...vs);
    let hi = Math.max(...vs);
    // The target belongs to the loss axis, or it is a line at an arbitrary
    // height pretending to mean something.
    if (hasTarget && (m.key === 'loss' || m.key === 'epochLoss')) {
      lo = Math.min(lo, target);
      hi = Math.max(hi, target);
    }
    if (klTarget > 0 && m.key === 'arKl') {
      lo = Math.min(lo, klTarget);
      hi = Math.max(hi, klTarget);
    }
    const span = hi - lo;
    if (span > 0) {
      lo -= span * 0.08;
      hi += span * 0.08;
    } else {
      lo -= 0.5;
      hi += 0.5;
    }
    scales.set(m.key, { lo, hi });
  }
  const axisOf = new Map(metrics.filter((m) => m.axis).map((m) => [m.key, m.axis!]));
  const yIn = (key: string, v: number): number => {
    const s = scales.get(axisOf.get(key) ?? key)!;
    const f = (v - s.lo) / (s.hi - s.lo);
    return VB - PAD_B - clamp01(f) * (VB - PAD_T - PAD_B);
  };
  /** The value a tick level shows on a given axis. */
  const valueAt = (key: string, frac: number): number => {
    const s = scales.get(key)!;
    return s.lo + frac * (s.hi - s.lo);
  };
  const yAtFrac = (frac: number) => VB - PAD_B - frac * (VB - PAD_T - PAD_B);

  const line = (key: string, pts: Array<{ x: number; v: number }>) =>
    pts.map((p) => `${xFor(p.x).toFixed(2)},${yIn(key, p.v).toFixed(2)}`).join(' ');

  return { yIn, valueAt, yAtFrac, line };
}
