// hostMemory.ts — how much memory this machine can actually hand to a model load.
//
// The generation preflights already answer "does this fit in VRAM" by asking the
// engine. Host RAM is the other half, and it has no engine to ask: a GGUF is
// mapped and its resident pages come out of system memory, so a machine that is
// already short will swap or lose the load. WSL is where that hurts most — a
// 30 GB session there was killed by memory exhaustion, not by a bug.
//
// Linux gets the honest number: MemAvailable already counts reclaimable page
// cache, so it is what a new allocation can really take. macOS and Windows have
// no equivalent and fall back to `os.freemem()`, which under-reports (it ignores
// reclaimable cache) and is therefore the safe direction for an admission check.

import fs from 'node:fs';
import os from 'node:os';

export interface HostMemory {
  /** Bytes a new allocation can take. */
  availableBytes: number;
  totalBytes: number;
  /** Where the number came from; `os` means an estimate, not MemAvailable. */
  source: 'meminfo' | 'os';
}

/** `MemAvailable` from /proc/meminfo, in bytes; null when the line is absent. */
export function parseMemAvailable(meminfo: string): number | null {
  const hit = /^MemAvailable:\s+(\d+)\s*kB/m.exec(meminfo);
  return hit ? Number(hit[1]) * 1024 : null;
}

/** Available host memory now. Every dependency is injectable so this is testable. */
export function readHostMemory(
  deps: {
    readMeminfo?: () => string;
    platform?: NodeJS.Platform;
    freemem?: () => number;
    totalmem?: () => number;
  } = {},
): HostMemory {
  const {
    readMeminfo = () => fs.readFileSync('/proc/meminfo', 'utf8'),
    platform = process.platform,
    freemem = os.freemem,
    totalmem = os.totalmem,
  } = deps;

  if (platform === 'linux') {
    try {
      const available = parseMemAvailable(readMeminfo());
      if (available !== null) {
        return { availableBytes: available, totalBytes: totalmem(), source: 'meminfo' };
      }
    } catch {
      // No procfs (container, exotic mount): fall through to the estimate.
    }
  }
  return { availableBytes: freemem(), totalBytes: totalmem(), source: 'os' };
}
