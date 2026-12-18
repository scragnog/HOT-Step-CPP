// sampleGridColumns.ts — the review grid's columns and their storage.
//
// Split out of SampleGrid: the column table, the two persisted preference keys
// and the visibility defaults change together, and none of them needs the
// component.

import { readJson, writeJson } from '@/utils/storage/storageJson';

type SampleColAlign = 'left' | 'center' | 'right';
/** This grid's column: `labelKey` is translated at render, where the library
 *  table's `ColDef` carries an already-written `label`. */
export interface SampleColDef {
  id: string;
  labelKey: string;
  defaultW: number;
  minW: number;
  align: SampleColAlign;
  resizable: boolean;
  defaultHidden?: boolean;
}

/** §5.4 grid spec. `spacer` absorbs leftover width so `actions` hugs the right. */
export const BASE_COLS: SampleColDef[] = [
  { id: 'select',       labelKey: '',                                 defaultW: 32,  minW: 32,  align: 'left',   resizable: false },
  { id: 'status',       labelKey: 'trainingStudio.grid.status',       defaultW: 90,  minW: 60,  align: 'left',   resizable: true },
  { id: 'filename',     labelKey: 'trainingStudio.grid.file',         defaultW: 240, minW: 90,  align: 'left',   resizable: true },
  { id: 'duration',     labelKey: 'trainingStudio.grid.duration',     defaultW: 64,  minW: 44,  align: 'left',   resizable: true },
  { id: 'caption',      labelKey: 'trainingStudio.grid.caption',      defaultW: 360, minW: 120, align: 'left',   resizable: true },
  { id: 'genre',        labelKey: 'trainingStudio.grid.genre',        defaultW: 140, minW: 60,  align: 'left',   resizable: true },
  { id: 'bpm',          labelKey: 'trainingStudio.grid.bpm',          defaultW: 150, minW: 125, align: 'left',   resizable: true },
  { id: 'key',          labelKey: 'trainingStudio.grid.key',          defaultW: 110, minW: 50,  align: 'left',   resizable: true },
  { id: 'signature',    labelKey: 'trainingStudio.grid.signature',    defaultW: 60,  minW: 44,  align: 'left',   resizable: true },
  { id: 'language',     labelKey: 'trainingStudio.grid.language',     defaultW: 60,  minW: 44,  align: 'left',   resizable: true },
  { id: 'instrumental', labelKey: 'trainingStudio.grid.instrumental', defaultW: 56,  minW: 44,  align: 'center', resizable: true },
  { id: 'lyrics',       labelKey: 'trainingStudio.grid.lyrics',       defaultW: 200, minW: 80,  align: 'left',   resizable: true },
  { id: 'tag',          labelKey: 'trainingStudio.grid.tag',          defaultW: 120, minW: 60,  align: 'left',   resizable: true },
  { id: 'repeat',       labelKey: 'trainingStudio.grid.repeat',       defaultW: 48,  minW: 40,  align: 'left',   resizable: true, defaultHidden: true },
  { id: 'exclude',      labelKey: 'trainingStudio.grid.exclude',      defaultW: 40,  minW: 40,  align: 'center', resizable: false },
  { id: 'spacer',       labelKey: '',                                 defaultW: 0,   minW: 0,   align: 'left',   resizable: false },
  { id: 'actions',      labelKey: '',                                 defaultW: 88,  minW: 88,  align: 'right',  resizable: false },
];

export const MANDATORY_COLS = new Set(['select', 'status', 'filename', 'spacer', 'actions']);

const WIDTHS_KEY = 'hs-training-colWidths';
const VIS_KEY = 'hs-training-colVisibility';
/** Above this many rows the grid opens on the unlabeled-first filtered view. */
export const BIG_GRID_ROWS = 800;

export const loadColWidths = (): Record<string, number> => readJson(WIDTHS_KEY, {});
export const saveColWidths = (w: Record<string, number>) => void writeJson(WIDTHS_KEY, w);
export const loadColVisibility = (): Record<string, boolean> => readJson(VIS_KEY, {});
export const saveColVisibility = (v: Record<string, boolean>) => void writeJson(VIS_KEY, v);
export function colDefaultVisible(id: string): boolean {
  if (MANDATORY_COLS.has(id)) return true;
  return !BASE_COLS.find(c => c.id === id)?.defaultHidden;
}
