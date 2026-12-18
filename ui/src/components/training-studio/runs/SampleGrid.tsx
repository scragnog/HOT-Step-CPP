// SampleGrid.tsx — the review table
//
// Derived from the SongTable pattern in components/library/SongList.tsx:
// SampleColDef list, <colgroup> + tableLayout:'fixed', drag-resize handles, a
// right-pinned sticky actions column, a columns-visibility dropdown and
// localStorage persistence (keys are training-specific).
//
// No virtualisation in v1 — the scan is capped at 5000 files, and above 800
// rows the grid defaults to the unlabeled-first filtered view.

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { CheckSquare, Columns3, RefreshCw, Square, X } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { sampleAudioUrl, type TrainingSample } from '@/services/trainingApi';
import { startDragResize } from '@/utils/dragResize';
import { mergedSample, useTrainingStore } from '@/stores/trainingStore';
import { useTrainingCapabilities } from '@/queries/training-data/hooks';
import { toast } from 'react-toastify';
import { SampleRow } from './SampleRow';
import { SampleDrawer } from './SampleDrawer';
import { CaptionReplace } from '@/components/training-studio/CaptionReplace';
import {
  BASE_COLS,
  BIG_GRID_ROWS,
  MANDATORY_COLS,
  colDefaultVisible,
  loadColVisibility,
  loadColWidths,
  saveColVisibility,
  saveColWidths,
} from './sampleGridColumns';
export type { SampleColDef } from './sampleGridColumns';
import { toastError } from '@/utils/toast';

type RowFilter = 'all' | 'unlabeled';

export const SampleGrid: React.FC = () => {
  const { t } = useTranslation();
  const datasetId = useTrainingStore(s => s.selectedDatasetId);
  const worker = useTrainingStore(s => s.trainingWorker);
  // The replace dialog and the scope it was opened in are one state: switching
  // dataset or worker closes it during render, so a dialog opened in the new
  // scope is unaffected.
  const [replace, setReplace] = useState({ open: false, datasetId, worker });
  if (replace.datasetId !== datasetId || replace.worker !== worker) {
    setReplace({ open: false, datasetId, worker });
  }
  const replaceOpen = replace.open;
  const setReplaceOpen = (open: boolean) => setReplace((r) => ({ ...r, open }));
  const samplesById = useTrainingStore(s => s.samplesById);
  const sampleOrder = useTrainingStore(s => s.sampleOrder);
  const pendingEdits = useTrainingStore(s => s.pendingEdits);
  const savingSampleIds = useTrainingStore(s => s.savingSampleIds);
  const saveError = useTrainingStore(s => s.saveError);
  const clearSaveError = useTrainingStore(s => s.clearSaveError);
  // A failed save shows on the app's toast stack; the row stays marked until it closes.
  useEffect(() => {
    if (!saveError) return;
    const id = toastError(t('trainingStudio.grid.saveFailed', { message: saveError.message }), {
      // Only clear the error this toast was for; a newer one keeps its own toast.
      onClose: () => { if (useTrainingStore.getState().saveError === saveError) clearSaveError(); },
    });
    return () => toast.dismiss(id);
  }, [saveError, clearSaveError, t]);
  const selectedSampleIds = useTrainingStore(s => s.selectedSampleIds);
  const toggleSampleSelected = useTrainingStore(s => s.toggleSampleSelected);
  const setSelectedSampleIds = useTrainingStore(s => s.setSelectedSampleIds);
  const clearSelection = useTrainingStore(s => s.clearSelection);
  const openSampleId = useTrainingStore(s => s.openSampleId);
  const setOpenSampleId = useTrainingStore(s => s.setOpenSampleId);
  const bulkSet = useTrainingStore(s => s.bulkSet);
  const rescan = useTrainingStore(s => s.rescan);
  const startLabel = useTrainingStore(s => s.startLabel);
  const startGenius = useTrainingStore(s => s.startGenius);
  const startCaption = useTrainingStore(s => s.startCaption);
  const { data: caps } = useTrainingCapabilities();

  const [colVisible, setColVisible] = useState<Record<string, boolean>>(() => loadColVisibility());
  const [colMenuOpen, setColMenuOpen] = useState(false);
  const [colWidths, setColWidths] = useState<Record<string, number>>(() => {
    const saved = loadColWidths();
    const merged: Record<string, number> = {};
    for (const c of BASE_COLS) merged[c.id] = saved[c.id] ?? c.defaultW;
    return merged;
  });
  const [filter, setFilter] = useState<RowFilter>('all');
  const [previewId, setPreviewId] = useState<string | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);

  // Big folders open filtered so the un-virtualised table stays responsive.
  // Once per dataset, on the first render that has rows; the marker is state so
  // the decision is visible to the render that acts on it.
  const [bigGridApplied, setBigGridApplied] = useState<string | null>(null);
  if (datasetId && bigGridApplied !== datasetId && sampleOrder.length > 0) {
    setBigGridApplied(datasetId);
    if (sampleOrder.length > BIG_GRID_ROWS) setFilter('unlabeled');
  }

  const isColVisible = useCallback(
    (id: string) => MANDATORY_COLS.has(id) || (colVisible[id] ?? colDefaultVisible(id)),
    [colVisible],
  );

  const toggleCol = (id: string) => setColVisible(prev => {
    const cur = prev[id] ?? colDefaultVisible(id);
    const next = { ...prev, [id]: !cur };
    saveColVisibility(next);
    return next;
  });

  const columns = useMemo(() => BASE_COLS.filter(c => isColVisible(c.id)), [isColVisible]);
  const toggleableCols = useMemo(() => BASE_COLS.filter(c => !MANDATORY_COLS.has(c.id) && c.labelKey), []);

  const getW = (id: string) => colWidths[id] ?? BASE_COLS.find(c => c.id === id)?.defaultW ?? 80;
  const totalW = columns.reduce((s, c) => s + (c.id === 'spacer' ? 0 : getW(c.id)), 0);

  const handleResizeStart = useCallback((e: React.MouseEvent, colId: string, minW: number) => {
    const startW = colWidths[colId] ?? BASE_COLS.find(c => c.id === colId)?.defaultW ?? 80;
    startDragResize(e, 'x', startW, width => setColWidths(prev => {
      const next = { ...prev, [colId]: width };
      saveColWidths(next);
      return next;
    }), minW, Number.POSITIVE_INFINITY);
  }, [colWidths]);

  // Rows: server truth + optimistic edits, in display order.
  const rows = useMemo(() => {
    const list: TrainingSample[] = [];
    for (const id of sampleOrder) {
      const merged = mergedSample(samplesById[id], pendingEdits[id]);
      if (merged) list.push(merged);
    }
    return list;
  }, [sampleOrder, samplesById, pendingEdits]);

  const visibleRows = useMemo(
    () => (filter === 'unlabeled' ? rows.filter(r => r.labelStatus !== 'labeled') : rows),
    [rows, filter],
  );

  // Audio preview lives here, deliberately outside the global playback store —
  // these are files on disk, not library songs.
  useEffect(() => {
    if (!audioRef.current) return;
    if (previewId) { audioRef.current.play().catch(() => setPreviewId(null)); }
    else { audioRef.current.pause(); }
  }, [previewId]);

  const selCount = selectedSampleIds.size;
  const allVisibleSelected = visibleRows.length > 0 && visibleRows.every(r => selectedSampleIds.has(r.sampleId));

  const bulkBtn = 'px-2.5 py-1 rounded-lg text-[11px] font-semibold bg-zinc-100 dark:bg-white/5 border border-zinc-200 dark:border-white/10 text-zinc-700 dark:text-zinc-300 hover:bg-zinc-200 dark:hover:bg-white/10 transition-colors';

  return (
    <div className="flex flex-col gap-2">
      {/* Toolbar */}
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <div className="flex items-center gap-2">
          <div className="relative">
            <button
              onClick={() => setColMenuOpen(o => !o)}
              className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border border-zinc-200 dark:border-white/10 text-xs text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300 hover:bg-black/5 dark:hover:bg-white/5 transition-colors"
            >
              <Columns3 size={13} /> {t('trainingStudio.grid.columns')}
            </button>
            {colMenuOpen && (
              <>
                <div className="fixed inset-0 z-40" onClick={() => setColMenuOpen(false)} />
                <div className="absolute left-0 top-full mt-1 z-50 min-w-[180px] max-h-80 overflow-y-auto py-1 rounded-xl bg-white dark:bg-zinc-900 border border-zinc-200 dark:border-white/10 shadow-xl">
                  {toggleableCols.map(c => (
                    <button
                      key={c.id}
                      onClick={() => toggleCol(c.id)}
                      className="w-full flex items-center gap-2.5 px-3 py-1.5 text-xs text-zinc-700 dark:text-zinc-300 hover:bg-black/5 dark:hover:bg-white/5 transition-colors"
                    >
                      {isColVisible(c.id)
                        ? <CheckSquare size={14} className="text-amber-500 flex-shrink-0" />
                        : <Square size={14} className="text-zinc-500 flex-shrink-0" />}
                      {t(c.labelKey)}
                    </button>
                  ))}
                </div>
              </>
            )}
          </div>

          <button
            onClick={() => void rescan()}
            className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border border-zinc-200 dark:border-white/10 text-xs text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300 hover:bg-black/5 dark:hover:bg-white/5 transition-colors"
          >
            <RefreshCw size={13} /> {t('trainingStudio.grid.rescan')}
          </button>
        </div>

        <div className="flex items-center gap-2">
          {(filter === 'unlabeled' || rows.length > BIG_GRID_ROWS) && (
            <span className="text-[11px] text-zinc-500">
              {t('trainingStudio.grid.showing', { visible: visibleRows.length, total: rows.length })}
            </span>
          )}
          <div className="flex items-center rounded-lg border border-zinc-200 dark:border-white/10 overflow-hidden">
            {(['all', 'unlabeled'] as RowFilter[]).map(f => (
              <button
                key={f}
                onClick={() => setFilter(f)}
                className={`px-2.5 py-1 text-[11px] transition-colors ${
                  filter === f ? 'bg-amber-500/20 text-amber-500' : 'text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300'
                }`}
              >
                {f === 'all' ? t('trainingStudio.grid.filterAll') : t('trainingStudio.grid.statusUnlabeled')}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Bulk bar */}
      {selCount > 0 && (
        <div className="flex items-center gap-2 flex-wrap px-3 py-2 rounded-xl bg-zinc-100/80 dark:bg-zinc-800/60 border border-zinc-200 dark:border-white/5">
          <span className="text-xs font-medium text-zinc-600 dark:text-zinc-400">
            {t('trainingStudio.grid.selected', { count: selCount })}
          </span>
          <button className={bulkBtn} onClick={() => void bulkSet({ excluded: true })}>{t('trainingStudio.grid.bulkExclude')}</button>
          <button className={bulkBtn} onClick={() => void bulkSet({ excluded: false })}>{t('trainingStudio.grid.bulkInclude')}</button>
          <button className={bulkBtn} onClick={() => void bulkSet({ isInstrumental: true })}>{t('trainingStudio.grid.bulkInstrumental')}</button>
          <button className={`${bulkBtn} disabled:opacity-40`} disabled={Object.keys(pendingEdits).length > 0 || savingSampleIds.size > 0}
            onClick={() => setReplaceOpen(true)}>{t('trainingStudio.replace.title')}</button>
          <button
            className={bulkBtn}
            onClick={() => {
              const genre = window.prompt(t('trainingStudio.grid.bulkGenre'));
              if (genre !== null) void bulkSet({ genre });
            }}
          >
            {t('trainingStudio.grid.bulkGenre')}
          </button>
          <button
            className={bulkBtn}
            onClick={() => {
              const tag = window.prompt(t('trainingStudio.grid.bulkTag'));
              if (tag !== null) void bulkSet({ customTag: tag });
            }}
          >
            {t('trainingStudio.grid.bulkTag')}
          </button>
          <button
            className={bulkBtn}
            onClick={() => void startLabel({ sampleIds: Array.from(selectedSampleIds) })}
          >
            {t('trainingStudio.grid.bulkLabel')}
          </button>
          {/* §5.4-7 — scoped enhance jobs. Two EXPLICIT buttons: "Enhance" was
              ambiguous between lyrics (Genius) and captions (LLM), and users
              ran the wrong job. Each is hidden when its key is missing. */}
          {caps?.genius.configured && (
            <button
              className={bulkBtn}
              onClick={() => void startGenius({ sampleIds: Array.from(selectedSampleIds) })}
            >
              {t('trainingStudio.grid.bulkGenius')}
            </button>
          )}
          {caps?.llm.configured && (
            <button
              className={bulkBtn}
              onClick={() => void startCaption({ sampleIds: Array.from(selectedSampleIds) })}
            >
              {t('trainingStudio.grid.bulkCaption')}
            </button>
          )}
          <button
            onClick={clearSelection}
            className="ml-auto flex items-center gap-1 text-[11px] text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300 transition-colors"
          >
            <X size={12} /> {t('trainingStudio.grid.clearSelection')}
          </button>
        </div>
      )}

      {replaceOpen && datasetId && <CaptionReplace key={`${worker}:${datasetId}`} datasetId={datasetId} worker={worker}
        sampleIds={Array.from(selectedSampleIds)} onClose={() => setReplaceOpen(false)} />}

      {/* Table */}
      <div className="overflow-x-auto rounded-xl border border-zinc-200 dark:border-white/5">
        <table className="text-xs" style={{ tableLayout: 'fixed', width: '100%', minWidth: totalW }}>
          <colgroup>
            {columns.map(c => <col key={c.id} style={{ width: c.id === 'spacer' ? 'auto' : getW(c.id) }} />)}
          </colgroup>
          <thead>
            <tr className="bg-zinc-100/80 dark:bg-zinc-800/80 text-zinc-500 text-left">
              {columns.map(c => (
                <th
                  key={c.id}
                  className={`relative px-2 py-2 font-semibold select-none ${
                    c.align === 'center' ? 'text-center' : c.align === 'right' ? 'text-right' : ''
                  } ${
                    c.id === 'actions'
                      ? 'sticky right-0 z-20 bg-zinc-100 dark:bg-zinc-800 border-l border-zinc-200 dark:border-white/10'
                      : ''
                  }`}
                >
                  {c.id === 'select' ? (
                    <button
                      onClick={() => allVisibleSelected ? clearSelection() : setSelectedSampleIds(visibleRows.map(r => r.sampleId))}
                      className="text-zinc-500 hover:text-amber-500 transition-colors"
                    >
                      {allVisibleSelected ? <CheckSquare size={14} className="text-amber-500" /> : <Square size={14} />}
                    </button>
                  ) : (c.labelKey ? t(c.labelKey) : '')}
                  {c.resizable && (
                    <div
                      className="absolute top-0 right-0 w-1.5 h-full cursor-col-resize z-10 group/resize hover:bg-amber-500/30"
                      onMouseDown={(e) => handleResizeStart(e, c.id, c.minW)}
                    >
                      <div className="w-px h-full mx-auto bg-zinc-300 dark:bg-zinc-600 group-hover/resize:bg-amber-400 transition-colors" />
                    </div>
                  )}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {visibleRows.map(row => (
              <SampleRow
                key={row.sampleId}
                sample={row}
                columns={columns}
                selected={selectedSampleIds.has(row.sampleId)}
                saving={savingSampleIds.has(row.sampleId)}
                hasSaveError={saveError?.sampleId === row.sampleId}
                isPreviewing={previewId === row.sampleId}
                onToggleSelect={() => toggleSampleSelected(row.sampleId)}
                onOpenDrawer={() => setOpenSampleId(row.sampleId)}
                onTogglePreview={() => setPreviewId(prev => (prev === row.sampleId ? null : row.sampleId))}
              />
            ))}
          </tbody>
        </table>
        {visibleRows.length === 0 && (
          <div className="py-10 text-center text-xs text-zinc-500">{t('trainingStudio.wizard.foundNone')}</div>
        )}
      </div>

      {/* Standalone preview element — never routed through the playback store. */}
      {datasetId && previewId && (
        <audio
          ref={audioRef}
          src={sampleAudioUrl(datasetId, previewId)}
          onEnded={() => setPreviewId(null)}
          controls
          className="w-full h-8"
        />
      )}

      {openSampleId && <SampleDrawer sampleId={openSampleId} />}

    </div>
  );
};

