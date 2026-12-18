// Yue2Tab.tsx — the YuE2 catalogue: the language model grouped by quant, the
// quant-authoring imatrix files, the VAE decoders, and the licence notice.
//
// Split out of `ModelCatalogueTab.tsx`. YuE2 is the one family whose LM ships in
// a quant ladder, so it needs its own grouping rather than the generic sections.

import React, { useMemo } from 'react';
import { ExternalLink, Mail, ShieldCheck } from 'lucide-react';

import type { RegistryFile } from '@/types';
import { ModelRow } from '../ModelRow';
import {
  ROLE_INFO,
  YUE2_QUANT_NOTES,
  activeJobFor,
  sortByQuantOrder,
  type CatalogueRowActions,
  type ModelGroup,
} from './grouping';

/** One quant rung of the YuE2 LM ladder. */
interface QuantGroup extends ModelGroup {
  quant: string;
  note?: string;
}

export const Yue2Tab: React.FC<CatalogueRowActions & { files: RegistryFile[] }> = ({
  files,
  downloadJobs,
  onDownload,
  onCancel,
  onResume,
  onDelete,
}) => {
  const lmFiles = useMemo(
    () => files.filter((f) => f.variant === 'lm' || (f.variant ?? '').startsWith('lm-')),
    [files],
  );
  const imatrixFiles = useMemo(
    () =>
      files.filter(
        (f) =>
          f.variant === 'imatrix' || f.id.includes('imatrix') || f.filename.includes('imatrix'),
      ),
    [files],
  );
  const vaeFiles = useMemo(
    () => files.filter((f) => (f.variant ?? '').startsWith('vae-')),
    [files],
  );
  const otherFiles = useMemo(
    () =>
      files.filter(
        (f) => !lmFiles.includes(f) && !imatrixFiles.includes(f) && !vaeFiles.includes(f),
      ),
    [files, lmFiles, imatrixFiles, vaeFiles],
  );

  const quantGroups = useMemo<QuantGroup[]>(() => {
    const byQuant = new Map<string, RegistryFile[]>();
    for (const f of lmFiles) {
      const list = byQuant.get(f.quant) ?? [];
      list.push(f);
      byQuant.set(f.quant, list);
    }
    return sortByQuantOrder([...byQuant.keys()]).map((quant) => ({
      name: quant,
      quant,
      note: YUE2_QUANT_NOTES[quant],
      files: byQuant.get(quant)!,
    }));
  }, [lmFiles]);

  return (
    <div className="space-y-4">
      <div className="rounded-xl bg-zinc-100/50 dark:bg-zinc-800/50 border border-zinc-200 dark:border-white/5 px-4 py-3 text-xs text-zinc-600 dark:text-zinc-400 leading-relaxed">
        {ROLE_INFO.yue2}
      </div>

      {/* Language model — grouped by quant */}
      <div>
        <h4 className="px-1 text-xs font-semibold text-zinc-700 dark:text-zinc-300 mb-1.5">
          Language Model — pick one quant
        </h4>
        {quantGroups.length === 0 ? (
          <p className="px-1 text-xs text-zinc-500">
            No YuE2 language model files in the catalogue yet.
          </p>
        ) : (
          <div className="space-y-2">
            {quantGroups.map((g) => (
              <div
                key={g.quant}
                className="rounded-xl border border-zinc-200 dark:border-white/5 bg-zinc-50/80 dark:bg-zinc-900/50 p-3"
              >
                <div className="flex items-baseline gap-2 mb-1.5">
                  <span className="text-xs font-mono font-semibold text-zinc-700 dark:text-zinc-300">
                    {g.quant}
                  </span>
                  {g.note && (
                    <span className="text-[10px] text-zinc-500 leading-relaxed">{g.note}</span>
                  )}
                </div>
                <div className="space-y-1.5">
                  {g.files.map((f) => (
                    <ModelRow
                      key={f.id}
                      file={f}
                      downloadJob={activeJobFor(downloadJobs, f.id)}
                      onDownload={onDownload}
                      onCancel={onCancel}
                      onResume={onResume}
                      onDelete={onDelete}
                    />
                  ))}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Imatrix (quant-authoring only) */}
      {imatrixFiles.length > 0 && (
        <div>
          <h4 className="px-1 text-xs font-semibold text-zinc-700 dark:text-zinc-300 mb-1">
            Imatrix data
          </h4>
          <p className="px-1 text-[10px] text-zinc-500 mb-1.5 leading-relaxed">
            Only needed to produce new quants yourself — not required to run any quant above.
          </p>
          <div className="space-y-1.5">
            {imatrixFiles.map((f) => (
              <ModelRow
                key={f.id}
                file={f}
                downloadJob={activeJobFor(downloadJobs, f.id)}
                onDownload={onDownload}
                onCancel={onCancel}
                onResume={onResume}
                onDelete={onDelete}
              />
            ))}
          </div>
        </div>
      )}

      {/* VAE decoder */}
      <div>
        <h4 className="px-1 text-xs font-semibold text-zinc-700 dark:text-zinc-300 mb-1">
          VAE decoder — pick one
        </h4>
        <p className="px-1 text-[10px] text-zinc-500 mb-1.5 leading-relaxed">
          Standard is recommended; Legacy is kept for parity with earlier YuE checkpoints.
        </p>
        <div className="space-y-1.5">
          {vaeFiles.map((f) => (
            <ModelRow
              key={f.id}
              file={f}
              downloadJob={activeJobFor(downloadJobs, f.id)}
              onDownload={onDownload}
              onCancel={onCancel}
              onResume={onResume}
              onDelete={onDelete}
            />
          ))}
        </div>
      </div>

      {otherFiles.length > 0 && (
        <div className="space-y-1.5">
          {otherFiles.map((f) => (
            <ModelRow
              key={f.id}
              file={f}
              downloadJob={activeJobFor(downloadJobs, f.id)}
              onDownload={onDownload}
              onCancel={onCancel}
              onResume={onResume}
              onDelete={onDelete}
            />
          ))}
        </div>
      )}

      {/* Licence notice */}
      <div className="rounded-xl border border-amber-500/20 bg-amber-500/5 px-4 py-3 flex items-start gap-2.5">
        <ShieldCheck size={15} className="mt-0.5 flex-shrink-0 text-amber-500" />
        <p className="text-xs text-amber-700 dark:text-amber-400 leading-relaxed">
          YuE2's weights are licensed{' '}
          <a
            href="https://creativecommons.org/licenses/by-nc/4.0/"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 underline hover:no-underline"
          >
            CC BY-NC 4.0
            <ExternalLink size={10} />
          </a>
          , but the upstream authors have clarified that individual creators, musicians and
          researchers may use the model and its outputs freely, including commercially. Only
          companies need a commercial licence — contact{' '}
          <a
            href="mailto:gezhang@umich.edu"
            className="inline-flex items-center gap-1 underline hover:no-underline"
          >
            gezhang@umich.edu
            <Mail size={10} />
          </a>
          .
        </p>
      </div>
    </div>
  );
};
