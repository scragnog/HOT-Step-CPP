// Mm3TrtGroup.tsx — the MiniMax-Music3 TensorRT group: the ONNX graph, the two
// runtime DLLs, and the per-GPU builder DLLs with the one matching this machine
// called out.
//
// Split out of `ModelCatalogueTab.tsx`. It is not one of the generic role
// sections: the ONNX graph is role 'mm3' but the runtime DLLs are role
// 'runtime', and a builder DLL is GPU-specific, so the user has to choose rather
// than "install all" — which is why this reads the probed compute capability and
// marks a required file.

import React, { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { ChevronDown, ChevronRight, Info } from 'lucide-react';

import type { RegistryFile } from '@/types';
import { useCapabilities } from '@/hooks/useCapabilities';
import { ModelRow } from '../ModelRow';
import { activeJobFor, type CatalogueRowActions } from './grouping';

export type Mm3TrtGroupProps = CatalogueRowActions & {
  onnxFile?: RegistryFile;
  coreFiles: RegistryFile[];
  builderFiles: RegistryFile[];
};

export const Mm3TrtGroup: React.FC<Mm3TrtGroupProps> = ({
  onnxFile,
  coreFiles,
  builderFiles,
  downloadJobs,
  onDownload,
  onCancel,
  onResume,
  onDelete,
}) => {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  const [showInfo, setShowInfo] = useState(false);
  const { capabilities } = useCapabilities();
  const ditRuntime = (
    capabilities?.core as { dit_runtime?: { supported?: boolean; sm?: number } } | undefined
  )?.dit_runtime;
  const sm = ditRuntime?.sm;

  // Same rule as cuda-rt-*/supersep-rt-* (modelDownloadService.ts
  // CUDA_ONLY_FILE_PREFIXES): a Vulkan/CPU build never sees these files at
  // all, so this would already render empty there. `supported` catches the
  // narrower CUDA-but-not-built-with-TRT case (no engine/deps/tensorrt SDK at
  // compile time) that the file-prefix filter can't see.
  if (ditRuntime?.supported !== true) return null;

  const allFiles = [...(onnxFile ? [onnxFile] : []), ...coreFiles, ...builderFiles];
  const installed = allFiles.filter((f) => f.installed).length;

  // A DLL tagged with `sm` matching the probed device is the one the user
  // actually needs; everything else in the list is for a different GPU. When
  // `sm` is unknown (engine down, no CUDA device, older engine build with no
  // dit_runtime.sm) nothing is marked "required" — a wrong guess is worse
  // than no guess.
  const requiredBuilder = builderFiles.filter((f) => sm != null && f.sm === sm);
  const otherBuilder = builderFiles.filter((f) => !(sm != null && f.sm === sm));

  const rowProps = { downloadJobs, onDownload, onCancel, onResume, onDelete };

  return (
    <div className="rounded-xl border border-zinc-200 dark:border-white/5 bg-zinc-50/80 dark:bg-zinc-900/50 overflow-hidden">
      <button
        onClick={() => setOpen(!open)}
        className="w-full flex items-center gap-2 px-4 py-3 hover:bg-white/[0.02] transition-colors"
      >
        {open ? (
          <ChevronDown size={14} className="text-zinc-500" />
        ) : (
          <ChevronRight size={14} className="text-zinc-500" />
        )}
        <span className="text-sm font-semibold text-zinc-700 dark:text-zinc-300">
          {t('models.mm3Trt.title')}
        </span>
        <span className="text-[10px] text-zinc-600 font-mono">
          {t('models.xInstalled', { installed, total: allFiles.length })}
        </span>
        <button
          onClick={(e) => {
            e.stopPropagation();
            setShowInfo(!showInfo);
          }}
          className="ml-auto p-1 rounded-lg hover:bg-white/5 text-zinc-600 hover:text-zinc-600 dark:text-zinc-400 transition-colors"
          aria-label={t('models.aboutCategory')} data-tooltip={t('models.aboutCategory')}
        >
          <Info size={13} />
        </button>
      </button>

      {showInfo && (
        <div className="px-4 py-2.5 bg-zinc-100/50 dark:bg-zinc-800/50 border-t border-zinc-200 dark:border-white/5 text-xs text-zinc-600 dark:text-zinc-400 leading-relaxed">
          {t('models.mm3Trt.info')}
        </div>
      )}

      {open && (
        <div className="px-3 pb-3 space-y-3">
          {onnxFile && (
            <div className="space-y-1.5">
              <h5 className="px-1 text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                {t('models.mm3Trt.graphHeading')}
              </h5>
              <ModelRow
                file={onnxFile}
                {...rowProps}
                downloadJob={activeJobFor(downloadJobs, onnxFile.id)}
              />
            </div>
          )}

          {coreFiles.length > 0 && (
            <div className="space-y-1.5">
              <h5 className="px-1 text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                {t('models.mm3Trt.runtimeHeading')}
              </h5>
              {coreFiles.map((f) => (
                <ModelRow
                  key={f.id}
                  file={f}
                  {...rowProps}
                  downloadJob={activeJobFor(downloadJobs, f.id)}
                />
              ))}
            </div>
          )}

          {requiredBuilder.length > 0 && (
            <div className="space-y-1.5">
              <h5 className="px-1 text-[10px] font-semibold uppercase tracking-wider text-emerald-500">
                {t('models.mm3Trt.requiredGpuHeading', { sm })}
              </h5>
              {requiredBuilder.map((f) => (
                <ModelRow
                  key={f.id}
                  file={f}
                  {...rowProps}
                  downloadJob={activeJobFor(downloadJobs, f.id)}
                />
              ))}
            </div>
          )}

          {otherBuilder.length > 0 && (
            <div className="space-y-1.5">
              <h5 className="px-1 text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                {t('models.mm3Trt.otherGpuHeading')}
              </h5>
              {otherBuilder.map((f) => (
                <ModelRow
                  key={f.id}
                  file={f}
                  {...rowProps}
                  downloadJob={activeJobFor(downloadJobs, f.id)}
                />
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
