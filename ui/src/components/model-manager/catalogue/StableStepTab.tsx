// StableStepTab.tsx — the Stable Audio 3 tab: an info block, the licence gate
// every download passes through, the optional Hugging Face token, and the
// weights and tokenizer lists.
//
// Split out of `ModelCatalogueTab.tsx`. The gate is the reason this tab is its
// own component: downloads here are blocked until the licence is accepted, and
// that rule has to wrap every row rather than sit in one of them.

import React, { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Download, ExternalLink, KeyRound, ShieldCheck } from 'lucide-react';

import type { RegistryFile } from '@/types';
import { Toggle } from '@/components/shared/controls/Toggle';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { usePersistedState, writePersistedState } from '@/hooks/usePersistedState';
import { ModelRow } from '../ModelRow';
import {
  ROLE_INFO,
  STABLESTEP_LICENSE_TEXT,
  activeJobFor,
  type CatalogueRowActions,
} from './grouping';

/** The files a working StableStep install needs; the rest are alternative quants. */
const GENERATION_IDS = new Set([
  'stablestep-gguf-dit',
  'stablestep-gguf-same-enc',
  'stablestep-gguf-same-dec',
  'stablestep-gguf-text-enc',
  'stablestep-tokenizer',
  'stablestep-tokenizer-config',
  'stablestep-special-tokens',
]);

export const StableStepTab: React.FC<CatalogueRowActions & { files: RegistryFile[] }> = ({
  files,
  downloadJobs,
  onDownload,
  onCancel,
  onResume,
  onDelete,
}) => {
  const { t } = useTranslation();
  // License acceptance is persisted so it's asked once.
  const [licenseAccepted, setLicenseAccepted] = usePersistedState(
    'hs-stablestepLicenseAccepted',
    false,
  );
  // Optional Hugging Face token — forwarded as `Authorization: Bearer <token>`
  // on huggingface.co requests (only needed if the repo is gated).
  const [hfToken, setHfToken] = usePersistedState('hs-hfToken', '');
  const [licenseNudge, setLicenseNudge] = useState(false);

  const missing = files.filter((f) => GENERATION_IDS.has(f.id) && !f.installed);

  // GGUF weights live at the models root; tokenizer files remain under onnx/sa3.
  const ggufFiles = files.filter((f) => f.filename.endsWith('.gguf'));
  const tokenizerFiles = files.filter((f) => !f.filename.endsWith('.gguf'));

  // Gate every download behind license acceptance.
  const gatedDownload = (fileId: string) => {
    if (!licenseAccepted) {
      setLicenseNudge(true);
      return;
    }
    onDownload(fileId);
  };

  const handleDownloadAll = () => {
    if (!licenseAccepted) {
      setLicenseNudge(true);
      return;
    }
    for (const f of missing) onDownload(f.id);
  };

  return (
    <div className="space-y-3">
      {/* Info block */}
      <div className="rounded-xl bg-zinc-100/50 dark:bg-zinc-800/50 border border-zinc-200 dark:border-white/5 px-4 py-3 text-xs text-zinc-600 dark:text-zinc-400 leading-relaxed">
        {ROLE_INFO.stablestep}
      </div>

      {/* License acceptance gate */}
      <div
        className={`rounded-xl border px-4 py-3 transition-colors ${
          licenseAccepted
            ? 'border-emerald-500/20 bg-emerald-500/5'
            : licenseNudge
              ? 'border-amber-500/40 bg-amber-500/10'
              : 'border-zinc-200 dark:border-white/5 bg-zinc-100/50 dark:bg-zinc-800/50'
        }`}
      >
        <div className="flex items-start gap-2.5">
          <ShieldCheck
            size={15}
            className={`mt-0.5 flex-shrink-0 ${licenseAccepted ? 'text-emerald-400' : 'text-zinc-500'}`}
          />
          <div className="flex-1">
            <Toggle
              accent="pink"
              checked={licenseAccepted}
              onChange={(checked) => {
                setLicenseAccepted(checked);
                writePersistedState('hs-stablestepLicenseAccepted', checked);
                setLicenseNudge(false);
              }}
              label={STABLESTEP_LICENSE_TEXT}
              info="Confirms you accept the Stability AI Community License for these StableStep weights (free for individuals and organizations under $1M annual revenue; commercial use above that needs a license from Stability AI). Off: every download in this tab is blocked until you accept."
            />
            <a
              href="https://stability.ai/community-license-agreement"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 mt-1.5 ml-6 text-[11px] text-sky-400 hover:text-sky-300 transition-colors"
            >
              <ExternalLink size={11} />
              Stability AI Community License Agreement
            </a>
            {licenseNudge && !licenseAccepted && (
              <p className="mt-1.5 ml-6 text-[11px] text-amber-400">
                Please accept the license terms above before downloading.
              </p>
            )}
          </div>
        </div>
      </div>

      {/* Optional Hugging Face token */}
      <div className="rounded-xl border border-zinc-200 dark:border-white/5 bg-zinc-100/50 dark:bg-zinc-800/50 px-4 py-3">
        <div className="flex items-center gap-1.5 mb-1.5">
          <KeyRound size={12} className="text-zinc-500" />
          <ParamLabel
            label="Hugging Face token (optional)"
            className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
            info="Sent as an Authorization header on requests to huggingface.co, so a gated StableStep repo can be downloaded. Leave empty for an anonymous download, which works for any repo that isn't gated. Stored locally and never sent anywhere else."
          />
        </div>
        <input
          type="password"
          value={hfToken}
          onChange={(e) => setHfToken(e.target.value)}
          placeholder="hf_..."
          autoComplete="off"
          spellCheck={false}
          className="w-full px-3 py-2 rounded-xl bg-white dark:bg-zinc-900 border border-zinc-300 dark:border-white/10 text-sm text-zinc-800 dark:text-zinc-200 font-mono placeholder-zinc-500 focus:border-sky-500/50 focus:ring-1 focus:ring-sky-500/20 outline-none transition-colors"
        />
      </div>

      {/* Download all */}
      {missing.length > 0 && (
        <div className="flex items-center justify-between px-1">
          <span className="text-[11px] text-zinc-500">
            {t(
              'models.sa3.generationMissing',
              '{{count}} generation files missing. Alternative quants are optional.',
              { count: missing.length },
            )}
          </span>
          <button
            onClick={handleDownloadAll}
            disabled={!licenseAccepted}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${
              licenseAccepted
                ? 'bg-gradient-to-r from-pink-500 to-pink-600 text-white hover:from-pink-400 hover:to-pink-500 shadow-lg shadow-pink-500/10'
                : 'bg-zinc-200 dark:bg-zinc-800 text-zinc-500 cursor-not-allowed'
            }`}
            data-tooltip={
              licenseAccepted
                ? t('models.sa3.downloadGeneration', 'Download generation set')
                : 'Accept the license first'
            }
          >
            <Download size={12} />
            {t('models.sa3.downloadGeneration', 'Download generation set')} ({missing.length})
          </button>
        </div>
      )}

      {/* File list — weights and tokenizer */}
      <div className={`space-y-3 ${licenseAccepted ? '' : 'opacity-60'}`}>
        {ggufFiles.length > 0 && (
          <div className="space-y-1.5">
            <div className="px-1">
              <h4 className="text-xs font-semibold text-zinc-700 dark:text-zinc-300">
                GGML backend (universal — CUDA/Vulkan/CPU)
              </h4>
              <p className="text-[10px] text-zinc-500 leading-relaxed">
                StableStep needs 4 of these GGUF files (~5.8 GB): SA3 DiT (GGML), SAME Encoder, SAME
                Decoder and T5Gemma Text Encoder. The quantized SA3 DiT files are experimental and
                used by the Stable Audio 3 backend; the SA3 Medium Base files are for adapter
                training. Runs on CUDA, Vulkan and CPU. Also requires the tokenizer files below.
              </p>
            </div>
            {ggufFiles.map((f) => (
              <ModelRow
                key={f.id}
                file={f}
                downloadJob={activeJobFor(downloadJobs, f.id)}
                onDownload={gatedDownload}
                onCancel={onCancel}
                onResume={onResume}
                onDelete={onDelete}
              />
            ))}
          </div>
        )}
        {tokenizerFiles.length > 0 && (
          <div className="space-y-1.5">
            <div className="px-1">
              <h4 className="text-xs font-semibold text-zinc-700 dark:text-zinc-300">
                Tokenizer files
              </h4>
              <p className="text-[10px] text-zinc-500 leading-relaxed">
                Required for StableStep prompt tokenization.
              </p>
            </div>
            {tokenizerFiles.map((f) => (
              <ModelRow
                key={f.id}
                file={f}
                downloadJob={activeJobFor(downloadJobs, f.id)}
                onDownload={gatedDownload}
                onCancel={onCancel}
                onResume={onResume}
                onDelete={onDelete}
              />
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
