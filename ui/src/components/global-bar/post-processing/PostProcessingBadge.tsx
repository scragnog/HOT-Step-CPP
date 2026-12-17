// PostProcessingBadge.tsx — the one-line summary of every enabled stage.
import React from 'react';
import { useTranslation } from 'react-i18next';
import { useGlobalParamsSlice } from '@/stores/globalParamsStore';
import { useVstChainStore } from '@/stores/vstChainStore';
import { plural } from '@/utils/format/plural';
import { POST_PROCESSING_BADGE_KEYS } from './keys';
import { useMm3RefinerAvailability } from './useMm3RefinerAvailability';

export const PostProcessingBadge: React.FC = () => {
  const { t } = useTranslation();
  const { refinerAvailable } = useMm3RefinerAvailability();
  const {
    masteringEnabled,
    masteringReference,
    spectralLifterEnabled,
    ppVaeReencode,
    mm3RefinerEnabled,
    stableStepOn,
    coverArtEnabled,
    vocalNaturalizerEnabled,
    gainOffsetDb,
    qualityEvalEnabled,
    postprocessEnabled,
    postprocessPlugin,
    whisperLyricsEnabled,
    yue2AlignLyrics,
    lufsEnabled,
    lufsTarget,
  } = useGlobalParamsSlice(POST_PROCESSING_BADGE_KEYS);
  const chain = useVstChainStore((s) => s.chain);
  const vstEnabled = chain.filter((p) => p.enabled).length;

  const parts: string[] = [];
  if (postprocessEnabled && postprocessPlugin) parts.push('TD');
  if (ppVaeReencode) parts.push('PP-VAE');
  if (mm3RefinerEnabled && refinerAvailable) parts.push(t('pp.mm3RefinerBadge', 'MM3 Refiner'));
  if (stableStepOn) parts.push('StableStep');
  if (spectralLifterEnabled) parts.push('SL');
  if (vocalNaturalizerEnabled) parts.push('Nat');
  if (gainOffsetDb !== 0) parts.push(`${gainOffsetDb > 0 ? '+' : ''}${gainOffsetDb}dB`);
  if (vstEnabled > 0) parts.push(`${vstEnabled} ${plural(vstEnabled, 'VST')}`);
  if (masteringEnabled && masteringReference) parts.push('Master');
  if (lufsEnabled) parts.push(`${lufsTarget} LUFS`);
  if (coverArtEnabled) parts.push('Cover');
  if (qualityEvalEnabled) parts.push('QE');
  if (whisperLyricsEnabled) parts.push('Whisper');
  if (yue2AlignLyrics) parts.push('Align');

  if (parts.length === 0) return null;

  return (
    <span className="text-[10px] text-amber-400/60 font-mono truncate">{parts.join(' + ')}</span>
  );
};
