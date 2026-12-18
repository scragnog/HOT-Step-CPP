import React from 'react';
import { useTranslation } from 'react-i18next';
import { AudioWaveform, Image, RotateCcw, Sparkles } from 'lucide-react';
import {
  useGlobalParamsSlice,
  paramReset,
  GLOBAL_PARAM_DEFAULTS,
} from '@/stores/globalParamsStore';
import { useCapabilities } from '@/hooks/useCapabilities';
import { useVstChainStore } from '@/stores/vstChainStore';
import { EditableSlider } from '@/components/shared/controls/EditableSlider';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { formatDecimal } from '@/utils/format/format';
import { Accordion } from './AccordionSection';
import { ToggleSwitch } from './BarSection';
import { VstChainDropdown } from './VstChainDropdown';
import { CoverArtContent, CoverArtBadge } from './CoverArtDropdown';
import { WhisperSection } from './post-processing/WhisperSection';
import { TiledDecoderSection } from './post-processing/TiledDecoderSection';
import { RefinerSection } from './post-processing/RefinerSection';
import { PpVaeSection } from './post-processing/PpVaeSection';
import { StableStepSection } from './post-processing/StableStepSection';
import { SpectralLifterSection } from './post-processing/SpectralLifterSection';
import { VocalNaturalizerSection } from './post-processing/VocalNaturalizerSection';
import { MasteringSection } from './post-processing/MasteringSection';
import { LufsSection } from './post-processing/LufsSection';
import { QualitySection } from './post-processing/QualitySection';

// PostProcessingDropdown.tsx — the unified post-processing panel in the global
// bar. This file is the shell: it decides which stages the active backend can
// run and composes one component per stage (post-processing/), each of which
// subscribes to the fields it renders.

// The bar-level knobs the shell renders itself. Every stage below owns its own
// keys; nothing here subscribes to the whole param object.
const SHELL_KEYS = [
  'skipLrc',
  'setSkipLrc',
  'yue2AlignLyrics',
  'setYue2AlignLyrics',
  'gainOffsetDb',
  'setGainOffsetDb',
  'coverArtEnabled',
  'setCoverArtEnabled',
] as const;

export const PostProcessingDropdown: React.FC = () => {
  const { t } = useTranslation();
  const gp = useGlobalParamsSlice(SHELL_KEYS);
  const chain = useVstChainStore((s) => s.chain);
  const vstEnabled = chain.filter((p) => p.enabled).length;
  const { capabilities } = useCapabilities();

  // Which post stages the ACTIVE backend can actually run.
  //
  // PP-VAE re-encode and Spectral Lifter round-trip audio through ACE's own
  // VAE / 48 kHz-tuned endpoints, so they are meaningless on another backend
  // and are hidden rather than shown-and-ignored. The VST chain, mastering and
  // StableStep read the rate from the audio and are model-agnostic, so they
  // stay. `!capabilities` (still loading) shows everything — ACE's behaviour.
  const aceCoupledOk = !capabilities || capabilities.features.plugins;
  const stableStepOk = !capabilities || capabilities.features.stableStep !== false;
  // Whisper reads the rendered file and nothing else, so it is valid for any
  // backend. LRC timestamps are NOT: they come from ACE's DiT lyric
  // cross-attention, which MiniMax-Music3's DiT does not have.
  const whisperOk = !capabilities || capabilities.features.whisper !== false;
  const lrcOk = !capabilities || capabilities.features.lyricTimestamps !== false;
  // Backends whose model cannot time its own lyrics, but that can force-align
  // the finished render against them afterwards (YuE2, via the MMS_FA aligner
  // it trains its lyric cursor with). Opt-in, unlike the LRC toggle above: it
  // is a second model and a second forward over the whole track.
  const alignOk = !!capabilities?.features.forcedAlignment;

  return (
    <div className="space-y-2">
      {/* LRC Subtitle Generation Toggle — needs generation-time lyric attention */}
      {lrcOk && (
        <div className="flex items-center justify-between px-1 py-1.5">
          <div className="flex items-center gap-2">
            <AudioWaveform size={14} className={gp.skipLrc ? 'text-zinc-500' : 'text-sky-400'} />
            <div className="flex flex-col">
              <ParamLabel
                label="Lyric Timestamps (LRC)"
                className="text-sm text-zinc-700 dark:text-zinc-300 font-medium"
                onReset={paramReset('skipLrc')}
              />
              <span className="text-[10px] text-zinc-500 leading-tight">
                Synchronized lyric alignment for karaoke-style playback
              </span>
            </div>
          </div>
          <ToggleSwitch
            checked={!gp.skipLrc}
            onChange={(v) => gp.setSkipLrc(!v)}
            accentColor="sky"
          />
        </div>
      )}

      {/* Forced alignment — the same row, for a backend that gets its lyric
          timestamps after the render instead of during it. */}
      {alignOk && (
        <div className="flex items-center justify-between px-1 py-1.5">
          <div className="flex items-center gap-2">
            <AudioWaveform
              size={14}
              className={gp.yue2AlignLyrics ? 'text-sky-400' : 'text-zinc-500'}
            />
            <div className="flex flex-col">
              <ParamLabel
                label="Lyric Timestamps (Forced Alignment)"
                className="text-sm text-zinc-700 dark:text-zinc-300 font-medium"
                onReset={paramReset('yue2AlignLyrics')}
              />
              <span className="text-[10px] text-zinc-500 leading-tight">
                Aligns the render against your own lyrics for karaoke playback and section markers.
                Adds a pass per track; needs the YuE2 Lyric Aligner from the Model Manager.
              </span>
            </div>
          </div>
          <ToggleSwitch
            checked={gp.yue2AlignLyrics}
            onChange={gp.setYue2AlignLyrics}
            accentColor="sky"
          />
        </div>
      )}
      <WhisperSection whisperOk={whisperOk} />
      <TiledDecoderSection aceCoupledOk={aceCoupledOk} />
      <RefinerSection />
      <PpVaeSection aceCoupledOk={aceCoupledOk} />
      <StableStepSection stableStepOk={stableStepOk} />
      <SpectralLifterSection aceCoupledOk={aceCoupledOk} />
      <VocalNaturalizerSection />
      {/* 2.5. Pre-VST Gain Offset */}
      <Accordion
        icon={<AudioWaveform size={14} />}
        label="Pre-VST Gain Offset"
        info="A volume offset applied to the unmastered track before the VST chain and the mastering stages. Negative values buy headroom for VST processing; positive values boost. This is a fixed offset, not a target — use the Final Normalizer to land every track on the same loudness."
        accentColor="amber"
        persistKey="hs-ppAccordion-gain"
        badge={
          gp.gainOffsetDb !== 0 ? (
            <span className="text-[10px] text-amber-400/60 font-mono">
              {gp.gainOffsetDb > 0 ? '+' : ''}
              {gp.gainOffsetDb} dB
            </span>
          ) : undefined
        }
      >
        <div className="space-y-2 mt-2">
          <EditableSlider
            label="Offset"
            value={gp.gainOffsetDb}
            min={-10}
            max={10}
            step={0.5}
            onChange={gp.setGainOffsetDb}
            defaultValue={GLOBAL_PARAM_DEFAULTS.gainOffsetDb}
            formatDisplay={(v) =>
              v === 0 ? '0 dB (bypass)' : `${v > 0 ? '+' : ''}${formatDecimal(v, 1)} dB`
            }
            tooltip="dB gain applied to the audio before VST chain. 0 = no change."
          />
          {gp.gainOffsetDb !== 0 && (
            <button
              type="button"
              onClick={() => gp.setGainOffsetDb(0)}
              className="flex items-center gap-1 text-[10px] text-zinc-500 hover:text-amber-400 transition-colors"
            >
              <RotateCcw size={11} />
              Reset to 0 dB
            </button>
          )}
        </div>
      </Accordion>

      {/* 3. VST Chain */}
      <Accordion
        icon={<Sparkles size={14} />}
        label={t('pp.vstChain')}
        accentColor="violet"
        persistKey="hs-ppAccordion-vst"
        badge={
          vstEnabled > 0 ? (
            <span className="text-[10px] text-violet-400/60 font-mono">{vstEnabled} active</span>
          ) : undefined
        }
      >
        <div className="mt-2">
          <VstChainDropdown />
        </div>
      </Accordion>

      <MasteringSection aceCoupledOk={aceCoupledOk} />
      <LufsSection />
      {/* 4. Cover Art */}
      <Accordion
        icon={<Image size={14} />}
        label="Cover Art"
        accentColor="violet"
        persistKey="hs-ppAccordion-coverart"
        toggle={{ checked: gp.coverArtEnabled, onChange: gp.setCoverArtEnabled }}
        onReset={paramReset('coverArtEnabled')}
        badge={gp.coverArtEnabled ? <CoverArtBadge /> : undefined}
      >
        <CoverArtContent />
      </Accordion>

      <QualitySection />
    </div>
  );
};

export { PostProcessingBadge } from './post-processing/PostProcessingBadge';
