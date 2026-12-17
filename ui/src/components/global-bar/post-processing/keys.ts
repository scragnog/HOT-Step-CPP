// keys.ts — the parameter fields each post-processing stage reads. Co-located
// with the stage so a section subscribes only to what it renders.

export const WHISPER_KEYS = [
  'whisperLyricsEnabled',
  'setWhisperLyricsEnabled',
  'whisperModel',
  'setWhisperModel',
  'whisperLanguage',
  'setWhisperLanguage',
  'whisperBeamSize',
  'setWhisperBeamSize',
  'whisperIsolateVocals',
  'setWhisperIsolateVocals',
  'stableStepOn',
] as const;

export const TILED_DECODER_KEYS = [
  'postprocessEnabled',
  'setPostprocessEnabled',
  'postprocessPlugin',
  'setPostprocessPlugin',
  'pluginParams',
  'setPluginParam',
  'resetPluginParams',
] as const;

export const PP_VAE_KEYS = [
  'ppVaeReencode',
  'setPpVaeReencode',
  'ppVaeBlend',
  'setPpVaeBlend',
] as const;

export const STABLE_STEP_KEYS = [
  'stableStepOn',
  'setStableStepOn',
  'stableStepStrength',
  'setStableStepStrength',
  'stableStepBackend',
  'setStableStepBackend',
  'stableStepAdapters',
  'setStableStepAdapters',
  'stableStepPreserveDynamics',
  'setStableStepPreserveDynamics',
  'stableStepVocalPpVae',
  'setStableStepVocalPpVae',
  'stableStepVocalTrimDb',
  'setStableStepVocalTrimDb',
  'stableStepBlendMode',
  'setStableStepBlendMode',
  'stableStepCrossoverHz',
  'setStableStepCrossoverHz',
  'stableStepCrossoverWidthHz',
  'setStableStepCrossoverWidthHz',
  'stableStepMix',
  'setStableStepMix',
  'stableStepSeed',
  'setStableStepSeed',
  'stableStepSeedFollowsDit',
  'setStableStepSeedFollowsDit',
] as const;

export const SPECTRAL_LIFTER_KEYS = [
  'spectralLifterEnabled',
  'setSpectralLifterEnabled',
  'slDenoiseStrength',
  'setSlDenoiseStrength',
  'slNoiseFloor',
  'setSlNoiseFloor',
  'slHfMix',
  'setSlHfMix',
  'slTransientBoost',
  'setSlTransientBoost',
  'slShimmerReduction',
  'setSlShimmerReduction',
] as const;

export const NATURALIZER_KEYS = [
  'vocalNaturalizerEnabled',
  'setVocalNaturalizerEnabled',
  'naturalizeAmount',
  'setNaturalizeAmount',
  'natVibratoRate',
  'setNatVibratoRate',
  'natVibratoDepth',
  'setNatVibratoDepth',
  'natFormantStrength',
  'setNatFormantStrength',
  'natMetallicReduction',
  'setNatMetallicReduction',
  'natQuantizationMask',
  'setNatQuantizationMask',
  'natTransitionSmooth',
  'setNatTransitionSmooth',
] as const;

export const LUFS_KEYS = [
  'lufsEnabled',
  'setLufsEnabled',
  'lufsPreset',
  'setLufsPreset',
  'lufsTarget',
  'setLufsTarget',
  'lufsCeilingDb',
  'setLufsCeilingDb',
] as const;

export const QUALITY_KEYS = [
  'qualityEvalEnabled',
  'setQualityEvalEnabled',
  'qualityEvalTarget',
  'setQualityEvalTarget',
] as const;

export const MASTERING_KEYS = [
  'masteringEnabled',
  'setMasteringEnabled',
  'masteringReference',
  'timbreReference',
  'timbreAudioPath',
  'setMasteringReference',
  'setTimbreReference',
] as const;

export const POST_PROCESSING_BADGE_KEYS = [
  'masteringEnabled',
  'masteringReference',
  'spectralLifterEnabled',
  'ppVaeReencode',
  'mm3RefinerEnabled',
  'stableStepOn',
  'coverArtEnabled',
  'vocalNaturalizerEnabled',
  'gainOffsetDb',
  'qualityEvalEnabled',
  'postprocessEnabled',
  'postprocessPlugin',
  'whisperLyricsEnabled',
  'yue2AlignLyrics',
  'lufsEnabled',
  'lufsTarget',
] as const;
