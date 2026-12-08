export interface StylePreset {
  id: string;
  label: string;
  /** The exact caption text the preset writes. Doubles as the option value. */
  value: string;
}

// One sentence each: what plays it, how it plays it, what it feels like. Genre
// coverage is deliberate — jazz to metal to orchestral — and no named artists.
export const STYLE_PRESETS: StylePreset[] = [
  { id: 'jazz-quartet',      label: 'Smoky jazz quartet',      value: 'A smoky late-night jazz quartet of tenor sax, upright bass, brushed drums and a piano, played slow and unhurried with a warm, smoky mood.' },
  { id: 'big-band-swing',    label: 'Big-band swing',          value: 'A big-band swing arrangement with a brass section, walking double bass, swinging snare and stride piano, bright and energetic with a loose dance-floor mood.' },
  { id: 'indie-folk',        label: 'Intimate indie folk',     value: 'An indie folk arrangement of acoustic guitar, banjo, a light hand drum and close harmony vocals, intimate and gentle with a wistful, homesick mood.' },
  { id: 'worship-ballad',    label: 'Contemporary worship ballad', value: 'A contemporary worship ballad built on piano, acoustic guitar and a soft choir backing, rising gently toward a broad, reverent, uplifting close.' },
  { id: 'synthwave',         label: 'Eighties synthwave',      value: 'An eighties synthwave setup of analog synthesizers, gated drums and a plucking bass line, neon and driving with a nostalgic, cinematic mood.' },
  { id: 'heavy-metal',       label: 'Heavy metal band',        value: 'A heavy metal arrangement of distorted guitars, pounding double-bass drums and a bass guitar, dense and aggressive with a dark, defiant mood.' },
  { id: 'ambient-electronic',label: 'Ambient electronic',      value: 'An ambient electronic piece of soft synthesizer pads, slow pulses and sparse percussion, spacious and slow-moving with a calm, meditative mood.' },
  { id: 'country-band',      label: 'Country band',            value: 'A country band of electric guitar, fiddle, bass and a plain drum kit, straightforward and warm with a dusty, good-hearted mood.' },
  { id: 'orchestral',        label: 'Full orchestra',          value: 'A full orchestral arrangement of strings, brass, woodwinds and timpani, sweeping and dynamic with a solemn, cinematic mood.' },
  { id: 'reggae',            label: 'Reggae band',             value: 'A reggae band of offbeat guitar chops, deep bass, organ and light percussion, relaxed and steady with a sunny, upbeat mood.' },
  { id: 'bossa-nova',        label: 'Bossa nova group',        value: 'A bossa nova group of nylon-string guitar, light brushes, upright bass and soft flute, breezy and understated with an easygoing, sunlit mood.' },
  { id: 'funk-band',         label: 'Funk band',               value: 'A funk band with a tight horn section, wah guitar, electric bass and a driving drum kit, syncopated and lively with a gritty dance-floor mood.' },
  { id: 'choir', label: 'Chamber choir', value: 'A chamber choir of blended voices with a soft organ, measured and expressive with a reverent, luminous mood.' },
  { id: 'gospel', label: 'Gospel ensemble', value: 'A gospel ensemble of lead voice, choir, piano and organ, rising with handclaps and a joyful, uplifting mood.' },
  { id: 'strings', label: 'String quartet', value: 'A string quartet of two violins, viola and cello, delicate and flowing with an intimate, reflective mood.' },
  { id: 'chamber', label: 'Chamber orchestra', value: 'A chamber orchestra of strings, woodwinds and piano, gently unfolding with a graceful, wistful mood.' },
  { id: 'blues', label: 'Electric blues', value: 'An electric blues band with bending guitar, harmonica, bass and a shuffling drum kit, gritty and unhurried with a late-night mood.' },
  { id: 'piano-jazz', label: 'Piano jazz trio', value: 'A piano jazz trio with upright bass and brushed drums, loosely swinging with a warm, thoughtful mood.' },
  { id: 'bluegrass', label: 'Bluegrass band', value: 'A bluegrass band of fiddle, banjo, mandolin and upright bass, quick and lively with a rustic, cheerful mood.' },
  { id: 'acoustic', label: 'Acoustic duet', value: 'An acoustic duet of fingerpicked guitar and close harmony voices, sparse and gentle with a tender, reflective mood.' },
  { id: 'house', label: 'Deep house', value: 'A deep house track with warm chords, a rounded bass line and steady four-on-the-floor drums, smooth and hypnotic with a late-night mood.' },
  { id: 'dnb', label: 'Drum and bass', value: 'A drum and bass track of rapid breakbeats, deep sub bass and airy synthesizers, energetic and fluid with an atmospheric mood.' },
  { id: 'trip-hop', label: 'Trip-hop', value: 'A trip-hop arrangement of dusty drums, electric piano and deep bass, slow and spacious with a hazy, nocturnal mood.' },
  { id: 'techno', label: 'Melodic techno', value: 'A melodic techno track of pulsing synthesizers, a steady kick and layered percussion, driving and expansive with a dark, cinematic mood.' },
];

