// The parts catalogue: every part a definition may name in a face, its value contract, options and docs.

import type { PartSpec } from './partsSpecs.ts';
import { PARTS_READOUTS } from './partsCatalogReadouts.ts';

export type { Drive, OptSpec, PartKind, PartSpec } from './partsSpecs.ts';

export const PARTS = {
  // ---------------------------------------------------------------- controls
  knob: {
    kind: 'control', edits: ['number'], drive: 'keys', css: ['15-knob.css', '27-pedals.css'],
    howTo: 'Drag up or down (hold Shift for fine steps), scroll, or use the arrow keys. Double-click to reset.',
    doc: 'A rotary knob with a detent tick at the default, its label under it and a read-out that can be clicked to type a value. The rack face of every number in Lab.',
    states: ['turning', 'resetting', 'auto (drawn at the auto value in the auto colour, with an auto pill)', 'typing'],
    opts: { small: { type: 'boolean', doc: 'The small knob (rack rows).' } },
  },
  fader: {
    kind: 'control', edits: ['number'], drive: 'keys', css: ['15-fader.css', '25-module-adapters.css'],
    doc: 'A vertical fader with a cap, tick marks and a unity line at 1.00. Used in fader banks (adapter group scales, depth thirds) and cartridges.',
    states: ['sliding', 'stops (travel beyond max shown as a stop)'],
    opts: { travel: { type: 'number', doc: 'The value the top of the slot stands for, when the slot runs past the maximum (Plan: max 1, travel 2).' } },
  },
  ruler: {
    kind: 'control', edits: ['number'], drive: 'keys', css: ['15-ruler.css'], reads: true,
    doc: 'A length on a minutes timeline, dragged along; labels on round steps. The length of a song. With markers it reads Beat I/O, its bars, the BPM, Auto-trim and the prompt, in that order.',
    states: ['auto (shows the estimate, or "up to" where the model ends the song)', 'sliding', 'at-start/at-end caption'],
    opts: {
      scaleMax: { type: 'number', doc: 'The seconds the timeline spans. Default: the parameter maximum.' },
      markers: { type: 'boolean', doc: 'Draw Beat I/O and trim markers from what it reads (Beat I/O, its bars, the BPM, Auto-trim, the prompt). Never drawn at Quick.' },
    },
  },
  xyPad: {
    kind: 'control', edits: ['pair'], drive: 'keys', css: ['15-xy-pad.css'],
    doc: 'Two settings that belong together on one plane: a puck with a trail, a grid, axis read-outs that each carry their own changed marker, corner words outside the pad. An axis whose parameter is absent on the engine leaves a one-axis slider.',
    states: ['grab', 'release', 'nudge', 'y-off (the Y minimum drawn as an off rail)'],
    opts: {
      xl: { type: 'text', doc: 'The X axis words.' },
      yl: { type: 'text', doc: 'The Y axis words.' },
      corners: { type: 'texts', doc: 'Four corner words: top left, top right, bottom left, bottom right.' },
      yOff: { type: 'text', doc: 'Words on the rail when the Y minimum means off.' },
      look: { type: ['apg', 'heat', 'overlay', 'term'], doc: 'The plot colouring.' },
    },
  },
  numberBox: {
    kind: 'control', edits: ['number'], drive: 'keys', css: ['15-numbox.css'],
    doc: 'A typed number box that can also be dragged up and down. Steps in the Sampler well.',
    states: ['editing', 'overridden (a value another module replaces)', 'empty means auto'],
    opts: { seconds: { type: 'boolean', doc: 'Show an estimate of seconds under it (Steps: "≈ 1.3 s").' } },
  },
  lcdNumber: {
    kind: 'control', edits: ['number'], drive: 'keys', css: ['25-module-tempo.css', '15-lcd.css'],
    doc: 'A big seven-segment number on an LCD that can be typed or dragged, with its unit beside it, and AUTO beside it when the parameter has auto. BPM.',
  },
  pick: {
    kind: 'control', edits: ['choice'], drive: 'choose', css: ['15-pick.css', '30-dropdown.css'],
    doc: 'The button that shows a choice and opens its dropdown. The variant sets where it lives.',
    states: ['open', 'overridden'],
    opts: {
      variant: { type: ['plugin', 'lcd', 'chip', 'model', 'stamp'], doc: 'plugin: a periodic-table tile and the kind above the value (solver, schedule, guidance); lcd: an LCD with previous and next arrows; chip: a pill with its label; model: name, quant badge, size and a memory bar; stamp: an ink stamp (the lyric language).' },
      title: { type: 'text', doc: 'The heading of its list (plugin: Solvers; stamp: Sung in…). Default: the label of its parameter.' },
    },
  },
  chips: {
    kind: 'control', edits: ['choice'], drive: 'choose', css: ['15-controls.css'],
    doc: 'A chip selector: up to four options as lit chips under a caps label. A side unit\'s short choice at Lab.',
  },
  segmented: {
    kind: 'control', edits: ['choice'], drive: 'choose', css: ['15-controls.css'],
    doc: 'A segmented choice: a row of joined buttons, one pressed.',
    opts: { size: { type: ['sm'], doc: 'sm: the compact row inside a rack group.' } },
  },
  termChips: {
    kind: 'control', edits: ['choice'], drive: 'choose', css: ['25-module-planner.css'],
    doc: 'A choice written as terminal chips after its flag (--mode Presence Frequency DRY).',
  },
  lcdChips: {
    kind: 'control', edits: ['choice'], drive: 'choose', css: ['25-module-tempo.css'],
    doc: 'Numbered chips on an LCD with a word after them (1 2 4 8 BARS).',
    opts: { word: { type: 'text', doc: 'The word printed after the chips.' } },
  },
  ledButton: {
    kind: 'control', edits: ['boolean'], drive: 'click', css: ['15-controls.css'],
    doc: 'An LED switch: a rack button with a lamp that lights when on. Lab rack face of a boolean.',
  },
  pill: {
    kind: 'control', edits: ['boolean'], drive: 'click', css: ['15-controls.css'],
    doc: 'A pill toggle with a lamp, used inside a module look (Instrumental, Level match, a rack group power switch).',
  },
  flag: {
    kind: 'control', edits: ['boolean'], drive: 'click', css: ['25-module-planner.css'],
    doc: 'A terminal flag with a check box: [x] --cot.',
  },
  lcdButton: {
    kind: 'control', edits: ['boolean'], drive: 'click', css: ['25-module-tempo.css', '15-lcd.css'],
    doc: 'A lit word on an LCD that switches (BEAT I/O, AUTO-TRIM).',
  },
  recButton: {
    kind: 'control', edits: ['boolean'], drive: 'click', css: ['25-module-plans.css'],
    doc: 'A record button (● SAVE NEXT) that arms the next run to save something.',
    states: ['is-off (stands back: nothing new to save)'],
  },
  powerButton: {
    kind: 'control', edits: ['boolean'], drive: 'click', css: ['25-module-planner.css'],
    doc: 'A terminal power switch with its word (● planner) and the scope switch (● Lua plugins): the switch a whole instrument hangs on.',
    opts: {
      look: { type: ['term', 'scope'], doc: 'term: the terminal bar; scope: on a scope read-out.' },
      name: { type: 'text', doc: 'Its accessible name, where its printed word alone does not say what it switches ("Post-processing chain" for "Chain").' },
    },
  },
  lockButton: {
    kind: 'control', edits: ['boolean'], drive: 'click', css: ['15-controls.css', '25-module-seed.css'],
    doc: 'A padlock button that keeps a value (Keep this seed).',
  },
  powerChip: {
    kind: 'control', edits: ['number'], drive: 'click', css: ['15-controls.css', '25-module-adhere.css'],
    doc: 'A rack group power chip for a group switched by a number: off is one value, on sets a moderate one. Says "· off" on itself when off.',
    opts: {
      off: { type: 'number', doc: 'The value that means off.' },
      on: { type: 'number', doc: 'The value pressing it on sets.' },
    },
  },
  token: {
    kind: 'control', edits: ['number'], drive: 'keys', css: ['15-numbox.css', '25-module-planner.css'],
    howTo: 'Drag sideways, use the arrow keys, or press Enter to type',
    doc: 'A scrub token: a number in running text or a terminal line, dragged sideways, stepped with the arrows, typed on Enter. In a terminal line its label is its flag.',
    states: ['clash (another setting makes it skip)'],
  },
  textField: {
    kind: 'control', edits: ['text'], drive: 'type', css: ['15-controls.css', '15-lcd.css'],
    doc: 'A one-line text field. Checked fields show their error beside them and commit on Enter or leaving.',
    states: ['bad (fails its check)', 'kept (invalid text kept, what is in force said)'],
    opts: {
      look: { type: ['plain', 'lcd', 'term'], doc: 'plain; lcd: an LCD input; term: an inline terminal input.' },
      size: { type: 'number', doc: 'Width in characters.' },
      placeholder: { type: 'text', doc: 'Its own words while empty, where the parameter\'s would not read as one token (a terminal\'s --seed "follows": RD-18).' },
    },
  },
  textArea: {
    kind: 'control', edits: ['text'], drive: 'type', css: ['15-controls.css'],
    doc: 'A text area. The look gives it its material.',
    opts: { look: { type: ['plain', 'note', 'staff', 'paper', 'term'], doc: 'note: the taped sticky note (Avoid); staff: the ruled ABC sheet (Lead sheet); paper: the lyric sheet; term: a quoted one-line terminal string that wraps (--neg).' } },
  },
  choiceRow: {
    kind: 'control', edits: ['number', 'choice'], drive: 'choose', css: ['15-controls.css'],
    doc: 'Quick\'s plain choice row: a radio group of words that each set a detailed value, or several. A value between the choices checks none: a marker stands at its place and the label says the value.',
    opts: { look: { type: ['plain', 'mood'], doc: 'mood: the coloured How adventurous row.' } },
  },
  lookback: {
    kind: 'control', edits: ['number'], drive: 'keys', css: ['25-module-repetition.css'],
    doc: 'A look-back window drawn as a strip of codes that grows leftward into the past, with a time scale under it.',
    opts: {
      unit: { type: 'text', doc: 'The word for what it counts (codes, frames, tokens).' },
      perSecond: { type: 'number', doc: 'How many a second, for the scale and the tip.' },
      who: { type: 'text', doc: 'Who checks for repeats, for the tip (the planner).' },
    },
  },
  dropZone: {
    kind: 'control', state: ['file'], drive: 'file', css: ['15-controls.css', '25-module-timbre.css', '27-pedals.css'],
    doc: 'A file drop zone: a record sleeve (modules) or a slot (pedals) that takes a dropped or chosen audio file, shows its name cut to fit, and clears with ×. Its node\'s `state` is the file it holds.',
    opts: {
      look: { type: ['sleeve', 'slot'], doc: 'A record sleeve or a pedal slot.' },
      empty: { type: 'text', doc: 'Its words while empty.' },
      hint: { type: 'text', doc: 'Its second line while empty.' },
      from: { type: 'text', doc: 'Shows a file another part lends it (its node\'s `state` is that part\'s file): the name, then these words, and it takes no file of its own.' },
      wave: { type: 'boolean', doc: 'Draws a loaded file\'s waveform under its name, as the timbre reference\'s sleeve does (RD-05).' },
    },
  },
  // ---------------------------------------------------------------- containers
  row: {
    kind: 'container', css: ['15-knob.css'],
    doc: 'A row of knobs or controls with even spacing (the .knobs row).',
  },
  rack: {
    kind: 'container', css: ['15-controls.css'],
    doc: 'A rack row: LED switches and chip selectors side by side on a rack strip.',
  },
  well: {
    kind: 'container', css: ['25-module-sampler.css'],
    doc: 'A recessed well that holds a module\'s main controls under its instrument (the Sampler strip).',
  },
  lcd: {
    kind: 'container', css: ['15-lcd.css', '25-module-tempo.css'],
    doc: 'An LCD panel. Its children are rows (lcdRow) or LCD parts.',
  },
  lcdRow: {
    kind: 'container', css: ['25-module-tempo.css'],
    doc: 'One row of an LCD. Ends-aligned when it holds switches at both ends.',
    opts: { ends: { type: 'boolean', doc: 'Spread to both ends.' } },
  },
  terminal: {
    kind: 'container', css: ['25-module-planner.css'],
    doc: 'A terminal: dark, monospaced, a command bar on top, lines below. The planner and the repetition guard.',
    opts: { title: { type: 'text', doc: 'The tip on the whole terminal.' } },
  },
  termBar: {
    kind: 'container', css: ['25-module-planner.css'],
    doc: 'The terminal\'s top bar: its power switch and flags.',
  },
  termLine: {
    kind: 'container', css: ['25-module-planner.css'],
    doc: 'A command line: "$ <command>" then its children, each control after its label printed as a flag (--temp). Wrapped lines hang under the first flag.',
    opts: { command: { type: 'text', doc: 'The command word after $.' } },
  },
  group: {
    kind: 'container', css: ['25-module-adhere.css', '25-module-latent.css'],
    doc: 'A rack group: a boxed set of controls with a header that may carry its power switch; a group switched off stands back.',
    opts: {
      title: { type: 'text', doc: 'Its caps heading when it has no power switch.' },
      look: { type: ['rack', 'strip', 'plugin'], doc: 'rack (default): a boxed group, its switch or heading on top; strip: an inset strip with its caps heading (the Sampler\'s schedule controls); plugin: a plugin\'s controls under its name, "experimental" and its Reset action.' },
    },
  },
  foot: {
    kind: 'container', css: ['20-tile.css'],
    doc: 'A tile\'s foot row: small labelled controls and a note, kept to the bottom of the tile.',
  },
  labelled: {
    kind: 'container', css: ['15-controls.css'],
    doc: 'A caps label beside one small control (the foot-ctl and lcdsel pairing). Where it stands and what it holds give it the pairing the concept draws there: above a text field, a strip of switches or dice; in a rack group the pair of a token; in a deck a row of its two columns.',
    opts: { look: { type: ['strip', 'rebase'], doc: 'strip: an inset strip, its caption first and what it holds after it on one line (Retake seed in the Sampler); rebase: a fader bank\'s rebase row, on its heading\'s line (the Adapters).' } },
  },
  deck: {
    kind: 'container', css: ['25-module-plans.css'],
    doc: 'A two-column grid of labels and controls, so a choice never moves the rows under it (Plans & endings).',
  },
  pair: {
    kind: 'container', css: ['25-module-adhere.css'],
    doc: 'Two tokens as a range: from → to, under one label.',
  },
  bank: {
    kind: 'container', css: ['15-fader.css', '25-module-adapters.css'],
    doc: 'A fader bank with a 2-1-0 scale and a heading, each fader labelled on tape. Its node\'s text is the small words after its heading; a child that is no fader (a rebase row) stands on the heading\'s line.',
    opts: {
      title: { type: 'text', doc: 'Its heading.' },
      note: { type: 'text', doc: 'Its heading\'s tip.' },
    },
  },
  // ---------------------------------------------------------------- read-outs
  note: {
    kind: 'readout', css: ['01-base.css', '15-controls.css'],
    doc: 'A quiet line of words: a hint, why something is off, what another module changes. Its actions follow as links.',
    opts: { after: { type: 'text', doc: 'badge: the words after the badge, on its line; cap: the words after its action, which then reads inside the sentence (RD-10).' }, look: { type: ['plain', 'warn', 'cap', 'hint', 'badge', 'plugin'], doc: 'warn; cap: the caption note under an instrument; hint: Quick\'s hint; plugin: the card of an experimental plugin with no controls of its own (RD-06).' }, head: { type: 'text', doc: 'plugin: the plugin\'s name, in bold before the words.' } },
  },
  link: {
    kind: 'readout', css: ['14-buttons.css'],
    doc: 'A text link that runs an action (Insert example, Show in Lab, Turn on Lua plugins).',
  },
  button: {
    kind: 'readout', css: ['14-buttons.css'],
    doc: 'A small button that runs an action (+ Load adapter, Roll once).',
  },
  lcdValue: {
    kind: 'readout', reads: true, css: ['25-module-tempo.css'],
    doc: 'A value printed on an LCD under a caps word (KEY D MAJOR): the first of `reads` written as everywhere else, or its `text`.',
  },
  unitLcd: {
    kind: 'readout', reads: true, css: ['28-side-units.css'],
    doc: 'A side unit\'s two-line LCD: each of `reads` on its own line, a choice as its option\'s LCD words, or its `text` as one line.',
    opts: {
      prefix: { type: 'text', doc: 'Words before the first line (WHISPER ).' },
      notAtLab: { type: 'boolean', doc: 'Not drawn at Lab, where the unit\'s own controls show the same values.' },
    },
  },
  unitStatus: {
    kind: 'readout', css: ['28-side-units.css'],
    doc: 'A side unit\'s status words in small caps (After the render · needs MMS).',
  },
  unitBadge: {
    kind: 'readout', css: ['28-side-units.css'],
    doc: 'A side unit\'s round score badge.',
  },
  ...PARTS_READOUTS,
  lrcPreview: {
    kind: 'readout', reads: ['text'], css: ['28-side-units.css'],
    doc: 'Two timed lyric lines, the first named after the first section of the lyrics it reads.',
  },
  coverSwatch: {
    kind: 'readout', css: ['28-side-units.css'],
    doc: 'A swatch in the newest song\'s colour, standing for its cover art.',
  },
  // ---------------------------------------------------------------- bespoke
  samplerScope: {
    kind: 'bespoke', edits: ['number'], reads: ['number', 'number', 'choice'], drive: 'keys', css: ['25-module-sampler.css'],
    doc: 'The Sampler\'s scope: the noise schedule drawn from the values it reads, the guidance band, and at Lab the CFG interval\'s two handles.',
    opts: { interval: { type: 'boolean', doc: 'Draw the CFG interval\'s two handles; they edit the node\'s two params.' } },
    responsible: 'Drawing sigma(t) from its reads (steps, shift, schedule and the shape parameters, or the custom timesteps when Latent & correction sets them); the guidance band from the CFG interval and the hatched CFG cutoff; the two interval handles, which set its two params a step apart; the one-line read-out. Defaults, undo, changed markers and saving of every value are generic.',
  },
  keyWheel: {
    kind: 'bespoke', edits: ['choice'], drive: 'choose', css: ['25-module-tempo.css'],
    doc: 'The circle of fifths: majors outside, minors inside, Auto in the middle, a radio group driven by the arrows. It stands beside the LCD it holds as its child (.tempo); with nothing to edit (Quick, an engine without a key) the LCD stands alone.',
    responsible: 'Drawing the two rings from its param\'s options, spelling keys as a musician does (B♭, F♯), the arrow-key walk around and between rings, and the selection nudge.',
  },
  tapTempo: {
    kind: 'bespoke', edits: ['number'], drive: 'click', css: ['25-module-tempo.css'],
    doc: 'TAP: two taps or more within 2.5 s set the BPM from their spacing.',
    responsible: 'Timing the taps and setting its param (clamped to its range); the run of taps is one undo step through the parameter\'s `run`.',
  },
  capChips: {
    kind: 'bespoke', edits: ['text'], reads: ['number', 'choice'], steps: ['addChip', 'removeChip'], drive: 'click', css: ['25-module-tempo.css'],
    doc: 'On engines where tempo and key go in the prompt: chips that add or take out "120 BPM" or "D major" as items of the prompt text it edits, two exclusive groups.',
    responsible: 'Reading which chips are pressed from the text, replacing an item of the same group, never touching words inside a sentence, and offering the tempo and key it reads first. Each press is one step of the text it edits.',
  },
  takesReels: {
    kind: 'bespoke', edits: ['number'], drive: 'keys', css: ['25-module-takes.css'],
    doc: 'The takes count as an LCD and a set of reels, one per take the engine allows; the reels are one slider. Under it, the VRAM the count costs.',
    responsible: 'Drawing as many reels as its param\'s maximum, the hover preview, the reel spin, and the VRAM cost line from the loaded models. The LCD reads the value as its format writes it, then the node\'s label.',
  },
  splitFlap: {
    kind: 'bespoke', edits: ['boolean'], state: ['seed'], reads: ['boolean'], steps: ['set'], drive: 'click', css: ['25-module-seed.css'],
    doc: 'The seed as ten split-flap cells that flip to a new number; pressing it types one. Roll once and Random each time.',
    responsible: 'The flap animation, the ten-cell layout, typing or pasting a seed (checked 0 to 2^64-1, kept as its decimal text past 2^53), Roll once and Random each time. Each sets the seed and its lock (its param) in one step, the seed state\'s `set` step.',
  },
  savedSeeds: {
    kind: 'bespoke', edits: ['boolean'], state: ['list', 'seed'], steps: ['save', 'update', 'delete', 'star', 'unstar', 'set'], drive: 'click', css: ['25-module-seed.css'],
    doc: 'The saved seeds list: search, star, name, describe, tag, load, delete, random from saved.',
    responsible: 'The list (its `list` state) and its search; loading a saved seed sets the seed and its lock in the seed state\'s `set` step; every list action is the list state\'s step of that name.',
  },
  timbreBlend: {
    kind: 'bespoke', edits: ['number'], drive: 'keys', css: ['25-module-timbre.css'],
    doc: 'Two overlapping circles, the reference dragged into your sound: the reference blend.',
    responsible: 'Drawing the circles at its param and dragging sideways.',
  },
  recentRefs: {
    kind: 'bespoke', state: ['list', 'file'], steps: ['load'], drive: 'click', css: ['25-module-timbre.css'],
    doc: 'The two latest references as chips, and the rest in a popover.',
    responsible: 'Showing its `list` state and loading one into its `file` state (that state\'s `load` step).',
  },
  latentCurve: {
    kind: 'bespoke', reads: ['number', 'number'], css: ['25-module-latent.css'],
    doc: 'The latent distribution before (grey) and after (green) the shift and rescale it reads, with the XY pad that sets them laid over it as its child.',
    responsible: 'Drawing the two curves and hosting its child. It edits nothing; the pad is the generic xyPad part.',
  },
  abcFoot: {
    kind: 'bespoke', reads: ['text', 'choice'], css: ['25-module-score.css'],
    opts: { chords: { type: 'text', doc: 'The plan mode (its second read) at which the planner writes chord symbols over the melody.' } },
    doc: 'The lead sheet\'s foot: whether the text it reads is ABC, how many lines, and its actions as they apply (Insert example, Preview this score or Plan and preview a score, the way back when the planner writes nothing).',
    responsible: 'Recognising ABC (a K: line and bars) and counting lines, and choosing which of its node\'s actions apply. It edits nothing itself.',
  },
  cartridges: {
    kind: 'bespoke', edits: ['number', 'choice'], state: ['slots'], reads: ['choice', 'choice', 'number', 'choice', 'text'], steps: ['load', 'remove', 'phase', 'mask', 'masks'], drive: 'keys', css: ['25-module-adapters.css'],
    opts: {
      kinds: { type: 'texts', doc: 'Each slot\'s kind on the engine, in order (DiT; AR · composer, NAR · renderer): its cartridge\'s label, and how many slots there are.' },
      side: { type: 'text', doc: 'What the column beside one cartridge says of the next slot, or that the engine takes one.' },
      planner: { type: 'text', doc: 'The planner adapter\'s kind (Planner LM), where the node binds a planner adapter.' },
      plannerNote: { type: 'text', doc: 'What the planner cartridge says where a fader would be.' },
      plannerList: { type: 'text', doc: 'What the planner adapters\' list says under it.' },
    },
    doc: 'Adapter cartridges: each loaded adapter as a cassette with label art, its strength fader, its kind\'s housing, and in a stack its effective share, active phase and per-section mask; Quick lays the first flat. It places its children where the concept draws them: a Quick choice row first, then the stack bar\'s four, the two fader banks, and the foot\'s controls.',
    responsible: 'Showing its slots state and adding and removing cartridges (the state\'s `load` and `remove` steps: loading a second adapter while Stack is Single sets Stack, removing one moves the later strengths up and renumbers the lyric directives), each slot\'s active phase (kept in its slot: the `phase` step), section masks written into the lyrics (`mask`, `masks`), the label art, the planner adapter, and drawing its params with the fader part. Its params: each slot\'s strength in order, then the first slot\'s own faders, then the planner adapter; its reads, by place: the stack switch, the stack mode, the combined strength, the planner adapter and the lyrics.',
  },
  buildBoard: {
    kind: 'bespoke', state: ['record'], reads: ['text', 'choice'], steps: ['plan', 'replan', 'relyric', 'keep', 'unkeep', 'discard', 'render', 'reset'], css: ['25-module-build.css'],
    opts: { ownChords: { type: 'text', doc: 'The section mode (its fourth read) at which each take gets chords and a melody of its own; at any other, every take follows the score.' } },
    doc: 'Build by section: the planned sections as columns, takes under each, keep one, render the song.',
    responsible: 'Showing its record state (planned score, takes per section, keeps, the render) and its drift against the lyrics it reads, and talking to the build session API. Every change is the record state\'s step of that name.',
  },
  recordingSpan: {
    kind: 'bespoke', state: ['span'], reads: ['state'], steps: ['move'], css: ['25-module-cont.css'],
    doc: 'A recording\'s waveform with up to 30 seconds selected: drag inside to move, an edge to resize, outside to draw a new one.',
    responsible: 'Its span state and its keyboard contract (arrows move, Shift resizes, Page moves by its length), and the ruler under it. A move is the span\'s step.',
  },
  repaintRegion: {
    kind: 'bespoke', state: ['record', 'span'], steps: ['pick', 'move'], css: ['25-module-repaint.css'],
    doc: 'The source song\'s waveform with the region to regenerate.',
    responsible: 'Its source record and region span, drawing the waveform, and the region\'s handles and keys. A move is the span\'s step, in the song\'s times.',
  },
  lyricSheet: {
    kind: 'bespoke', edits: ['text', 'choice', 'boolean'], reads: ['boolean', 'number'], drive: 'type', css: ['25-module-lyrics.css'],
    doc: 'The ruled lyric paper with its section tabs, the language stamp, the structure strip under it and the line count.',
    responsible: 'Inserting section tags at line boundaries, the structure strip (sections as coloured segments that jump to their line), the line count and its time estimate, and wildcard expansion. Every value it edits is one of its params.',
  },
  promptBox: {
    kind: 'bespoke', edits: ['text', 'choice', 'boolean'], state: ['list', 'file'], steps: ['write', 'compose', 'copy', 'addTag', 'removeTag', 'expand', 'toLyrics', 'tempo', 'plain', 'preset', 'load', 'clear'], drive: 'type', css: ['22-prompt.css'],
    doc: 'The main text box (description, caption, prompt or tags) with its tools and the song info.',
    responsible: 'The box, its rotating placeholder, Write it for me and Compose caption, and the caption source. Every value it edits is one of its params.',
  },
  modelPicker: {
    kind: 'bespoke', edits: ['choice'], drive: 'choose', css: ['15-pick.css', '30-engine-panel.css'],
    doc: 'The engine panel\'s model rows, with the VRAM meter they add up to.',
    responsible: 'Listing installed models from the server and the VRAM figures. Each model choice is one of its params; its undo name is the parameter\'s.',
  },
} as const satisfies Record<string, PartSpec>;

export type PartName = keyof typeof PARTS;

/* ---- a node's options, typed from the part's OptSpec, so a wrong option fails where it is typed ---- */
type OptValue<T> = T extends 'boolean' ? boolean : T extends 'number' ? number : T extends 'text' | 'param' ? string
  : T extends 'texts' ? string[] : T extends readonly (infer W)[] ? W : never;
type SpecOf<P extends PartName> = (typeof PARTS)[P];
export type OptsOf<P extends PartName> = SpecOf<P> extends { opts: infer O }
  ? { [K in keyof O]?: O[K] extends { type: infer T } ? OptValue<T> : never } : Record<string, never>;
export type NodeOf<P extends PartName> = { part: P; opts?: OptsOf<P> };
