# Stem Builder

Stem Builder generates a new instrument stem over an existing backing track,
using the DiT engine's source-conditioned ("lego") task instead of separating
one out. Upload a track, pick an instrument, and it renders a stem that fits
the audio you gave it. Reach for it to add a missing part to a track, try an
alternative take of one that is already there, or build an arrangement up one
generated layer at a time.

![Stem Builder](../../images/studio-stem-builder.webp)

## Where to find it

Sidebar entry "Stem Builder", below Stem Separator and Compare.

Stem Builder needs:

- The active backend to support it. Today that means ACE-Step 1.5: the
  sidebar lists Stem Builder only while it is the active engine, and switching
  to another backend while the page is open moves the app to Custom-Gen.
- At least one plain Base DiT checkpoint installed
  (`acestep-v15-base-*` or `acestep-v15-xl-base-*`). SFT, merge and turbo
  checkpoints are not accepted for this task, and the studio shows a warning
  when none is found; download one from the
  [Model Manager](model-manager.md).
- A source backing track: upload a file, or reuse one of your earlier Stem
  Builder renders with "Use as source".

## Workflow

1. Drop an audio file (wav, mp3, flac or ogg) onto the upload zone, or click
   it to browse.
2. If more than one base model is installed, pick one from the Model
   dropdown.
3. Pick the instrument to generate from the Target Track grid. Only one
   track can be selected at a time.
4. Optionally open "Style Hint" and describe the tone you want, for example
   "tight house drums, warm vintage tone".
5. Click Build. The button label follows your track choice, for example
   "Build drums".
6. The stage text shows when the render is queued and generating; Cancel stops
   the workflow and its audio request. Leaving the page does not stop the
   render, and coming back picks it up again. A server restart marks an
   active workflow interrupted rather than starting a second render.
7. When it finishes, the new stem opens in the preview player next to the
   source and is added to the Layer Stack.
8. To add another layer on top, use the Source button on the newest Layer
   Stack entry (or on an entry in Recent Builds) to make that output the new
   source, then repeat from step 3.

## Controls

| Control | What it does |
|---|---|
| Source Audio | Upload zone for the backing track. Once a file is loaded, shows the filename and a clear (X) button to remove it and reset the session. |
| Model | Base DiT model to render with. Only appears once at least one pure Base checkpoint is installed; picks the one you used last if it is still installed, otherwise the first one found. |
| Target Track | Grid of the 12 instrument tracks the engine recognises (vocals, backing vocals, drums, bass, guitar, keyboard, percussion, strings, synth, fx, brass, woodwinds). Single-select. |
| Style Hint (optional) | Free-text description of the stem's character, passed to the engine as the generation caption. |
| Build / Cancel | Starts or stops the render. Disabled until a source, track and model are all set. |
| Preview player | Plays the source and the generated stem together, synced. Independent volume slider and mute per side, plus a shared seek bar. Opens automatically on a finished render. |
| Layer Stack | Every stem built this session, most recent first. Each has a Play button; only the most recent has a Source button, which loads its output as the next source. |
| Recent Builds | Past Stem Builder renders pulled from the song library (up to 20), each with Play, Use as source and Delete. Delete asks for confirmation, then removes the song and its audio file. |
| Queue | The shared generation queue, with a count of its pending and running jobs. |

## Tips and limits

Duration is not a control here: the rendered stem always matches the length
of the source track.

Node checks that the selected upload or earlier render belongs to you and
still exists before queueing a layer. An older saved upload without an
ownership record needs to be uploaded again.

A Stem Builder render skips mastering, the post-processing effects chain and
any loaded adapter, so what comes out is the raw stem, not the fully
processed output you would get from Create or Cover Studio. It also ignores
the global bar's sampler: every layer renders with the Euler solver, the
linear scheduler and APG guidance at scale 1.0, although the global step
count still applies. Every track except vocals is rendered as an
instrumental.

The Layer Stack only lets you carry forward the *most recent* layer as the
next source, so a session builds one chain of layers, not a branching tree.
Loading a new file or a Recent Build as the source, or clearing the source,
resets the stack.

There is no download or mixdown control inside Stem Builder itself. Every
generated layer is saved as its own song, filed under "Stem Build" in the
Library, where it can be played or downloaded like any other track.

The source track sets the render length: the workflow sends `duration: 0`, not a fixed length. The engine rejects source audio at 600 s or longer with a 413 instead of truncating it. Below that ceiling, the active Base DiT's VRAM is the practical limit; a long source can fail to fit.

## Related

- [Stem Separator](stem-studio.md)
- [Library](library.md)
- [Create](create.md)
- [Generation settings](../generation.md)
