# Lyric editor workflow audit

The lyric editor (`ui/src/components/player/LyricEditorModal.tsx`) was built from
a sequence of requests, so this page walks it the way a person uses it and
records what is still wrong. Already fixed and removed from the lists below: the
failed-save retry storm, hand-placed timings being overwritten by Retranscribe
without a confirm, the crop and second-window write race, wordless lines being
erased, no karaoke preview while editing, dragging stopping at the viewport
edge, Follow switching off with a notice when a drag starts, no way back to the playhead, the
Undo/Revert naming, auto shift past the end of the track, words drawn overlapping
before a save repaired them, out-of-order words being deleted instead of sorted,
the zoom not being remembered, the zoom row taking its own strip, missing
keyboard bindings, the step box clamping on every keystroke, the playhead, the
selection and the focused word sharing one pink state (they now carry three
shapes), and panning that needed the grab handle (a plain wheel pans the
timeline now, with Shift and Ctrl keeping their browser meanings).

The first workflow pass (November 2026) is written up below: the word-actions row
was eighteen buttons in one undifferentiated run, a misheard word could only be
retyped from that toolbar, ticking a line left you to find the next one by hand,
nothing pointed at the words the aligner was unsure of, and both footer shift
groups had buttons reading the same thing.

P0 means work is lost or the task is blocked. P1 costs minutes each session.
P2 is friction regular users stop noticing. Every P1 item on this page is now
closed; what is left is the unverified list at the end, and
[backlog.md](backlog.md) no longer carries a lyric-editor row.

The editor is split by concern under `ui/src/components/player/lyric-editor/`:
`timingModel.ts` holds the pure clamps and transforms (and has the tests),
`useEditHistory.ts` the undo stack, `useLyricSaver.ts` the write and its
revision rules, `useTimelineView.ts` zoom and Follow, `useVisiblePeaks.ts` the
waveform.

## The workflow

1. Get word timings, from the render's aligner or Retranscribe Lyrics, or open
   a track that only has a line-level `.lrc` — its lines are split into word
   chips inside the time the file already gives each one.
2. Open it from the Lyrics strip's pencil, or from a song's **…** menu →
   **Edit Word Placement** on any surface that lists the track. Either door cues
   the track into the player, paused, so the audio is there whether or not
   anything was loaded before; the menu item refuses only when the track has no
   audio file to place words against.
3. Orient with the zoom slider in the footer's bottom-left corner, or `Ctrl+-`
   and `Ctrl+=`.
4. Find where the machine is least sure: the doubtful-word queue in the
   transport has left and right arrows that walk the under-confidence words both
   ways and wrap, a `i / n` counter that shows where the current word is in the
   queue, and an amber pointer on the timeline at the selected doubtful word.
   Every doubtful word is underlined on the timeline, and **Auto-align doubtful**
   runs selection alignment over the lines from the first doubtful word to the
   last, opening the usual preview. Ad-libs — words the recogniser heard but the
   sheet never asked for — are underlined apart (dashed, violet) and stay out of
   the queue: they are usually the singer being right.
5. Listen: Space plays, **Play from word** starts a quarter second before the
   syllable, **Loop** repeats it (or the whole selection) at 0.5x.
6. Fix what you hear: drag the chip, drag an edge, `←`/`→` nudge by the step,
   `Shift+←`/`Shift+→` lengthen, Snap to prev closes a gap, Start at playhead puts
   it where you stopped. Move between words with `Ctrl+←`/`Ctrl+→` so your hand
   stays on the keys.
7. Fix what you read: double-click a chip (or press F2 on it) and type. The word
   keeps its times; the word field in the toolbar does the same for a clean
   single edit.
8. When a line is right, tick it. The tick asks whether you listened, records the
   line as ground truth for the fixtures, and selects the next line's first word
   — seeking there when the transport is paused, so a check made mid-playback
   does not skip the music.
9. Re-time a span with the two AI actions on the right of the word row, or take a
   preview's repairs one row at a time. Nothing is written until Apply.
10. Save, by autosave or the green Save button, against the file's revision.
11. Come back later, or export.

## What the workflow pass changed

- **The word row is three clusters**, divided by rules: the line's own tools
  (section label, merges, split), then the selected word (text, step, move,
  stretch, snap, start, play, loop, add, delete), then the two AI actions. Before
  this, merges and split sat on the far right past the AI buttons, so "make this
  two lines" and "re-time this span" were neighbours.
- **Tick and advance.** Ticking a line on selects the next line's first word and
  seeks just before it. A tick used to end the check with no next step, so every
  line cost a tick click, a word click and a Space.
- **Double-click (or F2) to retype a word** where it is, with Enter to commit and
  Escape to cancel. The toolbar field remains for keyboard-only use and for a
  word whose chip is too narrow to read.
- **Check doubtful word (n)** walks the aligner's low-confidence words, in
  reading order and wrapping, using the same jump the repair rows use. Dotted
  underlines mark them on the timeline. A word with no reported probability is
  not counted: many Whisper models report none, and treating that as 0.0 would
  underline the entire track. Ad-libs get a dashed violet underline and no queue
  slot — a queue that stops on them mostly teaches people to delete true words.
- **An applied diff is one undo step.** Applying used to reset the history, so a
  diff that turned out wrong cost a fresh alignment. Apply and Reload now go
  through `replace()`, which records the array on screen first; autosave is held
  for 2.5 s after an undo so the restored state is visible before the file
  changes to match it.
- **A re-align no longer asks about hand-placed timings.** The run is a preview
  and the pipeline carries ticked lines back, so the question arrived before the
  evidence. The diff reports how many hand-placed lines were kept and lost, and
  Apply is the confirmation. Retranscribe keeps its 409, because it applies
  itself and rewrites the line text the carry matches by.
- **Word placement is reachable from the song menu.** Every surface that lists a
  song — Library, Recent Songs, the playlist, Song Details, the queue — mounts
  `SongActionsMenu`, so one item appears everywhere: **Edit Word Placement**. It
  is shown even when it cannot open, and the one refusal is a toast that writes
  nothing: a track with no audio file has nothing to place words against. Needing
  the track loaded is no longer a refusal: the item cues the track into the
  player, paused, through `playbackStore.cue()` — a track restored into the bar
  after a reload was `currentTrack` without its file in the element, so asking
  for a play first left the editor with nothing to play. `cue()` also queues a
  seek for a click that lands before the file has reported its duration, which
  is what the first word click after opening does. This closes B14: an
  engine-timed `.lrc` track has no word sidecar, and both doors now open it
  anyway — `lrcSeed.ts` splits each line into word chips inside the time the
  `.lrc` gives that line, the first save creates the `.lyrics.json`, and the
  header badge reads **LRC lines** so nobody mistakes a seeded chip for one the
  aligner placed. A track with no timing at all — lyrics and nothing else — no
  longer refuses either: the item starts the retranscription itself and opens
  the editor when the sidecar lands. Retranscription runs the same aligner with
  the track's own lyrics as its sheet, so it supplies *when* and never rewrites
  *what*, which is the only honest way to place words that have no time yet;
  stacking every line at 0:00 is not a starting point.

  Once open, the editor makes the same judgement from the timings themselves:
  `timingsLookRough` (`timingModel.ts`) is true for a sheet with no lengths, one
  where most words share an instant, and one whose words stop inside the first
  fifth of a track over a minute long. The header then offers **Align my
  lyrics**, which is the existing whole-track preview run — Whisper for *when*,
  the sheet for *what*, nothing written until Apply — rather than asking the
  person to select a word first so the transport's Re-align has something to act
  on. Placed tracks are left alone, since their remaining work is the doubtful
  queue.
- **Merging across a section boundary says so.** The merged line keeps the
  earlier label and a toast names both, instead of one label vanishing quietly.
- **Distinct footer labels.** "Whole track" and "From selected" each had two
  buttons whose cards carried the same heading; the cards now name the direction,
  and the groups have dividers.
- **The review strip stops asking after Apply.** Its second button says Close
  review and explains that nothing is being discarded.
- **Loop's label follows the selection** (Loop word / Loop 3 words), so it stops
  promising one syllable while playing a line.
- **`Ctrl+←`/`Ctrl+→` walks words** without moving them. Arrows alone nudge, which
  is deliberate, but there was no way to move the selection without the pointer.

What this pass deliberately did not do: word-level split and merge, reduction
of the toolbar rows, and any browser verification. The first two were taken up
on 2026-12-07; the browser pass that followed covers structure only, and feel
is still unverified.

Eleven P1 items have been fixed since this audit, so the P1 section this page
used to end with is gone. The first four: **B10**, where `parts/LineField.tsx` replaces a whole line's text
in one box, shows the renamed/added/dropped diff first, and writes nothing until
Apply (`planLineText`, tested in `timingModel.test.ts`); **C4**, where the
playhead, the selection and the focused word have three distinct shapes
(`LyricEditorTimeline.tsx`, `parts/WordChip.tsx`); **C7**, where a plain wheel
pans the timeline again (`useTimelineView.ts`); and **C10**, where a chip is
memoised and reaches its gesture handlers through a ref
(`parts/wordGesturesContext.ts`), so a playhead tick no longer reconciles one
button per word.

The other seven landed on 2026-12-07:

- **B9, word split and merge.** `splitWordAt` and `mergeWordsAt` are pure
  functions in `model/words.ts`, so the rules are testable without a pointer. A
  split cuts at the playhead when it is inside the word and at the midpoint
  otherwise; the letters are divided at the same fraction, both halves keep
  their share of the times, and neither keeps the whole word's `confidence`,
  which was never a score of this division. A merge joins the pair, concatenates
  the text and spans both times, and is the exact inverse: split then merge
  gives the word back. The Word row grew the three buttons, and the split point
  can be adjusted afterwards with the resize handles.
- **B2, the minimap.** `parts/TimelineMinimap.tsx` is a 24 px strip under the
  timeline: one mark per line (emerald for a checked line), the visible window
  as a box, the playhead, and a click or drag that centres the window on that
  moment. It is SVG drawn in a 1000-unit viewBox, so hundreds of marks cost no
  inline style, and it is a `role="scrollbar"` with arrow-key scrolling so it is
  not a mouse-only affordance. `useTimelineView` gained `jumpToTime` (which
  releases Follow, like a pan) and reports its measured `viewportPx`, so the box
  is the window the editor is actually showing.
- **B6, history that survives closing the editor.** The two stacks are mirrored
  to one versioned browser key (`lyric-editor-history:1`, through
  `storage/versionedStore.ts`). The top ten snapshots are kept, not all sixty:
  the top of the stack is what a reopen needs. A stored stack carries the sheet
  it was recorded against and is only restored when the file on screen still is
  that sheet, so a re-alignment, a retranscription or another window's write
  cannot resurrect an undo for a different lyric sheet. One key, not one per
  track: the next track replaces it, so the store cannot grow without bound.
- **B15, the Whisper setup panel.** A failed run whose message is the missing
  binary now renders `parts/WhisperSetup.tsx` above the timeline: the server's
  own reason (which names every path searched), the three steps that end the
  dead end, and a link to § Whisper lyrics finds no executable in
  `docs/user/troubleshooting.md`. The test that recognises the failure is
  `isWhisperMissing` in `model/alignRun.ts`, beside the run's other error
  handling. It is still a manual install on macOS and Linux: nothing downloads
  the binary for you there.
- **C1, touch targets.** The resize handles are 12 px wide instead of 6 (the chip
  clips them to its own box), a finger gets a 10 px pan threshold instead of the
  mouse's 3 px, and two fingers pan by the mean of both pointers, rebasing as
  each one lifts, so neither finger drags twice as fast as the other. Pinch zoom
  is still absent; zoom is the slider and `Ctrl+=`/`Ctrl+-`.
- **C3, screen readers.** The idea that the timeline was a row of unrelated
  buttons is gone: it is a `listbox` of `option` chips, grouped per line with the
  line's text as the group name, and a polite live region names the word under
  the playhead with its times — the text changes only when the word does, so it
  announces a word, not a stream of ticks.
- **C5, the stacked toolbars.** The Timing row (the two AI passes, their licence
  badge and the four offsets) is now a `<details>` closed by default: one line
  with its scope label and an **Align and offsets** button, with the run's stage
  and any error kept visible beside it. The open state is the DOM's, so it needs
  no state and survives a playhead tick. The timeline's minimum height also fell
  from 240 px to 160 px, which is the height the toolbars were competing with.

## What is still open

Nothing in P1. What remains is not a list but a set of unmeasured or unverified
claims, each of which needs a person and a browser rather than more code. The
blocked table in [backlog.md](backlog.md) names the three checks that wait (a
touch screen, audio behind the playhead):

- **A headless Chromium pass on 2026-12-07 checked structure, not feel.** The
  modal was mounted in a Vite harness with ten synthetic lines and driven with
  real mouse input at 1500×807: the timeline reported a `listbox` of 60 `option`
  chips in 10 line groups, a click selected one and rendered both resize handles
  at 12 px, the Timing `<details>` opened onto the two AI passes and the four
  offsets, a click at 70% of the minimap moved the window from 4,537 px to
  14,617 px of scroll, and the polite live region read
  "Line 5: here, 0:34.6 to 0:35.0" when the playhead sat inside a word. The page
  had no horizontal overflow; the editor rendered in light and dark; the
  minimap measured 24 px tall and the timeline 377 px at that window size.
- **Touch input and pinch were not exercised.** The session dispatched mouse
  events, so the 10 px threshold and the two-finger mean are still reasoned
  from the code, and pinch zoom is still absent by design.
- **Nothing was played.** The harness has no audio file, so a real aligner run
  and the playhead's four-a-second motion were not observed. The playhead still
  moves on the engine's coarse snapshot rather than on the per-frame channel the
  waveform paints from; that is a smoothness change, not a wasted render, and it
  is unmeasured.
- **A split cut is proportional to the letters.** Splitting a five-letter word
  at 60% of its span gives three letters and two; there is no per-letter cut
  point, only the resize handles afterwards.
- **The stored history is one entry for the browser.** Opening two tracks in two
  tabs means the second tab's stack replaces the first's; that is the bound that
  keeps one key from growing per song.

## Limits

A headless Chromium pass covered the layout, the listbox, pointer selection, the
minimap jump, the live region and both themes (above). Touch input, audio
playback and the playhead's four-a-second motion were not observed. The two
`.lyrics.json` write paths were read directly, and the model transforms are
covered by `timingModel.test.ts`.
