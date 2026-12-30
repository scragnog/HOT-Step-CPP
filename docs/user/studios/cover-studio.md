# Cover Studio

Make a new version of a recording. ACE-Step conditions its audio renderer on the
source; YuE2 transcribes the source into a lead sheet and composes from the
reviewed score. Stable Audio 3 transforms the source audio using a caption,
Transform strength, seed and optional DoRA adapter. Its output is instrumental
and follows the source's feel, with no melody guarantee. HeartMuLa's MuLaCover
mode uses the approved Prepare lead sheet, four style tag fields and lyrics;
it needs its separate non-commercial model pack.
YuE2 and HeartMuLa share a lead-sheet source picker for SheetSage2,
SheetSage2-Refined, MuScriptor, dettato and YourMT3+/ChordNet. Saved drafts keep their
source choice; MuScriptor and dettato chords are estimates.

![Cover Studio](../../images/hot-step-cover-studio.webp)


Style presets are shared with Create. Use **Presets** or **Manage presets** in the caption panel for ACE-Step, Flash, Stable Audio 3, YuE2 and the editable custom MM3 caption. Applying a preset replaces the caption without changing the source or lead sheet. In **Preset pool**, select styles and choose **Random from pool** to replace the caption, or **Add to queue** to queue a cover for each selected caption using the same prepared source and settings.

## Where to find it

Sidebar: **Cover Studio**, listed while ACE-Step 1.5, YuE2, Stable Audio 3, HeartMuLa, MiniMax-Music3 or ACE Music Flash is the
active backend. Each offers a different workflow. On backends without covers,
switching away while Cover Studio is open moves the app to Custom-Gen. You need to be signed in to upload
a source track. The [engine picker](../backends.md#switching-backends) appears once a second
backend is registered, so on a single-backend install this is not a decision you
have to make.

## Lead-sheet sources in Prepare

YuE2, HeartMuLa and Flash have the same **Lead-sheet source** picker in Prepare.
Unavailable sources stay selectable; the score panel says what is missing.

| Source | What needs installing |
|---|---|
| SheetSage2 | The SheetSage2 model in Model Manager. |
| SheetSage2-Refined | SheetSage2 and its Refined overlay in Model Manager. |
| MuScriptor | A MuScriptor transcription model, Beat This! and a build containing `ace-midi`. The readiness message names the chosen model and missing files. |
| dettato | All four dettato models (transcriber, grouper, drums and repairer, about 112 MB in total), Beat This! and a build containing `ace-midi`. They are not gated and need no token. Prepare runs dettato with the repairer on unless you switch **Evidence repairer** off under the picker; the choice is saved with the draft, and a draft from before the switch counts as on. With it off, the repairer's model is not needed. The readiness message names each missing model. |
| YourMT3+ / ChordNet | `yourmt3-F32.gguf` and `chordnet-F32.gguf` in the `muscriptor` folder of your models folder, Beat This! and a build containing `ace-midi`. You convert the two models yourself with `engine/tools/convert-yourmt3.py` and `convert-chordnet.py`. There is no download, because we cannot yet redistribute them. The readiness message names each missing file. |

A new draft uses the picker's choice, or snapshots the **Models** default if
you have not selected a source. Changing that default later does not change an
existing draft. Loading a saved draft restores its source; older drafts without
a choice use the source the server reports when opened.
Transcribing a Library recording also keeps a workflow draft, so approving its
score and changing its source use the same draft and current revision.

Changing the source or replacing the audio on an open draft clears its score
and approval. Review and approve the new sheet before rendering. Transcription
uses the draft's saved source. **Chords: estimated** means the chord symbols are
an estimate, as with MuScriptor and dettato. Check them against the recording before approving.
If transcription produces ABC without a readable tempo, the ABC stays editable;
add a tempo before trying to render.

Dataset sidecar scores and MusicXML imports remain editable and approvable
without installing a transcriber. A missing source model blocks transcription,
not approval of a supplied score. There is no MIDI Studio hand-off button;
MuScriptor and dettato can be selected directly here.

## HeartMuLa lead-sheet cover

Select HeartMuLa and open Cover Studio. Upload a source recording, then use
Prepare to review the lead sheet, confirm its structure and assign lyrics.
Approve the confirmed score before submitting. Prepare readiness is shared
with YuE2 and reports missing transcription models; a supplied ABC score
can be reviewed without installing a transcriber.

Enter **Topic**, **Genre**, **Instrument** and **Mood** separately. Each field
allows up to 512 characters; brackets, semicolons and line breaks are invalid.
Blank fields are allowed. These tags condition the style; captions and YuE2
adapters do not condition this mode. **Seed** is -1 for random, or a fixed whole
number. Tags and seed are saved with the cover draft separately from SA3 settings.
Use **Manage presets** to save the four fields as a named HeartMuLa cover preset;
at least one field must be filled. Applying a preset replaces all four fields,
including empty ones. The separate **Preset pool** can apply a random selection
or queue one cover per selected preset with the same prepared source. Other
engines' caption presets are kept separate.

Use Intro, Verse, Chorus, Bridge and Outro lyric section markers. Unmarked
lyrics start as Verse. An instrumental cover uses Intro. A cover stops at the
lead sheet's length, up to 300 seconds; the model can end it earlier. Trailing
padding does not extend the song.
When the length cap cuts the song, its last 1.5 seconds fade out. The approved ABC supplies melody, chords and tempo.
Chord roots and slash chords accept ASCII or Unicode flats and sharps, including
the symbols produced by SheetSage2 score parsing.
HeartMuLa uses the same confirmed score/lyrics checks as YuE2, with no YuE2
Build controls. HeartMuLa needs a source recording. MusicXML-only covers can be opened and rendered in YuE2.

The MuLaCover card in Model Manager and Cover Studio shows **CC BY-NC 4.0**:
weights and outputs are for non-commercial use. MuLaCover is a separate model
pack, not included in the normal HeartMuLa generation models. Download
**MuLaCover cover model** from the **HeartMuLa** tab in Model Manager. The pack
includes the HeartMuLa codec and tokenizer. A render needs the MuLaCover model
files and the Qwen3 Embedding BF16 text encoder; without them you can prepare and save drafts, and a submitted
render reports which file is missing.
Submission errors remain visible beside Generate cover and in the queue.

## ACE Music Flash lead-sheet cover

1. Select ACE Music Flash, open Cover Studio and upload a recording.
2. Use Prepare to transcribe the recording, review the score, and confirm
   the lyrics or choose Instrumental. Approve the score.
3. Enter a caption for the new arrangement. Choose a **Vocal language** or
   leave it on **Auto** to let Flash decide. The cover saves this choice.
   The language and plan caption in Create have no effect here.
   **Key shift** moves the score by
   up to 12 semitones in either direction. **Vocal octave** moves only the
   vocal melody, by up to two octaves in either direction.
4. Select **Generate Cover**. Flash uses the score's tempo, key and metre
   where the ABC headers provide them. After a cut, repeat or tempo change,
   Flash targets the approved score's length. It keeps the recording's length
   when the two are close, so a short tail survives, or when the score lacks
   timing information. The limit is 600 seconds.

## Stable Audio 3 audio transform

1. Select Stable Audio 3, open Cover Studio and upload a source recording.
   This mode needs an uploaded source. If you sent a Library track to the studio,
   upload its audio file to prepare it for the transform.
2. Enter a caption describing the instruments, genre, mood and production.
   You can choose a Lyric Studio artist and use **Draft caption** with the
   Source panel's Caption LLM provider. The caption stays editable.
3. Set **Transform** from 0.1, close to the source, to 0.9, a looser transform.
   The default is 0.3. This range belongs to Cover Studio; it does not change
   the separate StableStep post-processing strength.
4. Set **Seed** to -1 for random, or a fixed whole number for repeatable settings.
   Optionally pick one SA3 DoRA adapter from `models/sa3-adapters/`, used at
   strength 1. This picker is separate from StableStep's adapters.
5. Click **Transform audio**. The server queues the full-source transform and
   saves its result to the Library. **Cancel** cancels the active submission.

This is an instrumental audio transform. It follows the source's feel and does
not guarantee the melody. It does not use lyrics, a lead sheet, latent import,
timbre override or vocal language. Analysis, saved drafts and source separation
remain available. Separation is for inspection here; mixer changes do not alter
the full uploaded audio sent to the transform.

## MiniMax-Music3 covers

Load a recording in Cover Studio with MiniMax-Music3 active. Source preparation
runs automatically after upload, Library send or restoring a draft. The progress
strip shows metadata/BPM/key, lyrics and source caption. Dataset sidecars
supply BPM, key, lyrics and the matching `<stem>.mm3.txt` source caption. Otherwise
the usual source analysis supplies BPM/key and Music-Flamingo supplies lyrics
when installed. The facts line identifies the source of the analysis.

Choose **Encode source** to launder the source through MM3 and save its semantic codes
as a reference plank. This takes roughly the clip duration and about 14.5 GB of VRAM.
The rec7 model needs a source longer than about 5.5 seconds.
Install the missing encoder/rec7 files in Model Manager. When a saved plank matches
the source bytes, **Use saved encoding for this source** offers it without encoding.
It retains the original launder settings and caption. **Re-encode** always makes a
new plank. **Retry** restarts failed preparation.

**Source caption** is read-only until you choose **Edit source caption**. If no
sidecar caption exists, **Caption with Music-Flamingo** captions the recording
without starting an encode. The button explains when Music-Flamingo
is unavailable and directs you to Model Manager. A blank source caption uses a
neutral source description for laundering.

Choose a **Target artist**, **Album**, then **Caption source**. Only artists and
albums with an MM3 adapter assigned in Lyric Studio appear. Caption lookups run
only for those albums. The nearest-tempo track is selected first when available;
an album without captioned tracks uses **Custom**. Its caption keeps
the target genre and arrangement, with BPM, key and scale replaced by the source
facts. Choose **Custom** to edit the Caption box. An album's saved MM3 LM adapter
is selected in the top bar. If an album loses its adapter, the selection moves to
the artist's first eligible album, or clears if none remain.

**Mode**, at the top of the panel, picks how the cover uses the source. These are
experimental. On the test song every mode still breaks up in the chorus.

| Mode | What it does | Sliders (default) |
|---|---|---|
| **Pin** | Holds the source's semantic codes. Sounds closest to the original. | Match (100) |
| **Follow source** | On each frame the planner picks among the source's best candidate codes. Gives a cover with a different voice and genre over the same melody and chords. | Strength (0.9), Candidates (32), State fix (Off) |
| **Follow source, depth fix** | Follow source with **State fix** set to Depth. | the same, State fix Depth |
| **Follow source, stream fix** | Follow source with **State fix** set to Stream 0. | the same, State fix Stream 0 |
| **Product rule** | The candidates are weighed by both the planner and the source. | Weight (1.0), Candidates (32) |
| **State blend** | A Follow source cover moved part of the way back toward the source's own render. | Blend (25%), Strength (0.9), Candidates (32) |

Changing mode resets only that mode's sliders. The source preparation, seeds,
trim, caption and lyrics stay as they are. **Strength** is how often the source
wins on each frame; values well below 0.9 tend to cut out. **Candidates** is how
many of the source's codes per frame the planner may choose from. **State fix**
(Off, Depth, Stream 0, Both) adjusts the planner's state to agree with each chosen
code before the sound is made. The LM adapter in the top bar works with every mode.

The modes other than Pin need two extra files that encoding now writes beside the
plank: the source guide and the launder state. The launder state takes about
3.2 MB per second of source. A plank encoded before cover modes has neither, so
these modes show a notice and **Generate cover** stays disabled until you
**Re-encode**. A mode never falls back to Pin.

**Match** (Pin only) ranges from 0 to 100, default 100. At 100 the source semantic codes are
hard-pinned. Lower values allow more freedom: the semantic bias is
`round(10^(3 * Match/100))`, shown under the slider. Match 50 gives 32, 33 gives 10,
and 25 gives 6. Try 20 to 60 when the target artist needs more room.

**Continue after the pinned part** (Pin only, default off) lets the planner carry on
past the reference and end the song itself, up to the usual 300 s ceiling. Pair it
with **Trim to seconds** to keep only the opening: the cover follows the source for
those seconds, then writes its own continuation. Without it the cover is exactly as
long as the reference.

**Advanced** holds launder steps, default 30, and launder seed, default 42.
Seed -1 chooses a random value, saved in the plank sidecar. Change these or the
source caption, then Re-encode to apply them. **Trim to seconds** limits the
reference in every mode. **Seed**, **Planner seed** and **Generate cover** remain on the panel.
LM sampling and adapter scales come from the top bar. The saved song facts record
the mode and its sliders, launder settings, and the semantic bias when Match is below 100.

## Reopening a cover

A song Cover Studio made has **Reopen in Cover Studio** in its track menu. It opens
the setup that rendered that song: source recording, score, lyrics, engine, adapters,
style and seed. The engine is switched for you. It asks first if the cover already open
has unsaved changes, and it opens as a new cover, not over a saved one.

The song's own settings are used, so editing a saved cover afterwards changes nothing here.
Only what was stored comes back:

- If the source recording has been deleted, the rest opens and a message says so.
- A stem mix is not stored: the whole recording is loaded as the source.
- YuE2 and HeartMuLa scores need approving again, as with any reopened cover.
- Older covers, and songs saved from **Build by section**, open from the song alone, so
  some studio controls stay at their defaults.

## ACE workflow

1. Drop a source track of up to 200 MB into the upload zone (MP3, WAV, FLAC, OGG, M4A, Opus, AAC),
   or send one over from [Library](library.md) with "Use as cover source". A
   Library song uses its stored BPM and key when it has them. A
   `.latent`/`.hslat` file exported from an earlier HOT-Step generation can be
   imported instead of audio, and pre-fills lyrics, caption, BPM and key from its
   embedded metadata.
2. The upload runs metadata extraction (artist/title/album/duration) and Essentia
   BPM/key analysis automatically. Re-adding a file you already analysed in this
   browser reuses the cached result instead of re-analysing.
   An uploaded source is saved as a cover draft on the server. If you close and
   reopen Cover Studio, the draft keeps its source identity and analysis.
   The studio's fields autosave about a second after each change. If another
   editor changes the same autosaved draft, your next autosave creates a new
   draft. If an autosave fails, your edits stay in this browser and the next
   change tries again.

   Enter a cover name and choose **Save as** to keep the source, score, lyrics
   and settings together. The name and save status appear in the same bar.
   The first **Save as** of a new cover names the entry autosave already made;
   **Save as** on a named cover makes a second one. A named cover changes only
   when you press **Save**: nothing autosaves beside it, and unsaved edits stay
   in this browser. Opening it, or moving between steps and pages, is not an
   edit. **Edit ABC** and **Edit structure** keep your confirmations until you
   change something. Sending a Library song to Cover Studio starts another
   cover, after asking if the named one has unsaved edits.
   If you switched the source, the first save clears results tied to the old
   source. When prompted, press **Save** again to include the current source results.

   **Saved covers** shows the source, engine, last modified date and last step for each
   cover. YuE2, HeartMuLa and Flash can open each other's recording-based covers,
   keeping their settings and any YuE2 Build session. MusicXML-only covers open
   in YuE2. Other engines require the engine the cover was saved from. Reupload an
   uploaded source if its file is missing. **Rename** changes the name.
   **Duplicate** copies the saved preparation and settings. The copy starts
   its own section build, with its own takes. **Delete** asks for confirmation
   before removing the saved entry.

   During transcription you can open a saved cover or choose **New cover**.
   If you have unsaved edits, you can still back out. Going ahead cancels
   transcription. **Save** and **Save as** stay unavailable while it runs.

   **New cover** clears the source, score and lyrics and returns to Prepare.
   Your engine, adapter and voice choices carry over. If you have unsaved
   work, Cover Studio asks before clearing the form. When a render saves
   successfully, **Cover complete** appears above the workspace. Find the
   rendered song in **Library**.
3. Fix the analysis if Essentia got it wrong: the ÷2 / Detected / ×2 buttons and a
   free-text BPM box correct tempo halving or doubling, and a key dropdown
   overrides the detected key. The key override changes generation conditioning;
   it does not apply a DSP pitch shift to the recording. Use **Pitch Shift**
   in the cover settings to change the audio pitch.
   Turn off **Use detected BPM/key** to ignore detected, cached and dataset
   BPM/key results. Loading another recording then resets the BPM and key to
   120 BPM and C major and clears any manual overrides, so the previous song's
   values never carry over; type new values after the load. Source analysis may
   still run. The switch is remembered in this browser; turning it back on uses
   automatic values on the next load.
4. Optionally turn on Advanced Mode, pick a separation level and press **Split
   Stems** to split the source into stems, then mute or lower individual stems in
   the mixer that opens (**Configure Stems** reopens it). Splitting alone changes
   nothing: an untouched split recombines at full volume, which is the original
   audio.
5. Fill in artist and title and search Genius for lyrics, paste your own, or turn
   on Instrumental to skip lyrics entirely.
6. Pick a target artist tile (optional). It auto-fills the Style Description from
   that artist's profile or past generations, and if a matching album preset
   carries an adapter, loads that adapter (and its reference track, if any) for
   the render. Skip this and write the Style Description yourself for an
   artist-free cover. With an artist picked, the **Generate** button beside
   Style Description redrafts the caption with the provider chosen under
   **Caption LLM** in the source column.
7. Set Structure Fidelity, Source Preservation, Tempo Scale and Pitch Shift, and
   optionally a Timbre Reference track, then generate.

YuE2 saves the widths of the source, lyrics and score, and generation settings
columns in this browser. Drag the dividers to make room for the panel you are using.
Drag the divider below the lyrics to change the lead sheet height; that height is
saved too. Wide generation settings columns arrange controls side by side.

YuE2's **Render mode** offers Base YuE2 with a free-text Covering band label but no adapters, Existing Artist with a
trained Lyric Studio artist and album, and Custom with a covering band and hand-picked
AR composer and NAR renderer. Existing Artist lists only artists with at least one
album preset containing both YuE2 adapter paths. The selected mode and choices
are saved with the draft.

Custom starts with the AR and NAR adapters selected in the YuE2 model picker.
When no mode has been chosen yet and the picker holds both halves, Cover Studio
opens in Custom. Base never uses the picker's adapters; while the picker holds
one, a note above Render mode says so.

## Cover details in Library

Finished covers keep their Covering band label visible as a Tag on Library
cards and rows. YuE2's AR scale and VAE badges help compare takes. In the
track's **How it was made** panel, the Cover Studio group shows the covering
band and source artist, then, for a YuE2 cover, the stored source label and
identity, score voices, chord choice, tempo, key and cover CFG when available.
For an ACE-Step cover it shows the source ID, structure fidelity and source
preservation. MusicXML sources are identified as scores, without a
source audio ID. A source identity can be a stored URL or ID; a recording
hash is not currently saved with the song.

Export Params retains the stored cover metadata and YuE2 score. Edit still
opens Create and does not reload Cover Studio or its source; use
[Reopen in Cover Studio](#reopening-a-cover) for that.

## YuE2 workflow

1. Choose **Source Audio** or **Import MusicXML** in the left panel. Source Audio
   accepts a recording of at most 10 minutes, or a song sent from Library. A
   file over 100 MB is transcribed and aligned from a cached MP3 copy; the
   upload itself stops at 200 MB. Detected BPM and key are shown for reference; they do not change
   the YuE2 cover request. In MusicXML mode, choose a `.musicxml`, `.xml` or `.mxl` file
   of up to 8 MB, select a part when prompted, and review conversion warnings. Switching modes
   clears the previous source and its Prepare confirmations.
2. Uploading a recording or sending one from Library starts transcription
   after analysis and the dataset lookup, unless the dataset supplies a score.
   Returning to the studio or opening a saved cover does not start transcription.
   SheetSage2 writes the melody and detected chords into ABC,
   or SheetSage2-Refined when it is chosen in the YuE2 **Models** dropdown (it adds
   odd meters, slash and tension chords and, with **Keys with modes**, keys such as
   D Dorian; the key shift keeps the mode).
   The score panel shows queue and transcription progress, with **Cancel
   transcription** and **Retranscribe**; **Transcribe full score** is there if the automatic run was
   cancelled or failed. A source restored with the page is not transcribed again. SheetSage2 must be registered for automatic
   transcription; if it is missing, the panel shows the model setup guidance.
   In Source Audio mode you can also paste ABC (then **Apply ABC text**) or
   import MusicXML in the score editor to replace the transcribed ABC while
   keeping the source recording.
   In MusicXML mode the imported score already supplies ABC, without SheetSage2
   or a source recording. The file picker and drop area are in the left panel.
   Import writes the score in YuE2's own layout: the chosen part's melody on the
   Vocal voice, an Ins voice, 32nd-note lengths with ties, and pickup bars
   padded with rests. Tuplets round to the nearest 32nd with a warning. A grand
   staff starts with its top staff; choose another staff in the import picker.
   You can also choose a lyric verse. If the chosen verse is missing from the
   part, import uses verse 1 when present, then the first available verse; a
   part without lyrics imports without them. The first voice on the chosen staff supplies
   the melody. Other staves and parts fold into the single Ins line, which takes
   the highest sounding accompaniment note at each point. Repeats, alternate
   endings, D.C. and D.S. instructions play out before import. Key and meter
   changes remain in the score, and transposing
   instruments are written at sounding pitch. A later tempo change is ignored
   with a warning because YuE2 uses only the opening tempo. Long scores warn
   where YuE2's 5,120-token limit may cut them.
   Chord symbols in the file become chord symbols on the Vocal voice, written
   the way SheetSage2 writes them: at each change, and again at the start of
   every bar the chord carries into. A note that a change falls inside is split
   and tied, and a bar with no melody keeps its chord rather than becoming a
   rest. Roots are respelled for the key, as SheetSage2 does. Chord types
   YuE2 doesn't know are simplified to the nearest one it does (a ninth becomes
   a seventh), with a warning. When the file has no chord symbols, as most piano
   scores don't, chords are inferred for each bar, or each half bar where they
   change, from the other staves and parts. The warning says so; check them
   before confirming the structure, because the guess is a simple pitch-class match and can
   misread passing notes or name a seventh that isn't there. In MusicXML mode the
   score's title fills an empty Title field and its lyrics fill an empty lyrics
   box; text you have already typed is kept.
   Importing over an existing score asks before replacing it. Neither path uses
   source audio as an inference conditioning signal after approval.
   For a vocal cover, when Vocal has no sounding notes and Ins has a melody, YuE2 uses the instrument part as the vocal melody. A sounding Vocal part stays unchanged. An instrumental cover (Instrumental on, or no lyrics) also accepts a silent Vocal when Ins sounds; a score where nothing sounds still fails with "The transcriber heard no melody in this source".
3. Prepare the score in two steps, **1. Fix structure** then **2. Assign lyrics**
   (see [Prepare](#prepare-fix-the-structure-then-assign-lyrics)). Each step ends
   with a confirmation, and Generate stays disabled until both are current for the
   source. Editing the score or changing the source audio, stem mix or source mode
   withdraws them. Confirming the structure also approves the score for
   rendering, and the lead sheet then reads **Score approved**; if that approval
   fails, **Approve score** beside the step buttons tries again. The raw ABC editor is still there as an advanced editor in step
   1; a change made in it counts as a structure edit. **Chart**, beside **ABC**,
   shows the same score as bar cards grouped by section: click a bar to play from
   it, click a chord to edit or clear it, use **+ chord** to add one at the start
   of a bar, and click the tempo to change it (20 to 300 BPM). Those edits count
   as structure edits too. The lead sheet plays offline through the installed MIDI Studio
   SoundFont, such as GeneralUser GS. In Cover Studio, the Vocal voice uses Choir Aahs.
   Other voices follow their ABC MIDI programs and default to piano.
   Written drums and the optional bar click use MIDI percussion. If there is no
   SoundFont, the preview uses the bundled piano, choir and percussion samples
   and plays other MIDI programs on piano. The notation and section colours
   follow the app theme.

   Playing a score pauses the main player if it was playing. It resumes about
   a second after the score stops or ends. Loops and quick restarts keep it
   paused. Press **Play** on the main player yourself to cancel automatic resume.

   **MIDI**, beside the ABC/Chart
   switch, downloads the score as a MIDI file: the vocal and instrumental lines as
   separate tracks and the chord symbols as a comping track, at the score's tempo
   and meter, for a DAW or notation app.
   A score whose bars are mostly 2/4 shows a **Convert 2/4 to 4/4** button in step 1. It pairs
   every two 2/4 bars into one 4/4 bar, in every voice, and shows the result as a
   chart before anything changes. Each note keeps its pitch and timing: where a
   removed bar line would carry an accidental into the second half of the new
   bar, that note gets its own accidental. Section labels stay on their bars, and
   a 2/4 bar with no partner before a new section, a meter change or the end
   stays in 2/4. Turn on **First bar is a pickup** when the preview puts the
   downbeats mid-bar: bar 1 then stays in 2/4 and pairing starts at bar 2.
   **Apply 4/4** replaces this cover's score (the dataset's `.abc` is not
   changed), so the structure needs confirming again; step 1's **Undo** brings the
   2/4 score back. A score with repeats, endings, double bars, voice overlays,
   comments or lyric lines inside the music, or voices that disagree on their
   bars, is refused with the reason and left as it was. Transcription still
   writes the meter it detects.
   If the bar lines sit a beat off the song's downbeats, so the chords change and
   the vocal lands a beat early or late in each bar, use **A beat earlier** or
   **A beat later** under **Bar lines off?** in step 1. **Bar click** (on by
   default), beside the ABC/Chart switch, plays a click on beat 1 of every bar while the score plays:
   if the click lands a beat before the song's downbeat, move the bar lines later;
   a beat after, earlier. The preview's **−** and **+** change the shift a beat at
   a time, up to one beat short of a whole bar. Every note keeps its time: a note a new bar line cuts is tied across
   it, the first bar becomes a short pickup (later) or loses beats (earlier), and
   section starts move with their bar lines. **Apply** replaces this cover's score
   like the 2/4 conversion, so the structure needs confirming again, and the
   same notation limits apply, plus tuplets, grace notes and broken rhythms.
   For uploaded sources, transcription and approval use the draft's revision;
   a result from an older source or a cancelled transcription cannot replace the
   current score.
4. Paste lyrics or search by artist and title. To render without lyrics, mark
   every section Instrumental in step 2 of Prepare; **Mark every empty section
   Instrumental** does it in one go. The **Instrumental** switch in the settings
   column follows those assignments and cannot be set by itself; clicking it
   only says so. An Instrumental cover moves the melody to Ins whether or not
   re-planning is on; the score is already in hand. An instrument plays the
   score's Vocal melody instead of a wordless voice. The **Melody to Ins**
   choice, shown while Instrumental is on, sets where it goes. **Vocal wins**
   (the default) puts the melody on Ins: where both voices play at once the
   melody wins and Ins keeps only the notes it doesn't cover. **Resting Ins
   bars only** follows the YuE2 instrumental ComfyUI node: a sung bar moves
   only into a bar where Ins is wholly silent, and a bar where Ins already
   plays stays as it is, so that bar's melody is dropped. Vocal is muted in both
   modes and keeps its chord symbols. The style also gains "Instrumental" and
   "no vocals, no singing, no choir, no spoken words", including with an adapter pair. The
   generation log reports how many bars moved. Write a YuE2 style caption; Generate
   refuses to start without one, instrumental or not. With an adapter pair, you can
   choose a caption from its training tracks or the nearest detected BPM. The
   chosen caption fills the editable textarea, so later edits go into the render.
   Section edits and lyric assignment happen on the Prepare tab, described under
   [Prepare](#prepare-fix-the-structure-then-assign-lyrics) below. The old chip
   editor and the **Match sections to score** and **Match score to lyrics** buttons
   are gone. **Sections from lyrics** in step 1 re-sections the score from the
   lyrics, and the lyric suggestions in step 2 never rewrite the score.
   Prepare edits only this cover's draft. Dataset files are not touched.
   If a score has no markers, **Use the entire score as one section** creates
   a starting section. Select a section and use **Add section** to split it at
   a chosen bar. **Sections from written lyrics** uses the written `[tag]`
   lines and spaces them evenly across the score; check and move the boundaries
   afterwards. Replacing sections can clear existing lyric assignments.
   When a dataset song's tempo or key differs from the score's, Analysis
   shows the score's values with **Save to dataset**. After a confirmation it
   replaces the BPM and key in the song's `.txt`, keeping the old file as a backup.
   If the transcriber counted half or double time, use **½×** or **2×** next
   to the score tempo first; the button saves the adjusted value. For uploaded
   sources, the server calculates that tempo and key from the current ABC and
   applies the confirmed dataset save.
5. Pick the voice in **Render mode** (described above). With **Existing Artist**,
   select a Lyric Studio artist and, if it has more than one album with YuE2
   adapters, an **Album**; Cover Studio loads that album's AR and NAR adapters
   and uses the artist's name as the covering band. With **Custom**, choose both
   the **AR composer** and the **NAR renderer**; Generate waits until both are
   set. Base YuE2 and Custom take the name from **Covering band**. Downloads use the filename prepend from Lyric Studio settings,
   followed by the covering band and the title with its source-band cover suffix.
   The score settings **Voices**, **Keep chords**, **Tempo** and **Pitch Shift**
   default to both the vocal and instrumental lines, no chord symbols, free tempo
   and source key. Choose **Vocal melody only** if you
   want to omit the transcribed instrumental line; keep chords to preserve more
   of the original arrangement, retain or set tempo, or shift the key by up to
   twelve semitones. Keep chords also sets Chain of Thought: on, the render uses
   Full, so the chord symbols reach the composer; off, it uses Melody only. In
   MusicXML mode, Keep chords turns on by itself when the imported score has
   chord symbols, including inferred ones, and off when it has none; you can
   still change it. An Instrumental render keeps the chords on the Vocal voice
   when it moves the melody to Ins. Advanced **Condition strength** tightens style, lyrics and
   score together. Advanced **Lyric Timing (C6)** ties each lyric block to its score section's
   timing; Off by default, Soft and Hard stay selectable but condition strength 1 with either on
   ruins lyric adherence. Build by section ignores it: with a kept prefix it made each take
   replay the whole song so far one frame at a time. The reviewed full score stays available. Click
   **Generate cover** on the **Prepare** tab for a one-shot render; queued renders
   keep all five choices, selected pair, score and settings from that click
   even if the picker changes later.

### Prepare: fix the structure, then assign lyrics

The **Prepare** tab has two steps and a Ready state: **1. Fix structure**,
**2. Assign lyrics**, **Ready**. The order matters. Confirming the structure
freezes the score's sections, boundaries and labels, so pasting new words later
can never re-section the music. Lyrics then only choose which words go in which
section.

#### Step 1: Fix structure

A strip shows every section with its occurrence number, label, bar range and
duration, in one row that scrolls sideways when the song is long. Click a section
to select it; Shift-click, or Shift with the arrow keys, adds its neighbours. The
selected bars are highlighted in the chart and the notation. Clicking a section
also opens a small popup with the playback buttons (below); hovering the section
you last clicked brings it back, and clicking another section moves it there.
**Stop** is in the popup too.

Select one section to arrange its music. **Duplicate** adds a copy just after
it. To turn one verse into four, set **Total occurrences** to 4 and choose
**Repeat**. **Move section to…** puts the whole section at a new position.
Choose **Insert section…** to name a new section and place it before or after
the selection. You can copy the music of any section or insert bars of rests
to fill in the ABC editor. Each new section gets its own empty lyric slot.
Lyrics already assigned to a section follow it when you move it.

**Reset to transcription** restores the original score when it was saved with
the preparation. **Undo** brings your arrangement back.

When the transcription lumps several lyric sections together (one long "verse"
holding Verse 1, Verse 2 and a Pre-Chorus), and the pasted lyrics are tagged
correctly, click **Sections from lyrics** while editing the structure. The
button needs a Source Audio recording and lyrics, from the dataset, a Genius
search or a paste in step 2. It
aligns the lyrics to the source recording's vocal and starts a section at the
bar where each tagged block is sung, named after its tag. Sections with no
Vocal notes, such as an intro, interlude or outro, stay where they are. A block
it cannot place joins the section before it, and the message says how many. It
is one edit, so **Undo** puts the old sections back. Check the boundaries by
ear before confirming; the aligner can be a bar or two off.

The edits sit in two collapsed panels side by side, **Edit the selection** and
**Fix bar grouping**. Open one to use it; the open panel spans the width beneath
them.

- **Merge**: select adjacent sections and press Merge. The merged name starts as
  the first label; you can type another. Only the boundaries go. Every note, rest,
  chord and meter stays as it was, so three verse fragments become one verse even
  if their bars have mixed meters.
- **Split**: pick a bar and press **Split here**, naming the new section. The first
  section always starts at bar 1. **Move boundary here** moves the start of a
  section instead; a boundary cannot cross its neighbours or leave a section empty.
  The lead sheet numbers every bar, and while you edit the structure you can also
  drag a section's ▶ label on the lead sheet onto the bar where it should start.
- **Rename**: changes the label in the score, never the music or the words.
  Consecutive choruses can stay separate sections.
- **Delete section and its music** is tucked away on purpose. It warns how many
  bars and how much time it removes, and it turns recording alignment off (see
  below). Merging junk markers is the normal fix; deleting music is a different job.
- **Undo** and **Redo** cover every structure edit in one history, including
  boundary moves and bar regrouping.

**Fix bar grouping** rewrites a run of bars as bars of one meter, in every voice.
The step flags short bars inside the score (a warning, not an error: a short bar
can be deliberate); click a flagged bar number to open this panel on it. Choose **From bar**, **To bar** and the **New meter**, press
**Preview**, and look at the result before **Apply**. A run such as 3/4 + 4/4 + 1/4
holds eight quarter-note beats and becomes two 4/4 bars. Notes that cross a new
barline are split and tied, chord symbols keep their positions, and nothing
changes in time. Simply changing the meter marking would shift the music, so that
is never what this does. Nothing is applied automatically. It refuses, with the
reason shown and the score untouched, when:

- a section boundary would fall inside a new bar (move or merge that boundary first);
- the run's beats do not make a whole number of bars in the new meter;
- the voices do not line up on the same bars or meters;
- the key or tempo changes inside the run (regroup either side of the change);
- the run is already in that meter;
- the score uses notation it cannot read exactly, or the check that the result
  sounds the same as the original fails.

In the section popup, **Hear score** plays the selection with the built-in synthesizer. **Hear
recording (approximate)** plays the source recording from one bar before the
selection to its end. Its position is worked out from the score's own tempo, so it
can drift from the real recording; that is why it is labelled approximate. **Loop**
repeats the selected bars. The recording and the score never play together.
Section playback from the recording and recording-based lyric alignment require
a source recording and a score that follows it. Both turn off when you
duplicate, repeat, insert, reorder or delete music. You can still play the
score. Reset to transcription or undo those edits to use the recording again.

**Confirm structure & continue** stays pinned to the bottom of the column, so it is
always in view. It checks that the score has at least one section
and that its section names are usable as lyric tags (no square brackets), then
locks the structure. It does not need lyrics and does not start a transcription.
Changing the music or sections withdraws the confirmation. Moving syllables
in step 2 keeps it. Once the structure is locked, the same button reads
**Continue to lyrics**. You can still copy the locked ABC. Choose **Edit ABC** beside the
box from any step to return to step 1. This clears both confirmations. Apply
your changes, then confirm the structure and lyrics again.

#### Step 2: Assign lyrics

The left side holds the full lyrics text: paste it, or use **Load lyrics file
(.txt or .lrc)**. Until the structure is confirmed, the box is disabled and says
so. In the collapsed **Lyric Blocks** panel, your lyrics show as blocks, one per
`[Tag]` line. The tag
is only a hint about where the words were meant to go; it never renames a section.
If the file's tags describe a different number of sections, compare the two counts
in the warning. Go back to **Fix structure** to change the arrangement or keep
assigning words to the current sections.
The right side has one row for each section of the confirmed score, in order. Each
row shows its words, **Instrumental**, or **Needs words**, and a **Hear** button.
The notes and section boundaries stay locked while you assign words.

- Assign a block to a section from the block's **Assign to…** menu, drag it onto
  the row, or select a block and use **Put selected block here** on the row. Putting a block on a
  section that already has words asks whether to **Append** or **Swap**; it never
  silently replaces words. Several blocks can fill one section, in the order you
  set.
- **Split before line…** cuts a block at a line, **Join with next** merges two
  blocks. A block cannot span two sections until you split it. **Edit** changes
  a block's words; a line that opens with square brackets is refused because it
  reads as a tag.
- **Exclude** keeps a block in the draft without singing it. **Instrumental**
  marks a section as wordless, and **Mark every empty section Instrumental**
  does that for every section still without words.
- On arrival, matching section labels and lyric tags are paired automatically
  when both sides have the same number of occurrences. Case, spacing and a
  trailing colon do not affect the match. Existing assignments are kept, and
  the pairs remain editable. Empty tags are not paired automatically.
- Other suggestions are made when you first arrive at this step, as long as a
  section still needs words. When the source recording is available they use it
  (see below); otherwise they come from the tags and the order. They
  mark doubtful ones **not sure** and list blocks left unplaced. **Suggest from tags
  and order** makes them again at any time, for instance after discarding the
  recording suggestions. Pick which
  suggestions to take and press **Accept selected**, or **Discard**. These
  proposals are dropped if the score or lyrics
  change while they are being made.
- **Use the recording to improve suggestions** asks again using the recording.
  The arrival suggestions already do this when a recording is available. It listens to the vocal in the source recording
  to see where each block is sung. It takes longer, and the first run may need to separate the vocals. If it
  fails, you get the tag and order suggestions with a note. It is not offered when
  there is no recording or after a cut. Manual assignment always works.
- **Reuse these words for Chorus 2 and 3** appears when you pasted one chorus and
  the score has several. It shows the previews, and accepting makes independent
  copies: changing one later does not change the others. Words your paste repeats
  stay separate occurrences. Nothing is repeated without your say-so.
- **Update blocks from this text** (re-paste): edit the pasted text and apply it.
  Blocks whose text is unchanged keep their assignment. Anything changed or
  ambiguous, such as identical blocks that cannot be told apart, comes in
  unassigned for review. The structure stays confirmed.

In YuE2, choose **Align lyrics (estimate)** above the lead sheet after assigning
the words. It adds `w:` lines to the Vocal part using the assignments in score
order. Check the message for syllables that did not fit, skipped sections and
unmatched tags. **Syllable attachment lines** shows which note each syllable
starts on.

The estimate holds a syllable across slurred notes and writes `_` for the
held notes. Cyrillic word boundaries are estimated; use typed hyphens to set
them explicitly when needed.

Drag a syllable or focus it and press Left or Right. Following syllables in the section move
with it. Hold Alt (Option on Mac) to move just one to a free note. Hold
Alt+Shift to stretch it to a free note or stack it with another syllable.
Each move is one **Undo** step. Changing assigned words or sections clears
the alignment across the score. Align again, or undo the change to restore it.
To start over without changing the words, choose **Clear syllable alignment**.
Confirm the lyrics again after a move to send the updated ABC to Generate or Build.

The collapsed **What will be sent, in score order** panel shows exactly the lyrics a
render receives. **Confirm lyrics & finish** is pinned to the bottom of the column
and needs every section to have words or
be Instrumental, and every block to be used or excluded. Changing any words,
assignments or Instrumental and Excluded choices withdraws the lyrics confirmation
only.

#### Ready, and going back

Ready means the structure and the lyrics are both confirmed. Generate and Build by
section use that exact score and these exact lyrics. The server checks both
confirmations again on submit: a render whose score or lyrics no longer match, or
whose Instrumental switch contradicts the lyrics (all sections Instrumental, or
none), is refused with the reason.

**Edit structure** unlocks step 1, and rendering stays off while it is open. A
section whose music, label (a rename included) or boundary
changed loses its assignment and is flagged for review; its words return to
Unassigned rather than disappearing. Unchanged sections keep theirs. Confirm the
structure again, then resolve the flags in step 2. Switching to a different source
starts a separate preparation. If a new score replaces your preparation (for
example a fresh transcription), a note offers **Restore the previous
preparation**.

#### Drafts from before this flow

An older draft opens in the new flow without transcribing anything. Its saved
score and lyrics carry over. When the lyric tags match the score's sections one
for one, each block is proposed for its section (a tag with no words proposes
Instrumental). If they do not match, every block starts Unassigned and none is
lost. Old drafts need the two confirmations once, even if their score was approved
before. Cuts from an earlier version are treated as cuts, so recording playback
and recording suggestions stay off for those scores.

### Build by section

For a one-shot cover, **Generate cover** renders the song in one go. Choose
**Build by section** on **Prepare** to compare takes a few sections at a time.
It opens the **Build** tab, using the approved score, lyrics and settings from
Prepare. Finish preparing those before generating the first takes.
Before each take or preview, and before a Training Studio refine preview, the app frees the VRAM of the other model families (ACE-Step, MiniMax-Music3) and waits for each to confirm, so YuE2 does not load beside a resident model. The title at
the top reads covering artist, then song, as the saved track is named.

1. Two bars show the song. The **Source** bar is the score as it is, and never
   changes. The **Song** bar is the output you are building. It starts empty:
   click a source section to add it to the end of the song, and click it again to
   repeat it (a repeated chorus is its own entry on the Song bar). Hovering a
   source section opens the same playback popup as on Prepare: **Hear score**,
   **Hear recording (approximate)**, **Stop** and **Loop**. The source section
   after the song's last one has a dashed outline and reads **next in source**,
   so you can see where the original goes next; you don't have to use it. Added sections
   arrive selected, so Generate is ready straight away; adding the score's last
   section also ticks **Ends the song**, which you can untick. Built sections
   have ticks and start times, the next one has an arrow, and the rest are planned.
   Hover a planned section to move it earlier or later, or remove it; removing the
   only section, with nothing kept, goes back to an empty Song bar. Built
   sections are locked until you undo back to them. Click a planned section to
   build up to it, and click the last selected one again to clear the selection
   (Generate then waits for one); its lyrics, and those of the planned sections before it, appear
   beside the takes. You don't have to decide what follows: until the song is
   marked as ending, each take runs a few seconds into the section that follows
   its last one in the source, so the next take has a seam to start from, and
   that section is not added to your song. Each planned section's lyrics carry a
   vocal octave choice: **Vocal 8ve up** or **Vocal 8ve down** moves that
   section's vocal line an octave in the score its takes are sent, so a last
   chorus can go up while the first stays as written. It applies to that entry
   only, is refused while takes render, and is locked once the section is built.
   The Song bar shows the choice as **8ve up** or **8ve down**. Tick **Ends the song** before building
   the last section so its take composes an ending instead. A take of the score's
   own last section ends there either way. Only a kept take that
   really composed an ending locks the song; one that ran on into the next source
   section does not, so you can still add sections or untick **Ends the song**
   after removing what followed it. Editing the plan is refused while
   takes render. A take whose own sections the edit changes can no longer be
   kept; one that composed an ending stays keepable only while the song still
   ends after it. The
   plan is saved with the build, so it survives a reload and is what **Render
   Final Song** renders.
2. Choose 1 to 10 takes (4 by default), then press **Generate N takes of A → B**, with the
   count and section names shown for your selection. Each take uses a fresh seed,
   continues everything kept so far, and stops a little beyond the chosen range.
   Takes render in groups of up to four, with one audio result per seed. Ten
   takes run as 4 + 4 + 2, and each group finishes before the next starts.
   The pending row shows the running group's shared stage and percentage, plus
   the total takes remaining. **Cancel** stops that group and skips later groups;
   earlier completed takes stay available. Wait for the pending row to clear
   before generating again.
   If a group fails or returns a missing or mismatched track, none of that
   group's takes are added and later groups stop. Earlier completed takes stay.
   Builds also work with **Condition strength** values other than 1.

   **Caption** (at the foot of the lyrics column, under the sections' lyrics)
   starts as the build's caption for each section. Edit it to steer this section's takes, for example "quiet,
   acoustic guitar, whispers" for a breakdown; the next section starts from the
   build's caption again, and the reset button beside the field puts it back. It
   changes what the composer writes (the AR) for those takes, and an adapter's
   trigger is still added. The sound is rendered (the NAR) from the whole song
   under one caption, so a take's preview plays everything, kept sections
   included, under its own caption, and **Render Final Song** renders the whole
   song under the build's caption. So a section can be written differently, but its
   timbre leans on that one caption, and joins between sections composed under
   different captions may be audible. Hover a take's
   name to see the prompt it was sent; ✎ marks a take with its own caption.

   For a stretch the model makes up itself, pick a length (2, 4, 8 or 16 bars)
   beside **+ Improv**, above the Source bar, and press it. An Improv section joins
   the end of the Song bar and can be moved, removed and built like any other.
   It sings nothing and holds that many bars of rests in the meter in force where
   it lands. While a take composes those bars, the composer can't see the score
   or the lyrics, only the caption, the key, meter and tempo, and what it has
   already played. The score and lyrics come back at the section's end, so the
   next section follows the score again. A caption for those takes steers what it
   plays. Under **Condition strength** other than 1, the guidance leaves the score
   out of both sides as well, so it strengthens the caption there. The take may
   lose its place or end early after the improv; generate a few and keep one that
   comes back in. A score section you label `% Improv` yourself on Prepare is
   built the same way.

   The lyrics beside the takes are editable: one box per chosen section, showing
   the lines it sings without its tag. An instrumental section shows none. Edits
   apply to that section only, when you press Generate, so a second chorus can
   sing other words than the first without touching it, and neither the Prepare
   page nor the dataset's lyrics file changes. A section's lines cannot hold a
   tag line such as `[verse]`. **Reset** sings the build's lyrics for that
   section again. Edits are refused while takes are rendering (cancel or wait),
   built sections keep the lines they were built with, and takes made with the
   old lines stay listed with **Keep** disabled. **Use Prepare lyrics** puts the
   Prepare page's text back for every section not yet built.
3. Play each take to compare it. Preview starts four seconds before its first new
   section, where available, so you can hear the join. A take renders only that
   lead-in and its new part, not the whole song again, so late sections take
   about as long as early ones. The composer still hears everything kept. Takes covering the first
   section play from the beginning. Each card shows a waveform, playhead and the new part's length.
   The play button pauses and resumes from the same spot. Tap or drag along the
   waveform to play from that point, lead-in included; the playhead shows where you are.
   Playback stops when you keep, delete the take being played, undo, or leave
   the page. **Keep** adds that take to the build and advances to the next
   section. Use the trash button to delete an unwanted candidate.

   To crop a take, play it and press **End at playhead** (and, on a take of the first section, **Start
   at playhead**). What is cut is dimmed, with a red line at the end and, on a
   first-section take, a green line at the start. The end stays in the part
   that take composed, and the start at least a second before it. An end inside
   a section asks what the next take does: compose that section again from the
   cut, or move on to the next section there. While the song is still open and
   nothing follows, moving on means the next section you add starts at the cut.
   While the song is still open, a take runs on a few seconds into the next
   section in the score. An end inside that part asks the same question: keep
   it up to the cut, so the next take carries that section on from there, or
   drop it, so the next take starts that section afresh. Keeping it means the
   next section you build must be that one; add it to the Song bar first.
   Choosing either keeps the take and cuts it at once; composing again also
   queues new takes from the cut, as many as the take count shows, with that
   take's caption.
   For a cut that needs no answer, press **Keep**. **No crop** clears the crop. The next takes continue from exactly the cropped audio. The start
   only changes the saved song: **Render Final Song** starts there with a
   half-second fade in, and **Play build** starts there too. The audio before it
   still feeds the composer, so later takes are unaffected.
   A line under the Song bar shows a stored start or a cropped last keep, with
   **Start from the top** and **Undo crop** to take either back. To crop what is
   already kept, press **Crop previous section** at the top of the Takes box: it
   opens the last kept take, uncropped, with the same waveform, and **Apply**
   cuts it (choosing **No crop** and applying undoes a crop). Takes already made
   from it stop being keepable. Takes made before a crop can no longer be kept
   until the build they continued is back. Adding, removing or moving sections
   after the ones a take composed leaves it keepable.
4. Repeat for the remaining sections. Because takes hold only their own part,
   **Render the build so far** (on the Song bar) renders everything kept once,
   which is quicker than a take since nothing is composed; then **Play build**
   plays it, and clicking a built section plays from its start. After another
   keep the button comes back to render again. A failed render shows **Build
   render failed**; hover it for the reason. To undo a keep, open **Build
   actions** and choose **Undo last keep**. A built section's undo button rolls
   back far enough to build that section again.

5. When every section is built, press **Render Final Song** in the Takes box.
   It submits the kept audio codes as an ordinary generation job, with the usual
   post-processing and Library save. To render before the song is
   finished, open **Build actions** and choose **Save the song so far**. Once
   the song is saved, the build clears so the next Build starts fresh. If the
   render fails, is cancelled or times out, the build stays so you can try again.

**Follow source** (YuE2, audio sources only, off by default) lets the recording
itself steer the composer, not just its transcribed score. The real-audio tokenizer
reads the source and lists, for every 40 ms, the semantic codes that best describe
it; the composer then leans toward those. **Source adherence** (0 to 1, default
0.5) is the share of each moment taken from the source: on a 20-second test, 0.5
kept 83% of the render on the source's top codes and 1.0 kept all of it.
**Source tokenizer**, below it, picks the real-audio tokenizer that reads the
recording: v9 (`yue2-tok-f16`, the default) or WannabeTokenizer V1, V2 or V3 by
ManyOtherFunctions (`yue2-wannabe-v1-f16`, `yue2-wannabe-v2-f16`,
`yue2-wannabe-v3-f16`). Each is a separate download from the Model Manager. v9
first brings the recording to -14 LUFS. WannabeTokenizer V1 and V2 read it at its
own level. V3 moves a recording whose gated RMS level is outside -19 to -13 dBFS
to the nearer edge of that range, with one gain for the whole song, and reads
anything inside it as it is. Reading a recording takes a
few seconds the first time and is cached after that, separately per tokenizer. Follow
source switches itself off while the pitch is shifted or a BPM is set, because
the guide carries the source's own key and timing and would pull the render back
to them. Build by section does not use it yet.

Under **Advanced**, with Follow source on: **Source candidates** (1 to 64,
default 32) is how many of the tokenizer's best codes per moment count as the
source; fewer follows it more literally. **Only source candidates** forbids every
other code, so adherence only decides how the composer picks among them.
**Adherence over the song** shapes adherence from start to end (Flat, Rising,
Falling, Arc, Dip), and **Adherence wobble** swings it up and down with a period
and depth, so the render drifts away from the source and back.

**Renderer** (YuE2 covers) picks what turns the composed cover into audio. **YuE2** is
its own renderer. **Flash DiT** has ACE Music Flash render the same music, so the cover
keeps YuE2's melody and word timing with Flash's sound. The choice belongs to Cover
Studio and to the saved cover, and is not shared with Create. Build by section always
renders with YuE2. What Flash is given and its 10 minute limit are under
[YuE2](../backends.md#yue2).

**AR strength** (0 to 10, default 0.6) is Cover Studio's own setting, shown on
both Prepare and Build. It replaces the adapter picker's AR scale for every
Cover render, including 0. Values above 0.6 hurt adherence to the score: on
one seed, 1.0 matched 11% of chords against 89% at 0.6.

A row of settings sits at the top of the Build tab: **Voices**, **Tempo** (with
**Target BPM** when set), **Pitch Shift**, **Condition strength** and **AR
strength**, the same controls and explanations as on Prepare. Before a build
exists they are Prepare's settings and change at once. Once a build exists it
has its own copy: change the row, then choose **Apply**. Until the first keep,
Apply rewrites the build's score and request with the new settings, keeps the
planned sections, and Prepare follows. If the rewritten score's sections no
longer match, the plan goes back to the score's order. Takes made before it can no longer be
kept. After a keep, the kept audio was composed under the old settings, so the
row folds to one line saying the settings are locked and listing them. **Change**
opens it again, and its button becomes **Start a fresh build with these**: it sets
them on Prepare and leaves the current build. The row is locked while takes are
rendering, AR strength included.

Edits on Prepare do not change a build that exists. Choose **Start over** in
Build actions or beside **Build in progress** on Prepare to start a new build
from Prepare. **Open** on Prepare returns to the existing build.

**Delete build** in Build actions removes the whole build from disk, with every
take, after a confirm, and returns to the empty state. It is refused while takes
or the Play build render are rendering, and while a Save song render for the
build is queued or running; try again once those finish.

A take's seed reproduces its composition only with the same group size. The
same seed rendered alone can differ from one rendered in a group of four.

YuE2 does not use ACE's fidelity, source-preservation/noise, NoFSQ, timbre or
latent controls. Its source BPM/key fields are metadata. The source **Tempo fix**
buttons halve or double the current BPM, including a manual override, within
20 to 300 BPM. **Use detected BPM/key** also applies to YuE2 source loads.
These controls do not change the reviewed ABC notes, key or tempo. Hover
**Source key behavior** for the active backend's explanation.
The YuE2 score tempo and pitch controls
change ABC before composition, rather than source audio. A completed YuE2 cover
uses the ordinary generation queue and appears in Library. Its saved job records
the source kind, a recording identity for Source Audio, the reviewed full score,
the five render choices and the ABC actually rendered. MusicXML mode has no
recording identity; its title comes from the score unless you edit the Title
field, while lyrics and style come from the fields you set. YuE2 ends duration
when its model finishes the song.

On either backend, after the file upload finishes, Cover Studio shows
**Analyzing BPM & Key...** while it opens the source. When its audio exactly matches one unambiguous dataset track and
that track's sidecar has valid BPM and key, it uses those values without running
Essentia and marks them **from dataset**. Cover Studio also reads eligible dataset
lyrics, labels them **Lyrics from dataset · editable**, disables the Genius
lookup, and lets you edit them. On ACE-Step, an instrumental sidecar turns on
Instrumental. If the sidecar is absent or incomplete, the
usual lookup and analysis path applies. Dataset lyrics are recorded as such in
the cover's generation parameters until you edit them. A saved `<stem>.abc`
beside the dataset audio opens in the score editor without a transcription job,
labelled **Score from dataset · editable**. A transcription of a dataset song
that succeeds saves its score there, so **Retranscribe** replaces the saved one.

## ACE-Step controls

| Control | What it does |
|---|---|
| Source Audio | Upload zone for the reference track. Drag-drop or click to browse. |
| Latent import | Alternative to Source Audio: load a `.latent`/`.hslat` file and reuse its embedded lyrics/caption/BPM/key. |
| Timbre Reference (optional) | A second reference track (upload or pick from saved references) fed to the engine as a DiT timbre conditioner, independent of any adapter's own reference track. |
| Tempo fix: ÷2 / Detected / ×2 | Corrects Essentia's common tempo halving/doubling error. |
| Custom (BPM) | Free-text BPM override, 20 to 300, replaces the corrected detected value. |
| Key fix | Dropdown of all 24 major/minor keys, overrides the detected key. |
| Language | Vocal language used for the generation. |
| Advanced Mode | Splits the source into stems (SuperSep, selectable separation level), then opens a mixer for muting or attenuating individual stems before generation. |
| Target Artist (optional) | Grid of Lyric Studio artists. Selecting one auto-fills Style Description and, when available, an album adapter preset. |
| Album | Appears when the selected artist has more than one album preset with an adapter; picks which one to apply. |
| Style Description | Free-text caption for genre, instruments, vocal style, production and mood. Auto-filled from the target artist, always editable. Its Generate button, shown once an artist is picked, redrafts it with the selected Caption LLM provider on demand; the same provider fills it automatically on artist selection when no existing caption is found. |
| Instrumental | Skips the lyrics requirement and sends the track as instrumental. |
| Structure Fidelity | 0 to 1, default 0.5. How closely the output follows the source's arrangement. |
| Source Preservation | 0 to 1, default 0. "0 = fresh generation from noise, 1 = closely preserve the original." Above 0, a Noise Method choice appears. Classic (Truncate), the default, drops the early steps and runs the rest. Full Denoise (Rescale) runs the same number of steps, spaced by the selected scheduler across the remaining range. |
| NoFSQ Mode | Toggle. Skips FSQ quantization for a result closer to the source. |
| Tempo Scale | 0.5x to 2.0x, default 1.0. Scales the target BPM from the (corrected) source BPM. |
| Pitch Shift | -12 to +12 semitones, default 0. Shows the transposed target key live. |

Every slider's value is click-to-edit: click the number next to a slider to type
an exact figure instead of dragging. A reset arrow appears beside a label whenever
its value has moved from the default; click it to snap that one field back.

## Tips and limits

- Cover generation needs ACE-Step 1.5, YuE2, Stable Audio 3, MiniMax-Music3 or
  HeartMuLa active. HeartMuLa covers also need the MuLaCover model pack.
- For ACE-Step and YuE2, splitting into stems is step one of two. The split by itself does not change the
  render; the mixer is where muting or lowering a stem actually removes it from
  the cover.
- When training pauses the engine, the banner names the job holding it. Retry engine-dependent work when the job finishes.
- For ACE-Step, BPM/key detection depends on the bundled Essentia analyzer. If it returns a
  wrong value, use the tempo-fix and key-fix controls above to correct it. If it
  fails outright, the source loads with no detected-BPM/key panel at all and
  generation falls back to a default of 120 BPM.
- Source filename, detected metadata and lyrics are cached in the browser, so
  re-uploading a track you already analysed here skips analysis and reuses the
  cache.
- Covers queue rather than block the UI: you can adjust settings and start another
  cover while one is still rendering. You can mix engines in the same queue.
  The queue finishes work on the active engine before switching to the next.
  If you changed engines yourself, a waiting cover may need you to select its
  engine again.
  Uploaded-source covers are submitted to the
  server as soon as you start them, so a queued cover remains there if you close
  or reload the page.
- For ACE-Step, if Whisper lyric transcription is enabled in [generation](../generation.md)
  settings, generated covers get the same LRC-synced lyrics as any other track.
- Finished covers save to the library tagged with their source, alongside every
  other generation; open [Library](library.md) to find, play or export one.

Artist, lyrics-set and preset lists reuse recent results when you return.
Transcription and section-build status refresh while active and stop at the
end. Returning to Cover Studio does not start a new transcription or render;
your lyric edits and queued execution remain separate from list refreshes.

## Related

- [Create](create.md)
- [Repaint Studio](repaint-studio.md)
- [Library](library.md)
- [Generation](../generation.md)
- [Backends](../backends.md)
- [Adapters](../adapters.md)

YuE2 covers and new section builds capture the model picker settings with the adapter pair and AR strength chosen in Cover Studio. Changing a strength takes effect when the model next loads.
