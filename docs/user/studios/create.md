# Custom-Gen

Full manual song generation: type or paste a style description and lyrics, set BPM, key and the
other music parameters by hand, then queue the render. Reach for it when you want direct control
over every field instead of the genre-picker shortcuts in Auto-Gen, or when refining a song that
arrived here from Lyric Studio or Auto-Gen's preview screen.

For Flash, the plan picks BPM, key, time signature and language for any field you
leave on **Plan decides**. Use **Plan caption** to replace the written plan's
description. **Use plan caption in later prompts** also replaces the caption in the
score and music prompts.

For a single YuE2 song, Library's Edit action reproduces it exactly with the same model
and adapters. For a song generated in a batch, Edit restores its score and seeds but
renders a new performance: a song composed beside others does not decode the same as
that song composed alone.

Edit restores the track's rendered seed and NAR noise seed, and sets the song and
variation counts to one. If the engine received a score, including one selected by
auto-replan, Edit sends that saved score byte for byte. If the
engine planned and composed in one call, Edit leaves the score input empty and restores
the auto-replan setting so planning consumes the same random draws before composing.
The saved score remains available for display in both cases.

Older songs use their saved score-provenance flags when available. Without those flags,
Edit leaves the score input empty and plans again. Missing scores or settings cannot be
recovered, so exact reproduction of those older songs is not guaranteed.

For YuE2, **Continue from recording (experimental)** uploads audio and selects its start
and end in seconds. The default starts at the beginning and uses up to 10 seconds in
Classic or 20 seconds in Tiers, limited by the recording's length.
Choose up to 30 seconds, then Generate. YuE2 tokenizes the recording, uses the selected
section as the beginning of a new song, and continues composing with score planning off.
The prefix is synthesized again, so it will differ from the original audio. Listening
checks found it works on simple material and HOT-Step renders, but is unreliable on real
vocal recordings, with smeared starts and looping passages. The feature renders one
song per job; the variation count still applies. It cannot be combined with a cover or a
build session. The selected recording section belongs only to Custom-Gen; it does not
change Cover Studio's requests. Library's Edit action restores the saved section for a
continuation, and clears it for an ordinary YuE2 song. Style and lyrics may both be empty for YuE2.

![Custom-Gen](../../images/studio-create.webp)
<!-- screenshot: needed -->

## Where to find it

The "Custom-Gen" entry in the sidebar, in the Create section above Library. It is the app's
default view, at `/`. The engine must be ready before you can submit; the app shows a "not
ready" error otherwise, and a "paused for training preprocessing" error if a training job
currently owns the GPU. While renders run, the sidebar entry carries a badge with the number of
running jobs and the active one's progress.

Which model, adapter and sampler settings a generation uses come from the global parameter bar
above this panel, not from anything on this page, see [Generation](../generation.md). Some
sections described below only appear for a particular active backend (ACE-Step 1.5,
MiniMax-Music3, YuE2 or Stable Audio 3), chosen with the engine picker at the top of the
sidebar, see [Backends](../backends.md).

## Workflow

1. Write a **Style Description**, or pick one from **Presets** for a ready-made ensemble
   description and edit it from there. Optionally add a **LoRA** trigger word and turn on
   **Beat I/O** for a percussive intro/outro. Both `{a|b|c}` wildcard syntax and the LoRA trigger
   prefix apply here. YuE2 shows neither: its adapters carry their own trigger word.
2. Optionally expand **Song Info** to set an Artist, Title and Subject.
3. Turn on **Instrumental**, or leave it off and write **Lyrics** (with `[Verse]`, `[Chorus]` and
   the other section tags).
4. Optionally add a **Negative Prompt** of what to avoid in the output (folded away on YuE2,
   which does not use it).
5. On MiniMax-Music3, if this song arrived from Lyric Studio carrying its training album's own
   captions, pick a **Caption source**; otherwise click **Compose Caption** to turn the style
   description into a MiniMax-Music3 Structured Caption.
6. On YuE2, open **Dataset Caption Options** under the Style Description to pick a **Dataset**
   and, once it has captioned tracks, a **Caption source**, the same three-way choice as
   MiniMax-Music3's, and the tags it offers.
7. Under **Music Parameters**, set **BPM**, **Duration**, **Key**, **Time Sig**, **Vocal
   Gender** and **Language** as needed. Which of these appear depends on the active backend, see the Controls table.
8. On ACE-Step 1.5, optionally import a **.latent** file to continue from a saved latent instead
   of a fresh prompt. Expand **Cover Art** to override the auto-generated art subject.
9. Or skip steps 1 to 7 entirely: click **Generate with AI** in the header, give it a
   genre/style, a subject or both, and let a configured LLM write the caption, lyrics, title and
   metadata.
10. Click **Generate** (**Queue Generation**, with a running count, once another job is already
    rendering). On YuE2, if "Preview the score first" is on in the global parameter bar and no
    lead sheet is pasted into its Lead sheet (ABC) box, this opens a lead sheet preview instead
    of queuing a render.
11. The song appears in the Generations list beside the panel and in [Library](library.md) once
    it finishes, tagged as having come from Custom-Gen.

To compare arrangements in Classic, open **Preset pool** below Style Description.
Choose styles from **My presets** and **Built-in presets**. **Random from pool**
replaces the text in the box. **Add to queue** shows how many jobs it will submit
and leaves the box alone. Each job gets the same lyrics and settings, including the
engine batch size. The preset supplies the entire style, without the LoRA prefix,
Beat I/O text or a composed MM3 caption.

On YuE2, turn off **Preview the score first** for a pool that needs planning.
If you supply a lead sheet, check that the key and tempo match every selected
preset. A conflict blocks the whole pool and names the preset to check.

The form's content, metadata and caption-source choices (MiniMax-Music3 track pick, YuE2
dataset and track pick) also save to a server draft, together with the active backend. Saving
and **Load saved draft** follow the same rules as Cover and Repaint. If another editor changes
the same autosaved draft, your next autosave creates a new draft. If a save fails, your edits
stay in this browser. A draft loads only on the backend it was saved with. The picker tells
you which backend to switch to.

Open **Drafts** under Generate to find the draft controls. On YuE2, enter a draft name and
choose **Save as** to save the current form and make that snapshot the loaded draft. The
controls show its name and whether the form has unsaved changes. Edits to a named draft
autosave to a separate working copy. Use **Save** to update the loaded named draft. Every fold in this
column (Song Info, Negative Prompt, Dataset Caption Options, Drafts) remembers whether it was
open.

## Controls

| Control | What it does |
|---|---|
| Style Description | The starting caption. MiniMax-Music3 uses the separate MM3 caption when one is filled in. Supports `{a|b|c}` wildcards. The `{·} expand` button resolves them once in place. `auto` resolves them at Generate time using the DiT seed or a fresh draw when the seed is randomised. YuE2 omits `auto`. Drag the bottom edge to resize the box, like Lyrics. A locked MiniMax-Music3 or YuE2 caption source shows its dataset caption here and makes the field read-only. |
| Presets | A button at the right of the Style Description title that opens built-in ensemble descriptions and your saved presets. Use Manage presets to save the current Style Description under a name, rename it, overwrite it with the current text, or delete it. Saved presets are shared by both Create layouts and stored on the server across browser sessions. Picking one writes it into the Style Description, replacing what was there; typing in the box afterwards clears the selection. Hidden while a caption source is locked. Handy with a lead sheet, where the melody and chords are already fixed and only the arrangement is left to say. |
| Preset pool (Classic) | Pick a random style or queue one job per selected preset. This browser remembers the selection. Hidden for locked captions and HeartMuLa tags. |
| Genres | A second small button beside Presets that opens a searchable list of the built-in genres (the same dictionary Insta-Gen uses, grouped by family in the hint line). Picking one adds it to the end of the Style Description as ", Genre" instead of replacing the text, so several can be stacked; a genre already in the box is skipped. Hidden while a caption source is locked and in HeartMuLa tags mode. |
| LoRA | A trigger word prepended to the style description before it is sent, for adapters that need one typed rather than embedded in the file. If the description already starts with that complete trigger, for example on a reused song, it is not added a second time. Not shown on YuE2: a YuE2 adapter without an embedded trigger takes one in the Adapters dropdown instead (see [Adapters](../adapters.md)). |
| Beat I/O | Appends a request for a clean percussive intro and outro (1, 2, 4 or 8 bars) to the style description, for DJ mixing. Not shown on YuE2. |
| Song Info (Artist / Title / Subject) | Optional metadata, collapsed by default. Fills in and expands when a song arrives with any of these set: Lyric Studio sends all three, Auto-Gen sends a title when its LLM wrote one. |
| Instrumental (no vocals) | Sends `[Instrumental]` as the lyrics and hides the Lyrics box. |
| Lyrics | Full lyric text with section tags. Supports the same wildcard syntax and expand/auto controls as Style Description. Hidden while Instrumental is on. |
| Negative Prompt | Free-text description of what to avoid, for example "jazz, acoustic, slow, ambient, piano". Only ACE-Step 1.5 has a negative prompt input; MiniMax-Music3, YuE2 and Stable Audio 3 report none. On YuE2 the box sits in a fold, collapsed by default. |
| Caption source (MiniMax-Music3) | Only shown for a song sent from Lyric Studio with its album's captioned tracks attached. Automatic from dataset picks the track whose BPM is closest to yours; a named Track uses that track's own Structured Caption verbatim; Custom uses this song's own caption, editable. Dismiss removes the picker for this panel. |
| Compose Caption (MiniMax-Music3) | Builds an editable MM3 caption from the Style Description using MiniMax's 1,000 reference captions. Other engines use the original Style Description, and switching back to MM3 restores the composed caption. Edit the Style Description to start a new brief, or use **Reset** beside the MM3 caption to return to the original brief. The composer shows the genre, the number of reference captions used, and any warnings. The dice button composes again with a new seed. Compose is disabled for an empty or already structured Style Description and hidden while a caption source is locked. |
| Dataset Caption Options (YuE2) | A fold under the Style Description, open by default. The tag chips sit in a box four rows tall that scrolls, and a leading "and" is dropped from each tag. Dataset picks which training dataset's captions this panel offers, defaulting to the dataset the active YuE2 adapter was trained on. Once that dataset has captioned tracks, Caption source offers the same Custom / Automatic / named-Track choice as MiniMax-Music3. |
| BPM | Target tempo, 0 to 240. 0 means Auto, letting the model pick. On YuE2 it also sets the tempo of the lead sheet, unless you supply your own. |
| Duration | Target length in seconds, from Auto (0 or below) up to the backend's ceiling, 600 s on ACE-Step 1.5 and Stable Audio 3. Hidden on MiniMax-Music3 and YuE2, which end the song themselves, so a length there could only cut the ending off early; their renders always run on Auto. |
| Key | Musical key, or blank for Auto. YuE2 offers both sharp and flat spellings so the selection can match the lead sheet exactly. |
| Time Sig | 4/4, 3/4, 6/8 or 2/4, or blank for Auto. No wire field on MiniMax-Music3 or YuE2, hidden on both. |
| Vocal Gender | Any / Female / Male / Duet. Hidden on YuE2. No backend has a wire field for it; it only reaches the model when Compose Caption writes it into the caption's Vocal Details line for MiniMax-Music3. On ACE-Step 1.5 and Stable Audio 3, or on MiniMax-Music3 without Compose Caption, this control has no effect. |
| Vocal Language / Lyrics Language | Hidden on YuE2, which infers language from the lyrics' own characters. Relabelled Lyrics Language on MiniMax-Music3, since that backend has no language input either and follows the lyrics text the same way. |
| Import Latent (.latent) | ACE-Step 1.5 only. Loads a previously exported `.latent` (or `.hslat`) file to continue from that saved latent instead of a fresh prompt, skipping the VAE encode step the backend would otherwise do on source audio. Populates BPM, key, lyrics and caption from the file's embedded metadata where present. |
| Cover Art | Override the auto-generated cover art image subject while keeping the automatic art direction (genre visuals, quality modifiers). Only shown when cover art generation is enabled in post-processing settings. |
| Generate with AI | Opens a modal to have a configured LLM provider write the caption, lyrics, title, subject, BPM, key, time signature, duration and vocal language in one shot, from a genre/style, a subject you give it (Random asks the LLM for one), or both. Its Generate Song button needs an available provider and stays disabled when the server lists none. Turns Instrumental off. |
| Generate / Queue Generation | Submits the form. Disabled until there is a caption, lyrics, or Instrumental is on. Reads Queue Generation, with a count badge, once another job is already rendering. On YuE2, if "Preview the score first" is on (a toggle in the global parameter bar's YuE2 controls), this opens the lead sheet preview instead of queuing a render directly, unless a lead sheet is already pasted into the bar's Lead sheet (ABC) box. |
| ABC metadata mismatch (YuE2) | When a lead sheet's opening key or tempo differs from Song Info or the style tail, Generate is disabled. **Use ABC key/BPM** copies its values to Song Info and the style tail. **Use Song Info** transposes the score within the same mode and updates its opening tempo; a major/minor change needs a new lead sheet. Key spellings are compared exactly, so C# and Db are different here. Advanced can allow the mismatch for testing; the job log records the choice. Auto fields do not count as Song Info mismatches. |
| Supplied lead sheet (YuE2) | When the render will use a supplied sheet, Custom-Gen shows **Planner skipped** above Generate. **Clear** removes the sheet and any saved replay noise seed. Editing the style or lyrics also clears both. To use a sheet for edited lyrics, put it back in Lead sheet (ABC) after editing. |
| Lead sheet preview (YuE2) | Shows the planner's lead sheet in the same staff view as Cover Studio before any audio renders, with a health verdict (healthy, long or runaway), a reason, an estimated duration, the seed and the section order. Play synthesises the score in the browser using samples from the installed app. It works offline and shows an error if a sample fails to load. **Align lyrics (estimate)** matches section labels even when the counts differ. It uses text after a tag as that section's first lyric line, reports the score sections left without words, and writes editable `w:` lines. Slurred notes hold the syllable using `_`; Cyrillic word boundaries are estimated, and typed hyphens set them explicitly. A single Latin or Cyrillic consonant shares the next syllable’s note, or the previous one at the end of a section. Syllable attachment lines can be shown or hidden. Drag a syllable to a note or focus it and use the arrow keys: following syllables move with it within the section. Hold Alt (Option on Mac) to move one syllable alone; occupied notes block that move. Stretching and stacking need Alt+Shift together: Alt+Shift with the right arrow holds the syllable over the next free note (`_`), and the left arrow takes that back one note at a time. If the next note already has a syllable, the two are stacked on it (`~`); Alt+Shift with the left arrow on a syllable that is not stretched stacks it onto the previous one. Alt+Shift dragging does the same on the note you drop on. To split a stack, edit the `w:` text. Verses using `_`, `*` and `|` can be edited; ones with `\`, `%`, a free-standing `-`, a melisma across a rest or a word on a tied note have to be edited as text. **Transpose** applies a signed shift of up to 12 semitones. Continue renders this score with its seed pinned. Retry plans a new score and Cancel closes the preview. Download .abc saves the score, named after its title line, for editing in MuseScore or EasyABC and dropping back into the global bar's Lead sheet (ABC) box. |

A reset arrow appears beside Instrumental, BPM, Key, Time Sig, Vocal Gender and
Vocal/Lyrics Language whenever the value has moved from the default; click it to snap
that one field back.

## Tips and limits

Adapters and Mastering are not on this page. Both moved to the global parameter bar, see
[Generation](../generation.md).

ACE-Step songs become playable when generation finishes. MiniMax-Music3 has a separate
**Play While Rendering** option in its backend controls for listening during a render.

Vocal Gender is a dead control everywhere except through Compose Caption on MiniMax-Music3, see
the Controls table.

Generate only checks that there is a caption, lyrics or Instrumental. MiniMax-Music3, YuE2 and
Stable Audio 3 also need a Style Description, and a render without one fails with a message
saying so; on YuE2 an adapter's trigger word is enough. There is no minimum length.

On Stable Audio 3 only the Style Description and Duration reach the model. It renders exactly
the length asked for, 30 seconds when Duration is on Auto, and ignores the lyrics, BPM, key,
time signature, vocal fields and negative prompt that this page still shows. Import latent is
hidden there.

## Related

- [Auto-Gen](insta-gen.md)
- [Lyric Studio](lyric-studio.md)
- [Library](library.md)
- [Generation](../generation.md)
- [Backends](../backends.md)
- [Adapters](../adapters.md)

For YuE2 Build by section, planning and starting a build capture the current model picker, including an adapter change still saving. A started build keeps its captured settings.
