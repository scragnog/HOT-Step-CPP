# Generation backends

HOT-Step CPP registers six music models, which the app calls backends: ACE-Step 1.5,
MiniMax-Music3, YuE2, Stable Audio 3, HeartMuLa and ACE Music v1 Flash. HeartMuLa is registered for
integration testing; its native engine routes are still pending. Backends run inside the same C++/GGML engine
process, so switching between them changes which model's weights are loaded, not which
program is running. Each one turns a text description into stereo audio, but they
build it differently, accept different inputs, and work with different parts of the app.
ACE-Step 1.5, MiniMax-Music3 and YuE2 sing the lyrics you give them; Stable Audio 3
renders from the caption alone.
Create hides lyrics, vocal controls and the typed adapter trigger for Stable Audio 3;
its DoRA adapter picker remains available. Their capability manifests also declare which Create and Lyric Studio caption source
picker applies (`none`, MM3 tracks, or YuE2 dataset).
ACE-Step 1.5 is the default and the only backend that supports every studio.
YuE2 also supports Cover Studio, through a reviewed lead sheet rather than audio
conditioning. Stable Audio 3 also offers an instrumental source-audio refine
in Cover Studio. HeartMuLa's MuLaCover mode uses the approved Prepare ABC lead
sheet, four style tag fields and lyrics. It needs the separate MuLaCover model pack
(CC BY-NC 4.0, non-commercial, downloadable as MuLaCover cover model from the HeartMuLa tab in Model Manager) and the
Qwen3 Embedding BF16 text encoder. MiniMax-Music3 covers in Cover Studio by forcing the
source's encoded codes on its planner, blending the source audio into its flow
stage, or both.

For which quant and settings give the best output on each backend, see
[Getting higher quality output](quality.md), which has a per-backend cheat sheet. This
page covers what each backend is and what it can do.

## Switching backends

The engine picker is at the top of the left sidebar, directly under the logo: a pink box
headed "Generation engine" with the active backend's name. Click it and choose another
backend from the list. The picker appears whenever two or more backends are registered with
the server, and is hidden when there is only one.

- The choice is stored on the server, so it survives a restart. A new install starts on
  ACE-Step 1.5.
- Switching tells the outgoing backend to release its models from VRAM, in the
  background, so two model families do not sit on the GPU together. Every generation
  waits until the other backends confirm their models are released, then loads its own.
- With the experimental Multi-GPU setting on, each card runs its own engine and every model must fit
  in one card. With two or more cards ticked, jobs run in parallel, one per card; training, post-processing and previews still take every card.
- The global bar reshapes to the active backend. The Models, Adapters, Generation and
  LM / Thinking clusters show that backend's own controls, and controls that do nothing
  on it are hidden.
- The sidebar lists only the studios the active backend can use. Cover Studio is listed
  under ACE-Step, YuE2, Stable Audio 3 and HeartMuLa; Repaint, Stem Builder and Song Builder under ACE-Step
  only; STORM under ACE-Step, YuE2 and Stable Audio 3. The rest, Training included, are always listed.
  If the open studio is not listed for the backend you switch to, the app moves to
  Custom-Gen.
- If the active backend's model files are not installed, the bar says so and shows a
  Get models button that opens the [Model Manager](studios/model-manager.md).

On YuE2, hovering the picker shows the model's licence notice (see [YuE2](#yue2)).

## ACE-Step 1.5

The original model the app was built around, and the one HOT-Step's engine started as a
port of. A generation runs in three stages:

1. A planner language model (0.6B, 1.7B or 4B) fills in whatever you left blank (BPM,
   key, time signature, duration, language, an enriched caption) and writes a plan of
   audio codes. You can switch this stage off from the LM / Thinking cluster.
2. A diffusion transformer (DiT) renders the audio latents from the plan, the caption
   and the lyrics. It comes in Standard and XL sizes, each in several variants.
3. A VAE decoder turns the latents into 48 kHz stereo audio.

A small text encoder model conditions the DiT on the caption.

What sets it apart from the others:

- It supports source-audio-conditioned covers, repaint
  (Repaint) and stem generation (Stem Builder). It also supports continuous streaming in STORM.
- BPM, key, time signature and duration are real input fields. Duration is a target the
  planner aims for, from 10 to 600 seconds.
- It runs the full set of Lua [plugins](plugins.md): solvers, schedulers, guidance modes
  and the postprocess plugins that replace the VAE decode.
- It takes DiT adapters (LoRA and LoKr) in the Adapters cluster, with merge and runtime
  modes, per-group strengths and per-section masking, plus a planner LM adapter in the
  same cluster. See [Adapters](adapters.md).
- **Batch Size** renders up to 9 songs per request, one after another.
- Song Builder extends a song section by section, by repainting past either end.
- Lyric timestamps (LRC) come from the DiT's own attention during the render.

Models: a DiT, a planner LM, the text encoder and a VAE. The Model Manager's ACE-Step
packs bundle these (the packs also include the CUDA runtime files):

| Pack | Contents | Download |
|---|---|---|
| Quick Start | Standard Turbo DiT Q8_0, 4B LM Q8_0 | ~9.7 GB |
| Minimal Setup | Standard Turbo DiT Q4_K_M, 1.7B LM Q8_0 | ~5.8 GB |
| XL Quality | XL Turbo DiT Q8_0, 4B LM Q8_0 (needs about 12 GB VRAM) | ~12.4 GB |
| Blackwell Optimized | XL Turbo DiT MXFP4 for RTX 50-series cards, 4B LM Q8_0 | ~9.8 GB |

Every pack adds the text encoder, the standard VAE, ScragVAE and the PP-VAE. The full
list of files is on the [Models](models.md) page.

## MiniMax-Music3

A native C++/GGML port of MiniMax-Music3. Its pipeline has five model components, run in three steps:

1. An 8B planner language model writes the song frame by frame (25 frames per second)
   and decides where it ends by emitting a stop token.
2. A depth decoder adds the acoustic detail for each planned frame.
3. A condition encoder, a flow-matching DiT and a vocoder render the plan to 44.1 kHz
   stereo in overlapping windows, which are stitched together.

What sets it apart:

- The caption is a Structured Caption with three sections in order: Global Metadata
  (genre, tempo, key, mood, production), Vocal Details (or the lead instrument for an
  instrumental) and Arrangement (a section-by-section timeline). Tempo and key live in
  that prose; there are no BPM or key fields. Lyrics stay out of the caption, and the
  caption and lyrics share a 5,000-token budget. The Compose Caption button under the
  caption box turns a plain-English description into a Structured Caption with no AI
  model involved.
- A section tag is sent as the section name alone: `[Chorus - High Energy]` becomes
  `[Chorus]` and `[Verse 1: soft]` becomes `[Verse 1]`, because MiniMax-Music3 sings a
  descriptor inside a tag as a lyric line. Put the direction in the caption's
  Arrangement timeline instead; Lyric Studio already builds that timeline from the full
  tags. The generation log lists every tag that was shortened.
- The song decides its own length, up to 300 seconds, and there is no duration
  control. A very long prompt lowers that ceiling: prompt tokens plus 25 frames per
  second must fit the planner's 10,240-position context, so a 3,000-token prompt caps
  the song at about 290 seconds. Past that context the planner was measured drifting
  into repetition.
- Play While Rendering (Generation cluster, off by default) starts playback a few
  seconds in, while later windows are still being rendered. The full file is saved as
  usual.
- Variations Per Render (1 to 4) renders several different songs from one prompt in a
  single pass, sharing the planner. Each request is otherwise one take. With the LM
  adapter's Plan dial below 1 the planner runs two models per variation, which doubles
  its memory. Compact Planner Cache is on by default whenever an LM adapter is
  selected and Plan is below 1, including one- and two-song renders. It stores
  planner memory at 8 bits. One or two requested songs still use at most two
  candidates per planning round; three or four variations can use up to four.
  Turn the toggle off for the f16 cache and a maximum of two takes. Switching
  cache precision changes what a seed renders. On an idle 24 GB RTX 4090, a
  one-song request with two candidates at Plan 0.75 and a full-strength runtime
  PiSSA rank-256 adapter measured 20.7 ms per LM step and 24,002 MiB peak VRAM
  with f16, versus 19.5 ms and 19,612 MiB with compact cache. The queue shows
  each variation as its own row inside one batch box, as it does for a YuE2 batch, and
  each finished variation is saved and listed as its own song (and sent to the playlist
  as its own track when that option is on).
- On a card short of VRAM, the planner is fitted before anything loads. If the render
  does not fit as asked, planner memory switches to 8 bits; then, for a one-song render
  with Require Natural Ending on, fewer ending candidates are planned per round, down to
  one. The generation log says what changed, and the seed renders differently in that
  shape. If one candidate at 8 bits still does not fit, the job fails before loading
  weights with the shortfall in its error: ask for fewer variations (offered when that
  alone would fit), pick a smaller LM quant, or close other apps using the GPU. The song
  is never shortened to fit. By the arithmetic, an 8 GB card with the Q4_K_M pack fits
  one candidate at 8 bits; that is not yet confirmed on a real 8 GB card. Only CUDA
  builds check. Mac, Vulkan and CPU builds render as before.
- Flow Steps (default 20, range 2 to 60) is the main speed control. The checkpoint's
  own value is 30; an ear test heard no difference at 20. Below 30, Low-Step
  Compensation reshapes the schedule so short renders keep their low end and stereo
  image.
- Window Hop (default 150 frames, range 100 to 160) sets how far apart the flow
  stage's 8-second windows start. The checkpoint's 100 overlaps them by half, so most
  of the song is rendered twice; 150 needs about a third fewer windows, and an ear test
  heard no difference at the seams. 100 is the reference. Above 150 the seams get less
  shared context still, so listen at the joins.
- The Lua solver, scheduler and guidance plugins can drive its flow DiT, behind the
  Sampler Plugins toggle, which is off by default and marked experimental. Postprocess
  plugins do not apply.
- Planner LM adapters (LoRA or LoKr) load from the LM Adapter picker in the Adapters
  cluster, with Strength, Attention and MLP dials. They are applied per generation, as
  live deltas in Runtime mode or merged into the weights in Merge mode. **Add trigger
  to caption** (on by default) puts the adapter's trigger word in the caption for you.
  Flow-DiT adapters have no control in the app.
- Lyric timestamps (LRC) come from the planner's attention, at line level.
- The planner's output can be saved and replayed, so you can re-render a plan with
  different flow settings without planning again. By default, with a fixed seed,
  changing only flow-stage settings reuses the last plan.
- Renderer (in the Models cluster, under the Flow DiT picker) switches the DiT between
  GGML and TensorRT. TensorRT needs the MM3 TensorRT DiT pack plus one builder DLL for
  your GPU, and the first render builds an engine once, which takes a few minutes.
  With TensorRT on, a TensorRT precision choice appears below it. FP8 is the default:
  it runs part of the DiT in 8-bit, so on an RTX 5090 the flow stage is about 27%
  faster (a 60 s song renders about 5 s sooner) and uses about 1.5 GB less VRAM. In an
  ear test it was indistinguishable from BF16; one of three held-out test prompts sits
  slightly below our latent-parity target, so BF16 stays available as the exact path.
  The first render at each precision builds its own engine once.

Models: five GGUFs (planner LM, depth decoder, condition encoder, flow DiT, vocoder), each
selectable at its own quantisation in the Models cluster. Picking a quant loads it into
the engine and the choice is remembered across restarts. Until you pick one, the app runs
the planner LM at Q8_0 and the depth decoder at NVFP4 on RTX 50-series cards or Q8_0 on
others, falling back to the best installed file when that quant is missing; the other
three keep the best installed file. The packs:

| Pack | Precision | Download |
|---|---|---|
| MiniMax-Music3 (Q4_K_M) | LM and DiT Q4_K_M, depth Q8_0 | ~7.6 GB |
| MiniMax-Music3 (NVFP4) | LM and DiT NVFP4, for RTX 50-series cards | ~7.7 GB |
| MiniMax-Music3 (Q6_K) | LM and DiT Q6_K, depth Q8_0 | ~9.9 GB |
| MiniMax-Music3 (Balanced mix) | LM Q8_0, DiT Q4_K_M, depth Q8_0 | ~12.2 GB |
| MiniMax-Music3 (Q8_0) | Q8_0 throughout plus the NVFP4 depth decoder, recommended | ~13.8 GB |
| MiniMax-Music3 (F16) | Full precision | ~23.6 GB |

Training an adapter also needs the MiniMax-Music3 Training pack (~2.8 GB) on top of a
generation pack. See [Training MiniMax-Music3 adapters](training/minimax-music3.md).

The model's licence requires the name "MiniMax-Music3" to be shown as-is, which is why
the picker never shortens it.

## YuE2

A native C++/GGML port of YuE2. Its language model has two halves that share no weights:

1. The AR (autoregressive) half composes. It first writes a lead sheet in ABC notation
   (structure, chords, melody), then the song itself as codec frames, 25 per second,
   and decides where the song ends.
2. The NAR half renders those frames into audio latents with a flow-matching solver.

A VAE decoder then produces 48 kHz stereo. Every GGUF generation on the base model also
applies a small companion decoder adapter to the NAR half, which ships in each YuE2 pack.
Fine-tunes such as the YuE2-RS merges render without it: they retrained the NAR half,
and the companion, trained on the base model's NAR, garbles their vocals.

What sets it apart:

- The prompt is freeform: a plain style description plus lyrics. BPM and key are folded
  into the style sentence rather than sent as fields. The language comes from the
  lyrics.
- BPM also sets the tempo line of the lead sheet, and the audio follows that line. A fast
  or slow setting can still be performed at half or double time: at 160, one of three test
  songs came out at 80. A lead sheet you supply keeps its own tempo.
- Include BPM/key in caption (on by default) controls both. Turn it off for an
  adapter trained without BPM and key: Song Info BPM and key are left out, and a
  "<bpm> BPM, key of <key>." tail already on the caption (from a dataset caption) is
  removed. Training captions are unchanged.
- The song decides its own length. Max Song Length (Generation cluster, 6 minutes by
  default, 1 to 15) is the ceiling, not a target: the model still ends the song when the
  lyrics and lead sheet are done. The model's context holds about 16 minutes including the
  prompt, so long lyrics or a dense lead sheet shorten a 15-minute budget, and the engine
  log says by how much (`music budget reduced to ...`). Longer songs take longer and need
  more VRAM, most of all with several songs per batch.
- Chain of Thought (Generation cluster) sets how much the planner writes before audio:
  Full (the default), Melody only, or Off. Off skips the lead sheet but runs guidance,
  which makes it the slowest mode, not the fastest.
- Preview the score first (off by default) plans the lead sheet only, shows it with
  playback, and lets you continue, re-plan with a new seed, or cancel before any audio
  is rendered. You can edit the ABC and the lyrics side by side in the sheet; Continue
  renders both and copies the edited lyrics back to the Create panel. You can also paste
  your own ABC lead sheet to render from. Transpose shifts notes and chords by up
  to an octave, or moves to the requested key when the modes match. Align lyrics
  (estimate) adds editable `w:` lines to Vocal notes using the section lyrics;
  check the syllables and placement before continuing. Remove existing `w:` lines
  first; syllables that do not fit are reported.
- To start from a Flash song's score, choose **Render with YuE2: same score** from
  its song menu. Create opens with the ABC, lyrics and style filled in. Review or
  edit them before you click **Generate**. YuE2 composes new music to that score.
- To keep a Flash song's music and change only its sound, choose **Render with
  YuE2: same music**. YuE2 renders the song's own music tokens, so the notes,
  structure, tempo and length stay the same. Create shows a "Codes from <song>,
  N s" chip, with the style and lyrics filled in and editable. The planner,
  composer, lead sheet and Chain of Thought controls are greyed out, because
  nothing is composed. The renderer settings (ODE steps, solver, scheduler, CFG on
  the plan, LM pack and decoder) apply as usual. This works with the base packs
  and the RS-FTW packs. Base packs apply the companion decoder adapter and RS-FTW
  packs do not, as with any render. Clear the chip to compose as usual. The choice
  appears only for Flash songs made after this feature, because older songs did
  not save their tokens.
- **Follow lyric tags** (Lead sheet section, on by default) makes the planner write one
  section for each `[Tag]` line of the lyrics, in the same order, labelled with the tag's
  own text, so the score pairs with the lyrics as written and needs no splitting or
  relabelling. The planner still writes each section's music. Off, it picks its own
  structure, which often adds an intro, interlude or outro, or folds a pre-chorus into the
  verse. Lyrics with no tags plan freely either way, and a score you supply is used as is.
  A followed plan can still leave a lyric block's section without a sung note; re-planning
  treats that as a flag (below), and the preview lists it.
- Tempo source defaults to the UI or preset BPM for the caption; lyric timing uses the
  score's Q: lines and ignores inline changes. Choose Score Q: to use its opening tempo
  in the caption and inline changes for lyric timing. This moves the bar grid and lyric
  timing; YuE2 may not follow tempo changes in the audio. Without a readable opening Q:,
  the caption falls back to the UI or preset BPM. An instrumental score has no lyric
  schedule, so only its caption BPM changes. Drift, section matching and vocal cadence
  analysis still use the single-tempo grid, and unvoiced scores cannot build a schedule.
- Lyric Timing (Lead sheet section) ties each sung lyric block to its score section's
  first Vocal note, once a score and lyrics are supplied. Off is the default. Soft
  nudges the composer toward that timing. Hard hides a section's lyrics, and optionally
  its score lines, from the composer until then. It needs CFG 1 — the engine's own
  default for Full and Melody only — so an explicit CFG elsewhere skips it with a note
  and renders at the requested CFG instead; a score it can't build a schedule from
  (unlabelled sections, no tempo, no matching timed lyric block) also renders without
  it, and the generation log says why.
- Cover Studio takes an uploaded or Library recording and uses SheetSage2 to
  transcribe its melody and chords into ABC. Review and approve the full score before rendering.
  You can supply ABC yourself without installing SheetSage2. The YuE2 **Models**
  dropdown picks the transcriber: SheetSage2, or SheetSage2-Refined for odd meters,
  slash and tension chords and, optionally, modal keys. When the vocal has
  no melody SheetSage2 can hear (rap, screamed vocals), Cover Studio separates
  the vocal and writes its rhythm on the Vocal line as one repeated note, keeping
  the chords and the instrumental line. Edit the notes if you want a tune. The
  rhythm follows the source's density and sections, not every syllable exactly.
  The recording does
  not condition the audio renderer: YuE2 composes from the approved score,
  caption and lyrics. By default, rendering keeps only the vocal melody,
  removes chord symbols and the score tempo, and keeps the source key. You can
  retain the instrumental line or chords, keep or set tempo, and transpose the
  score within six semitones. Advanced **Condition strength** tightens style,
  lyrics and score together. Cover jobs store the source identity, reviewed
  full score, all five render choices and ABC actually rendered.
  Choose the base model or an explicit AR/NAR adapter pair for that job.
- Instrumental follows the upstream YuE2 instrumental workflow. Whenever the app holds
  the score before rendering (a cover, a previewed or pasted lead sheet, or the plan
  picked by re-planning), it moves the Vocal melody onto the Ins voice. The lead sheet
  preview shows the score with the melody already moved, as it will render. Where both
  voices sound at once, the melody wins and Ins keeps the rest of its notes; chord
  symbols stay on Vocal. The style also gains "Instrumental" and
  "no vocals, no singing, no choir, no spoken words", including with adapters.
  With **Re-plan runaway scores** off and no score supplied, an instrumental
  still plans its score once before rendering, so the melody can move. That one plan
  renders whatever it is, with no redraw. With Chain of Thought off there is no score
  to move, so the melody may still come out as wordless vocals.
  Reusing an instrumental's lead sheet with Instrumental off and words in the Lyrics box
  logs a warning: the sheet gives those words no notes, so they can be sung anywhere.
- Without the preview, the app plans first anyway and redraws the seed when the lead sheet
  is a runaway, has no vocal line, or hit its cap, up to **Re-plan tries** (3 by default).
  A missing `M:` meter is filled with `2/4` and logged; a missing `L:` note length or
  `K:` key, a malformed header, or stray colons in note runs triggers a redraw. A
  single unnamed ABC voice, such as `V:1`, counts as the vocal melody; in a multi-voice
  score, an unnamed voice with `w:` lyric lines counts as vocal too. With
  **Re-plan flagged scores** (on by default) it also redraws a plan that passes but is
  illegible: one chord for the whole song, a riff looped for most of it, a vocal melody on
  one or two pitches, far fewer sections than the lyric, or (when the sections pair with
  the lyric tags) a lyric block whose section has no sung note. If no attempt is clean, the
  least-flagged plan renders and the song's Plan facts and the generation log say so (a
  sign the adapter is not writing good plans); if every attempt is broken outright, the last
  one renders. With a joint-trained adapter picked, plans are judged against the adapter's own
  training sheets: a check that at least half of them fail is the style, not a fault, and is
  skipped. A rap album's sheets carry almost no vocal melody (the transcriber writes sung
  melody), so "no vocal line" is not held against its plans. The run keeps the result in
  `style-norms.json` in its folder; checkpoint previews use the same file. Every song of a
  batch plans in the same pass. The first pass draws one plan
  per song; if any song needs another try, later passes draw up to 8 plans at once, shared
  between the songs still looking, in roughly the time of two single plans. The first clean
  attempt wins, even when later ones in the same pass are clean as well. Each redraw's seed
  follows from the song's seed, so the same seed and settings replay the same attempts and
  render the same song, whichever VAE decodes it. The song keeps the winning attempt's
  seed, so to repeat a song exactly, reuse the seed you typed. A song whose plan
  is settled shows "Plan ready, waiting for N other songs"; one that has finished composing
  while the rest of its batch is still going shows "Composed, waiting for N other songs".
- The re-plan and recompose knobs live in the collapsed **Re-planning** section of the
  Generation panel.
- Recompose runaway songs (2 by default) handles a good lead sheet composed into a
  runaway. A song counts as one once its composition passes 1.5 times the lead sheet's own
  length plus 20 seconds, or the Max Song Length. The engine composes it again with new seeds, up to
  4 at a time, and keeps the first attempt that ends properly. All of it happens before any
  audio is rendered. Songs of a batch that have finished composing stop costing GPU time
  while the others carry on.
- Batch Size renders up to 4 songs in one pass, and Noise Variations renders the same
  composed song from up to 9 different noise seeds.
- Batch Queued Songs (on by default) does the same across the queue: when several YuE2
  jobs are waiting with the same settings and adapters, the one that reaches the engine
  takes the others with it and composes them together, up to that same limit. An album
  queued from Lyric Studio is the typical case. Songs per minute go up; each song finishes
  when its batch does rather than as soon as its own turn would have. A job that needs a
  different adapter, guidance or sampler setting waits for its own turn. A batch that
  fails hands its passengers back to the queue to render alone. Removing one song of a
  running batch from the queue (its X) takes only that song out: the engine stops planning
  or composing it, never recomposes it, leaves it out of the render, and the rest of the
  batch carries on. That holds for the song whose job started the batch too. Batched decoding rounds
  differently from solo decoding, so in a batch the same seed writes a different song, and
  which one depends on the songs beside it. A song with **Random** seed off therefore never
  joins a queue batch: it renders alone and repeats exactly. That is slower. Two 48-second
  songs took 28 seconds one after the other and 15 seconds together on an RTX 5090. The
  Batch Size setting still renders its songs together, so a seed inside it differs from the
  same seed alone.
- The plan stage (the app's score pass before the render, and Score preview) waits as long
  as the engine's phase or progress keeps moving, so a cold load of the composer and its
  adapters can take longer than ten minutes. It gives up after five minutes with no change
  (or an hour in all), cancels the planner and waits up to 30 seconds for it to stop. If it
  stops, the render falls back to the engine's own plan as before; if it does not, the job
  fails with that reason instead of queueing a render behind a planner that is still running.
  Cancelling every song of a batch while it plans stops the stage; cancelling one leaves
  the others planning.
- With Keep Models in VRAM on (Settings, Environment tab), a composed song renders on a
  second engine lane while the next queued YuE2 song starts composing. The output is
  identical to a solo render. The two lanes share one GPU, so composing slows while a
  render runs and the measured gain on a pair of songs is a few percent, not a doubling.
  It needs about 4 GB of free VRAM at the handoff; below that, or with ConvRot or a Lua
  NAR plugin, the song renders inline as before.
  After the render, songs whose post-processing is CPU only (a VST chain, mastering, the
  normaliser) finish at once and side by side; only StableStep, Whisper, the aligner and
  cover art wait for the GPU.
- It has its own NAR solver and scheduler choices (Midpoint, Wasserstein Flow, Ancestral
  Euler, Latent Channel EQ or Timestep Lie; Uniform, HT V3, Plan-Aware, Plan-Loose or Plan
  Overdrive). Their tuning knobs sit in a collapsed "Controls" section under the picker.
  Apart from Midpoint and Uniform, each choice runs as a Lua plugin: HT V3 is the shared
  scheduler of that name, and the rest are YuE2-only. The shared plugin pickers are not
  offered.
- Adapters load into two slots in the Adapters cluster, one for the AR half and one for
  the NAR half, each with its own strengths. An adapter is merged into the loaded model:
  a pick saves at once, a dial saves when you let go of it, and the next generation
  reloads the model with the change. The app writes the adapter's trigger word into the
  style prompt.
  Single-file adapters from ComfyUI or ai-toolkit load through **Import adapter…**, which
  splits them into the two halves.
- An adapter trained on another YuE2 variant (a base-model adapter on the YuE2-RS
  fine-tune, say) is re-based onto the loaded LM, as ACE-Step's Basin Re-base does: the
  picker tags it with the variant it was trained on, and **Re-base strength (β)**,
  default 0.75, sets how far the layers it targets move toward that model before it
  merges. 1 runs them as that model, 0 applies the adapter to the loaded LM unchanged.
  That variant's LM has to be installed, in any quant; the loaded quant is used when
  present. Without it the adapter merges unchanged. An adapter that records no training
  LM counts as trained on the base model.
- Lyric timestamps come from a forced aligner run after the render, switched on per
  render in the Post-Processing cluster. It needs the `mms-fa-f32.gguf` model.
- **Renderer**, in Create and in Cover Studio, picks what turns YuE2's codec frames into
  audio. **YuE2** (default) is the NAR half and VAE described above. **Flash DiT** hands
  the frames to [ACE Music Flash](#ace-music-v1-flash): the same notes, structure and
  word timing with Flash's sound, the reverse of Flash's own **Renderer: YuE2**. The
  whole song sits 40 ms later than YuE2's render of it.
  - It needs Flash's LM, DiT and decoder files, and uses the DiT and decoder chosen in
    Flash mode with that mode's native solver, steps and guidance. The LM file only
    supplies the tokenizer. Flash's DiT adapter, sampler plugins and Loop Guard are not
    used, and YuE2's NAR adapter and NAR settings have no effect. The AR adapter still
    shapes the music.
  - Flash's DiT also reads a plan, which YuE2 does not write. It gets the song's caption
    and lyrics, and the tempo, metre and key of the score YuE2 composed from. With Chain of
    Thought off there is no score, so it gets Song Info's BPM and key. A blank one reads as
    not given. The caption goes in without the adapter's trigger word.
  - Flash renders up to 10 minutes; YuE2 can compose 15. A higher **Max Song Length** is
    lowered to 10 minutes for the job, so YuE2 stops composing there, and the log says so.
  - Each song renders once, so **Variations** is off, and these songs do not join a queue
    batch.
  - Each studio keeps its own choice and sends it with its own jobs. Build by section and
    **Render with YuE2: same music** always render with YuE2.

### What changes what on YuE2

The composer supplies YuE2's song plan. Composer seed, sampling settings, composer CFG, style words and the ABC sketch can change that plan. The NAR renderer turns it into audio. Solver, scheduler, guidance and noise settings affect the rendering. With the experimental plan controls from #269, Plan Strength, Plan CFG, CADS and plan-aware scheduler plugins can also change how closely the rendering follows the plan; their effects are not limited to clarity or loudness.

Dials that change the song plan:

- An ABC melody sketch (pasted lead sheet).
- Style words in the prompt.
- Seed, Composer Temperature, Top-K, Top-P, Min-P and repetition penalty.
- Composer CFG, and its refinements in the Composer section: CFG Plausibility (guide only plausible frames), CFG in Log-Probabilities and CFG Rescale. All three only act when CFG is not 1, which means Chain of Thought off or a set CFG Scale.
- Lyrics CFG (dual guidance). Blank is off. A number gives the lyrics their own guidance strength, and CFG Scale then guides only the style. It adds a third composer stream (the prompt with an empty lyrics section), which costs about a third more composer cache and some speed. YuE2-RS-FTW 4.6B was tuned at CFG Scale 2.4 with Lyrics CFG 1.6. It turns off Lyric Timing and the three CFG refinements above.
- In Cover Studio, Follow source: the source recording's own semantic codes steer the composer ([Cover Studio](studios/cover-studio.md)).

Dials that change how closely the rendering follows the plan (experimental):

- Plan Strength.
- Plan CFG.
- CADS.
- Plan-aware schedulers.

Listening observations (not guarantees):

- Top-K 0 (unlimited) with Composer Temperature above 1.0 breaks the render, so the server clamps the temperature to 1.0 in that case and adds a warning to the job notes. The Composer Top-K slider now reaches 0 for unlimited.
- Temperature works in both directions: around 0.7 and around 1.3 are both usable.
- Higher CFG follows the style more closely but costs some high-end air.
- Words like "choir" or "reverb" in the style add heavy reverb.

Models: a language model GGUF and a VAE GGUF, selected separately in the Models cluster.
The packs:

| Pack | LM precision | Download |
|---|---|---|
| YuE2 Tiny (imatrix) | Q2_K-imat, audibly degraded | ~2.4 GB |
| YuE2 Compact (imatrix) | Q4_K_M-imat, for limited VRAM | ~3.1 GB |
| YuE2 Recommended | Q8_0 | ~4.6 GB |
| YuE2 Full Precision | BF16 | ~7.9 GB |
| YuE2 INT8 ConvRot (CUDA) | ConvRot checkpoint plus the Q8_0 GGUF; needs an NVIDIA GPU with BF16 support (Ampere or newer) | ~8.5 GB |

The Ruach Studio fine-tunes have packs of their own. YuE2-RS-FTW 4.6B (~5.4 GB) is a
larger model, 38 layers against the 3B's 28, so it needs about 1 GB more VRAM and renders
more slowly. Its GGUFs are the files Ruach Studio released for yue2.cpp, used as they are;
a GGUF you download yourself works when you rename it `yue2-lm-<name>-<quant>.gguf` (for
example `yue2-lm-rs-ftw-4.6b-Q8_0.gguf`) in the `yue2` folder. To pick the full-precision
GGUF, choose **rs-ftw-4.6b** under **Language Model**, then **bf16** under **Quantization**.
Newly installed GGUFs appear when the model list refreshes. The INT8 ConvRot option is
listed as **rs-ftw-4.6b INT8 ConvRot (CUDA)**.

The VAE Decoder picker offers Standard, Legacy and four retrained decoders from Ruach
Studio (YuE2-VAE-RS x3, CC BY-NC 4.0). Each RS x3 decoder reads the same latents as
Standard, so it decodes any YuE2 song, and is a separate download in the Model Manager.
They are F32 only, take about 0.8 GB more VRAM than Standard and decode about twice as slowly.

| VAE Decoder | What it is |
|---|---|
| rs-x3 | v1. Removes Standard's 100 Hz ripple and the whistle at 6 and 12 kHz. |
| rs-x3-v2 | A second training run: slightly less ripple, a weaker 6 kHz line and a little less 4-8 kHz energy. |
| rs-x3-v3.1 | v1 trained further for cleaner highs, with about the same fidelity as v1. Ruach Studio report a strong sub-bass and mids that can distort. |
| rs-x3-v3.2 | v3.1 with rebalanced upsampling. It has the cleanest highs and the lowest fidelity. Ruach Studio recommend it only for hard rock and the heaviest electronic music, where its strong sub-bass helps. |

Training packs (Artist (AR) Training, Joint Training, Minted Regulariser) are separate.
See [Training YuE2 adapters](training/yue2.md).

YuE2's weights are licensed CC BY-NC 4.0. The upstream authors have clarified that
individual creators, musicians and researchers may use the model and its outputs
freely, including commercially, and that only companies need a commercial licence
(contact gezhang@umich.edu). Adapters trained on YuE2 carry the same terms.

## Stable Audio 3

Stable Audio 3 Medium, the model behind the StableStep refine, as a generation backend
of its own. A T5Gemma text encoder reads the caption, the DiT denoises from pure noise
in one pass, and the SAME decoder turns the result into 44.1 kHz stereo.

What sets it apart:

- The caption is the whole prompt, cut at 256 tokens. Stable Audio 3 ignores the
  lyrics, BPM, key and time signature fields.
- Duration is the exact length of the output, up to 600 seconds. Left on Auto, a
  render is 30 seconds long. Each request renders one track.
- **Steps** (default 8, range 1 to 64) and **Sampler** sit in the Generation cluster.
  The default sampler is MD Pingpong Blend, a Lua solver that runs without the
  Sampler Plugins toggle. You can select native PingPong or Euler instead, or turn on
  **Sampler Plugins** (off by default) and pick a solver, which replaces the default.
  Full-loop solvers are not offered, and guidance plugins do little because the model
  has no unconditional prediction.
- **Loudness Normalize** (off by default) brings the output to **LUFS Target**
  (default -14, range -30 to -6) with a -1 dBFS peak ceiling, before post-processing.
  Without it the output level can swing by about 18 dB between captions.
- The VST chain, mastering and Whisper run on its output. StableStep, PP-VAE and
  Spectral Lifter do not, and there are no lyric timestamps.
- The generation bar has no adapter picker for it. To render with an adapter, use the
  audition in Training Studio's SA3 card.

Seed breeding, set through the API, only runs when a seed B is set. If you set seed B
and leave the blend empty, the blend defaults to 0.5 (an even mix of the two seeds' noise).
A blend of 0 turns breeding off; 1 uses seed B's noise throughout sampling.
Both the native Pingpong and MD Pingpong Blend paths mix the second noise
stream at every re-noise step. StableStep refinement does not use seed breeding.
This differs from ACE-Step, where a shared
seed B with no blend sends no blend at all.

STORM runs on Stable Audio 3: each slot is one complete synchronous render, and slots
crossfade as on the other backends. There is no per-render preview. See [STORM](studios/storm.md).

Models: the StableStep files in the Model Manager, which are a generation DiT
(`sa3-dit-*.gguf`), the T5Gemma text encoder, the SAME encoder and decoder, and the
tokenizer files. The **Flow DiT** picker in the Models cluster lists the installed
generation DiTs, with BF16 as the default; see [Generating a song](generation.md#models).
The Stable Audio 3 Training pack (~9.3 GB) installs all of them along with the
training base.

Training Studio trains Stable Audio 3 Medium DoRA-rows adapters. Select Stable
Audio 3 in the global engine picker to train for it. The studio follows that
backend choice and keeps a running job's target until it finishes. SA3 shows only
Dataset and Train tabs. Preparation strips vocals with SuperSep level 5 and keeps the
originals. Training supports CUDA and CPU; the card lists missing model files. See
[Stable Audio 3 training](training/sa3.md) for the recipe, cancellation, saved-run
resume and fixed-seed adapter auditions.

## Capability matrix

"Yes" and "No" come from each backend's capability manifest in the server and the
controls the UI shows for it. "?" means not yet confirmed.

| | ACE-Step 1.5 | MiniMax-Music3 | YuE2 | Stable Audio 3 |
|---|---|---|---|---|
| Text to music | Yes | Yes | Yes | Yes |
| Lyrics | Yes | Yes | Yes | No |
| Caption format | Free text, plus BPM, key and time signature fields | Structured Caption | Free text; BPM and key folded into the style | Free text, up to 256 tokens |
| Duration | Set by you, 10 to 600 s | Model-ended, ceiling 300 s | Model-ended, up to 6 min by default, ceiling settable to 15 min | Set by you, up to 600 s; Auto gives 30 s |
| Songs per request | Up to 9 | 1, or up to 4 with Variations Per Render | Up to 4 with Batch Size | 1 |
| Cover Studio | Yes, source-audio conditioning | Yes, planner code forcing and source-audio blend | Yes, reviewed ABC composition conditioning | Yes, source-audio refine |
| Repaint | Yes (Repaint) | No | No | No |
| Extend | Yes, in Song Builder | No | No | No |
| Adapters at generation | DiT LoRA and LoKr, planner LM LoRA and LoKr | Planner LM LoRA and LoKr, runtime or merge, applied per render | AR and NAR LoRA and LoKr, merged at load; ComfyUI joint files via import | DoRA-rows in Cover Studio, plus Training Studio auditions |
| Training in Training Studio | Yes | Yes | Yes | Yes |
| Streaming playback | Continuous streaming in STORM; no per-render preview | Play While Rendering | Continuous streaming in STORM | Continuous streaming in STORM, one whole render per slot; no per-render preview |
| STORM Directed Drift | Caption, seed, guidance, LSS, steps, BPM and duration | No | Caption, seed, CFG scale, ODE steps and NAR cache ratio | Caption, seed, guidance, steps and duration |
| Lua plugins (solvers, schedulers, guidance) | Yes, plus postprocess plugins | Yes, opt-in and experimental; no postprocess plugins | No shared pickers; its own NAR solver and scheduler choices | Yes, opt-in; MD Pingpong Blend runs by default |
| Lyric timestamps (LRC) | Yes, from the DiT | Yes, from the planner | Yes, forced alignment after the render | No |
| Post-processing (VST chain, mastering, StableStep, Whisper) | Yes | Yes | Yes | Yes, except StableStep |
| PP-VAE and Spectral Lifter | Yes | No | No | No |
| Output | 48 kHz stereo | 44.1 kHz stereo | 48 kHz stereo | 44.1 kHz stereo |
| Typical VRAM | ? | ? | ? | ? |
| Typical time per song | ? | ? | ? | ? |

<!-- TODO(verify): typical VRAM per backend at the recommended pack. The only figure in the code is "XL Turbo needs about 12 GB" (model-registry.json, XL Quality pack). -->
<!-- TODO(verify): typical wall-clock time per song per backend, on a named GPU, at default settings. -->

## HeartMuLa

The HeartMuLa server backend is registered for integration testing. Its engine
routes and generation UI are still being implemented; a backend entry does not
mean the native renderer is available yet.

HeartMuLa accepts style tags and lyrics and produces 48 kHz stereo audio. Duration
is an upper bound from 1 to 240 seconds, default 120 when omitted. Create's Auto
duration uses the 240-second ceiling. Audio EOS can end a song earlier.
Each request produces one song. A seed can be a safe non-negative integer
or an exact uint64 decimal string.

Global LM, local decoder, codec flow and scalar decoder quants can be selected
independently, along with the LM variant. Tokenizer and RVQ files are also required;
codec encoder files are not needed for generation. The engine checks component
compatibility and available VRAM before loading weights. A refusal preserves the
requested settings and reports the required and available memory.

The **LM** tab holds the language model's sampling settings: temperature, top-k and CFG
scale, defaulting to the reference values (1.0, 50 and 1.5). The **Generation** tab holds
the codec settings (10 steps, guidance 1.25) and the **Sampler Plugins** switch. With it on,
the shared Lua solvers, schedulers and guidance modes drive the codec's flow decode instead
of its own Euler loop. Plugins that take over the whole loop are refused, and guidance
plugins only run while codec guidance is above 1.

One GGUF LM LoRA can be selected in the **Adapters** tab. Its dials follow YuE2's layout:
Strength (0 to 2), Attention and MLP, and Early, Mid and Late for the three depth thirds of
the 28 backbone layers. The MLP dial only appears for adapters trained with **Train MLP
layers**. An adapter trained on another variant (a 3B adapter on happy-new-year, say)
is re-based onto the loaded one, as ACE-Step's Basin Re-base does: the picker tags it
with its home variant, and **Re-base strength (β)**, default 0.75, sets how far the
layers it trained move toward that home model. 1 runs them as the home model, 0
applies the adapter to the loaded model unchanged. The home variant's global model
has to be installed, in any quant. An adapter's trigger word (the dataset tag
its training samples' tags led with) is shown in the picker and added to the front of
the tags at render time, unless the tags already contain it. Adapters trained before
the word was stored in the file take it from the dataset of the run that made them.
The generation log and the engine log both show the exact tags and lyrics sent. If the
selected file is deleted, the picker shows it as not found and renders are
refused until another adapter, or None, is picked. Put converted adapters
under `<adapters>/heartmula-lm-adapters/`, optionally in run subfolders. Training Studio
trains and publishes GGUF adapters there directly, see [HeartMuLa training](training/heartmula.md);
Safetensors training exports from other tools must be converted before runtime use. Queued jobs retain their
component and adapter choices when the picker changes or another backend is selected.

| Capability | HeartMuLa |
|---|---|
| Text to music and lyrics | Yes, once native engine routes land |
| Duration | Model-ended, requested ceiling up to 240 s |
| Songs per request | 1 |
| Independent component quants | Global, local, flow, scalar decoder |
| Generation adapters | One GGUF LM LoRA: strength, attention, MLP and depth-third dials, 0 to 2 |
| Post-processing | Shared chain, including VST, mastering and StableStep |
| Shared Lua sampler plugins | Solvers, schedulers and guidance on the codec decode, opt-in |
| PP-VAE, Spectral Lifter | No |
| Cover Studio | Yes, MuLaCover lead-sheet cover from approved Prepare ABC, capped at the sheet length and 300 s; the model can end earlier. Needs the MuLaCover pack and Qwen3 Embedding BF16 |
| Repaint, streaming, training, lyric alignment | No |
| Output | 48 kHz stereo |

The server maps `heartmulaTags` or the shared caption to `tags`. Optional request
fields are `heartmulaTemperature`, `heartmulaTopK`, `heartmulaCfgScale`,
`heartmulaCodecSteps`, `heartmulaCodecGuidance`, `heartmulaNoiseSeed`,
`heartmulaAdapterStrength`, `heartmulaAdapterScaleAttn`, `heartmulaAdapterScaleMlp`,
`heartmulaAdapterScaleEarly`, `heartmulaAdapterScaleMid`, `heartmulaAdapterScaleLate`,
and, with `samplerPluginsEnabled`, the shared `inferMethod`, `scheduler`, `guidanceMode`,
`pluginParams` and `apgNormThreshold` plus `heartmulaFlowShift`. Per-request model overrides are `heartmulaVariant`,
`heartmulaGlobalModel`, `heartmulaLocalModel`, `heartmulaFlowModel`,
`heartmulaScalarDecoderModel` and `heartmulaAdapter`. Engine request fields and
validation bounds are defined in the [engine contract](../../engine/docs/HEARTMULA_CONTRACT.md).

## ACE Music v1 Flash

ACE Music v1 Flash writes a plan (tempo, key, metre, length), an optional ABC score and
then the music itself, and renders 48 kHz stereo from that. It takes a caption and
lyrics. You can set a duration or leave it on Auto and let the plan choose. It makes
one song per request and supports seeds. In Create, set BPM, Key, Time Signature or
Language to give the plan a value. Each field defaults to letting the plan decide.
Song Info stays: the title names the file, and the artist goes into the file's tags without
affecting the music. Flash doesn't use the subject.

**Plan caption** replaces the description in the written plan and conditions the render.
Turn on **Use plan caption in later prompts** to also use it in the score and music
prompts. The description and lyrics must then fit 4096 characters with their headings.

Captions can be prose or comma-separated tags; upstream trained on descriptive prose.
In the lyrics, section tags such as `[Chorus]` can carry a short arrangement note
after a dash, as in `[Chorus - Full Band, Stacked Harmonies]`. In listening tests,
Flash usually followed arrangement and energy cues such as full band and stacked
harmonies. It rarely switched to piano only or whispered vocals. When a section
note asks for different instruments, Flash tends to follow the caption. Lyrics
with only tags count as instrumental.

The **Generation** dropdown:

- **Renderer** picks what turns Flash's music into audio. **Flash DiT** (default)
  is Flash's own DiT and decoder. **YuE2** keeps everything Flash writes (plan,
  score, music tokens) and renders the tokens with YuE2, so you get the same song
  with YuE2's sound. With YuE2, the Flash DiT controls below are hidden and a
  **YuE2 renderer** block shows a **YuE2 renderer model** picker (YuE2's model pack, whose
  NAR half does the rendering) and a decoder picker. These are
  YuE2 mode's own picks, so choose a fine-tune such as RS-FTW here or in YuE2 mode
  and both change. ODE steps, NAR solver and scheduler come from YuE2 mode's
  Generation dropdown. YuE2 adapters are not used. The Flash LM adapter still
  shapes the music Flash writes; the Flash DiT adapter picker is hidden, because
  the Flash DiT never runs, and its trigger word is left out of the caption.
  YuE2 starts after the music is
  written, so Play While Rendering is off. The song is saved as a Flash song with
  its score and music tokens, so **Render with YuE2: same music** can render it
  again with other YuE2 settings.
- **Native solver** defaults to Midpoint at 16 steps, which runs 32 DiT passes per
  window. Choose AB3 at 15 steps for a faster render with 16 passes per window.
  In a 40-second test on an RTX 5090, Midpoint added about 0.6 seconds to the
  median render without streaming and 0.4 seconds with streaming. Playback kept
  up in all three Midpoint streaming runs. Euler is the first-order solver.
- **DiT steps** shows the solver's default count until changed: 15 for AB3, 16 for
  midpoint and Euler. Reset returns to the solver default; an override can be up to 100.
- **Guidance** (1 to 5, default 1) pushes the sound harder towards the caption and
  lyrics. The tune and arrangement stay the same. 1 is off, and is the setting ACE
  tested. Above 1 every DiT pass runs twice, so the DiT takes about twice as long.
  It needs the small **Flash guidance embeddings** file from Model Manager, which
  is part of the Flash packs. Restart the app after installing it.
- **Loop Guard** (on by default) stops a song getting stuck on a phrase. When most
  of the last 10 seconds has already been heard in the song, Flash drops those
  seconds and carries on with a new seed. The generation log says where. Turn it off
  if it interrupts music that repeats on purpose. The guard checks the music 10
  seconds ahead of rendering it, so with Play While Rendering on a song starts a
  little sooner with the guard off: about a second on an RTX 5090. It works with
  both renderers.
- **Play While Rendering** (on by default) starts playback while the language model
  is still writing, so audio begins after the first 30-second window. It keeps all
  three models in VRAM at once. Turn it off to render the whole song in one pass; the
  same seed gives slightly different audio either way.
- **Seam redo** (12, 16 or 32 frames, default 16; streaming only) is how many overlap
  frames each window denoises again before it crossfades into the last one.
- **Sampler Plugins**, off by default, adds Lua **Solver** and **Schedule**
  pickers for both render modes. A Lua solver takes over denoising and hides the native solver control; a Lua
  schedule can also run with the native solver. Choose **Native** in either
  picker to use Flash's built-in choice. **Schedule shift** is passed to the
  chosen scheduler, with 1 leaving its curve as written.

The **LM** dropdown:

- **LM depth** (1 to 8, default 2) is how many times the language model runs its
  looped middle block. Each extra pass adds about a fifth of the depth-2 LM time
  and a little VRAM for its cache (about 115 MB at the longest songs). Upstream
  reports that 3 scores slightly higher on its benchmark but follows the prompt less
  closely than 1. The model was trained for 1 to 3 passes, so 4 and above are
  experimental: they reuse the same weights for more passes than it ever saw.
- **Write a score** (on by default) has the LM write an ABC score between the plan
  and the music. Off skips it, so the music starts sooner.
  King Balance and King Diverse were post-trained and evaluated with this stage
  off, so leave it off for the sound their authors tuned. Install either LM in
  Model Manager, restart the app to refresh the list, then select the LM under
  **Models**. Both use the standard Flash DiT and decoder.
- **Plan sampling**, **Score sampling** and **Music sampling** fold open to the
  temperature, top K, top P, repetition penalty and penalty window of each stage.
  The defaults are upstream's evaluated settings: plan 1.0 / 30 / 0.9 / 1.0 / 0,
  score 0.7 / 30 / 0.9 / 1.005 / 100, music 1.0 / 100 / 0.95 / 1.2 / 50. A window of
  0 or a penalty of 1 turns the penalty off. Upstream's advice for music: lower
  temperature is safer and more repetitive, higher gives more variety and more
  mistakes. A strong plan penalty can stop the plan from parsing, and the render
  then fails after five attempts.

**Lyric timestamps** (LRC) come from the language model's attention while it writes the
music, so there is no extra pass. Each line and `[section]` tag gets a start time, and
the player shows them as it does for ACE-Step. In the songs measured, the typical line was
within 0.2 s of the singing, though a rare one can be a few seconds off. Lines the
song skips or never reaches get no time. A tag with nothing sung under it, such as
`[Guitar Solo]`, starts where the singing before it stops, to within about a second and
a half. The **Lyric Timestamps** switch in the Post-Processing dropdown turns them off,
and the audio is the same either way. Songs rendered with the YuE2 renderer get none,
because the timing was only measured against Flash's own renderer.

The finished song's details show the plan, the settings above, the LM, DiT and
decoder files that rendered it and, when the planner wrote playable bars, the ABC
score. Songs with a saved score offer **Render with YuE2: same score** in the
song menu. This opens YuE2 in Create with the score, lyrics and style ready for
review. Each song also saves its music tokens next to the audio
(`<name>.flash-codes.json`). **Render with YuE2: same music** renders those
tokens with YuE2: the same song with YuE2's sound. See [YuE2](#yue2).

The [Post-Processing dropdown](generation.md#post-processing) applies to both
Flash generations and covers. Play While Rendering previews the raw audio. If
post-processing produces a master, it appears alongside the raw take in the library.

Flash accepts one LM adapter per generation in the Adapters section. Place Flash LM
`.safetensors` files under `<adapters>/flash-lm-adapters/`, up to three subfolders deep;
the strength runs from 0 to 2. Training Studio trains Flash LM adapters from a labelled album folder on CUDA engines
and saves every rung in that folder, so each shows in the picker. See [Flash LM training](training/flash.md).
[Cover Studio](studios/cover-studio.md#ace-music-flash-lead-sheet-cover) uses the approved
lead sheet from an uploaded recording and lets you shift its key and vocal octave.
Install the "ACE Music v1 Flash" pack from the
Model Manager. It needs the language model, the DiT and the decoder, about 10.4 GB.
Two smaller packs quantize the language model and the DiT: "(Q8_0)", about 6.9 GB
and closest to the full pack, and "(Q4_K_M)", about 5.1 GB, which drifts further
from the full-precision render of the same seed. With more than one installed,
pick the files under Models in the generation bar. With none picked, Flash uses the
Q8_0 language model when it is installed, because it is faster and smaller than the
full-precision file and stays close to it, and the largest installed file otherwise.
The weights use the ACE Music v1 Flash Community License: commercial use is allowed
under USD 500k annual revenue, and apps must credit [ACE Music](https://acemusic.ai),
which HOT-Step shows while Flash is selected and on the About page.

## Related

- [Generating a song](generation.md)
- [Getting higher quality output](quality.md)
- [Models](models.md)
- [Model Manager](studios/model-manager.md)
- [Adapters](adapters.md)
- [Plugins](plugins.md)
- [Training Studio](studios/training-studio.md)
- [Training ACE-Step adapters](training/ace-step.md)
- [Training MiniMax-Music3 adapters](training/minimax-music3.md)
- [Training YuE2 adapters](training/yue2.md)
- [Stable Audio 3 training](training/sa3.md)
