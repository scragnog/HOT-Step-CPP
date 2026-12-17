# YuE2 training

The joint training charts show raw decoder loss and its existing smoothed trend. When held-out planner readings are available, the AR chart shows the raw readings and their five-reading trailing mean. Markers show the planner freeze and the centre of the lowest full smoothing window for each loss. These markers are comparisons and do not change training or guarantee a checkpoint was saved at that step.

This guide covers training YuE2 adapters in the [Training Studio](../studios/training-studio.md) with Joint Training, the default method: what gets trained, what the dataset needs, which preset to start from, and how to pick the finished adapter by ear. YuE2 must be the training target: make YuE2 the active generation backend with the engine picker at the top of the sidebar. For how the trainer works inside, see [training internals](../../dev/training-internals.md).

## What you can train

YuE2 has two halves, and Joint Training trains an adapter for each in every step.

| Half | Also called | What its adapter changes |
|---|---|---|
| AR | The planner | Structure, diction and late-song behaviour: what gets sung where, and whether the song holds together to the end. |
| NAR | The decoder | Timbre. Most of the likeness to the artist lives here. |

The two adapters are saved together in each checkpoint and applied together at generation time.

The older Legacy seven-stage trainer was removed from the Training Studio on 2026-09-27; Joint Training is the only method offered.

## Requirements

- A GPU the app's build supports: CUDA (NVIDIA) or Vulkan (AMD, Intel, NVIDIA). On a Vulkan build Joint Training trains on a GGUF base and runs several times slower than on CUDA; roughly 4 to 5 minutes per update of 4 songs on an RTX 4090 over Vulkan, against about 1 minute over CUDA.
- A base model, picked with **Base model** on the Joint Training card:
  - **ConvRot int8** (`yue2_3b_int8_convrot.safetensors`) is the checkpoint the recipe was tuned and ear-tested on. It needs a CUDA build, and it is the default there. Other ConvRot files in the models folder, such as the 4.6B's `yue2_rs_ftw_4.6b_int8_convrot.safetensors`, are listed as **ConvRot int8** followed by the model name (the recipe was not tuned on them).
  - **GGUF** training bases include HOT-Step conversions and native yue2.cpp files such as the 4.6B BF16. Quantized GGUFs use less memory than BF16. Joint Training offers GGUF bases on any build, and the standard 3B BF16 is the default when installed and ConvRot is unavailable.
  The adapter a run produces works with every base at generation time.
- The YuE2 Joint Training Pack, installed from the Model Manager. The card warns if model paths are missing.
- YuE2 selected as the active backend. Under YuE2 the Training Studio shows Dataset, Prepare, Optimise, Train and Review. The caches are built on the Prepare page, and **Perform all stages** on the Train page builds any that are missing.

## What the dataset needs

Create and label the dataset in the Dataset phase as for any backend (see [Training Studio](../studios/training-studio.md)). Lyrics matter more here than for the other backends: the AR half trains on each track's caption and lyrics, and lyric timing supervision aligns against those lyrics. Tracks without lyrics are skipped by those stages.

YuE2 preparation stages only the dataset's included, available audio files for the latent cache, including tracks in subfolders. Excluded rows are not encoded. The preparation log reports how many files were staged out of the dataset's sample count.

Captions. The planner is prompted with one sentence in a fixed order (language, genre, vocal, instruments, mood, production, BPM). A labelling pass writes that sentence to `<stem>.yue2.txt` beside each track, using a chat provider to rewrite the existing label; MOSS has no mode for it. For tracks labelled before this existed, the "YuE2 caption" button under Enhance labels backfills them. A re-run overwrites the sidecar in place; no `.prev` backup is kept (MM3 captions still keep one).

The latent cache's "Clip captions" setting decides what the trainer reads. When the dataset has sidecars it defaults to "Sidecar lyrics, with the one-sentence YuE2 caption (.yue2.txt) as the style", which falls back to the ACE-Step caption for tracks without a `.yue2.txt`. The other modes (trigger word only, one typed caption for every clip, or the raw sidecar text) throw the lyrics away or feed field names in as style. If `.yue2.txt` files are written or changed after the cache was cut, the card warns. For Joint Training you do not need to re-cut: preparation notices the stale captions and re-reads the sidecars without re-encoding any audio.

Loudness. Since 2026-11-04 the cache encodes every track at its own level, with no loudness normalisation, for every training method, the same as the other backends. From 2026-10-16 it brought every track to -14 LUFS, which changed what the VAE encodes. **Perform all stages** re-cuts a cache cut at another level, such as a -14 LUFS one. A plain Start never refuses a cache over its loudness; it trains on the cache as cut. A track that peaks past full scale is turned down as a whole rather than clipped, and so is a generated take that comes out of the decoder too hot. A cache cut by the oldest prep, which clipped loud tracks instead, renders loud albums clipped; the card warns and a re-run fixes it.

The latent cache's "Rewrite the manifest" option is on by default: a re-run rewrites the manifest with the caption mode chosen above and re-cuts at the clip length, and the cached latents are reused, so it costs no GPU time. "Perform all stages" and "Train multiple" cut the cache with the YuE2 caption mode, and re-cut a cache that was cut with the ACE captions while `.yue2.txt` files sit beside the audio; the card warns about such a cache until it is re-run. Direct **Start joint training** checks that the latent cache, codes and lead sheets are ready, along with vocal stems and lyric cursor spans when lyric timing is on. If an input is missing, it reports the prerequisite and points to **Perform all stages** or the Prepare page. It still runs the selected missing-caption pass and native manifest conversion, but does not add cache preparation stages.

**Caption tracks that have no YuE2 caption** (on by default, on the Joint Training card and for Train multiple): before training, every track without a `.yue2.txt` is re-captioned from the audio, the same as the Label step with only the caption box ticked. It rewrites the ACE caption and writes the MM3 and YuE2 captions; lyrics and BPM are left alone. Pick Gemini (with any model from the live list) or MOSS; MOSS still needs a chat provider such as Gemini for the one-sentence YuE2 caption. It does nothing when every track already has a `.yue2.txt`, and training stops rather than fall back to the long ACE captions if any track is still missing one afterwards. In a batch it is the `captions` stage, before the latent cache; if tracks are still uncaptioned afterwards (a network outage fails every call at once), the batch waits ten minutes and runs the stage again, up to three times, before giving up on that album.

Files named `*.engine.wav` in a dataset folder are ignored. Older versions left them beside the source as conversion caches; they are copies of real tracks and, if trained, teach the adapter instrumental versions with no lyrics. Delete any you find.

The cache stages are latent cache, codes, lead sheets, vocal stems and lyric cursor spans. The last two are only needed for lyric timing supervision, and appear once its toggle (its own card, between lead sheets and the stems) is on. "Perform all stages" runs them in order; beside it, the clear card deletes the vocal stems and the dataset's MM3 and ACE caches. It keeps the YuE2 latents, codes, lead sheets and prepared set (about 40 MiB an album, but minutes of GPU to rebuild; they are rebuilt anyway when the audio, captions or loudness change) unless you turn on **Also delete the YuE2 latents, codes, lead sheets and prepared set**. Source files, labels and adapters are always kept. Each stage card opens collapsed: its run button stays visible (it reads "... again" once the stage is complete), and clicking the title shows the explanation, status and settings. Lead sheets can be previewed as each source finishes, not only when the stage ends. Use **Perform all stages** to build or refresh caches and the prepared dataset. Direct **Start joint training** uses the prepared inputs and does not run cache preparation stages.

On the **Codes** card, **Tokenizer** picks the real-audio tokenizer that makes the codes: v9 (`yue2-tok-f16`, the default) or WannabeTokenizer V1, V2 or V3 by ManyOtherFunctions (`yue2-wannabe-v1-f16`, `yue2-wannabe-v2-f16`, `yue2-wannabe-v3-f16`), each a separate download from the Model Manager. V3 is the author's newest release; V2 stays the recommended one for now. It sets a song's level before reading it: a song whose gated RMS level is outside -19 to -13 dBFS gets one gain for the whole song that moves it to the nearer edge, with a peak limiter if it was raised. Songs inside that range are read as they are. V1 and V2 always read the song at its own level. After a change, the next run re-encodes every source. **Perform all stages**, **Train multiple** and remote workers use the same choice, and re-run the Codes stage when the cache's codes came from another tokenizer. Adapters trained on WannabeTokenizer codes train and render without the companion decoder adapter (`nar_lora_joint_v9`). This is automatic: the adapter file records it, so it holds for every render of that adapter, previews included. In blind listening tests on real tracks, WannabeTokenizer V2 without the companion was preferred to v9 on simpler mixes; on dense mixes the two were within noise.

"Perform all stages" sends one accepted preparation command. The server captures the dataset and source revisions, selected worker, stage list and (for the joint card) the visible form before preparation begins; preparation-only ends without starting a trainer. Direct **Start joint training** also submits a captured operation with the clicked form, recipe version and worker, plus the dataset and source revisions. It runs only the joint stage. The server refuses a conflicting active pipeline or changed source; a repeat with the same admission key returns the same operation. Only one start is accepted at a time per dataset, even from two browsers. The operation keeps running after you close the Training Studio — reopen the dataset's Prepare or Train page to see the latest command and each stage's status, with Pause, Resume, Cancel and explicit Retry for a failed or interrupted command. The preflight skip list above the button is advisory; the server checks current artifacts before each stage, and a changed dataset or source stops the accepted command rather than running against stale data. A form edit after pressing a button does not change its captured command. If the server restarts, the run waits for an explicit retry; it does not start another training job on its own.

How many tracks: the app warns below 10 files. Joint training has no separate
minimum; the validated adapter runs used 14 tracks and the audit's worked
example is a 15-track album, while Dataset-Calibrated Training scales a run by
the album's audio minutes rather than its track count.

## Optimise (optional)

The YuE2 phases run **Dataset → Prepare → Optimise → Train → Review**. Prepare holds the latent cache, codes, lead sheets and the optional lyric-timing stages; Train keeps the joint training card, **Train multiple** and the ladder, and its **Perform all stages** still runs any missing preparation first.

Optimise measures the prepared album before training. Nothing on it changes training by itself. Every result is saved in the dataset's own folder, beside the audio, as `_hotstep-optimisation.json`, one section per measurement, so it can be read again later without the app.

**Base model loss** measures how far the album is from what YuE2 already knows: the base model's loss on every song, with no adapter. **Planner CE** is how surprised the planner is by the album's songs, structure and lead sheets; **Decoder MSE** is how surprised the decoder is by its sound, averaged over three noise levels on the same 60 s window training uses. Higher means further from the base, but dense, busy music also reads higher, so compare albums of a similar style. The page lists every song, most unfamiliar planner first: a song far out of line with the rest is worth checking for a wrong caption or lyrics before training. The same album measures the same every time (fixed crops and noise). It runs the same preparation as training (reused when unchanged) and takes about a minute for a 20-song album on an RTX 5090, with the engine left running. Whether these numbers predict how an album trains is not yet known; they are collected so Dataset-Calibrated Training can find out.

## Training method

**HOT-Approved** is the first built-in preset in the Joint Training card. It selects the experimental Fixed recipe method. It defaults to the bf16 base, the one it was tuned and ear-tested on. Any other base in **Base model** also works, and a quantized GGUF base needs less VRAM; the card notes that HOT-Approved has not been ear-tested on that base. On a 16 GB card, also turn on **Stop the engine during training** under Checkpoint previews: with the engine left up for previews, training and the engine together need more than 16 GB. Prepare the native dataset after selecting it so the lyrics and caption receive the matching cleanup and grammar. The style line starts with the bare trigger word, or the dataset slug when no trigger is set, once and without an "in the style of" wrapper. The prepared caption marker is now `fixed-recipe-v3` so the caption-dropout prompts keep that same bare prefix. Older prepared datasets need re-preparing; automatic preparation refreshes them on the next run, with no folder deletion needed. Section tags are written in Title case (an unrecognised tag such as [Breakdown] is kept as [Breakdown]). ABC dropout is 0.5, so training covers CoT Full and Off. Caption dropout is 0.5 and replaces the style line with the bare trigger or dataset slug, keeping lyrics; text, lyric and both dropouts stay at 0. The preset pins a rank-64 LoRA (alpha 64), 1500 steps, seed 42 and a checkpoint every 200 steps, and selecting it fills those fields in. Steps, seed and save interval are locked while HOT-Approved is selected because it is a fixed recipe. Older saved overrides are replaced with those fixed values before display or submission, and do not appear as changes from defaults. Saved and imported HOT-Approved presets finish applying before Start becomes available. Choose another preset to edit the schedule. It trains one song per update with a 60 s decoder crop and keeps the installed companion decoder. Training speed and sound quality still need a listening test.

Since 2026-09-27 Joint Training uses one recipe, taken from how the YuE2 technical report says the base model itself was trained, as far as an adapter can follow it: the planner's loss weighted at a quarter of the decoder's, AdamW with betas 0.9 / 0.95 and weight decay 0.1, the decoder trained on whole songs (the presets crop it to 60 s, which a blind test scored level with whole songs), several songs averaged into each update, and the style text or lyrics dropped from the prompt on some steps. Its audio cache uses the same loudness as every method: -14 LUFS from 2026-10-16, and no normalisation since 2026-11-04. It has no KL anchor and no early stop: the run goes to the update count, saves a checkpoint at a fixed interval (ten per preset), and you pick the rung by ear.

It replaced the earlier recipe (Prodigy, a KL anchor and KL stop, lyric timing, a 60 s decoder window, then a refinement pass) after a blind ear test on a full album: every rung of the new recipe scored 5 on diction, audio and coherence, with no looping, bad endings or late-song decay at any point, and likeness reached 5 by 100 updates. It was judged better in every way. The old recipe still exists in the server and engine so that its runs can be resumed, but the card no longer offers it, nor the "Refine a finished adapter" box.

Two of the recipe's numbers are agreed guesses rather than report values: the learning rate (1e-4; the report only gives full-model rates) and the three prompt-dropout rates (0.1 each; the report says the drops happen but not how often). The rest are the report's.

Things to know:

- The first run on a dataset needs its prepared set built with the prompt variants the recipe trains on. **Perform all stages** and **Train multiple** can do this; direct **Start joint training** asks you to prepare missing inputs first.
- Songs per update multiplies the time per update: 4 songs with the presets' 60 s decoder crop is about 17 s an update on an RTX 5090, 8 songs about twice that; 4 whole songs is about 28 s, 8 about 60 s. Whole-song decoder training takes about 12 GB of VRAM. If a song and its prompt do not fit the model's context, the decoder trains on the longest window that does.
- The planner always trains on whole songs, so preparation leaves out a song too long for the model's 24,576-token context (at most about 16 minutes of audio, and far less with long lyrics or a dense lead sheet: an 11-minute song with a busy sheet can already be over). The prepare log names each song it skips and its token count. The rest of the album trains as normal. Preparation fails only if no song fits.
- Lyric timing supervision is not used by this recipe; the toggle only decides whether the stem and alignment stages run, and it is off by default.

## Recommended settings

On an NVIDIA build, Joint Training can choose a GPU for each run. Leave **Training GPU** on **Settings GPU** to use the card selected in Settings. A chosen card is pinned by UUID and appears as CUDA0 inside the trainer.

Pick a preset. Fast, Balanced and Thorough are the same recipe and all train a dim-128 LoKr; they differ in how many updates run, how many songs each update averages, and how often a checkpoint is saved. All three train the decoder on 60 s crops. Times are estimates for a 15-track album on an RTX 5090, from measured per-update times.

| Preset | Updates | Songs per update | Decoder | Checkpoint every | Time (card shows it relative to Balanced) |
|---|---|---|---|---|---|
| Legacy | up to 500 (stops at planner KL 1.0) | 1 | 60 s crops | 25 updates | ~20-25 min, varies |
| Fast | 100 | 4 | 60 s crops | 10 updates | ~30 min |
| Balanced (default) | 200 | 4 | 60 s crops | 20 updates | ~1 h |
| Thorough | 300 | 8 | 60 s crops | 30 updates | ~3 h |

**Legacy** runs the recipe the card used before the current presets: Prodigy with cautious updates, one song per update, a dim-256 LoKr (alpha 256), caption dropout 0.5, and a stop once the planner's KL to the base model reaches 1.0. It can finish sooner than Fast because it stops early, but its adapters scored lower by ear than the new presets, which fixed its weak endings, structure problems and late-run degradation. It is close to the old recipe, not exact: lyric timing is off (it needs vocal stems and alignment first), and an audio cache already cut for the new presets is not re-cut for it. With checkpoint previews on, it renders a preview at every saved checkpoint, as the other presets do.

**Save every** (Legacy, KL target only) can count in **Steps** (default 25) or **AR KL** (default 0.15). In AR KL mode a rung is saved, and previewed, each time the planner's KL passes the next multiple of the value, up to the KL target, plus one at the target itself. Steps saves still happen every 25 updates as resume points, but they get no preview. Once the planner freezes, its KL stops moving, so the decoder phase saves and previews every 25 updates instead. If previews pause training (cards under 28 GB), the run also pauses every 25 updates during the planner phase, so you get extra previews there.

The optimizer is a setting under **Advanced**. Fast, Balanced and Thorough default to AdamW (graph), which runs the recipe's warmup and cosine decay; Legacy defaults to Prodigy. Plain AdamW uses a flat rate after warmup, with no decay.

**Advanced** also has a **Legacy recipe** section with the knobs only Legacy reads: what ends the run (AR KL target, step count or target loss), the KL target and how it is read, planner and decoder learning-rate scales, the KL anchor, caption dropout, the spike guard and its stop, and the learning-rate schedule. Under the other presets the section is greyed out, because they fix their own values. A blank field uses the recipe's own value.

**Train the decoder on after the KL stop** (Legacy, KL target only; on by default when you pick Legacy): at the KL target the planner freezes instead of the run ending, and the decoder trains alone until its reconstruction meter flattens. That is the plateau test the Refine page used: a line fitted through the last 10 checkpoints must gain at least 0.5% across them, or the run stops. A decoder checkpoint is kept only if its reconstruction beats the best so far by 0.003, so the ladder shows real gains. The decoder budget (250 steps by default) and **Updates** both cap it, so raise Updates if the KL stop comes late. An optional reconstruction target also stops it.

**Held-out planner gate** (Advanced, off by default, any preset): holds a few songs out of training and scores the planner on them every few updates. When that held-out loss stops improving, the planner goes back to its best reading and freezes there, and the decoder trains on for its own budget, so a run can end the planner's training at the point it starts to memorise instead of at a fixed KL or step count. The card shows how many songs are held out, which ones, and how many are left to train on before you start; 20% of the songs, rounded up and never fewer than 3, are chosen from the eval seed, and at least one song must remain. The settings are:

- **Check every:** updates between readings (10).
- **Min epochs:** passes over the training songs before the planner may freeze (5). The held-out songs do not count.
- **Patience:** readings in a row that fail to beat the best before it freezes (3).
- **Epsilon:** how far below the best a reading must be to count as better, in absolute cross-entropy (0.001).
- **Eval seed:** seeds the choice of songs and the readings (42).
- **Decoder steps after freeze:** the decoder's budget once the planner freezes (250). It must be above 0, and **Updates** caps the run as well.

These are starting settings, not validated ones. A reading takes about 4 s for 5 held-out songs, so checking every 10 updates adds roughly 25% to the joint phase. The live line under the Start button shows the latest reading, the best so far and how many readings in a row have failed to improve. Every checkpoint from the freeze on pairs that best planner with the decoder of its own step. Before the freeze, a checkpoint whose planner has moved past the best reading also carries `planner-best.resume`, a copy of the best planner, so a run resumed from it still goes back to the best reading. Checkpoints that share a best reading share one copy on disk (hard links), and deleting one folder leaves the others whole. After the freeze, every checkpoint holds the same planner, so its AR file is a hard link to the best step's AR (or the previous frozen checkpoint's) when the weights match: the run stores that planner once, each folder still holds a full AR/NAR pair, and **Use this rung** cleanup removes only the other folders' links. The linked file's header keeps the step it was first written at. The ladder marks those rungs **planner frozen**, and the adapter list shows no loss for a frozen AR, since none is logged after the freeze. A resumed run keeps its own gate settings, held-out songs and decoder budget, and never holds out new songs. A run that used the gate cannot be planner-refined or chained into automatic refinement, and the gate does not work with the wsd schedule.

Every joint run, whatever the preset, logs the planner's KL to the base model at every update and the decoder's reconstruction and drift meters at every checkpoint, so runs can be compared. The KL reading costs about 7% of each update under the new presets, which do not otherwise read it.

The new presets save ten checkpoints each, so the ladder to listen through is ten rungs long; see Picking the adapter below.

How the presets were chosen: the first ear test (8 songs x 200 updates, whole songs, dim-64 LoKr) reached full likeness and quality by update 90. A blind test with three takes per condition then scored 60 s decoder crops level with whole songs, at about 40% less time per update. The current values, 200 updates and dim 128 for Balanced, come from an overnight batch of albums at those settings that sounded right by ear; whole songs gave no audible gain over crops, so every preset crops.

Defaults the card ships:

| Setting | Default | Notes |
|---|---|---|
| Adapter type | LoKr, dim 128, factor 4, alpha 256 | About 213 MB for the AR and NAR pair (dim 64 is about 106 MB); the card shows the expected size for whatever dim, factor or rank you enter. DoRA is also offered: a LoRA pair with a learned magnitude per output row, using the LoRA rank and alpha. It is untested on YuE2 and takes a little more VRAM and time per update. Joint training only; a run resumes with the type it started with. |
| Learning rate | 1e-4 | Linear warmup over 3% of the updates, then cosine decay to 0.1x at the end. |
| Weight decay | 0.1 | The report's value. |
| Adam beta2 | 0.95 | The report's value; the old recipe used 0.999. |
| Planner loss weight | 0.25 | The report's value. |
| Prompt dropout | 0.1 text, 0.1 lyrics, 0.1 both | Agreed guesses; the report gives no rates. |
| ABC dropout | 0.5 | Matches the report's balanced mix of tasks with and without a score. |
| Decoder crop | 1500 (60 s) on every preset | The report packs whole songs; 0 trains on them. In a blind test the crop scored level with whole-song runs and trains about 40% faster. |
| Planner crop | 0 (whole song) | Off by default and not yet tested by ear. The planner trains on only the first this-many frames of each song (25 per second). It is the biggest speed lever, since the planner's backward pass is the largest cost of an update, but the planner never learns the rest of the song or its ending, and whole songs are what fixed endings and structure in this recipe. Only applies while the decoder crop is on. |
| Save every | 10 / 20 / 30 updates (Fast / Balanced / Thorough) | Ten rungs per preset. |
| Lyric timing supervision | Off | Not used by the recipe. |
| Checkpoint previews | On, in parallel, one full-song draft take per checkpoint on the fixed preview seed. **Takes per checkpoint** (1 to 4) adds takes on fresh random seeds. **Preview AR scale** defaults to 0.6 for the music adapter, including manual renders from the ladder; the sound (NAR) adapter stays at 1.0. Previews use the planner and composer sampler settings and CFG from the YuE2 LM tab, as they were when the run started (manual renders use the current ones). On a card under 28 GB, or one the app cannot measure, training pauses for each preview instead | The run's ladder; see Picking the adapter. |
| Stop the engine during training | Off | In the Checkpoint previews section. The parallel previews need the engine up, so turning it on hides "In parallel with training". Turn it on (and previews off) on a smaller card. |

When to move off them:

- Turn "Stop the engine during training" on, and previews off, on a card without room for the trainer (about 14 GB) plus the engine and a render (10-12 GB) at once; then render the ladder after the run.
- The form is saved per dataset in this browser, so your settings survive a restart. "Changed from defaults" under the presets lists every setting you have moved off the recipe default for the adapter type you chose. LoRA and DoRA fill their own alpha and KL stop when you pick them, so those are not flagged; the adapter type itself stays flagged, because you chose it. Reset one with its arrow (it returns to that adapter type's default), or all of them with **Reset all to defaults**, which also returns the adapter type to LoKr.
- **Your presets**, under the Fast / Balanced / Thorough buttons, saves your current settings under a name in this browser. It never saves dataset, checkpoint or output paths. Click a preset's name to load it; the server applies older LoRA defaults before any settings saved in the preset. A failed load leaves the form as it was and shows an error. The preset is highlighted while the form matches it. The save icon overwrites it with the current settings and the cross deletes it, each after asking; saving under an existing name also replaces that preset after asking. The download icon on a preset saves it as a `.json` file to share or back up, and **Import** adds presets from such a file (any paths in it are dropped).
- Every YuE2 training stage is stopped as hung only when it prints nothing for an hour. There is no total time limit, so a slow GPU or Apple Silicon can run a long job to the end.

**Changing intervals mid-run.** While joint training runs, **Checkpoint every** and **Preview every** sit under the Stop button. Type a new value and press **Apply to this run**. Blank fields stay as they are, and the run does not stop: the trainer picks up the change after the step in progress. Checkpoints count from step 0, so 50 saves at 50, 100, 150 and so on. **Preview every** shows only on a run that pauses for previews. It counts from the last pause, and if the new pause is already behind the current step, the run pauses for a preview after the step in progress. A run that renders previews in parallel previews every saved checkpoint, so there **Checkpoint every** sets the preview interval too. The KL rung spacing (**Save every: AR KL**) cannot be changed mid-run.

**Dataset-Calibrated Training** (off by default, experimental) sizes the run to the album instead of running the preset as shown. The update budget and preset checkpoint interval scale by the album's audio minutes divided by 45, with a multiplier between 0.6 and 2. With a preset interval the ladder still has ten rungs: a 32-minute album on Balanced trains for 140 updates and saves every 14, a 74-minute album for 330 and every 33. If you enter a checkpoint interval yourself, training uses that interval. The card estimates the calibrated update count and checkpoint interval before Start when it has the audio duration. Calibration uses audio minutes. Songs per update does not affect the multiplier, so the number of passes through the dataset can vary. The rule comes from the ear-scored ladders of the earlier recipe, where longer albums took longer to reach full likeness. It has not yet been confirmed on this recipe, and runs with it on are that test. It applies to new runs, single and in "Train multiple" (each album is sized on its own), never to a resume. The training log gives the numbers it chose and the run records them. Off, training is exactly as before.

"Train multiple" runs the whole chain (cache, codes, lead sheets, preparation, joint training) for several datasets in sequence with shared settings and a separate output folder each. Its dataset picker hides datasets that already have a linked YuE2 adapter pair; turn on **Show trained** to list them again for a retrain. The batch runs on the server: it survives a page reload, and after a server restart it is listed as paused so you can resume it with every finished stage kept. The batch panel above the Training Studio phases, shown only while a batch is running or paused, lists the queue, the running stage's step count, and a link back to the running training from anywhere in the studio.

## Reading the training charts

Resuming an interrupted joint run keeps its original calibrated step budget,
save interval and preview cadence. A larger Steps value extends the budget;
a smaller value does not shorten it. Live interval edits are restored too.
A verified resume adds new segments to the original run folder, keeping its
earlier checkpoints, previews and loss history together. Refinements still
start a separate run. A manual resume path or a run with invalid saved pacing
gets a fresh output folder.

Joint-training previews and user generation take turns on the shared engine
queue. A training run's preview waits for the active generation to finish,
then goes ahead of any queued generations, which keep their order. It holds its
turn through model loading, rendering and cleanup before the next generation
can start.

Joint training, the separate AR and NAR trainers, and the older Refine view share two panels. They sit side by side on a wide screen and stack in a narrow window. Progress is counted in steps; these runners do not report epochs.

- **AR (stage 1)**: "Stage 1 writes the song's coarse token plan from lyrics and tags."
- **NAR (stage 2)**: "Stage 2 turns stage 1's tokens into fine audio detail."

For joint runs, the AR panel starts with **AR CE**, **KL vs base** and the configured KL stop reading selected. AR CE is the planner's cross-entropy, separate from the combined training loss. The NAR panel starts with **Decoder loss** and **Reconstruction** selected. Reconstruction is recorded at checkpoints, so its points are sparse. **More** reveals **Cursor CE** and **Learning rate** on the AR side, and **Drift** and **Learning rate** on the NAR side.

| Metric | How to read it |
|---|---|
| KL vs base | How far the planner's token predictions moved from the frozen base. Higher means more change, not better. |
| Drift | How much the decoder's predictions changed from its starting adapter on fixed probes. |
| Reconstruction | How closely one denoising step rebuilds the training latents on fixed probes. Lower is better on those probes, not a listening score. |
| Grad norm | Overall gradient size before clipping. Spikes flag an unstable update. |
| Token-grammar check | Validation on the minted token pack. It should stay roughly flat; rising means token-grammar damage. |

The card starts joint runs only. An AR-only or NAR-only run is started from the API (`POST /api/training/datasets/<id>/yue2-ar-train` and `.../yue2-nar-train`), and its chart starts with **CE**, **Token-grammar check** and **Grad norm** (AR) or **Decoder loss** and **Grad norm** (NAR). Learning rate is under More for both. In joint runs, Grad norm is one global value for both sides and appears once below the pair. The stats line also shows the step count, **Pace** in seconds per step and **VRAM** when recorded.

The KL stop curve uses the saved run's settings. Its label is **KL mean (N readings)** for the configured mean window, or **KL trend (30 readings)** for the fitted trend. Refine can show a partial mean after five readings while that window fills. A KL target line appears for KL stop mode. Loss stop mode instead shows **Composite loss stop mean** and its target below the pair; that combined loss is separate from AR CE.

In an AR-only run the NAR panel says "Stage 2 not trained in this run"; a NAR-only run shows the reverse. When the planner freezes, **Planner frozen** marks where its lines end while the NAR chart continues. Older runs missing a metric say "Not recorded for this run"; the chart does not invent earlier values.

**Whole-run mean** on the joint card averages the run's logged losses. Checkpoint loss labels still average up to 20 logged steps ending at that checkpoint. Use these diagnostics to spot changes during training, then listen to the checkpoint previews to choose an adapter.

## Training on another PC

A second PC with its own GPU can train YuE2 batches while this one does something else, managed from this PC's Training Studio.

1. On the other PC, install HOT-Step at the same version, copy the YuE2 models it needs (the files under `models/yue2` and `models/supersep`), and set **Worker token** on the Environment tab of Settings to a long random string. The app only listens on the local machine by default, so also set `SERVER_HOST=0.0.0.0` in its `.env` (otherwise this PC cannot reach it). Allow inbound TCP 3001 through its firewall, and start the app.
2. On this PC, set **Training workers** to `Name=http://<its address>:3001` and **Training worker token** to the same string.
3. Start **Train multiple** here and pick the worker under **Run on**. For each dataset, this PC writes any missing YuE2 captions (always with Gemini, so the worker needs no API keys), sends the audio, sidecars, labels and the preview lyrics Lyric Studio would pick, and adds the dataset to the worker's batch. The first dataset starts training while the rest are still being sent. A second send of the same dataset copies only files that changed.
4. The studio switches **Train on** to the worker so you can follow the run: job control (start, cancel, status) comes from there. This PC copies each checkpoint's AR and NAR weights and each finished preview into its own `yue2-joint-adapters/<trigger>_<date>_<time>` folder as they land on the worker (the date and time are when the run started there). From then on the run is an ordinary run on this PC: the ladder, previews, rung and album scores, Use this rung, cleanup and Finish scored all read and write local files. Until the first sync lands a new run, the Train page says it is waiting for it. Once the worker's run has ended, its previews are all rendered and every file has been copied, the worker's copy is deleted. A run stopped part-way (interrupted) stays on the worker so it can resume. Deleting a copied run here also stops it coming back on the next sync.
5. **Fetch finished adapters** copies every adapter pair the worker has linked (by a finished ladder, "Use this rung", or the end of a run) into this PC's adapters folder, under the same relative path, and links it to the album preset here.

Syncs run in the background whether or not the studio is open: every 15 seconds while the worker is training or has files still to copy, every 2 minutes otherwise. The Review page shows the last sync, what is still to copy, and a **Sync now** button. Training weights for resuming (`optimizer.resume`) are never copied, so a run cannot be resumed on this PC.

Limits: only the Training Studio's routes reach the worker; generation still runs on this PC. The queue of datasets waiting to be captioned and sent lives in memory, so a restart of this PC's server drops it (datasets already on the worker's batch keep going); start the rest again and nothing already sent is sent twice. A dataset's files are not replaced while a job is running for it on the worker.

## Picking the adapter

Every saved checkpoint is a rung of the run's ladder, shown under the run on the Train page as soon as training starts. With previews on (the default) each rung gets one full-song draft take (12 decoder steps, the caption of the dataset's first sung track, and by default the newest lyrics generated for this artist in Lyric Studio, so each rung sings a song it never trained on; **Preview lyrics** switches to the dataset's own lyrics, and a dataset with no generations uses its own lyrics anyway. Every rung of a run, including ones rendered later with **Render**, sings the same words) rendered in parallel while training continues (on a card under 28 GB training pauses for each preview, since both together do not fit), so the ladder is ready to listen to when the run ends; a rung without a take yet says so, and **Render** adds takes. Artist takes render to the composer's normal limit so you can hear when a song fails to end. **Comparison preview seconds** appears when you enable a baseline or control take and caps those optional takes.

Take 1 uses seed 424242 on every rung. With the same seed, prompt and lyrics, neighbouring rungs write similar lead sheets: tempo, key, intro and section layout tend to stay put while the melody and chords change. That makes take 1 the one to compare rungs on, since most of what changes between them comes from training. With **Takes per checkpoint** above 1, take 2 onwards use a new random seed on every rung, so it is a song no other rung made. It shows how the checkpoint does on a fresh draw and catches failures (a garbled line, a runaway ending) that the fixed seed happens to miss, but it is not comparable rung to rung. Once a rung has its fixed-seed take, **Render** adds random-seed takes only. Rendering in parallel keeps the engine running during training, which is why "Stop the engine during training" is off by default; on a smaller card turn previews off and render the ladder afterwards.

Each preview re-plans until its lead sheet passes the judge with no plan flags (one chord for the whole song, a looped riff, a melody on one or two pitches, too few sections), up to 10 tries, and every take lists its flags. When a checkpoint cannot produce a clean plan in 10 tries, the least-flagged plan is rendered anyway and the rung shows a red banner saying the checkpoint is not writing good plans.

The Joint Training progress graph, step count and live loss stay visible while training and after it ends. **Blind rungs** only hides the checkpoint details in the listening ladder.

Joint ladders start with **Blind rungs** on. The cards appear as Rung A, B, C in letter order, with the step and training meters hidden while you listen. Turn it off in the ladder header to see the usual step order and details. The label stays with its checkpoint if you leave and return or more checkpoints arrive. Score each rung 1-5 on likeness and corruption and leave notes; the saved score records whether you rated blind and which letter you saw, alongside the real step. The floating scoreboard marks the best by an overall score (likeness and inverted corruption averaged, minus a small penalty for re-plans). Press **Use this rung** on your pick: the checkpoint becomes the dataset's adapter (linked to its Lyric Studio album preset) and a cleanup dialog offers to delete the other checkpoints, the previews of the other rungs, the run's resume file, other joint runs for the dataset, and the vocal stems and other backends' caches, with sizes. **Keep everything** also finishes the ladder. After cleanup succeeds, the app reveals the step behind your chosen letter. The YuE2 latents, codes, lead sheets and prepared set are kept; so is the batch's **clear cache** option. The chosen rung's adapter files, the source audio and your scores are never touched, and the run stays where it is, marked finished. Blind rungs do not apply to the older Refine ladders.

Above the rungs, **How well did this album train?** takes one 1-5 score for the whole run, with notes, and for **Instruments** and **Vocals** which way each missed at the rung you would pick: **Under** (the band's sound or the singer never really arrived), **Right**, or **Over** (overcooked: memorised parts, the same riff or phrase in every song, garbled words). The score says how well the album trained; the directions say whether its next run should train more or less. Score it against your other albums, not against this run's rungs: most rungs end up at likeness 5, so the rung scores show how fast an album trains but not how well, and this score is what Dataset-Calibrated Training learns the difference from. The cleanup keeps what that learning needs: the run's loss log is copied into the dataset's `train-logs` folder when a rung is chosen or a run is deleted, and the lead sheets are saved as `yue2-sheets.json` before a full clear deletes them.

Batches score the same way: a run's ladder appears on the **Review** page as soon as it has a complete saved AR/NAR checkpoint pair, with how many rungs are still unscored. Runs without previews stay visible too; open the ladder and use **Render** to add takes. Click a row to open that run's ladder on the Train page. Starting a run clears the previous selection; the new ladder is empty until its first checkpoint arrives. When a dataset has more than one run (a cancelled one and a retrain, say), a **Run** list above the ladder switches between them. A warning marks a previous run: **Render** and **Use this rung** act on the run shown. Once a ladder has a scored rung, **Finish scored** captures the best-scored rung for every ladder you tick and queues those exact checkpoints in one server-side batch. The server checks the run and score revision when you press Finish; if the ladder changed, refresh it and choose again. A missing human score never becomes a scored rung from metrics alone. Manual **Use this rung** keeps its separate cleanup choice.

The ear test that set the recipe scored 5 on every quality criterion at every rung, so the pick there was the last rung; on other albums, listen for the point where likeness stops improving.

## The Refine phase (earlier recipe)

The Refine tab is hidden since 2026-09-27; its code is kept. It belongs to the earlier recipe and its KL rungs, and the Review page still opens those ladders on it. What follows applies only to runs made before that date and to refinements started from them.

Refine keeps the source run's Preview AR scale for its training previews and manual ladder renders, defaulting to 0.6 for older runs. The sound (NAR) adapter stays at 1.0.

Refinement continues the finished run with the planner live, saves a checkpoint each time the KL crosses the next rung, and renders previews per rung so you can hear where it starts to fall apart late in the song. Its defaults:

| Setting | Default | Notes |
|---|---|---|
| KL ceiling | 2.0 | A search range, not a target. Late-song decay has shown from about 1.7 on some albums and not at all by 1.8 on others. |
| Rung size | 0.1 KL | Smaller rungs mean more previews to listen to. |
| Learning rate | 0.1 times the source run's | |
| Tracks per rung | 2 full-song takes | Take 1 is **this rung's plan**: the rung's own planner writes the lead sheet. Take 2 is the **shared sheet**: the lead sheet the first rung wrote (the earliest rung whose plan passed the judge), so across the ladder take 2 is the same song and only the rung's composer and decoder change it. Every rung uses the same seeds (take 1 424242, take 2 424243) and the same sequence of re-plan seeds. Both takes render as one engine batch. Render more adds own-plan takes. The scoreboard's Overall subtracts 0.25 per replan per take and 0.1 per plan flag per take the rung planned itself, capped at 1 together. |
| In parallel with training | On | Needs VRAM for both, about 22 GB measured. Untick it on a smaller card. |
| Draft quality | On | Previews only: 12 decoder steps instead of 32, about a third of the decoder time. Timbre is a little softer; structure, diction and late-song behaviour are unchanged. |
| Keep a checkpoint per recon drop | 0.003 | Further decoder training only: a checkpoint is kept when the reconstruction meter has dropped by at least this since the last kept one; the rest are deleted once a newer one lands, so the ladder shows progress rather than every 10 steps. The newest checkpoint is always kept. |

The rung that crosses the KL ceiling is rendered too, like every rung before it. Each take shows how many planner and composer re-plans the render needed, and each rung sums them; rising counts are an early sign of over-training, softened by the app's own auto re-plan at generation time.

Each take's lead sheet is also read for legibility, since a plan can pass the health check and still be a bad song. A take is flagged when a voice repeats the same one-to-four-bar cell for 32 bars or more without variation, the vocal melody uses fewer than four pitches, the whole sheet has fewer than three chords, or the plan has fewer sections than the lyric has section tags. The rung shows "plan flags n/takes" in red, with the reasons on hover, and each flagged take names its worst finding. The thresholds were set against a handful of base and adapter plans, not against ear scores, so a flag is a prompt to listen closely, not a verdict, and it does not move the scoreboard. Cleanup now keeps every take's record and lead sheet (only the audio goes), so the flags can be checked against your scores later.

Pick the last good rung by ear. No automatic measure has been able to tell a good rung from a decaying one, so the ladder is a listening test. Score each rung's likeness (higher is better) and corruption (lower is better); a floating scoreboard ranks the rungs by an overall figure, (likeness + (6 − corruption)) / 2 minus 0.25 per re-plan per take (capped at 1), and marks the best one. Ties go to the earlier rung, which has drifted less. The scoreboard is a suggestion; the pick is yours.

When a ladder finishes, the panel says so and waits for you to press "Use this rung" on your choice. With "Further training for NAR" on, the decoder then trains on from that rung with the planner frozen, until its reconstruction target (0.25), the 250-step budget, or the plateau, whichever comes first. The plateau is read from a line fitted through the last 10 checkpoints (100 steps): the run stops when that line gains less than 0.5% across them, so one noisy reading no longer ends it, and it cannot stop in its first 100 steps. Turn **Stop at the plateau** off to train to the budget or the target regardless. At about 1.5 s a step, 250 steps is roughly 6 minutes. **Decoder rate (× run)** sets the decoder pass's rate as a fraction of the source run's, default 0.2, twice the 0.1 the ladder itself ran at; the ladder's pacing (a 30-step warm-up and any halving from skipped rungs) still applies on top. The plain run rate threw a converged decoder out of its basin within six steps, so raise it in small steps and watch the reconstruction meter. Pressing Stop during the decoder pass counts as finishing it: the last complete checkpoint on disk is linked as the adapter and the cleanup dialog opens, the same as when it stops on its own. The final checkpoint becomes the adapter; pressing "Use this rung" on a decoder run's checkpoint links it directly rather than starting another decoder run. The app then offers to clean up the other checkpoints and caches, and either way marks the run finished: it leaves the Review page's Finish scored list and is never deleted by a later cleanup. The ladder selection survives leaving the tab, and a refinement that starts on its own is shown as soon as it begins.

The Review phase lists every refinement ladder that still has unscored previews, across datasets, so a batch that ran overnight is one list in the morning.

If you have found the winner without scoring every rung, press **Reviewing complete** next to the ladder picker on the Refine tab: the Review phase then counts the ladder as scored, and Finish scored still uses the best-scored rung. Press it again to undo.

Once ladders are scored, **Finish scored (N)** on the Review phase finishes them on the server, one after another: for each ladder it takes the best rung by the scoreboard's overall score (ties go to the earlier step), runs Further training for NAR from it at the Refine tab's defaults (recon target 0.25, 250-step budget, decoder rate 0.2, keep-delta 0.003, plateau stop on unless you untick **Stop NAR at the plateau**), links the last checkpoint to the album preset, and cleans up with every option ticked (other runs, other checkpoints, other previews, the optimizer resume file, and the dataset's vocal stems and other backends' caches). The list shows the rung each ladder will use; untick any you want to finish by hand. It joins the end of a running batch if there is one, and shows in the batch panel like any other batch.

In **Train → Checkpoint previews**, use **Preview track** to choose an included track. The ladder uses that track’s prepared style and lyrics across checkpoints. The caption and lyrics override fields still take priority. **Automatic** takes the caption from the first sung track and uses the selected lyrics source. The first take uses the preview seed (424242 by default). Extra main-run takes use fresh seeds.

In the ladder on **Train** or **Review**, choose **Run preview prompt** to keep the run’s prompt, or select a track to try its own style and lyrics at any rung. Turn off **Random seed**, enter a seed, and click **Render more** to add one fixed-seed take. If the prepared cache is gone, manual track selection uses the track's current caption and lyrics. The track and seed settings apply to each rung you render, so you can repeat the same test across checkpoints. With **Random seed** on, each take gets a fresh seed. The initial render on an empty rung still starts with the run’s fixed seed by default.

**Planner (AR)** sets which checkpoint's planner writes the lead sheet; the decoder (NAR) is always the rung you render on. **This rung** (the default) uses the rung's own planner. Pick another rung and render on any rung to hear that planner under this rung's decoder, for example the frozen planner against the best one under the best decoder. Like the track and seed, the choice applies to every rung you render. With Blind rungs off, the list marks **planner frozen** rungs and **best AR**, the rung nearest the lowest reading of the **Held-out planner gate** (runs trained without the gate have no best AR); that rung also gets a **best AR** badge. A take planned by another rung says "planner from step N" (with Blind rungs on, "planner from Rung X"), also in **A/B compare takes**. Its file name ends in `-ar<N>`. Its re-plans and plan flags do not count toward the rung's replan and plan-flag counts or its Overall score, because they belong to the other rung's planner.

Checkpoint previews, including manual renders from the ladder, use the run's training base. Install that base on the machine rendering previews for a run copied from a worker.

A preview that reaches its length cap stopped at the preview limit, not at a natural ending.

## Using the result

Adapters are saved in your adapters folder under `yue2-joint-adapters/<trigger>_<date>_<time>` and stay there after cleanup. Runs parked in the older `refined/` subfolder are still found and count as finished. **Use this rung** on the ladder links a checkpoint to the dataset's Lyric Studio album preset. To render with a checkpoint directly, make YuE2 the active backend and pick its two files in the adapter controls in the top bar: **AR adapter (composer)** and **NAR adapter (renderer)**, each with its own strength, both defaulting to 1.

The joint adapters folder decides whether a dataset counts as trained in "Train multiple". Copying a complete run folder from another computer makes its dataset disappear when **Show trained** is off; deleting that folder makes the dataset available again. New runs include `run.json` inside the folder, so their run details travel with them.

Checkpoint loss labels for native AR, native NAR and joint runs show the mean of up to 20 logged steps ending at that checkpoint. A single step spike therefore has less weight in the checkpoint list. When an AR eval landed on the checkpoint's step, the adapter card in the top bar also shows its token-grammar check result (minted_val), which should stay flat. Both are training diagnostics, not listening scores.

The Caption source control, in Lyric Studio and in Create, picks the style caption from the training dataset: "Automatic from dataset" uses the track nearest in tempo, "From dataset track" a specific one, and "Custom" the caption you typed. It is keyed by the dataset, not the adapter, so it survives a moved run folder and a cleared cache: Lyric Studio resolves the dataset from the album, Send to Custom-Gen carries it over, and Create has a Dataset dropdown for renders with no album behind them. Automatic is the default only while an adapter is in force; a base-model render keeps the caption you wrote. Every training caption is an in-distribution prompt for the adapter, so picking one steers the render towards that track's character. The trigger opener is not added twice. See [Backends](../backends.md) for YuE2 generation settings and [Adapters](../adapters.md) for adapter handling in general.

## Known limits

- Joint Training is new. Native and reference calculations differ by documented rounding, and audio quality from it is still being qualified by ear.
- A planner pushed too far decays late in the song: looping outros, lost diction. The point where that starts varies by album, which is why refinement is a listening ladder.
- The decoder carries likeness and the planner carries structure. A run that stops the planner early can still sound like the artist and fall apart late in the song, and the reverse.
- Stop asks for confirmation first. On Windows it then ends the trainer process at once, so only checkpoints already saved survive it.

## Related

- [Training Studio](../studios/training-studio.md)
- [Adapters](../adapters.md)
- [Backends](../backends.md)
- [Getting higher quality output](../quality.md)
- [Training internals](../../dev/training-internals.md)
- [Data folder and upgrades](../data-folder.md#what-lives-there)
