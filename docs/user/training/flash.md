# Flash LM training

Train an adapter for the language model of ACE Music Flash from your own
labelled songs in [Training Studio](../studios/training-studio.md). The language
model writes the music tokens a song is made of; the adapter nudges it towards the
style of your album. You can also train a DiT adapter alongside it. Training is
native: no Python runs at any point. Every saved adapter appears in the Flash LM
adapter picker, see [Adapters](../adapters.md).

## Where to find it

Make ACE Music Flash the active backend in the engine picker at the top of the
sidebar. Training Studio then shows four phase tabs, laid out like YuE2's:

| Tab | What it does |
|---|---|
| Dataset | The dataset's tracks, captions, lyrics and ABC scores, as for every backend. |
| Prepare | Turns each track into Flash music tokens. |
| Train | Starts, stops and resumes a run, with live loss and a preview of every saved rung. |
| Review | Choose a run from any dataset to jump to its checkpoint previews, score them blind and pick a rung. |

Each dataset card shows two chips: **Tokens** (prepared songs) and **LM adapter**
(whether any run has saved a rung).

## Requirements

- A CUDA or Metal build of the engine. Vulkan and CPU builds show **Train** disabled
  with the reason, because the trainer needs operations those backends do not have
  yet. On a Mac with an M5 or later chip the run stops at the start with the reason:
  its matrix units have not been checked against the reference yet.
- Training runs on this PC. Set **Train on** to this PC.
- The **Flash LM Training Pack** from [Models](../models.md): the token head, the
  MERT audio model it reads and the stock Flash LM. You can train on another
  installed Flash LM from Model Manager.
- **Also prepare DiT latents** is on by default and requires the **Flash DiT Training Pack**.
  Pick an installed encoder from the registry. The default is the MS2 latent
  encoder by mcnameface, which also needs the Flash decoder installed (both are in
  the pack). If only the older stereo latent encoder V2 is installed, that one is
  the default. This preparation replaces the prior token corpus and records the
  encoder used. Datasets prepared with V2 keep their latents until you prepare
  them again. Preparing latents does not start training.
  **Perform all stages** prepares latents when the default encoder is installed;
  otherwise it prepares music tokens and model-written plans.

On the Train card, **Training LM** lists installed Flash LMs and their
precisions from Model Manager, including King Balance and King Diverse. The
stock family is the default when installed, with F16 first. Each run records the exact file and
uses it for LM training, the optional DiT stage, and checkpoint previews,
including the base preview. Resume needs the original file.

On the Train card, **Train DiT** is on by default. It gives you two modes.

- **Train both models together** keeps both models loaded in one trainer and
  updates both adapters at each step. It is the default when the selected GPU
  has enough memory for both models.
- **Train both models independently** alternates between trainers at each save
  and uses less GPU memory.

Both modes share the step budget and save interval unless you set **DiT steps**.
The DiT often stops improving after 500 to 1000 steps while the LM keeps gaining,
so DiT steps (blank follows the LM) stops it there. Together mode saves both
adapters at the DiT's last step; independent mode also has **DiT save every**.
When you resume a run, you may change DiT steps at a save. A lower value stops the
DiT sooner. A DiT that has already stopped in a together run cannot start again.
Each model keeps its own
adapter and optimiser, and the DiT uses rank 16 for LoRA and DoRA. The separate
LM and DiT charts show loss and other metrics. The trainer samples gradient and
adapter norms every ten steps. You can enable them in each chart's legend.
Reopen Train during a run to see its saved recipe and mode. The live charts
use that run's step budget. In independent mode, the status line shows the
active trainer (LM or DiT) and its step count. It shows Preview while rendering.

A stopped run resumes in its original mode. Older DiT runs resume independently.
A joint run resumes from matching LM and DiT states at the same step. DiT adapters
are stored under `flash-dit-adapters/`, separately from the LM run folder.
- Labelled tracks: each song needs its caption and lyrics. A track marked
  excluded is skipped.
- About 8 GB of video memory to train, plus 6 GB if previews render beside
  training (see below). The app stops the engine while a job needs the whole card
  and restarts it afterwards.

## Prepare

ABC scores (lead sheets) are made on the dataset's **ABC scores** step, before Prepare ([Training Studio](../studios/training-studio.md#workflow)); that is where you pick the transcriber and can redo them. Prepare still checks: any usable song without a score is transcribed first, so it needs SheetSage2 installed (`yue2-sheetsage2-f16` in Models) while a score is missing. When the card has at least 16 GB of free video memory with the engine stopped, Prepare transcribes and makes tokens at the same time and adds the new scores to the tokens when both finish; otherwise it transcribes first. Existing ABC sidecars are kept. A transcription can soft-fail, leaving that song without a score.

Prepare then listens to every labelled track with MERT and turns it into music tokens
with the Flash token head, one token per 40 ms. It also saves the head's eight
best guesses per frame, which soft targets use. A track with an ABC score (the
lead sheet from the dataset's ABC scores step) takes it along, with its tempo set to the
track's bpm, and training then uses it (see ABC dropout below). The card shows the songs and
tokens prepared, and says when the dataset changed since: prepare again after any
edit to the audio, captions, lyrics, scores or dataset trigger. Preparing again replaces the earlier
tokens.

Last, the base Flash LM goes through the head's eight guesses for each frame and picks the
one that fits the song best, reading the prompt, the score and the tokens it has picked so far.
Music and the DiT both train on those picks. In our tests, adapters trained on them kept
more of the words. It adds about six minutes for a 43-minute album on an RTX 4090, and
the job shows how many songs are done. If you stop it, the tokens you had before stay.
**Re-rank music tokens**, under **Advanced** on the Train card, turns this off. Prepare
follows that switch too, and a dataset prepared with the other setting has to be prepared
again. Start does that for you, including for datasets prepared before this step existed.
It needs an installed Flash LM and uses the stock one when you have it.

**Model-written plans** is on by default. It uses the base Flash LM to write each
song's plan description and keeps the dataset's tempo, key, time signature and
duration when available. It requires an installed Flash LM and a running engine.

Flash puts the dataset's trigger word at the start of the training captions and
plan descriptions. It defaults to the dataset name and can be edited on the
Dataset tab. The LM and DiT each store it in every saved adapter. Run Prepare
again and start a new training run to add a trigger to an adapter for a dataset
prepared with an older version.

## Train

Choose a **preset**, check the **Training GPU**, and press **Start training**.

| Preset | What it sets | Heard? |
|---|---|---|
| HOT-Approved | LoKr, dim 128, factor 4, Music alpha 128, up to 1,400 steps, save every 200, history dropout 0.5 | Not heard yet. The earlier listening test used rank 64 LoRA for Music alone |
| Fast | 5 passes | Not heard yet |
| Balanced | 10 passes | Yes: the recipe that beat the base model by ear on two real albums |
| Thorough | 15 passes | Not heard yet |

A new form starts on **HOT-Approved**, for one dataset and for a batch. Pressing the
preset brings a changed form back to it. If you edited the form before the
switch to LoKr, it keeps your previous recipe until you choose the preset.
HOT-Approved also turns on these settings.

- **Plan & score** on. Start writes the ABC scores it needs before training.
- **Train DiT** on, with **Train both models together**. On a GPU without room for both
  models, and on a training worker, it uses **Train both models independently**. For a
  worker with 20 GB of VRAM or more you can pick together yourself.
- **Re-rank music tokens** on. See [Prepare](#prepare).
- **Stop rule** on **Target**, with **Stop Music when it loses the score** and **Stop the
  DiT with Music** on. See [Target mode](#target-mode).

The preset shows as selected only while all of these hold. **Fast**, **Balanced** and
**Thorough** set the steps and the save interval. They use LoRA at rank 32, alpha 32, a fixed
budget and no history dropout unless you choose your own settings.

A music pass is the equivalent of training on every prepared music token once.
Ten passes over a typical 13-song album take about 1,000 music steps. With ABC
scores and the default score interval, Training Studio budgets about 1,250 total
steps for the same music coverage. Derived budgets are capped at 3,000 total
steps. The Steps field shows the estimated music passes. **Save every** defaults
to a quarter of the total steps for the pass-based presets. If there is no token
count yet, the card shows that the budget will be set after Prepare.

### Adapter type

- **LoKr** is the default on HOT-Approved. **LoKr dim** sets the capacity and
  **LoKr factor** controls how weights are split. Music and DiT both use dim 128
  and factor 4. Music uses alpha 128. The DiT's alpha always equals the dim, a scale of 1
  as with LoRA. A LoKr run from an earlier version resumes at its original DiT alpha of 16.
- **LoRA** uses a low-rank pair. Rank sets its capacity. Switching a fresh form
  to LoRA or DoRA gives Music rank 64 and alpha 64.
- **DoRA** adds a learned magnitude per output row. It requires alpha above
  zero and took about 80 ms longer per step than LoRA on an RTX 5090.

The estimate is for one saved LM adapter. It updates with the adapter type,
rank, or LoKr dim and factor. When DiT trains alongside, it uses the same
adapter type and its own alpha. LoRA and DoRA use rank 16 and alpha 16 for DiT.

### Advanced

**History dropout** hides some of the earlier music during training so the Music
adapter memorises less and keeps more words. HOT-Approved uses 0.5, which hides
half the music in each training window. Use a value from 0 to just below 1.
At 0 it's off. It leaves Plan & score and the DiT alone. Older saved presets
use 0. Resuming a run keeps the value it started with.

Under **Advanced** you can also set weight decay, warm-up, window (tokens per step),
training seed, hold-out songs, loop depth and targets. **Changed from defaults**
lists what differs from HOT-Approved, each with its own reset. For LoRA and DoRA,
scale is alpha divided by rank. For LoKr, scale is alpha divided by dim on
factored sites and 1 on sites with a full second factor. Targets are **hard**
(the one token picked for each frame, the recipe that passed) or **soft** (the
top eight guesses, which lost the listening test).
Hold-out is 1 by default on an album of five songs or more, and 0 on a smaller one.
The held-out song (the last by id) does not train; at every save the trainer reads
its loss, so the curve shows when the LM stops improving on music it has not
memorised. For a song with an ABC score the run's log records the score's loss too. Each
held-out song is one fewer to learn from, and on two earlier albums the held-out
loss ranked rungs the opposite way to the ear, so listen as well. Set it to 0 to
train on every song. You can save your own presets and share them as files. Presets
saved when a new form started on Balanced still load as the recipe they were.

Two settings act only on tracks prepared with an ABC score. **ABC dropout** is the chance
a music step trains such a track without its score. The default is 0.5. A track
with no score always trains without one. **Score step every** trains on score
text every fifth step by default. This combination scored highest in a blind
listening test. Set the interval to 0 to turn score steps off. Score steps add
about 2 GB of video memory.

Prepare gives a track with a score the score's tempo in its plan. A measured tempo
can count the same song at double or half speed (162 where the score counts 81);
the plan then carries 81, so the plan and the score it trains with agree.

**Start training** prepares a new dataset, a dataset that has changed, or
one that needs latents for **Train DiT**. It uses model-written plans and the
default installed latent encoder. The card shows what Start will do first.
Add at least one usable track with audio and a caption and install the needed
models in Models before starting.

**Stop and save** finishes the step in flight, saves a resume state and stops. Pick
the run under **Resume a previous run** to continue it with the same recipe and the
same songs; only the step budget and save interval can change. A resumed run is
exact: it trains the same steps to the same losses as an unbroken one. Resume
requires the run's original prepared corpus. A single run trains on this PC
only. A batch can run on a training worker, see
[Run on a training worker](#run-on-a-training-worker).

### Plan & score

**Plan & score** trains a separate adapter before Music and starts on in a new
form. If songs in the prepared corpus still need an ABC score, for example because
you prepared it with this switch off, Start uses SheetSage2 to write them. With
**Re-rank music tokens** on it then prepares the dataset again, because the scores
change which tokens are picked; with it off it adds them to the existing music
tokens and DiT latents. A song SheetSage2 could not transcribe is not tried again
until you press Prepare. If SheetSage2 itself fails, the next Start tries the
missing scores again. This phase shows its progress on the Train card.
**Stop preparation** keeps the scores already written, and the next Start picks
up with the remaining tracks.

A single run needs at least one usable scored song outside the hold-out. The
card asks you to install SheetSage2 if no song has a score and the model is
missing; with some scores already there, it trains on those. If transcription yields no usable score, the job stops with an error.
A saved preset that turns Plan & score off keeps it off. This phase trains the
written plan and whole ABC scores, with a fixed budget of
about 20 score passes per scored training song. Music then runs with the recipe
shown on the card, including its score steps and ABC dropout. DiT training, when
enabled, starts in the Music phase. The Train card plots plan and score losses
separately and shows the current step, engine stop or restart, and likeness
measurement while this phase runs.

Pick a Music checkpoint in the Flash LM adapter picker to fill the **Plan
adapter** slot with the matching checkpoint. You can change or clear the Plan
adapter there. With **Plan & score** off, training produces the single LM
adapter used by existing runs and presets.

The Plan adapter keeps a copy of the ABC scores it trained on in its folder
(`training-scores.json`). A render that uses it checks the score it writes
against them; see [Plan adapter copy guard](../adapters.md#plan-adapter-copy-guard).

### Target mode

The **Stop rule** on the Train card has two choices. **Fixed budget** trains every
part for the steps you set. **Target**, which HOT-Approved uses, stops the parts that
have a meter when the meter says more training no longer helps. The step budget
stays the ceiling, so a target run never trains longer than a fixed one. The
Train card shows each likeness reading as it arrives and the kept Plan step once
chosen. Plan saves for measurement have their own interval, separate from the
Music checkpoint and preview interval.

| Part | Target mode | Meter |
|---|---|---|
| Plan & score | Stops when its likeness stops improving. | At each save it writes plans and scores for three held-out songs and one Lyric Studio prompt, and rates them against this album and against other albums. The reading is the gain over the base plan, with its standard error. |
| Music | Stops when it no longer follows its written score. | The [score check](#score-check) at each save, on two songs. |
| DiT | Stops with Music when the score test stops it, or before that when its own training loss has levelled off. | The loss, cleaned of which song and flow time each step drew, read over 100-step blocks. |

**Plan & score** keeps the earliest save whose gain is within one standard error
of the best so far and has not grown by more than 0.015 since, once two more
saves agree. If a plan repeats more than 30 notes in a row from a training
score, the run keeps the save before it, or the base plan if none qualified
yet, and Music then trains with no Plan adapter. The Plan phase saves every 50
steps, and the chosen save is the one Music uses.

A reading marked **invalid** means one of the test songs had no usable score, no
key or time signature, or a tempo far from the album's. It does not count towards
the stop, and training goes on.

The **DiT** is read from step 1,000, at each save. It stops at the first save
where the last 500 steps made under 15% of the whole fall in loss. In a
together run the LM goes on; in an independent run the DiT trains no further.
The run's ladder, on Train and on Review, shows each reading and where each part stopped.

**Music** is tested at each save. Two saves in a row that do not follow the score
stop the language model; one bad save can be luck. Every saved step stays, and the
ladder names the last one that follows the score as the place to start listening.
The DiT stops at the same step, unless it had already finished.

- Turn the test off with **Stop Music when it loses the score**. It is on by default
  in target mode, and a fixed budget never uses it.
- **Stop the DiT with Music**, directly under it, is on by default too. Turn it off
  and the DiT trains on by itself to its own stop. Every saved step then gets a new
  preview with the finished DiT, and the earlier previews stay. The option acts only
  on this stop: when Music trains to its budget, the DiT keeps its own rule.
- The trade-off: stopping both saves the time the DiT would have trained alone, but in
  our blind test a DiT stopped at half its plateau scored 0.56 lower on quality than
  one at the plateau, and the language model often stops before the plateau.
- A missing answer never stops a run. If SheetSage2 is not installed, the base
  model loses the same songs or a test fails, Music trains to its budget and the
  ladder says why.
- Each save pauses training for the test. On an RTX 5090 that took two to three
  minutes a save, plus three at the first one to read the base model.
- To go on after such a stop, pick the run under **Resume a previous run**. The line
  below the picker says what the resume will do:

| The run | Stop the DiT with Music | Resuming |
|---|---|---|
| Music and the DiT stopped together | On | Trains both on from that step, without the test. Music goes to its budget and the DiT to its own stop. |
| Music and the DiT stopped together | Off | Finishes the DiT by itself, then renders every saved step again with it. Music stays where it stopped. |
| The DiT has finished | No effect | Trains Music on to its budget, without the test. The finished DiT stays as it is. |

A run from before this option keeps its old behaviour when you resume it: the DiT
finishes by itself.

What the evidence says:

- **Plan & score.** On four albums the likeness curve had its knee at the first
  save measured, so the rule usually keeps an early save. In a blind test on
  three albums, plans from the save the rule chose scored as well as full-budget
  plans (likeness 3.8 against 3.4, quality level) after 20 to 58% of the steps.
  Plans from half that save scored about the same as well, so the rule saves
  steps rather than finding an exact best save.
- **Music.** A meter built on the music tokens could tell albums apart but
  stopped at a save the ear scored 0.33 below the full budget on likeness and 0.5
  on quality, so it was dropped. The score test asks another question: does the
  song still play the tune written for it? Its pass lines were set on songs also
  judged by ear. It says nothing about likeness.
- **DiT.** In a blind test on three albums the DiT adapter raised quality
  (about 2.4 without it, 3.6 with it) and did not change likeness. A DiT stopped
  at its loss plateau scored the same as one trained to 2,000 steps, and a DiT
  stopped at half the plateau scored 0.56 lower. The rule above stops between
  step 1,200 and the budget on 11 finished runs, never earlier than the plateaus
  that test heard.

Target mode pauses at every save while it tests the score, or reads the DiT loss of
a **Train both models together** run, so previews pause training too, even on a
large card. A resumed run keeps its stop rule and the DiT stop it chose; **Stop the DiT
with Music** can change.

## Train multiple

**Train multiple…** on the dataset list trains several albums one after another
with one recipe. Tick the datasets, then set the recipe on the Train page as for
one dataset and press **Start batch**. For each dataset the server:

1. Prepares it, unless its tokens are current. With **Train DiT**
   on, a dataset without DiT latents is prepared again with the default latent
   encoder. Preparation uses model-written plans, as **Perform all stages** does.
2. With **Plan & score** on, writes ABC scores for a dataset that has none. A
   current corpus keeps its tokens and latents. If SheetSage2 is missing or no
   usable score is available, the job logs why and trains without Plan & score.
3. Starts the batch's training recipe and picks a preview track for the dataset.

A dataset that fails, for example because a Training Pack is missing, shows the
reason in the batch panel, and the batch moves on to the next one. While the
batch runs, **Train multiple…** adds more datasets to the end of its queue. The
batch survives a page reload. After a server restart it waits as paused; resume
it from the batch panel, and an interrupted run continues from its last saved
state. A batch that ends with failed datasets stays in the panel: **Resume**
tries those again, and **Dismiss** clears it.

A run keeps an adapter and a resume state at every save. With HOT-Approved,
allow 0.5 GiB per Music save and 0.6 GiB per DiT save, plus 2 GiB for Plan &
score and previews. That's about 9.7 GiB if both models reach all seven saves.
If the adapter drive has too little space, the run cannot start. A batch pauses and keeps
the remaining datasets queued, with the drive and its free space shown under the
dataset. The same happens if the drive fills during a run. Free some space, then
press **Resume**.

### Run on a training worker

With a batch draft open and a training worker set up in Settings, **Run on**
under the recipe sends the batch to that worker instead of this PC. A single
run still trains on this PC only.

- The worker must be on the same version as this PC. Update it from the Workers
  panel first; **Start batch** refuses a worker on another version.
- HOT-Step sends the dataset files the worker lacks. If you already ran
  **Prepare** on this PC and the set is still current, it also sends the
  prepared set when the worker's copy is missing or out of date. The worker
  checks the track list before the larger files travel in batches. A timeout
  leaves the previous set in place. If the worker is still reachable, it
  checks whether it needs to run Prepare.
- For a three-minute song, allow about 0.3 MB extra for music tokens and soft
  targets, or 2.6 MB total with DiT latents. For 20 such songs with latents,
  that's about 52 MB extra, roughly 42 seconds at 10 Mbps before overhead.
- The worker checks the set against its own files and the trigger. It runs
  Prepare if the set is missing, out of date or unsuitable for the recipe.
  The worker needs the selected LM and, if DiT is on, the DiT training weights.
  It only needs the token head, audio tokenizer and any selected latent encoder
  when it has to rebuild the set.
- To add datasets while the batch is being sent or running, use the same
  recipe. For a different recipe, wait for the batch to finish.
- As each rung saves on the worker, its LM and DiT adapters and its preview
  takes are copied back here into `flash-lm-adapters/` and `flash-dit-adapters/`,
  checked by checksum. A rung is copied once its save has finished, and the run
  appears in this dataset's runs once its rungs are here. While the worker trains
  it, the run shows as running. You can leave **Train** open. It checks for new
  worker runs and refreshes until the last files arrive.
- Resume states stay on the worker, since a state only resumes on the GPU that
  wrote it. A mirrored run cannot be resumed here; a stopped one continues on
  the worker through its batch. The worker keeps its copy of each run, about
  0.73 GiB of resume state per save with both HOT-Approved adapters, so clear
  old runs there now and then.
- A mirrored run deleted here stays deleted: no later copy brings it back.

## Checkpoint previews

With previews on, every saved rung plays the same full song. Once Flash has
chosen the Plan adapter and before Music starts, it picks the two songs for the
[score check](#score-check). Each rung plays the first song with the same seed
and written score. Resuming an older run keeps the song its rungs already play.
The optional base preview uses no adapter, so it can have its own score.

Flash tries your preview seed first. If the lyrics have words, it looks for
three consecutive bars with vocal notes starting within 40 seconds. It tries
another seed if the singer comes in late or never starts. It also checks for
copied melodies when the Plan adapter has training scores. If every try fails,
Flash logs a warning and plays the best attempt. Instrumentals need no vocal
notes. These checks also run in Steps mode, with the Music stop turned off or
without SheetSage2. Extra takes start with a random seed and get the same checks.

By default a take uses the first sung track's caption with the newest lyrics Lyric
Studio generated for the dataset's artist, so every rung sings words it never
trained on. With no generation it uses that track's own lyrics. Set **Preview
lyrics** to **Dataset lyrics** to use the track's lyrics anyway, or pick a
**Preview track** to use that track's caption and lyrics. Choose the track, the
lyrics, the adapter strength and the seed under **Checkpoint previews**.

There are two modes, and the Train page says which one a run will use:

- **Beside training**: the card has 20 GB of memory or more, so the render runs
  while training goes on. Both slow down while they overlap.
- **Pausing training**: on a smaller card the trainer saves, stops, the engine
  renders the rung, and training resumes exactly where it left off. A run loses
  nothing, and each pause costs about the length of a render.

Turn **Render beside training when the card has room** off to force pausing.

With **Train DiT** on, each preview pairs the LM and DiT adapters from the same
step. Independent training pauses for every preview. Joint training can render
beside training when that option is on and the selected GPU has room for both
trainers and the render. Otherwise it pauses at each save to render. The ladder
on **Review** plays the paired takes, and **Render more** uses both adapters too.

On **Train** or **Review**, choose **Score** on a preview to hear its saved ABC
score and compare it with the rendered take. Starting either player pauses the
other. Older previews without a saved score show **No score saved**.
Review flags a score with no vocal notes when the lyrics have words. It also
tells you when the mark comes from other songs. Both notes use the saved
scores, so they apply to older runs too.

## Review

The **Review** tab lists every Flash run with a saved rung, for every dataset,
newest first, so the runs of a Train multiple batch are all in one place. Each row
names its dataset, its LM and DiT rungs and its state, and a run copied from a
training worker says which one. Click a row to jump to its checkpoint ladder
below the list. Click the selected row again to return to its previews.

Review reads the previews on this PC, even when **Train on** points to a worker
that doesn't have the dataset. With **This PC** selected, Review also opens the
dataset for **Score check**. If that fails, the ladder shows the error and you
can still listen to the saved previews.

The ladder is YuE2's listening test. Rungs are lettered blindly so step order does
not show; score each one for **likeness** and **corruption**, add notes and an
album verdict, and a scoreboard ranks them by your scores. The training loss is
drawn as a curve, but no rung is picked or badged by it. Each take says whether
**the preview ended on its own** (the model wrote its stop token) or **hit the
length limit** (a run-on, which is worth listening for).

### Score check

A Flash render plays a score the model wrote first. Train the LM too long and the
music stops playing that score: the singer drops the tune, then the instruments
drift. The score check marks each saved step **Follows the score**, **Partly
follows the score** or **Loses the tune**, so you can pick by ear among the ones
that still follow. It says nothing about likeness and never picks a step.

The test uses the same two scores at every step. It reuses a saved preview
when its seed and score match, so it usually only needs to render the second
song. SheetSage2 writes down the notes it hears and the test compares them
with the written score. Hover a mark for the numbers. The base model plays
both songs too. If it loses one, that song does not count. If it loses both,
the check cannot judge the run. With sung lyrics, at least one score needs
vocal notes for the test to run.

On **Train** and **Review**, **Words: 82% (base 96%)** means Whisper heard
82% of the lyric words correctly at this save and 96% with the base LM.
Whisper uses the same recordings as the score check. The count ignores section
tags, text in parentheses and extra words. Only songs with a usable transcript
for both versions count. If more than half the words are missing, the badge
says **couldn't tell** for that song. Listen to the preview to check what
Whisper missed.

The word check adds time at each save but never stops training or changes
the score mark. A short note replaces the percentage for instrumentals,
unsupported languages, a missing Whisper model or CLI, or a failed
transcription. Before starting a run, install a Whisper model from **Models**
and [set up the Whisper CLI](../troubleshooting.md#whisper-lyrics-finds-no-executable).
Training skips the download. Runs whose base score was checked before this
feature keep their score marks without word counts.

The check starts by itself after a run trained with previews on. For an older run,
press **Check which steps follow the score** on its ladder. It takes a few minutes
per step, you can stop it at any time, and finished steps keep their marks. It
needs SheetSage2 from **Models**. The marks stay hidden while **Blind rungs** is on.

**Use this rung** applies the chosen Music adapter, the run's kept Plan & score
adapter and the DiT heard on that rung. If DiT training stopped earlier, the pick
uses its last save at or before the rung. Missing partners clear those slots.
The same selection goes to the generation panel and the Lyric Studio album
preset. **Delete run** clears presets using the run's Music adapter and removes
any separate preset references to its Plan or DiT files.

The cleanup dialog lists the kept adapters. Its rows cover the other Music and
DiT checkpoints and previews, plus the resume files for the chosen checkpoints
and the Plan phase. Base takes stay available. **Render more** adds takes on new
random seeds. **Reviewing complete** works as on the other ladders.

## Limits

- CUDA and Metal engines (Metal: M1 to M4 chips). On a Mac, a run takes about 5.5 s a
  step on an M2 Max, so the 1,000 steps of a 13-song album take about 1.5 hours.
- Single runs train on this PC only. A batch can run on a training worker (see
  [Run on a training worker](#run-on-a-training-worker)).
- One tokenizer: the Flash token head. The tokens are one file per song, so another
  tokenizer can replace it later without changing the trainer.
- An adapter is trained on the Flash LM file in the Training Pack and heard on the
  LM you generate with, usually a Q8_0 file. The previews render on the latter.
