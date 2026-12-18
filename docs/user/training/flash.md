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
| Dataset | The dataset's tracks, captions and lyrics, as for every backend. |
| Prepare | Turns each track into Flash music tokens. |
| Train | Starts, stops and resumes a run, with live loss and a preview of every saved rung. |
| Review | Lists the dataset's runs and their rungs: listen, score blind, pick one. |

Each dataset card shows two chips: **Tokens** (prepared songs) and **LM adapter**
(whether any run has saved a rung).

## Requirements

- A CUDA or Metal build of the engine. Vulkan and CPU builds show **Train** disabled
  with the reason, because the trainer needs operations those backends do not have
  yet. On a Mac with an M5 or later chip the run stops at the start with the reason:
  its matrix units have not been checked against the reference yet.
- Training runs on this PC. Set **Train on** to this PC.
- The **Flash LM Training Pack** from [Models](../models.md): the token head, the
  MERT audio model it reads and the Flash LM the adapter trains on. The Prepare and
  Train cards name any file that is missing.
- **Also prepare DiT latents** is on by default and requires the **Flash DiT Training Pack**.
  Pick an installed encoder from the registry. The default is the MS2 latent
  encoder by mcnameface, which also needs the Flash decoder installed (both are in
  the pack). If only the older stereo latent encoder V2 is installed, that one is
  the default. This preparation replaces the prior token corpus and records the
  encoder used. Datasets prepared with V2 keep their latents until you prepare
  them again. Preparing latents does not start training.
  **Perform all stages** prepares latents when the default encoder is installed;
  otherwise it prepares music tokens and model-written plans.

On the Train card, **Train DiT alongside LM** is on by default. The trainers
alternate at each save, using the same step budget and save interval; DiT uses
rank 16. Each preview pairs the LM and DiT checkpoints at the same step. DiT
adds roughly four seconds per step, plus model loading and preview time. The
separate LM and DiT charts show loss and other selectable metrics. Gradient and
adapter norms are sampled every ten steps and can be enabled in each chart's legend. A stopped run
can resume from its saved states. DiT adapters are stored under
`flash-dit-adapters/`, separately from the LM run folder.
- Labelled tracks: each song needs its caption and lyrics. A track marked
  excluded is skipped.
- About 8 GB of video memory to train, plus 6 GB if previews render beside
  training (see below). The app stops the engine while a job needs the whole card
  and restarts it afterwards.

## Prepare

The **Lead sheets** stage shows how many usable songs have a score, how many are missing, and whether SheetSage2 is installed (install `yue2-sheetsage2-f16` from Models). Run it on its own or use **Perform all stages** to transcribe missing sheets before preparing tokens. Existing ABC sidecars are kept. A transcription can soft-fail, leaving that song without a score.

Prepare then listens to every labelled track with MERT and turns it into music tokens
with the Flash token head, one token per 40 ms. It also saves the head's eight
best guesses per frame, which soft targets use. A track with an ABC score (the
lead sheet YuE2's Prepare transcribes) takes it along, with its tempo set to the
track's bpm, and training then uses it (see ABC dropout below). The card shows the songs and
tokens prepared, and says when the dataset changed since: prepare again after any
edit to the audio, captions, lyrics, scores or dataset trigger. Preparing again replaces the earlier
tokens.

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

| Preset | Training budget | Heard? |
|---|---|---|
| HOT-Approved | LoRA, 2000 steps, save every 200, rank 64, alpha 64 | Yes |
| Fast | 5 passes | Not heard yet |
| Balanced | 10 passes | Yes: the recipe that beat the base model by ear on two real albums |
| Thorough | 15 passes | Not heard yet |

A music pass is the equivalent of training on every prepared music token once.
Ten passes over a typical 13-song album take about 1,000 music steps. With ABC
scores and the default score interval, Training Studio budgets about 1,250 total
steps for the same music coverage. Derived budgets are capped at 3,000 total
steps. The Steps field shows the estimated music passes. **Save every** defaults
to a quarter of the total steps for the pass-based presets.

### Adapter type

- **LoRA** is the default. Rank sets the capacity of the low-rank pair.
- **LoKr** uses Kronecker factors. **LoKr dim** sets the capacity and **LoKr
  factor** controls how weights are split. Both trainers use the selected dim
  and factor, which default to 32 and 8.
- **DoRA** adds a learned magnitude per output row. It requires alpha above
  zero and took about 80 ms longer per step than LoRA on an RTX 5090.

The estimate is for one saved LM adapter. It updates with the adapter type,
rank, or LoKr dim and factor. When DiT trains alongside, it uses the same
adapter type and its own alpha. LoRA and DoRA use rank 16 for DiT.

Under **Advanced** you can set weight decay, warm-up, window (tokens per step),
training seed, hold-out songs, loop depth and targets. **Changed from defaults**
lists what you moved, each with its own reset. Rank 32 and alpha 32 give an adapter
scale of 1. Targets are **hard** (the token the audio model picked, the recipe
that passed) or **soft** (its top eight guesses, which lost the listening test).
Hold-out is 0 by default: on two real albums the held-out loss ranked rungs the
opposite way to the ear, and each held-out song is one fewer to learn from. You can
save your own presets and share them as files.

Two settings act only on tracks prepared with an ABC score. **ABC dropout** is the chance
a music step trains such a track without its score. The default is 0.5. A track
with no score always trains without one. **Score step every** trains on score
text every fifth step by default. This combination scored highest in a blind
listening test. Set the interval to 0 to turn score steps off. Score steps add
about 2 GB of video memory.

**Stop and save** finishes the step in flight, saves a resume state and stops. Pick
the run under **Resume a previous run** to continue it with the same recipe and the
same songs; only the step budget and save interval can change. A resumed run is
exact: it trains the same steps to the same losses as an unbroken one. A single
run trains on this PC only; a batch can run on a training worker, see
[Run on a training worker](#run-on-a-training-worker).

## Train multiple

**Train multiple…** on the dataset list trains several albums one after another
with one recipe. Tick the datasets, then set the recipe on the Train page as for
one dataset and press **Start batch**. For each dataset the server:

1. Prepares it, unless its tokens are current. With **Train DiT alongside LM**
   on, a dataset without DiT latents is prepared again with the default latent
   encoder. Preparation writes plans for tracks that have none, as **Perform all
   stages** does.
2. Starts a new run with the batch's recipe, LM and DiT together when DiT is on.
   Each run picks its own preview track.

A dataset that fails, for example because a Training Pack is missing, shows the
reason in the batch panel, and the batch moves on to the next one. While the
batch runs, **Train multiple…** adds more datasets to the end of its queue. The
batch survives a page reload. After a server restart it waits as paused; resume
it from the batch panel, and an interrupted run continues from its last saved
state.

### Run on a training worker

With a batch draft open and a training worker set up in Settings, **Run on**
under the recipe sends the batch to that worker instead of this PC. A single
run still trains on this PC only.

- The worker must be on the same version as this PC. Update it from the Workers
  panel first; **Start batch** refuses a worker on another version.
- Each dataset's files go to the worker (only the files it does not already
  have). The app then reads the worker's own Flash status and fails that dataset
  if the worker cannot train Flash, lacks a Training Pack file (the DiT training
  weights too when DiT is on), or lacks the latent encoder its preparation would
  need. A dataset joins a Flash batch already running there only if that batch
  has the same recipe. Otherwise the dataset joins the
  worker's Flash batch: Prepare where needed, then training, with the same
  recipe. The worker uses its own GPU choice.
- As each rung saves on the worker, its LM and DiT adapters and its preview
  takes are copied back here into `flash-lm-adapters/` and `flash-dit-adapters/`,
  checked by checksum. A rung is copied once its save has finished, and the run
  appears in this dataset's runs once its rungs are here. While the worker trains
  it, the run shows as running.
- Resume states stay on the worker, since a state only resumes on the GPU that
  wrote it. A mirrored run cannot be resumed here; a stopped one continues on
  the worker through its batch. The worker keeps its copy of each run, about
  1 GB of state per save at rank 64 with DiT on, so clear old runs there now
  and then.
- A mirrored run deleted here stays deleted: no later copy brings it back.

## Checkpoint previews

With previews on, every saved rung gets one full-song take, made from a dataset
track's caption and lyrics at a fixed seed, plus a take from the base model (no
adapter) before training. The takes use the Flash LM you generate with. Rungs
therefore compare like with like, and every rung can be compared with the base.
Choose the track, the adapter strength and the seed under **Checkpoint previews**.

There are two modes, and the Train page says which one a run will use:

- **Beside training**: the card has 20 GB of memory or more, so the render runs
  while training goes on. Both slow down while they overlap.
- **Pausing training**: on a smaller card the trainer saves, stops, the engine
  renders the rung, and training resumes exactly where it left off. A run loses
  nothing, and each pause costs about the length of a render.

Turn **Render beside training when the card has room** off to force pausing.

With **Train DiT alongside LM** on, previews always pause training, and each
rung's take is rendered with that rung's LM and DiT adapters together. The ladder
on **Review** plays those takes, and **Render more** on such a rung renders with
both adapters too.

## Review

The **Review** tab lists every Flash run with a saved rung, for every dataset,
newest first, so the runs of a Train multiple batch are all in one place. Each row
names its dataset, its LM and DiT rungs and its state, and a run copied from a
training worker says which one. Choose a row to open its dataset and its ladder
below the list. No dataset needs to be open first.

The ladder is YuE2's listening test. Rungs are lettered blindly so step order does
not show; score each one for **likeness** and **corruption**, add notes and an
album verdict, and a scoreboard ranks them by your scores. The training loss is
drawn as a curve, but no rung is picked or badged by it. Each take says whether
**the preview ended on its own** (the model wrote its stop token) or **hit the
length limit** (a run-on, which is worth listening for).

**Use this rung** puts that adapter in the Flash LM adapter picker of the
generation panel, then offers to clean up around it: the other rungs, the other
runs and the resume states. A resume state is about 375 MB at rank 32, so a run
that saves every 250 steps uses about 1.5 GB until you clean up. **Render more**
adds takes on new random seeds; those are not comparable across rungs. **Reviewing
complete** and **Delete run** work as on the other ladders.

## Limits

- CUDA and Metal engines (Metal: M1 to M4 chips). On a Mac, a run takes about 5.5 s a
  step on an M2 Max, so the 1,000 steps of a 13-song album take about 1.5 hours.
- Single runs train on this PC only. A batch can run on a training worker (see
  [Run on a training worker](#run-on-a-training-worker)).
- One tokenizer: the Flash token head. The tokens are one file per song, so another
  tokenizer can replace it later without changing the trainer.
- An adapter is trained on the Flash LM file in the Training Pack and heard on the
  LM you generate with, usually a Q8_0 file. The previews render on the latter.
