# Flash audio-to-latent encoder

## MS2 bake-off helpers

The `ms2-bakeoff-*.py` scripts compare the MS2 and Roman V2 references with
the native Roman encoder and build a blind listening study. Run each with
`--help` for its required paths. The work directory contains `ms2/` and
`roman/` (upstream code and weights), `holdout/audio/` and `holdout/latents/`
(`hold01` through `hold12`), and `real/` (`real01.wav` through `real06.wav`).
Use `flash-corpus` to make a fresh holdout and `flash-prepare` to produce
`native/latents/a01.npy` through `a12.npy` in matching order. The evaluation
scripts write `results/`; the sheet helper writes its blind key in the work
directory, outside the sheet. Generate `index.html` from `study.json` with
the ear-test-scoresheet generator. Keep the work directory and its private
library key out of version control. The native benchmark runs on the GPU worker
and reports total GPU memory including other resident processes.

`ms2-parity.py` gates the native MS2 port against the PyTorch reference on the
CPU in f32, with the reference's CUDA bf16 run beside each number as the
yardstick. Give it the same holdout, plus two `flash-prepare` outputs with
`--latent-encoder flash-latent-encoder-ms2-f16`: one as it runs, one with
`--no-bass-patch`. It checks the trunk cosine, the bass patch delta, and the
latent error, bass error and decoded SNR against the reference's.

## Translator data pilot

`select_translator_data.py --datasets <library> --exclude-albums <holdout.json>
--out <new.jsonl>` selects
60-second center windows with a fixed seed, excluding the two real-audio
evaluation albums and the cache directories. It selects two songs per usable
album before assigning a third up to the target; it refuses to overwrite a
manifest. Source files are only read. The manifest records the source path,
window start and duration so staging can be repeated.

`translator_pilot.py --audio <staged-wavs> --source <flash-source> --decoder
<decoder-assets> --e1 <checkpoint> --roman <encoder-directory> --out
<pilot.json>` compares the E1 and community-encoder starting points using the
existing chunk-grid objective. It records the best mel SNR at every step and
elapsed time for both trajectories per window; it resumes completed windows.
This is the warm-start pilot, not stereo-aware refinement or translator training.
`translator_refinement.refine_stereo` adds a normalized decoded left-minus-right
waveform L1 term to the same objective. It returns the iterate with the lowest
combined objective; its effect on held-out side energy still needs measurement.
`translator_train.py` trains the 42.75M-parameter translator from JSONL pairs
(`id`, `yue`, `flash`), where the arrays are `.npy` files shaped `[frames,64]`
and `[frames,128]`. Train and holdout manifests must be disjoint. It normalizes
both latent spaces using training-only statistics and uses L1 plus L2 loss;
`--real` alternates real and corpus batches, and `--init` starts that run from
the corpus checkpoint. `--resume` requires matching manifests and recipe. The
checkpoint does not hash the referenced arrays, so keep those files unchanged.
`translator_pairs.py --corpus <corpus> --preprocess <yue2_preprocess.json>
--out <pairs>` converts the frame-major YuE2 cache to those paired manifests.
It checks the source IDs and frame counts, requires disabled loudness
normalization, and uses the fixed corpus holdout (`id % 20 == 19`).
`translator_stage.py` stages the selected real windows and checks their source
identity on resume. `translator_refine_run.py` writes stereo-aware targets and
records model and input hashes. Give each shard its own output directory;
`translator_stream.py` can send windows to `translator_stream_worker.py` over
SSH when the worker cannot mount the data drive. The worker keeps window data
in memory; the controller verifies the transfer and writes the results locally.
`translator_real_pairs.py` checks and combines their reports using the same
holdout configuration. `--skip-silent` omits staged PCM windows whose samples
are all zero, and prints their IDs. The E2 path is
`translator_e2_stage.py`, YuE2 preprocess, `translator_eval_pairs.py`, then
`translator_eval.py`. The trainer, refinement runner and E2 path still need a
full GPU run before their scores can be used as a gate.

E0 learns the stored DiT latents from paired 48 kHz stereo audio. It takes
the complex STFT at FFT 4096 and hop 480, reduces time by four and frequency
by 256, then uses a 1-D bottleneck to produce 128 channels at 25 frames/s.
E1 adds a real-audio multi-resolution STFT loss through the frozen [upstream
decoder](https://github.com/ACE-Music/ACE-Music-V1-Flash). The real clips for
E1 training must come from different source recordings than L2 and L3.

Run from the repository root with NumPy, PyTorch with CUDA, safetensors,
FFmpeg and Node. Set these PowerShell paths to your local inputs. Keep
checkpoints, recordings, metrics and the arm key in an ignored experiment
directory.

```powershell
$flash = 'path/to/flash'
$corpus = 'path/to/flash-corpus'
$exp = '_experiments/flash-encoder-d0'
$py = "$flash/source/.venv/Scripts/python.exe"
$scripts = 'engine/tools/flash-encoder'
$source = "$flash/source"
$decoder = "$flash/assets/decoder"
$models = "$flash/gguf"
$bin = 'engine/build/Release'
```

## Train the encoder

The split is the first 200 prompt IDs ranked by SHA-256. It is independent
of render order. Training takes one seeded crop per song per epoch and saves
the split, song list, optimizer and step in the checkpoint. Wait for the
corpus render and any other GPU jobs to finish before starting the full run.

```powershell
& $py "$scripts/train.py" --corpus $corpus --require-songs 5000 --out "$exp/e0.pt"
& $py "$scripts/encode.py" path/to/recording.wav --weights "$exp/e0.pt" --out "$exp/recording.npy"
```

Use `--resume` with the same recipe to continue from the last checkpoint.
For a CPU pilot during corpus rendering, use another output path with
`--device cpu --frames 8 --batch 1 --steps 4`. Omit `--require-songs` for the
pilot. The inference script pads the last latent frame with silence.

## L1 on held-out corpus pairs

```powershell
& $py "$scripts/evaluate.py" prepare --corpus $corpus --weights "$exp/e0.pt" --source $source --decoder $decoder --out "$exp/e0-l1"
& $py "$scripts/evaluate.py" flow --tool "$bin/flash-dit-base-loss.exe" --lm "$models/lm.gguf" --dit "$models/dit.gguf" --out "$exp/e0-l1"
```

Each song contributes one center crop of up to 768 frames. The report
records latent NMSE and mean absolute log-mel distance from the source audio.
The flow gate divides mean encoded-latent loss by mean stored-latent loss
and compares the resulting ratio with 1.00. The first full E0 evaluation
used 1.10. Its mean ratio was 0.864, and the worst song was 0.962, so the
calibrated gate requires the encoder to match the stored-latent mean loss
or improve it. A `--limit` produces a pilot report.

## L2 on real clips

Resolve the current library with `npx tsx scripts/data-paths.ts` from
`server/`. Set `$libraryDb` to that database and `$mert` to the YuE2
tokenizer GGUF. Set `$head` to the Flash token-head checkpoint and
`$shift` to the alignment reported by its training run.

```powershell
& $py "$scripts/prepare_real.py" select --library-db $libraryDb --out "$exp/real.jsonl"
& $py "$scripts/prepare_real.py" stage --manifest "$exp/real.jsonl" --out "$exp/real"
& "$bin/ace-train.exe" yue2-tokenize --manifest "$exp/real/yue2_preprocess.json" --tok $mert --dump-mert
& $py "$scripts/prepare_real.py" tokens --manifest "$exp/real.jsonl" --staged "$exp/real" --head $head --shift $shift
& $py "$scripts/evaluate.py" prepare --real "$exp/real.jsonl" --staged "$exp/real" --weights "$exp/e0.pt" --source $source --decoder $decoder --out "$exp/e0-l2"
& $py "$scripts/evaluate.py" flow --tool "$bin/flash-dit-base-loss.exe" --lm "$models/lm.gguf" --dit "$models/dit.gguf" --out "$exp/e0-l2"
```

Selection uses one labeled source per registered dataset. Each 256-frame clip
is resampled to 48 kHz stereo, with an interior crop. Refine runs 80 Adam
steps from the encoder output and retains the iterate with the best mel SNR.
The frozen decoder uses the same chunk ownership and inverse STFT as
inference. Mel SNR averages four resolutions (FFT 512, 1024, 2048 and 4096)
on the square roots of the mel-band energies. Each clip must be within
1 dB of its refined mel SNR and within 1.10 of its refined flow loss.

Use `refine.py --help` to refine a single existing latent. If E0 misses L2,
select a separate real training manifest and fine-tune E1 once. Run both
gates again with the same eval inputs and separate output directories. For
E1 L2 preparation, add `--refined-from "$exp/e0-l2"` to score against the
fixed E0 refinement and reuse its listening arm.

```powershell
& $py "$scripts/prepare_real.py" select --library-db $libraryDb --exclude "$exp/real.jsonl" --out "$exp/real-train.jsonl" --frames 64 --count 96
& $py "$scripts/train.py" --corpus $corpus --require-songs 5000 --init "$exp/e0.pt" --out "$exp/e1.pt" --epochs 1 --lr 0.0001 --real-train "$exp/real-train.jsonl" --real-eval "$exp/real.jsonl" --source $source --decoder $decoder
```

## L3 blind listening

Use the selected encoder's full L2 directory, shown here for E0.

```powershell
& $py "$scripts/evaluate.py" listen --results "$exp/e0-l2" --out '_experiments/_LISTENING/flash-encoder-d0'
```

The sheet has ten clips, each with original, encoder round trip and refined
round trip in shuffled order. The results directory holds `blind-key.json`
so the sheet can be scored before the arms are revealed.

## D0 results

E0 trained for 12 epochs on 4,800 songs. E1 fine-tuned for one epoch using
the same corpus split and 96 real excerpts from distinct datasets outside
the real-audio eval. Both measured the same 200 L1 songs and 20 L2 clips.
L2 used the flat token head's best checkpoint with shift 0.

| Metric | E0 | E1 |
| --- | ---: | ---: |
| L1 flow loss ratio | 0.864 | 0.831 |
| L1 latent NMSE | 0.0530 | 0.0599 |
| L1 log-mel distance | 0.259 | 0.263 |
| L2 mean flow loss ratio | 0.734 | 0.634 |
| L2 worst clip flow loss ratio | 0.829 | 0.737 |
| L2 mean encoder mel SNR | 8.90 dB | 9.71 dB |
| L2 worst mel SNR gap | 12.94 dB | 14.51 dB |

Both runs met the flow bounds. Both missed the 1 dB reconstruction gate on
all 20 clips against the fixed E0 refinement, which averaged 17.51 dB.
E1 improved mel SNR on 19 clips. Its mean gain of 0.81 dB guided the choice
of E1 for L3. The listening test puts E1 alongside the original and the
same E0-initialized refinement used in L2.


## Album latents for DiT training

`ace-train flash-dit-train` needs latents for real songs. `prepare_album.py` makes them in
five steps; each writes into one folder, and `latents` resumes where it stopped.

```powershell
$album = 'path/to/album-folder'
& $py "$scripts/prepare_album.py" select --dataset path/to/dataset.json --out "$album/album.jsonl"
& $py "$scripts/prepare_album.py" stage --manifest "$album/album.jsonl" --out $album
& "$bin/ace-train.exe" yue2-tokenize --manifest "$album/yue2_preprocess.json" --tok $mert --dump-mert
& $py "$scripts/prepare_album.py" tokens --manifest "$album/album.jsonl" --dir $album --head $head
tools\detach.ps1 engine\tools\flash-encoder\album-latents.cmd   # refinement, below
& $py "$scripts/prepare_album.py" manifest --manifest "$album/album.jsonl" --dir $album
```

Tokens come from the token head, one per latent frame. `tokens` also writes the head's top `--topk` ids and probabilities per frame (`topk/<id>.ids.npy`, `.probs.npy`, default 8, `0` skips) for `flash-lm-train --soft`; column 0 is always the hard token. Latents are the encoder's output as
a warm start, then refined song by song through the frozen decoder, never used as training
targets: an ear test on 10 clips scored the encoder round trip well below the original and
the refined round trip, which matched it. Refinement optimises the whole song at once on
the decoder's own 128-frame chunk grid, with the same objective as `refine.py`. A chunk's audio
depends only on its own latent frames, so each chunk is decoded and backpropagated on its own
into one shared gradient: memory stays flat for any song length and there are no window seams.
The decoder runs in bf16 without checkpointing, with a hand-written Snake backward, and skips
the full-resolution work outside each chunk's owned frames. Adam uses betas (0.8, 0.99) at
learning rate 0.02 for 38 steps (`--core` and `--context` are accepted and ignored).
`album-latents.cmd` logs to `latents.log`; `refine.json` records each song's refine time,
peak VRAM and whole-song mel SNR before and after.
The refine time is the cost per song of a later Prepare step. On an RTX 5090, a 4.4-minute
song takes 4.5 minutes at 6 GB peak and reaches 16.05 dB, against 32.6 minutes, about 21 GB
and 16.49 dB for the earlier 60-step window refinement. It grows with song length at about
0.001 s per frame per step.
