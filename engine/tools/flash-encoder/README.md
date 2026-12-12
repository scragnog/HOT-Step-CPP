# Flash audio-to-latent encoder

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
and compares the resulting ratio with 1.10. A `--limit` produces a pilot report.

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
gates again with the same eval inputs and separate output directories.

```powershell
& $py "$scripts/prepare_real.py" select --library-db $libraryDb --exclude "$exp/real.jsonl" --out "$exp/real-train.jsonl"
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
