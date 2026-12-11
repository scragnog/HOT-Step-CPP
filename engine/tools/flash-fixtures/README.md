# ACE Music Flash oracle fixtures

Check the worker's GPU processes before capturing. Keep the work directory,
GGUFs, fixtures and logs off git. The oracle tools run as subprocesses and
need no HOT-Step listeners.

## Build and convert

Run from a Visual Studio x64 developer prompt with Ninja, CMake and CUDA on
PATH. Choose a work directory outside the HOT-Step checkout. Use SM 120 for
the RTX 5090 or SM 89 for the RTX 4090.

```powershell
$flash = 'D:/Ace-Step-Latest/hotstep-1500-flash'
$tools = (Resolve-Path engine/tools/flash-fixtures).Path
py -3.12 "$tools/prepare_oracle.py" build $flash --cuda-arch 120 --trace
uv run --no-project --python 3.12 --with huggingface_hub python "$tools/prepare_oracle.py" download $flash

uv venv "$flash/converter" --python 3.12
$converter = "$flash/converter/Scripts/python.exe"
uv pip install --python $converter -r "$flash/build/_deps/llama-src/requirements/requirements-convert_hf_to_gguf.txt" safetensors
& $converter "$tools/prepare_oracle.py" convert $flash

uv sync --project "$flash/source" --python 3.13 --locked --extra pytorch
$python = "$flash/source/.venv/Scripts/python.exe"
```

CMake applies upstream's `llama.patch` to its pinned llama.cpp. The build
requests CUDA and static libraries. Upstream's converters use the published
BF16 checkpoints, their F16 LM intermediate and decoder flag, and the DiT
converter's default precision. The `--trace` option adds a diagnostic command
to the standalone LM. The original sample command runs unchanged.

## Capture

```powershell
& $python "$tools/capture_tokenizer.py" $flash "$flash/fixtures/tokenizer.json"
& $python "$tools/capture_song.py" $flash "$flash/fixtures/song"
& $python "$tools/capture_logits.py" $flash "$flash/fixtures/song/lm.json" "$flash/fixtures/logits"
& $python "$tools/capture_audio.py" $flash "$flash/fixtures/song/audio-request.json" "$flash/fixtures/audio"
```

The song tool writes the sampled plan, score, music IDs, greedy stage prefixes
and music-stage throughput. If an oracle song stops short of 2,000 music tokens
or omits ABC, use a new output directory and another `--seed`.

The logits tool replays every captured position at depth 2 and up to 48
positions per sampling call at depths 1 and 3. Each `.f32` file is a matrix
in row-major little-endian float32. Its depth JSON records the first token ID
and number of columns for each matrix. Match the array index in the depth JSON
to `sampling_calls` in `song/lm.json` for the exact prompt and sampler recipe.
For replay, use the row's uniform draw and check its replay token. For teacher
forcing, advance with the row's forced token. A stop token may be the last
forced token in a call.

The audio tool records the first velocity, two 768-frame windows with the
second redoing all 256 overlapping frames, and the full-context latent and
stereo float32 PCM. The full-context CUDA and PyTorch checks share a frozen
Threefry input. The windows use the CUDA oracle's seeded noise. Read
`audio/manifest.json` for sizes, solver times and PyTorch SNRs.
