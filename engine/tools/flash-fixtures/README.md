# ACE Music Flash oracle fixtures

Run these tools on the RTX 4090 worker after checking its job state and GPU.
Check the current boot time against the Tensor-core unlock log before recording
timings. Keep the work directory, GGUFs, fixtures and logs off git.

## Build and convert

Run from a Visual Studio x64 developer prompt with Ninja, CMake and CUDA on
PATH. Set the work directory to a new directory outside the HOT-Step checkout.

```powershell
$flash = 'D:\Ace-Step-Latest\hotstep-1500-flash'
$tools = (Resolve-Path engine/tools/flash-fixtures).Path
py -3.12 "$tools/prepare_oracle.py" build $flash
uv sync --project "$flash/source" --locked --extra pytorch
$python = "$flash/source/.venv/Scripts/python.exe"
```

Install the conversion dependencies using the same interpreter. Use `uv pip`
because a uv-created environment may omit pip.

```powershell
uv pip install --python $python -r "$flash/build/_deps/llama-src/requirements/requirements-convert_hf_to_gguf.txt" huggingface_hub
& $python "$tools/prepare_oracle.py" download $flash
& $python "$tools/prepare_oracle.py" convert $flash
```

CMake applies upstream's `llama.patch` to its pinned llama.cpp. The build
configuration requests CUDA for SM 89 and static libraries. The converters use
the published BF16 checkpoints, upstream's F16 LM intermediate and decoder
flag, and the DiT converter's default precision.

## Capture

```powershell
& $python "$tools/capture_tokenizer.py" $flash "$flash/fixtures/tokenizer.json"
& $python "$tools/capture_song.py" $flash "$flash/fixtures/song"
& $python "$tools/capture_audio.py" $flash "$flash/fixtures/song/audio-request.json" "$flash/fixtures/audio"
```

The song tool writes the sampled plan, score, music IDs, greedy stage prefixes
and music-stage throughput. It also writes the request for the audio tool.
The audio tool records the first velocity, the 768-frame
window, the next 768-frame window with all 256 overlapping frames redone, the
full-context latent and stereo float32 PCM. The 256-frame redo exercises the
low-level DiT tool directly. The full-context CUDA and PyTorch checks share a
frozen Threefry input. The window tests let the CUDA oracle generate its own
seeded noise. Read `audio/manifest.json` for sizes, solver times and PyTorch
SNRs. Each capture uses a fresh output path.
