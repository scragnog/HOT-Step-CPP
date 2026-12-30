# Engine guide

`engine/` is the C++17/GGML inference and training engine behind HOT-Step. It
started as a fork of [acestep.cpp](https://github.com/ServeurpersoCom/acestep.cpp)
(ACE-Step 1.5 on GGML) and now also carries MiniMax-Music3
(MM3), YuE2, Stable Audio 3 (SA3) and HeartMuLa, plus a training toolchain, a Lua sampler-plugin
host and optional TensorRT paths.

This page is the map. For the request JSON and every CLI flag, see
[engine/docs/ARCHITECTURE.md](../../engine/docs/ARCHITECTURE.md). For how the three
tiers fit together, see [architecture.md](architecture.md). For build scripts and
toolchains, see [building.md](building.md).

## ACE Music Flash

The three `engine/tools/convert-flash-*.py` scripts preserve the upstream
converters at ACE Music v1 Flash commit `dd00bae43af42eac3c458f260ebafca70b1c1e94`
(Apache-2.0). First convert the LM checkpoint with the pinned upstream
llama.cpp `convert_hf_to_gguf.py`, then run the Flash LM converter on that
GGUF and the checkpoint's LM directory. The upstream LM script imports
`convert_dit`; because the local copy has a different filename, load it
under that name before running the unmodified script:

```powershell
python -c "import importlib.util,runpy,sys; p='engine/tools/'; s=importlib.util.spec_from_file_location('convert_dit',p+'convert-flash-dit.py'); m=importlib.util.module_from_spec(s); sys.modules[s.name]=m; s.loader.exec_module(m); sys.argv=['convert-flash-lm.py']+sys.argv[1:]; runpy.run_path(p+'convert-flash-lm.py',run_name='__main__')" --gguf LM-24.gguf --lm LM_DIR --out LM.gguf
python engine/tools/convert-flash-dit.py --dit DIT_DIR --out DIT.gguf
python engine/tools/convert-flash-dit.py --dit DIT_DIR --null-embeds --out flash-dit-null-embeds.gguf
python engine/tools/convert-flash-decoder.py --decoder DECODER_DIR --f16 --out DECODER.gguf
```

These tools need the upstream converter's Python dependencies. The LM GGUF
provides the BPE vocabulary, merges and control-token types. The engine
classifies Flash files separately from ACE-Step files. Put the looped
LM, refiner DiT and audio decoder GGUFs in the models directory or its
`flash/` subdirectory, then restart the engine. The 24-layer LM intermediate
cannot render a song.

`GET /flash/props` lists the three model buckets and reports `synth_ready`
when all three are present. `POST /flash/synth` accepts a caption, lyrics,
an optional LM adapter path `lora` and `lora_scale` (0 to 2, default 1),
optional duration in seconds, depth 1 to 3 (default 2), a seed and optional
`lm`, `dit` and `decoder` file names from `/flash/props`. The engine lists each
bucket largest file first and renders with the first when no name is given,
except that a Q8_0 LM (by its `general.file_type`, not its file name) moves to the
front of the LM list when one is installed
(faster and smaller than full precision, measured below). The server keeps the
Model picker's choice in the `flash_models` setting. The finished job's `flash_plan` adds `music_end`:
the stop token the LM wrote, or `length` or `context` when a limit ended the music, and
`music_codes`, the music tokens that rendered it. The server saves those beside the song as
`<name>.flash-codes.json`; a YuE2 job with `yue2FlashCodes` (the song id) sends them as
`codec_ids` with `cot` off, so YuE2 renders the same music without composing. A Flash job
with `flashRenderer: 'yue2'` sends `compose_only: true` (Flash stops after the music tokens) and
then renders the tokens the same way in one job (`server/src/services/backends/flash/yue2Render.ts`).

The reverse is a YuE2 job with `yue2Renderer: 'flash'`
(`server/src/services/backends/yue2/flashRender.ts`). YuE2 runs with `semantic_only: true`, then
each song's codes go to `/flash/synth` as `music_codes`, which skips the LM. The request also
carries what the DiT reads from a plan: the caption, the lyrics, and the BPM, key and metre of the
score. `yue2Flash` holds the solver, steps and guidance (`flashSampler`, `flashSteps`,
`flashGuidance`); the file picks are read from `flash_models` at submit. Both fields belong to the
job. Never put them in `backendParams`, which every studio sends. The server lowers
`semantic_max_tokens` to 15000 (600 s), the most `music_codes` takes; the engine refuses more.
Measured on four songs of 148 to 188 s: chroma similarity to YuE2's own render of the same codes
was 0.97 to 0.98 (0.99 for a second YuE2 render, 0.45 for a different song), and word starts were
41 ms late at the median. A native Flash song shows the same one-frame offset against YuE2's
render of its codes, so it comes from the two decoders.

Optional fields set what upstream's API exposes, with upstream's ranges. Missing
fields use these defaults:

| Field | Default | Accepted |
|---|---|---|
| `sampling.plan`, `sampling.abc`, `sampling.music` | plan 1.0 / 30 / 0.9 / 1.0 / 0, abc 0.7 / 30 / 0.9 / 1.005 / 100, music 1.0 / 100 / 0.95 / 1.2 / 50 | per stage, any of `temperature` 0.05-2, `top_k` 1-1000, `top_p` 0.01-1, `penalty` 1-2, `window` 0-100 (window 0 turns the penalty off) |
| `abc` | `true` | `false` skips the score and tells the LM `use_abc: false` throughout, as upstream does |
| `sampler` | `midpoint` | `ab3`, `midpoint`, `euler` |
| `steps` | 15 for AB3, 16 otherwise | 1-100 solver intervals. DiT passes: AB3 steps + 1, midpoint 2 x steps, Euler steps |
| `redo` | 16 | 12, 16 or 32 overlap frames denoised again per streaming window |

BPM, key, metre and language overrides use the planner's given-field corrections.
After the plan closes, a replacement caption updates the plan text and the DiT condition.
When `plan_caption_prompt` is enabled, the replacement also goes into the score and music
chat prompts. The original caption still starts the planning stage.

Flash supports Lua step and full-loop solvers and scheduler plugins in both
render modes. A selected Lua solver replaces `sampler`. A scheduler can also
supply the time grid for a native solver. Each streaming window starts a
fresh solve, so step history resets at its first step.

`cfg_scale` on `/flash/synth` (default 1, the Guidance slider) pushes the DiT towards the caption
and lyrics, as upstream's MLX backend does. At 1 nothing extra loads or runs. Above 1 each DiT
evaluation runs a second time with the caption and lyric rows replaced by the DiT's learned null
embeddings, and APG combines the two (`dit_guided` in `dit-generate.h`, `guidance/apg-core.h`) with
the settings in the DiT's config: momentum -0.75, eta 0, norm threshold 2.5, every step guided.
Norms run over time, per channel, on the song's own frames. The music tokens are the same in both
passes, so the tune does not change, and both passes share one graph. Momentum starts at zero in
each streaming window. An evaluation updates it only when its time is on the step grid, and a grid
time evaluated twice counts once. For the native solvers that is upstream's rule, which leaves
midpoints out. For Lua solvers, which don't say what an evaluation is for, it is our choice: a Lua
solver that leaves the grid keeps the momentum from the last grid time.

The DiT GGUFs don't hold the null embeddings. They come in `flash-dit-null-embeds.gguf` (8 KB, the
same file for every DiT quant), which belongs beside the other Flash files. Without it a request
with `cfg_scale` above 1 is refused with the name of the missing file.

Guidance does not repair words. Eight full songs (two prompts, with and without a trained LM
adapter, two seeds), each rendered at 1, 2 and 3 from the same music tokens and transcribed with
Whisper, kept the same share of correctly heard words to within about 4 points either way. At 2 and
3 the DiT took about 1.7 times as long, and a 120 s streamed song still arrived about twice as fast
as it plays on an RTX 5090.

The music stage runs under a guard, `guarded_music` in `flash-contract.h`. It
holds the newest 250 tokens (10 seconds) back from the DiT and the song, so
nothing it drops is ever heard, streamed or not. A run of one token at the end
counts as one of the 250 until a different token follows. A streamed render starts
sounding later by the time the LM takes to write those 250 tokens. A song that
never trips the guard keeps the tokens it had without it. Two things trip it,
and the stage then goes on with the next seed:

- **A stuck token**, ported from upstream's `5498bfe`: a run of 16 (music
  penalty above 1 with a window), or 10 seconds of one token without a penalty.
  Only the run is dropped.
- **A phrase loop**: more than 150 of the last 250 pairs of neighbouring tokens
  came earlier in the song. A pair of the same token twice doesn't count. All
  250 held tokens are dropped, and the rest of the song samples with a penalty
  window of 250, or the request's if that is larger. A window of 0 stays 0.

`loop_guard: false` on `/flash/synth`, the "Loop Guard" toggle in the UI, turns the
phrase rule off for music that repeats on purpose. Only the run of one token at the
end is then held back, so a streamed render starts sooner, and stuck tokens are
handled as above. Training previews don't send the field, so they keep the rule.

A song gets three recoveries, counted over both kinds. After that a stuck token
fails the render, while a phrase loop only adds a last warning and the song
goes on as sampled. Each warning logs `[Flash] WARNING` with the number of music
tokens the song keeps, and adds a line to the job's `warnings` in `/job` status
as it fires, kept after a failure or cancel. A finished job also lists them in
`flash_plan.warnings`. The server writes them to the generation log, whether
the render succeeds or fails, and a saved song keeps them in its `flashPlan`.
A recovery reads the prompt, the score and the kept music again: the
`[Flash] Music prefill` line gives the seconds, once for the first pass and once
per recovery.

### Flash lyric timing

With `get_lrc: true`, the engine times the lyric lines from one attention head of the
LM: head 4 of cache slot 35, in the coda, so every `depth` runs it. Its keys are in the
KV cache anyway. `flash_lm_track` keeps its queries too, 1 kB a token and at most 25 MB,
and once the music is written `flash_lm_tracked_attention` turns the two into attention
over the lyric tokens. `align_lrc` in `engine/src/flash/flash-align.h` then does three
things:

1. Finds the cheapest path through the lyric, one token at a time. It may end on any
   token, so lines the song never reaches are left out instead of piling up at the end.
2. Moves each sung line to the first frame where the head's five-frame average on the
   lyric reaches 0.4. The head goes to a line during the pause before it. If that turns
   out to be a glance (under two seconds, then two or more of silence, with the path
   still on the line's first token), the line starts at the next rise instead. A line
   that never reaches 0.4 was not sung and is left out.
3. Adds 0.54 s, the usual gap between the head reaching a line and its first sound.

The `[Flash] Lyric timing` line gives the line count and the seconds, 0.02 at 229 s of
music. An alignment that fails logs `[Flash] No lyric timing` and the render goes on.

| Median line-start error, Q8_0 LM | Typical song | Worst song | Lines over 1 s |
|---|---|---|---|
| 7 songs used to choose the constants | 0.08 s | 0.16 s | 1 of 106 |
| 7 more songs | 0.07 s | 0.13 s | 2 of 160 |
| 10 songs rendered afterwards, depths 1 to 3, streamed and not | 0.07 s | 0.09 s | 0 of 144 |

The reference was the vocal stem's CTC onset where Whisper large-v3-turbo agreed with
it. That judges about half of the lines; song medians need at least eight of them, which
six of the last ten songs had. The head was picked from all 64 with the first 14 songs
in view. The glance rule came later, partly from one line in the last group that had
been 24 s off. In that group, a section marker sat a median of 0.1 s and at most 1.2 s
from its first sung line.

The DiT was measured first and does not work: in all 48 of its full-attention heads the
median line was 12 to 27 seconds off. The score is no help either. Its `% section` bars
at the written tempo sat a median of 3.3 s from the head's section times, and its
section names often differ from the lyric's tags.

Input hygiene is ported from the same upstream commit. Lyric lines split as Python's `splitlines` does (bare CR,
U+2028 and U+0085 included), and Unicode whitespace, byte-order, zero-width and
BiDi marks at a line's ends no longer stop an empty-looking lyric from counting
as instrumental, for the LM prompt and the DiT language alike. A leading
byte-order mark and Unicode whitespace are removed from the caption, and a
leading byte-order mark from the lyrics.

The shared `/job` endpoints report progress, return a 48 kHz stereo WAV and
handle cancellation. The completed status contains the plan (with the LM, DiT
and decoder file names that rendered it under `models`) and the ABC score
when the planner produced playable bars. In the classic UI, select ACE Music
Flash and open the finished song's details to see its plan and score.
The whole-song path renders the DiT after the LM finishes.

`score_guidance` on `/flash/synth` (engine API only, default 1) pushes the music towards its
score, for an LM adapter that plays from memory instead. Above 1, `compose()` loads the LM and
its adapter a second time, and the copy reads the prompt without the score. `sample()` then
picks each music token from `u + w * (c - u)`, `c` being the logits with the score and `u`
those without; a guard recovery reads the prompt again in both. On an RTX 5090 with the BF16
LM and no adapter, a 172 s song at 2 took 32 s in the music stage instead of 16 s, and peak
GPU memory rose by 3.4 GB.

### Flash sources and probes

Everything lives in `engine/src/flash/`. The model code is ported from upstream
at `dd00bae` (Apache-2.0); each header names its reference file.

| Header | Role |
|---|---|
| `gguf.h` | Tells a Flash GGUF from other Qwen3.5 files by its 32,768 music tokens, even in the unlooped `lm-24` intermediate. The model registry files these as `Flash ...` and keeps them out of the ACE-Step lists |
| `tokenizer.h` | Qwen BPE from the vocabulary, merges and token types stored in the LM GGUF. The same ids feed the DiT's text tower |
| `lm.h` | The looped Qwen3.5 LM. A prelude of `loop_start` layers, a core of `loop_length` layers visited 1 to `FLASH_LM_MAX_VISITS` (8) times, then a coda; three of every four layers are gated delta nets. The GGUF stores `loop.depth` (3) visits; more reuse the same weights, past what the model was trained on. Each executed layer keeps its own cache slot (KV, or conv and delta state), so later visits of the core do not share state; visits past `loop.depth` take slots after the coda, allocated by `flash_lm_set_visits` for that depth only. One sequence per `FlashLM`; `flash_lm_share` opens another on the same weights and adapter, with its own caches and CUDA stream, for a second thread (0.5 GB of cache each at the full context). The head scores only the rows of the current stage's token range. `flash_lm_load_lora` adds an adapter from `ace-train flash-lm-train` (LoRA, DoRA or LoKr) beside the weights rather than merging it, because bf16 weights would round away most of a LoRA delta; with no adapter the graph is unchanged. A second call replaces the loaded adapter (`flash_lm_unload_lora` runs first), and a failed load leaves none loaded |
| `sampler.h` | `distribution()` and `pick()` from upstream's `acemusic-lm.cpp`, reading a logits window that starts at the stage's first token. The uniform draw comes from `mt19937_64` bits, so one seed gives one song on every standard library |
| `flash-contract.h` | The stage protocol: plan, optional ABC score, then music tokens, with the conditioning text and the token ranges of each stage |
| `dit.h`, `dit-generate.h` | The 2B DiT (a Qwen3.5-style tower plus a text tower) and its flow solver: 16 midpoint steps by default, 32 evaluations per window. AB3 and Euler are also available. `dit_guided` adds guidance above `cfg_scale` 1. `dit_load_lora` runs a backbone adapter from `ace-train flash-dit-train` beside the weights (a merge would round away most of the delta in F16 or quantized weights). `dit_frame_condition` and `dit_encode_condition` build the source, mask, time marks and text encodings that inference, the trainer and `flash-dit-base-loss` all use |
| `audio-decoder.h`, `istft.h` | The convolutional decoder, which predicts a spectrum, and the inverse STFT (FFT 4096, hop 480) to 48 kHz stereo. 1920 samples per latent frame |
| `flash-pipeline.h` | Plan, score, music, DiT, decode as one job with progress and cancel checks between steps. `Request::lora` (and `lora_scale`) loads an LM adapter for the job, `dit_lora` (and `dit_lora_scale`) a DiT adapter |
| `flash-stream.h` | The streaming render, below |
| `flash-server.h` | `/flash/props`, `/flash/synth` and `/flash/stream` |
| `flash-adapter-sites.h` | One adapted matrix, LoRA, DoRA or LoKr, for inference and both trainers: the file keys, the loader's site reader, the in-graph apply (LoRA node for node as before), DoRA's load-time norm pass and its expanded per-step refresh, and the order every trainer walks a site's factors in |
| `flash-lm-train-graph.h` | LoRA training graph for one LM layer, the loop boundary and the head, built only from ops with a backward pass: the causal conv as shifted views, exact attention with the KV heads expanded, `GATED_DELTA_NET_BACK` for the delta rule |
| `flash-lm-train-stack.h` | The stack walker: per-layer recompute, LoRA gradients summed over both core visits, the prelude's gradient through the loop write only, a detached prefix that leaves conv and delta state and K/V for the window, and a `supports_op` probe that fails before a step if any node cannot run on the backend |
| `flash-dit-train-graph.h` | DiT LoRA training: the 24 backbone layers from ops with a backward pass (the conv's padding and the refiner's concat become ACC, exact unmasked attention, reversed delta layers as GET_ROWS around the causal scan), the refiner read with its gradient into the query, the flow loss, the per-layer walker and its `supports_op` probe. Text towers and the backbone input stay frozen. Matmuls run strict F32: F16 compute underflows the flow loss's gradients |
| `flash-token-head.h` | The Flash token head: MERT features to music tokens. `yue2-tok-head.h`'s graph and loader with the exact GELU, a learned softmax mix over several MERT blocks (done on the host) and `train_head.py`'s windows (stride 384, each window's middle kept, no padding). Weights from `tools/flash-head/convert_head.py` |
| `flash-prepare-run.h` | `ace-train flash-prepare`, below |
| `flash-rerank-run.h` | `ace-train flash-rerank`, below |
| `train/flash-dit-train-run.h` | `ace-train flash-dit-train`: one song window, flow time and noise per accumulated step, AdamW, adapters saved every `--save-every` steps ([Flash DiT LoRA training](#flash-dit-lora-training)) |

Streaming (`stream: true` on `/flash/synth`, the "Play While Rendering" toggle in
the UI, on by default) runs DiT windows while the LM is still writing music
tokens, so all three models stay loaded at once. Windows are 768 latent frames
(30.72 s): the last 256 frames of the previous window plus 512 new ones. Of the
256 overlap frames, the last 16 (`redo`) are denoised again and the rest are held.
Audio up to 256 frames before a window's end is final and is published at once;
the unstable tail waits for the next window and is crossfaded into it.
`GET /flash/stream?id=` serves the live audio as concatenated WAVs through MM3's
stream queue. With streaming off, the DiT renders the whole song after the LM
finishes; the two modes give slightly different audio for the same seed.

Probes, each of which exits 1 when a gate misses or a graph node runs on the CPU:

- `flash-lm-probe <lm.gguf> <fixtures dir> [--ctx N] [--skip-logits]`: sampler
  replay, teacher-forced logits at depths 2, 1 and 3, greedy stage prefixes,
  music-stage speed and op placement (at depth 2 and at the depth cap), against the oracle fixtures in
  `engine/tools/flash-fixtures`.
- `flash-audio-probe --fixtures DIR --dit dit.gguf --decoder decoder.gguf [--out DIR] [--expected DIR] [--stage all|dit|decoder|stream]`:
  the first velocity, both windows, the full-context latent and the decoder,
  each scored as SNR against the oracle. `--stage stream` renders
  `full_music_tokens.npy` one token at a time as the streaming pipeline does;
  with `--expected` every window must reach 40 dB against the oracle's.
  `GGML_BACKEND` picks the device (`CUDA0`, `MTL0`).
- `flash-lm-train-gate <lm.gguf> <fixtures dir> --gate 2|3|4 [--backend NAME] [--native] [--fixture-prefix] [--adapter-type lora|dora|lokr] [--lokr-dim 8]`:
  LoRA gradient parity against the PyTorch oracle in `engine/tools/flash-train-oracle`.
  Gate 2 is one delta layer with its MLP on the CPU; gate 3 is the whole model at
  depth 2 after a detached prefix, on `CUDA0`. Weights load as F32 unless `--native`.
  Gate 4 loads the fixture adapter into the inference LM (`lm.h`) and checks its
  next-token logits against the training graph's: cosine at least 0.999 and a gap
  at most a tenth of the adapter's own effect, so a misplaced pair fails.
- `flash-dit-train-gate <dit.gguf> <dit-oracle dir> --gate 2|3|4 [--backend NAME] [--native] [--tf32] [--adapter-type lora|dora|lokr] [--lokr-dim 8]`:
  DiT LoRA gradient parity against the same oracle. Gate 2 is backbone layers 16,
  17, 21 and 23 (forward delta, reversed delta, both refiner kinds) alone on the
  CPU; gate 3 is the whole backbone on one corpus window, on `CUDA0`. `--tf32`
  drops strict F32 matmuls, for comparison. Gate 4 loads the fixture adapter into the
  inference DiT (`dit.h`) after the trainer has written and re-read it, and checks the
  velocity against the training graph's: a gap of at most a tenth of the adapter's own
  effect, so a rendered adapter does what the trainer trained.
- Both gates take `--adapter-type dora|lokr` (the oracle is LoRA only). DoRA reads the
  fixture's A and B with its magnitude at the norm, which makes it exactly the LoRA, and
  compares against the oracle as LoRA does; LoKr draws its factors at random, and gate 3
  checks a finite loss and live gradients. For both, gate 2 adds a central-difference check
  per factor kind (relative error at most 1e-2) and gate 4 runs with the magnitude moved
  off the norm or the drawn factors. `--lokr-dim 128` covers the sites where w2 stays whole.

### Flash album preparation

`ace-train flash-prepare` turns a labelled album folder (a Training Studio dataset: `dataset.json`
and its audio) into songs `flash-lm-train` reads, with the token head instead of exact tokens:

```
ace-train flash-prepare --dataset <dataset.json or its folder> --out DIR
    --mert <yue2-tok-*.gguf> --head <flash-token-head-*.gguf> [--ffmpeg <path>]
    [--latent-encoder <registry-id> --model-registry <registry.json> --models <models-dir>
     [--decoder <flash-decoder.gguf>] [--no-bass-patch]]
    [--plan-lm <flash-lm.gguf> [--plan-depth 2]]
```

Samples are taken in order, skipping excluded ones and ones with no caption; ids are `a01`, `a02`,
and so on. Each song is decoded to 48 kHz stereo (WAV and MP3 natively, the rest through ffmpeg),
cut to whole 1920-sample frames and rounded to 16 bits, then mixed to mono at 24 kHz for MERT, whose
blocks the head reads are tapped as `yue2-tokenize --dump-mert-blocks` taps them. The head writes one
token per latent frame to `tokens/<id>.npy`, and its 8 best tokens per frame with their
probabilities to `topk/<id>.ids.npy` and `topk/<id>.probs.npy` for `flash-lm-train --soft` (column 0
is the hard token). `manifest.jsonl` names both and carries the caption, lyrics and plan fields the
trainer rebuilds the prompt from, and the row's `abc` score when the dataset gives one. A missing or undecodable file stops the run, since a
skipped song would move the held-out split. A relative `audio_path` is resolved against the
dataset's folder, `--out` must not exist yet, and ffmpeg is started without a shell. There is no cache: an album of 40 minutes takes under a
minute on an RTX 4090.

`--plan-lm` has the base Flash LM write each song's plan, so the adapter trains under the kind of
plan it meets at generation (the model's own paragraph caption, yaml-style wrapping) instead of the
dataset caption on one line. It runs the planner generation uses (`SongPipeline::write_plan` in
`flash-pipeline.h`) under the chat prompt the trainer rebuilds (`use_abc: false`), with plan
sampling at generation's defaults, no adapter and the song's manifest seed. The dataset's bpm,
duration, key and time signature are given as upstream's `given_plan_prefix` gives them: bpm is
written before the model starts, and each other given field it leaves out or writes otherwise is cut
there and written as given, in field order. A blank one is not given. Caption and language are the
model's. The manifest keeps the plan verbatim as `plan_text`, which `flash-lm-train` puts in front
of the music, and its parsed fields as `plan_*` (the DiT trainer reads `plan_caption`). All plans
are written and the LM freed before MERT and the head load; a song with no complete plan in five
attempts stops the run. Off by default until a listening test settles it.

For DiT training, pass all three encoder flags. The registry selects the installed encoder by ID,
and the GGUF's architecture picks the port. Either one writes contiguous float32 `[frames, 128]`
rows of the same stereo PCM16 audio to `latents/<id>.npy`. The manifest records the encoder ID and
the relative latent path for `flash-dit-train`. Each latent row aligns with one music token at 25 Hz.

- `flash-latent-encoder-ms2-f16`, the default, is the port of the
  [MS2 latent encoder](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder) by
  mcnameface (`flash/flash-ms2-encoder.h`). It needs `--decoder`, the Flash decoder GGUF, and
  refuses to run without it before `--out` is claimed. It encodes windows of 96 frames with 16 frames
  of context on each side, hard cut, as the reference's `encode()` does. A trunk (STFT planes of mid,
  side and their cross-spectrum, four strided conv blocks, twelve gated time blocks with dilated
  depthwise convolutions) gives the latent. A bass patch then renders the trunk's latent through the
  decoder's low corner below 375 Hz, compares that with the input's low mid spectrum and adds a
  correction inside a 16-direction subspace. The decoder is borrowed, not copied: the encoder's graph
  reads the loaded decoder's weight tensors, and only the bottleneck, the pre-split block and the
  lowest 8 to 24 input bins of each stream block run. STFT features, the render's iSTFT and re-STFT
  and the subspace projection run on the CPU in f32. `--no-bass-patch` writes the trunk alone, for
  parity checks. Convert with `engine/tools/convert-flash-ms2.py` (F16 kernels and linear weights,
  F32 norms, `mean`, `std` and `subspace`, 82 MB).
- `flash-latent-encoder-roman-v2-f16` is the AceSpecEncoder V2 port (`flash/flash-spec-encoder.h`).
  It runs one forward pass per overlapping 128-frame window and cross-fades the 32-frame overlaps.

Against the PyTorch MS2 on the CPU in f32, on 12 Flash holdouts of 32 s each with true latents,
the MS2 port's trunk cosine is at least .9999999 per clip (the reference's own CUDA bf16 run:
.99998), its bass patch delta matches to at least 46 dB (bf16: 23 dB), and its latent error
(.0306), bass error (0 semitones) and decoded SNR (13.25 dB mean) equal the reference's.
Preparing the 12 songs with MS2 peaks about 0.7 GB above tokens only and 0.8 GB below Roman V2 on
an RTX 5090, and its encode costs about 1.3 s per 32 s song, against 0.4 s for Roman V2: most of
it is the CPU feature work. `engine/tools/flash-encoder/ms2-parity.py` runs the comparison.

`ace-train flash-rerank --lm <flash-lm.gguf> --corpus DIR [--strength 3]` then has the base Flash LM
choose between the head's 8 tokens per frame. It reads the song's music prefix (caption, lyrics, plan
and score, as the trainer rebuilds it) and then its own earlier picks. Each frame takes the candidate
with the highest `log p_head + strength * logit_LM`, which is fed back, so the LM never sees a token
that was not picked. That makes it one decode per frame: 176 tokens/s on an RTX 4090, 248 on an RTX
5090. At strength 3 about 73% of the tokens change. It writes `rerank/<id>.npy` and
`rerank/<id>.{ids,probs}.npy` (the same 8 candidates by joint probability, the pick in column 0),
then replaces `manifest.jsonl` once, with the three paths repointed and the strength in each row's
`rerank`. A run stopped early leaves the corpus as it was, the head's own files stay, and a corpus
that already has `rerank` is refused. It is a command of its own for two reasons: the scores can land
in the manifest after `flash-prepare` ends, and `flash-prepare` turns TF32 off for MERT while the LM
runs here as it does at generation. The picks depend on the GPU: an RTX 4090 and an RTX 5090 agreed
on 90% of one song's tokens, because one near tie changes everything the LM reads after it.

The native token path replaces `engine/tools/flash-encoder/prepare_album.py` for the LM. On two albums its manifests
match the script's field for field and 97.7% of its tokens equal the script's. The rest are near
ties between bf16 and FP32: the script runs the head in bf16 autocast, and the same PyTorch head run
in FP32 on the same features also agrees with it on 97.7%, while this port agrees with that FP32 run
on 99.95%; nearly every token that differs had its two best logits within 0.1 of each other. On the
corpus hold-out, from audio, its top-1 is the script's 19.7%.

### Flash LM LoRA training

`ace-train flash-lm-train` trains a LoRA on the Flash LM from songs that
`flash-corpus` rendered, whose music tokens are exact:

```
ace-train flash-lm-train --lm lm.gguf --corpus DIR --out DIR [--match <caption text>]
    [--holdout 3] [--rank 16] [--alpha 16] [--lr 1e-4] [--steps 2000] [--save-every 250]
    [--window 512] [--chunk 1024] [--depth 2] [--soft] [--abc-dropout 0.5]
    [--score-every 5] [--score-window 256] [--score-only] [--plan-every N]
    [--history-dropout 0] [--device CUDA0] [--pause-at N] [--resume DIR/state-stepNNNNNN.bin]
    [--dit dit.gguf --dit-out DIR [--dit-resume DIR/state-stepNNNNNN.bin] [--dit-steps N] [--dit-alpha 16]]
```

Each step trains one window of `--window` music tokens at a random offset in one
song. Everything before the window (prompt, plan, score and earlier music) runs
forward only, in chunks of `--chunk` tokens, as its detached prefix. The loss is
the mean cross-entropy over the rows the music stage samples from: the 32,768
music rows and both stop tokens. A song whose music ended on a stop token gets
that token as its last target, so an adapter learns when songs end, not only what
they play. `flash-corpus` records how each song's music ended in `music_end` (the
stop token, `length` or `context`). Older rows lack it: a song shorter than its
requested length counts as ended on `<|im_end|>` (the base model gives it about
-0.3 log-probability there, `<|endoftext|>` about -25), unless it came within 512
tokens of where the LM's context would run out, in which case it gets no stop
label. AdamW with a linear warm-up. The trainer rebuilds each song's
music prefix from `manifest.jsonl`. The corpus keeps the plan's fields but not its
text, so the plan is written back in the model's field order; a long caption may
wrap differently from what the model wrote. `--match` keeps the songs whose
caption contains the text; the last `--holdout` of them by id stay out of
training and are listed in `songs.json`. `--out` must not exist yet: the trainer
claims it with one directory create, so two runs cannot share it, and writes `adapter-stepNNNNNN.safetensors` files and `train_log.jsonl` there.
Each save also writes `state-stepNNNNNN.bin`, and `--resume <state>` continues the run
exactly; `--pause-at N` and a `STOP` file in `--out` (or Ctrl+C) end a run at a saved,
resumable step. `--device` picks the ggml device. Events and exit codes:
[ARCHITECTURE.md](../../engine/docs/ARCHITECTURE.md#ace-train-reference) and
[training-internals.md](training-internals.md#flash-lm-run-control).

The held-out songs' cross-entropy prints before the first step and at every save,
beside the training loss, and goes into `train_log.jsonl`: every music token once,
forward only. `--soft` trains on soft labels: each manifest line names `topk_ids`
and `topk_probs` (`[tokens, k]` NPY, C order, from `prepare_album.py tokens`), and a
target's label row is those probabilities over their sum. The input tokens stay the
hard ones and the stop row stays one-hot. A song the hard run would train on with a
missing or malformed top-k pair stops the run before the split, so hard and soft
runs hold out the same songs.

A manifest line with an `abc` score (`flash-corpus` writes the model's own; `flash-prepare`
copies the dataset's ABC sidecar) trains both ways, as YuE2's `--abc-dropout` does. On a music
step such a song goes without its score with `--abc-dropout`'s chance (default 0.5), otherwise
the score sits in its prefix as compose() lays it out; a song without one always goes without.
Every `--score-every`-th step (default 5, 0 is off) trains a score instead: `--score-window`
tokens of one song's score at a random offset, after the prefix through `<abc>` and its newline, which is
tokenised apart from the score as the score stage samples it. The targets run through the last
token of `</abc>`, never into the music, and the loss covers the whole vocabulary. A score over
the score stage's 8,192 tokens, or one that takes the song past the context, is dropped and the
song trains without it. The run's generator draws only the music windows (song, then offset);
the coin and the score steps' song and offset are hashes of the seed and that step's own count,
so at one seed, runs that differ only in these flags train the same music windows in the same
order, and a resume needs no extra state. Score steps print and log as their own event (`score`, `score_loss`), so
the loss average stays music only. Held-out songs with a score also print their music
cross-entropy without and with it, and their score's own. A corpus with no scores draws and
trains as before, byte for byte, and its older states still resume.

`--score-only` makes every step a score step (no music steps; only songs with a score are drawn,
and the loss average follows the score loss). A `--score-window` at least as long as a score
trains it whole from its first token. `--plan-every N` (0 is off, 1 is refused) makes every Nth
step a plan step, ahead of a score step on the same step: one training song's plan, as compose()
writes it after the chat prompt (`use_abc` on, as the plan stage samples it), cross-entropy over
the whole vocabulary through `</think>`, every token trained, the `caption:` line the base LM
wrote at prepare time included. (Leaving the caption out with zero label rows broke plan writing
from the first rung: the cross-entropy backward is softmax minus the labels, so a zero row pushes
that position's whole distribution down, and the adapter wrote noise after `bpm:`.) Plan steps
draw their song from their own hash stream and print and log as `plan` / `plan_loss`;
held-out songs add `plan_ce`. Neither flag changes a run that does not set it, and both enter
the state's identity line only when set.

`--history-dropout p` (0 to below 1, default 0) makes it harder for the Music adapter to
memorise the training songs. HOT-Approved passes 0.5 to the LM trainer, including when
it trains alongside the DiT. A music step replaces the fraction p of its window's input
tokens with random music tokens, in spans of 25 to 200 (1 to 8 s) with at least one clean token
between them, which caps the share at 25/26; inside a span the lyrics and the score are the guide
that is left. The targets, the detached prefix (earlier music included),
score and plan steps and the held-out loss stay clean. The spans come from their own hash stream,
so runs that differ only in p train the same music windows in the same order. The training loss
is higher with it, since part of the input is noise: compare runs on the held-out numbers. A
run without the flag is unchanged, and a state resumes only with the p it was saved with.
With dropout on, the `history` field on each music step reports the fraction actually replaced.

`flash-corpus` takes an optional `lora` path and `lora_scale` per prompt line, so
one prompt list renders the base model and every saved adapter with the same
seeds. A base render is bit-identical across runs. The corpus tool uses AB3 at 15 steps
and records the solver and step count in the manifest recipe.
A DiT adapter renders the same way through `dit_lora` and `dit_lora_scale`; with the LM adapter
left off, the LM writes the same tokens, so the base and every DiT rung differ only in the DiT.

A Flash render request can carry a second LM adapter for the plan and score: `plan_lora`, at
`plan_lora_scale` (0 to 2, the group and third dials at 1). compose() loads it for the plan and
score stages, then unloads it and loads `lora` (or nothing) before the music stage, so one
adapter is resident at a time. Every stage starts from a reset, so the music adapter prefills
the plan and score itself, as `flash-lm-train` runs the prefix under the adapter it trains.
With `plan_lora` set, `lora_plan_scale` is ignored; a saved 0 must not switch the plan adapter
off. LoRA, DoRA and LoKr mix freely across the two. Without `plan_lora`, renders are
byte-identical to the single-adapter path, and the same file in both slots gives the same
music tokens as that file alone. Field reference: [ARCHITECTURE.md](../../engine/docs/ARCHITECTURE.md).

### Flash DiT LoRA training

`ace-train flash-dit-train` trains a LoRA on the Flash DiT backbone from songs
that carry exact music tokens and DiT latents: `flash-corpus` renders, or a real
album prepared by `engine/tools/flash-encoder/prepare_album.py` (same
`manifest.jsonl` layout; latents come from the encoder, then per-song refinement
through the frozen decoder, see the [encoder runbook](../../engine/tools/flash-encoder/README.md)).

```
ace-train flash-dit-train --dit dit.gguf --lm lm.gguf --corpus DIR --out DIR [--match <caption text>]
    [--rank 16] [--alpha 16] [--lr 1e-4] [--steps 2000] [--save-every 250]
    [--window 768] [--accum 1] [--seed 1] [--device CUDA0]
    [--pause-at N] [--resume DIR/state-stepNNNNNN.bin]
```

Each step takes `--accum` windows of `--window` frames at random offsets in random
songs. A window gets a flow time drawn uniformly and the seeded noise inference
uses, and trains the flow loss of `flash-dit-train-graph.h`: x_t = (1 - t) x0 + t eps,
target eps - x0, one conditional evaluation. The conditions (silence source, mask,
time marks, caption and lyric text) come from the code inference runs. The text
towers run once per song before training. `--out` must not exist yet, except with
`--resume`, where it defaults to the state's folder; the trainer writes `songs.json`,
`train_log.jsonl`, `adapter-stepNNNNNN.safetensors` and `state-stepNNNNNN.bin`.
Run control is `flash-lm-train`'s: `--resume <state>` continues the run exactly
(songs, offsets, flow times, noise, losses and adapter bytes), and is refused when
the recipe, the DiT weights or the songs changed. The songs' text encodings are
compared as the device computed them, so resume on the device that wrote the state:
another backend can refuse the same inputs. `--pause-at N` saves and exits 0; a
`STOP` file in `--out` or Ctrl+C saves after the current step and exits 130.
`--device` picks the ggml device (`--backend` is the old name). The per-step event
is `dit`, not `lm`; events and exit codes:
[ARCHITECTURE.md](../../engine/docs/ARCHITECTURE.md#ace-train-reference). Matmuls
run strict F32 (see the graph header).

`flash-tokenizer-test` takes the converted LM, oracle tokenizer JSON, the
24-layer intermediate, DiT and decoder GGUF paths, in that order. It checks
family detection, tokenizer caching and exact IDs for every fixture case.

### Flash audio-to-latent encoder

The Flash synth request accepts `dit_lora` and `dit_lora_scale` alongside the
LM's `lora` and `lora_scale`; the two adapter paths select independent models.

The experiment trains a PyTorch encoder on the audio and latents from
`flash-corpus`. The evaluation measures paired flow loss with
`flash-dit-base-loss` and compares real recordings with reconstructions
from encoder and refined latents. See the [encoder runbook](../../engine/tools/flash-encoder/README.md)
for training, refinement and the blind listening test.

### Hissyfilter

`engine/src/post/hissyfilter.h` ports the Hissyfilter post-filter
(mcnameface/ACE-Music-v1-Flash-hissyfilter: code Apache-2.0, weights under the
Flash Community License). It removes the high-frequency hiss of the Flash
decoder. It is a generic post-processing stage: `POST /hissyfilter` takes any
WAV, and the server chain runs it first, on any backend. The weights GGUF
declares its sample rate (48 kHz), FFT size (4096), hop (480) and dilations;
other rates are resampled to 48 kHz and back. The STFT pair (pocketfft,
matching `torch.stft`/`torch.istft` with reflect padding and the Nyquist bin),
the features, the complex gain with polar strength and the 10 s chunk loop
run on the CPU in f32. Only the dilated conv stack runs in ggml, with F16
kernels, and the graph fails if a convolution, norm or GELU lands on the CPU.
One deliberate difference from the reference: when the last chunk is
extended backwards, its start is rounded down to the 480-sample grid, so
chunked output equals a single pass.

```powershell
python engine/tools/convert-flash-hissy.py --weights hissyfilter.safetensors --out flash-hissyfilter-f16.gguf
engine/build/Release/hissy-filter IN.wav OUT.wav --model flash-hissyfilter-f16.gguf [--strength 1.0] [--chunk 10]
python engine/tools/hissy-parity.py --ref HISSY_REPO --tool engine/build/Release/hissy-filter --model flash-hissyfilter-f16.gguf --work OUT_DIR clip.wav clip.wav@0.5 --seam long.wav --offset clip.wav
```

`hissy-filter` and the route share `hissy_run()`. The parity script needs
PyTorch and soundfile; it gates on residual SNR, energy(reference minus
input) over energy(ours minus reference), against the reference on the CPU in
f32, and prints the reference's own CUDA bf16 figure beside it.

### Flash quant ladder

`quantize` has a Flash policy: only the layers' big matmuls are quantized. The LM
keeps its tied embedding and head, the loop projection, decay and initial state,
and each delta net's conv kernel and beta/alpha projection. The DiT keeps its
text tables (read raw from the file as F16), its input, output and timestep
projections, the refiner and each delta net's conv and a/b projections. The
decoder is never quantized. That leaves a floor of about 1.35 GB in the LM and
1 GB in the DiT.

Every rung is built with an importance matrix:

```
flash-quant --mode collect --lm lm.gguf --dit dit.gguf --decoder decoder.gguf   --prompts engine/tools/flash-quant-prompts.json --out flash.imatrix.gguf
node tools/flash-quant-ladder.mjs build --src <dir with lm.gguf, dit.gguf>   --imatrix flash.imatrix.gguf --out-dir <dir>
node tools/flash-quant-ladder.mjs eval --src <dir> --out-dir <dir> --fixtures <oracle fixtures>
```

`collect` renders the 16 `calib` prompts (genres, vocal and instrumental, five
languages, depths 1 to 3) through the song pipeline with an eval callback on
both schedulers, so each visit of the looped core counts and generated tokens
count as well as prompts. One file serves both models. `--mode render` writes
the `heldout` prompts as WAVs for listening. `eval` scores the LM on the
oracle's teacher-forced logits (top-1 and KL against the oracle) and the DiT on
the oracle's conditioning and seed against the F16 DiT's own outputs, so the
SNR is the quantization error alone.

Measured 2026-12-11 on an RTX 5090. LM speed is the probe's music stage with the
GPU otherwise idle. The DiT takes about 0.04 s per evaluation at every rung: it is
compute-bound, so quantizing it saves memory, not time.

| Rung | LM GB | LM top-1 d2 | LM KL d2 | LM music tok/s | DiT GB | DiT SNR window 1 / full |
|---|---|---|---|---|---|---|
| F16 | 4.12 | 100% | 5.6e-7 | 273 | 5.93 | reference |
| Q8_0 | 2.83 | 98.2% | 6.7e-4 | 368 | 3.71 | 32.7 / 33.2 dB |
| Q6_K | 2.50 | 97.2% | 1.5e-3 | 403 | 3.14 | 27.5 / 25.5 dB |
| Q5_K_M | 2.34 | 96.8% | 2.3e-3 | 425 | 2.86 | 25.4 / 19.7 dB |
| Q4_K_M | 2.19 | 94.1% | 6.8e-3 | 442 | 2.59 | 21.5 / 17.3 dB |
| Q4_K_S | 2.15 | 94.0% | 7.7e-3 | 448 | 2.54 | 21.4 / 15.9 dB |
| IQ4_XS | 2.10 | 92.7% | 1.1e-2 | 449 | 2.46 | 20.1 / 15.8 dB |
| Q3_K_M | 2.01 | 83.6% | 6.3e-2 | 434 | 2.27 | 13.1 / 11.3 dB |

The packs use Q8_0 (`flash-balanced`, ~6.9 GB with the decoder) and Q4_K_M
(`flash-compact`, ~5.1 GB). IQ4_XS loses to Q4_K_S on both models, and Q3_K_M's
LM divergence is ten times Q4's.

## ACE-Step parity controls

`AceRequest` parses and serializes `cfg_interval_start`/`cfg_interval_end`
(0/1), `retake_variance` (0), and `retake_seed` (-1). The two interval bounds
and variance clamp to [0,1]; inverted bounds select no guidance. They are request
fields, so the LM echo retains them. The Node translation and defaults mirror
the generation store; the current request remains the base for post-LM rebuilds.
Node resolves a random retake seed per track before synth and saves it in song
parameters. CLI seed resolution does the same only for nonzero variance.

`retake-noise.h` mixes a second Philox draw before cover/repaint initialization.
Zero returns without touching the original bytes; one copies the second draw.
`guidance/adg-core.h` implements the local ACE-Step 1.5 base
`apg_guidance.py:adg_forward`, including its 3.14/6 angle clip and sigma<1e-4
CFG fallback. ADG has a Lua registry descriptor and native dispatch in the GGML
and TRT ACE samplers. Other family bridges use the descriptor's ordinary CFG
fallback because their guidance callback has no current latent argument.
Both ACE samplers gate guidance using the actual evaluation sigma, not step
fraction, and use conditional velocity outside the interval. Restricted
intervals bypass velocity caching; the old CFG cutoff still applies.

The local custom Python build predates retake. Its sin/cos mixing and placement
were checked against the [official base model implementation](https://github.com/ace-step/ACE-Step-1.5/blob/main/acestep/models/base/modeling_acestep_v15_base.py).
CPU regression checks are in `engine/tests/test-ace-parity.cpp`:
`make -C engine/tests test-ace-parity && engine/tests/test-ace-parity`.
The ADG golden vector comes from the local PyTorch reference on CPU, with an
absolute tolerance of 3e-5. Render comparisons still need the same GPU, model,
request, pin and backend settings.

## Layout

| Path | Contents |
|---|---|
| `engine/src/` | Engine modules, header-only for the most part. `acestep-core` compiles only `request.cpp`, `model-store.cpp`, `pipeline-lm.cpp`, `pipeline-synth.cpp`, `pipeline-synth-ops.cpp` and `pipeline-understand.cpp` |
| `engine/src/minimax/` | MiniMax-Music3 backend (`mm3-*.h`) |
| `engine/src/yue2/` | YuE2 backend (`yue2-*.h`) and the SheetSage2 lead-sheet transcriber (`sheetsage-*.h`) |
| `engine/src/heartmula/` | HeartMuLa global/local LMs, tokenizer, LoRA, HeartCodec encoder/decoder, pipeline and HTTP routes |
| `engine/src/sa3-*.h` | Stable Audio 3: the DiT (`sa3-dit-ggml.h`), SAME autoencoder (`sa3-same-ggml.h`), T5Gemma text encoder (`sa3-t5gemma-enc.h`), the sampling loop behind `/sa3-refine` and `/sa3-synth` (`sa3-refine.h`), the checkpoint-preview resolver (`sa3-preview-resolver.h`) and the boot probe (`sa3-families.h`) |
| `engine/src/train/` | Trainers and dataset preprocessors used by `ace-train` |
| `engine/src/moss/` | MOSS-Music captioner used by `ace-caption` |
| `engine/src/flamingo/` | Music Flamingo (AF-Whisper encoder, rotary time embedding, Qwen2-7B) used by `ace-caption --family flamingo` |
| `engine/src/solvers/`, `schedulers/`, `guidance/` | Older C++ sampler registries. The live sampler resolves solvers, schedulers and guidance through the Lua plugin registry instead. Still in use: the `*-interface.h` types the Lua host passes (`SolverState` and the rest), `guidance/apg-core.h` for the native `apg()` bridge, and `scheduler_clamp()` from `schedulers/scheduler-registry.h` |
| `engine/tools/` | One `.cpp` per binary, a few headers they share (`beat-this.h`, `midi-grid.h`, `monitor-chain.h` and others), Python converters (`convert-*.py`) and fixture scripts |
| `engine/tests/` | Unit tests: the sources of the CMake test targets, and standalone files whose header gives the compile line |
| `engine/plugins/` | Bundled Lua plugins: `solvers/`, `schedulers/`, `guidance/` |
| `engine/ggml/` | ggml submodule, pinned to the HOT-ggml fork (see [The ggml fork](#the-ggml-fork)) |
| `engine/vendor/` | yyjson, LuaJIT 2.1, cpp-httplib, minimp3, pocketfft, VST3 SDK |
| `engine/deps/` | Optional vendored SDK: `tensorrt/` |

## Binaries

All targets are defined in `engine/CMakeLists.txt`.

| Binary | Source | What it does |
|---|---|---|
| `ace-server` | `tools/hot-step-server.cpp` | The HTTP server the app runs. ACE-Step `/lm`, `/synth`, `/understand` plus every HOT-Step endpoint, the `/mm3/*` and `/yue2/*` families and the SA3 routes |
| `ace-lm` | `tools/ace-lm.cpp` | ACE-Step 5 Hz LM from the command line: request JSON in, `request0.json`..`requestN-1.json` out |
| `ace-synth` | `tools/ace-synth.cpp` | ACE-Step text encoder, DiT and VAE from the command line: request JSONs in, MP3 or WAV out |
| `ace-understand` | `tools/ace-understand.cpp` | Reverse pipeline: audio in, caption, lyrics and metadata out |
| `ace-caption` | `tools/ace-caption.cpp` | Local captioning with MOSS-Music or Music Flamingo (`--family`, else picked by the files in `--models`): audio in, prose caption, MM3-format caption, YuE2 fields or section-tagged lyrics out. FLAC and other inputs besides WAV and MP3 require `--ffmpeg <path>`. On single-track failures, the server reports the last 400 characters of stderr. `--hint` (or a third `--src-list` column) is appended to every non-lyrics prompt. Decoding is greedy unless `--temperature` > 0, then nucleus sampling (`--top-p`, `--seed`). Weights come from `tools/convert-moss.py` / `tools/convert-flamingo.py` |
| `ace-midi` | `tools/ace-midi.cpp` | MuScriptor audio-to-MIDI transcription (`--transcribe`), plus parity modes against a Python oracle. With `--beat-model` it also runs Beat This! (see below). `--chords` runs ChordNet chord recognition on the CPU (see [ace-midi chords](#ace-midi-chords-chordnet)). `--lead-sheet` runs YourMT3+, ChordNet and the BPM estimate for the native lead-sheet source; `--validate-yourmt3` and `--yourmt3-encode` check and time YourMT3+ (see [ace-midi YourMT3+](#ace-midi-yourmt3)) |
| `ace-train` | `tools/ace-train.cpp` | Training toolchain, one subcommand per job (see [Training subcommands](#training-subcommands)) |
| `neural-codec` | `tools/neural-codec.cpp` | ACE-Step VAE encode and decode, with optional Q8/Q4 latent compression |
| `mp3-codec` | `tools/mp3-codec.cpp` | Standalone MP3 encoder and decoder |
| `quantize` | `tools/quantize.cpp` | GGUF requantizer for ACE-Step, MM3, YuE2, SheetSage2 and SA3 DiT files, with optional `--imatrix` |
| `mastering` | `tools/mastering.cpp` | Reference-based mastering, an independent implementation of matchering 2.0 (`src/mastering.h`). On the same 44.1 kHz input it matches matchering 2.0.6 to float32 rounding (about -128 dBFS). Two deliberate differences: it works at the target's own rate instead of resampling to 44.1 kHz, and after the matchering limiter it applies a second peak limiter at `--ceiling` (default -0.3 dBFS; `--no-limiter` turns it off) |
| `vst-host` | `tools/vst-host.cpp` | VST3 host: `--list-modules`, `--scan [--plugin <module>]` (the server scans each module in its own process, so one crashing plugin fails alone), `--gui` (Windows: Win32 window; macOS: an NSWindow from `tools/vst-host-gui-mac.mm`), `--process`, `--process-chain`, `--monitor`. Each plugin gets a 10 s warm-up pre-roll of the track's opening, fed time-reversed so plugin buffers hold the song's own start when the real pass begins. `--monitor` (Windows: WASAPI; macOS: CoreAudio) plays a track through the chain live, driven by a control file the server rewrites atomically with an increasing `seq`; see the note below |
| `yue2-probe` | `tools/yue2-probe.cpp` | YuE2 bring-up and parity CLI (`--info`, `--load`, `--tokenize`, `--ar-parity` and more) |
| `heartmula-generate` | `tools/heartmula-generate.cpp` | HeartMuLa text-to-music CLI using the same pipeline as `/heartmula/synth`, with seed, cancellation and audio checks |
| `mulacover-check` | `tools/mulacover-check.cpp` | MuLaCover port checks: Qwen style vector against capture-layout fixtures, the converted pair through discovery and load, refusals of bad cover tensors, and conditioning, GACA and prefill/decode parity against the 2c captures ([MuLaCover](#mulacover-cover-model)) |
| `sa3-ggml-test`, `fattn-train-test`, `moss-ggml-test`, `bs-roformer-test`, `mdx23c-test` | `tools/*-test.cpp` | Parity tests against reference outputs |
| `yue2-train-gemm-precision-test` | `tools/yue2-train-gemm-precision-test.cpp` | The YuE2 trainer's BF16 GEMMs against `YUE2_AITK_PRECISION=strict-f32`, forward and backward, at YuE2 shapes on the first GPU |
| `yue2-convrot8-cpu-numeric-test`, `yue2-*-metal-*-test` | `tools/yue2-*.cpp` | YuE2 training-op gates: the CPU ConvRot8 kernels bit for bit against a scalar oracle, and each Metal training kernel against the CPU backend or the Metal kernel it replaced. The Metal ones skip without a Metal device |
| `yue2-rms-double-round-test`, `yue2-linear-lora-round-test`, `yue2-clip-non-finite-test`, `yue2-head-loss-device-test` | `tools/yue2-*.cpp` | YuE2 trainer checks: whether two graph simplifications are bit-exact, that a non-finite gradient still fails the clip, and that the device head loss matches the host mode |
| `yue2-nar-op-bench`, `yue2-mul-bf16-dispatch-profile` | `tools/yue2-*.cpp` | Timing diagnostics with no pass or fail: Metal kernel throughput at YuE2 NAR shapes, and the dispatch cost of the trainer's BF16 multiply |
| `backend-health-test` | `tools/backend-health-test.cpp` | The GH #242 recovery flow on the shared backend with an injected fault (`ACE_FAULT_BACKEND_ERROR=align`, compiled into this target only): `--no-probe` must fail, `--other-holder` must end on the clear error. It proves the control flow, not recovery from a real Metal fault |
| `yue2-vae-lifetime-test` | `tests/test-yue2-vae-lifetime.cpp` | YuE2 VAE decoder cache lifetime (see [YuE2](#yue2-plan-compose-render)) |
| `convrot-graph-probe` | `tools/convrot-graph-probe.cpp` | ConvRot8 under repeated CUDA graph capture and replay (CUDA only, see [ggml-fork.md](ggml-fork.md)) |

For multi-mode `ace-caption` output, the extension is taken from the filename only; an extensionless base gets `.<mode>.txt`, even when a parent directory contains dots.

`-DBUILD_TESTING=ON` adds CTest targets the default build leaves out: `test-monitor-chain`,
the DoRA fixtures (`dora-common-test`, `dora-runtime-test`, `mm3-dit-dora-test`,
`sa3-dora-load-test`, `yue2-aitk-dora-test`), the SA3 training gates (`sa3-train-grad-test`
and an `ace-train sa3-train-check` run), `yue2-recompose-test` and `yue2-semantic-draw-test`. The two SA3 training
gates exit 77, which CTest counts as skipped, when their fixtures or the base DiT are absent.

`fattn-train-test --backend cpu\|cuda\|vulkan\|metal` (default `cpu`, both arms on CPU) resolves
the requested GPU backend by registry device name, never by "first GPU device found": with CUDA
and Vulkan both loaded, `--backend cuda` cannot land on Vulkan or vice versa. A requested
backend that is not loaded is a hard failure (prints the loaded device list), never a silent
CPU fallback. `--prec tf32` and `--prec bf16` stay CUDA-only; Vulkan and Metal run f32 at the
same 1e-4 tolerance as CPU. The timing and check modes (`--bench`, `--bench-lm`, `--bench-tr`,
`--bench-yue2`, `--dsw-check`, `--saved-check`) target CUDA (the tf32 arm is a tensor-core
question), or Metal with `--backend metal` for the Metal FA-train checks, and reject any other
`--backend` rather than silently ignoring it.

On Windows, `vst-host --monitor` first asks WASAPI's shared mode to take the track's own rate. If the
device refuses, it renders at the device rate through a linear resampler
(`tools/monitor-resampler.h`). The resampler keeps every processed source frame it has not
yet passed, plus the fractional phase, across device callbacks, so the track advances by
exactly `n * track_rate / device_rate` frames per `n` device frames whatever the callback
sizes are. Seek, track change and stop drop the buffered frames; pause leaves them for the
resume. A track at a new rate re-prepares every plugin at that rate.

On macOS the monitor is a different shell around the same core. A default output
AudioUnit takes the track's rate on its input and converts to the device rate itself, so
the linear resampler is not used. CoreAudio's render thread is the processing thread: it
runs every `process()` call. The Cocoa main thread runs the editors and a 50 ms timer for
control, latency, save and status. The two share one lock, which the main thread holds only
to apply a changed control file or a latency restart. The render callback only try-locks
it: when the lock is held, that callback outputs silence and is counted, so it never waits
on the main thread. No file I/O happens under the lock. A new track is decoded before the
lock is taken; if that fails, the old track keeps playing and the next control write tries
again. A track at another rate stops the unit first, so no callback plays it at the
old rate; the unit restarts at the new rate after the apply. The status reads the position
and levels from atomics the callback updates. A save asks the render callback for the
VST3 parameter flush, which also runs while paused, and waits up to 1 s for it; then
`getState` and the file writes run on the main thread. `process()` never runs on the main
thread: with no answer, or the output stopped, the save fails, keeps the previous presets
and is reported. The exit save does the same before the unit stops.
The editors open in one NSWindow each (`tools/vst-host-gui-mac.mm`), and closing the last
one stops the monitor, as on Windows. The log line `[monitor] CoreAudio: N callback(s)
silenced while the control side held the lock, M device overload(s)` is the glitch record.
For tests only, `VST_HOST_TEST_EDIT=stage,paramIndex,value,seconds` makes one edit the way
an editor does, that many seconds after start, so a save after it can be checked without
clicking a window.
`engine/tests/test-monitor-resampler.cpp` checks continuity and frame accounting with
irregular block sizes (compile line in the file). The monitor's DSP lives in
`tools/monitor-chain.h` (`MonitorChainDsp`), free of VST3 and platform types: each block is
cut into chunks of at most `MAX_CHUNK` frames, and every plugin runs on every chunk, in
order, bypassed or not. Each stage's output is its bypass blend, the plugin's output or
its input delayed by that plugin's reported latency (`getLatencySamples()`, read after
`setActive(true)`), with a 10 ms linear ramp between them, and the blend feeds the next
stage. "Raw" for A/B is the chain input delayed by the latency sum, so bypass and A/B
never move the music in time. The start-up log prints the chain latency
(`[monitor] Chain latency: N frames (x ms) = a + b`). A plugin's
`restartComponent(kLatencyChanged)` sets a flag that the main loop answers at the next
block boundary: every plugin is deactivated and reactivated, latencies are read again and
the delays rebuilt. The same flush, plus clearing the delay, level and resampler history,
runs on every jump (seek, entry into a new loop range, track switch), never at the loop
wrap, where tails carry over as in a DAW. A plugin that fails to reactivate stops the
monitor, as a rejected rate change does, so `process()` never reaches an inactive plugin.

The control file takes these audition keys besides `action`, `track` and `seek`. The file
is merged, so each write carries the whole state and a missing key means its default:

| Key | Meaning |
|---|---|
| `loopIn`, `loopOut` | Loop range in seconds. Either one missing or `null`, or both equal, means the whole track. Ordered, clamped to the track and widened to at least 0.1 s. A position outside a new range jumps to In with a flush. A track switch resets the range, but keys still in the file are applied again, so the server sets them to `null` on a switch |
| `ab` | `"raw"` or `"chain"` (default) |
| `bypass` | Bools indexed by position in the monitor's chain file. Session only |
| `wetGainDb` | Fixed gain on the chain path, clamped to ±24 dB; level match, no AGC |
| `save`, `saveSeq` | `true` plus a new `saveSeq` writes every plugin's state file once, without stopping. Queued editor edits are first handed to each plugin with a zero-sample `process()` (the VST3 parameter flush), so a save while paused keeps them; if the plugin rejects the flush, the edits stay queued and that file counts as failed. Each file goes to a sibling temp file named per process and per save (two writers of one preset never share it) and replaces the old preset only after a clean close |

A seek is clamped into the effective loop range. The status file adds `loopIn` and
`loopOut` (the effective range, seconds), `ab`, `dryDb` and `wetDb` (mean-square level of
raw and of the chain before `wetGainDb`, over one loop pass capped at 10 s; `null` until a
window completes, and again from a bypass change until a full window measured after its ramp
and the latency of the stages after it; a jump during that wait does not shorten it), `latency` (seconds), `savedSeq` (advances only when every state file
was written) and `saveError` (the paths that failed, or `null`). A plugin whose chain
entry has an empty `state` is not saved. Exit still saves every state file.
`engine/tests/test-monitor-chain.cpp` checks, with fake plugins: all-bypassed and A/B raw
equal the input delayed by the latency sum bit for bit; all 16 bypass masks over four
stages keep stage order; bypass, A/B and gain changes ramp with no step and land exactly;
the loop range arithmetic and the wrapping reader; plus order, in-place output and
odd block sizes. It is opt-in (`-DBUILD_TESTING=ON`). On the Node side
(`server/src/routes/vst.ts`), monitor start, restart and stop run one at a time, so
overlapping requests cannot spawn two hosts on the same control and status files. Host
lifecycle lines go to `logs/<session>/vst_host.log`.

`tools/ace-server.cpp` is upstream's server, kept as a reference for syncs. It is
not compiled. The shipped `ace-server` is built from `hot-step-server.cpp`.

The Node server starts `ace-server` with `--models`, `--host` and `--port`, and adds
`--adapters`, `--keep-loaded`, `--noise-profile`, `--draft-lm`, `--vae-chunk` and
`--vae-overlap` when they are configured, plus `--user-plugins` when the app runs with a
data folder (`server/src/services/aceEngineProcess.ts`). The app's default port is
8085; the binary's own default is 8080.

### Dettato drum validation

The native Dettato drum stage in [drums.h](../../engine/src/dettato/drums.h)
loads the released drum weights and config. It takes mono samples at the
original source rate and skips sources below 40 kHz. The features are
computed at 44.1 and 16 kHz. The kit and orchestral models run on the CPU,
with song-level attention and a per-song router. Drum frame numbers are
at 50 fps.

The kit network and the three orchestral experts run side by side, each on
its own GGML CPU backend with a quarter of the threads, and each network's
512-frame stem tiles run side by side on one-thread backends. No op's
result depends on its thread count and the experts are summed in their
fixed order, so the probabilities are bit for bit those of a serial run.
On a Ryzen 9 9950X3D the drum stage in `ace-midi` takes 4.7 s for a 90 s
song (16.1 s with the networks run in turn) and 13.5 s for a 260 s song.

Build the standalone dettato-drums-test target and pass a model directory,
fixture WAV and CPU capture directory from the
[Dettato reference](../../tools/dettato-reference/README.md).

    dettato-drums-test <model-dir> <fixture.wav> <capture-dir>/cpu [both|fed|audio] [threads]

The default mode checks probabilities from the captured features, then
repeats the inference from the WAV. Both modes compare the router choice
and value and match the hits from both branches on key and frame. The
32 kHz fixture checks the source-rate skip.

### Dettato repairer validation

The evidence repairer in [repairer.h](../../engine/src/dettato/repairer.h)
edits the transcriber's notes. It drops the notes it judges wrong, moves
onsets and ends, and adds notes the transcriber missed. Its input is the
all-window maps and the all-window `hidden` tap. The evidence rows and
the decode run on the host. The network runs on the ggml CPU backend on
every platform: it is faster there than on a GPU, and Vulkan's matmuls
miss the reference by about 1e-3.

Build the standalone dettato-repairer-test target. Pass it the weights
directory (with `dettato/` and `dettato-evidence/`) and a `cpu-repair`
capture from the [Dettato reference](../../tools/dettato-reference/README.md).

    dettato-repairer-test <weights-dir> <capture-dir>/cpu-repair

It checks the decoded notes, the sorted input notes and the evidence rows.
It then checks the network on the captured evidence and the repaired notes,
from the captured evidence and from the port's own. The gates are under
`repairer` in `tolerances.json`.

### Dettato grouper validation

The grouper in [grouper.h](../../engine/src/dettato/grouper.h) puts every
note in an instrument track. It reads 12 numbers per note from the
transcriber's every-4 s sub-run maps and three 368-number taps quantised to
int8. Its own front end runs on 25.5 s of audio for each 24 s window. The
host decode is [grouper-decode.h](../../engine/src/dettato/grouper-decode.h).

Its PCEN filter runs through a float32 FFT, as upstream's does. Where a
channel's power sits far below its peak, the result is that FFT's rounding
noise, and the network was trained on it. No FFT reproduces upstream's noise
(MKL's, on the CPU), so grouping that depends on it differs between any two
FFTs, upstream's own CPU and CUDA runs included. The network is checked in an
exact-PCEN mode instead, against
`tools/dettato-reference/exact_grouper.py`, which runs upstream with the same
exact filter.

Build the standalone dettato-grouper-test target. Pass it the weights
directory (with `dettato/` and `dettato-grouper/`) and a fixture folder that
holds `cpu/` and `cpu-exact/`.

    dettato-grouper-test <weights-dir> <fixture-dir>

It checks the note features against the capture, then the network
(probabilities and embeddings within 1e-3) and the decode (every note in the
same track) against `cpu-exact/`. The float32 mode is reported against the
oracle, not gated.

### ace-midi speculative decoding

`ace-midi --draft-model <dir> [--speculative-k 1-4]` ports upstream MuScriptor PR #95.
The draft (small) proposes k tokens one step at a time; the target checks `[current,
p1..pk]` in one block and keeps the proposals up to the first disagreement, plus its own
token there. Rejected K/V rows are not undone: `n_past` moves back and the next write
overwrites them. The block runs through `ggml_soft_max_ext` with an explicit causal mask,
because `ggml_diag_mask_inf` is wrong on CUDA when `n_past > 0`. Models of different card
sizes pair fine (small 1393, large 1395); only the 1393 emittable tokens are compared.

Measured on a 4-minute track, RTX 5090: large 121.6 s scalar, 90.1 s at k=2, 79.4 s at
k=4; medium 60.9 / 66.1 / 59.6 s. The MIDI was byte-identical to scalar decoding in every
run, CPU included. Decode is launch-bound (about 0.21 ms per layer per token at any width,
so a 14-layer small step costs 2.9 ms against 10 ms for 48-layer large), which is why only
large gains. The app passes `--draft-model small --speculative-k 4` for large only
(`speculativeArgs` in `server/src/services/muscriptor.ts`).

Upstream PR #94 (preallocated KV cache without a NaN fill, native reshapes instead of
einops, one cache write per step) has no GGML counterpart to port: the cache is allocated
uninitialised already, and graph build plus allocation is about 6% of a decode step.

### ace-midi tempo, meter and bars

`ace-midi --beat-model <dir>` runs Beat This! (`tools/beat-this.h`, a GGML port of
CPJKU's beat and downbeat tracker, MIT weights `final0` as `model.safetensors`) on the
source audio at its own rate. `tools/midi-grid.h` then fits upstream MuScriptor v0.4's
grid to the beats: least-squares tempo, meter from downbeat spacing (n/4 when
90% of bars agree, 4/4 when they disagree), an onset-delay correction, and a tempo map when the beats do not fit
one tempo within 5% of a beat. The MIDI gets a time signature, `set_tempo` in every track,
and a whole-bar delay so tick 0 is a bar line. Without `--beat-model` the output is the old
fixed 120 BPM file, byte for byte (`--validate-midi`).

| Flag | Effect |
|---|---|
| `--beats-out <file>` | Tracked beats plus the written grid in audio seconds (`beats`, `bars`, `audio_shift_s`: add it to a MIDI time to get the audio time) |
| `--bpm`, `--beats-per-bar`, `--first-downbeat` | Override the detected grid |
| `--tempo-map` / `--fixed-tempo` | Force a tempo map or one tempo (default: map only when unsteady) |
| `--beat-scale <2\|0.5\|…>` | Beats per detected beat, a power of two |
| `--quantize [--grid N] [--quantize-strength x]` | Snap notes to 1/N beat (default: the measured subdivision) |
| `--fill-gaps <beats>`, `--trim-leading-bars` | Hold notes over short rests; drop empty leading bars |
| `--export <events.jsonl> [--beats-in <beats.json>]` | Re-export saved notes without loading a transcription model. Supply tracked beats for grid edits. |
| `--full-velocity` / `--program-override <source:target>` | Write note-ons at velocity 127 or replace a track's program change. Programs are zero-based. Repeat the program flag for multiple tracks. Both options work for re-export and for Dettato's initial MIDI. |
| `--abc-out <file> [--abc-ins <program>] [--abc-melody-only]` | Also write a YuE2 two-voice ABC lead sheet (`tools/midi-abc.h`) through SheetSage2's notation stage: voice notes → Vocal, one instrument's top line → Ins, a Krumhansl key estimate and half-bar template chords, notes pre-snapped to the 4-per-beat subbeat grid. Prints a `{"type":"abc",...}` summary line |
| `--track <audio>` | Beats and grid only (needs `--beat-model` and `--beats-out`) |
| `--self-test-grid` | Grid maths on synthetic beats with known answers |

### ace-midi chords (ChordNet)

`ace-midi --chords` is a native port of the chord recogniser MuLaCover uses for its
lead sheets: Music X Lab's ISMIR 2019 large-vocabulary ChordNet (MIT code), five folds
averaged. It runs on the CPU only and needs no MuScriptor model. The code is in
`engine/src/chordnet/`; its notices are in `engine/src/chordnet/LICENSE`.

```
ace-midi --chords <audio> --chord-model <chordnet-F32.gguf> --chord-vocab <templates.tsv> [--out chords.json]
ace-midi --validate-chords <capture dir> --chord-model <gguf> --chord-vocab <tsv>
```

The pipeline follows upstream up to its beat rounding: mono audio at 22,050 Hz,
librosa's tuning estimate, the hybrid CQT (288 bins, 36 per octave from F#0, hop 512),
the 18:270 crop, then per fold a CNN (InstanceNorm, SELU) and a bidirectional LSTM with
six chord-factor heads. The fold mean of the head probabilities feeds a Viterbi decode
over 301 chord templates with transition penalty 30. The CNN and the LSTM input
projections run as a GGML graph on the CPU backend; the recurrence, heads and decode are
plain loops. `GGML_N_THREADS` sets the thread count.

Output (`--out`, default `chords.json`):

```json
{"tuning": 0.06, "frames": 690, "segments": [["N", 0, 0.0929], ["C#:maj", 0.0929, 0.6734]]}
```

`tuning` is in bins of 1/36 octave. Segments are contiguous `[label, onset, offset]` in
seconds, at CQT frame resolution (512 / 22,050 s). No beat snapping happens here: the
caller rounds to its own grid.

**Input rates.** Every source rate is accepted; only 22,050 and 44,100 Hz match librosa
exactly. librosa resamples with soxr's HQ recipe. Its 2:1 stage is a Kaiser-windowed sinc
that the port reproduces to 3e-8. For other ratios soxr runs a cascade with an
interpolated polyphase stage, which the same sinc only approximates, and the tool prints
a `[chordnet] ... approximates librosa` notice. Matching those paths exactly would mean
shipping soxr (LGPL), which was not taken; a resampling step in the caller would move
the approximation, not remove it. Reviewer's measured figures (2 s of seeded tone or
noise; maximum absolute error against librosa) are a record, not a pass:

| Source rate | Signal | Waveform | CQT |
|---|---|---|---|
| 8,000 | tone / noise | 1.9e-3 / 3.7e-3 | 7.1e-5 / 1.2e-3 |
| 16,000 | tone / noise | 5.2e-4 / 2.0e-3 | 6.8e-5 / 2.6e-4 |
| 22,050 | tone / noise | 0 / 0 | 1.9e-6 / 1.9e-7 |
| 32,000 | tone / noise | 1.2e-4 / 3.3e-4 | 9.2e-6 / 2.3e-5 |
| 44,100 | tone / noise | 1.5e-7 / 7.5e-8 | 2.9e-6 / 1.7e-7 |
| 48,000 | tone / noise | 1.2e-4 / 1.7e-3 | 1.1e-5 / 1.5e-4 |
| 96,000 | tone / noise / clipped noise | 1.7e-4 / 5.0e-3 / 1.8e-2 | 1.4e-5 / 3.7e-4 / 1.3e-3 |

The tuning estimate and the frame count matched in every row. The model reads the CQT,
not the waveform. On the two 48 kHz reference captures the waveform is within 2.8e-4 and
the CQT within 2.6e-5, and the chord labels match exactly.

**Weights.** `engine/tools/convert-chordnet.py --weights <dir> --inventory
tools/lead-sheet-reference/inventory.json --out chordnet-F32.gguf` writes the five
checkpoints into one f32 GGUF after a strict inventory check (names, shapes, 500,772
parameters per fold). `condition_linear` is left out because upstream never calls it.
The checkpoints' terms are unconfirmed, so the GGUF is a local file only: it is not in
the repository, the model registry or any download. The templates come from
`--vocab-out <tsv> --upstream <MuLaCover chord dir>` and ship as
`server/src/data/lead-sheet/chordnet-templates.tsv`, with its MIT notice beside it.

**Validation.** `--validate-chords` reads a capture written by
`tools/lead-sheet-reference/` and prints one `PARITY` row per capture point. Each row runs
twice: chained from the capture's source audio, and fed from that stage's captured input.
The gates are those in `tools/lead-sheet-reference/tolerances.json`: below 1e-3 for
arrays and tuning, exact labels, 1e-6 s for seconds. A capture is skipped, with exit 0,
only when its manifest records the upstream rejection that stopped it before ChordNet.
Anything missing or unreadable fails.

On the reference captures, `v2-vocal`, `v2-instrumental` and `v2-silent` pass every row
(worst error 2.8e-4). `library-vocal` is a recorded upstream rejection (no positive BPM).
`v2-vocal-stem` fails eight rows: the CNN on folds 0, 1 and 4 (1.45e-3, 1.76e-3, 1.74e-3)
and the chained LSTM on all five folds. Its heads, frame labels and segments pass.

That miss is a discrepancy in the reference, recorded as a finding rather than a pass.
The captured float32 CNN output differs from the same network run in float64 by 1.45e-3,
1.76e-3, 9.8e-4, 8.4e-4 and 1.73e-3 on folds 0 to 4. Running only conv1a and its norm in
float64 brings that to between 2.5e-6 and 3.0e-6. The stem is quiet (CQT median 8e-5), so conv1a's
per-channel spread is about 1e-4 next to biases up to 0.53. The float32 bias add loses
the signal, and InstanceNorm, whose variance sits far below its eps of 1e-5, scales that
rounding by about 316. The port leaves the conv biases out, because an affine-free
InstanceNorm cancels them exactly, and lands within 2.3e-6 of float64. Its miss against
the reference therefore equals the reference's own error. The gate and `tolerances.json`
are unchanged. The check is `_experiments/lead-sheet-port/f64-check.py <capture> <fold>`,
run in the reference venv.

Measured CPU time for a 240 s, 48 kHz stereo file, all five folds, 16 threads on a Ryzen 9
9950X3D: features 2.4 s, model 7.8 s, decode 0.04 s, peak working set about 790 MB.

### ace-midi YourMT3+

The melody transcriber MuLaCover uses is YourMT3+ (the YPTF.MoE+Multi checkpoint). It is
ported end to end: audio in; notes, the program-100 vocal and the drums out in seconds.
With ChordNet and upstream's BPM estimate beside it, this is the engine side of the
native lead-sheet source (`--lead-sheet`, below). The code is in `engine/src/yourmt3/`
and `engine/src/chordnet/tempo.h`; the notices are in their `LICENSE` files.

```
ace-midi --lead-sheet <audio> --yourmt3-model <yourmt3-F32.gguf> --chord-model <chordnet-F32.gguf>
         --chord-vocab <templates.tsv> [--out lead-sheet.json] [--device cpu]
         [--beat-model <dir> --abc-out <score.abc> [--abc-chordnet]]
ace-midi --validate-yourmt3 <capture dir> --yourmt3-model <yourmt3-F32.gguf> [--device cpu] [--yourmt3-dump <dir>]
ace-midi --yourmt3-encode <audio> --yourmt3-model <gguf> [--device cpu]
```

`--yourmt3-encode` runs the front half and prints the backend placement and stage
times. It writes nothing. `--device` picks the backend as for MuScriptor (`auto` is the
best available).

**Pipeline.** The audio is reduced to mono float32 (the channel mean), then resampled
to 16 kHz with `torchaudio.functional.resample`, which is what upstream calls. That is a
Hann-windowed sinc on the gcd-reduced ratio, with nothing that depends on the rate, so
every integer source rate takes the exact path and no notice is printed. On synthetic
captures at 8, 11.025, 22.05, 32 and 96 kHz (music and white noise) and on the
44.1 and 48 kHz references, the padded waveform is within 3.6e-7. The audio is
zero-padded to whole 32,767-sample segments and handled in batches of 8, as upstream
does. Each segment gets a magnitude STFT (n_fft 2048, hop 300, periodic Hann, centred
with reflect padding): DC dropped, `log(x + 1e-5)`, min-max normalised per segment, 110
frames by 1024 bins. The FFT runs in double on the host. The conv pre-encoder (three
residual 3x3 blocks, eval BatchNorm, ReLU, 1x2 average pooling) and the Perceiver-TF
encoder (26 latents; three blocks of spectral cross-attention, two local and two
temporal layers, each with a top-2 mixture of eight experts; partial RoPE on the
queries) run as two GGML graphs. The 6b spike's numerics rules apply: strict F32 on every
matmul, and two-pass LayerNorm. The pre-encoder's F32 convolutions use ggml-cuda's fp32
direct kernel.

**Weights.** `engine/tools/convert-yourmt3.py --ckpt <last.ckpt> --inventory
tools/lead-sheet-reference/inventory.json --out yourmt3-F32.gguf` checks the state
dictionary against the inventory (655 names, shapes and dtypes; 47,078,022 parameters)
and writes one f32 GGUF. Two kinds of entry are left out: the six BatchNorm
`num_batches_tracked` counters, unused in eval, and the 15 per-layer
`rotary_emb.freqs`, which are the same shared parameters as the three encoder-level
ones (the converter checks that they are equal). Training state in the checkpoint
(optimizer, schedulers, hyper-parameters, tokenizer objects) is never read into the GGUF.
The loader checks the full tensor set, decoder included, and uploads it. Redistribution
of the checkpoint is not cleared, so the GGUF is a local file only: it is not in the
repository, the model registry or any download.

**Validation.** `--validate-yourmt3` reads a capture written by
`tools/lead-sheet-reference/`. It checks every capture file's size and sha256 against
`tensors.json`. It then prints one `PARITY` row per point and batch: padded waveform,
linear spectrogram, pre-encoder and encoder. Each row runs twice: chained from the
capture's source audio, and fed from that stage's captured input. The gate is below 1e-3
(`tolerances.json`), and any non-finite value fails. The capture must hold every batch the
source audio makes, with no gaps, and each batch must have exactly the segments that
audio gives it. A capture is skipped, with exit 0, only when upstream rejected the input
before YourMT3 ran. That means the manifest records a rejection, has no YourMT3 timing
and lists no `mt3.*` entry. The reference rejections (no BPM, no melody) come after
YourMT3, so those captures are validated. Anything missing or corrupt fails and is named. `--yourmt3-dump <dir>` writes this run's chained and fed
outputs.

Results on the five reference captures (max abs error, chained / fed; the waveform row
has no fed run):

| Capture | Waveform | Spectrogram | Pre-encoder CPU | Pre-encoder CUDA | Encoder CPU | Encoder CUDA |
|---|---|---|---|---|---|---|
| `library-vocal` | 1.5e-7 | 6.8e-3 / 8.1e-3 | 11.4 / 1.25e-3 | 11.4 / 1.83e-3 | 2.08 / 3.6e-5 | 2.08 / 3.1e-5 |
| `v2-instrumental` | 3.6e-7 | 1.05e-3 / 1.01e-3 | 2.22 / 1.80e-3 | 2.22 / 2.08e-3 | 0.60 / 4.2e-5 | 0.60 / 3.5e-5 |
| `v2-silent` | 2.4e-7 | 5.8e-4 / 5.1e-4 | 0.66 / 1.53e-3 | 0.66 / 2.08e-3 | 1.16 / 3.4e-5 | 1.16 / 2.7e-5 |
| `v2-vocal` | 2.4e-7 | 5.8e-4 / 5.1e-4 | 0.66 / 1.53e-3 | 0.66 / 2.08e-3 | 1.16 / 3.4e-5 | 1.16 / 3.9e-5 |
| `v2-vocal-stem` | 7e-10 | 4.0e-5 / 3.3e-5 | 0.040 / 7.9e-4 | 0.040 / 1.65e-3 | 3.8e-4 / 7.8e-5 | 3.9e-4 / 3.6e-5 |

The waveform and the fed encoder pass everywhere. The waveform and spectrogram are
computed on the host, so CPU and CUDA give the same figures for them. The other misses
come from the reference, and they are recorded as a finding. The gate and `tolerances.json` are unchanged. The evidence
comes from upstream's own modules run in float64 on the same inputs:

- Spectrogram: torch's float32 STFT is up to 8.1e-3 from float64 (5.0e-4 on `v2-vocal`).
  The port's double FFT is within 1.7e-7 of float64 on every capture. The error sits in
  near-silent bins, where `log(x + 1e-5)` magnifies float32 rounding.
- Pre-encoder: one block-0 BatchNorm channel has running variance 8.5e-5 (scale 412), and
  outputs reach 2508, where one float32 ulp is 2.4e-4. Fed the same captured spectrogram,
  torch float32 is 6.7e-4 to 1.07e-3 from float64. The port is 6.9e-4 to 1.28e-3 on the
  CPU, and 1.8e-3 to 2.1e-3 on CUDA, whose direct kernel sums 1,152 terms in sequence.
- Chained rows: a 1e-5 change in the spectrogram moves the pre-encoder by 0.67. So every
  float32 implementation lands far from every other one. Torch's own float32 chain is
  0.03 to 10.7 from a float64 chain on the pre-encoder, and 2.8e-4 to 1.18 on the
  encoder.

What matters downstream is the tokens. Upstream's float32 decoder, fed the port's chained
encoder states (CPU or CUDA), decodes 104 of 104 streams equal to the reference on
`library-vocal`, `v2-instrumental` and `v2-vocal-stem`. On `v2-vocal` and `v2-silent`
it decodes 103 of 104; the stream that differs is segment 0, channel 5. A float64 torch
chain from the same audio differs on that same stream, so there the port agrees with
float64 rather than with the float32 reference. Fed from the captured pre-encoder, every
stream matches. The port's own decoder gives the same result; see the token rows below. The
checks are `_experiments/lead-sheet-port/yourmt3-f64-check.py` and
`yourmt3-token-check.py`, run from the upstream clone in the reference venv on a
`--yourmt3-dump` directory.

**Placement.** Both graphs place every node on the compute backend, with one split each:
35 nodes for the pre-encoder and 891 for the encoder, nothing on the CPU under CUDA.
The scheduler pins graph inputs to the CPU. Left there, the encoder's channel-token
permute and its cross-attention LayerNorm statistics followed them (6 splits), so the
inputs are allocated on the compute backend.

**Time.** For a 240 s, 48 kHz stereo file on an RTX 5090 with nothing else on the card,
the full front half takes 7.0 s, which is 118 segments in 15 batches. The parts are
model load 0.36 s, resample 0.05 s, spectrogram 0.25 s, pre-encoder 5.7 s and encoder
0.91 s. The peak is 1.7 GB of VRAM above idle. On 16 CPU threads, a 16 s clip takes
about 2.3 s in the pre-encoder and 1.8 s in the encoder. An im2col and strict SGEMM
pre-encoder would probably be several times faster (an estimate, not measured). It was
not built, because 7 s sits well inside the 300 s Prepare budget.

**Decoder.** `yourmt3/decoder.h` pairs the 26 latents into 13 channels and projects them
to 512 (one shared linear). Each T5 layer's cross-attention K and V are computed once per
batch. A step embeds one token per stream and adds the learned position. It then runs 8
T5 layers: RMS norm with eps 1e-6, unscaled attention over 6 heads of 64 against a KV
cache, and a gated tanh-GELU feed-forward. After the final norm it scales by 1/sqrt(512)
and applies the LM head. A full batch is 104 streams (8 segments by 13 channels). Greedy
decoding follows upstream's `task_cond_dec_generate`: BOS 0 for every stream, the prefill
token kept as it is, then PAD for a stream once it has emitted EOS. The batch stops when
every stream has emitted EOS, or at 256 tokens. The spike's numerics rules hold here too.
Every matmul is strict F32. On the CPU backend the GELU is built from basic ops, because
ggml-cpu's `ggml_gelu` reads an fp16 table.

**Events and notes.** `yourmt3/events.h` is integer work with float64 times, following
upstream's `event_codec.py`, `event2note.py` and `note2event.py`. Ids map to the mt3
codec's 596 events (PAD, EOS, UNK, 206 shifts, 128 pitches, 2 velocities, tie, 128
programs, 128 drums). Each segment has a tie section, listing notes still sounding from
the segment before, then timed events at 100 ticks per second. The start tick is
`round(start * 100)` with ties to even, as Python rounds. Per channel the segments are
merged in order. A note the previous segment left sounding, and that the next segment's
tie section does not carry, gets a note-off at the next segment's start time. Note events
then become notes: notes over 10 s are cut to 0.01 s, short and inverted notes are fixed,
and overlaps on one pitch and program are trimmed. Last, the 13 channels are mixed. Every
sort is stable, so equal keys keep upstream's order. Upstream counts decoding errors and
drops the offending event, and so does the port. The vocal is the non-drum program-100
notes. The drums are the drum notes.

**BPM.** MuLaCover's BPM is the tempo `librosa.beat.beat_track` returns at the source
sample rate. `chordnet/tempo.h` ports the part that sets it: `onset_strength` (power
STFT 2048/512, 128 Slaney mel bands to sr/2, `power_to_db` with top_db 80, positive
difference, median over bands) and `feature.tempo`. That second step builds an 8 s
autocorrelation tempogram, max-normalised per frame and averaged over time, scored as
`log1p(1e6 tg)` plus a log-normal prior at 120 BPM, with lags faster than 320 BPM excluded.
The beat positions are not ported: `beat_track` estimates the tempo before it tracks
beats and returns that estimate unchanged. An onset envelope with no positive value gives
0, as librosa does. librosa runs the STFT and mel stages in float32; the port runs them
in float64. On the reference clips and a four-minute song the envelopes differ by up to
1.1e-5, while the winning lag leads the runner-up by 0.066 to 0.29 in score. The BPM is
60 sr / (512 lag), so it is exact once the lag is.

**Lead sheet (`--lead-sheet`).** One audio file in, one JSON out (`--out`, default
`lead-sheet.json`). Everything is in raw seconds of the audio, with no snapping and no
rolls: the server quantises.

```
{"version": 1, "duration": s, "sample_rate": hz, "bpm": x, "bpm_rejection": null | reason,
 "notes": [{onset, offset, pitch, program, is_drum, velocity}], "vocal": [same, program 100],
 "vocal_rejection": null | reason, "drums": [same], "chords": [[label, onset, offset]]}
```

Upstream's two rejections are stated, not worked around. A BPM of 0 gives
`bpm_rejection` "Could not determine a positive BPM; provide bpm explicitly". An empty
program-100 selection gives `vocal_rejection` "Melody must contain at least one note.".
Both are upstream's own messages. The raw events stay as transcribed either way. The
Vocal-to-Ins fallback is the server's. YourMT3+ is released before ChordNet loads, as
upstream does. ChordNet runs as `--chords` does, on the CPU. Non-finite logits fail the run.

With `--beat-model` and `--abc-out` the same run writes the YuE2 ABC through
`midi_to_yue2_abc` on the Beat This! grid. Program 100 is the Vocal voice. Ins is the
busiest melodic instrument, using the MuScriptor rule (no drums, bass or vocal), or
`--abc-ins`. The chords are the template estimate by default. With `--abc-chordnet` they
are ChordNet's segments, each end snapped to the notation's subbeat grid, with the root
spelt for the key and an inversion's bass written as a note name. The server's lead-sheet
parser reads maj, min, 7, maj7, min7, dim, aug, sus2, sus4 and a slash bass. The ChordNet
qualities it cannot read are reduced to chord tones it can: 9, 11 and 13 to 7, maj9 to
maj7, min9 to min7, hdim7 and dim7 to dim, sus4(b7) to sus4. All 301 template labels,
in sharp and flat keys, pass the notation's `chord_symbol_to_abc`, and all 306 resulting
chord texts parse with the server's `abcLeadSheetEvents`. Without these options
`midi_to_yue2_abc` is unchanged: a MuScriptor transcription writes the same ABC, MIDI and
`beats.json` bytes as before.

**Decoder validation.** `--validate-yourmt3` adds these rows after the front-half rows,
per batch: pre-decoder (fed from the captured encoder), prefill and cached-step logits
(fed from the captured pre-decoder), and the token streams. Streams are exact up to EOS,
with the batch length shown. A fed run must also match the batch length. The rows then
cover the codec table against `event-vocabulary.json`; the merged notes, the program-100
vocal and the drums (fed from the captured tokens, chained from this run's own tokens),
exact with times within 1e-6 s; and the BPM against the manifest's `librosa_bpm`, within
1e-3. The 6d rules still hold. The capture writes the notes, both selections and the BPM
right after YourMT3, before either reference rejection, so once YourMT3 has run every one is
required. The token file is checked before use: integer ids inside the vocabulary, full
batches of 8 segments except the last, 13 channels and one stream length per batch. A
count that does not match the source audio fails the capture outright. A non-finite logit
at any decode step fails, even when the tokens come out unchanged. `--yourmt3-dump` also
writes the pre-decoder and both token sets.

Fed, every row passes on all five captures, on CUDA strict F32 and on the CPU. The worst
results are pre-decoder 6.7e-6, prefill logits 4.2e-4 and cached-step logits 3.4e-4. All
104 streams of every capture match. The codec table, merged notes, vocal and drums are
exact, and the BPM is exact everywhere, 0.0 on `library-vocal` included. Chained, CPU and
CUDA give the same tokens and notes. Every stream matches except one: on `v2-vocal` and
`v2-silent`, segment 0 channel 5 stops at EOS after 21 tokens, where the float32
reference adds two more chord pairs. Upstream's own model, run in float64 from the
captured waveform, gives the port's tokens on all 104 streams of both captures, so that
stream follows float64 and the row stays FAIL as a recorded finding. It removes 14
program-48 notes (two seven-note chords at 1.37 s and 1.73 s) from the merged notes. The
vocal and drums are unchanged. The chained pre-decoder and logit rows fail because the
chained encoder does (above). On a four-minute song, upstream's float32 transcriber and
the port agree on 2,892 of 2,901 notes, with all 282 vocal notes equal. The 15 that
differ are drum notes, which were not checked against float64. The scratch checks are
`f64_tokens.py` and `four_min_notes.py` in `_experiments/lead-sheet-port/scratch/`.

**Decoder placement.** The projection and cross-K/V graph is 69 nodes and the decoder
step 327 (391 on the CPU, with the composite GELU). Each has one split, with nothing off
CUDA0.

**Lead-sheet time.** On the same 240 s, 48 kHz song, RTX 5090, no Unreal, about 6 GB of
idle dev-stack models resident, two runs: model load 0.4 s; features 0.3 s; pre-encoder
6.9 s; encoder 1.0 s; decode 7.9 to 8.2 s (2,145 steps over 15 batches); events and merge
under 1 ms; BPM 1.0 s; ChordNet 10.1 to 10.3 s (CPU); Beat This! and ABC 0.6 s. That
totals 28.4 to 28.9 s, against the 300 s Prepare budget.

### ace-midi dettato

`ace-midi --dettato-model <dir>` is a native port of
[dettato](https://github.com/kobimusic/dettato) 2.0.0 by KobiMusic (Apache-2.0, code and
weights). `<dir>` holds upstream's four model folders as published, `dettato`,
`dettato-evidence`, `dettato-grouper` and `dettato-drums`, each with its `config.json` and
`model.safetensors`, loaded unmodified. It writes instrument-named tracks and a drum
track. The code is in `engine/src/dettato/`; upstream's `NOTICE` and the licence are
beside it.

```
ace-midi --dettato-model <dir> --transcribe <audio> [--out out.mid] [--jsonl] [--device cpu]
         [--dettato-no-repair]
ace-midi --dettato-model <dir> --dettato-fed <oracle capture> --dettato-capture <dir>
```

The stages follow upstream's pipeline: the transcriber, then the evidence repairer, then
the grouper on the 16 kHz audio, and the drum model on the source audio.
Audio is read at its own
rate, averaged to mono and resampled to 16 kHz with libsoxr's HQ setting, as upstream does
through python-soxr: `engine/vendor/soxr` holds libsoxr 0.1.3-14-ga66f3ee (LGPL-2.1), the
build python-soxr 1.0.0 bundles, compiled with its options. On the reference fixtures the
16 kHz input is byte-identical to upstream's. The grouping of a song can hang on single
rounding steps of that input, so nothing less than the same resampler holds the gates. Upstream's tuning estimate runs on that; a recording at least 10 cents off A440
with strength 0.12 or more is resampled onto A440 first, by the same soxr call, and every
note time is mapped back. The network sees 8 s windows every 2 s. Each window's harmonic log-frequency front
end (two STFTs, 2048 and 512 points) is computed on the host, then two GGML graphs run:
the stem (three convolutions as im2col plus a matmul) and the trunk (15 lane blocks,
axial attention across pitch and time, three bidirectional GRUs, two refine blocks and
the six heads). The window outputs are Hann-weighted and averaged per 20 ms frame in
upstream's order and precision, and the peak-picking decode gives two voices per key.

At load, BatchNorm folds into the neighbouring convolution except `stem.inorm` and
`up_norm`, which sit before zero-padded convolutions and stay as a scale and shift.
PitchMix is a 63-tap depthwise convolution along pitch with the residual folded into the
centre tap. Each GRU runs as an unrolled graph over the 200 trunk steps with both
directions in one matmul per step (a block-diagonal `W_hh`); the outputs are written
with `set_rows`. Every matmul carries `GGML_HINT_STRICT_F32`.

The evidence repairer ([Dettato repairer validation](#dettato-repairer-validation)) then
drops the notes it judges wrong, moves onsets and ends and adds missed notes, reading the
all-window maps and `hidden` tap. It is on by default, as upstream ships it;
`--dettato-no-repair` passes the transcriber's notes straight on, which is the pipeline the
reference captures used. Every note is then at least 30 ms long.

The grouper ([Dettato grouper validation](#dettato-grouper-validation)) reads the every-4 s
sub-run's maps and its `hidden` and `stem` taps at each note. It runs its network over
24 s windows every 12 s and decodes tracks, each named by one of 73 instruments.
Same-pitch notes within 30 ms in one track become one note, and the velocity is
upstream's `int(clip(20 + 107 * conf, 1, 127))`. Its graphs run on CUDA when that is the
compute backend and on the CPU otherwise: Vulkan's matmuls ignore the strict-F32 hint and
regroup notes. Metal is unmeasured, so it also takes the CPU. The drum model
([Dettato drum validation](#dettato-drum-validation)) runs on the CPU for sources recorded
at 40 kHz or more and adds a drum track when it finds hits. Tracks come out largest first,
with the drums last.

MIDI Studio and Cover Studio run it through `routes/midiStudio.ts`: `--dettato-model` takes the
shared `<models>/muscriptor` root, so the four registry entries (`muscriptorModel` ids
`dettato`, `dettato-evidence`, `dettato-grouper`, `dettato-drums`) install beside MuScriptor's
folders and one `POST /models/dettato/download` fetches all four. The weights are our unmodified
mirror at `scragnog/dettato` (Hugging Face), with upstream's `NOTICE`. `--jsonl` progress lines carry
`seconds` (audio done) beside `completed`/`total`; MIDI Studio's live frontier uses it when present
and falls back to MuScriptor's 5 s chunks. Model card: [dettato-model-card.md](dettato-model-card.md).
Only CUDA and the CPU were measured; Vulkan runs on NVIDIA cards, and AMD is untested on real hardware.

The MIDI holds one track per instrument and the drums on the drum channel. Programs are
upstream's General MIDI programs, except the string ensemble: dettato writes 44, which
becomes 48 (`string_ensemble`). With `--jsonl`, `note_start` lines carry `"instrument"`
(our instrument names, `program_<n>` for a program without one, `drums`) and `"velocity"`,
in onset order. Progress counts the transcriber's windows plus one step each for the
repairer, the grouper and the drums. Before those, after every trunk batch, `--jsonl` sends
`{"type":"provisional","pitch","time","end","velocity"}` lines: the transcriber's decode of
the frames every window has already covered, minus the last 0.5 s, which the next batch can
still change. Times are on the source's clock. They are a preview only: `note_start` and
`note_end` lines, the MIDI and every later stage are byte-identical to a run without them, and
MIDI Studio keeps them out of `events.jsonl`. The MIDI normally uses Dettato's note velocities.
Velocity and program overrides apply in the MIDI writer, after final note events are emitted.
The tempo, grid, `--export` and ABC options work as for MuScriptor.

`--dettato-capture <dir>` writes, in the layout of `tools/dettato-reference` captures, the
six maps, the every-4 s sub-run maps, the float16 `hidden` and `stem` taps, both note
lists, the grouper's note features and predictions, the groups, the tracks and the drum
router. `compare.py` scores such a capture against the oracle. `--dettato-fed <capture>`
runs only the transcriber, on that capture's 16 kHz input and tuning, and `--dettato-hidden`
also keeps the all-window `hidden` tap there.
`tools/dettato-reference/check_transcriber.py` scores those captures.

Measured 2026-11-25 against the eleven `tools/dettato-reference` fixtures, CPU and CUDA:

- Transcriber, fed and from the WAV: every oracle note matched (F1 1.0), median onset
  error under 0.001 ms, every offset within 20 ms. Fed maps are within 8.8e-6 of the
  oracle, maps from the WAV within 6.8e-6. The float16 taps differ by at most two float16
  steps, on about one element in a million. Vulkan on the 5090 is within 3e-3 on the maps,
  inside upstream's own CPU/CUDA spread.
- Grouper note features: bit-identical to the oracle's. Network in exact-PCEN mode: window
  probabilities within 8e-5 of upstream's exact-PCEN run, and every note in the same
  track.
- From the WAV with the repairer off, against the oracle on CUDA: ten fixtures keep 98.5
  to 100% of notes in the same track, and every large track keeps its name. t1 keeps
  80.7% (upstream's own CPU/CUDA spread there is 70.7%), the share any FFT but MKL's gives
  in PCEN. Drums: the same model on every fixture, every hit matched.
- With the repairer on, against upstream's full pipeline on the jazz trio: 61 notes
  dropped and 3 inserted, as upstream, every note in the same track.

On the RTX 5090 with nothing else on the card, a 90 s song takes about 21 s. The
transcriber takes 4.2 s (front end 0.1 s, stem 0.47 s, trunk 3.0 s), the repairer 0.3 s,
the grouper 0.5 s, and the drums, on the CPU, 15 s. Threads barely help the drums: 18 s
on 4 threads, 16 s on 32. A 610 s song takes 142 s, 103 s of it drums, and needs 11.7 GB
of host memory while the three float16 taps are alive (about 10 MB per second of audio).
Upstream keeps the same three buffers. After the grouper's gather they are freed, and
the drums then add about 1.1 GB. With `--dettato-skip-gru` (profiling only: the GRUs
become identities) the transcriber's GRUs measure 10 to 12% of its time. The CPU backend
takes about 2 minutes for the transcriber and 2.2 s for the grouper. `--dettato-batch`
(windows per trunk graph, default 8) barely moves the time; the trunk is compute-bound,
not launch-bound.

## HeartMuLa

`heartmula/pipeline.h` runs tags and lyrics through the global language model and
local decoder, then decodes eight RVQ codes per frame through HeartCodec's flow
model and scalar waveform decoder. Output is stereo 48 kHz. Duration is capped
at 240 seconds, or 3000 frames at 12.5 Hz; EOS can finish earlier. A sampled code
8192 is reserved, outside the codec's 0..8191 range. The pipeline returns
`bad_codes` before retaining that frame, including for `codes_only` requests.
EOS tokens at 8193 or above still end generation normally.

The tokenizer, global/local LM pair, RVQ, flow and waveform decoder are separate
GGUF components. Discovery checks their metadata and dependencies; the LM pair
must share a base fingerprint. LoRA targets the global LM. The codec encoder
components are available for audio encoding but are not loaded for text generation.
See [the component and HTTP contract](../../engine/docs/HEARTMULA_CONTRACT.md).

LM and codec run in separate phases, with admission against free device memory
before each load and cancellation checks throughout. Without keep-loaded, each
phase unloads the other and completion frees both. Requested prompt and duration
determine the KV allocation. CUDA admission uses NVML where available, matching
the selected device by PCI identity, with a GGML fallback.

`heartmula/server.h` registers `/heartmula/*` after the shared job system and the
MM3/YuE2 unload handlers. `engine/verify-hooks.ps1` checks both this include and
the `heartmula_register_routes()` call. Synth jobs use the shared worker and
`/job` polling. `heartmula-generate` exercises the same pipeline from JSON;
`node tools/engine-smoke.mjs` includes a fixed-seed HeartMuLa render when its
models are installed.

### MuLaCover cover model

MuLaCover is the HeartMuLa 3B/300M stack fine-tuned for covers from a lead sheet.
Its weights are CC BY-NC 4.0 with a non-commercial model licence, and so are its
outputs. `engine/tools/convert-mulacover.py` converts the checkpoint into
`heartmula-mulacover-global-BF16.gguf` and `heartmula-mulacover-local-BF16.gguf`,
using the HeartMuLa component contract with the variant `MuLaCover`. Discovery and
the LM loader therefore treat it as one more variant. Tensors with two or more
dimensions stay BF16 bit for bit, and 1-D tensors widen to F32, so no value
changes. Nothing in the checkpoint is dropped. The converter takes the installed
`heartmula-tokenizer.gguf` and `heartcodec-rvq-F32.gguf` as dependencies, and
refuses unless the tokenizer is identical and the RVQ came from the HeartCodec
checkpoint MuLaCover pins.

The global file also holds the cover modules of backbone layers 20 to 27 (upstream
`peft_layers`; these are full modules, not LoRA factors). Each layer has a
symbolic adaptor for the melody, drum and chord rolls, gated adaptive cross
attention and a tag MLP. The file also has `qwen_linear` for the style slot.
`heartmula_cover_load` (`heartmula/model.h`) checks every one of these tensors'
names, shapes and types from the header before it allocates anything, and names
the first bad tensor. `heartmula_load_lm` loads them whenever the variant is
MuLaCover.

The style condition comes from Qwen3-Embedding-0.6B through the ACE text encoder
(`qwen3_style_vector` in `qwen3-enc.h`). The input is the lowercased, trimmed tag
line with no chat template, ending in the EOS token that upstream's tokenizer
also adds. The function pools the last hidden row, applies an L2 norm in float,
and refuses more than 8192 tokens. The parity reference is FP32, upstream's
default for this model: with the BF16 text encoder the vector is within 1e-3 of it.
The Q8_0 encoder is about 6e-3 away. Both registry files are tensor-identical to the
pinned Qwen checkpoint (the Q8_0 one after re-quantisation).

The conditioning path is split between two files. `heartmula/mulacover.h` builds
the prompt: tags, a style slot, a MuQ slot, then the lyrics, with upstream's
special ids. It also runs the context graph once per request. The input is four
rows on the source's sixteenth-note grid: the melody roll (onset and sustain per
pitch, 256 wide), the drum roll (128), the chord chroma (12) and a padding mask,
at most 5000 steps. Key positions are the row index, with no BPM scaling. Each
cover layer's adaptor projects the rolls to 24 wide each, fuses them to 512 and
runs two bidirectional Llama layers, then projects to 3072. Layer N's context is
the running sum of adaptor outputs 20 to N. The graph writes every layer's roped
cross-attention and gate keys and values into an F16 cache, which is about 940 MiB
at 5000 steps with CFG. `heartmula/lm-graph.h` note G adds the per-step half while
a cover is bound. Before each adapted layer, a tag MLP scales and shifts the hidden
state from the style vector. After the layer, gated cross attention (8 heads x 384,
gate one head x 12) reads that cache, with queries at the backbone positions. The
style slot gets `qwen_linear` of the style vector. On the unconditioned CFG row the
rolls and the tag-MLP input are all -1, and both slots take the unconditional
embedding. Without a bound cover the graph is the plain HeartMuLa graph.

`mulacover-check` checks this path against the five 2c capture cases, comparing
every captured key. Token ids, rolls, CFG rows, masks and positions match exactly.
Teacher-forced codes all fall inside the engine's top-250. The captures ran torch
under BF16 autocast, and torch itself in FP32 misses them by as much as the engine
does. So the float tensors are gated against the same run in torch FP32:
`fp32_ref.py`, beside the capture script, writes it to each case's `fp32/`
folder, and a case without one fails. The engine must stay within twice torch's
own FP32-to-BF16 drift on every float tensor, in relative L2 and in max abs. On
logits it must also flip no more argmaxes than torch BF16 does, and only on
near-ties. At the fed codes, its cross-entropy may sit no further from FP32's
than torch BF16's does. These are the rules `heartmula-probe` uses for the plain
model. The original rules are still evaluated and shown per key. A manifest that is
unreadable, has fewer than 98 keys or lacks a key the engine produces fails the
case.

One row of the checker fails by design. On `synthetic-drums-cfg1.5`, the raw
`s1.codebook1.logits` of the conditioned row flips one argmax against torch FP32:
FP32 puts code 1064 at 18.4688 and code 3666 at 18.4625, 0.0063 apart. The engine's
error on that key is 0.036, so it cannot resolve the gap, and the per-key near-tie
test passes. Torch BF16 scores no flip only because both values round to the same
BF16 number (18.5) and argmax takes the lower index, so the per-case flip count reads
1 against 0. The guided logits, which sampling uses, agree with FP32. This row is an
accepted exception and `mulacover-check` still exits 1 on that case; the gate stays
per case, and any other failing row is a real finding.

`POST /heartmula/cover` (`heartmula/server.h`, request and limits in the
[HeartMuLa contract](../../engine/docs/HEARTMULA_CONTRACT.md)) runs a cover through
the synth job path: the server sends the rolls Cover Studio builds from the approved
score, the four-field tag line and the sectioned lyrics. The job encodes the tags with
the BF16 Qwen3 embedding, frees it, binds the rolls after the KV reserve and samples
with upstream's defaults (CFG 1.5, temperature 1.0, top-k 250). Admission counts
the context cache on top of the KV. The engine allows up to 300 s (3750 frames).
The Node wrapper sets `duration_s` to the unpadded sheet length, calculated as
sixteenth-note rows times 15 divided by BPM, clamped to 1 through 300 s. A shorter
caller duration wins, and audio EOS can end the song earlier. The cover workflow
result stores the roll row count and BPM instead of the full arrays; the audio
queue retains those arrays for generation. MuLaCover is not a
plain-synth variant: `/heartmula/synth` and `select-model` refuse it, and
`/heartmula/models` leaves it out of `variants`.

## Startup checks and model validation

Before accepting requests, `ace-server` runs a small F32 scale graph directly on
the device selected by the model loaders, including a `GGML_BACKEND` override.
It checks the returned values and exits with a diagnostic if initialization,
allocation, kernel execution or validation fails. The `[Backend self-test]` line
reports the kernel check's elapsed time. `--backend-check` runs the same probe
and adds `kernel_ok` to its JSON report.

A failed HTTP bind exits nonzero after worker cleanup. Windows sockets use
`SO_EXCLUSIVEADDRUSE` so a second engine cannot listen on the same address and
port. The Node launcher retries an unexpected nonzero exit up to its existing
three-crash limit within 30 seconds.

DiT GGUF and safetensors configurations must declare 1 to 32 layers. The GGUF
reader checks the unsigned count before narrowing it. The LM loader accepts 1
to 64 layers. Both DiT configuration readers enforce the bound before
tensor-count arithmetic or array indexing.

The server drains captured stderr on `exit()` as well as normal scope exit,
preserving fatal loader messages. Every Windows engine executable, including
optional test targets, embeds the UTF-8 active-code-page and long-path manifest.
Filesystem wrappers that explicitly convert UTF-8 to UTF-16 keep their existing
behavior.

## VAE graph memory

ACE-Step VAE encoding and decoding measure each new graph's backend buffers
before allocation. If memory is insufficient or allocation fails, the full pass
restarts with smaller tiles, down to 64 latent frames. A failure at the smallest
tile reports insufficient memory. Compute failures and cancellation do not retry.
A graph that fits keeps the existing untiled math. Tiling can introduce small
differences at seams. Internal probes can set `VAEEncoder::graph_budget` or
`VAEGGML::graph_budget` to a per-backend byte limit; zero uses device memory.
Measurements use a separate scheduler and disposable graph metadata, because
GGML's reservation query rewrites graph edges and allocator bookkeeping.

## Timbre references and numerical failures

The experimental ACE request field `timbre_reference_window` defaults to `false`.
When enabled, references shorter than 30 seconds repeat to at least 30 seconds.
The encoder input joins the centre 10 seconds of each third, giving 750 latent
frames. Fixed centres make the selection reproducible. The Python reference
chooses a random segment within each third instead.

Raw audio is windowed before VAE encoding. Pre-encoded timbre latents are
windowed after loading, so Node keeps caching the whole-file VAE result in
both modes. The engine makes a separate feature buffer for each request;
the cache never contains windowed features or rendered output. The Node
generation parameter is `timbreReferenceWindow`; there is no UI control yet.

`timbre_reference_strength` (default 1, clamped to 0 to 1) scales how far the
reference moves the condition encoder's single timbre token from the token it
gives for no reference: `token = none + k * (ref - none)`, where `none` comes
from the same silence frame the no-reference path feeds the timbre encoder.
`ops_encode_text` (`pipeline-synth-ops.cpp`) computes `none` with one extra
condition-encoder pass and blends the token in the main, non-cover and
negative-prompt encodings, so the GGML and TensorRT DiT paths both see it. At
exactly 1 the blend is skipped and the render is bit-identical to a build
without the field. At 0 the reference is dropped before encoding, so the render
matches no reference bit for bit. The dial does not touch the reference latents,
so it stays out of Node's latent cache key. Extrapolating the token past 1 was
tried and rejected: the render moved away from the reference instead of further
towards it, and the XL models clipped. A stronger pull would need guidance on
the reference inside the DiT loop, at the cost of an extra DiT pass per
evaluation. The Node parameter is `timbreReferenceStrength`, sent only with a
timbre reference and only when it is not 1.

All synthesis backends reject NaN or infinity in decoded PCM before encoding a
successful result. The shared `synth-finite.h` check logs
`[Synth-Finite] <stage>: N non-finite values out of M`; the Node job failure
includes that stage and count. MM3 checks both vocoder paths, YuE2 checks full
and tiled VAE output plus the final plugin result, HeartMuLa checks codec output,
and SA3 checks native and plugin decoding. SA3 never falls back to native decode
after a plugin callback returns invalid PCM. Finite samples are read without
modification. `engine/tests/test-synth-finite.py` probes decoder assembly on the
CPU with injected graph output, without model weights.

SA3 returns the finite-check diagnostic in the HTTP 500 JSON `error` field for
both `/sa3-synth` and `/sa3-refine`. The Node job reads the response body, so its
stage and count do not depend on when stderr arrives.
`engine/tests/test-sa3-finite-error.cpp` checks native decode, a swallowed Lua
decode failure, invalid plugin output and finite recovery through the real SA3
orchestration with a CPU graph double.

ACE synthesis also rejects NaN or infinity in DiT output, after latent shift and
rescale, and after native, plugin and PP-VAE decodes. It reports the stage
and number of invalid values instead of letting the WAV writer replace them
with silence. Node preserves the `[Synth-Finite]` diagnostic in the failed
generation's error through the engine log subscription.

WAV input (reference audio, `/understand`, training preparation) goes through
`read_wav_buf` in `engine/src/wav.h`. It reads 16, 24 and 32-bit integer PCM
and 32-bit float, with a classic or `WAVE_FORMAT_EXTENSIBLE` header, mono or
stereo, at any rate. Anything else (8-bit PCM, 64-bit float) is refused with
`[WAV] Unsupported: format=… bits=…`. `engine/tests/test-wav-read.cpp`
(`wav-read-test`, built with `-DBUILD_TESTING=ON`) covers every accepted
layout and both refusals.

## How ace-server is organised

One process, one port, one GPU worker thread. `POST /lm`, `/synth`, `/understand`,
`/vae`, `/codes-decode`, `/warm`, `/mm3/synth`, `/mm3/refine` and `/yue2/synth` create a job, push
it onto a FIFO queue and return `{"id":"..."}` straight away. Clients poll
`GET /job?id=` and fetch the result with `GET /job?id=&result=1`. ACE-Step, MM3 and
YuE2 jobs share that queue, so they never run on the GPU at the same time. The job
table keeps 32 entries and evicts the oldest finished ones first.

`POST /sa3-synth`, `/sa3-refine`, `/pp-vae-reencode` and `/yue2/align` answer in the
same request, but `on_worker()` in `hot-step-server.cpp` runs their body on the worker
thread while the HTTP thread waits. Every module shares one GGML backend, and two threads
computing on it at once abort the Metal driver or corrupt the model store (GH #226).
These routes therefore queue behind whatever job is running: a call made during a
long YuE2 batch waits for the whole batch, so a direct engine client needs a timeout
long enough to cover that wait. The MM3 bring-up endpoints, `POST /mm3/imatrix` and
`POST /yue2/imatrix` are not wrapped yet and still compute on their HTTP thread.

Metal reports a failed command buffer only at the next synchronize, and from then on
refuses every `graph_compute` until the backend is recreated (GH #242). `backend_healthy()`
in `backend.h` synchronizes the shared backend and runs a one-element graph. `/yue2/align`
calls it after the MMS_FA forward and answers 500 `MMS_FA compute failed on the GPU backend
(device error)`; it only try-locks the YuE2 job locks, so while the NAR lane renders it logs
`probe skipped` instead. A YuE2 job calls it again before the AR prefill. When the backend
is unhealthy the job drains the NAR lane, unloads YuE2 and reloads on a fresh backend. That
works only when YuE2 held the last backend ref: if another model still holds one, the job
fails with `GPU backend in error state, unload models to recover`, and unloading the other
models clears it. Under the default one-module policy the backend usually reaches zero refs
between jobs anyway, so the recovery matters mostly with `--keep-loaded`. The probe covers
the shared backend only, not the NAR lane's own `backend_nar`.

`POST /sa3-synth` and `/sa3-refine` cancel by connection: when the client closes it,
both SA3 sampling loops stop before the next step, and a full-loop Lua solver sees
`on_step` return true. `aceClient` then awaits `GET /worker-drain`, a no-op on the
worker, so Node releases the lane only after the engine has stopped. Limits: a Lua
`sample()` that ignores `on_step`'s return runs to its last step, and model load,
encode and decode are not checked; the drain waits for them.

Models are discovered by scanning `--models` at startup. ACE-Step files are
classified by their GGUF `general.architecture` into LM, text encoder, DiT and VAE
buckets (`model-registry.h`). MM3 looks in `<models>/mm3/` and then `<models>/`;
YuE2 looks in `<models>/yue2/` and then `<models>/`. The server still boots when only
MM3, YuE2 or SA3 weights are present (`hot-step-families.h`); the ACE-Step endpoints then
answer 501.

GPU residency is owned by `model-store.h`. The default policy keeps at most one
module in VRAM at a time. `--keep-loaded`, or `?keep_loaded=1` on `/lm`, `/synth` or
`/warm`, switches to keeping everything resident. `POST /models/restore-policy` undoes
the per-request switch; it refuses when `--keep-loaded` came from the command line.

## Multi-GPU workers (experimental)

`ACESTEPCPP_WORKER_GPUS` (see [Configuration](config.md)) starts one `ace-server` per listed
CUDA card, each pinned by UUID. The server binds each job's engine calls to one worker, so the
backends hosted by `ace-server` reach the same worker's port without a client argument. The
worker table and status are in `server/src/services/engineWorkers.ts`; `GET
/api/settings/engine-workers` serves the status. A worker restarts only while idle. Each
engine stays one process, one port, one GPU worker thread, so each model must fit in one
card. Server-side model caches and model-change routes still target `w0`. With two or more workers,
jobs are dispatched in parallel, one per worker; training, post-processing and previews hold every worker. Real card affinity has not been verified on a dual-GPU machine.

## Pipelines

### ACE-Step 1.5: LM, DiT, VAE

```
/lm         caption (+ lyrics, metadata)
              -> Qwen3 5 Hz LM (pipeline-lm.cpp, qwen3-lm.h)
                 phase 1: CoT metadata and lyrics, FSM-constrained (metadata-fsm.h)
                 phase 2: audio codes (5 Hz FSQ tokens)
              -> enriched request JSON

/synth      request JSON (+ source / reference audio or latents)
              -> text encoder (qwen3-enc.h)
              -> condition encoder (cond-enc.h; for an ONNX DiT, loaded from the
                 safetensors XL DiT folder the graph was exported from)
              -> FSQ detokenizer: codes -> 25 Hz source latents (fsq-detok.h)
              -> DiT flow matching (dit.h, dit-graph.h) driven by hot-step-sampler.h
                 or, for an ONNX DiT, hot-step-sampler-trt.h + dit-trt.h
              -> VAE decode (vae.h)
              -> optional LRC alignment (lrc-alignment.h), denoiser, PP-VAE
              -> MP3 or WAV, 48 kHz stereo

/understand audio -> VAE encode -> FSQ tokenize (fsq-tok.h) -> LM understand prompt
              -> caption, lyrics, metadata (pipeline-understand.cpp)
```

`pipeline-synth-ops.cpp` holds the per-request steps (resolve params, build schedule,
build context, run DiT, decode). Task routing (text2music, cover, repaint, lego,
extract, complete) is described in the
[generation modes reference](../../engine/docs/ARCHITECTURE.md#generation-modes).

Repaint and lego splice the source back outside the region, both in latent space
before decode and in the waveform after it. The upstream sync dropped the seam
controls the pre-sync engine derived from `repaint_strength`; they are back as the
opt-in request keys `repaint_injection_ratio` and `repaint_crossfade_frames`.
`ops_build_context` then fills `SynthState::repaint_src` (source latents padded with
silence) for `sampler_repaint_inject` and `sampler_repaint_blend`
(`sampler-repaint.h`), and both splices start outside the crossfade band. Without
the keys `repaint_src` stays empty and the hard splice at the region edge is
unchanged. Song Builder (`songBuilder/sectionOps.ts`) and the Repaint Layer workflow
(`workflows/repaintLayerWorkflow.ts`) send them; the TRT sampler ignores them.

On Metal, the matrix-matrix kernel (used when a matmul has more than 8 columns, so
on every prefill) stages its f32 input as half. The 1.7B LM's SwiGLU output goes past
half's 65504, which would make `down_proj` return inf and fill the KV cache with NaN.
`qwen3_build_mlp` therefore takes a `down_scale`: `qw3lm_init_backend` sets it to 1/16
on Metal and to 1 everywhere else, and the MLP scales the `down_proj` input by it and
divides the output by it again. The ACE LM trainer's layer (`lm_train_layer`) applies
the same scale through `g_lm_train_down_scale`, set from the loaded LM. If a prefill
still produces non-finite logits,
`pipeline-lm.cpp` logs `[LM] ERROR: prefill logits are not finite`. On the server
side, a `/lm` result that comes back without audio codes fails the generation with
"LM planner returned no audio codes" (`services/backends/ace/generate.ts`) instead of
rendering from the caption alone.

### MiniMax-Music3: planner LM, then DiT renderer

```
caption + lyrics -> prompt assembly and caption cleaning (mm3-request.h)
  -> tokenizer (mm3-tokenizer.h)
  -> AR planning loop (mm3-ar-loop.h): global LM (mm3-lm-graph.h) emits one semantic
     code per 25 fps frame; the RVQ depth decoder (mm3-depth-graph.h) adds 7 acoustic
     codebooks per frame -> frame hiddens
  -> per 200-frame window, 100-frame hop by default, `flow_hop_frames` up to 160 (mm3-pipeline.h):
       condition encoder (mm3-cond-graph.h)
       flow DiT, Euler (mm3-dit-graph.h), or the TensorRT DiT (mm3-dit-trt.h)
       vocoder (mm3-vocoder-graph.h), 44.1 kHz
  -> overlap stitch -> WAV
```

The stitch places window k at latent column `round(k * hop * 3.4453125)`, so the
advance between windows is 344 or 345 latents at the default hop. The reference
advances a fixed 345, which runs the audio about 128 ms behind the plan by 100 s
and repeats a source column every other window at `a2a_strength` 1. Renders of
one or two windows are unchanged. `ace-train mm3-launder` keeps the fixed advance
(`MM3GenRequest::reference_stitch`), because the RVQ encoder's frame timeline
assumes it.

`mm3-model.h` owns loading and residency; the weights come as five role files
(`mm3-{lm,depth,cond,dit,voc}-<quant>.gguf`) and older `mm3-synth-*` bundles still
load. `mm3-plugins.h` lets the same Lua solvers, schedulers and guidance run on the
MM3 flow stage. `mm3-ar-cache.h` and `mm3-hiddens-file.h` cache the planner output
so a re-render can skip stage 1. When both code streams are forced (a full plank,
hard pin), the planning loop is skipped too: `mm3_lm_replay_frames` re-derives the
LM hiddens as a chunked teacher-forced prefill and `mm3_depth_replay_run` the seven
depth hiddens as one 8-token forward per frame, in batches of 128 frames. The result
matches the frame loop to rounding, not to the bit; `MM3_FORCED_REPLAY=0` runs the
loop instead. With `forced_continue` the forced span ends at the last pinned code
(a code `>= 0`; trailing `-1` frames are free), and the loop then samples on with EOS
allowed up to `duration`. The request is refused when the cap leaves no free frame
after that last pin. Without the flag, EOS stays masked across the whole forced
array, so its length is the song's length. Deeper notes, including the trap list,
are in `.claude/skills/mm3-backend/SKILL.md`.

### MM3 latent refiner: audio in, audio out

An optional post-process stage, `POST /mm3/refine`, runs the terminusresearch
minimax-music3-latent-refiner v0.10 on any finished render, not only MM3's. It is the
package's `MiniMaxMusic3RefinerPipeline` plus the loudness convention of the runner we
validated it with. Request and wire contract: [engine/docs/ARCHITECTURE.md](../../engine/docs/ARCHITECTURE.md#mm3-latent-refiner-request-post-mm3refine).

```
audio (any rate, mono or stereo) -> 44.1 kHz stereo, zero-padded to the 512-sample DAV hop
  -> windows (30 s, 2 s overlap by default; window 0 = the whole clip as one sequence)
  -> DAV encoder (mm3-dav-encode.h)               audio -> latents [128, L], 86.13 Hz
  -> MERT-v1-95M (mm3-refiner-mert.h)             13 hidden states, resampled to L frames
  -> refiner DiT bridge (mm3-refiner-dit.h)       32 deterministic Euler steps from the input latents
  -> linear-fade overlap stitch (mm3-refiner.h)
  -> DAV decoder (mm3-vocoder-graph.h)            latents -> 44.1 kHz stereo
  -> trim, match the input's integrated loudness, clip, back to the input rate, mix
```

`mm3-refiner.h` holds the pipeline (`mm3_refiner_run`), the window plan, the overlap-add and a
port of pyloudnorm's K-weighted integrated loudness; `mm3-refiner-job.h` is the route and job.
Windowing, hop rounding (python's half-to-even `round`), the `torch.linspace` fades and the
trim follow `pipeline.py` exactly. `mix` blends in the audio domain after the loudness match,
and `mix=0` returns the input untouched without loading anything (the route answers it
without queueing). A mono source (identical channels) comes back mono: the refiner is not
channel-symmetric, so its two outputs differ slightly.

**Residency.** All five modules go through `ModelStore` (`MODEL_MM3_ENC`,
`MODEL_MM3_REFINER_MERT`, `MODEL_MM3_REFINER_CLAP`, `MODEL_MM3_REFINER_DIT`,
`MODEL_MM3_REFINER_VOC`; labels `MM3-DAV-Enc`, `MM3-Refiner-MERT`, `MM3-Refiner-CLAP`,
`MM3-Refiner-DiT`, `MM3-Refiner-Voc`). Under `EVICT_STRICT` only one GPU module is resident, so
the run is phased: every window is encoded, then every window gets its MERT states, then its
CLAP style vector, then every window is bridged, then the stitched latents are decoded. Each module is required once and released before the next (RAII handles, so success,
error and cancel all unload; under keep-loaded they stay for the next job). Conditioning stays on
the host between phases: about 100 MB per 30 s window of MERT states, freed as each window's
bridge finishes. The decoder is `Mm3RefVoc`, the `voc.*` tensors loaded on their own with their
own graph state, so the 12 to 23 GB MM3 model need not be warm. All five files are opened
before any module loads (four when the style override below is set), so a missing or unreadable file fails fast and names its role.

**Precision.** The DAV encoder (`strict_f32`, set by the store; training leaves it off) and MERT
run their GEMMs with `GGML_HINT_STRICT_F32`: on ggml-cuda's default TF32 the DAV latents and
MERT states miss the frozen parity gates. The refiner DiT and the decoder run on the default.

**Cost.** A 30 s window peaks at about 2.3 GB of VRAM beyond the idle baseline, the DiT's dense
attention being most of it. The DiT attends over 2L tokens, so memory grows with the square of
the sequence L: 60 s peaks at about 6.3 GB. L is the whole clip in direct mode (`window=0`), the
window in windowed mode, or the clip when it is shorter than the window; it is limited to 5168
frames (60 s) in every case, answered with 413 before anything queues. Measured on an RTX 5090 with the GPU idle and all four modules cold-loaded
(F32 refiner and MERT, F16 encoder and decoder): a 34 s clip at 32 steps takes 6.5 s, a 60 s clip
(three windows) 8.9 s; the bridge is about two thirds of that.

**Style vector.** The DiT takes a 512-d CLAP vector per window, made by the CLAP audio tower
(`mm3-refiner-clap.h`, `mm3-refiner-clap-*.gguf`): channel mean, centre crop of at most 10 s,
48 kHz, mel, HTSAT, projection, L2 norm, as `pipeline.py` does. `mm3_refiner_run` computes all
windows' vectors in one CLAP phase after MERT (reported as `refine_condition`) and keeps them on
the host. A missing CLAP file answers 501 like any other pack file; nothing falls back to zeros
or a constant. For testing, `HOTSTEP_MM3_REFINE_TEST_STYLE=<raw float32 file of 512 values>`
supplies one vector for every window instead (`mm3_refiner_style_override()`; the CLAP file is
then not needed); the probe passes the torch fixtures' vectors per window through the same
`Mm3StyleFn`.

**Checks.** `mm3-refiner-probe` (`engine/tools/mm3-refiner-probe.cpp`) runs the whole pipeline
against the torch fixtures (window starts, overlap weights, DAV latents, stitched latents, raw and
final audio, loudness gain) and the behaviour tests; `tools/mm3-refiner/check-integration.ps1`
runs it for steps 1, 8 and 32 on all twelve clips, then drives `POST /mm3/refine` on throwaway
engines (400, 413, 501, bypass, phases, cancel, FIFO, 48 kHz, mono, VRAM growth, and the ten
native clips end to end with the real CLAP style against the torch `final.wav`). It needs the
ignored fixtures from `tools/mm3-refiner/README.md` and a `tools/mm3-refiner/artifacts/models/mm3/`
folder holding `mm3-refiner-refiner-f32`, `mm3-refiner-mert-f32`, `mm3-refiner-clap-f32`,
`mm3-enc-f16` and `mm3-voc-f16`.

Two header quirks: `mm3-refiner.h` hides the `MM3_DIT_MAX_NODES` macro of `mm3-dit-graph.h`
while it reads `mm3-refiner-dit.h`, which declares a constant of that name; and
`mm3-refiner-job.h` has its own error helper because `json_error()` is defined after its
include point in `hot-step-server.cpp`.

### YuE2: plan, compose, render

YuE2 accepts an empty style, including in each entry of a batched request. A request
with `codec_ids` and no ABC skips score planning even when CoT is enabled. Uploaded
continuations use `continue_codec_ids: true` with CoT off. Node captures the source URL
and section in `yue2Continuation`, tokenizes through the existing cached `yue2-guide`
path, and slices the best raw code per frame at 25 Hz. Prefix jobs do not coalesce with
other jobs and use a single song, preserving their own seed and variation noise seeds.

```
style + lyrics (+ optional ABC) -> tokenizer and prompt assembly (yue2-tokenizer.h)
  -> plan stage: ABC lead sheet, only when cot is "melody" or "full"
     (server wait: inactivity timeout 5 min on phase/phase_step/adapter_progress, 60 min cap; on
     timeout or cancel the job is cancelled and confirmed terminal, 30 s grace, before any fallback)
  -> semantic stage: the AR "composer" (yue2-lm-graph.h) samples codec ids, up to
     semantic_max_tokens (checkpoint 9000, request at most 22500), shortened to fit the
     prompt in the 24576-token context
  -> NAR stage: mixture-of-transformers flow matching with a midpoint ODE solver
     (yue2-nar-graph.h), optionally chunked (nar_chunk_frames)
  -> Oobleck VAE decode, "standard", "legacy", "rs-x3", "rs-x3-v2", "rs-x3-v3.1", "rs-x3-v3.2" or local "dec2x" variant (yue2-vae-graph.h)
  -> stitch; a track that peaks past full scale is scaled to -0.3 dBFS (yue2_peak_scale)
  -> 16-bit WAV (yue2-pipeline.h, yue2-job.h)
```

Each AR stage samples from a window of lm_head rows: the plan from ids 0 to 151848, the
semantic stage from `MUSIC_END` (151852) through the 32768 codec ids. The window's first id
is the sampler's base: a drawn row index plus the base is the token id. A ConvRot head,
and any head under imatrix collection, is never sliced, so its logits cover the whole
vocabulary from id 0 and its base must be 0. `yue2_ar_set_head()` (`yue2-lm-graph.h`) is the
only place a stage sets its window, and it enforces that. Before it did (GH #367), ConvRot
drew codec ids from text-token logits and every semantic draw ran to its cap. A semantic
draw outside the codec range, which includes the sampler's index-0 fallback for a row with
no survivors on a full head, ends the stream as `MUSIC_END` (`yue2_semantic_draw_id`,
checked by `yue2-semantic-draw-test`).

`codec_ids` on a `/yue2/synth` request supplies the composer's codec stream (raw ids,
0..32767), which is prefilled instead of sampled. With `continue_codec_ids: true` the
stream is treated as a prefix: it is prefilled under the unchanged prompt and score,
then the composer keeps sampling from frame `codec_ids.length`. Use it to keep a
render's codecs up to a section boundary and recompose the rest. The frame clock, caps,
`min_tokens` and the repetition window carry on from the prefix. Under guidance
(`cfg_scale` other than 1) the negative set is prefilled with the same prefix, because the
decode feeds both sets each sampled frame. The request accepts one to four songs
with a shared prefix and no `semantic_retries`, and the prefix must stay under both
the context and the stage cap. Each `songs` entry can supply its own explicit seed.
Matching prompts share the prefix prefill by copying KV rows and logits, including
the negative CFG rows; scheduled lyrics replay the prefix as a batch. Every row's
output must begin with the exact prefix, or the whole job fails. Reproduction by
seed requires the same batch width.

`cfg_lyrics` on the request turns on dual guidance for the music tokens (negative or
equal to `cfg_scale` keeps the two-set blend). Each song then gets a third set,
`lyr_set`, prefilled with the prompt built with empty lyrics, and the row mixes
`U + cfg_scale * (S - U) + cfg_lyrics * (C - S)` through BF16 like the single blend
(`yue2_cfg_blend_dual_into`). The score stage is unguided as before. The engine refuses
`cfg_lyrics` together with `lyric_schedule` or the `cfg_min_p` / `cfg_logprob` /
`cfg_rescale` refinements; the server leaves those out when Lyrics CFG is set.
A lyric schedule also runs under guidance: the negative prompt hides the same score lines
at the same times (`yue2-lyric-schedule.h`), though the server's Lyric Timing still skips
itself at a CFG other than 1. The stage fails if the output does not begin with the exact
prefix. The NAR and VAE then render the whole stream again, prefix included, unless
`render_from_frame` starts them later. Prefix noise is the same for the same
`noise_seed`, but the NAR attends both ways across its chunk, so the prefix audio is
close to the original render without being identical. Render the whole song for
anything kept; do not splice old prefix audio onto the new suffix.

`render_from_frame` is what keeps late section takes cheap. Each NAR chunk attends
over the prompt and its own frames only (`yue2_seal_chunks`), so starting the chunks
at a later frame drops no context the NAR reads; the composer still prefills the
whole prefix. The VAE decodes the same window, and each track reports it as
`audio_from`. The window's audio is a slightly different render of the same codes
than a full render, because the chunk edges and the peak normalisation move with
it. On a 3.5-minute build a take went from 22.6 s to 7.7 s.
Every finished track in the `/job` status `tracks` array carries its `semantic_ids`, and
the server saves them beside the WAV as `<song>.semantic.json`, with the request that made
them as `<song>.yue2-request.json`, so a later request can resume the stream. Add
`preview_max_frames` to stop the composer at a section's end.
`yue2-probe --continue-check <request.json>` checks prefix identity, cancellation and
the context cap on any backend.

NAR plugins and plan conditioning. On a `/yue2/synth` request, `infer_method` (the NAR
solver) accepts `md_wasserstein_yue2`, `md_ancestral_yue2`, and the full-loop solvers
`md_latent_eq_yue2` and `md_tlie_yue2`; `scheduler` accepts `md_ht_scheduler V3`,
`md_plan_aware_yue2`, `md_plan_loose_yue2` and `md_plan_overdrive_yue2`. Any other name
fails the request.
Full-loop solvers run through `yue2_nar_run_loop_solver` (`engine/src/yue2/yue2-nar-loop.h`),
which turns a model error, a cancel or non-finite latents into a failed chunk;
`engine/tests/test-yue2-nar-loop.cpp` checks it. The Lua host has no instruction or
time budget, so a plugin that loops without calling `on_step` cannot be cancelled. A
Lua solver gets a seed mixed from the variation's noise seed and the chunk's start
frame, so each chunk draws its own solver noise. `postprocess_plugin` names a Lua
postprocess plugin that replaces the native tiled VAE decode; empty (the default) or
an unknown name keeps the native decode, and so does a plugin that fails.
These `plugin_params` keys tune the NAR stage; every default leaves it unchanged:

| Key | Default | Effect |
|-----|---------|--------|
| `yue2:cads_strength` | 0 | CADS noise on the conditioning, 0..1; 0 builds nothing |
| `yue2:cads_t1`, `yue2:cads_t2` | 0.6, 0.9 | CADS anneal window |
| `yue2:cads_rescale` | true | restore the clean conditioning's per-row mean and spread after noising |
| `yue2:plan_w_start`, `yue2:plan_w_end` | 1, 1 | plan (AR-prefix) attention weight across the steps, clamped to 0..4 |
| `yue2:plan_w_curve` | `linear` | `linear` or `cosine` ramp between them |
| `yue2:plan_cfg` | 1 | plan CFG scale, 1..8; above 1 adds a plan-masked pass per velocity call |
| `yue2:plan_cfg_t1`, `yue2:plan_cfg_t2` | 0, 1 | step window where plan CFG applies (swapped if reversed) |
| `yue2:plan_cfg_rescale` | 0.7 | CFG-rescale blend, 0..1 |
| `yue2:plan_cfg_level_match` | true | with plan CFG above 1, match the latent level to the no-CFG render |

A YuE2 NAR scheduler can also set per-step plan weights through the `plan_strength`
global, and Lua plugins on this path see the plan as `model_context.yue2`; both are
in [Plugin authoring](plugins-authoring.md).

YuE2 loads its weights itself, outside `model-store.h`. Under the default policy a
YuE2 job first evicts every unreferenced store module (`store_evict_all`), as MM3 does,
because the store keeps 0-byte entries resident after use and their real VRAM would
make the YuE2 load run out of memory (#160, #195; the ONNX Runtime SA3 refiner was the
case that hit it).

The YuE2 VAE decoder cache belongs to its model. Unloading YuE2 or switching
VAE variants destroys the decoder graph, scheduler compute buffers and derived
weights before releasing the VAE weights or backend. A resident model reuses its
cache between decodes. `yue2-vae-lifetime-test <models-dir>` checks both VAE
variants, repeated unload/reload and cache reuse with real decoder allocations;
set `GGML_BACKEND=CPU` or `GGML_BACKEND=CUDA0` to select the device.

The AR and NAR halves live in one `yue2-lm-<type>.gguf` and are resident together;
the VAE is a separate `yue2-vae-{standard,legacy}-<type>.gguf` (`yue2-model.h`). A third,
local-only variant, `dec2x` (`yue2-vae-dec2x-f32.gguf`), is a fine-tuned standard VAE whose
decoder has 9 residual units per block instead of 3. It is not distributed; the UI lists
it only when the engine finds the file. Its GGUF carries `yue2vae.dec_res_dilations` (the
decoder's own unit list; the encoder keeps `res_dilations`) and a 40-frame decode halo,
because the extra units widen the receptive field to 29 frames. Build one with
`tools/yue2-vae-train` (train, then `export.py`, then `convert-yue2.py --src-vae-dec2x`);
`yue2-probe --vae-roundtrip <in.f32> <out.f32> --vae <variant>` measures what any VAE
loses on real audio. `yue2-probe --decode-latent <latents/<stem>.f32> <out.wav> --models
<dir> [--vae <variant>] [--gain-file <file>]` decodes one cached training latent to a
16-bit WAV so a prepared dataset can be listened to; it undoes the gain in the `.gain`
file beside the latent.

`rs-x3` (`yue2-vae-rs-x3-f32.gguf`, on Hugging Face) is Ruach Studio's YuE2-VAE-RS x3
decoder (goldhub/YuE2-VAE-RS-x3) with Standard's encoder. Its decoder adds three
2048-wide units at the latent rate between `dec.conv_in` and the first block
(`dec.pre.<i>.*`, listed by `yue2vae.dec_pre_dilations`) and has 6 units per block. Its
receptive field is 60 frames, so the file sets a 60-frame halo; never lower it to save
VRAM, lower the core instead. `yue2vae.strict_f32` marks every decoder GEMM with
HOT-ggml's `GGML_HINT_STRICT_F32`: CUDA otherwise runs F32 products on TF32, about 1e-3
off the reference, against the release's 1e-4 tolerance. Build it with
`convert-yue2.py --src-vae <Standard dir> --src-vae-rs-x3 YuE2-VAE-RS-x3_v1.safetensors`.
`yue2-probe --vae-parity <fixture> --variant rs-x3` checks a decode against a PyTorch
fixture (`04_vae/input_latents.bin`, `04_vae/rs-x3/output_audio{,_full}_planar.bin`). The
upstream kit's stride-5 transposed conv carries `output_padding=1`, so its output is
1920·T samples against our 1920·T − 64; zero that padding when making the fixture. The
release ships F32 only: weight-only F16 and BF16 copies miss its 1e-4 verify tolerance
(5.9e-3 and 5.1e-2). `rs-x3-v2` (`yue2-vae-rs-x3-v2-f32.gguf`) is the same release's
second checkpoint (training step 155030, branch x3-hf1), same architecture; build it with
`--src-vae-rs-x3-v2 YuE2-VAE-RS-x3_v2.safetensors`. The converter checks each file's
training step, so v1 and v2 cannot land in each other's slot, and VAE discovery accepts
only a known quant after the stem, so the `rs-x3` slot never picks up the v2 file.
`rs-x3-v3.1` and `rs-x3-v3.2` (steps 4344 and 59956, `--src-vae-rs-x3-v3.1` /
`--src-vae-rs-x3-v3.2`) are v1 trained further, with the same architecture. v3.2's
polyphase-balanced transposed convs are baked into its weights, so it needs no graph
change. Their props keys turn the dot into an underscore (`vae_rs_x3_v3_1`). The kit's
reference holds no v3 excerpts, so their fixtures come from a PyTorch decode of each
release. `GET /yue2/props` header-probes any VAE slot that has no file
yet, so a VAE downloaded after startup appears without an engine restart. The
NAR stage can use Lua solvers and schedulers through `infer_method` and
`scheduler`. A song's composer (semantic stage) stops at `plan_cutoff` (default 1.5)
times its plan's length plus 20 s (`yue2_plan_cap_frames`, the bars x beats / tempo
estimate `classifyYue2Score` makes) or at the stage cap, whichever comes first, and counts as
a runaway there (`limit_hit`). `semantic_retries` is then a per-song budget of redraws. They
run side by side in their own cache, up to `YUE2_RETRY_DRAWS` (4) at once shared between
the runaway songs, with seeds `seed + n x 1000003` for try n. A song is settled by the
first of its draws to end cleanly (`Yue2SemanticPass::first_wins`); its other draws are
abandoned, and the winner's rows are copied into the song's own set of the first pass's
cache, so songs that ended there are never replayed. A draw count that does not fit in
VRAM halves and tries again. Within any pass, a stream that has ended leaves the decode:
its slot is swapped behind the live ones through one spare slot (`yue2_swap_slots`) and
`yue2_ar_decode_batch(..., n_active)` decodes the first n sets only. The cache is
allocated without the spare when VRAM is short, and ended streams then stay in the
decode as before. Both decode loops sample with `yue2_sample_row`, which runs the reference
chain over the top-k survivors only and draws the same token for a seed as
`yue2_distribution` + `yue2_sample_draw`; `YUE2_SAMPLER_CHECK=1` runs both on every step
and logs any disagreement. A failed YuE2 job logs its reason
as `[YuE2-Job] <id>: FAILED: <error>`. A `plan_only` request takes up to
`YUE2_MAX_PLAN_BATCH` (8) `songs` entries against 4 for a render, reported by `/yue2/props`
as `max_plan_batch`; the server's auto-replan uses it to draw every batch member's plan
attempts in one pass. With `plan_continue`, a song that brought an `abc` joins the plan batch
instead of skipping the model: its prompt is the planning prefix plus the encoded `abc`, and
`history` starts at the `abc` ids, so the sampler's step, repetition window and `min_tokens`
match a planner that reached the section by itself (the sampler's step is `history.size()`,
which equals the loop step on the old path). Each sampled token's bytes are appended to a
per-song string and `yue2_plan_section_cut` (`yue2-request.h`) looks for a newline followed by `%` from the new
bytes, the prefix's last newline included; a hit cuts the text there, even inside a token,
and ends the row as `section_end`. The returned score is that text, never a re-decode, so
the prefix comes back byte-for-byte. `engine/tests/test-yue2-plan-continue.cpp` covers the
parse, the stop rule and the tokenizer prefix property (`YUE2_TOKENIZER_DIR`). With
`plan_follow_tags`, each planning song reads its lyric tags (`yue2_lyric_tags`) and decodes its
text token by token. A sampled token that opens a line with `%` is replaced by its bytes before
the `%` plus `% <kind>\n` for the next tag (`yue2_plan_label_kind` maps "Verse 1" to `verse`,
since the planner learned SheetSage's structure labels and wrote runaways on raw tag text in a
probe), or by `ABC_END` once every tag has a section; an `ABC_END` drawn early becomes the next
tag's label line instead. The replacement ids are queued and fed one per step, so the lockstep
batch keeps its shape. After the loop the label lines are rewritten to the tags' own text and
the score is re-encoded, so the result and the composer's `abc_ids` both carry `% Verse 1`. The
same test covers the tag reader, the kind map and the label detector. `plan_bpm` uses the same
queue: a token that opens a line with `Q` is replaced by the whole `Q:1/4=<bpm>` line. The style
sentence alone put the planned tempo within 4% of the request on 21 of 56 base-model plans (0 of
16 at 160 and 180, where it writes half time); forced, all 56 match and the audio follows. During the semantic stage, `GET /job` carries `songs_done`, a bitmask
of the batch's songs that have ended and are waiting on the rest (0 in every other stage and
family). Once composing ends it also carries `nar_render`: `lane` when the render went to the NAR lane,
`inline` when `yue2_overlap_ok` kept it on the work thread. The server hands its GPU lane to the
next YuE2 job only on `lane` (`releaseYue2RenderLane`). `POST /job?id=N&drop_songs=MASK` takes songs out of a running batch
(`Job::songs_dropped`, read through `Yue2Request::songs_dropped`): the plan and semantic
loops end a dropped song at once (end reason `dropped`), the recompose retry ignores it, and
it is erased from `songs` before `yue2_seal_chunks`, so it costs no NAR or VAE time. Tracks
report `song` as the batch index (`Yue2SongState::src_song`), so a gap is visible rather
than shifting later tracks; the server picks each member's tracks by that index. Dropping
every song fails the job as cancelled. The server's queue X routes through
`dropYue2BatchMember` (backends/yue2/generate.ts) and cancels the engine job only when the
last live member goes.
Other modules in `yue2/` serve training and analysis: MERT and the
tokenizer head (`yue2-mert.h`, `yue2-tok-head.h`), MMS_FA forced alignment
(`yue2-mmsfa.h`, `yue2-ctc-align.h`, also behind `POST /yue2/align`), and
SheetSage2 (`sheetsage-*.h`).

MMS_FA reads only its 28 labels (blank `-`, a-z, `'`), so `yue2_cursor_words_of`
romanises the CTC targets and leaves the word spans as codepoint offsets into
the original lyrics. Cyrillic (`yue2_romanize_cyrillic`) and Arabic script
(`yue2_romanize_arabic`: Arabic, Persian and the Urdu letters ٹ ڈ ڑ ں ھ ہ ے) are
covered. Arabic gets a consonant skeleton in the style of uroman: alef, waw and
ya keep a letter, short-vowel marks and tatweel drop out, and ayn and hamza
become an apostrophe, which keeps a word such as `على` as a word of its own. Other scripts
(Hebrew, Devanagari, CJK and so on) still fail with "no alignable characters".
`yue2-arabic-align-test` pins the spans and romanised text, including the GH #369
sample.

YuE2 Cover Studio uses SheetSage2 for inference transcription through
`ace-train yue2-sheet --melody-only`, not through a `/yue2/` engine route.
The Node cover boundary creates a private one-source manifest and runs the
existing queued training job with progress and cancellation. It accepts only
a non-empty ABC result with no `abc_error`, then returns that score for user
review. An ABC supplied by the user skips this transcriber and its optional
GGUF. YuE2 generation captures the approved score as `yue2Abc` and source
identity as `yue2Cover`; the engine composes from the score rather than
conditioning its audio renderer on the recording. Without `--melody-only`,
`yue2-sheet` retains its full-score training default.

By default, `yue2-sheet` keeps consecutive overflow beats when the run starts
at a downbeat and reaches the next downbeat on the same beat grid. The ABC
writer uses that full beat count for the meter, as it already does for shorter
bars. Ambiguous overflow and off-grid rows are dropped. Both kinds of repair
are recorded in `abc_repaired` and counted in `abc_sources_repaired`. A song
whose rhythm rows are all bad still fails. `--no-repair` keeps the strict failure
(`Eighth position N is outside meter (...)`). Regression: `yue2-sheet-rhythm-test`.

The merged `sheetsage2` GGUF can be requantized with
`quantize sheetsage2-f16.gguf sheetsage2-q8_0.gguf Q8_0`.
The quantizer preserves mel buffers, learned decoder positions, convolution
kernels, including the converter's squeezed 2-D kernels, and the final encoder
block's attention weights. That last group stays float for the loader's F32
promotion. Other linear projections and the tied token embedding use Q8_0.
The encoder and decoder remain in one file.

Five 20-second clips covering pop, electronic, metal, reggae and acoustic music
produced byte-identical full-score ABC at F16 and Q8_0 on Metal. This checks those
clips only. The file shrank from 1,360,020,736 to 805,249,312 bytes; the Metal
weight buffer under the default transcription settings shrank from 2,498.7 to
919.9 MiB. These are weight allocations, not total unified-memory use. Quantized
weights remain quantized when the default `exact` mode requests F32 promotion;
the loader emits an unsupported-type warning and loads them as-is. That mode
cannot recover precision discarded by quantization. Publication and a model
catalogue entry require a separate decision.

Source guidance is the optional second path from the recording to the render.
`ace-train yue2-guide` runs MERT and the tokenizer head over the source with
TF32 off, which ace-server cannot promise, and keeps the head's top-K codes per
frame instead of its argmax. The head's argmax matches the code YuE2 itself drew
on only 27.6% of frames when re-reading one of its own renders; top-20 holds it
on 78.4% and top-64 on 91.4%. So the semantic stage mixes the LM's distribution
with the tokenizer's over those candidates (`guide_scale`) and can forbid
everything else (`guide_outside`), at the same seam as `end_bias`, before the
reference sampler chain. On a 20 s cot=off test the share of drawn codes inside
the top-64 went from 1.4% unguided to 37%, 83%, 96% and 100% at scales 0.25,
0.5, 0.75 and 1.0. The idea comes from comfyui_acetricks'
TokenizerGuideLogitsProcessor; its log-space blend was replaced by the mixture
because the log-space version barely moved at 0.5.

A tokenizer GGUF that carries `yue2tok.level.band_low`/`band_high`
(WannabeTokenizer V3, written by `convert-yue2-wannabe.py` from the checkpoint's
`head.level_band`) levels the 24 kHz mono input inside `yue2_mert_encode()`, so
`yue2-guide` and `yue2-tokenize` both get it. It ports the reference's
`fit_level` in `band` mode: gated RMS over 40 ms frames within 40 dB of the
loudest, one gain to the nearer band edge (none within 0.5 dB), then a limiter
to 0.98 if the gained signal peaks past it. Both tools print the gain. A file
without the keys (v9, Wannabe V1/V2) is read unchanged and its codes are
bit-identical to before. On five 90 s test tracks (gains from -3.5 to +20.9
dB, two through the limiter) the port's codes matched the reference's fp32 run
on 98.9% to 99.5% of frames and its shipped bf16 run on about 91%, which is the
reference's own fp32-to-bf16 agreement.

The post-render cover drift check matches sung lyric blocks to like-labelled
score sections in order, skipping instrumental tags and listing unmatched sung
blocks. A section is unscored when its opening or full-block median MMS_FA word
score is below 0.2, or when supplied mix and vocal-stem alignments disagree by
more than half a bar. The live route currently has mix audio only, so its result
states that stem agreement was not checked; offline calibration can supply both.
For the offline alignment gate, Whisper's word timestamps from a saved vocal
stem provide a separate decoder. Exact recognized words are matched to source
lyrics in order, and a section is unscored if its first matched word among the
first five source words differs from MMS_FA by more than half a score bar.
Whisper transcripts longer than twice the supplied lyric word count are
rejected as unreliable. The live route does not run this Whisper check.
`server/src/services/backends/yue2/scoreClock.ts` walks each Vocal bar
under its active `M:` and `Q:` fields; a later meter or tempo change therefore
changes the expected section time. ABC note and rest durations place the drift
reference at the first sounding Vocal note in each section. The result also
retains the section boundary; a section with no Vocal note is unscored. The
offline `server/scripts/yue2-c4-sidecar.ts`
uses that same clock to propose word-to-note matches from cached `cursor_words`
and ABC. It marks shared notes and timing gaps uncertain. The cache has no
original variable beat timestamps, so these matches need manual review before
use as training data. Drift results include a metric version in their saved
cache key; older results are recomputed when requested.

## HOT-Step hook files

Upstream files are kept as close to acestep.cpp as possible so syncs stay a copy.
Four upstream files carry HOT-Step `#include` hooks, and losing them is the main
risk of a sync:

| Upstream file | Hook | If a sync overwrites it |
|---|---|---|
| `pipeline-synth-ops.cpp` | `#include "hot-step-sampler.h"` in place of `dit-sampler.h` | Compiles, but every solver, scheduler, guidance mode, DCW and custom schedule goes dead. The link then fails on `hotstep_sampler_linked_`, a sentinel `hot-step-server.cpp` references on purpose |
| `model-store.h` | `hot-step-params.h` | Compile error |
| `dit.h` | `adapter-merge.h` and `adapter-runtime.h` | Compile error |
| `fsq-detok.h` (with `fsq-tok.h`) | `fsq-quant.h` in place of upstream's own FSQ quantizer copies | Silent if both FSQ headers are overwritten: upstream's quantizer comes back and matches only about 40% of the reference indices. Overwriting one of them is a compile error |

The HOT-Step files these hooks bring in:

- `hot-step-params.h` defines `g_hotstep_params`, a sideband struct. Upstream's
  pipeline has no way to carry solver names, adapter stacks, guidance settings or
  plugin params, so `hot-step-server.cpp` fills this global before each synth and
  the sampler and adapter loaders read it. It is safe because there is one GPU
  worker thread.
- `hot-step-sampler.h` replaces upstream's sampling loop with one that resolves
  solvers, schedulers and guidance from the Lua registry, and adds APG, DCW,
  custom timesteps, step caching, CFG cutoff, repaint injection and LRC alignment.
  `hot-step-sampler-trt.h` is the same loop over a TensorRT forward pass.
- `fsq-quant.h` holds the FSQ levels and index encode and decode, following the
  vector_quantize_pytorch ResidualFSQ reference (soft clamp, then hard clamp).
- `hot-step-families.h` lets the server boot when only MM3, YuE2 or SA3 weights exist.
  SA3's probe lives in `sa3-families.h`.
- `hot-step-build-flags.h` carries `HOT_STEP_DISABLE_FA` for the Volta build.

`hot-step-server.cpp` wires the model families in with one include and one
registration call each: `minimax/mm3-server.h`, `minimax/mm3-job.h` and
`minimax/mm3-refiner-job.h` (`mm3_register_routes`, `mm3_register_job_routes`,
`mm3_refiner_register_routes`) and `yue2/yue2-server.h` (`yue2_register_routes`). SA3 has no subtree hook; its routes are written in
`hot-step-server.cpp` itself.

`engine/verify-hooks.ps1` checks the four hooks, the sentinel, `hot-step-server.cpp`'s own
`hot-step-params.h` include, the family includes and registration calls, both boot gates'
`hot_step_any_family_weights_present()` calls, and the HOT-ggml changes (Hooks 7 to 18).
`build.cmd` runs it before every compile. Run it after any upstream sync; the
procedure is in `.claude/skills/upstream-sync/SKILL.md`, and `engine/UPSTREAM_SYNC`
records the last upstream commit synced.

## Lua plugin host

Solvers, schedulers, guidance modes and VAE-decode postprocessors are Lua
plugins, run by LuaJIT 2.1 (`engine/vendor/luajit`, an unmodified snapshot that
CMake copies into the build tree and builds with its own `msvcbuild.bat` or
`make`, with Lua 5.2 compatibility on). Float arrays reach a plugin as a view
that a host prelude in `lua-plugin.h` builds over an FFI pointer: element loops
compile to machine code (an md_wasserstein step on a 6000-frame YuE2 latent went
from about 135 ms to about 2 ms), while bounds and read-only checks stay and the
pointer itself is never reachable. `math.random` is a port of Lua 5.4's
xoshiro256** generator, so seeded plugins draw the same numbers as before. `PluginRegistry::init` (`lua-plugin-registry.h`) scans
`engine/plugins/{solvers,schedulers,guidance,postprocess}/` and then the same four
folders under the project root `plugins/`, once at startup. `ace-server` then
scans the root given by `--user-plugins`, which the app sets to
`<data folder>/plugins` whenever it runs with a data folder (a release always does). A user plugin replaces a shipped plugin of the same name
(the shipped Lua state is closed and the log names both files); any other duplicate
keeps the first one loaded. `ace-server` and `ace-synth` both call it. `lua-plugin.h` runs each file in its own sandboxed VM,
passes float arrays without copying, reads each plugin's metadata and parameter
schema, and exposes the native `apg()` helper and the optional `post_step()` hook
to guidance plugins.

- `GET /plugins` returns the registry as JSON; the UI builds its sampler controls
  from it.
- A request picks plugins by name: `infer_method` (solver), `scheduler`,
  `guidance_mode`, and `postprocess_plugin` for VAE decode. Plugin parameters travel
  in `plugin_params` as `{"pluginName:key": value}`.
- Aliases: solver `ode` is `euler`, scheduler `karras` is `sgm_uniform`. A scheduler
  named `name:args` falls back to the plugin `name`.
- The DiT schedule, including the scheduler plugin and `custom_timesteps`, is built
  once in `ops_build_schedule` (`pipeline-synth-ops.cpp`). Cover's source preservation
  then picks its start step from that schedule, and the GGML and TRT samplers run it
  as given; they no longer rebuild it. Rescale keeps truncate's step count (#124).
- An unknown solver falls back to `euler` and an unknown guidance mode to `apg`,
  with an error line in the log.
- MM3's flow stage (`mm3-plugins.h`), YuE2's NAR stage, `/sa3-refine` and `/sa3-synth`
  use the same registry.

New plugins need no C++ rebuild. Writing one is covered in
[plugins-authoring.md](plugins-authoring.md).

## Stable Audio 3 training

`ace-train sa3-train` trains Medium DoRA-rows adapters against the separate
Medium base checkpoint. SAME and T5Gemma pre-encode the prepared instrumental
snapshot. The base stays frozen, segmented backward graphs train the adapters,
and AdamW updates their F32 host masters. CUDA and CPU are supported by the
server runner; operation support is checked before graph execution.

Raw adapters and optimizer state stay in the run directory. Inference exports
contain row scales computed against the installed inference DiT and are
validated before entering `models/sa3-adapters`. `sa3-train-check` replays the
official-reference fixtures. See [training internals](training-internals.md#stable-audio-3-medium-training)
for the API, preparation and integrated checker, and the
[CLI reference](../../engine/docs/ARCHITECTURE.md#stable-audio-3-training-cli)
for standalone arguments.

## HeartMuLa training

`ace-train heartmula-prepare` and `ace-train heartmula-train` train a rank-64 LoRA
on the 28 backbone attention blocks of HeartMuLa 3B, with the local decoder, the
embeddings and the codec frozen. The spec, the loss definition, the tolerances and
the measured numbers are in
[HEARTMULA_TRAINING_CONTRACT.md](../../engine/docs/HEARTMULA_TRAINING_CONTRACT.md);
the code is `engine/src/train/heartmula-prepare.h` and
`engine/src/train/heartmula-train-{graph,run,state}.h`. The CLI contract, the
`HMTRAIN {json}` event stream and the exit codes (0 finished, 3 paused at a
checkpoint, 4 cancelled) are the header of `heartmula-train-run.h`.

`engine/tools/heartmula-train-reference.py` is the offline oracle. It is not part
of the app and nothing runs it at training time. It writes the hashed fixtures
(prompts, codes, logits, losses, gradients, AdamW steps) that `ace-train
heartmula-train --selftest <fixture dir>` checks against, and the Python step-time
and memory baseline the native trainer is compared with. Fixtures are large and live
outside the repo; the contract lists their paths and SHA-256 hashes.

Defaults the server passes: `--attn auto` takes the first of BF16 flash attention,
TF32 flash attention and exact attention that the device supports. `--keep-layers
auto` keeps the largest number of top blocks (28, 24, ... 0) that fits the free
VRAM without recomputing them, else recomputes every block. Losses are bit-identical
in every mode. `--lora-dropout` defaults to 0 (0.05 costs 8% step time and 1.3 GiB).
Contract section 8.1 has the per-setting table; on an RTX 5090 the default step on a
84.7-second clip, four micro-batches, takes 908 ms against the Python recipe's
1336 ms.

Two opt-in options exist for recipe experiments, and the server passes neither.
`--cb0-weighted` scales codebook k's CE by `w_k / 4.8`, with w = 2.0 for CB0 and
0.7 down to 0.1 for CB1-7. The step event's `loss` is then that weighted objective,
and `loss_mean` carries the plain mean; with equal CEs the two are the same.
`--eval base|<adapter.gguf>` (repeatable), with `--eval-samples id,id`, scores
instead of training. It runs the training forward pass only (no backward, optimizer
or dropout, nothing written) over whole songs. With `--eos` it adds the end frame
where training would, that is, only when it fits the context. It prints
`eval_sample` and `eval` events: mean CE per codebook, a frame-weighted mean per
model, `loss` and `loss_cb0w`. Repeated runs print identical numbers. The base
model, a run's `step-N.gguf` checkpoints and published adapters can all be scored
after the fact, for example on songs held out of training.

The converter `engine/tools/convert-heartmula.py --only encoder` builds the four
HeartCodec encoder files Prepare needs. Besides `HeartCodec-oss` and
`HeartCodec-oss-encoder` under `--src`, it also reads the root `tokenizer.json` and
`gen_config.json` (their hashes go into the manifest), so those two files must sit
next to the two HeartCodec directories. The resulting `heartcodec-rvq-F32.gguf` must
be byte-identical to the installed one.

The server side (runner, previews, routes) is in
[training internals](training-internals.md#heartmula-backbone-lora-training).

## Stable Audio 3 sampling

`POST /sa3-synth` generates from caption tokens using the same SA3 model and
adapter path as StableStep. The Node backend defaults to 8 steps and the
`md_pingpong_blend` Lua solver over the native `pingpong` wire sampler. Explicit
`pingpong` or `euler` selects a native loop; an opted-in solver plugin takes
precedence over the default Lua solver.

The optional `synth_model` query field picks the generation DiT by bare
filename, such as `sa3-dit-Q8_0.gguf`. A missing, empty, non-`sa3-dit-*.gguf` or
uninstalled name falls back to `sa3-dit-BF16.gguf`. The training base
`sa3-dit-base-*` (any case) and path-like names return 400. The `X-SA3-DiT`
response header names the DiT that ran. `/sa3-refine` always uses BF16. Full
contract: [ARCHITECTURE](../../engine/docs/ARCHITECTURE.md).

Checkpoint previews add `snapshot_run=<dataset>/<adapter>/<stamp>`,
`snapshot_step=N` and optional `snapshot_scale` (default 1, a finite number or
400). `sa3-preview-resolver.h` loads the run's `snapshots/step-N.gguf` as an extra
adapter stacked after any named ones. It is an internal path beside the public
adapter names: `models/sa3-adapters` parsing and the `/sa3/props` catalogue are
unchanged, and snapshots never appear there. The resolver checks the run and step
charsets (no separators beyond the two slashes), keeps the canonical file under
the training runs root, reads the step file once, hashes those bytes and loads an
immutable content-addressed copy from `sa3-medium/.preview-cache` (newest 16
kept), and requires a `dora-rows-v1` export whose inference base matches the DiT
the request loads. The content hash is part of the model key, so a rewritten step
file loads fresh. Failures are 400. `tools/sa3-preview-proof.mjs` checks the render
effect, the rejections and cache freshness.

Seed breeding is limited to noise-only synthesis. `seed_b` selects a second
noise stream and `seed_blend` mixes it into the initial latent and each pingpong
re-noise draw. Node resolves an omitted or blank blend to 0.5 when seed B is set;
explicit 0 disables breeding and 1 selects seed B's noise. The native loop
advances both streams together. The Lua solver uses `math.randomstream(seed_b)`
for an independent host-backed 64-bit stream, selected through the shared
`SolverState.seed_b` and `seed_blend` globals. Other
solver callers, ACE-Step included, leave those globals at -1 and 0; ACE-Step's own
`seed_b` breeding mixes only its initial noise (`pipeline-synth-ops.cpp`).
StableStep refinement does not enable breeding.

`engine/tests/test-sa3-seed-blend.cpp` exercises the real LuaJIT bridge without
models or GPU work. Its header gives the standalone compile command. It checks
blend 0/default/1, an analytic first-step noise mix, replay across reused plugin
states and seed-B equivalence, including odd latent lengths and seeds above
32 bits.

## Adapters at runtime

ACE-Step DiT adapters (LoRA and LoKr, PEFT directories or single `.safetensors`
files) are found in `--adapters` or passed by path. The request's `adapters` array
is a stack; `adapter` and `adapter_scale` are the single-adapter form. How they are
applied depends on `adapter_mode`:

| Mode | Where | What happens |
|---|---|---|
| `merge` (default) | `adapter-merge.h` | Deltas are added to the base weights at load, before QKV fusion. The merged weight is kept in F32 unless `adapter_merge_lowvram` requantises it to the base type |
| `runtime` | `adapter-runtime.h` | Deltas are precomputed on the GPU and kept in VRAM next to the quantised base (`adapter_runtime_quant`: `bf16`, `q8_0`, `q4_k`) and added in the graph |
| `runtime_lowrank` | `adapter-runtime.h` | The raw low-rank factors stay in VRAM instead of the full delta |
| TensorRT DiT | `adapter-trt.h` | Merged weights are refit into the live engine through `IRefitter` |

Per-section masking (`adapter_sections`) and timestep gain curves (`gain_curve` on a
stack entry) force runtime mode, because a merged weight cannot vary per frame or
per step. `adapter_group_scales`, `rebase_source`/`rebase_beta` and the concept
steering vectors in `concepts` (`concept-steer.h`) are also sideband fields. The
long cold-start delta precompute can be cancelled through `adapter-cancel.h`, and
its progress shows as `adapter_progress` in `GET /job`.

DoRA magnitudes (PEFT `lora_magnitude_vector`, LyCORIS `dora_scale`) are folded in by
merge mode. The runtime modes skip them with a warning unless the request sets
`adapter_runtime_dora`; the stack is then merged into private copies of the weights and
kept as merge-equivalent full deltas, in `runtime_lowrank` too.

Other adapter paths:

- The ACE-Step planner LM takes a runtime LoRA or DoRA (`lm_adapter`, from
  `<adapters>/lm/` or a path) through `lm-adapter.h`, with artist tokens, trained KV
  prefixes and shared PiSSA residuals in `artist-token-runtime.h`,
  `lm-prefix-runtime.h` and `pissa-residual.h`. A DoRA's column norms are computed
  once after load.
- MM3 LM adapters are runtime or merge (`mm3-lm-adapter.h`, `mm3-lm-merge.h`). A
  runtime DoRA gets a one-time norm pass (`mm3-lm-dora.h`), and `adapter_runtime_dora`
  re-normalises it for the request's scale dials. MM3 DiT LoRAs and DoRAs merge at
  load (`mm3-adapter.h`). A runtime MM3 LM adapter can change strength along the
  song (`lm_adapter_fade_*`, `MM3LmAdapterSchedule` in `mm3-lm-adapter.h`; a diagnostic
  since the app's Adapter Tail Fade was withdrawn, because the base on the adapter's KV
  cache collapsed capped plans into repetition and static): the AR
  loop re-sets the scales between iterations, which rebuilds the decode graph and
  keeps the KV cache. In merge mode (`MM3ArOptions::lm_adapter_merged`) the graph keeps
  the merged weights and, below full strength, carries the adapter again at
  `(mult - 1)` times its scale, so the body runs the plain merged graph; plain LoRA and
  PiSSA only (`mm3_lm_merge_fade_ok`), DoRA falls back to runtime. The plan dial (`lm_adapter_plan` < 1) adds a base copy of every
  take's CFG pair (`MM3LmGraph::base_rows`), masks the adapter delta off on those rows
  with a resident `[1, 1, B]` tensor in the KV buffer, and mixes the two models' logits
  before the semantic draw (`mm3-ar-loop.h`). The LM may then run up to
  `MM3_MAX_LM_ROWS` (16) rows. Past 8 rows ggml takes MMQ, which measured faster than
  splitting into 8-row matrix-vector matmuls (`MM3_LM_ROW_SPLIT=1`): 31.5 against 38.2 ms
  per AR iteration at 16 rows on a 5090. The request's `lm_kv_q8` stores the KV cache at
  Q8_0 so 4 takes fit. The depth decoder and flow stage only see the adapter rows.
- VRAM fit (`mm3-vram-fit.h`, `mm3_vram_admit` in `mm3_synth_worker` after the AR cache lookup;
  a valid hit as sent is admitted unfitted, a changed KV type is looked up again): stage-1
  weights (LM + depth when staged, every role file under keep-loaded) + this request's KV +
  0.5 GiB against free VRAM (`backend_gpu_memory`, CUDA or ROCm) + evictable ACE bytes + reused MM3 parts and KV. If it does not
  fit, the KV goes to Q8_0, then with `stop_after_first_eos` candidates per round drop to 1;
  otherwise the job fails before `mm3_load_parts`. Frames are never capped. No
  measurement (Metal, Vulkan, CPU) or a valid AR hit means no gate; a saved plan the worker
  ignores or rejects plans fresh and is gated.
  `MM3_VRAM_BUDGET_GB` replaces the measured budget for tests. `mm3_vram_need` stays the
  eviction and interleave figure. Unit check: `engine/tests/test-mm3-vram-fit.cpp`.
- Natural endings (`require_eos`, `mm3-pipeline.h`): the first round with an ending wins.
  Every take of that round that ended (and passes `min_frames`) renders, up to the count
  asked for; no later round is planned for the rest (HOTSTEP-1201; before that, rounds ran
  until every asked-for take had ended). A bare `min_frames` floor without `require_eos`
  still banks and re-plans.
- Base handoff (`eos_handoff`, `mm3-pipeline.h`): with `require_eos`, in any round where no
  take ended by itself, capped adapter takes are rescued in take order until the first rescue
  ends, which renders alone. Each gets a cue from `mm3_align_handoff_cue` (`mm3-align.h`): the LRC replay of the whole
  take, and the DTW again on its first `cap - 50 s` columns (decode attention is causal, so no
  second replay); the last line both place within 2 s, plus 25 s. The rescue pass is
  `mm3_ar_plan_takes` with the prefix forced and `forced_continue`, one take, no adapter
  (merge mode: `MM3GenRequest::handoff_swap` reloads the pristine LM first and merges again
  before any later round; the delta is never subtracted from quantized weights), so the base
  builds its own KV. A kept rescue renders its capped plan's windows up to the crossfade (the full-length
  window plan, `MM3TakeRun::NW_stop`) and the base plan in full, then splices them.
- YuE2 adapters merge at load (`yue2-adapter.h`): AR (composer) and NAR files in
  LoRA, LoKr or DoRA form (`yue2-{ar,nar}-{lora,lokr,dora}-v1`), chosen with
  `POST /yue2/select-model`. On a ConvRot INT8 base the LoRA factors are applied at
  runtime instead (`yue2-convrot-adapter.h`). ConvRot checkpoint depth comes from
  its validated AR and NAR tensor inventories; split adapters must match that depth.
  The 28-layer base has 229 quantized records and 196 sites per adapter; a
  38-layer base has 309 records and 266 sites. Every
  `yue2_<name>_int8_convrot.safetensors` in the models folder is an LM type:
  `convrot` for `yue2_3b_...`, otherwise `<name>-convrot` with underscores as
  dashes (`rs-ftw-4.6b-convrot`). ConvRot generation still reads tokenizer and
  architecture settings from a YuE2 GGUF: the same variant's
  (`yue2-lm-<name>-*.gguf`) when installed, else the best-first one.
- Native yue2.cpp GGUFs (`yue2.config_json`, HF tensor names, no
  `latent_pos_embed`; the YuE2-RS-FTW-4.6B release ships these) load as they are,
  named `yue2-lm-<variant>-<quant>.gguf` like any LM file.
  `yue2_gguf_adopt_native` (`yue2-native-gguf.h`) runs after `gf_load`: it sets the
  `yue2.*` keys from the JSON (protocol ids and sampling defaults are the 3B
  conversion's) and renames the tensors in memory. `latent_pos_embed` is rebuilt
  at load from the sinusoid formula in fp32 and rounded to BF16, as yue2.cpp
  does; about 1.7% of entries differ from the shipped buffer by one BF16 ulp.
  The GGUF-base joint trainer (`Yue2AitkModel::load_gguf`) runs the same
  adoption and rebuilds the same table, so a joint adapter trains on a native
  file (any backend, Metal included) against the positions it renders with.
- SA3 `dora-rows-v1` adapters from `models/sa3-adapters` merge at load
  (`sa3-dit-ggml.h`).

The `adapter-system` skill in `.claude/skills/` covers failure modes.

## TensorRT paths

Native TensorRT is the only non-GGML runtime. For ACE-Step the model path picks it; for
MM3 the request's `dit_backend` does.

- Native TensorRT (raw NvInfer) for the ACE-Step DiT and LM, and for the MM3 DiT. It
  was chosen over ONNX Runtime's TensorRT provider because adapter switching needs
  `IRefitter`.
  - ACE-Step DiT: selecting an `.onnx` DiT routes through `dit-trt.h`. The engine is
    built on first use and cached next to the ONNX as `.engine`; weights are refit
    from the ONNX on each load. The export is `tools/onnx-export/export_dit.py`
    (bf16_mixed). Its folder needs `config.json` and `silence_latent.pt` beside the
    `.onnx`. Measured 2026-11-18 on an RTX 4090 (XL, 30 s, 32 steps, CFG): the first
    engine build took 20 min. DiT sampling took 1.05-1.22 s against 1.83 s on GGML,
    but load plus refit took 7-9 s per job under default eviction, so a job was
    slower overall. bf16 activations put one forward pass 5.4% from an fp32
    reference, where GGML is 0.9%.
  - ACE-Step LM: `lm-trt.h` is used when `lm_full.onnx` sits in the LM's directory.
    The TRT-LLM path (`lm-trtllm.h`) is compiled out unless
    `-DHOT_STEP_TRTLLM_ENABLE=ON`.
  - MM3 DiT: `"dit_backend": "tensorrt"` on `/mm3/synth` uses `mm3-dit-trt.h`, which
    builds a base engine per GPU under `<models>/mm3/mm3-trt-cache/` and refits it
    per DiT GGUF and adapter stack. With keep-loaded off the runtime is freed after
    every job, but the refitted plan's bytes (~4.5 GB) stay in host RAM
    (`g_mm3_trt_plan`), so the next job only deserializes (~0.5 s) instead of
    reading the file again. `POST /mm3/unload` (without `keep_ar_cache`), a model
    selection change and a switch to the GGML renderer drop them; `/mm3/props`
    reports the size as `dit_runtime.host_plan_mb`. The DiT GGUF is staged on the
    CPU only as a refit source: on a refit-cache miss `Runtime::refit` stages it
    for the refit and frees it after. The rest load stages the whole DiT only when
    `MM3_ADAPTER` is set, because the adapter merge patches that copy.
    FP8 (experimental, default off): request `"dit_precision": "fp8"` sets
    `MM3Model::dit_fp8` and builds a separate base engine with FP8 Q/DQ on the MLP
    GEMMs of blocks 2..33 (weight scales computed at refit, activation scales from
    the request's `dit_fp8_calib`, else `<models>/mm3/mm3-dit-trt.fp8.json`), with
    its own refit cache key. The server ships the calibration as
    `server/src/data/mm3-dit-trt.fp8.json` and sends its path; it is made by
    `tools/mm3-trt-export/fp8_lab.py calib`. A job whose precision or calibration
    differs from the loaded runtime drops it (`mm3-job.h`); the host plan slot keys
    on the refit-cache file, so switching costs one plan read (~0.5-2 s) and no
    refit. Dev env: `MM3_DIT_TRT_FP8=1` forces FP8 on for every TensorRT job;
    `MM3_DIT_TRT_DUMP=<dir>` writes every forward's input and velocity for the lab
    tool. Measurements: `mm3-backend` skill, `reference/performance.md`.

ONNX Runtime is gone from the engine: no build links it, and there is no CMake option
for it. What used to run on it:

- SA3 refine (StableStep) runs on GGML only. `backend=onnx` on `/sa3-refine` or
  `/pp-vae-reencode` returns 400.
- An ONNX DiT's text and condition encoders run on GGML. The condition encoder loads
  from the safetensors XL DiT folder the FSQ fallback finds; without one the request
  fails with a message naming the folder. The CFG uncond branch's
  `null_condition_emb` is read from that folder's weights too
  (`st_read_null_cond`), since the graph holds only the decoder.
- ONNX VAEs and ONNX text encoders are no longer registered. `/synth` with an `.onnx`
  `vae_model` returns 400. Requests for the removed ACE preview pipeline also return 400.

TensorRT support is compiled in when the SDK is found in `engine/deps/tensorrt/`
(Windows) or installed system-wide (Linux), which defines `HOT_STEP_TRT`. On Windows,
`nvinfer_10.dll` and `nvonnxparser_10.dll` are linked with `/DELAYLOAD`. The DLLs are
large and not in the release archive; users fetch them through the Model Manager.
Delay-loading lets every binary start without them, and every TensorRT entry point
first asks `trt-runtime-probe.h` whether the DLLs can be loaded, so a missing runtime
fails the request with a message instead of crashing the process.

Timing breakdowns, benchmarking from logs and the list of what is done and planned
are in `.claude/skills/engine-performance/SKILL.md`.

## Training roundtrip

`ace-train roundtrip --backend <backend> --audio <file> --models <dir> --out <x.wav>`
puts one track through the encode that backend's training prep runs, decodes the
result straight back and writes two WAVs. `x.wav` is the reconstruction: everything an
adapter can learn from that track. `x.source.wav` is what the encoder was fed, cut and
levelled the same way, so the two compare at matched level.

| Backend | Training stores | Decoded with | Encode follows |
|---|---|---|---|
| `ace` | VAE latents (`target_latents`) | the same VAE's decoder | `preprocess`, through the shared `pp_encode_audio`. `--vae` is required; `--max-duration 600`, `--normalize none`, `--target-db -1`, `--dtype f32`, `--vae-chunk 384`, `--vae-overlap 48` |
| `sa3` | SAME latents | the SAME decoder | the `sa3Stems.ts` conversion (`-t 384`, 44.1 kHz, 16-bit) and `sa3-train`'s clip prep |
| `heartmula` | HeartCodec codes, 8 codebooks | the codec's flow decoder, 10 steps, guidance 1.25, `--seed 42` | `heartmula-prepare` |
| `mm3` | DAV latents, the flow-DiT target | the vocoder | `mm3-preprocess`; `--enc` defaults to the newest `mm3-enc-*` |
| `yue2` | VAE latents, the NAR target | the VAE decoder | `yue2-preprocess`; `--vae standard`, `--loudness-lufs 0` (off) |

Pass the values the dataset was prepared with when they differ from these defaults.
Every backend but `ace` runs with TF32 off, as its prep does. SA3 trains on the
SuperSep instrumental stem, which this command does not separate: give it the prepared
`instrumental.wav` to hear exactly what training reads, or a full mix to hear the codec
on the vocals too.

Four of the five decode deterministically. HeartCodec's decoder starts from noise, so
its waveform does not line up with the source and another `--seed` gives another take;
judge it by ear, not by sample error. The token streams LM adapters train on (ACE 5 Hz
codes, MM3 RVQ codes, YuE2 semantic codes) need a generative model to become audio and
are not covered. The code is `engine/src/train/roundtrip-run.h`.

## Training subcommands

`ace-train` links no `acestep-core`. The trainers are headers under `engine/src/train/`;
the one compiled piece is `yue2-aitk-kernels` (`train/aitk-runtime.cmake`), the YuE2
joint trainer's runtime, which on a CUDA build adds the 8-bit AdamW, fused head-loss and
gradient-clip kernels, and the LM trainers' q8_0 to BF16 weight stage (`q8_bf16_cuda.cu`,
used by `--weights bf16` on a q8_0 base). It writes machine-readable JSONL on stdout with `--jsonl` and
human logs on stderr, and exits 0 on success, 1 on a runtime failure and 2 on bad
usage. `ace-train --help` prints the full option list.

PiSSA delta adapters record the exact residual file used at initialization.
The MM3 loader refuses a fingerprint mismatch; older adapters retain their
existing checks. See [PiSSA residuals](training-internals.md#pissa-residual-the-frozen-half-shipped-once-2026-09-09)
for the tensor format, generation warning and CPU regression check.

| Subcommand | Purpose |
|---|---|
| `preprocess` | Build per-song tensor caches from an ACE-Step dataset |
| `train-lm` | Train an ACE-Step planner-LM adapter: LoRA or LoKr, with DoRA, HRA, HiRA, LoHa and PiSSA as options |
| `train-dit` | Train an ACE-Step DiT adapter: LoRA or LoKr, with DoRA, HRA, HiRA, LoHa and PiSSA as options. Pauses for checkpoint previews and resumes exactly (`--pause-at`, `--resume-state`, `--checkpoint-every`; [flags](../../engine/docs/ARCHITECTURE.md#ace-train-reference)) |
| `detok-table` | Dump the FSQ detokenizer output for every code |
| `mm3-encode` | MM3 DAV encode: raw audio to flow latents |
| `mm3-codes` | MM3 dataset to RVQ codes (LM training input) |
| `mm3-launder` | Cover-launder a dataset through the MM3 model before encoding codes |
| `mm3-retarget` | Shorten tracks over MM3's 6:00 cap by removing one repeated section |
| `mm3-lm-train` | Train an MM3 LM adapter |
| `mm3-lm-loss`, `mm3-lm-probe` | MM3 LM trainer diagnostics and wiring gate |
| `mm3-preprocess` | MM3 dataset to flow-DiT target latents |
| `mm3-condition` | MM3 AR rollout to a flow-DiT conditioning cache |
| `mm3-train-dit` | Train an MM3 flow-DiT LoRA, or DoRA with `--dora`; `--attn flash` trades step time for VRAM; CLI-only |
| `rec7-selftest` | Parity gate for the rec7 state encoder |
| `sa3-train` | Train a Stable Audio 3 Medium DoRA-rows adapter on CUDA or CPU (see [Stable Audio 3 training](#stable-audio-3-training)) |
| `sa3-train-check` | Replay the official SA3 trainer capture; exits 77 when the fixtures or the base DiT are absent |
| `yue2-preprocess` | Audio folder to cached YuE2 VAE latents and a manifest. Skips `*.engine.wav` (old server conversion-cache leftovers, duplicates of real tracks), as the dataset scanner does |
| `yue2-tokenize` | Fill a YuE2 manifest's codec ids. `--dump-mert` also writes `codes/<stem>.mert.f16`, the tokenizer head's exact instance-normed `[T25, 1024]` MERT input, for head-training experiments. `--dump-mert-blocks 8,12,16` adds `codes/<stem>.mert.bNN.f16` per Conformer block, same interpolation and instance norm (block 20 is the plain file) |
| `yue2-align` | Fill word timings for the AR lyric-cursor loss |
| `yue2-guide` | One audio file to a source guide (`--audio`, `--out`, `--topk 64`, `--lufs -14`): the real-audio tokenizer's top-K codes per 25 Hz frame, read by the YuE2 semantic stage through `guide_path` (`yue2/yue2-guide.h`) |
| `yue2-sheet` | Fill the ABC lead sheet with SheetSage2; `--melody-only` serves cover inference, while training keeps full score by default |
| `yue2-nar-train` | Train a YuE2 NAR LoRA. `--manifest` may repeat (all caches train as one set); `--companion` merges `nar_lora_joint_v9` under the NAR first, as the server does at render time, and the export records it in `companion` metadata. `--audio-loss <w>` adds an audio-domain term on low-noise steps, the clean-latent estimate decoded through the frozen VAE and scored against the source recording ([training internals](training-internals.md#yue2-nar-audio-domain-loss)) |
| `yue2-ar-train` | Train a YuE2 AR (composer) LoRA |
| `yue2-prepare-aitk`, `yue2-import-aitk-cache` | Build or import caches for joint training |
| `yue2-joint-train` | YuE2 AR and NAR joint training. `--eval-base-loss` trains nothing: it prints the base planner CE and decoder flow MSE per song (the Optimise phase). `--eval-adapted --resume <record> [--eval-dataset <held-out dataset.json>]` also trains nothing: it restores the checkpoint's adapters and prints base vs adapted planner CE and decoder MSE per song ([training internals](training-internals.md)). `--planner-gate-every N [--planner-gate-min-epochs 5 --planner-gate-patience 3 --planner-gate-epsilon 0.001]` freezes the planner on a held-out CE plateau (needs `--holdout-items` and `--nar-extra-steps`; [training internals](training-internals.md#held-out-planner-gate)). `--resume` restores optimizer state exactly; older 8-bit records load with a note ([training internals](training-internals.md)) |
| `yue2-optim-check` | Optimizer self-check |
| `yue2-batch-check` | CPU self-check of the AR sequence layouts the joint trainer builds, no model needed |
| `heartmula-prepare` | Sample list (audio, tags, lyrics) to HeartCodec codes and prompt ids, one sample per track, none cut ([HeartMuLa training](#heartmula-training)) |
| `flash-prepare` | Labelled album folder to Flash LM training tokens and optional DiT latents ([Flash album preparation](#flash-album-preparation), [flags](../../engine/docs/ARCHITECTURE.md#ace-train-reference)) |
| `flash-rerank` | The base Flash LM picks among the head's top 8 tokens per frame of a `flash-prepare` corpus, in place ([Flash album preparation](#flash-album-preparation), [flags](../../engine/docs/ARCHITECTURE.md#ace-train-reference)) |
| `flash-lm-train` | Train an ACE Music Flash LM LoRA on `flash-corpus` songs ([Flash LM LoRA training](#flash-lm-lora-training); [flags](../../engine/docs/ARCHITECTURE.md#ace-train-reference)) |
| `flash-dit-train` | Train an ACE Music Flash DiT LoRA on songs with exact tokens and latents ([Flash DiT LoRA training](#flash-dit-lora-training); [flags](../../engine/docs/ARCHITECTURE.md#ace-train-reference)) |
| `heartmula-train` | Train a HeartMuLa backbone LoRA from a prepared cache; `--stop-after` and `--resume` drive checkpoint previews; `--eval` scores the base or adapters on held-out samples instead ([HeartMuLa training](#heartmula-training)) |
| `roundtrip` | One track through a backend's training encode and straight back to audio, to hear what an adapter can learn from it ([Training roundtrip](#training-roundtrip)) |
| `spike` | Phase-0 evidence runs |

`yue2-prepare-aitk --caption-dropout-trigger <text>` sets the exact style text
for caption-dropout prefixes, without an "in the style of" wrapper. The value
must be one line, at most 128 bytes; CR, LF and NUL are rejected. If omitted,
the dropout style is the bare `--trigger` value, or empty when neither is set.
Preparation tokenizes these prefixes; `yue2-joint-train --caption-dropout <p>`
selects them during training. HOT-Approved uses this preparation flag with the
trigger, falling back to the dataset slug. Older prepared datasets need
re-preparing; the server invalidates the old Fixed recipe preparation cache.

The engine prepared dataset reader accepts manifests up to 1 GiB and 16 GiB of latent payload; it holds all latents in RAM. The server limits YuE2 manifests to 256 MiB; split larger datasets. `ace-train yue2-preprocess` writes `format: "yue2-preprocess-v2"`, where each clip names its source row by `source_index` instead of repeating the source's caption, lyrics, path, genre, bpm and key; a clip row drops from about 1.9 KB to about 0.4 KB, so the 256 MiB limit moves from roughly 300 hours of 10 s clips to over 1,000. Readers still accept v1 manifests, whose clips carry the text inline. The prepared `dataset.json` still stores prefix token arrays per item.

Every prepared track must fit the 24,576-token context in full, because the
planner trains on the whole song: the longer prompt prefix, plus the ABC sheet,
plus the frame count and three markers (or twice the 1500-frame decoder window
plus five, if that is larger). Preparation and the dataset reader apply the
same rule (`dataset_detail::context_tokens` in `yue2-aitk-dataset.h`).
Preparation leaves out a track that does not fit and prints
`[yue2-prepare] NOTE: <track> needs N tokens, over the 24576-token YuE2 context; skipped`.
The note goes on to break the total down (style and lyrics, score, audio length
and frames) and says to shorten the song or train it without its score.
A prompt token fault (an empty prefix, a token outside the vocabulary) fails the
dataset with `song <id>: <reason>`.
It fails only when no track fits. If the reader rejects the prepared manifest,
the error carries the reader's reason after `prepared manifest failed reader roundtrip:`.

The flash-attention training ops these trainers use come from the HOT-ggml fork
below. How the Training Studio drives these subcommands, and the design decisions
behind them, are in [training-internals.md](training-internals.md).

## The ggml fork

`engine/ggml` is a submodule pinned to the `hot-step-0.29` branch of HOT-ggml, a fork of
ggml-org/ggml. Every HOT-Step change to ggml is a commit on that branch, so a checkout and
build leave `engine/ggml` clean and nothing is applied at configure time.

| Change | What it changes |
|---|---|
| CPU fused snake | One CPU kernel for the mul → sin → sqr → mul → add snake chain |
| `alloc-free-blocks` | Raises ggml-alloc's per-chunk free-block table from 256 to 1024 entries |
| `bf16-out-prod` | CUDA `out_prod` accepts a BF16 `src0` |
| `bf16-mul-mat-grad` | A BF16 `MUL_MAT` weight operand may carry a gradient, which the YuE2 trainer's BF16 GEMMs need |
| `cudagraph-log` | Env-gated trace of CUDA graph decisions |
| `f16-f32-accumulate` | CUDA F16 GEMMs accumulate and write in F32 on every architecture |
| `flash-attn-train` | Adds `GGML_OP_FLASH_ATTN_TRAIN` and `_BACK`, with `ggml-cuda/fattn-train.{cu,cuh}` |
| CUDA BF16 flash-attn-train | BF16 Q/K/V kernels for the fused training attention on sm_80+, for an explicit `GGML_PREC_BF16` request |
| `metal-acc-set-cpy` | Metal non-inplace `ACC`/`SET` copy every column |
| `metal-bin-threads` | Raises the Metal binary-op threadgroup cap |
| `metal-im2col-ic` | Adds a separate Metal im2col kernel for the VAE's 1D convolutions |
| Metal training ops | Metal kernels for the ops YuE2 joint training runs (fused training attention, `CONVROT8`, `BF16_ROUND`, `RMS_NORM_BACK`, `REPEAT_BACK`, `OUT_PROD`, `SILU_BACK`), CPU `CONVROT8` kernels, and optional hints on the fused attention op |
| `metal-kquant-cpy` | Metal copies K-quants to F32 and F16, so a YuE2 LoRA trains on a K-quant base |
| `mm-backward` | Env-gated dtype-agnostic `MUL_MAT` backward (`GGML_BACKWARD_MM=1`) |
| `quant-cpy-kquant` | CUDA `CPY` reaches ggml's generic quant-to-F32 converter, so K-quants can be cast |
| `sched-unplaced-log` | Logs the node no backend accepts before the scheduler's `cur_backend_id != -1` assert |
| `zz-yue2-convrot8` | Adds the `GGML_OP_CONVROT8` and `_BACK` ops for YuE2 ConvRot training, with `ggml-cuda/convrot8.{cu,cuh}`; the Metal training ops add CPU and Metal kernels |
| `zzz-yue2-bf16-round` | Adds the `GGML_UNARY_OP_BF16_ROUND` unary op |
| `zzzz-vulkan-train-ops` | Vulkan `BF16_ROUND` and `FLASH_ATTN_TRAIN`/`_BACK`, with `vulkan-shaders/fa_train_*`; what the YuE2 joint trainer needs on Vulkan |
| BF16 training speed-ups | CUDA (`cuda-bf16-round-fuse`, `cuda-bf16-round-defer`, `cuda-bf16-storage`, `cuda-gemm-bf16-store`, `cuda-bf16-producer-store`, `bf16-round-elide`, `bf16-round-inplace`, `fa-train-cuda-hints`) and Metal (`metal-out-prod-smem`, `metal-cpy-transpose`, `metal-bf16-round-producer`, `metal-mul-mm-half-prepass`) work for the YuE2 trainer. Most are bit-identical, and most have an environment switch that turns them off |
| RPC patch-level check | The RPC client refuses a server without the fork's ops |

The quant-to-F32 copy launch fix that used to be `cpy-q-occupancy` is upstream now.
[ggml-fork.md](ggml-fork.md) explains each change in depth, with the measurements behind it,
and how to change ggml.

Two rules that bite:

- Never edit `engine/ggml` in place. A change there is not what CI or users build, and
  `verify-hooks.ps1` (Hook 17) refuses a dirty or off-pin submodule. Commit it to the fork
  and move the gitlink.
- A checkout from before the fork caches the old ggml-org URL in `.git/config`, so a plain
  `git submodule update` cannot find the pinned commit. Run
  `git submodule sync -- engine/ggml` first.

## HOT-Step endpoints

Routes `ace-server` adds on top of upstream's `/lm`, `/synth`, `/understand`, `/vae`
(VAE encode or decode), `/job`, `/health`, `/props`, `/logs` and `/`. Request and
response details are in [the endpoint reference](../../engine/docs/ARCHITECTURE.md#endpoints).

| Route | Purpose |
|---|---|
| `POST /codes-decode` | Render LM audio codes to audio (no server caller) |
| `POST /warm` | Preload a DiT, VAE and adapter |
| `GET /jobs` | List every job in the table |
| `GET /plugins` | Lua plugin registry |
| `GET /vram` | GPU memory use (CUDA and ROCm; zeros elsewhere) |
| `GET /models/loaded` | Modules resident in the model store |
| `POST /models/unload` | Evict one module by label |
| `POST /models/restore-policy` | Undo a `?keep_loaded=1` switch |
| `POST /hissyfilter` | Hissyfilter post-filter (see [Hissyfilter](#hissyfilter)) |
| `POST /pp-vae-reencode` | Round-trip audio through the post-processing VAE |
| `POST /sa3-refine` | Stable Audio 3 SDEdit refine of a finished track |
| `POST /sa3-synth` | Stable Audio 3 generation from noise (see [Stable Audio 3 sampling](#stable-audio-3-sampling)) |
| `GET /sa3/props` | SA3 readiness, sample rate, prompt token limit and adapter catalogue |
| `GET /worker-drain` | Answers once the worker queue ahead of it has finished |
| `POST /supersep/separate`, `GET /supersep/progress`, `GET /supersep/result`, `GET /supersep/serve`, `POST /supersep/release`, `POST /supersep/recombine` | Stem separation jobs |
| `POST /spectral-lifter` | Spectral Lifter clean-up (CPU) |
| `GET /mm3/props`, `POST /mm3/warm`, `POST /mm3/unload`, `POST /mm3/select-model` | MM3 status, residency and quant selection |
| `POST /mm3/synth`, `GET /mm3/job`, `GET /mm3/take`, `GET /mm3/stream` | MM3 generation, progress, ensemble takes, live audio |
| `POST /mm3/refine` | MM3 latent refiner on any audio (progress and result through `/job`; see [MM3 latent refiner](#mm3-latent-refiner-audio-in-audio-out)) |
| `POST /mm3/tokenize-check`, `POST /mm3/imatrix` | MM3 prompt token count, imatrix collection for `quantize` |
| `POST /mm3/preflight`, `POST /heartmula/preflight` | Dry-run VRAM admission for a synth body: `fits`, `passes`, `refused` or `unknown`, with the bytes. They run on the HTTP thread, never load, and answer `unknown` while the GPU worker runs a job. Behind `POST /api/generate/preflight` ([API contracts](api-contracts.md#vram-preflight)) |
| `POST /mm3/voc-decode`, `/mm3/dit-forward`, `/mm3/flow-sample`, `/mm3/depth-frame`, `/mm3/cond-encode`, `/mm3/lm-plan`, `/mm3/synth-e2e` | MM3 bring-up and parity endpoints. They run GPU work outside the job queue; do not build features on them. `/mm3/lm-plan` with `"eos_trace": true` returns per-take EOS statistics; add `"eos_watch": [codes]` for `watch_p`, the per-iteration probability summed over those semantic codes (repeats count once) |
| `GET /yue2/props`, `POST /yue2/warm`, `POST /yue2/unload`, `POST /yue2/select-model` | YuE2 status, residency, quant and adapter selection |
| `POST /yue2/synth` | YuE2 generation (progress and result through `/job`) |
| `POST /yue2/tokenize-check`, `POST /yue2/imatrix`, `POST /yue2/align` | YuE2 prompt check, imatrix collection, lyric forced alignment |

## Headless smoke test

`node tools/engine-smoke.mjs` renders two fixed-seed instrumentals with
`ace-synth --check`, one 10 s and one 7.33 s (patch padding and ragged VAE tiles), and
exits 1 unless both pass, each WAV is fresh and exactly frames x 1920 samples long, and
the engine log yields per-stage times. No app, server or UI is
involved. It resolves the models folder through `server/scripts/data-paths.ts`
(override with `--models <dir>`), uses `acestep-v15-turbo-BF16.gguf` (override with
`--dit <file>`), and writes requests, WAVs and logs to a per-run folder under
`logs/engine-smoke/`, pruning run folders older than a day.
`--self-test` renders six tracks, corrupts five inside ace-synth (NaN, subnormal,
silence, DC, clip), forces a write failure, and passes only if every fault is caught.
The block-based monitor chain has its own test, `engine/tests/test-monitor-chain.cpp`
(odd block sizes, decaying tail, subnormal count); how to run it is in the
engine-dev-loop skill. The checks and thresholds are in
[engine/docs/ARCHITECTURE.md](../../engine/docs/ARCHITECTURE.md#ace-synth-reference).
Engine hand-offs carry its `[Check Batch0]`, `stages:` and `wav:` lines and the
`ENGINE SMOKE:` verdict as the render receipt.

## Related

- [engine/docs/ARCHITECTURE.md](../../engine/docs/ARCHITECTURE.md): request JSON, generation modes, CLI flags, endpoints
- [architecture.md](architecture.md): the three tiers and how requests flow between them
- [building.md](building.md): build scripts, toolchains, optional SDKs
- [plugins-authoring.md](plugins-authoring.md): writing Lua plugins
- [training-internals.md](training-internals.md): the training system

## Release data paths

Release engine executables and shipped plugins remain app-owned. The server passes the data folder plugin overlay through `--user-plugins` and supplies absolute model and tool paths. Downloaded runtime libraries live under `<data folder>/tools/runtime`. See [Data folder and upgrades](../user/data-folder.md).

## HeartCodec CPU parity probe

`heartcodec-probe` (`engine/tools/heartcodec-probe.cpp`) checks the HeartCodec
RVQ, flow transformer and Euler solver, scalar decoder, and assembled 48 kHz
stereo waveform against fixed-input NPY reference fixtures. It loads only the
GGML CPU backend. F16 model weights execute in F32 to match the reference
baseline; the shared RVQ remains F32. This probe does not add an app backend.

The decoder uses 372-code chunks, a 320-code hop, 104 latent frames of context
and a stereo crossfade. Short inputs repeat before decoding and trim to exactly
3840 samples per input code. Supplied noise makes cross-runtime parity possible
without requiring identical random generators.

Run `heartcodec-probe --self-test` for geometry, overlap, CFG, cancellation and
input guards. For numerical checks, use `--mode rvq`, `velocity`, `latent`,
`scalar` or `decode` with `--models <component-directory>` and
`--fixtures <case-directory>`. `--trace <output-directory>` saves and compares
each intermediate during decode. See the CLI reference in
[ARCHITECTURE.md](../../engine/docs/ARCHITECTURE.md).
