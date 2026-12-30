# Engine request and CLI reference

YuE2 `style` and `lyrics` can both be empty. `codec_ids` without `abc` skips score
planning, even if `cot` is enabled. With `continue_codec_ids: true`, these raw IDs in
`[0, 32768)` become a forced prefix followed by sampled semantic frames. Recording
continuations send `cot: "off"` and one song; NAR variations remain available.

This page is the reference for the engine's request JSON, generation modes, CLI
flags and HTTP endpoints. For how the engine is put together (binaries, pipelines,
hook files, plugins, adapters, TensorRT, training, the HOT-ggml fork), read the
engine guide: [docs/dev/engine.md](../../docs/dev/engine.md).

Building the engine: [docs/dev/building.md](../../docs/dev/building.md).
Model files and where to get them: [docs/user/models.md](../../docs/user/models.md).

Everything here was checked against `engine/src/request.cpp`,
`engine/tools/hot-step-server.cpp`, `engine/src/minimax/mm3-request.h`,
`engine/src/yue2/yue2-request.h` and the CLI sources in `engine/tools/`. When the
code and this page disagree, the code wins; fix the page.

## Request JSON reference

The ACE-Step request (`AceRequest`, `engine/src/request.h`) is one JSON object. It
is read by `ace-lm`, `ace-synth` and `ace-understand`, and by ace-server's `/lm`,
`/synth`, `/understand`, `/vae` and `/codes-decode`. Missing fields keep their
defaults. `/lm` and `/understand` return the same shape, so their output can be fed
straight to `/synth` or `ace-synth`.

```json
{
    "caption":              "",
    "negative_prompt":      "",
    "lyrics":               "",
    "bpm":                  0,
    "duration":             0,
    "keyscale":             "",
    "timesignature":        "",
    "vocal_language":       "",
    "seed":                 -1,
    "lm_batch_size":        1,
    "synth_batch_size":     1,
    "lm_temperature":       0.85,
    "lm_cfg_scale":         2.0,
    "lm_cfg_cutoff_ratio":  1.0,
    "lm_top_p":             0.9,
    "lm_min_p":             0.0,
    "lm_cfg_min_p":         0.0,
    "lm_cfg_logprob":       false,
    "lm_cfg_rescale":       0.0,
    "lm_top_k":             0,
    "lm_rep_penalty":       1.0,
    "lm_rep_window":        64,
    "lm_rep_mode":          "presence",
    "lm_dry_base":          1.75,
    "lm_dry_min_len":       3,
    "lm_negative_prompt":   "",
    "lm_seed":              -1,
    "use_cot_caption":      true,
    "lm_mode":              "generate",
    "audio_codes":          "",
    "inference_steps":      0,
    "guidance_scale":       0.0,
    "shift":                0.0,
    "custom_timesteps":     "",
    "dit_sliding_window":   -1,
    "audio_cover_strength": 1.0,
    "cover_noise_strength": 0.0,
    "cover_noise_method":   "",
    "repainting_start":     0,
    "repainting_end":       -1,
    "repaint_injection_ratio": -1,
    "repaint_crossfade_frames": -1,
    "task_type":            "text2music",
    "track":                "",
    "latent_shift":         0.0,
    "latent_rescale":       1.0,
    "lss_strength":         0.0,
    "lss_var_thresh":       0.15,
    "lss_dc_remove":        true,
    "output_format":        "mp3",
    "peak_clip":            10,
    "mp3_bitrate":          128,
    "synth_model":          "",
    "lm_model":             "",
    "vae":                  "",
    "adapter":              "",
    "adapter_scale":        1.0,
    "adapters":             [],
    "adapter_sections":     [],
    "lm_adapter":           "",
    "lm_adapter_scale":     1.0,
    "postprocess_plugin":   "",
    "pp_vae_reencode":      false,
    "get_lrc":              false
}
```

`GET /props` returns every `AceRequest` field with its default under `default`,
including the seed-breeding, solver and DCW fields described below that this block
leaves out.

Two more fields are parsed but not used for dispatch: `solver` (default `"euler"`)
and `stork_substeps` (default 10). `solver` only appears in a log line. On ace-server
the solver comes from `infer_method` and `stork_substeps` from the sideband (see
[ace-server sideband fields](#ace-server-sideband-fields)). The `dcw_scaler`,
`dcw_high_scaler` and `dcw_mode` keys are also read into `AceRequest`, but the
sampler only acts on the sideband copy, which needs `dcw_enabled`.

### Text conditioning

**`caption`** (string). Style, mood, instruments. Fed to the LM and to the DiT text
encoder. `/lm` rejects an empty caption. `/synth` and `ace-synth` require one except
for `lego`, `extract` and `complete` (and, on `/synth`, `cover` and `repaint`).

**`negative_prompt`** (string, default `""`). When non-empty, it is encoded as the
DiT's unconditional branch for CFG.

**`lyrics`** (string, default `""`). Three states:

- `""`: the LM writes lyrics from the caption.
- `"[Instrumental]"`: no vocals. The parser also forces `vocal_language` to
  `"unknown"`, which is what the DiT was trained with.
- Anything else: used as written. The LM only fills missing metadata.

### Metadata (the LM fills what is unset)

**`bpm`** (int, `0` = unset).

**`duration`** (float seconds, `0` = unset). The LM's FSM constrains it to 10 to 600
seconds. If a request reaches the DiT with no duration, it renders 30 seconds.

**`keyscale`** (string, `""` = unset), for example `"C major"`, `"F# minor"`.

**`timesignature`** (string, `""` = unset). The numerator only: `"4"` for 4/4.

**`vocal_language`** (string, `""` = unset). `""` lets the LM detect it, `"unknown"`
means no specific language, any other code is used as given.

### Seeds and batching

**`seed`** (int64, `-1` = random). Seed for the DiT's Philox noise; the low 32 bits
are used. Resolved once per input request.

**`seed_b`** (int64, `-1` = off) and **`seed_blend`** (float 0 to 1, default 0). Seed
breeding: the initial DiT noise is a slerp from the `seed` noise toward the `seed_b`
noise (each batch item treated as one vector, normalized lerp when nearly parallel).
`0` gives `seed` exactly, `1` gives `seed_b` exactly. Synth batch items offset
`seed_b` by the same `+i` as `seed`. API field names on `/api/generate`: `seedB`,
`seedBlend`.

**`seed_blend_end`** (float 0 to 1, default `-1` = off). Seed morph: when set with
`seed_b`, the blend varies along the latent time axis. The noise is `[T, C]`
time-major; frame `f` is slerped on its own (per-frame vector across channels) at
`w(f) = seed_blend + (seed_blend_end - seed_blend) * smoothstep(f / (T-1))`, so a
song can start as one seed and end as the other. API field: `seedBlendEnd`.
Per-frame morph is not the same as whole-item breeding even at a constant blend (each frame is slerped on its own), so when `seed_blend_end` equals `seed_blend` the engine uses the whole-item breeding path.

**`lm_seed`** (int64, `-1` = unset). Seed for the LM sampler. On ace-server `/lm`, an
unset `lm_seed` follows `seed`, and a random value is drawn if both are unset. Batch
item `b` of `/lm` gets `lm_seed + b`.

**`lm_batch_size`** (int, default 1). Number of LM variations. `ace-lm` clamps it to
1..9; ace-server clamps it to 1..`--max-batch`.

**`synth_batch_size`** (int, default 1). DiT variations per request, each with
`seed + i`. The total across a `/synth` batch is clamped to 9.

The rules:

1. Each input request runs as if it were the only one.
2. `seed = -1` resolves to one random value per input request.
3. `lm_batch_size = N` produces N LM outputs; `synth_batch_size = N` produces N DiT
   outputs with consecutive seeds.
4. LM output `b` comes back as a standalone request (`lm_batch_size` 1) carrying
   `seed + b` (from a random base when `seed` is -1), `seed_b + b` when `seed_b` is
   set, and `lm_seed + b`.

### LM sampling (`ace-lm`, `/lm`)

**`lm_mode`** (string, default `"generate"`). `generate` fills metadata and lyrics
and writes audio codes. `inspire` turns a short query into metadata and lyrics, no
codes. `format` turns caption and lyrics into metadata and lyrics, no codes. Any
other value is rejected.

**`lm_temperature`** (float, default 0.85). Applies to both phases.

**`lm_cfg_scale`** (float, default 2.0). LM classifier-free guidance. Always active
in phase 2 (audio codes). Phase 1 turns CFG off whenever it writes free text (lyrics
or the CoT caption), so it only applies there when lyrics are given and
`use_cot_caption` is false. `1.0` disables it.

**`lm_cfg_cutoff_ratio`** (float, default 1.0). Fraction of code tokens that use CFG.
`0.5` runs CFG for the first half of the tokens only.

**`lm_top_p`** (float, default 0.9). Nucleus cutoff. `1.0` disables it.

**`lm_top_k`** (int, default 0). `0` disables top-k.

**`lm_min_p`** (float, default 0 = off). Code phase only: after top-p, drop every code
whose probability is under `lm_min_p` times the top code's.

**`lm_cfg_min_p`**, **`lm_cfg_logprob`**, **`lm_cfg_rescale`** (defaults 0, false, 0).
Opt-in CFG refinements for the code phase (`engine/src/lm-cfg-extras.h`).
`lm_cfg_min_p` blends only codes the conditional pass gives at least that fraction of
its top probability; the rest keep their conditional logit. `lm_cfg_logprob` blends
log-softmax rows instead of raw logits. `lm_cfg_rescale` (0 to 1) pulls the blended
row's spread back toward the conditional row's. All off keeps the plain blend. The
speculative (draft model) path ignores `lm_min_p` and these three and logs a warning,
as it does for the repetition penalty.

**`lm_rep_penalty`** (float, default 1.0 = off). Repetition penalty over recently
emitted audio codes, to break code loops.

**`lm_rep_window`** (int, default 64). Lookback in codes (64 codes is about 13 s at
5 Hz).

**`lm_rep_mode`** (string, default `"presence"`). How the penalty is applied:
`presence` penalises each distinct code in the window once, `frequency` raises the
penalty to the power of the occurrence count, `dry` penalises only codes that would
extend a verbatim repeat. Unknown values fall back to `presence`.

**`lm_dry_base`** (float, default 1.75) and **`lm_dry_min_len`** (int, default 3).
`dry` mode only: growth per extra matched code, and matched codes before any penalty.

**`lm_negative_prompt`** (string, default `""`). Negative caption for phase 2 CFG.
Empty uses a caption-less unconditional prompt.

**`use_cot_caption`** (bool, default true). When true the LM rewrites the caption
through CoT and that version goes to the DiT. When false the caption is kept as
written.

**`audio_codes`** (string, default `""`). Comma-separated 5 Hz FSQ code IDs. When set
in `generate` mode the LM is skipped and the DiT decodes these codes.

### DiT sampling (`ace-synth`, `/synth`)

**`inference_steps`** (int, `0` = auto). Auto is 8 on a turbo DiT and 50 otherwise.
Clamped to 300.

**`guidance_scale`** (float, `0` = auto). Auto is 1.0 (no CFG). A value above 1.0 on
a turbo model is kept, with a warning in the log.

**`shift`** (float, `0` = auto). Timestep shift, `t' = s*t / (1 + (s-1)*t)`. Auto is
3.0 on turbo and 1.0 otherwise. On ace-server, `-1` computes a shift from duration
and step count instead (between 1 and 6, centred on 3).

**`custom_timesteps`** (string, default `""`). Comma-separated descending timesteps,
for example `"0.97,0.76,0.615,0.5,0.395,0.28,0.18,0.085,0"`. Overrides
`inference_steps` and `shift`, and a scheduler plugin. The last value is the
endpoint, so N values give N-1 steps. On ace-server the sideband copy of this field
wins, and it drops the last value only when that value is `0`, so end the list with
`0`.

**`dit_sliding_window`** (int, default -1). Window override, in tokens (12.5 per
second), for the DiT's sliding-window attention layers. `-1` keeps the model's value,
`0` makes every layer full attention, a positive value sets the window. Larger than
the trained window is out of distribution.

**`latent_shift`**, **`latent_rescale`** (float, defaults 0.0 and 1.0). Applied to the
DiT output before VAE decode: `latent * latent_rescale + latent_shift`.

**`lss_strength`** (float, default 0 = off), **`lss_var_thresh`** (default 0.15),
**`lss_dc_remove`** (default true). Latent Spectral Suppressor: before VAE decode,
latent channels whose relative variance is under `lss_var_thresh` are attenuated
toward `1 - lss_strength`, with optional per-channel DC removal.

### Source audio and tasks

**`task_type`** (string, default `"text2music"`). One of `text2music`, `cover`,
`cover-nofsq`, `repaint`, `lego`, `extract`, `complete`. See
[Generation modes](#generation-modes).

**`track`** (string, default `""`). Stem name for `lego`, `extract` and `complete`.

**`timbre_reference_window`** (bool, default false). Experimental timbre reference
selection for both raw `ref_audio` and pre-encoded `ref_latents`. Repeat short
inputs to at least 30 seconds, then join the centre 10 seconds of each third.
The resulting reference has 750 frames at 25 Hz. Raw audio is selected before
VAE encoding; cached whole-file latents are selected after loading. The default
retains whole-file conditioning. Node accepts `timbreReferenceWindow` on an ACE
generation request; there is no UI control.

**`timbre_reference_strength`** (float, default 1.0, clamped to 0-1). Blends the
condition encoder's timbre token between the no-reference token (0) and the
reference's token (1). 1 is bit-identical to a request without the field; 0 is
bit-identical to a request without a reference. Non-finite values are ignored.
Applies to every ACE task that reads a timbre reference, covers included.

ACE synth fails on non-finite DiT output, latent post-processing or decoded
audio. The `[Synth-Finite]` diagnostic names the stage and invalid-value count;
Node includes it in the generation failure. No output is saved for that job.

**`audio_cover_strength`** (float, default 1.0). Fraction of DiT steps that see the
source as context. Below 1.0 the remaining steps switch to silence context and the
text2music instruction.

**`cover_noise_strength`** (float, default 0.0). Starts diffusion from a blend of
noise and the clean source latents instead of pure noise, when the task uses a
source context. `1.0` starts close to the source.

**`cover_noise_method`** (string, default `""`). How the schedule is shortened for
`cover_noise_strength`. `""` truncates the early steps. `"rescale"` runs the same
number of steps as truncate, rebuilding the selected scheduler's schedule across the
reduced range. With `custom_timesteps` set, `"rescale"` truncates.

**`repainting_start`**, **`repainting_end`** (float seconds, defaults 0 and -1).
Region for `repaint` and `lego`. A negative start outpaints before the source; an
end past the source outpaints after it; `-1` means the end of the source.

**`repaint_injection_ratio`** (float 0-1, default -1 = unset), **`repaint_crossfade_frames`**
(int latent frames, default -1 = unset). Seam controls for `repaint` and `lego`. The
ratio is the fraction of DiT steps that overwrite the frames outside the region with
the noised source, so the region is generated against the real neighbours. The
crossfade blends that many 25 Hz frames each side of the region from the generated
output to the source, and the latent and audio splices then start outside that band.
Either key turns the controls on. Unset keeps the hard splice at the region edge. The
TRT sampler ignores both.

### Output

**`output_format`** (string, default `"mp3"`). `mp3`, `wav16`, `wav24` or `wav32`.
`ace-synth` uses it for the file extension and format. `/synth` uses it when the URL
has no `?format=`.

**`peak_clip`** (int, default 10). Output normalisation percentile: `0` is plain peak
normalisation, `10` clips the top 0.001 %, `999` clips the top 0.1 %.

**`mp3_bitrate`** (int, default 128). Used by `/vae` and `/codes-decode`. `/synth`
and `ace-synth` use the `--mp3-bitrate` flag instead.

**`get_lrc`** (bool, default false). Runs an extra DiT pass for cross-attention
alignment and produces LRC lyric timestamps. ace-server returns the first track's
LRC, base64-encoded, in the `X-LRC-Text` header of the `/job` result.

**`postprocess_plugin`** (string, default `""`). A Lua postprocess plugin to use for
VAE decode instead of the built-in tiled decoder. An unknown name, or a plugin whose
`process()` fails, falls back to the built-in decoder.

**`pp_vae_reencode`** (bool, default false). Round-trips this request's audio through
the post-processing VAE. In a batch, only the entries that set it are re-encoded.
Without a PP-VAE model `/synth` returns 400, and a failed encode or decode fails the
job. `ace-synth` loads no PP-VAE, so it refuses the field. The app does not send it:
it calls `/pp-vae-reencode` instead, and both together would process the audio twice.

### Models and adapters

**`synth_model`** (string). DiT file name from the registry. Empty keeps the loaded
DiT on ace-server, or takes the first one.

**`lm_model`** (string). LM file name for `/lm` and `/understand`. Same fallback.

**`vae`** (string). VAE file name for `/vae` and `/codes-decode`. `/synth` selects its
VAE with the sideband field `vae_model` instead; `ace-synth` always uses the first VAE
in the registry.

**`adapter`** (string), **`adapter_scale`** (float, default 1.0). One DiT adapter: a
name from `--adapters`, or on ace-server an absolute path to a `.safetensors` file or
an adapter directory (`adapter_model.safetensors` or `lokr_weights.safetensors`).

**`adapters`** (array). A stack of DiT adapters; when non-empty it replaces `adapter`.
Each entry is a name or path string, or an object:

```json
{ "name": "my-adapter", "scale": 0.8, "gain_curve": [0.0, 1.0, 1.0], "gain_domain": "steps" }
```

`gain_curve` is an optional list of gains sampled uniformly over the run;
`gain_domain` is `"t"` (flow-matching time, the default) or `"steps"` (fraction of
steps). Curves are applied per step and never baked into weights, so changing them
does not reload the model.

**`adapter_sections`** (array). Per-section adapter masking. One object per lyric
section, `{ "weights": [...], "size": n }`: `weights` holds each stacked adapter's
scale for that section and `size` is a relative length hint. Active with two or more
adapters, or with any stack that uses gain curves. Forces `adapter_mode` to
`runtime`.

**`lm_adapter`** (string), **`lm_adapter_scale`** (float, default 1.0). A runtime LoRA
for the ACE-Step planner LM: a name from `<adapters>/lm/` or a path. `/lm` fails the
job if the name does not resolve.

### ace-server sideband fields

`/synth` reads these with a second parser (`parse_server_fields`). They are not part
of `AceRequest`, so `/lm` does not echo them back. When `/synth` receives an array,
only the first object's sideband fields are read.

| Field | Default | Meaning |
|---|---|---|
| `vae_model` | `""` | VAE from the registry. Empty takes the first non-ONNX VAE. A name ending in `.onnx` is a 400: ONNX decoding was removed |
| `emb_model` | `""` | Text encoder from the registry |
| `infer_method` | `"euler"` | Solver plugin name. Unknown names fall back to `euler` |
| `scheduler` | `""` | Scheduler plugin name, or `composite:<a>+<b>:<crossover>:<split>` to blend two. Empty uses the shift schedule; an unknown name uses `linear` |
| `guidance_mode` | `"apg"` | Guidance plugin name. Unknown names fall back to `apg` |
| `plugin_params` | `{}` | Plugin parameters, `{"pluginName:key": value}`. Values may be strings, numbers or booleans |
| `cfg_interval_start`, `cfg_interval_end` | 0, 1 | Inclusive diffusion timestep bounds for ACE guidance; outside uses conditional prediction. Inverted bounds disable guidance. Restricted intervals disable velocity caching. |
| `retake_variance`, `retake_seed` | 0, -1 | Variance-preserving initial-noise mixing; zero leaves noise unchanged, one uses the retake seed alone. -1 resolves randomly only when variance > 0. |
| `guidance_mode: "adg"` | opt-in | ACE base-model angle guidance; needs guidance > 1 and a null conditioning embedding. Implemented by the GGML and TensorRT samplers. |
| `apg_momentum`, `apg_norm_threshold` | 0.75, 2.5 | APG tuning |
| `stork_substeps`, `beat_stability`, `frequency_damping`, `temporal_smoothing` | 10, 0.25, 0.4, 0.13 | Copied into the solver state |
| `cfg_cutoff_ratio` | 1.0 | Fraction of DiT steps that run CFG |
| `cache_ratio` | 0.0 | Fraction of middle steps that reuse the previous velocity instead of a forward pass |
| `custom_timesteps` | `""` | Same as the request field; `ops_build_schedule` prefers this copy |
| `dcw_enabled`, `dcw_mode`, `dcw_scaler`, `dcw_high_scaler` | false, `"low"`, 0.1, 0.0 | Wavelet-domain sampler correction. `dcw_mode` is `low`, `high`, `double` or `pix` |
| `latent_shift`, `latent_rescale` | 0.0, 1.0 | Same as the request fields |
| `denoise_strength`, `denoise_smoothing`, `denoise_mix` | 0.0, 0.7, 0.25 | Post-VAE spectral denoiser. Uses the `--noise-profile` noise profile when one was loaded |
| `adapter_mode` | `"merge"` | `merge`, `runtime` or `runtime_lowrank` |
| `adapter_runtime_quant` | `"bf16"` | Runtime delta precision: `bf16`, `q8_0` or `q4_0` (`q4_k` is read as `q4_0`). A tensor whose input width is not a multiple of 32 stays BF16 |
| `adapter_runtime_dora` | false | Runtime modes: DoRA magnitude rescaling for DoRA adapters, including runtime paths forced by adapter windows or sections. Merge mode is unchanged. A non-boolean value is ignored. The Node field is `adapterRuntimeDora`, sent only when true |
| `adapter_merge_lowvram` | false | Merge mode: requantise merged weights to the base type instead of F32 |
| `adapter_group_scales` | all 1.0 | Object with `self_attn`, `cross_attn`, `mlp`, `cond_embed`, `time_embed`, `proj_in` |
| `adapter_section_align_at` | 0.55 | Fraction of steps before per-section masks are rebuilt from cross-attention alignment. `<= 0` keeps the proportional map |
| `adapter_section_isolation` | 0.0 | 0 to 1 penalty on self-attention across section boundaries |
| `rebase_source`, `rebase_beta` | `""`, 0.0 | Nudge adapted weights toward the adapter's training base: a DiT name from the registry, and the strength. Merge and runtime modes; skipped with per-section masking |
| `concepts` | `[]` | Concept steering vectors: `{"name", "path", "target": "dit" or "lm", "alpha", "layers": [...]}` |
| `concept_extract` | none | `{"out", "name", "positive", "negative", "target_class", "pairs", "null_ref", "top_k"}`. Turns the job into a paired harvest that writes a concept GGUF instead of audio. Needs `out`, `positive` and `negative` (each a string or an array of strings); `pairs` defaults to 24, `top_k` to 4 |
| `seed_strength` | 0.0 | Repaint only: bias the region's initial noise toward the `seed_latents` multipart part |
| `evict_lm` | false | Free the LM before loading the synth pipeline |
| `vae_chunk` | 0 | Per-request VAE tile size (`0` keeps the loaded value) |
| `batch_cfg` | -1 | `0` splits CFG into two forwards, `1` batches them, `-1` keeps the default |
| `stream_mode` | false | Removed with the ONNX streaming pipeline. `true` (or `"true"`, `"1"`) is a 400 |

### MiniMax-Music3 request (`POST /mm3/synth`)

Parsed by `mm3_parse_synth_request` in `engine/src/minimax/mm3-request.h`. Type errors
are reported, not ignored.

| Field | Default | Meaning |
|---|---|---|
| `caption` | required | Structured caption. Markdown formatting is cleaned before use |
| `lyrics` | `""` | Empty means instrumental |
| `duration` | required unless `max_frames` | Seconds. Rendered at 25 frames per second, capped at 9000 frames, and a sampled plan also at the LM's 10240-position context minus the prompt tokens (logged as `frames capped`). Forced codes replay as given, with a warning past the context |
| `max_frames` | none | Frame count; wins over `duration` |
| `seed` | -1 | `-1` draws a random seed |
| `ar_seed` | -1 | Separate seed for the planner stage; `-1` ties it to `seed` |
| `steps` | checkpoint (30) | Flow steps, 1 to 1000 |
| `cfg_flow` | checkpoint (1.7) | Flow CFG, above 0 up to 100 |
| `flow_uncond_interval` | 1 | 1 to 16. Above 1, the unconditional branch runs only every Nth step |
| `flow_hop_frames` | checkpoint (100) | Flow window hop in frames, 100 to 160 against the 200-frame window. Longer hops overlap less, so there are fewer windows and less flow work; the carry and seam crop scale with the overlap. Absent is the exact reference |
| `get_wav_bits` | 16 | 16, 24 or 32 |
| `get_lrc` | false | Lyric timestamps from the LM's alignment heads |
| `get_ar_codes` | false | Keep the planner codes on the job (`GET /mm3/job?id=&ar=1` or `GET /mm3/take?...&ar=1`) |
| `dit_backend` | `"ggml"` | `ggml` or `tensorrt` |
| `dit_precision` | `"bf16"` | `bf16` or `fp8`. With `tensorrt`, `fp8` uses the experimental FP8 MLP engine (own base engine and refit cache); ignored by `ggml` |
| `dit_fp8_calib` | `<models>/mm3/mm3-dit-trt.fp8.json` | FP8 activation calibration JSON. The server sends the one it ships, `server/src/data/mm3-dit-trt.fp8.json` |
| `depth_fused` | true | Fused depth-decoder graph with GPU sampling |
| `infer_method`, `scheduler`, `guidance_mode`, `plugin_params` | `""`, `""`, `""`, `{}` | Lua plugins for the flow stage. Empty keeps the native Euler path and plain CFG. `guidance_mode: "apg"` uses native APG |
| `flow_shift` | 1.0 | Above 0 up to 20. Only used with a scheduler plugin |
| `apg_norm_threshold` | 2.5 | 0 to 100 |
| `lm_temperature`, `lm_top_k`, `lm_top_p` | 1.0, 0, 0.0 | Planner sampling. `lm_top_k` 0 uses the checkpoint's value. In the AR cache key when any is off its default |
| `lm_rep_penalty`, `lm_rep_window`, `lm_rep_mode`, `lm_dry_base`, `lm_dry_min_len` | 1.0, 320, `"dry"`, 1.75, 15 | Planner repetition penalty, in 25 fps frames. In the AR cache key when the penalty is on |
| `takes` | 1 | Songs from one planner pass, 1 to 8, clamped to the checkpoint's row budget. Take t uses `seed + t`; fetch with `GET /mm3/take` |
| `lm_kv_q8` | false | Store the planner's KV cache as Q8_0: about half the VRAM, about 7% slower per step at 300 s, and a different (equally valid) plan from the same seed. `MM3_LM_KV_TYPE` overrides it. In the AR cache key when on. `/mm3/lm-plan` takes it too. `/mm3/synth` also turns it on by itself when stage 1 would not fit (the VRAM fit, `mm3-vram-fit.h`): Q8_0 first, then with `stop_after_first_eos` fewer candidates per round, down to 1; no fit fails the job before loading. GET `/mm3/job` reports `lm_kv_type`, `fit_takes` (candidates per round as run, 0 while queued) and `vram_note` when the fit changed either. CUDA builds only; `MM3_VRAM_BUDGET_GB` replaces the measured budget |
| `require_eos`, `stop_after_first_eos`, `eos_rounds`, `min_frames` | false, false, 4, 0 | Natural-ending controls. `eos_rounds` is 1 to 16; `min_frames` drops plans shorter than that |
| `eos_handoff`, `handoff_seed` | false, absent | Base handoff, with `require_eos` and an LM adapter: when round 1 ends fewer takes than wanted, its capped takes (in take order, until the count is met) are cut at a lyric cue, the base model re-reads the prefix on its own KV cache and samples on, and a take that ends renders as its own audio up to the cue plus the base plan's audio after it (1 s crossfade). The job JSON adds `takes_rescued`, and per take `rescued`, `handoff_cue_s`, `handoff_eos_s` and `handoff_seed`. `handoff_seed` (tests) replaces the continuation seed, otherwise `take seed XOR 0x9E3779B97F4A7C15`. `/mm3/lm-plan` takes `handoff_cue: true` (with `lrc`) and returns `handoff_cut` / `handoff_cue` per take |
| `reuse_ar` | false | Reuse the previous planner output when every planner input matches |
| `forced_frame_hiddens_file`, `save_frame_hiddens`, `frame_hiddens_save_path` | | Load or save the planner output as a `.mm3hiddens` file |
| `forced_semantic`, `forced_acoustic` | | Replay captured codes; `forced_acoustic` has 7 entries per semantic entry. `forced_semantic` alone pins content and samples the acoustic codes from the caption. A `-1` entry is a free frame. Both arrays with no bias and no free frame replay in one teacher-forced pass instead of the frame loop (`MM3_FORCED_REPLAY=0` forces the loop) |
| `forced_continue` | false | With `forced_semantic`: after the last pinned code (a code `>= 0`; trailing `-1` frames count as free) the LM samples freely with EOS allowed, up to `duration`, instead of stopping at the end of the array. Semantic-only or both arrays, single take. Refused when `duration` (or the LM context) leaves no free frame after the last pinned code. Absent or false = the forced length, unchanged |
| `lm_force_bias` | absent | Semantic-only soft forcing, 0 to 1000: adds this to the forced code's guided logit and samples instead of pinning. Absent = hard pin. With a bias or a `-1` frame, `forced_acoustic` is refused |
| `lm_guide_file`, `lm_guide_scale`, `lm_guide_k`, `lm_guide_outside`, `lm_guide_gate_file`, `lm_guide_trace_file` | absent, 0.5, 0, 0 | Source guide: a Y2GD file from `ace-train mm3-codes`/`mm3-launder --guide-k N` (top N encoder codes and log-softmax per frame). Each draw mixes `(1 - scale) * p_LM + scale * p_encoder` over the candidates (`yue2_guide_apply`). `lm_guide_k` 0 uses every candidate in the file; `lm_guide_outside` at -100 or below allows candidates only. The gate file is raw f32, one scale multiplier per frame. The trace file receives per-frame JSON (rank of the drawn code, overlap, LM mass on the candidates, gap, surprise). Length = guide frames, EOS masked. Exclusive with `forced_semantic` and `forced_frame_hiddens_file`. Scale 1 with k 1 reproduces the hard pin exactly |
| `lm_depth_greedy`, `lm_state_fix` | false, 0 | Probes on guided frames, read only with `lm_guide_file`. `lm_depth_greedy` takes argmax acoustic codes. `lm_state_fix` moves the conditional hidden row until the drawn code is in its top 10: 1 = depth decoder input, 2 = emitted stream 0, 3 = both. The LM's KV cache never sees the moved row, but under 1 or 3 the acoustic codes it produces are fed back |
| `lm_guide_seconds` | absent | With `lm_guide_file`: keep only the first N seconds of the guide (Cover Studio trim) |
| `lm_blend_file`, `lm_blend_amount` | absent, 0 | State blend. A `.mm3hiddens` block (for a cover, its launder's, from `mm3-launder --keep-hiddens`). Each emitted frame's hiddens, all 8 streams, move `amount` (0 to 1) of the way toward the same frame of the block before the flow sees them; frames past its end are left alone. The LM never sees the blend. Refused with `forced_frame_hiddens_file` |
| `lm_guide_product` | absent | Probe, read only with `lm_guide_file`. 0 to 4: replaces the probability mix with a product rule on the candidates only, `a * ln p_encoder + ln p_LM`, the LM side from its logits before the conditional top-k. Scale and outside are unused. At scale 0 with outside hard, a frame whose candidates all fell outside the LM's top-k re-admits them at those same logits instead of ending the song |
| `a2a_source`, `a2a_strength`, `a2a_hold`, `a2a_source_seconds` | absent, 0, 0, absent | Audio to audio (Route B). The WAV or MP3 at the absolute path `a2a_source` is DAV-encoded once at job start, and each flow window starts at `t0 = a2a_strength` from the noised source, skipping the steps before it (SDEdit). 0 = off, 1 = the source back. `a2a_hold` (0 to 1) re-imposes the source at the top of that fraction of the remaining steps. `a2a_source_seconds` trims the source. Without forced codes or a saved plan the render length is capped to the source. Not in the AR cache key |
| `stream` | false | Emit audio per window for `GET /mm3/stream` |
| `lm_adapter` | `""` | Path to a PEFT LM adapter |
| `lm_adapter_mode` | `"runtime"` | `runtime` or `merge` |
| `lm_adapter_merge_gpu` | true | Merge mode: merge on the GPU |
| `lm_adapter_scale`, `lm_adapter_scale_attn`, `lm_adapter_scale_mlp`, `lm_adapter_scale_early`, `lm_adapter_scale_mid`, `lm_adapter_scale_late` | 1.0 each | Adapter scales, -4 to 4: overall, by module group, and by depth third |
| `lm_adapter_fade_in`, `lm_adapter_fade_out`, `lm_adapter_fade_len`, `lm_adapter_fade_floor`, `lm_adapter_fade_step` | 0, 0, 0, 0, 10 | Diagnostic: the app no longer sends these. Adapter strength along the song, in seconds: the base alone for the first `fade_in`, full strength for the body, then from `fade_out` a ramp to `fade_floor` (0 to 1, a multiplier on `lm_adapter_scale`) over `fade_len` (0 = a hard handoff), in `fade_step` steps (1 to 60). Times 0 to 360. In merge mode a plain LoRA or PiSSA adapter stays merged and the faded stretch subtracts the missing share in-graph; a DoRA adapter renders the fade in runtime mode, LoHa and HiRA ignore it with a log line. In the AR cache key when set. `/mm3/lm-plan` takes the same keys, plus `lrc: true` for each take's LRC |
| `lm_adapter_plan` | 1.0 | Plan dial, 0 to 1: how much the adapter plans the song. Below 1 each take gets a base CFG pair (adapter delta masked off), the semantic draw samples `base + plan * (adapter - base)` guided logits, and the depth decoder reads the adapter rows, so 0 = the base plans and the adapter sings. Doubles the LM rows and KV: up to 16 LM rows (4 takes with a CFG pair), and past 2 takes the cache only fits with `lm_kv_q8`. Runtime mode only; ignored with a log line in merge mode or for an adapter with an artist token or KV prefix. In the AR cache key below 1. `/mm3/lm-plan` takes it too |
| `lm_soft_off` | false | Run the adapter's weight delta without its artist token or KV prefix |
| `adapter_runtime_dora` | false | The same key ACE reads, here for the LM adapter: true recomputes a DoRA adapter's column norms at the dialled scale instead of its base scale |

Out-of-range planner sampling values are clamped, not refused. The ranges are
`lm_temperature` 0.05 to 4, `lm_top_k` 0 to 16385, `lm_top_p` 0 to 1,
`lm_rep_penalty` 1 to 2, `lm_rep_window` 0 to 4000, `lm_dry_base` 1.05 to 4 and
`lm_dry_min_len` 1 to 200.
The prompt is tokenized before the job is queued, so a prompt over the 5000-token
limit is a 400 that names the count. The response carries `id` (also as `job_id`),
the resolved `seed` (and `seed_str`, the same value as a decimal string, because a
64-bit seed does not survive a JavaScript number), the clamped `takes`, `ar_seed`
and the resolved sampling settings.

### YuE2 request (`POST /yue2/synth`)

Parsed by `yue2_parse_request` in `engine/src/yue2/yue2-request.h`.

| Field | Default | Meaning |
|---|---|---|
| `style` | required | Style tags |
| `lyrics` | `""` | Lyrics |
| `cot` | `"off"` | `off`, `melody` or `full`. `melody` and `full` run the ABC plan stage |
| `abc` | none | ABC text to use instead of running the plan stage |
| `plan_only` | false | Stop after the plan stage and return the ABC score. Needs `cot` other than `off`; cannot be combined with `abc` (unless `plan_continue`) or `semantic_only` |
| `plan_continue` | false | With `plan_only`: plan one section on from a kept score. `abc` (or, with `songs`, every entry's `abc`) is the score so far, ending in the label line of the section to write and its newline (`"% chorus\n"`); anything else is a 400. The planner prefills it after `ABC_START`, samples on, and stops before the next line that starts with `%`. The result `abc` is the prefix byte-for-byte plus the new section, which keeps its last newline. `stage_end_reasons.plan` is `section_end`, `eos` (`ABC_END` first) or `limit_hit`. `plan_max_tokens` caps generated tokens only. `/yue2/props` reports `plan_continue: true` |
| `plan_bpm` | 0 | Tempo of the planned score, a whole number from 0 to 400; 0 leaves it to the planner. The `Q:` line the planner draws is replaced with `Q:1/4=<plan_bpm>` before any note. Also accepted on each `songs` entry, where the top-level value is not used. Ignored under `plan_continue` and for a song with its own `abc` |
| `plan_follow_tags` | false | The plan stage writes one section per lyric section tag (a line opening with `[Tag]`), in tag order. Each label line the planner draws is replaced with `% <kind>`, the first structure word in the tag (`verse`, `pre-chorus`, `chorus`, `bridge`, `intro`, `outro`, `interlude`, `instrumental`, `solo`, ...; `verse` when there is none); a label after the last tag ends the plan, and an end before it opens the next tag's section. The returned score, and the ids the composer reads, carry each tag's own text (`% Verse 1`). A song without tags plans freely; ignored under `plan_continue`. `/yue2/props` reports `plan_follow_tags: true` |
| `semantic_only` | false | Stop after the semantic stage and return the codec ids |
| `semantic_retries` | 0 | 0 to 20. Redraws per song whose semantic stage runs away, up to 4 side by side; the first to end cleanly wins |
| `plan_cutoff` | 1.5 | 0 to 10. A stream past this x its plan's length + 20 s is a runaway (`limit_hit`); 0 = only the stage cap |
| `seed` | random | Song seed, a non-negative integer or a decimal string (for values past 2^53). Song i of a batch uses `seed + i` |
| `noise_seed` | `seed` | NAR noise seed, same encoding. Variation j uses `noise_seed + j` |
| `lm_batch_size` | 1 | Songs per request, 1 to 4 |
| `songs` | none | A batch of different songs: an array of 1 to 4 objects (up to 8 with `plan_only`), each with its own `style` (required), `lyrics`, `abc`, `seed` and `noise_seed`. Everything else comes from the request. Sets the batch size and cannot be combined with `lm_batch_size` above 1. Song i without a `seed` uses the request seed plus i. Tracks come back song-major in array order |
| `synth_batch_size` | 1 | Noise variations per song, 1 to 9 |
| `plan_<field>`, `semantic_<field>` | checkpoint | Per-stage sampler overrides. `<field>` is `temperature`, `top_p`, `top_k`, `repetition_penalty`, `penalty_window`, `min_tokens`, `max_tokens` or `min_p`. `semantic_max_tokens` goes up to 22500 (15 min); when the prompt leaves less of the model context, the stage shortens it and logs `music budget reduced`. `min_p` (0 to 1, default 0 = off) is not a checkpoint field: after top-p it drops every token under that fraction of the top token's probability |
| `cfg_min_p`, `cfg_logprob`, `cfg_rescale` | 0, false, 0 | Opt-in refinements of the semantic stage's logit CFG, as `lm_cfg_*` above. All off keeps the reference BF16 blend |
| `cfg_scale` | 1.01 with `cot: "off"`, else 1.0 | NAR CFG |
| `ode_steps` | checkpoint | NAR ODE steps |
| `ode_method` | `"midpoint"` | The only method implemented; any other value is a 400 |
| `infer_method`, `scheduler`, `plugin_params` | `""`, `""`, `{}` | Lua solver and scheduler for the NAR stage. Empty keeps native midpoint and the uniform grid. Only an allowlist runs: solvers `md_wasserstein_yue2`, `md_ancestral_yue2`, `md_latent_eq_yue2` and `md_tlie_yue2`; schedulers `md_ht_scheduler V3`, `md_plan_aware_yue2`, `md_plan_loose_yue2` and `md_plan_overdrive_yue2`. Any other name is a 400. `plugin_params` values must be strings, numbers or booleans |
| `postprocess_plugin` | `""` | Lua postprocess plugin for the VAE decode; empty, unknown or failing keeps the native decode |
| `lm_adapter`, `lm_adapter_scale`, `lm_type` | absent | The job's own model pick, with the [`/yue2/select-model`](#endpoints) rules, applied when the job starts. Absent keeps the current pick |
| `lyric_schedule` | off | Hides lyric sections from the semantic stage until their time on the score clock: `{"mode": "bias" or "mask", "bias", "abc", "lead_sec", "behind", "sections": [{"start_sec", "lyric": [c0, c1], "abc": [[c0, c1], ...]}], "blind": [{"from_sec", "to_sec", "lyric", "abc"}]}`. Spans are codepoint ranges into the request's `lyrics` and `abc`. Mode `bias` adds `bias` (-60 to below 0, required) to the hidden prompt rows' attention; mode `mask` hides them completely. `abc: true` also hides each section's score lines, `lead_sec` (0 to 30) reveals a section that long before its first note, and `behind` (-1 to 256, -1 = never) also hides sections more than that many before the current one. A blind window hides its spans while the composer writes frames from `from_sec` up to `to_sec`. Up to 256 sections, in score order, and 16 blind windows; at least one of the two |
| `nar_cache_ratio` | 0.0 | Fraction of middle NAR steps that reuse the last velocity |
| `nar_chunk_frames` | 0 | NAR chunk cap in frames (25 per second). 0 renders a normal song in one chunk |
| `end_threshold` | 0.0 | 0 to 1. Stop the semantic stage when the sampler puts this much probability on the end token |
| `end_bias`, `end_bias_from_sec`, `end_bias_ramp_sec` | 0.0 | Additive end-token bias (-50 to 50), when it starts, and its ramp |
| `guide_path` | none | Source guide file from `ace-train yue2-guide` (absolute path). Turns on source guidance for the semantic stage: per 25 Hz frame, the real-audio tokenizer's top-K codes for a recording |
| `guide_scale` | 0.5 | 0 to 1. Mixes the LM's distribution with the tokenizer's (renormalised over the candidates): `(1 - s) p_LM + s p_tok`. Roughly the share of frames that follow the source |
| `guide_k` | 0 | Candidates used per frame, 0 = every one the file holds |
| `guide_outside` | 0.0 | -1000 to 0. Additive penalty on codes outside the candidates; -100 or below makes the candidates the only legal codes |
| `guide_offset_sec` | 0.0 | Shift the source against the output, -3600 to 3600 s |
| `guide_allow_end` | false | Allow the end token while a guide frame is active |
| `guide_schedule`, `guide_schedule_power` | `"flat"`, 1.0 | Scale envelope over the guide: `flat`, `up`, `down`, `sin` or `inv_sin`, raised to the power |
| `guide_lfo`, `guide_lfo_period_sec`, `guide_lfo_depth`, `guide_lfo_phase` | `"off"`, 4.0, 0.0, 0.0 | Periodic scale modulation: `off`, `sine`, `triangle`, `saw` or `square`. Depth 1 swings the scale between 0 and its value |
| `codec_ids` | none | Semantic codes (0 to 32767) to render instead of sampling. Without continuation, single song and single variation only |
| `continue_codec_ids` | false | Treat `codec_ids` as a shared prefix for 1 to 4 songs and keep sampling after it, at any `cfg_scale`. No `semantic_retries` |
| `preview_max_frames` | 0 | Bound on semantic frames, 0 to 9000 (training previews) |
| `render_from_frame` | 0 | 0 to 22500. The NAR and VAE start at this codec frame (clamped to the stream), so the audio covers only the frames from it to the end. The composer still reads every frame. Section takes send their lead-in |
| `vae_variant` | `"standard"` | `standard`, `legacy`, `rs-x3` (Ruach Studio's YuE2-VAE-RS x3 decoder, `yue2-vae-rs-x3-*.gguf`), or `dec2x` (a local fine-tuned decoder; only when `yue2-vae-dec2x-*.gguf` is present) |
| `noise_source`, `noise_fixture_path` | `"native"` | Validation only: `fixture` reads NAR noise from a raw f32 file |
| `id` | `"yue2"` | Request label |

Progress and results for `/yue2/synth` use the shared `GET /job`.

For resumed batches, send `songs: [{style, lyrics, abc, seed}, ...]` with
`codec_ids`, `continue_codec_ids: true` and optionally `preview_max_frames`.
Each song needs its own explicit seed to identify its take; its `noise_seed`
defaults to that seed. Cover Studio uses one synthesis variation per song and
submits up to four songs at a time, so ten section takes use chunks of 4, 4 and 2.
The prefix, frame caps, repetition history and CFG state apply to every row.
Distinct prompts prefill separately; matching prompts copy the prefix KV rows
and logits. A lyric schedule replays the prefix in a batched decode.

Completed job status includes `tracks`, with one entry per audio part in part
order. Each entry has `song`, `variation`, `seed`, `noise_seed`, `frames`,
`audio_from` (the codec frame its audio starts at, 0 unless `render_from_frame` was set),
`end_reason` and `semantic_ids`. The audio result is a WAV for one track or
`multipart/mixed` for several tracks. Pair each part with its metadata, then
map by `song` and `seed`: a dropped song leaves a gap in the song indices.
Section takes reject the entire chunk if an expected track is missing or its
seed does not match. A row failure, including a prefix mismatch, fails the
whole engine job with one error. Seeds reproduce only at the same batch width;
song 0 at batch 4 can differ from the same seed at batch 1.

Under `--keep-loaded` the request's render half (NAR and VAE) runs on a second thread with
its own backend instance (`yue2-job.h`, the NAR lane) once the AR half has composed and
sealed the song, so the work thread can compose the next request meanwhile. The job's phase
reads `nar` from the handoff. The lane is skipped, and the render runs inline, when
`YUE2_NO_OVERLAP` is set, under ConvRot, with a Lua NAR solver or scheduler, or with less
than `YUE2_OVERLAP_MIN_FREE_GB` (default 4) of free VRAM. `GET /job` reports the choice as
`nar_render` (`lane` or `inline`), and the server hands its GPU lane to the next YuE2 job only
on `lane`. Warm, unload and select-model wait
for a render in flight before touching weights.

### MM3 latent refiner request (`POST /mm3/refine`)

Audio in, audio out: the terminusresearch latent refiner as a post-process on any
finished render. Parameters come in the query string and the body is the audio (WAV
or MP3, mono or stereo, any rate). The job runs on the shared FIFO worker.

| Query | Default | Meaning |
|---|---|---|
| `steps` | 32 | Bridge steps, a whole number 1 to 64 |
| `window` | 30 | Window length in seconds. 0 is direct mode: the whole clip as one sequence. Whatever the mode, the sequence the DiT attends over (the clip, or the window when it is shorter than the clip) is limited to 5168 frames (60 s), answered with 413 |
| `overlap` | 2 | Overlap between windows in seconds, 0 or more and shorter than the window. Window and overlap round to the 512-sample DAV hop, as in the package |
| `mix` | 1 | 0 to 1, audio domain, after the loudness match. 0 returns the input unchanged without loading a model (and without queueing) |

There is no seed: the bridge is deterministic. Answers: `200 {"id"}`; `400` for an
empty or undecodable body, a malformed or out-of-range parameter, or audio shorter than
0.5 s; `413` for direct mode past the frame limit; `501` when a pack file is missing
(the message names the pattern). Models are read from `<models>/mm3/`:
`mm3-refiner-refiner-*.gguf`, `mm3-refiner-mert-*.gguf`, `mm3-refiner-clap-*.gguf` (the CLAP
style vector, one per window), `mm3-enc-*.gguf` and `mm3-voc-*.gguf` (f32 or f16 first, else the
first by name).

Progress is `GET /job?id=`. `phase` is `queued`, `loading_refiner`, `refine_condition`
(`phase_step`/`phase_total` count windows; reported once each for the DAV encode pass, MERT
and CLAP), `refine_bridge` (DiT forwards done over windows x steps), `vae_decode`,
`encoding_output`, then `done`, `failed` or `cancelled`. A failed job adds `"error"`.
`POST /job?id=&cancel=1` is honoured between bridge steps and between phases.
`GET /job?id=&result=1` returns `audio/wav`, float32 stereo at the input rate and with the
input's frame count (a mono input comes back as identical channels). The result is the
refined audio with the input's integrated loudness (BS.1770) restored and clipped to
plus or minus 1, then mixed. Design, residency and checks: [docs/dev/engine.md](../../docs/dev/engine.md#mm3-latent-refiner-audio-in-audio-out).

### Stable Audio 3 request (`POST /sa3-synth`)

`/sa3-synth` reads its parameters from the query string (or form fields), not a JSON
body. It runs synchronously on the GPU worker and returns a WAV. `/sa3-refine` shares
the plugin and adapter parameters and adds its refine-only ones, which are documented
above its handler in `hot-step-server.cpp`.

| Parameter | Default | Meaning |
|---|---|---|
| `tokens`, `n_tokens` | required | The prompt as comma-separated T5Gemma token ids (the Node server tokenizes) and the count of real tokens. A missing or zero `n_tokens` is a 400 |
| `duration` | 30 | Seconds, at least 1; anything above 600 is cut to 600 |
| `steps` | 8 | 1 to 64 |
| `sampler` | `pingpong` | `pingpong` or `euler` |
| `seed` | from the clock | Unsigned 64-bit seed |
| `seed_b`, `seed_blend` | -1, 0 | Seed breeding, below |
| `synth_model` | `sa3-dit-BF16.gguf` | Generation DiT, below |
| `adapters` | none | `name:strength,name:strength`. Each needs `<models>/sa3-adapters/<name>.gguf`; a missing file or a name with a path in it is a 400 |
| `snapshot_run`, `snapshot_step`, `snapshot_scale` | none, none, 1 | Checkpoint previews, below |
| `solver`, `scheduler`, `guidance_mode`, `guidance_scale`, `plugin_params` | none, none, none, 1, none | Lua plugins. The solver parameter is `solver` here, where `/synth` uses `infer_method`; `plugin_params` is a JSON object string. `guidance_scale` is clamped to 1 to 20, and guidance runs only above 1. A full-loop solver needs `sampler=euler` |
| `postprocess_plugin` | none | Lua postprocess plugin for the decode |
| `sa3_lua_renoise` | 1 | `0` turns off the pingpong re-noise the engine wraps around a per-step Lua solver |
| `out_sr`, `out_fmt` | 44100, `s16` | Output rate (8000 to 192000) and WAV sample format |
| `backend` | auto | `gguf` or auto; `onnx` is a 400. Without `sa3-dit-BF16.gguf` the request is a 501 |
| `debug_zero_noise`, `dump_latent` | off | Validation only: zero noise, and a bare file name under `<models>/sa3-latents/` for the final latent |

Seed breeding: the whole pure-noise latent is slerped from the `seed` noise toward
the `seed_b` noise (same std::mt19937_64 gaussian at `seed_b`); `seed_blend` 0 gives
`seed` exactly, 1 gives `seed_b`. `seed_b` -1 is off. No effect on `/sa3-refine`.

Generation DiT: `synth_model` is a bare filename in the models root (the same field
name ACE uses for its DiT), for example `sa3-dit-Q8_0.gguf`. An empty or absent
value uses `sa3-dit-BF16.gguf`; so does a value that does not match
`sa3-dit-*.gguf` or names a file that is not installed, with the reason in the log.
A name containing `/`, `\` or `..` is a 400, and so is the training base
`sa3-dit-base-*` in any letter case. The `sa3-dit-*.gguf` match is case-sensitive,
so a differently cased name falls back to BF16 instead of caching the same file
under a second key. The response header `X-SA3-DiT` names the DiT that ran. The
store keys the SA3 model on the DiT path, so each quant caches as its own entry.
`/sa3-refine` takes no DiT parameter and always loads `sa3-dit-BF16.gguf`.

Checkpoint previews: `snapshot_run` (`<dataset>/<adapter>/<stamp>`), `snapshot_step`
(positive decimal) and `snapshot_scale` (finite float, default 1) load the captured
training export `snapshots/step-N.gguf` under the SA3 training runs root as an extra
adapter. Bad charsets, a file outside the root, a non-`dora-rows-v1` GGUF, an
inference base that differs from the loaded DiT or an unparseable scale return 400.
The public adapter names and `/sa3/props` are unaffected. Details:
[engine reference](../../docs/dev/engine.md#stable-audio-3-sampling).

### ACE Music v1 Flash request (`POST /flash/synth`)

A JSON body. It queues a job and returns `{"job_id", "streaming"}`; the shared `/job`
endpoints report progress and return the WAV, and `GET /flash/stream?id=` serves the live
audio of a streaming job. Every field but `caption` is optional, and a request with only
the first nine renders exactly as it did before the rest existed, using the same model
files (the default LM is now the installed Q8_0 one). Bad values are a 400.

| Field | Default | Meaning |
|---|---|---|
| `caption` | required | Up to 4,096 UTF-8 bytes |
| `lyrics` | empty | Up to 16,384 UTF-8 bytes. Empty or tags only is instrumental |
| `duration` | auto | 0.08 to 600 seconds; auto lets the plan choose (30 to 600) |
| `bpm`, `keyscale`, `timesignature`, `language` | plan chooses | BPM from 0.08 to 300, single-line key and metre, and a two- or three-letter language code |
| `plan_caption` | plan chooses | A description up to 2,048 characters after whitespace normalization. Replaces the written plan caption |
| `plan_caption_prompt` | `false` | Use the replacement caption in the score and music prompts. Requires `plan_caption` and refuses to cut a description and lyrics that exceed 4,096 characters with the headings |
| `depth` | 2 | LM core passes, 1 to 3 |
| `seed` | random | Unsigned 64-bit |
| `stream` | `false` | Render 30.72 s windows while the LM writes the music |
| `compose_only` | `false` | Stop after the music tokens: no DiT, no decoder and no WAV. The finished job has `flash_plan.music_codes` and the score. Cannot be combined with `stream` |
| `music_codes` | absent | 2 to 15,000 music tokens (0 to 32767, 25 per second) to render as they are, a YuE2 song's codes included. No LM weights load and nothing is written; the LM file is still needed for its tokenizer. The DiT reads `caption` (or `plan_caption`), `lyrics`, `bpm`, `keyscale`, `timesignature`, `language` and `duration` as the plan, with a missing BPM, key or metre as N/A and a missing duration as the length of the tokens. The WAV is always as long as the tokens: `duration` only tells the DiT what the plan said, which matters for a song that ended early. A song's own `music_codes`, plan and seed render the same samples again. The LM fields do nothing. Cannot be combined with `stream`, `compose_only`, `score_only` or `cases` |
| `score_only` | `false` | Stop after the plan and the score: no music tokens, no DiT and no WAV. The finished job has `flash_plan` (with an empty `music_codes`) and `abc`. Needs `abc` on; cannot be combined with `stream`. The ABC evaluation tool (`tools/flash-abc-eval/`) samples scores this way |
| `cases` | absent | With `score_only`: 1 to 32 songs, each `{"caption", "lyrics", "seed"}`, that share every other field. They replace the top-level `caption`, `lyrics` and `seed`. On CUDA up to four are written at once, on one copy of the LM's weights and as many as the free GPU memory holds, and each gets the plan and score it would get alone; elsewhere they are written one by one. `flash_plan.cases` lists them in order: the plan fields and `abc`, or `error` for one that failed |
| `loop_guard` | `true` | `false` turns off the music stage's phrase-loop rule and its 10 second hold, for music that repeats on purpose. A stuck run of one token is still dropped and resampled |
| `get_lrc` | `false` | Times each lyric line and `[section]` tag from the LM's attention while it writes the music. The LRC comes base64-encoded in the `X-LRC-Text` header of `/job?id=N&result=1`. The song is the same with it on or off. No header when the lyric is instrumental or empty, or the timing failed; neither fails the job |
| `score_guidance` | 1 | 1 to 20. Above 1, a second copy of the LM, with the same `lora` and dials, reads the music prompt without the score, and each music token is sampled from `u + w * (c - u)`: `c` is the logits with the score, `u` those without. The plan and score stages are untouched. Costs a second LM in GPU memory and about twice the music-stage time. At 1, or when the music has no score, nothing extra loads and the song is the same as before the field existed |
| `score_guidance_min_p` | 0 | 0 to 1. Guides only the tokens whose probability with the score is at least this share of the top one's; the others keep their logit. 0 guides them all |
| `cfg_scale` | 1 | 1 to 20. DiT guidance towards the caption and lyrics. Above 1 each DiT evaluation runs again on the null embeddings and APG combines the two, so the DiT takes about twice as long. Needs `flash-dit-null-embeds.gguf`; without it the request gets a 503 that names the file. At 1 the second pass never runs |
| `lm`, `dit`, `decoder` | engine default | File names from `GET /flash/props`. The default is the first listed: a Q8_0 LM (by its `general.file_type`) when installed, otherwise the largest file of each kind |
| `lora`, `lora_scale` | empty, 1 | Flash LM adapter safetensors path and strength from 0 to 2; applies to both streaming and non-streaming jobs |
| `lora_scale_attn`, `lora_scale_delta`, `lora_scale_mlp`, `lora_scale_early`, `lora_scale_mid`, `lora_scale_late` | 1 | LM adapter dials from 0 to 2, multiplied with `lora_scale`: per module group (full attention, gated delta net, MLP; Flash has no cross-attention) and per depth third. Thirds go by the ordinal of the 24 blocks that own adapter pairs (the looped core counts once), not by GGUF block id. Effective strength of a pair = file alpha/rank x `lora_scale` x group x third; all at 1 renders exactly as the single scale did |
| `lora_plan_scale` | 1 | 0 to 1, multiplied into `lora_scale` while the plan and the ABC score are written, so 0 gives a base-model plan and score and 1 the adapter's. The music stage always uses the full strength. Set in `compose()` between stages: no reload, the cached decode graph is dropped when the table changes. Ignored when `plan_lora` is set |
| `plan_lora` | none | Plan adapter: a second `flash-lm-train` adapter that writes the plan and the ABC score, while `lora` (if any) writes the music. `compose()` loads it first, then unloads it and loads `lora` before the music stage, which prefills the plan and score again under the music adapter. LoRA, DoRA and LoKr mix freely between the two |
| `plan_lora_scale` | 1 | 0 to 2, the plan adapter's whole strength (times its own alpha / rank; the group and third dials stay at 1). `lora_plan_scale` does not apply to it |
| `dit_lora`, `dit_lora_scale` | empty, 1 | Flash DiT adapter path and strength from 0 to 2 |
| `dit_lora_scale_attn`, `dit_lora_scale_delta`, `dit_lora_scale_mlp`, `dit_lora_scale_early`, `dit_lora_scale_mid`, `dit_lora_scale_late` | 1 | The same dials for the DiT adapter; thirds are by backbone layer (24 layers) |
| `sampling` | upstream's recipe | `{"plan": {...}, "abc": {...}, "music": {...}}`, each stage and field optional: `temperature` 0.05 to 2, `top_k` 1 to 1000, `top_p` 0.01 to 1, `penalty` 1 to 2, `window` 0 to 100. Defaults: plan 1.0 / 30 / 0.9 / 1.0 / 0, abc 0.7 / 30 / 0.9 / 1.005 / 100, music 1.0 / 100 / 0.95 / 1.2 / 50 |
| `abc` | `true` | `false` skips writing an ABC score |
| `score` | absent | Use this ABC verbatim for the music stage and skip score sampling. Requires a K: header and a complete bar, at most 32,768 UTF-8 bytes and 8,192 Flash tokens, without model delimiters |
| `sampler` | `midpoint` | `ab3`, `midpoint` or `euler`. Sets the default step count even with a Lua solver |
| `infer_method` | native | Lua step or full-loop solver name. A recognised name replaces the native sampler |
| `scheduler` | native | Lua scheduler name. Its time grid works with either a native or Lua solver |
| `flow_shift` | 1 | Scheduler shift from 0.01 to 20 |
| `plugin_params` | empty | Lua plugin parameters keyed as `pluginName:paramKey` |
| `steps` | 15 for `ab3`, 16 otherwise | 1 to 100 solver intervals. DiT forwards: AB3 steps + 1, midpoint 2 x steps, Euler steps |
| `redo` | 16 | 12, 16 or 32 overlap frames denoised again per streaming window |

Omit both plugin names to keep native sampling. An unknown name logs a
warning and falls back to the native solver or time grid for that field.

The completed job status carries `flash_plan` (`bpm`, `keyscale`, `timesignature`,
`duration`, `language`, `caption`, `music_end`, `music_codes`, and `models` with the LM, DiT and decoder file names that rendered it) and
`abc`. `music_end` says how the music token stage ended: the stop token the LM wrote, or `length`
or `context` when a limit cut it off. `music_codes` lists the music tokens that rendered the song
(0 to 32767, 25 per second), the same ids YuE2 takes as `codec_ids`. `warnings`, present only when needed, lists one line per
music-stage recovery (a stuck run of one token, or the last 10 seconds of a repeating phrase, dropped
and resampled), and one if a phrase still repeats after the third. The same lines
appear in the status JSON's top-level `warnings` as each one fires, while the job runs and after it
fails or is cancelled. Training Studio's checkpoint previews show it as "ended on its own". Details: [engine reference](../../docs/dev/engine.md).

## Generation modes

These apply to ACE-Step requests. The engine reads what is in the JSON: an empty
field means "fill it", a filled field means "keep it". Which LM call runs before the
DiT is the client's choice; the DiT side routes on `task_type` alone.

**Caption only** (`lyrics` empty). The LM runs phase 1 with the inspire instruction
to write lyrics and metadata through CoT, then phase 2 for audio codes. CFG is off in
phase 1. With `lm_batch_size > 1` each item runs its own phase 1, so the songs
differ.

**Caption and lyrics.** Phase 1 fills missing metadata (and, with
`use_cot_caption`, rewrites the caption), then phase 2 writes codes. Given metadata
is never overwritten.

**Everything given** (caption, lyrics, bpm, duration, keyscale, timesignature, and
`use_cot_caption` false). Phase 1 is skipped and the LM writes codes directly.

**Instrumental** (`lyrics` is `"[Instrumental]"`). Treated as lyrics given, so no
lyrics are written.

**Passthrough** (`audio_codes` set). The LM is skipped and the DiT decodes the codes.

**Cover** (`task_type: "cover"` with source audio). The source is resampled to
48 kHz, VAE-encoded, and put through an FSQ round trip (25 Hz to 5 Hz and back),
which loses fine detail, so the DiT reinterprets it freely.
`audio_cover_strength` sets how many steps see the source. The duration comes from
the source.

**Cover without FSQ** (`task_type: "cover-nofsq"`). The same, but the DiT gets the
clean 25 Hz latents and stays close to the source. Pairing it with the same file as
the reference audio is the usual setup.

**Repaint** (`task_type: "repaint"` with source audio). Regenerates the region from
`repainting_start` to `repainting_end` and keeps the rest. Outside the region the
source latents are spliced back before decode, and on the audio path the original
samples are spliced back after decode.

```json
{
    "task_type": "repaint",
    "caption": "Smooth jazz guitar solo with reverb",
    "lyrics": "[Instrumental]",
    "repainting_start": 10.0,
    "repainting_end": 25.0
}
```

**Lego** (`task_type: "lego"`, source audio and `track`). Generates a new
instrument layer in the context of a backing track. Takes an optional region.

**Extract** (`task_type: "extract"`, source audio and `track`). Isolates one stem.

**Complete** (`task_type: "complete"`, source audio and `track`). Builds a full mix
around an isolated stem. `track` can be a preformatted list such as
`"VOCALS | DRUMS"`.

Standard `track` names: `vocals`, `backing_vocals`, `drums`, `bass`, `guitar`,
`keyboard`, `percussion`, `strings`, `synth`, `fx`, `brass`, `woodwinds`.

| Task | Turbo DiT | Base or SFT DiT |
|---|---|---|
| text2music | yes | yes |
| cover, cover-nofsq | yes | yes |
| repaint | yes | yes |
| lego, extract, complete | runs, with a warning that turbo output is incoherent | yes |

The instruction the DiT receives per task is defined in `engine/src/task-types.h`.

## ace-lm reference

```
Usage: ace-lm --models <dir> --request <json> [options]

Required:
  --models <dir>         Directory of GGUF model files
  --request <json>       Input request JSON (carries lm_model)

Debug:
  --max-seq <N>          KV cache size (default: the model's, 8192 for ACE-Step 5 Hz)
  --no-fsm               Disable FSM constrained decoding
  --no-fa                Disable flash attention
  --no-batch-cfg         Split CFG into two separate forwards
  --clamp-fp16           Clamp hidden states to FP16 range
  --dump-logits <path>   Dump prefill logits (binary f32)
  --dump-tokens <path>   Dump prompt token IDs (CSV)
```

The LM comes from the request's `lm_model`, resolved against `--models`; empty takes
the first LM found. The input is never modified. Output is always numbered:
`request.json` produces `request0.json` .. `requestN-1.json`, one per
`lm_batch_size` item. `lm_mode` is honoured.

## ace-synth reference

```
Usage: ace-synth --models <dir> --request <json...> [options]

Required:
  --models <dir>          Directory of GGUF model files
  --request <json...>     One or more request JSONs (from ace-lm --request)

Optional:
  --adapters <dir>        Directory of adapter files (enables JSON adapter field)
  --src-audio <file>      Source audio (WAV or MP3)
  --ref-audio <file>      Timbre reference audio (WAV or MP3)

Audio encoding:
  --mp3-bitrate <kbps>    MP3 bitrate (default: 128)

Memory control:
  --vae-chunk <N>         Latent frames per tile (default: 1024)
  --vae-overlap <N>       Overlap frames per side (default: 64)

Debug:
  --no-fa                 Disable flash attention
  --no-batch-cfg          Split DiT CFG into two separate forwards
  --clamp-fp16            Clamp hidden states to FP16 range
  --dump <dir>            Dump intermediate tensors
  --check                 Check output for NaN/Inf, silence, DC and clipping;
                          exit 2 if any track fails
```

`--check` measures each track's raw float buffer before it is encoded (the WAV and
MP3 writers replace NaN/Inf with 0 and clamp to full scale, which would hide a
broken render) and prints one `[Check BatchN] PASS|FAIL` line with the values. A
track fails on any non-finite or subnormal sample, a peak below -60 dBFS, a per-channel mean
above 0.02, or more than 0.1% of samples past full scale. The env var
`HOTSTEP_CHECK_INJECT` (a comma list, one of `none`, `nan`, `subnormal`, `silence`,
`dc`, `clip` per track) corrupts tracks before the check so the checks themselves can be tested. ace-synth exits 1 when a
track produces no audio or its file fails to write, and 2 when a `--check` fails.
Setting `HOTSTEP_BCAST_TEST` or `HOTSTEP_KRON_TEST` makes ace-synth run a
model-free backend self-test (the per-section mask broadcast, or the LoKr
Kronecker apply) and exit with its result instead.

The first request picks the models: `synth_model` for the DiT (empty takes the first),
`adapter` or `adapters` from `--adapters`, and `output_format` for the output. The
text encoder and VAE are always the first in their registry bucket. All requests run
as one GPU batch, with `synth_batch_size` expanding each. Output is
`<request basename><index>.mp3` (or `.wav`), so `request0.json` gives
`request00.mp3`.

`--src-audio` supplies the source for cover, repaint, lego, extract and complete.
`--ref-audio` supplies a timbre reference for any task. Both are resampled to 48 kHz
and VAE-encoded.

The CLI reads only `AceRequest` fields. The sideband fields in
[ace-server sideband fields](#ace-server-sideband-fields) are not available here,
so sampling uses the default solver (`euler`) and guidance (`apg`).

```bash
# LM: request.json -> request0.json (metadata, lyrics, codes)
./ace-lm --models models --request /tmp/request.json

# DiT + VAE: request0.json -> request00.mp3
./ace-synth --models models --request /tmp/request0.json

# Cover from an existing song, no LM
./ace-synth --models models --request /tmp/cover.json --src-audio song.wav
```

## ace-understand reference

Reverse pipeline: audio in, then VAE encode, FSQ tokenize and the LM's understand
prompt. The output JSON is a request that `ace-lm` or `ace-synth` can take.

```
Usage: ace-understand --models <dir> --src-audio <file> [--request <json>] [options]

Required:
  --models <dir>          Directory of GGUF model files
  --src-audio <file>      Source audio (WAV or MP3, any sample rate)

Optional:
  --request <json>        Request JSON carrying model selection and
                          sampling params (lm_model, synth_model,
                          lm_temperature, lm_top_p, lm_top_k)

When no --request is given, understand defaults apply
(temperature 0.3, top_p disabled).

Output:
  -o <json>               Output JSON (default: stdout summary)

Memory control:
  --vae-chunk <N>         Latent frames per tile (default: 1024)
  --vae-overlap <N>       Overlap frames per side (default: 64)

Debug:
  --max-seq <N>           KV cache size (default: the model's, 8192 for ACE-Step 5 Hz)
  --no-fsm                Disable FSM constrained decoding
  --no-fa                 Disable flash attention
  --dump <dir>            Dump tok_latents + tok_codes (skip LM)
```

The DiT file supplies the FSQ tokenizer weights. The understand defaults only apply
when no request is given: a `--request` file, like the `request` part of
`/understand`, starts from the normal `AceRequest` defaults (temperature 0.85,
top_p 0.9) for any field it leaves out.

## ace-server reference

```
Usage: ace-server --models <dir> [options]

Required:
  --models <dir>          Directory of GGUF model files

Adapter:
  --adapters <dir>        Directory of adapters

Plugins:
  --user-plugins <dir>    Extra plugin root, scanned after the shipped plugins

Memory control:
  --keep-loaded           Keep models in VRAM between requests
  --vae-chunk <N>         Latent frames per tile (default: 1024)
  --vae-overlap <N>       Overlap frames per side (default: 64)

Speculative decoding:
  --draft-lm <path>       Path to 0.6B draft LM (auto-discovers if omitted)
  --no-draft              Disable draft model auto-discovery

Output:
  --mp3-bitrate <kbps>    MP3 bitrate (default: 128)

Server:
  --host <addr>           Listen address (default: 127.0.0.1)
  --port <N>              Listen port (default: 8080)
  --allow-origin <csv>    Extra browser origins allowed to call the server,
                          e.g. http://myhost:3001 (also env ACESTEPCPP_ALLOWED_ORIGINS)
  --allow-host <csv>      Extra hostnames accepted in the Host header, e.g. myhost
                          (case-insensitive, port ignored; also env ACESTEPCPP_ALLOWED_HOSTS)
  --max-batch <N>         LM batch limit (default: 4)
  --max-seq <N>           KV cache size (default: the model's, 8192 for ACE-Step 5 Hz)

Debug:
  --no-fsm                Disable FSM constrained decoding
  --no-fa                 Disable flash attention
  --no-batch-cfg          Split CFG into two separate forwards (LM + DiT)
  --clamp-fp16            Clamp hidden states to FP16 range
  --backend-check         Load GGML backends without models, print a JSON report, exit
```

The Host check refuses any Host header that is not loopback, an IP literal
(IPv6 may include a %zone), or the --host value. If the engine is reached by
hostname (a remote Node server with ACESTEPCPP_HOST=<name>, or a reverse
proxy), start it with --allow-host <name> (or ACESTEPCPP_ALLOWED_HOSTS).
When Node spawns the engine itself it passes ACESTEPCPP_HOST as --host, so a
hostname set there is already accepted. Browser pages served from another
origin also need --allow-origin.

Notes the usage text does not cover:

- `--backend-check` needs no `--models`. Its report lists each registered backend
  with its devices, the device the engine would pick, and every `ggml-*.dll` beside
  the exe with whether it registered; on Windows a DLL that did not register is
  named with its load error and the first import that could not be loaded. The
  release smoke test (`release/smoke-artifact.mjs`) decides pass or fail from it.
- `--noise-profile <wav>` is also accepted. It loads a noise profile for the
  spectral denoiser (`denoise_strength`).
- `--draft-lm` auto-discovery is disabled in the code; only an explicit path enables
  speculative decoding. The song must also fit the draft model's own KV cache (2048), about
  5 minutes less the prompt; a longer one is cut there and the log says so.
- An LM's `config.json` (or the copy inside its GGUF) can name its rate in `audio_code_hz`;
  without it the rate is 5. Only 5 Hz LMs are supported, and the engine refuses to load any
  other.
- `--max-seq` overrides the context length in the LM's config (`max_seq_len`, 8192 when it
  names none). A TensorRT engine also keeps to the length it was built for. The context holds
  the prompt and the song together. A song that would pass it is cut there, with a warning in
  the log. A prompt that fills it alone fails the job. For both this and a refused LM,
  `GET /job?id=` gives the reason in `"error"`. A raw TensorRT LM also reads at most 2048
  tokens of prompt.
- `/understand` keeps to the same context. The audio takes 5 tokens a second. The text that
  follows stops at 4096 tokens or when the context is full, with a warning in the log, and
  audio that fills the context alone fails the job.
- `--max-batch` is clamped to 1..9. It caps `lm_batch_size` on `/lm`; the LM's KV cache is
  sized per job to its own batch (two sets per song), so a batch-1 job uses the same memory
  at any `--max-batch`. Under `--keep-loaded`, a job with another batch size evicts the
  resident LM first.
- `--models` is scanned at startup, and its `onnx/` subfolder too. `--adapters` is
  scanned for DiT adapters and its `lm/` subfolder for planner-LM adapters.
- Lua plugins are scanned once at startup from `engine/plugins/` and then the
  project root's `plugins/`, each with `solvers/`, `schedulers/`, `guidance/` and
  `postprocess/` subfolders. `--user-plugins <dir>` is a third root with the same
  subfolders, scanned last; a user file that declares a shipped plugin's name
  replaces it, and any other duplicate keeps the first one loaded. The app passes
  `<data folder>/plugins` whenever it runs with a data folder, which a release
  always does; a dev checkout without a data folder passes nothing.
- The app starts ace-server on port 8085.

| Pipeline | Needs | Enables |
|---|---|---|
| LM | an LM GGUF | `/lm` |
| Synth | DiT, text encoder and VAE | `/synth`, `/warm` |
| Understand | LM, DiT and VAE | `/understand` |
| VAE | a VAE | `/vae` |
| Codes decode | DiT and VAE | `/codes-decode` |

Endpoints whose pipeline has no models return 501. With only MM3, YuE2 or Stable
Audio 3 weights present, the server still starts and serves those routes.

### Endpoints

All compute endpoints are asynchronous. They return `{"id":"<hex>"}` at once and put
the work on the single GPU queue.

```
POST /lm[?keep_loaded=1]         LM job. Body: AceRequest JSON. lm_mode picks
                                 generate, inspire or format. An array of
                                 requests is a mixed batch: several jobs' songs
                                 in one pass (generate only). They must agree on
                                 the LM and every sampling setting, carry no
                                 audio_codes, and their lm_batch_size total must
                                 fit --max-batch, or the call is a 400 naming the
                                 field. Results come back in request order, each
                                 song with its own seeds. Batched decode is not
                                 batch-invariant: a song's codes match its solo
                                 run for roughly the first 160 codes, as in a
                                 uniform batch, and the same batch and seeds
                                 repeat exactly. Phase 1 output matches solo.
POST /synth[?format=mp3|wav16|wav24|wav32][&keep_loaded=1]
                                 Synth job. Body: AceRequest JSON, or an array of
                                 them, or multipart/form-data with parts:
                                   request      JSON text (required)
                                   audio        source audio (WAV or MP3)
                                   ref_audio    timbre reference audio
                                   src_latents  raw f32 [T*64], replaces audio
                                   ref_latents  raw f32 [T*64], replaces ref_audio
                                   seed_latents raw f32 [T*64], see seed_strength
                                 Without ?format= the first request's output_format
                                 is used.
POST /understand                 Understand job. multipart/form-data: audio
                                 (required), request (optional JSON).
POST /vae                        VAE job. multipart/form-data: audio (encode,
                                 returns raw f32 latents) or src_latents (decode,
                                 returns audio), plus optional request JSON (vae,
                                 output_format, peak_clip, mp3_bitrate).
POST /codes-decode               Codes to audio. Body: AceRequest JSON with
                                 audio_codes (required), synth_model, vae,
                                 output_format, peak_clip.
POST /warm[?keep_loaded=1]       Preload. Body: {"dit", "vae", "adapter",
                                 "adapter_scale"}; adapter is a registry name.
                                 A no-op unless models are kept loaded: the job
                                 result is then {"warm":false,"reason"}.

GET  /job?id=N                   Status: {"status", "phase", "phase_step",
                                 "phase_total", "adapter_progress",
                                 "songs_done"}. status is running, done, failed
                                 or cancelled. songs_done is a YuE2 batch's bit
                                 mask of songs that finished the running stage,
                                 0 otherwise. YuE2 jobs add end_reason,
                                 stage_end_reasons, tracks and abc, and once
                                 composing ends nar_render: lane (the render
                                 runs on the NAR lane and the next job may
                                 compose) or inline (the render holds the
                                 worker).
GET  /job?id=N&result=1          Result. /lm and /understand: JSON array of
                                 AceRequest. /synth: one audio file, or
                                 multipart/mixed for a batch; the first track's
                                 LRC, base64-encoded, in the X-LRC-Text header
                                 when get_lrc was set.
GET  /job?id=N&latent=1          /synth: the first track's post-DiT latents, raw
                                 f32 [T*64].
POST /job?id=N&cancel=1          Cancel a job.
POST /job?id=N&drop_songs=MASK   YuE2 batch: take songs out (bit b = song b);
                                 the rest carry on. {"songs_dropped":MASK}.
                                 Tracks keep their batch song index.
GET  /jobs                       Every job in the table.

GET  /health                     {"status":"ok"}
GET  /worker-drain               {"status":"ok"} once everything queued on the
                                 worker before it has finished.
GET  /props                      version, models (lm, embedding, dit, vae),
                                 adapters, lm_adapters, cli (max_batch,
                                 mp3_bitrate), default (full AceRequest), presets
                                 (turbo, sft).
GET  /logs                       Server stderr as server-sent events, starting
                                 with up to the last 512 lines.
GET  /plugins                    Lua plugin registry.
GET  /vram                       {"used_mb", "total_mb", "free_mb"} (zeros on
                                 non-CUDA builds).
GET  /models/loaded              Resident modules: {"loaded": [{"label", "mb",
                                 "in_use"}]}.
POST /models/unload              Body {"label"}. Evicts one module.
POST /models/restore-policy      Undo ?keep_loaded=1. 409 when --keep-loaded was
                                 given on the command line.
GET  /                           Embedded web UI (gzip).
```

Post-processing and Stable Audio 3 endpoints. `/hissyfilter`, `/pp-vae-reencode`, `/sa3-refine` and
`/sa3-synth` answer synchronously, but their work runs on the GPU worker queue
behind any job already queued. `/spectral-lifter` runs on the HTTP thread. SuperSep
queues on the same worker and keeps its own job table, which has no eviction:
release a job when you are done with it. The `/sa3-synth` parameters are in
[Stable Audio 3 request](#stable-audio-3-request-post-sa3-synth).

```
POST /hissyfilter[?strength=0..1.5][&model=FILE][&out_fmt=s16|s24|f32]
                                 Body: WAV or MP3. Hissyfilter post-filter, output
                                 at the input's rate and length. strength defaults
                                 to 1; model is a file name looked up in
                                 <models>/flash and <models> on each request
                                 (default flash-hissyfilter-f16.gguf). 501 when it
                                 is not installed.
POST /pp-vae-reencode[?blend=0..1][&backend=gguf][&out_fmt=s16|s24|f32]
                                 Body: WAV. PP-VAE round trip on GGML. blend 0 is
                                 fully re-encoded, 1 is the original. Tiled by
                                 --vae-chunk and --vae-overlap.
                                 backend=onnx is retired and returns 400.
POST /sa3-refine?...             Body: WAV or MP3. Stable Audio 3 refine. Query
                                 parameters are documented above the handler in
                                 hot-step-server.cpp (tokens, n_tokens, strength,
                                 steps, sampler, seed, rms_match, env_match, mix,
                                 band_blend, band_freq, band_width, out_sr,
                                 backend, adapters, solver, scheduler,
                                 guidance_mode, guidance_scale, plugin_params,
                                 postprocess_plugin, sa3_lua_renoise,
                                 debug_zero_noise). backend is gguf or auto (both
                                 GGML); backend=onnx returns 400.
GET  /sa3/props                  SA3 availability (sa3-dit-BF16.gguf and the
                                 tokenizer), sample rate, prompt token limit and
                                 the adapters in <models>/sa3-adapters/.
POST /sa3-synth?...              Stable Audio 3 text to audio; returns WAV and an
                                 X-SA3-DiT header.
POST /supersep/separate?level=0..5
                                 Body: audio. Starts stem separation, returns {"id"}.
                                 Level 3 is retired and runs as 2.
GET  /supersep/progress?id=      Progress.
GET  /supersep/result?id=        Stem list.
GET  /supersep/serve?id=&stem=N  One stem as WAV.
POST /supersep/release?id=       Drop a job and free its stems.
POST /supersep/recombine         Body {"id", "stems": [{"index", "volume",
                                 "muted"}]}. Returns the mix as WAV.
POST /spectral-lifter?...        Body: WAV. Query: denoise_strength, noise_floor,
                                 hf_mix, transient_boost, shimmer_reduction.
```

`/hissyfilter`, `/pp-vae-reencode`, `/sa3-refine`, `/sa3-synth`, `/supersep/serve`,
`/supersep/recombine` and `/spectral-lifter` take `?out_fmt=s16|s24|f32` for the
returned WAV; the default is `s16`.

MiniMax-Music3 and YuE2 endpoints. Request fields for the two synth routes are in
[MiniMax-Music3 request](#minimax-music3-request-post-mm3synth) and
[YuE2 request](#yue2-request-post-yue2synth).

```
GET  /mm3/props                  MM3 files, config, what is loaded.
POST /mm3/warm, /mm3/unload      Load or free MM3 weights.
POST /mm3/select-model           Body {"lm", "depth", "cond", "dit", "voc"} quant
                                 tokens ("" = best available). A legacy "synth"
                                 key sets the four non-LM roles at once.
POST /mm3/synth                  MM3 job on the shared queue.
GET  /mm3/job?id=                MM3 progress: stage, window, seed, timings.
                                 &ar=1 returns the planner codes.
GET  /mm3/take?id=&take=N        Audio for one take of an ensemble render.
                                 &lrc=1 returns its LRC, &ar=1 its planner codes.
GET  /mm3/stream?id=             Live audio chunks of a running job (one reader).
POST /mm3/refine                 MM3 latent refiner job on the shared queue (audio in,
                                 audio out); progress and result through /job.
POST /mm3/tokenize-check         Prompt token count (5000-token limit).
POST /mm3/preflight              /mm3/synth body in; the stage-1 VRAM fit as a dry
                                 run: {verdict, need_bytes, free_bytes, budget_bytes,
                                 detail}. free_bytes unloads nothing; budget_bytes
                                 adds the idle ACE modules the job evicts and the
                                 other families Node frees before every render.
                                 "unknown" while the GPU worker runs a job.
POST /mm3/imatrix                Activation statistics for quantize --imatrix.
POST /mm3/voc-decode, /mm3/dit-forward, /mm3/flow-sample, /mm3/depth-frame,
     /mm3/cond-encode, /mm3/lm-plan, /mm3/synth-e2e
                                 Bring-up and parity endpoints. They run outside
                                 the job queue. /mm3/lm-plan also takes
                                 "caption" + "lyrics" (assembled like training)
                                 and "eos_trace": true (per-iteration EOS and
                                 emitted-code statistics for every take).
                                 With eos_trace, "eos_watch": [codes] adds
                                 watch_p to each take's trace: per iteration,
                                 the raw conditional probability summed over
                                 those semantic codes (repeats count once).

GET  /yue2/props                 YuE2 files, config, what is loaded.
POST /yue2/warm, /yue2/unload    Load or free YuE2 weights.
POST /yue2/select-model          Body {"vae_variant", "lm_type", "lm_adapter",
                                 "lm_adapter_scale"}; absent keys are left alone.
POST /yue2/synth                 YuE2 job; poll with GET /job.
POST /yue2/tokenize-check        Prompt assembly and token count, no GPU work.
POST /yue2/imatrix               Activation statistics for quantize --imatrix.
POST /yue2/align                 multipart: audio + lyrics. Forced alignment, run
                                 on the GPU worker.
```

Errors are JSON, `{"error":"message"}`, with a 4xx or 5xx status.

### Concurrency

One worker thread runs every GPU job in FIFO order: ACE-Step, MM3 and YuE2 jobs,
SuperSep separations, and the synchronous worker routes (`/pp-vae-reencode`,
`/sa3-refine`, `/sa3-synth`, `/yue2/align`, `/worker-drain`). The other `/mm3/*`
and `/yue2/*` routes, warm, unload and imatrix included, run on the HTTP thread. The
job table holds 32 entries; finished jobs are evicted oldest first and running
jobs never are. Each job has its own cancel flag, and a cancel during adapter
precompute takes effect between deltas.

`/sa3-synth` and `/sa3-refine` have no job id. They cancel when the client closes
the connection: both sampling loops check before every step, and a full-loop Lua
solver sees it as `on_step` returning true. A client that drops one of these calls
awaits `GET /worker-drain` to know the engine has stopped. Limits: a Lua `sample()`
that ignores `on_step`'s return runs to its last step, and model load, encode and
decode are not checked, so the drain waits for them.

By default the model store keeps one module in VRAM at a time. `--keep-loaded`
keeps everything resident for the life of the process; `?keep_loaded=1` does the
same from a request, until `POST /models/restore-policy`.

Request bodies are limited to 256 MB. Socket read and write timeouts are 600 s.

## neural-codec reference

ACE-Step VAE encoder and decoder as an audio codec: 48 kHz stereo to 64-channel
latents at 25 Hz and back.

```
Usage: neural-codec --vae <gguf> --encode|--decode -i <input> [-o <output>] [--q8|--q4]

Required:
  --vae <path>            VAE GGUF file
  --encode | --decode     Encode audio to latent, or decode latent to WAV
  -i <path>               Input (WAV/MP3 for encode, latent for decode)

Output:
  -o <path>               Output file (auto-named if omitted)
  --q8                    Quantize latent to int8 (~13 kbit/s)
  --q4                    Quantize latent to int4 (~6.8 kbit/s)
  --format <fmt>          WAV format: wav16, wav24, wav32 (default: wav16)

Output naming: song.wav -> song.latent (f32) or song.nac8 (Q8) or song.nac4 (Q4)
               song.latent -> song.wav

Memory control:
  --vae-chunk <N>         Latent frames per tile (default: 256)
  --vae-overlap <N>       Overlap frames per side (default: 64)

Latent formats (decode auto-detects):
  f32:  flat [T, 64] f32, no header. ~51 kbit/s.
  NAC8: header + per-frame Q8. ~13 kbit/s.
  NAC4: header + per-frame Q4. ~6.8 kbit/s.
```

NAC8 and NAC4 files start with an 8-byte header: the 4-byte magic (`NAC8` or
`NAC4`) and a uint32 frame count. A NAC8 frame is 66 bytes (an f16 scale and 64
int8 values); a NAC4 frame is 34 bytes (an f16 scale and 32 bytes of packed 4-bit
values). `--input` and `--output` are accepted as long forms of `-i` and `-o`.

```bash
./neural-codec --vae models/vae-BF16.gguf --encode --q4 -i song.wav -o song.nac4
./neural-codec --vae models/vae-BF16.gguf --decode -i song.nac4 -o song_decoded.wav
```

## mp3-codec reference

Standalone MP3 encoder and decoder. The encoder in `engine/mp3/` is the one
`ace-synth` and ace-server use for MP3 output. The mode follows the output
extension.

```
Usage: mp3-codec -i <input> -o <output> [options]

  -i <path>     Input file (WAV or MP3)
  -o <path>     Output file (WAV or MP3)
  -b <kbps>     Bitrate for MP3 encoding (default: 128)
  --format <f>  WAV format: wav16, wav24, wav32 (default: wav16)
```

```bash
mp3-codec -i song.wav -o song.mp3 -b 192
mp3-codec -i song.mp3 -o song.wav --format wav32
```

## ace-midi chords reference

ChordNet chord recognition, CPU only; no MuScriptor model is loaded. Design, admitted
rates, output schema and parity status: [ace-midi chords](../../docs/dev/engine.md#ace-midi-chords-chordnet).

```
Usage: ace-midi --chords <audio> --chord-model <gguf> --chord-vocab <tsv> [--out chords.json]
       ace-midi --validate-chords <capture dir> --chord-model <gguf> --chord-vocab <tsv>

  --chords <audio>           WAV or MP3 at any rate (exact from 22050 and 44100 Hz)
  --chord-model <gguf>       Five-fold f32 GGUF from engine/tools/convert-chordnet.py
  --chord-vocab <tsv>        Chord templates (server/src/data/lead-sheet/chordnet-templates.tsv)
  --out <file>               Segments JSON (default chords.json)
  --validate-chords <dir>    PARITY rows against a tools/lead-sheet-reference capture
```

Exit codes: 0 success (including a capture skipped for a recorded upstream rejection);
1 unreadable audio, model, templates or capture, or a failed parity row. Other source
rates print an approximation notice on stderr. `GGML_N_THREADS` sets the CPU thread count.

## ace-midi YourMT3+ reference

YourMT3+ end to end, and the native lead-sheet source built on it (YourMT3+ notes,
ChordNet chords and upstream's BPM). It loads no MuScriptor model. Design, JSON schema,
rejections, parity findings, placement and times:
[ace-midi YourMT3+](../../docs/dev/engine.md#ace-midi-yourmt3).

```
Usage: ace-midi --lead-sheet <audio> --yourmt3-model <gguf> --chord-model <gguf> --chord-vocab <tsv>
                [--out lead-sheet.json] [--device cpu] [--beat-model <dir> --abc-out <score.abc> [--abc-chordnet]]
       ace-midi --validate-yourmt3 <capture dir> --yourmt3-model <gguf> [--device cpu] [--yourmt3-dump <dir>]
       ace-midi --yourmt3-encode <audio> --yourmt3-model <gguf> [--device cpu]

  --lead-sheet <audio>        WAV or MP3 at any rate: notes, program-100 vocal, drums, ChordNet
                              chord segments and the librosa BPM in raw seconds, as one JSON
  --out <file>                lead-sheet JSON (default lead-sheet.json)
  --chord-model, --chord-vocab  ChordNet GGUF and templates, as for --chords
  --beat-model <dir>          Beat This! weights; needed for --abc-out
  --abc-out <score.abc>       also write the YuE2 ABC on the Beat This! grid: Vocal = program 100,
                              Ins = the busiest melodic instrument (or --abc-ins)
  --abc-chordnet              with --abc-out: ChordNet's labels in place of the template chords
  --beats-out, --abc-ins, --abc-melody-only and the tempo options apply as for --transcribe
  --yourmt3-model <gguf>      f32 GGUF from engine/tools/convert-yourmt3.py (local only)
  --validate-yourmt3 <dir>    PARITY rows against a tools/lead-sheet-reference capture: padded
                              waveform, spectrogram, pre-encoder, encoder, pre-decoder, prefill
                              and cached-step logits, token streams per batch; codec table,
                              merged notes, program-100 vocal, drums, BPM
  --yourmt3-dump <dir>        with --validate-yourmt3: write b<k>.{chained,fed}.<point>.f32 and
                              b<k>.{chained,fed}.tokens.json
  --yourmt3-encode <audio>    WAV or MP3 at any rate through the encoder; prints
                              PLACEMENT and TIMING lines, writes nothing
  --device auto|cpu|<name>    backend for YourMT3+ (default auto = best available); ChordNet
                              and the BPM run on the CPU
```

Exit codes: 0 success (including a capture skipped for a recorded upstream rejection, and
a lead sheet whose BPM or vocal is rejected: the JSON states why); 1 unreadable audio,
model or capture, non-finite logits, or a failed parity row; 2 a YourMT3 mode without
`--yourmt3-model`, or `--lead-sheet` without its models.

## ace-midi MIDI export

```text
ace-midi --export <events.jsonl> [--beats-in <beats.json> --beats-out <file>] --out <file.mid>
         [--first-downbeat <seconds>] [--full-velocity] [--program-override <source:target>]
```

The saved note events remain the source of the export. The beat file supplies the
grid for tempo, meter and downbeat edits. The engine assumes 4/4 when it detects a
beat grid but cannot infer the meter. The first downbeat is in grid seconds
before the onset-delay correction. The velocity flag writes note-ons at 127.
Program overrides change the patch for an original zero-based GM program and
leave its track and channel separate. The flags also work on Dettato's initial
MIDI. See [the engine guide](../../docs/dev/engine.md#ace-midi-tempo-meter-and-bars)
for the rest of the grid options.

## ace-midi dettato reference

dettato: instrument-named tracks and a drum track. It loads no MuScriptor model. Pipeline,
precision and timings: [ace-midi dettato](../../docs/dev/engine.md#ace-midi-dettato).

```
Usage: ace-midi --dettato-model <dir> --transcribe <audio> [--out out.mid] [--jsonl] [--device cpu]
                [--dettato-no-repair] [--beat-model <dir> ...]
       ace-midi --dettato-model <dir> --dettato-fed <capture dir> --dettato-capture <dir>

  --dettato-model <dir>       the folder holding upstream's dettato, dettato-evidence,
                              dettato-grouper and dettato-drums folders (kobimusic/dettato*)
  --transcribe <audio>        WAV or MP3 at any rate; writes --out (default out.mid)
  --dettato-no-repair         skip the evidence repairer (on by default)
  --jsonl                     progress lines (transcriber batches, then the repairer, grouper
                              and drums), provisional lines (pitch, time, end, velocity:
                              transcriber notes from the settled frames, sent after each
                              batch, preview only), then note_start (with "instrument" and
                              "velocity") and note_end lines in onset order and a done line
                              on stdout
  --dettato-capture <dir>     also write maps, sub-run maps, float16 taps, both note lists,
                              the grouper's features, predictions and groups, the tracks and
                              the drum router in tools/dettato-reference's capture layout
  --dettato-fed <capture>     the transcriber only, on an oracle capture's x16 (or
                              x16_retuned) and tuning instead of --transcribe; writes no MIDI
  --dettato-hidden            fed: keep the all-window hidden tap (repair.hidden in the capture)
  --dettato-batch <n>         windows per trunk graph (default 8)
  --dettato-stem-batch <n>    windows per stem graph (default 1, about 0.5 GB each)
  --dettato-skip-gru          profiling only: the GRUs become identities, output is wrong
  --beat-model, --beats-out, the tempo options and --abc-out apply as for --transcribe
  --device auto|cpu|<name>    backend (default auto = best available)
```

Exit codes: 0 success; 1 unreadable audio, weights, configuration or capture, or a
failed write; 2 `--dettato-model` without exactly one of `--transcribe` and `--dettato-fed`.

## quantize reference

GGUF requantizer for ACE-Step, MiniMax-Music3 and YuE2 files. It reads a BF16 or
F16 GGUF and writes the quantized file one tensor at a time.

```
Usage: quantize <input.gguf> <output.gguf> <type> [--imatrix <file.gguf>]
Types: Q2_K Q3_K_S Q3_K_M Q3_K_L Q4_K_S Q4_K_M Q5_K_S Q5_K_M Q6_K Q8_0 NVFP4 MXFP4
       IQ1_S IQ1_M IQ2_XXS IQ2_XS IQ3_XXS IQ4_XS
```

The type name is matched case-insensitively, and `-m` is a short form of
`--imatrix`. Most types raise the important tensors (`v_proj`, `down_proj` and their
equivalents) to a higher type in some or all layers; `Q3_K_S`, `Q5_K_S`, `Q6_K`,
`Q8_0`, `NVFP4`, `MXFP4` and `IQ4_XS` do not. The embedding has its own type:
`Q6_K` under the K-quants and `IQ4_XS`, `Q8_0` under `Q8_0`, `NVFP4` and `MXFP4`,
and `Q2_K` to `Q5_K` under the other i-quants. MM3 files follow the converter's
choice: F16 tensors are quantized and F32 tensors are left alone. `IQ1_S`, `IQ2_XXS` and
`IQ2_XS` cannot be built without an importance matrix and stop before reading the
input. Collect one with `POST /mm3/imatrix` or `POST /yue2/imatrix`; the file
format is described in `engine/src/minimax/mm3-imatrix.h`.

## ace-train reference

`ace-train <subcommand> [options]` runs one training job per subcommand; the list is
in [the engine guide](../../docs/dev/engine.md#training-subcommands), and
`ace-train --help` prints the full option list. With `--jsonl` a trainer writes
machine-readable events on stdout and human logs on stderr. The sections below give
the flags of a few subcommands in detail.

`ace-train mm3-train-dit --dora` trains the MM3 flow-DiT adapter as DoRA instead of
LoRA (`MM3TrainArgs.dora`). It takes the same `--cache`, `--models` and `--out`
arguments as LoRA and needs the outputs of both `mm3-preprocess` and
`mm3-condition`. This trainer is CLI-only: it is not an app training job or a DiT
adapter capability.

`--attn exact|flash|flash-f32` (default `exact`) picks its self-attention path. `flash`
runs the fused `FLASH_ATTN_TRAIN`/`_BACK` ops with no mask; `flash-f32` pins the strict
F32 kernels. A backend that lacks the fused ops at the run's shape stops the run. Flash
saves device memory and is slower per step. `--attn-verify` compares one micro-batch on
both arms and exits; under `GGML_BACKEND=CPU` it is the f32 parity check (fwd and grad
rel at most 1e-4).

`ace-train train-dit` pauses for checkpoint previews (`train/dit-pause.h`):

| Flag | Effect |
|---|---|
| `--pause-at <step>` | At the first optimizer-window boundary at or past the step, write the current weights to `<out>/checkpoints/step-N` (the same exporter as the run's adapter), the full state to `<out>/pause-state.bin`, print `{"type":"pause","step":N,"path":…,"state":…}` and exit 3. |
| `--resume-state <file>` | Continue a paused run exactly: parameters and optimizer moments by name, the five RNG streams, the epoch position and history, and the paused run's resolved crop, depth, batch and segment plan (the fit is checked again; a lower-VRAM card refuses). Refuses `--overwrite`. |
| `--checkpoint-every <n>` | Write `<out>/checkpoints/step-N` every n steps and keep training; prints `{"type":"checkpoint","step":N,"path":…}`. |
| `--params-file <json>` / `--params-rev <n>` | Re-read `{rev, pause_at, checkpoint_every}` between windows; only a `rev` above `--params-rev` applies. |

A run paused and resumed at any window matches the uninterrupted run step for step
(losses, gradient norms, learning rates and the final adapter bytes) for LoRA and
LoKr under AdamW, Muon and Prodigy.

`ace-train flash-prepare` turns a labelled album folder into songs `flash-lm-train` reads
(`manifest.jsonl` plus `tokens/<id>.npy`), with music tokens from MERT and the Flash token head.
CUDA or any backend the head and MERT run on; TF32 is turned off before the first context.

| Flag | Default | Effect |
|---|---|---|
| `--dataset <path>` | required | A `dataset.json` with a `samples` array (`audio_path`, `caption`, `lyrics`, `bpm`, `keyscale`, `timesignature`, `duration`, `language`, `excluded`, optional `abc`: the song's score, copied to its manifest row for `flash-lm-train`), or the folder holding it. A relative `audio_path` is resolved against that folder |
| `--out <dir>` | required | Must not exist yet (claimed with one directory create). Gets `tokens/<id>.npy` (int32, one per 1920-sample frame), `topk/<id>.ids.npy` and `topk/<id>.probs.npy` (the head's 8 best tokens per frame and their probabilities, `[frames, 8]` int32 and float32, column 0 the hard token, for `flash-lm-train --soft`) and `manifest.jsonl`; ids are `a01`, `a02`, ... in sample order |
| `--mert <file>` | required | `yue2-tok-*.gguf`, for its MERT blocks |
| `--head <file>` | required | `flash-token-head-*.gguf` from `tools/flash-head/convert_head.py` |
| `--ffmpeg <path>` | `ffmpeg` | Decoder for anything but WAV and MP3, started with an argument vector (no shell) |
| `--latent-encoder <id>` | off | Flash latent encoder registry ID. Writes `latents/<id>.npy` (float32 `[frames, 128]`) and adds `latents` and `latent_encoder` to each manifest row for `flash-dit-train` |
| `--model-registry <json>` | required with encoder | Model catalogue. The selected file must have role `flash` and variant `latent-encoder` |
| `--models <dir>` | required with encoder | Installed models root. The registry supplies the encoder's subdirectory and filename |
| `--decoder <file>` | required by MS2 | Flash decoder GGUF. The MS2 encoder (GGUF architecture `flash-ms2-encoder`) renders its bass patch through the decoder's low corner; when it is missing or its architecture is not `ace-music-flash-audio-decoder`, the run stops before `--out` is claimed. Roman V2 ignores it |
| `--no-bass-patch` | off | MS2 only: write the trunk's latents without the bass patch, for parity checks |
| `--plan-lm <file>` | off | Flash LM GGUF that writes each song's plan (no adapter, the dataset's bpm, duration, key and time signature given, its own caption and language). Adds `plan_text`, the plan verbatim, to each manifest row (`flash-lm-train` then uses it as the plan) and fills `plan_*` from it. Plans are written and the LM freed before MERT loads |
| `--plan-depth <n>` | 2 | Core loop visits for `--plan-lm` |

`ace-train flash-rerank` has the base Flash LM pick each frame's token from the head's top 8 in a
`flash-prepare` corpus, in place. Run it once the manifest has its scores. It writes the picks and
their top 8 to `rerank/`, points `manifest.jsonl` at them and records the strength in each row's
`rerank`; a corpus that has one already is refused.

| Flag | Default | Effect |
|---|---|---|
| `--lm <file>` | required | Flash LM GGUF, run without an adapter at 2 core loop visits |
| `--corpus <dir>` | required | The folder with `manifest.jsonl` and its `topk/` files |
| `--strength <x>` | 3 | Above 0, up to 100. Each frame takes the candidate with the highest log head probability plus `x` times the LM's logit |

`ace-train flash-lm-train` trains an ACE Music Flash LM adapter (LoRA, DoRA or LoKr) on songs rendered by
`flash-corpus` (`manifest.jsonl` plus `tokens/<id>.npy`). CLI only, CUDA or any
backend that passes its `supports_op` probe.

| Flag | Default | Effect |
|---|---|---|
| `--lm <lm.gguf>` | required | Flash LM; also the tokenizer |
| `--corpus <dir>` | required | `flash-corpus` output folder |
| `--out <dir>` | required | Must not exist yet (claimed with one directory create), except with `--resume`. Gets `songs.json` (train and held-out ids), `train_log.jsonl`, `adapter-stepNNNNNN.safetensors` and `state-stepNNNNNN.bin` |
| `--match <text>` | all songs | Keep songs whose caption contains the text |
| `--holdout <n>` | 3 | The last n matching songs by id stay out of training |
| `--device <name>` | best | ggml device: `CUDA0`, `Vulkan0`, `MTL0`, `CPU`. An unknown name lists the devices this build has |
| `--resume <state>` | off | Continue from a `state-stepNNNNNN.bin`; `--out` defaults to its folder. The LM file (a digest of its bytes, about 2 s for the BF16 LM), the recipe and the songs must be the ones it was saved with; `--steps`, `--save-every` and `--pause-at` may change |
| `--pause-at <n>` | off | Save at step n and exit 0 with a `paused` event; n must lie after the start step and before `--steps` |
| `--stats-every <n>` | 0 (off) | Extra event fields, and nothing else changes (adapters and states are byte-identical). Every `lm` and `score` event gets `prefix` (tokens before the window), and every `lm` event `abc` (true when the step trained after its score). Every nth step also gets `grad_norm` (global L2 norm of the step's gradient) and `adapter_norm` (of every factor, after the update); the norms go to `train_log.jsonl` too |
| `--dit <dit.gguf> --dit-out <dir> [--dit-resume <state>]` | off | The joint mode: one DiT step (flash-dit-train's recipe defaults) to each LM step, in this process. On CUDA, with 8 GB of VRAM free once both models are loaded, the two steps run at once; `FLASH_NO_OVERLAP=1` keeps them in turn, and the files are the same bytes either way. Saves write the DiT adapter and state first, then the LM's; the `checkpoint` event adds `dit_adapter` and `dit_state`, and `paused` and `cancelled` add `dit_resume`. `--resume` and `--dit-resume` go together |
| `--dit-steps <n>` | `--steps` | The DiT's last step, from 1 to `--steps`; the LM goes on. The DiT's `dit` events carry `total` n, step n is a save point whatever `--save-every` says, and later saves and events name the last DiT adapter and state. A resume may name another n: the DiT is done when n is at or below its state's step, and a DiT state behind the LM's (it had stopped) resumes only with n at or below that step. Without it the run is unchanged |
| `--dit-alpha <a>` | 16 | The DiT adapter's alpha (`--alpha` is the LM's). It needs `--dit`. The DiT state names it, so a resume must pass the value the run started with |
| `--rank`, `--alpha` | 16, 16 | LoRA rank and alpha; the adapter's scale is alpha / rank |
| `--adapter-type <t>` | `lora` | `lora`; `dora`, LoRA plus a trained magnitude per output row over a detached norm, refreshed after every step; it adds about 80 ms to a 704 ms HOT-Approved LM step on an RTX 5090; `lokr`, Kronecker factors as LyCORIS splits them |
| `--lokr-dim <n>`, `--lokr-factor <f>` | `--rank`, 8 | LoKr only: the factorized w2's inner size and the split cap (-1: none). Scale alpha / dim, 1 where w2 stays whole |
| `--lr`, `--wd`, `--warmup` | 1e-4, 0, 50 | AdamW rate, weight decay, linear warm-up steps |
| `--steps`, `--save-every` | 2000, 250 | Optimizer steps (one window each) and the adapter save interval |
| `--window`, `--chunk` | 512, 1024 | Trained tokens per step; prefix tokens per forward-only chunk |
| `--depth` | 2 | Core loop visits, as the songs were rendered |
| `--seed` | 1 | Song, offset and A-initialisation draws |
| `--soft` | off | Labels from each line's `topk_ids`/`topk_probs` (`[tokens, k]` NPY, C order), normalised per row; inputs stay the hard tokens. A missing or malformed pair stops the run |
| `--abc-dropout <p>` | 0.5 | Songs whose line has an `abc` score: the chance a music step trains one without it in the prefix. A song without a score always trains without |
| `--score-every <n>` | 5 | Every nth step trains a window of a song's score (through `</abc>`, whole-vocabulary cross-entropy) instead of its music; 0 is off, 1 is refused. Needs songs with a score |
| `--score-window <n>` | 256 | Score tokens per score step; one at least as long as a score trains it whole |
| `--score-only` | off | Every step that is not a plan step is a score step: no music steps, songs without a score are not drawn |
| `--plan-every <n>` | 0 | Every nth step trains a song's plan (after the chat prompt, through `</think>`, whole-vocabulary cross-entropy, every token including the caption line); 0 is off, 1 is refused; takes precedence over a score step |
| `--history-dropout <p>` | 0 | 0 to below 1: on music steps, the fraction p of the window's input tokens is replaced with random music tokens, in spans of 25 to 200 that never touch (so at most 25/26 of them). Targets, prefix, score and plan steps and the held-out loss stay clean. The `lm` event and the log line get `history`, the share replaced |

Held-out cross-entropy prints at step 0 and every save and goes into `train_log.jsonl`.
Every save also writes `state-stepNNNNNN.bin` (about 375 MB at rank 32): the adapter, both
AdamW moments, the step, the loss average and the song and offset generator, so a resumed
run trains the same songs and offsets to the same losses and adapter bytes as an unbroken
one. A file named `STOP` in `--out`, or Ctrl+C, finishes the step in flight, saves (or reuses
the save just made), and exits 130 with a `cancelled` event. A process holds `run.lock` in
`--out` while it runs, so a second run or resume on the same folder exits 1 at once. stdout carries one JSON object per event beside the
human lines, with the YuE2 joint trainer's stage names: `load` (`step`, `total`, `device`,
`songs`, `holdout`), `lm` per music step (`loss`, `avg`, `lr`, `step_ms`), `score` per score
step (`loss`, `lr`, `step_ms`), `holdout` (`ce`, `tokens`, and with held-out scores
`ce_abc_off`, `ce_abc_on`, `score_ce`, `score_tokens`), `checkpoint` (`adapter`, `state`), `paused` and `cancelled` (`resume`: the state
to continue from, `null` if no step ran) and `done`.
An adapter file holds `blk.<block>.<tensor>.lora_a` (r, in) and `.lora_b` (out, r)
in F32 plus `lora.scale`. DoRA adds `.lora_magnitude_vector` (out); LoKr has `.lokr_w1`
(out_l, in_m), `.lokr_w2` (out_k, in_n) or `.lokr_w2_a` (out_k, dim) and `.lokr_w2_b`
(dim, in_n), and `.lokr_scale` per tensor, with `lora.scale` 1 (layouts in
`src/flash/flash-adapter-sites.h`). Generation loads all three; a DoRA adapter's norm is
computed once at load. The strength dials scale each kind's change to the layer output
linearly. A state saved with one `--adapter-type` resumes only with the same one. `flash-corpus` writes `music_end` (stop token, `length` or `context`) per manifest line, and its prompt lines take optional `lora` (path)
and `lora_scale` (multiplier, default 1) fields to render with it.

`ace-train flash-dit-train` trains an ACE Music Flash DiT adapter (LoRA, DoRA or LoKr) on songs with exact
music tokens and latents: `flash-corpus` renders, or an album prepared by
`engine/tools/flash-encoder/prepare_album.py`. CLI only, CUDA or any backend that
passes its `supports_op` probe. Run control, events and exit codes are `flash-lm-train`'s
(above), with `dit` in place of `lm` for the per-step event and `holdout` 0 in `load`:
there is no held-out pass. A stop during the last step or its save ends with
`cancelled` and exit 130 on that save, not `done`.

| Flag | Default | Effect |
|---|---|---|
| `--dit <dit.gguf>` | required | Flash DiT |
| `--lm <lm.gguf>` | required | Only for its tokenizer |
| `--corpus <dir>` | required | Folder with `manifest.jsonl`, `tokens/` and `latents/` |
| `--out <dir>` | required | Must not exist yet (claimed with one directory create), except with `--resume`. Gets `songs.json`, `train_log.jsonl`, `adapter-stepNNNNNN.safetensors` and `state-stepNNNNNN.bin` (adapter, AdamW moments, step, loss average and both generators) |
| `--match <text>` | all songs | Keep songs whose caption contains the text |
| `--rank`, `--alpha` | 16, 16 | LoRA rank and alpha; the adapter's scale is alpha / rank |
| `--adapter-type <t>`, `--lokr-dim <n>`, `--lokr-factor <f>` | `lora`, `--rank`, 8 | As `flash-lm-train`. DoRA adds about 75 ms to a 687 ms rank-16 step on an RTX 5090 |
| `--lr`, `--wd`, `--warmup` | 1e-4, 0, 50 | AdamW rate, weight decay, linear warm-up steps |
| `--steps`, `--save-every` | 2000, 250 | Optimizer steps and the adapter save interval |
| `--window`, `--accum` | 768, 1 | Frames per window; windows whose gradients add into one step |
| `--seed` | 1 | Song, offset, flow time, noise and A-initialisation draws |
| `--device <name>` | best | ggml device: `CUDA0`, `Vulkan0`, `MTL0`, `CPU` (`--backend` is the old name). An unknown name lists the devices this build has |
| `--resume <state>` | off | Continue from a `state-stepNNNNNN.bin`; `--out` defaults to its folder. The DiT file (a digest of its bytes), the recipe and the songs (ids, tokens, text encodings, latents bytes) must be the ones it was saved with. The text encodings are compared as the device computed them, so resume on the device that wrote the state. `--steps`, `--save-every`, `--pause-at` and `--device` may change |
| `--pause-at <n>` | off | Save at step n and exit 0 with a `paused` event; n must lie after the start step and before `--steps` |
| `--stats-every <n>` | 0 (off) | Extra event fields, and nothing else changes (adapters and states are byte-identical). Every `dit` event gets `t`, the flow time (the mean over `--accum` windows), and every nth step also `grad_norm` (global L2 norm of the step's summed gradient) and `adapter_norm` (of every factor, after the update); the norms go to `train_log.jsonl` too |

An adapter file holds `backbone.layer.<i>.<tensor>.lora_a` (r, in) and `.lora_b`
(out, r) in F32 plus `lora.scale`, with DoRA's and LoKr's keys as `flash-lm-train` writes them. `flash-corpus` prompt lines take optional
`dit_lora` (path) and `dit_lora_scale` (multiplier, default 1) fields to render with it.

## Flash DiT base loss

`flash-dit-base-loss LM.gguf DIT.gguf jobs.jsonl losses.jsonl` loads the
frozen DiT and the Flash tokenizer. The tokenizer is the only part of the
LM GGUF it uses. Each job contains:

- `frames` from 1 to 768 and an unsigned `seed` for Threefry noise.
- `tokens` pointing to `frames` little-endian int32 music IDs.
- `encoded` and `reference` pointing to two little-endian float32 arrays
  shaped `[frames, 128]` in row-major order.
- Flash conditioning fields `caption`, `lyrics`, `plan_caption`, `plan_bpm`,
  `plan_key`, `plan_timesig`, `plan_language` and `plan_duration`.
- Optional `null_lyric`, the path of `flash-dit-null-embeds.gguf`. The DiT's
  own "no lyrics" row then replaces the encoded lyrics at the same length.
- Optional `times`, a list of flow times from 0 to 1 that replaces the three
  below.

The tool uses the same text condition, noise, mask and time marks for both
latents. It evaluates MSE against the velocity target `noise - latent`
at flow times 0.2, 0.5 and 0.8. The output has one JSON line per job,
with the zero-based `index` and the `encoded` and `reference` mean losses.
`times`, `encoded_at` and `reference_at` list the flow times and the loss of
each latent at each of them.
`GGML_BACKEND` selects the backend.

## Stable Audio 3 training CLI

```text
ace-train sa3-train --models <models> --base-dit <medium-base.gguf> --inference-dit <medium.gguf> --manifest <train-manifest.json> --out <new-run> --steps 1000 --rank 16 --alpha 16 --lr 0.0001 --duration 12 --seed 42 --checkpoint-every 100 --export-every 0 --bwd mm --jsonl
ace-train sa3-train-check --models <models> --base-dit <medium-base.gguf> --fixtures <reference-directory>
```

`--manifest`, `--models`, `--base-dit` and `--out` are required for `sa3-train`;
`--fixtures`, `--base-dit` and `--models` for `sa3-train-check`. `--duration` sets
the maximum crop in seconds; the 12-second example is a smoke configuration, while
the trainer and server default is 380 seconds. `--cache` overrides the pre-encoding
cache, otherwise `<out>/cache`. `--inference-dit` defaults to
`<models>/sa3-dit-BF16.gguf`. `--resume` reads `<out>/state.gguf` and checks the
saved run fingerprint; without `--resume`, an `--out` that already holds
`state.gguf` is refused. Total `--steps` includes completed updates.
`--checkpoint-every` sets the state-save interval; `--export-every 0` disables
periodic inference snapshots. Final raw, state and inference files are separate. The server's checkpoint previews run the
trainer in segments: an absolute `--steps` bound, then `--resume` with a larger one in the
same `--out`, with `--export-every 0`; `<out>/state.gguf` records the completed step.

`--bwd mm` is the default backward path; `--bwd outprod` selects OUT_PROD.
`--tf32 on|off` defaults off. The standalone `--train-seconds` option also trains
the seconds embedder, but the server deliberately excludes it from published
adapters because that adapter site has no inference loading contract.
Writing `<out>/STOP` requests a checkpoint stop at the next training step.
`--jsonl` emits start, resume, data, progress, log, step, checkpoint, export,
stopped, done and error events (the `type` field). A stopped run is resumable when
state exists; it is not a completed publication. See [training internals](../../docs/dev/training-internals.md#stable-audio-3-medium-training).

## ace-train YuE2 preparation reference

`ace-train yue2-prepare-aitk` builds native joint-training caches from a Legacy
manifest. See [training internals](../../docs/dev/training-internals.md) for the
full preparation command and workflow.

```
ace-train yue2-prepare-aitk --legacy-manifest FILE --checkpoint FILE
    --tokenizer GGUF_OR_DIR --output NEW_DIR --model vae=FILE
    --model semantic=FILE --model sheetsage=FILE [--trigger WORD]
    [--caption-dropout-trigger TEXT] [--lyric-timing 0|1]
```

| Flag | Default | Meaning |
|---|---|---|
| `--trigger <text>` | empty | Inject a trigger into full captions. With a non-empty caption, the style becomes `<text>, in the style of <text>. <caption>`; with an empty caption, it is just `<text>`. One line, at most 128 bytes |
| `--caption-dropout-trigger <text>` | `--trigger`, or empty | Exact style text for the caption-dropout prefixes, with no wrapper. One line, at most 128 bytes; CR, LF and NUL are rejected |
| `--lyric-timing 0\|1` | 0 | Attach the word timings the AR lyric-cursor loss trains on. With 1, every source with lyrics needs a `cursor_words` file. The server passes 1 unless the preparation turns lyric timing off, which the Fixed recipe requires |

The fallback dropout style is also bare trigger text. Preparation tokenizes the
dropout prefixes with the same lyrics and sheet conditioning as the full-caption
prefixes. `ace-train yue2-joint-train --caption-dropout <p>` selects them during
training; `--caption-dropout-trigger` belongs on the preparation command.

HOT-Approved, the Fixed recipe preset, passes `--caption-dropout-trigger` with
the trigger, or the dataset slug if no trigger is set. Older prepared datasets
need re-preparing; the server invalidates the old Fixed recipe preparation cache.

## ace-train YuE2 hold-out evaluation reference

These flags belong to `ace-train yue2-joint-train`. See
[training internals](../../docs/dev/training-internals.md#yue2-preparation-operations)
for the evaluation output and sampling procedure.

| Flag | Default | Meaning |
|---|---|---|
| `--holdout-items I,J,...` | none | Exclude distinct zero-based prepared-dataset indices from training; at least one item must remain. With adapted evaluation and no separate evaluation dataset, score only these items |
| `--eval-adapted --resume <optimizer.resume>` | off | Restore a checkpoint and compare base versus adapted planner CE and decoder MSE without updating weights. Pass the run's training flags and total `--steps` |
| `--eval-dataset <dataset.json>` | training dataset or its hold-out split | Score every item of this separate prepared dataset; takes precedence over the in-dataset split for evaluation |
| `--eval-nar-window N` | `--nar-crop-frames` | Adapted-evaluation window in frames; `0` means the whole song |
| `--eval-seed N` | `--seed` | Unsigned seed for adapted-evaluation draws and planner-gate readings |
| `--planner-gate-every N` | 0 (off) | Score the planner on `--holdout-items` every N updates; a plateau freezes it. Needs `--holdout-items` and `--nar-extra-steps`; refuses `--eval-dataset`, `--lr-schedule wsd` and the scoring modes |
| `--planner-gate-min-epochs N` | 5 | Training epochs (song draws over training songs only) before the planner may freeze |
| `--planner-gate-patience N` | 3 | Readings in a row not below the best by the epsilon before it freezes; at least 1 |
| `--planner-gate-epsilon F` | 0.001 | Absolute CE a reading must beat the best by |

Resume records bind the hold-out split as a set. Supply the same indices on
training and evaluation resumes. The saved order must contain every non-held-out
item exactly once and its cursor must index that order. A legacy record with no
saved split can resume only without a hold-out; a new split requires a new run.
The summary reports `held_out:true` when using a saved split or a separate
evaluation dataset, and `false` when scoring the unsplit training dataset.

The planner gate keeps its settings, best, best step and stale count in the
resume record. A resume must pass the same gate flags and `--eval-seed`
(otherwise "resume planner gate mismatch"), frozen or not. Each reading prints a
`planner_gate` line and a freeze prints `planner_frozen` with reason `kl`,
`planner_ce` or `manual`. See
[training internals](../../docs/dev/training-internals.md#held-out-planner-gate).
These flags do not add a training early-stop rule.

## fattn-train-test reference

Parity harness for `GGML_OP_FLASH_ATTN_TRAIN{,_BACK}`: compares the fused op
against the autodiff'd reference attention chain. See
[flash-attn-training skill](../../.claude/skills/flash-attn-training/SKILL.md)
for the full ops/patch background.

```
Usage: fattn-train-test [--backend cpu|cuda|vulkan|metal] [--prec f32|tf32|bf16]
                         [--extra] [--large] [--cheap] [--quick] [--fwd-only]
                         [--threads N] [--bench] [--bench-iters N]
                         [--bench-tr] [--bench-lm] [--bench-yue2]
                         [--dsw-check] [--saved-check]

  --backend   cpu (default), cuda, vulkan or metal. Resolved by registry
              device name, never by the first GPU device found, so a CUDA
              request cannot land on Vulkan or the reverse. A requested
              backend that is not loaded is a hard failure (it prints the
              loaded devices), never a silent CPU fallback.
  --prec      f32 (default), tf32 or bf16. tf32 and bf16 need --backend
              cuda; asking for them anywhere else is an error, not an
              ignore.
  --bench     Times fused vs manual attention on CUDA (the tf32 arm is a
              CUDA tensor-core question). Defaults to CUDA with no
              --backend; --backend metal runs the Metal checks; any other
              explicit --backend is rejected.
```

`--bench-lm` times the ACE-Step LM trainer's attention geometry instead of the
DiT's (`--lm-S`, `--lm-small`, `--lm-nh`, `--lm-nkv`, `--lm-gq`, `--lm-layers`,
`--lm-only manual|blocked|fused` shape it). `--bench-tr` (`--tr-s`, `--tr-enc`,
`--tr-real`, `--tr-only`, `--tr-fused`), `--bench-yue2` (`--yue2-only`,
`--yue2-scale`, `--yue2-sites`), `--dsw-check` and `--saved-check` are further
timing and Metal checks. The comment block at the top of
`tools/fattn-train-test.cpp` describes the parity grid, `--bench` and `--bench-lm`.
The tool exits 0 only when every parity case passes; the bench modes exit 0 unless
the backend is missing or a compute call fails.

```bash
fattn-train-test --backend cuda
fattn-train-test --backend vulkan --prec f32
fattn-train-test --bench
```

## HeartCodec parity probe

The standalone `heartcodec-probe` uses the GGML CPU backend and S1-style NPY
fixtures. It accepts F16/F32 codec components, with F32 execution of the rounded
F16 weights. Q8 codec loading and GPU execution are not part of this probe.

```text
heartcodec-probe --self-test
heartcodec-probe --mode rvq|velocity|latent|scalar|decode --models DIR --fixtures CASE
  [--index N] [--out DIR] [--trace DIR] [--threads N] [--backend-dir DIR]
  [--atol NUMBER] [--rtol NUMBER]
```

`--index` selects an intermediate, default 0. `--threads` defaults to 8.
`--backend-dir` defaults to the executable's directory. `--out` writes NPY
results and, for scalar/decode, a float32 48 kHz stereo WAV. `--trace` writes
and checks RVQ vectors, every flow velocity, solved latents and scalar outputs
during full decode. Both output directories must be outside the reference case.
C- and Fortran-order little-endian float32, int32 and int64 fixtures are accepted.

Both maximum absolute error and relative L2 must pass. Component defaults are
0.001 and 0.0001. Full waveform defaults are 0.01 and 0.002, below one tenth of
the reference's measured multi-chunk F32-to-F16 waveform drift. Isolated scalar
checks retain the component bounds; scalar outputs from integrated native
latents use waveform bounds because the round-to-ninth quantizer is discontinuous.
The final comparison can be tightened with `--atol` and `--rtol`. Exit 0 means
parity passed, 1 means a comparison failed, and 2 means invalid input or a load
error. Codec dependencies, configuration hashes and supported geometry are
validated before execution.
