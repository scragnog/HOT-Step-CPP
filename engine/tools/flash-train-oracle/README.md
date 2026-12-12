# Flash LoRA gradient oracle

PyTorch fixtures for the parity gates of Flash LoRA training, for the LM and
the DiT. Gate 1 is the gated delta net backward op, shared by both. For the LM,
gate 2 is one delta layer with its MLP and gate 3 the whole looped model at
depth 2. For the DiT, gate 2 is four single backbone layers and gate 3 the whole
backbone on one 768-frame window (see "DiT" at the end). The fixtures live
outside git, in `D:\Ace-Step-Latest\hotstep-1500-flash\fixtures\lora-oracle`
(gate 1 and the LM) and `...\fixtures\dit-oracle` (the DiT), each with a copy
of this file.

## Regenerate

The scripts run on the CPU: gate 1 and the LM in about three minutes, the DiT
in about four. The environment is a
separate venv, because the converter venv's Transformers (4.57) has no Qwen3.5:

```powershell
$flash = 'D:/Ace-Step-Latest/hotstep-1500-flash'
$tools = 'D:/Ace-Step-Latest/hot-step-cpp/engine/tools/flash-train-oracle'
uv venv "$flash/oracle-venv" --python 3.12
$py = "$flash/oracle-venv/Scripts/python.exe"
uv pip install --python $py torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python $py transformers==5.20.2 safetensors numpy gguf loguru
& $py "$tools/gdn_ref.py" "$flash/fixtures/lora-oracle"
& $py "$tools/lm_oracle.py" $flash "$flash/fixtures/lora-oracle"
& $py "$tools/dit_oracle.py" $flash 'F:/hot-step-flash-corpus' "$flash/fixtures/dit-oracle"
```

`lm_oracle.py` imports upstream's `load_looped_model` from `$flash/source`
(stock `Qwen3_5ForCausalLM` plus the loop boundary), runs it in float32, then
copies every weight from `$flash/gguf/lm.gguf` into it, so the oracle and the
C++ trainer run the same numbers. `weights.json` records the checkpoint-to-GGUF
difference: about 1e-7 relative everywhere (F16 rounding of BF16), except
`loop.initial_state`. Upstream's Transformers runtime builds that table with
torch's RNG, while the GGUF (and upstream's llama.cpp runtime) uses NumPy's. The
oracle uses the GGUF table.

All binaries are little-endian and row-major. Shapes are given in torch order
(slowest first), followed by the ggml `ne` order (fastest first) where a ggml
op consumes the tensor directly.

## Gate 1: `gate1/T001`, `T007`, `T064`, `T300`, `T2048`

The op `GGML_OP_GATED_DELTA_NET` with S_v = S_k = 128, H = 16, one sequence
and a non-zero s0. Loss = sum(o * dO). The final state gets no gradient.

`T2048` is the DiT addendum: a scan as long as the DiT's (about 1,050 tokens of
text, prefix and a 768-frame window, rounded up) from the zero state every DiT
layer starts from. Its `s0.f32` holds zeros and `meta.json` says
`"zero_state": true`. From a zero state the first token's `dg` is exactly zero
in every head (the decay multiplies nothing), so `dg` is 99.95% non-zero there.
Its F32 floor is 3.6e-7. The other four cases are unchanged: regenerating
reproduces their tensor files byte for byte. Their `meta.json` now also
carries `"zero_state": false`.

| File | Type | Torch shape | ggml ne |
|---|---|---|---|
| `q.f32`, `k.f32`, `v.f32` | f32 input | (T, H, S) | [S, H, T, 1] |
| `g.f32` (log gate, the op's `g`), `beta.f32` | f32 input | (T, H) | [1, H, T, 1] |
| `s0.f32` | f32 input | (H, j, i) | [S, S, H, 1], element (i, j, h) = S[i][j] |
| `dO.f32` | f32 input | (T, H, S) | [S, H, T, 1] |
| `o.f64` | f64 reference | (T, H, S) | the op's attention output |
| `s_final.f64` | f64 reference | (H, j, i) | the op's state output, same layout as s0 |
| `dq.f64`, `dk.f64`, `dv.f64` | f64 reference | (T, H, S) | as q, k, v |
| `dg.f64`, `dbeta.f64` | f64 reference | (T, H) | as g, beta; `dg` is d loss / d g (log gate) |

i indexes keys and j values, so `kv[j] = sum_i S[i][j] k[i]`, as in the op's
CPU code. q and k are unit vectors, beta = sigmoid(N(0, 1)), and per-head
decays exp(g) run from about 0.99 to 0.4. The references are autograd in
float64 from the f32 inputs. Every gradient is asserted non-zero.

**Tolerance:** for each output tensor and each T, rel L2 = ||x - ref|| / ||ref||
<= 1e-4: CPU F32 against these files, and CUDA against CPU (two CUDA runs
bit-identical).

`meta.json` records three checks:

- `manual_backward_vs_autograd_f64`: the per-token backward the op implements
  (the nine lines in the plan, `manual_backward` in `gdn_ref.py`) against
  autograd. Worst case 7.6e-16.
- `f32_reference_vs_f64`: the same reference run in float32. Worst case
  4.1e-7 at T = 300. This is the F32 floor, 250 times below the gate.
- `transformers_{recurrent,chunk}_f32_vs_f64`: Transformers' own delta rules,
  forward and backward. Worst case 4.3e-7. Both backpropagate correctly.

## Shared adapter: `adapter.safetensors`

Rank 8, alpha 16 (scale 2): y = W x + 2 * B (A x). The keys are
`blk.<gguf block>.<gguf tensor>.lora_a` with shape (8, in), and `.lora_b` with
shape (out, 8). A ~ N(0, 1/in), B ~ N(0, 1e-4/8), both non-zero. There are 150
factor pairs:

- On delta layers: `attn_qkv_gate`, `ssm_beta_alpha`, `ssm_out`.
- On attention layers: `attn_q` (query and gate rows, as stored), `attn_k`,
  `attn_v`, `attn_output`.
- On every layer: `ffn_gate`, `ffn_up`, `ffn_down`.

One pair covers each fused GGUF tensor. Its B rows follow the GGUF row order:
qkv then z, and beta then alpha. GGUF block numbers are physical for layers
0-15 and physical + 16 for 16-23 (blocks 32-39). Core layers 8-15 have one pair
each, shared by both loop visits, so their gradients sum over the visits.

## Gate 2: `gate2/`

Physical layer 0 (delta net plus MLP) alone, at positions 0-255, with zero
conv and recurrent state. The input is the embedding of 256 real tokens: the
last 128 prompt tokens and the first 128 music tokens of the fixture song.
Loss = sum(y * dY). The test uses layer 0's six adapter pairs from
`adapter.safetensors`.

| File | Contents |
|---|---|
| `tokens.i32` | 256 token ids |
| `x.f32` | (256, 2048) layer input (token embeddings) |
| `dY.f32` | (256, 2048) upstream gradient, N(0, 1) |
| `y.f32` | (256, 2048) layer output |
| `dx.f32` | (256, 2048) d loss / d x |
| `grads.safetensors` | d loss / d `lora_a`, `lora_b` of the six `blk.0.*` pairs, same keys as the adapter |

**Tolerance:** CPU F32 against PyTorch F32: for each gradient tensor, cosine
>= 0.9999 and rel L2 <= 1e-3. Use the same bounds for `y` and `dx`.
`meta.json` → `chunk_vs_f64_recurrent_rule` is the oracle's own floor: the gate
rerun with the float64 recurrent rule in place of Transformers' chunked one.
Minimum cosine 1 - 4e-13, maximum rel L2 9e-7.

## Gate 3: `gate3/`

The whole model at depth 2 (32 logical layers). The sequence is the fixture
song's music-stage prompt (1193 tokens), then its music tokens.

- **Prefix:** tokens 0-1704 (the prompt and 512 music tokens) run under
  `no_grad` with the adapter on. They give every delta layer its conv and
  recurrent state, and every attention layer its K/V. Nothing differentiates
  through them.
- **Window:** tokens 1705-2216 at positions 1705-2216, with gradient.
- **Loss:** mean cross-entropy of the window logits over the full
  280,845-row tied head against tokens 1706-2217.

| File | Contents |
|---|---|
| `tokens.i32` | 2218 ids: prefix, window, and the last target |
| `grads.safetensors` | exact d loss / d every adapter tensor (300 tensors) |
| `grads_residual_only.safetensors` | the same with each delta mixer's input detached (see below) |
| `hidden.f32` | (33, 512, 2048): [0] window embeddings, [i] output of logical layer i - 1 for i = 1-31, [32] the final RMS norm of layer 31's output |
| `prefix_states.safetensors` | after the prefix, per logical layer i: `layer<i>.conv` (6144, 4), the last four pre-conv qkv inputs, oldest first; `layer<i>.ssm` (16, 128, 128) as [h][i][j] (transpose for the ggml layout); `layer<i>.k`, `.v` (2, 1705, 256), with k after its norm and RoPE |

`meta.json` → `loss` is 3.428555.

**Tolerance:** CUDA against these files: |loss - ref| <= 1e-3, and cosine
>= 0.999 for each gradient tensor.

Checks in `meta.json`:

- `base_forward_vs_llamacpp_oracle`: the model without the adapter against
  upstream's llama.cpp oracle logits (`fixtures/logits/d2-02.f32`, rows 513-1024,
  music columns). rel L2 3.9e-4, max |diff| 0.07, argmax agreement 100%.
  Forward parity holds.
- `chunk_vs_f64_recurrent_rule`: minimum cosine 1 - 2e-11, maximum rel L2
  6e-6. The loss is equal to F32 precision.
- `residual_only_vs_exact`: the gradient of the attention and MLP factors with
  each delta mixer's input detached, so that gradient crosses delta layers
  only on the residual path, against the exact gradient. The global cosine is
  **0.82** (attention 0.76, MLP 0.86), the median per tensor is 0.64 and the
  minimum is 0.26. This is far below 0.95, so a no-fork adapter on the
  residual path would train on a different gradient.

## DiT

`dit_oracle.py` builds upstream's `AceMusicFlashDiT` from `$flash/source` and
`$flash/assets/dit` on the CPU, runs it in float32, then copies every tensor of
`$flash/gguf/dit.gguf` into it (it stops if one is left over). `weights.json`
records the checkpoint-to-GGUF difference (at most 4.6e-7 relative, F16
rounding of BF16), the delta rule in force and the two condition texts. The
delta rule is Transformers' torch fallback, `torch_chunk_gated_delta_rule`; fla
is not installed, and the script stops if anything else is in place. Both
backprop, so no hand-written mixer was needed.

**One deliberate change to upstream.** Upstream recovers a refiner layer's
delta-net query from the base `in_proj_qkv` weight alone (`_gdn_with_query` in
`dit_tower.py`), so an adapter on `gdn.qkv` would not reach the refiner read.
The oracle takes the query from the adapted projection instead, which is what
the C++ graph reads (`dit.h`, `dit_gdn`'s `query`). Without an adapter the two
are the same. The attention refiner layers already take the adapted
`q_proj`.

**Training recipe** (Architect, HOTSTEP-1510): x_t = (1 - t) x0 + t eps,
target eps - x0, one conditional evaluation, conditions as inference builds
them (silence source, chunk mask all ones, a time mark every fifth frame, null
vocal, 768 frames). Loss = mean over 768 x 128 of (velocity - target)^2.

### Shared adapter: `adapter.safetensors`

Rank 8, alpha 16 (scale 2), the same initialisation as the LM's. Keys are
`backbone.layer.<i>.<tensor>.lora_a` (8, in) and `.lora_b` (out, 8), named
after the GGUF tensor the pair adapts. There are 186 pairs, on all 24 backbone
layers:

- On delta layers (18): `gdn.qkv`, `gdn.z`, `gdn.a`, `gdn.b`, `gdn.out`.
- On attention layers (3, 7, 11, 15, 19, 23): `attn.q` (query and gate rows,
  as stored), `attn.k`, `attn.v`, `attn.o`.
- On every layer: `mlp.gate`, `mlp.up`, `mlp.down`.

The text towers and everything around the backbone are frozen.

### Gate 2: `gate2/layer16`, `layer17`, `layer21`, `layer23`

Single backbone layers, each run alone the way `Tower.forward` runs it, on 256
rows of the gate 3 sequence: the input of that layer (adapter on) at rows
`audio_start - 32` to `audio_start + 224`. So in the slice, rows 0-31 are text
and prefix and rows 32-255 are audio (`audio_start` = 32). Positions are 0-255;
`reverse` is the slice reversed. Loss = sum(y * dY).

| Layer | Kind |
|---|---|
| 16 | delta net, forward scan |
| 17 | delta net, reversed scan (gather reversed, causal scan, gather back) |
| 21 | delta net, reversed scan, plus the refiner read on audio rows |
| 23 | attention (unmasked, D = 256), plus the refiner read on audio rows |

| File | Contents |
|---|---|
| `x.f32` | (256, 2048) layer input |
| `dY.f32` | (256, 2048) upstream gradient, N(0, 1), seed 100 + layer |
| `y.f32` | (256, 2048) layer output |
| `dx.f32` | (256, 2048) d loss / d x |
| `grads.safetensors` | d loss / d the layer's `lora_a`, `lora_b` (8 pairs on delta layers, 7 on attention), same keys as the adapter |
| `meta.json` | layer, kind, source rows, factor names, noise floor |

**Tolerance:** CPU F32 against PyTorch F32: for each gradient tensor, cosine
>= 0.9999 and rel L2 <= 1e-3; the same bounds for `y` and `dx`. Oracle floor
(rerun with the float64 recurrent rule): minimum cosine 1 - 3e-10, maximum rel
L2 2.4e-5 (layer 21, `gdn.a.lora_a`). Layer 23 has no delta net, so its floor
is zero.

### Gate 3: `gate3/`

The whole backbone on corpus song `fc01984` (English vocal, 1,125 frames),
frames 0-767, at t = 0.65, with the song's own seed (5001984) through upstream's
Threefry noise (`dit_noise.seeded_noise(768, seed)`, as inference draws a
window's noise). The packed sequence is 193 caption tokens, 87 lyric tokens,
the null vocal row, the time row and 768 audio rows: 1,050 rows,
`audio_start` = 282.

| File | Contents |
|---|---|
| `x0.f32` | (768, 128) the corpus latents, frames 0-767 |
| `noise.f32` | (768, 128) eps |
| `codes.i32` | 768 music tokens, frames 0-767 |
| `prompt_ids.i32`, `lyric_ids.i32` | caption and lyric token ids (texts in `weights.json`) |
| `prompt_hidden.f32`, `lyric_hidden.f32` | (193, 1024), (87, 1024) text tower outputs, frozen |
| `velocity.f32` | (768, 128) predicted velocity with the adapter |
| `hidden.f32` | (26, 1050, 2048): [0] the packed backbone input, [i] output of layer i - 1 for i = 1-24, [25] the final norm |
| `grads.safetensors` | exact d loss / d every adapter tensor (372 tensors) |

The source is the first 768 rows of the silence table and the mask is all
ones. `meta.json` → `loss` is 0.0524507; without the adapter, 0.0524169. The
target's mean square is 1.184, so the base DiT predicts this window's velocity
to about 4% of its energy: the corpus latents are its own.

**Tolerance:** CUDA against these files: |loss - ref| / ref <= 1e-3, and
cosine >= 0.999 for each gradient tensor.

Checks in `meta.json`:

- `layer_replay_vs_tower_rel_l2`: the backbone replayed layer by layer (the
  code gate 2 uses) against upstream's `Tower.forward`. It must be below 1e-6;
  it is 0.
- `chunk_vs_f64_recurrent_rule`: minimum cosine 1 - 2e-8, maximum rel L2
  2.2e-4 (`layer.7.attn.k.lora_b`). The loss is equal to F32 precision.

A second run reproduced all 32 files byte for byte.
