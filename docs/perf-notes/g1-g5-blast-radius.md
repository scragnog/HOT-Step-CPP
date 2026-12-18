# G1–G5 blast-radius note (YuE2 generation)

Written 2026-12-16 before any recipe change. The levers are defined in
[PERF.md](PERF.md) §6 (2026-10-04, "Zweitmeinung") and listed in
[backlog.md](../dev/backlog.md). Those numbers are estimates from the Mac
measurement notes, not re-measured here. Nothing in this note was shipped by
writing it.

Rule from the backlog: G1–G5 **change the recipe or the production default**, so
each one needs this note, an opt-in flag (or a clearly switched default), and a
measurement on the current build before it is enabled.

## Shared surface

| Area | Files | Why it is in the radius |
|---|---|---|
| NAR solver / scheduler | `engine/src/yue2/yue2-nar-graph.h`, `yue2-nar-loop.h`, `yue2-pipeline.h`, `yue2-request.h`; `server/src/services/training/*` only for training | G1 and G5 sit here. `yue2_nar_solve` calls the midpoint step at 32 steps and the NAR attention block. |
| YuE2 inference graph | `engine/src/yue2/yue2-lm-graph.h` (AR), `yue2-nar-graph.h` (NAR), `yue2-model.h` | G2, G3 and G5 change graph shape or resident weight dtype. |
| Model loading / selection | `engine/src/yue2/yue2-model.h` (`yue2_quant_rank`, `yue2_discover`, `yue2_load_parts`), `server/src/services/backends/yue2/client.ts`, `server/src/data/model-registry.json` | G3 (NAR weights F16) and G4 (which checkpoint production selects). |
| Quality / outputs | VAE decode (`engine/src/yue2/yue2-vae-graph.h`) is NOT in the radius; the NAR latent output is | G1/G5 change the latent trajectory, so audio differs sample for sample. |
| Training | Joint trainer `yue2-aitk-*` and NAR/AR trainers are NOT in the radius, except that adapters trained on ConvRot vs GGUF bases (G4) are separate artifacts | Do not mix adapter evidence across bases. |

## G1 — DPM++2M-NAR solver

**What changes:** replace the native 32-step midpoint ODE solver with a
DPM++2M-style second-order solver over the same NAR velocity network. Estimated
up to ~-30% job time (fewer NFE), unmeasured on the current build.

**Blast radius:**
- Only the NAR ODE solve: `yue2_nar_solve` and the Lua full-loop solver bridge
  (`yue2-nar-loop.h`) already accept `infer_method` / `scheduler`; G1 either adds
  a native solver value or a plugin path.
- Changes every generated sample (different ODE discretisation). It is a recipe
  change, not an optimisation.
- Step budgets, progress events, VRAM estimates and the NAR chunk loop assume
  `req.ode_steps` evaluations per chunk × variation group
  (`yue2-pipeline.h:1434`). A different NFE count must keep that accounting
  honest.
- Resumable generation and the Lua scheduler's step count must stay
  deterministic.

**Gate before default:** paired A/B at the same seed with a listening test
(the backlog still requires the listening test; this note is G1's blast-radius
note). Rollback: keep the native midpoint solver as the default until the A/B
passes.

## G2 — Fuse QKV and gate/up, `ggml_swiglu_split`, drop cont copies

**What changes:** in the GGUF (non-ConvRot) path of the AR and NAR blocks, fuse
the separate `q`/`k`/`v` and `gate`/`up` matmuls into one wider matmul, use
`ggml_swiglu_split` for the GLU, and remove redundant `ggml_cont` copies around
the attention and FFN views. Estimated job -3..-6% (untouched code today:
`engine/src/yue2/yue2-lm-graph.h` and `yue2-nar-graph.h` still issue the
separate matmuls on the GGUF path; the ConvRot path already fuses qkv and
gate_up through `yue2_convrot_linear`).

**Blast radius:**
- Inference graph only, both AR and NAR halves; weights stay in the same GGUF
  files but the loader may need concatenated weight views or two matmuls that
  share one activation.
- Changes GEMM shapes and accumulation order → output is not bit-identical.
  Needs a numerical gate (logit / latent parity bar) and ideally an ear check.
- `ggml_swiglu_split` only exists if the pinned ggml fork has it; adding a ggml
  op/header change triggers the full CUDA rebuild (trap 1 in the flash-attn
  skill). Prefer a graph-only change unless the op is already present.
- ConvRot path already fuses: G2 mainly benefits the default Q8_0 GGUF pack.

**Gate before default:** same-seed latent parity against the current graph on a
fixed prompt, then job-time measurement. Rollback: keep the old graph behind an
env switch for one release.

## G3 — NAR weights F16 instead of q8_0

**What changes:** ship/load an F16 NAR half instead of the q8_0 NAR weights.
Estimated job -3..-6%, +1.3 GB VRAM/disk.

**Blast radius:**
- Model packaging and registry: `model-registry.json` (size/SHA entries),
  `yue2_quant_rank` / per-part GGUF discovery, install/validate paths, and the
  model-manager download sizes.
- Loading: `yue2_load_parts` must load the NAR half from a different quant than
  the AR half (or a separate F16 file); today the LM quant is one file for both
  halves.
- Memory: +1.3 GB shifts the fit table for every GPU tier; low-VRAM profiles may
  no longer fit with the companion adapter.
- Quality: q8_0 → F16 should be close to lossless, but per the backlog the f16
  K/V NAR listening test is still owed; G3 is a different lever (whole NAR
  weights vs K/V cache dtype) and needs its own measured diff.

**Gate before default:** output diff vs q8_0 on the fixed prompt set, VRAM
measurement on the smallest supported card, and a listening test. Rollback:
q8_0 pack stays the default until the F16 pack passes.

## G4 — Confirm production does not use the ConvRot checkpoint

**What changes:** audit only (no code change expected). The production default
pack is the Q8_0 GGUF (`yue2-lm-q8_0.gguf` + VAE + companion). The INT8 ConvRot
checkpoint is a separate, user-selectable generation option and the Joint
Training base (`server/src/data/model-registry.json`,
`yue2ConvRotCheckpoint()` in `server/src/services/training/yue2JointTrainRunner.ts`).

**Why it matters:** all G1/G2/G3 speed estimates and the CUDA ConvRot kernel work
were measured on different paths; a production default that silently selected
ConvRot would invalidate the GGUF timings and the adapter lineage. Check the
resolved `variants.lm.selected` in a fresh install with no model preference
before quoting any G-series number. This is a verification item, not a lever.

## G5 — NAR attention with upstream `flash_attn_ext`

**What changes:** the NAR inference attention block already has a flash path
(`use_flash` → `ggml_flash_attn_ext` with `GGML_PREC_F32`) in
`yue2-nar-graph.h:554`. Verify it is actually taken at the production NAR
shapes (T, chunk length, GQA, prefix concat, CFG batch) on CUDA, and measure it;
if it is off or slower, tune dispatch rather than adding a second path.

**Blast radius:**
- Inference NAR graph only; AR attention is separate (`yue2-lm-graph.h:307`).
- Flash changes attention arithmetic (F16 K/V cast, F32 accumulate) → latent
  diffs vs the manual chain; gate with the existing parity bar.
- Related open lever: f16 K/V in NAR attention (PERF.md §7 B) is still blocked on
  a listening test. G5 measures the existing flash kernel on the current build;
  do not fold the f16 K/V recipe change into it.
- The `dQ/dV` restructuring lever is training-side (flash-attn-training skill)
  and waits on limiter data; it is out of G5's radius.

**Gate before default:** paired same-seed timing at the real NAR shapes (chunked
generation, not a short proxy per PERF.md's measurement rules), latent parity,
and a note in PERF.md with date, command and numbers.

## Sequence

1. G4 is a free audit; do it first so every later timing names the right default
   path.
2. G5 and G2 are graph/timing measurements that can be gated mechanically.
3. G3 needs packaging work plus memory re-fit.
4. G1 needs a listening test and changes the recipe; it stays last.

No lever changes a training recipe, and none should be switched on globally
without the gate named above.
