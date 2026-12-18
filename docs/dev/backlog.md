# Backlog

Every open piece of work in the repo, in one index. A row names what is left,
where the detail lives, and what has to be true before it can start. The detail
is not copied here: one fact, one home. A number on this page is a size estimate;
the page it points at is the one that has to be current.

Rows are ordered by what to take next, not by how much work is left. Add a row
when work is agreed and not started, and delete it in the change that finishes
it. Settled decisions stay where they are recorded —
[frontend-architecture.md](frontend-architecture.md) §9 and the decisions pages
those sections name — so this page never argues with the code.

## Take next

Ordered by what waiting costs, not by size. The first item is the only one that
blocks another person.

1. **Open the HOT-ggml PR.** All three prerequisites landed on 2026-12-09: the
   format-warning class is gone (18 sites — the render numbers and the two smoke
   commands are in [PERF.md](../perf-notes/PERF.md) §4), and neither smoke half
   regresses. What this checkout still cannot check is clang's own warnings: there
   is no clang here, so a macOS build of the same tree is the reviewer's step, not
   this checkout's ([PERF.md](../perf-notes/PERF.md) §4).

## Frontend

| Work | Detail | Starts when |
|---|---|---|
| The dead exports: 7 route clients (`/stream-sessions`, `recombineStems`, the training defaults three), 3 checkpoint-ladder default exports, and 3 unused types (`TrainingPreviewSource`, `Mm3Rung`, `Yue2Arrangement`) | [frontend-architecture.md](frontend-architecture.md) § Dead code | Re-checked 2026-12-17: `dead-code:exports` reports 10 exports and 3 types; the file-level `npm run dead-code` gate is clean. Delete each route client when its panel lands in the workflow runner. Remove the ladder defaults and unused types in a separate UI cleanup after checking for dynamic imports. |
| The shared primitives still to create | [frontend-architecture.md](frontend-architecture.md) § Shared primitives still to create | When the second consumer's change needs one. A single call site is not shared code. |
| The gated classes with sites left | [frontend-architecture.md](frontend-architecture.md) § Gated classes with sites left | With the file that owns the sites, because a count only falls. |
| Model catalogue virtualisation | [frontend-architecture.md](frontend-architecture.md) § Waiting on a trigger | A rendered list passes 200 rows. |
| The `features/` rename and the `components/shared/` split | [frontend-architecture.md](frontend-architecture.md) § Waiting on a trigger | A split can move the folders with it; a new primitive needs a home. |
| The per-file sweeps: the remaining literal JSX strings, the remaining hex literals, the mixer's style-object palette | [frontend-architecture.md](frontend-architecture.md) § Per-file sweeps | A file's strings and colours move when that file is edited; the mixer's palette (`shared/stem-mixer/stemMixerStyles.ts`) waits for a session with stems loaded. |
| The UI kit migration: classic's pages still use `Slider`/`Toggle`/`StyledSelect`, so the kit carries its own copies of the three | [ui-design.md](ui-design.md) § The UI kit and the tint | A studio split can move one page at a time. The `/kit` page and the shell skins (`shells/starter`, `shells/studio`) already build on the kit; `MidiSoundFontPicker` uses its button |

## Engine and training

| Work | Detail | Starts when |
|---|---|---|
| YuE2 training audit rows 0 and 2 (rows 1, 3, 4 and 9 landed on 2026-12-07 and 2026-12-09, row 5 and row 7 on 2026-12-15, row 8 on 2026-12-16; row 1 is the block-only contract) | [yue2-training-audit/README.md](yue2-training-audit/README.md) §9 | Row 0's harness landed 2026-12-16 (`server/scripts/yue2-eval.ts` + `yue2EvalReport.ts`); its E0/E1 base-vs-base renders await the blind ear scoring that confirms the noise floor, which gates rows 1-9. Row 2: an adapter that changes only `llm2vae` must show its effect at render with the companion merge; `models/yue2` already carries `nar_lora_joint_v9.safetensors`. |
| MM3 adapter-render drift and endings | [minimax-music3.md](../user/training/minimax-music3.md) § Known limits | Pitch/tempo drift has no known cause; natural endings land 20–50%. Per-take diagnostics landed 2026-12-16 (`[MM3-Diag]` engine line, `[MM3] Take k/N` server line); a failing adapter render is still needed before changing the recipe (no MM3 LM adapter is in `models/mm3`). |
| VRAM stays resident after a failed render | [troubleshooting.md](../user/troubleshooting.md) § Out of VRAM | The cause is unknown. Reproduce with the engine log and GPU state from a failed session. |
| YuE2 ConvRot generation omits the joint companion decoder | [quality.md](../user/quality.md) § YuE2 | Keep ConvRot as a training-time checkpoint until the companion decode path exists, or add it. |
| Four trainer decisions: the trigger-stamper approval (and the manual override UI), the bf16 listen test, ConvRot bases for `train-dit`, Top-K DiT quality | [training-internals.md](training-internals.md) § Pending / open decisions | Approval, a listening test, a convrot spike, and a quality check respectively. |
| The perf levers still open: f16 K/V for NAR, dQ/dV restructuring, the generation levers G1 to G5 | PERF.md §4, §6, §7; [g1-g5-blast-radius.md](../perf-notes/g1-g5-blast-radius.md) | f16 K/V needs a listening test; dQ/dV waits on limiter data; G1 to G5 change the recipe — the blast-radius note is written (2026-12-16), each lever still needs its own gate and measurement. |
| MM3 adapters on an f16 LM base | [minimax-music3.md](../user/training/minimax-music3.md) § Using the result; `.claude/skills/mm3-lm-adapter-training/reference/rendering-and-losses.md` | Reproduce or fix the defective f16 adapter-apply path. Generation now refuses an adapter render on f16/auto, so the failure is visible rather than garbled. |
| The HeartMuLa Q8_0 encoder pack | [heartmula-publishing.md](heartmula-publishing.md) § Component gaps | The quantizer now flattens the scalar encoder's 3-D conv kernels to 2-D rows for Q8_0 and the loader restores the shape (synthetic-verified 2026-12-16; no HeartMuLa model in `models/`). Then the pack is built, hashed and validated on a GPU |

## Blocked on something this checkout does not have

| Check | What it is for |
|---|---|
| A listening test | `compare-studio/useAbEngine.ts`, the SA3 STORM stream, the bf16 A/B, f16 K/V in NAR, MM3 NVFP4 and the SA3 quant packs |
| A React DevTools trace | Virtualising the library, which mounts every row today, and the `useAppRuntime` selectors split, which needs a render-hotspot report first |
| A release build | The bundle-composition report |
| Real devices | The INP and LCP budgets |
| A session with stems loaded | `shared/StemMixer`'s style-object palette (`shared/stem-mixer/stemMixerStyles.ts`, applied as `style={styles.x}`), which cannot be converted without seeing the mixer in both themes ([frontend-architecture.md](frontend-architecture.md) § Per-file sweeps) |
| A GPU and hours | Every YuE2 audit rung, every perf lever, and the ACE LM default-recipe re-measure after the soft-prompt flash gate was relaxed on 2026-12-15 ([flash-attn-training](../../.claude/skills/flash-attn-training/SKILL.md) §3, R2) |
| A person with the app running | The 12 missing studio screenshots; the three `TODO(verify)` markers still in tracked pages — two in `docs/user/backends.md` (typical VRAM, time per song) and one in `tools/release-gate/README.md` (the half-hour subset estimate) — recounted 2026-12-16; `.claude/skills` has none ([docs-contributing.md](docs-contributing.md)). Every missing image already carries the screenshot-needed comment |
| A running app with a generation behind it | The UI server-state acceptance the audit left open: live request counts before and after, simultaneous consumers, tab return, a worker switch, delayed MIDI deletion, VST failed-load retention, download completion and generation progress/delivery ([architecture.md](architecture.md) § Verification and remaining acceptance) |
| A touch screen, and a song with audio | The lyric editor's unexercised paths: the 10 px drag threshold, the two-finger mean, and a playhead moving on the engine's snapshot with real audio ([lyric-editor-audit.md](lyric-editor-audit.md) § What is still open) |
| A labelled corpus | Any accuracy figure for lyrics alignment — the numbers in "What would have to be measured first" were never produced ([lyrics-alignment/README.md](lyrics-alignment/README.md) § Risks and open questions) |

## Keeping this page honest

- **A row is a pointer, not a copy.** If a number here disagrees with the page
  it names, the page is right and this row gets fixed.
- **A page keeps its own detail.** Area pages stay the record for their area;
  this page is the only place that sees all of them at once.
- **A finished row is deleted in the change that finishes it.** A row that cannot
  be finished or started is moved to the blocked table with the reason, not left
  looking ready.
