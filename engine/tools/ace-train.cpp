// ace-train.cpp — HOT-Step training toolchain.
// Phase 2 ships one subcommand: `preprocess`.
//
// Standalone tool (no acestep-core): every engine module it uses is a
// header-only `static` API. Machine-readable JSONL on stdout (--jsonl),
// human logs on stderr. Exit: 0 ok, 1 runtime failure, 2 usage.
//
// docs/plans/2026-07-27-preprocess-implementation.md §3.1

// MM3 training path. mm3-dav-encode.h is training-only (audio -> target
// latents); the rest are the same headers ace-server uses, included here for the
// conditioning rollout (mm3-condition). All header-only static APIs.
#include "minimax/mm3-dav-encode.h"
#include "minimax/mm3-tokenizer.h"
#include "minimax/mm3-request.h"
#include "minimax/mm3-ar-loop.h"
#include "minimax/mm3-hiddens-file.h"
#include "minimax/mm3-cond-graph.h"
#include "minimax/mm3-rvq-encode.h"  // audio -> RVQ codes (open-RVQ 169M)
#include "minimax/mm3-rec7.h"        // audio -> LM frame hiddens (rec7 state encoder)
#include "train/mm3-lm-load.h"          // MM3 LM -> the ACE LM trainer's struct
#include "train/mm3-lm-train-run.h"     // MM3 LM LoRA trainer
#include "train/mm3-dit-train-run.h"   // MM3 flow-DiT LoRA trainer
#include "train/mm3-retarget-run.h"  // over-length track excision (repeat-skip)
// YuE2 NAR LoRA trainer (docs/plans/yue2/08-nar-lora-trainer.md phase 2).
// Header-only like everything else here; pulls the yue2/ loader, LM graph and
// NAR graph in transitively. Phase 2 ships --fd-check only.
#include "train/yue2-nar-train-run.h"
// YuE2 preprocess (phase 4 data path): audio folder -> cached VAE latents +
// the manifest the trainer reads. Pulls yue2/yue2-vae-encode.h and the repo's
// own audio decode/resample path (audio-io.h) in transitively.
#include "train/yue2-preprocess-run.h"
// YuE2 real-audio semantic tokenizer (docs/plans/yue2/12-tokenizer-oracle-pin.md):
// fills the codec_ids slot yue2-preprocess reserves. Pulls yue2/yue2-mert.h and
// yue2/yue2-tok-head.h in transitively; must follow yue2-preprocess-run.h,
// whose decode helpers it reuses rather than re-implementing.
#include "train/yue2-tokenize-run.h"
#include "train/yue2-guide-run.h"
// YuE2 native forced aligner (docs/plans/yue2/17-mms-fa-port.md §5): fills the
// cursor_words slot the AR trainer's lyric-cursor loss reads, replacing
// engine/tools/yue2-cursor-bridge.py and the torchaudio install behind it.
// Pulls yue2/yue2-mmsfa.h and yue2/yue2-ctc-align.h in transitively.
#include "train/yue2-align-run.h"
// YuE2 SheetSage2 lead-sheet transcriber (docs/plans/yue2/19-sheetsage2-cot-
// training.md "Engine plan", docs/plans/yue2/23-sheetsage2-progress.md phase
// 3c): fills the abc/abc_error slot the cot=full AR/NAR conditioning (a
// later phase) reads. Pulls yue2/sheetsage-pipeline.h and everything it
// composes (encoder, decoder, grammar, tokens, events, stitch, notation) in
// transitively.
#include "train/yue2-sheet-run.h"
// YuE2 AR LoRA trainer (docs/plans/yue2/14-ar-lora-contract.md). The AR half is
// YuE2's COMPOSER — it writes the semantic token stream that fixes melody,
// phrasing and structure — and training it needed ground-truth codec tokens for
// real audio, which did not exist until the encoder landed (0b8c3f1c/b95540c0).
// Must follow yue2-nar-train-run.h: it reuses that file's LoRA factor struct,
// its splitmix64 RNG and its kaiming/zero adapter init verbatim.
#include "train/yue2-ar-train-run.h"
#include "train/yue2-aitk-runtime.h"
#include "train/yue2-aitk-import.h"
#include "train/yue2-aitk-native-import.h"
#include "train/yue2-optim-check.h"
#include "train/yue2-aitk-batch-check.h"
#include "model-registry.h"
#include "train/dit-train-run.h"   // pulls in every dit-*.h (DiT LoRA trainer)
#include "train/lm-train-run.h"    // pulls in every lm-*.h (LM LoRA trainer)
#include "train/preprocess-run.h"  // pulls in st-write.h + preprocess-io.h
#include "train/spike-run.h"       // Phase-0 training spike (evidence code)
#include "train/sa3-train-run.h"   // Stable Audio 3 DoRA-rows trainer
#include "train/heartmula-prepare.h"  // HeartMuLa: audio + text -> codes + prompt ids
#include "train/heartmula-train-run.h"  // HeartMuLa backbone LoRA trainer
#include "train/flash-lm-train-run.h"   // ACE Music Flash LM LoRA trainer
#include "train/flash-dit-train-run.h"  // ACE Music Flash DiT LoRA trainer
#include "flash/flash-prepare-run.h"     // ACE Music Flash: album folder -> LM/DiT training songs
#include "flash/flash-rerank-run.h"      // ACE Music Flash: those songs' tokens re-ranked by the base LM

#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#    include <windows.h>
#else
#    include <dirent.h>
#endif

// ─── JSONL emitter ──────────────────────────────────────────────────────────

static bool g_jsonl = false;

static void jl(const char * fmt, ...) {  // printf-style, caller writes the JSON
    if (!g_jsonl) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    putchar('\n');
    fflush(stdout);  // MANDATORY: Node reads line-by-line
}

static std::string json_escape(const std::string & s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (size_t i = 0; i < s.size(); i++) {
        unsigned char c = (unsigned char) s[i];
        switch (c) {
            case '"':
                o += "\\\"";
                break;
            case '\\':
                o += "\\\\";
                break;
            case '\b':
                o += "\\b";
                break;
            case '\f':
                o += "\\f";
                break;
            case '\n':
                o += "\\n";
                break;
            case '\r':
                o += "\\r";
                break;
            case '\t':
                o += "\\t";
                break;
            default:
                if (c < 0x20) {
                    char b[8];
                    snprintf(b, sizeof(b), "\\u%04x", c);
                    o += b;
                } else {
                    o.push_back((char) c);
                }
        }
    }
    return o;
}

static void jl_stage(const char * stage, const char * path, long long ms) {
    jl("{\"type\":\"model\",\"stage\":\"%s\",\"path\":\"%s\",\"ms\":%lld}", stage, json_escape(path).c_str(), ms);
    fprintf(stderr, "[ace-train] loaded %s (%lld ms)\n", stage, ms);
}

static void jl_warn(const char * msg) {
    jl("{\"type\":\"log\",\"level\":\"warn\",\"message\":\"%s\"}", json_escape(msg).c_str());
    fprintf(stderr, "[ace-train] WARN: %s\n", msg);
}

// ─── usage ──────────────────────────────────────────────────────────────────

static void print_usage(void) {
    fprintf(stderr,
            "ace-train %s — HOT-Step training toolchain\n"
            "\n"
            "usage: ace-train <subcommand> [options]\n"
            "\n"
            "Subcommands:\n"
            "  preprocess    Build per-song tensor caches from a dataset.\n"
            "  train-lm      Train a planner-LM LoRA from a preprocessed tensor cache.\n"
            "  train-dit     Train a DiT LoRA from a preprocessed tensor cache.\n"
            "  mm3-encode    MiniMax-Music3 DAV encode: raw f32 audio -> flow latents.\n"
            "                --enc <mm3-enc-*.gguf> --audio <in.f32> [--channels 2]\n"
            "                [--out <out.f32>] [--ref <latents.f32> : parity-gate against it]\n"
            "                [--tf32 on|off]  default off — TF32 costs ~5e-3 on the targets\n"
            "  detok-table   Dump the FSQ detokenizer output for every code: --dit <dit.gguf>\n"
            "                --out <table.f32>  (raw f32 [64000][5][64]; tools/lm-attr-probe)\n"
            "  mm3-lm-train  MiniMax-Music3 LM LoRA training. --lm --depth --manifest\n"
            "                --fd-check N instead: finite-difference gradient gate over N\n"
            "                probes (a falling loss is NOT evidence the backward is right\n"
            "                — see the DiT-trainer delta fiasco). Also cross-checks the\n"
            "                checkpointed gradients against the naive ones.\n"
            "                --f32-layers 2 makes that cross-check a real PASS/FAIL: it\n"
            "                truncates the trunk to 2 layers and mirrors them (and the\n"
            "                scored head slice) to F32, leaving only F32 reassociation\n"
            "                between the two routes, so ACE\' 2e-3 bar applies and a\n"
            "                failure means a wiring bug. Without it the check REPORTS\n"
            "                only: f16 rounding is larger than the defect it seeks.\n"
            "                --captions --codes --out, defaults = the validated recipe\n"
            "                (r256/a256, lr 8e-5, 800 steps, ckpt every 100, max-frames\n"
            "                1500, random crops). MUON IS THE DEFAULT at --muon-lr-scale\n"
            "                64 — the optimizer that FITS at r256 (AdamW second momentum\n"
            "                buffer does not), and a normalised update makes an AdamW LR\n"
            "                meaningless. 64 = best of {1,4,16,64} MEASURED, not tuned.\n"
            "                [--optimizer adamw|muon], same --muon-* knobs as train-lm;\n"
            "                because a run that classified ZERO parameters onto Muon\n"
            "                trains as AdamW and says nothing about it.\n"
            "                Checkpoints are PEFT dirs + a picker sidecar: point --out at\n"
            "                <adapters>/mm3-lm-adapters/<run> and they appear in the UI.\n"
            "                [--optimizer adamw|muon|prodigy]. prodigy ESTIMATES ITS OWN\n"
            "                step size, so there is no lr to tune: --lr becomes a pure\n"
            "                schedule multiplier and is forced to 1.0. Costs two extra\n"
            "                parameter-sized buffers over AdamW (s and the initial\n"
            "                weights). [--prodigy-d0 D] initial estimate, default 1e-6;\n"
            "                it only ever GROWS, so too small costs warm-up steps and\n"
            "                too large cannot be undone. Prodigy cannot --resume: the\n"
            "                state file carries m and v but not s/x0/d/r.\n"
            "                [--adapter-type lora|lokr] default lora. lokr trains a\n"
            "                Kronecker pair per slot (dW = kron(w1,w2)) and writes\n"
            "                lokr_weights.safetensors instead of a PEFT dir.\n"
            "                [--lokr-factor F] default 16 - THE size knob, and NOT the\n"
            "                6 that train-lm defaults to: on MM3 dims factor 6 gives\n"
            "                320.9M params (BIGGER than LoRA r64) where 16 gives 27.2M\n"
            "                (109 MB f32, 6.4x smaller than r64). ACE 4B dims are\n"
            "                smaller, which is why its default differs.\n"
            "                [--lokr-dim D] [--lokr-alpha A] default 512/512, but INERT\n"
            "                at factor 16: every w2 goes monolithic there and LyCORIS\n"
            "                forces alpha == dim, so lokr_scale is exactly 1.\n"
            "                [--lokr-w1-only] keep w2 monolithic-only (no w2_a/w2_b).\n"
            "                [--rslora] alpha/sqrt(r) instead of alpha/r, so the update\n"
            "                does not shrink with rank (16x at r256). Written to\n"
            "                adapter_config.json as use_rslora and re-derived by BOTH the\n"
            "                runtime and merge loaders — never one without the other.\n"
            "                LoRA only.\n"
            "                [--dora] learn a per-output magnitude on top of the LoRA\n"
            "                direction; exported as lora_magnitude_vector + use_dora. The\n"
            "                runtime path computes ||W+sBA||_col ONCE at adapter load\n"
            "                (W, A and B are all frozen there) and applies it; merge mode\n"
            "                folds it into the weights. LoRA only.\n"
            "                [--pissa] PiSSA init: A/B start on the site weight's top-r\n"
            "                singular directions (randomized SVD on the GPU; a q8_0 site\n"
            "                gets an F32 view of itself for the two big products). The\n"
            "                residual is folded into a FROZEN A0/B0 pair rather than\n"
            "                written back into the base, because there is nowhere to put\n"
            "                an F32 residual on a quantized base. Exports a plain rank-2r\n"
            "                LoRA: s(BA - B0A0) = s[B,-B0][A;A0], so no loader learns\n"
            "                anything. Plain LoRA only. Resumable: the init is rebuilt\n"
            "                and checked against the hash in the resume state.\n"
            "                [--pissa-oversample n] default 8, [--pissa-iters n] default 2.\n"
            "                [--hra] Householder Reflection Adaptation: --rank (even)\n"
            "                reflections on each site's INPUT, y = W(Rx). Its own\n"
            "                parameterization, not a LoRA modifier — no B tensor exists.\n"
            "                Exports an EXACT rank-r plain LoRA via (W U) Q^T plus\n"
            "                hra_vectors.safetensors for resume.\n"
            "                [--hira] W (.) (s*BA) and [--loha] (A1B1)(.)(A2B2). Neither\n"
            "                delta is low-rank, so both are MERGE MODE ONLY — runtime\n"
            "                mode refuses them by name rather than loading an adapter it\n"
            "                would then silently ignore. Mutually exclusive with --dora\n"
            "                and with each other.\n"
            "                [--attn exact|flash|flash-f32|flash-bf16] default exact. flash swaps\n"
            "                the manual attention chain for the fused\n"
            "                FLASH_ATTN_TRAIN/_BACK pair, so the [S_kv,S,Nh] softmax is\n"
            "                never materialised and attention memory is LINEAR in S\n"
            "                instead of quadratic — the term that caps --max-frames on\n"
            "                MM3's long crops. Refuses to start rather than fall back\n"
            "                when the backend cannot run the ops (a CPU split is\n"
            "                correct, unusably slow, and looks like a pass). NOT with\n"
            "                --prefix-frames > 0: a frozen KV prefix makes the mask\n"
            "                rectangular (exit 2). flash-f32 pins the same ops to strict\n"
            "                f32 (the v1 scalar kernels) — slower, and the mode\n"
            "                --fd-check should use. Gradients under flash are NOT\n"
            "                bit-identical to exact. flash-bf16 casts Q/K/V to BF16\n"
            "                (BF16 kernels, causal tile skip); CUDA sm_80+ only.\n"
            "                [--tf32 on|off] default off: F32 GEMMs run strict FP32\n"
            "                (SIMT). on lets cuBLAS use TF32 tensor cores.\n"
            "                [--pissa-fold on|off] default off. With --weights bf16 on a\n"
            "                q8_0 base (CUDA) and --pissa/--hot-pizza: each layer's BF16\n"
            "                weights are built as W - s B0 A0, so the frozen branch\n"
            "                leaves the graph (~11 %% per step). Not bit-identical.\n"
            "                [--ckpt-offload on|off] default off. The per-layer\n"
            "                activation checkpoints live in pinned host RAM, two on\n"
            "                the GPU: less VRAM for PCIe copies. Bit-identical.\n"
            "  mm3-lm-loss   Teacher-forced training forward, scored. --lm --depth --codes\n"
            "                --caption [--lyrics] [--max-frames N] [--crop-offset N]\n"
            "                [--target-shift N] [--no-prompt]  (falsification diagnostics).\n"
            "                Reports the frozen base's semantic cross-entropy: ~6.9 nats\n"
            "                means the whole input path is right, ~9.7 (= ln 16384) means\n"
            "                the model is learning nothing from the sequence.\n"
            "  mm3-lm-probe  Wiring gate for the MM3 LM trainer: load the MM3 LM into the\n"
            "                ACE LM trainer's struct and compare its cache-free forward\n"
            "                against the engine's own prefill. --lm <mm3-lm-*.gguf>\n"
            "                [--tokens a,b,c] [--layers N] [--depth <mm3-depth-*.gguf>]\n"
            "                [--weights f32-window|bf16] [--attn exact|flash|flash-bf16]\n"
            "                (the trainer's arithmetic). Runs the two sides\n"
            "                SEQUENTIALLY: two 17 GB copies do not fit on one card.\n"
            "  mm3-retarget  Rescue dataset tracks over MM3's 6:00 cap by removing one\n"
            "                repeated section, keeping the intro and the real ending.\n"
            "                --dataset <dataset.json> --out <dir> --essentia <extractor>\n"
            "                --vocal-dir <dir of <id>.json> [--ffmpeg <path>] [--dry]\n"
            "                [--target 360] [--margin 4] [--max-cost 0.45] [--guard 1.0]\n"
            "                [--protect-head 8] [--protect-tail 45] [--phrase 4]\n"
            "                Refuses any cut whose removed span contains singing, so the\n"
            "                lyric sheet stays valid. Writes <out>/dataset.json for\n"
            "                mm3-codes and mm3-lm-train, plus .seam.wav audition clips.\n"
            "  mm3-codes     MiniMax-Music3 dataset -> RVQ codes (LM training input).\n"
            "                --dataset <dataset.json> --rvq <mm3-rvq-*.gguf>\n"
            "                --enc <mm3-enc-*.gguf> --out <dir>\n"
            "                [--ffmpeg <path>|none] [--max-duration <sec>] [--tf32 on|off]\n"
            "                none reads audio_path as a stereo WAV already at the encoder rate.\n"
            "                --fixture <f.fix> instead: check the encoder graph against a\n"
            "                golden window from engine/tools/rvq-encoder-fixture.py.\n"
            "                Writes <out>/codes/<id>.codes, int32 [frames+1, 8], row 0 the\n"
            "                duplicated warm-up row. Replaces the WSL python exporter.\n"
            "                [--guide-k N] also writes <id>.guide: the encoder's top-N\n"
            "                semantic codes and log-softmax per frame (Y2GD), for the\n"
            "                synth request's lm_guide_file. mm3-launder takes it too,\n"
            "                plus [--keep-wav <dir>] to keep its render as <id>.wav and\n"
            "                [--keep-hiddens <dir>] to keep its condition as <id>.mm3hiddens.\n"
            "  mm3-preprocess  MiniMax-Music3 dataset -> flow-DiT target latents.\n"
            "                --dataset <dataset.json> --enc <mm3-enc-*.gguf> --out <dir>\n"
            "                [--ffmpeg <path>] [--max-duration <sec>] [--tf32 on|off]\n"
            "                Audio is transcoded at 44100 Hz (NOT the ACE path's 48000).\n"
            "  mm3-condition MiniMax-Music3 AR rollout -> flow-DiT conditioning cache.\n"
            "                --manifest <mm3_preprocess.json> --models <dir> --captions <dataset dir>\n"
            "                [--seed N] [--lm-quant Q] [--dit-quant Q; default Q2_K, never executed]\n"
            "                [--segment-sec S] default 60; 0 = one rollout per song, which\n"
            "                UNDER-COVERS long songs (the LM hits EOS early: 65%% on a 280 s track)\n"
            "                [--codes <dir>] ALIGNED mode: teacher-force <id>.codes (int32\n"
            "                [n_iter, 8], row 0 = un-emitted warm-up) from the RVQ encoder\n"
            "                instead of sampling from the caption. One replay per song, so\n"
            "                no segments and no seams; --segment-sec is then ignored.\n"
            "                [--codes-mode full|semantic] default full. `semantic` pins only\n"
            "                the semantic code (content/structure) and SAMPLES the 7 acoustic\n"
            "                codebooks, leaving timbre unspecified so a style adapter must\n"
            "                learn it. Full alignment describes the target so completely that\n"
            "                the adapter learns nothing (measured: identical to base).\n"
            "                [--lm-adapter <adapter_model.safetensors>] roll out through a\n"
            "                trained planner adapter (runtime path, same loader as /mm3/synth)\n"
            "                so the DiT trains on the hiddens a STACKED render feeds it.\n"
            "                [--lm-adapter-scale 1] [--lm-adapter-scale-attn 1]\n"
            "                [--lm-adapter-scale-mlp 1] [--trigger <word>] prepends\n"
            "                \"<word>, \" to every caption, the shape --trigger-prepend trained.\n"
            "  sa3-train     Stable Audio 3 medium DoRA-rows adapter training (official\n"
            "                train_lora.py recipe; CUDA or CPU, Vulkan/Metal lack OUT_PROD).\n"
            "                --manifest <json> --models <dir> --base-dit <sa3-dit-base-BF16.gguf>\n"
            "                --out <dir> [--steps 1000] [--rank 16] [--alpha 16] [--lr 1e-4]\n"
            "                [--duration 380] crop seconds (needs ~11 GB VRAM; 30 s ~4 GB)\n"
            "                [--seed 42] [--checkpoint-every 100] [--export-every 0]\n"
            "                [--resume] [--cache <dir>] [--inference-dit <gguf>]\n"
            "                [--train-seconds] also adapt the seconds_total embedder (upstream\n"
            "                does; the dora-rows-v1 export cannot carry it, so off by default)\n"
            "                [--bwd mm|outprod] [--tf32 on|off] [--jsonl]. <out>/STOP stops after\n"
            "                the current step with state saved; --resume continues bit-for-bit.\n"
            "  sa3-train-check  Replay the official SA3 trainer capture (tools/sa3-training-\n"
            "                step-fixture.py): --fixtures <dir> --base-dit <gguf> --models <dir>\n"
            "                [--bwd mm|outprod]. Exit 77 when fixtures or the base are absent.\n"
            "  mm3-train-dit MiniMax-Music3 flow-DiT LoRA training.\n"
            "                --cache <dir from mm3-condition> --models <dir> --out <dir>\n"
            "                [--dora] learn per-output magnitudes alongside LoRA factors.\n"
            "                [--rank 32] [--alpha 32] [--lr 1e-4] [--steps 200] [--crop 689]\n"
            "                [--grad-accum 1] [--seed 42]\n"
            "                [--song <substring>] overfit one song. Matches a SUBSTRING OF THE\n"
            "                FILENAME, not the cache id -- passing an id gives the unhelpful\n"
            "                \"no usable songs in the cache\".\n"
            "                [--logit-mean M] default 0; POSITIVE biases sigma toward 0, i.e.\n"
            "                toward mostly-clean crops. Raise it (~+1.0..+1.5) or the run\n"
            "                spends most steps near pure noise learning only the genre mean.\n"
            "                [--logit-std S] default 1\n"
            "                [--eval-every N] fixed holdout, sigma on a stratified grid, forward\n"
            "                only. Comparable ACROSS runs; training loss is not, because\n"
            "                --logit-mean changes which sigmas it is measured at. Reports\n"
            "                three sigma bands — a fix that only moves the high band has\n"
            "                learned the genre marginal again.  [--eval-n K] default 24\n"
            "                [--eval-crop F] default 689; PINNED independently of --crop so a\n"
            "                run at a different crop is still comparable. 0 = follow --crop.\n"
            "                [--crop-mode random|beginning|structured] default random,\n"
            "                which covers the whole song but leaves the opening and the\n"
            "                ending to chance: on a 204 s track a 128-frame random crop\n"
            "                reaches the end (the only place EOS is supervised) 2.6%% of\n"
            "                the time and starts at frame 0 0.02%% of the time, so renders\n"
            "                begin mid-song and never resolve. `beginning` always starts\n"
            "                at 0 - what SimpleTuner's truncation_mode does - so it only\n"
            "                ever sees each track's head and never an ending.\n"
            "                `structured` pins a share of steps to each end and\n"
            "                randomises the rest: [--crop-start-frac 0.2]\n"
            "                [--crop-end-frac 0.2]. Costs nothing - same crop length,\n"
            "                same memory.\n"
            "                [--crop-start-tiles 3] the start share puts half its weight at\n"
            "                frame 0 and half across aligned tiles K,2K,..: teaches the\n"
            "                intro->build->verse arc under short crops. 1 = frame 0 only.\n"
            "                [--end-crop-vary] [--end-crop-min 128] lever 4a (2026-09-08): end\n"
            "                crops draw their length in [min, K] and their frozen-prefix span in\n"
            "                [0, --prefix-frames], so a real ending is learned as a state rather\n"
            "                than one memorised frame. Off = the pinned end crop.\n"
            "                [--weights f32-window|bf16] default f32-window. `bf16` is\n"
            "                Lever A: the BF16 weight goes to mul_mat and the\n"
            "                backward's out_prod nodes are rewritten to mul_mat, so both\n"
            "                directions reach the BF16 tensor cores. Needs CUDA (falls\n"
            "                back with a warning otherwise); a q8_0/quant/F16 base is\n"
            "                cast to BF16 in-graph. It CHANGES the trained weights\n"
            "                — activation gradients are BF16-rounded at every layer.\n"
            "                [--depth-loss-weight 1.0] the acoustic loss: teacher-forced CE\n"
            "                through the FROZEN depth decoder, gradient into the adapter via\n"
            "                last_hidden. The depth decoder generates every acoustic codebook\n"
            "                from the LM hidden state at render, so a semantic-only objective\n"
            "                lets adapters shift vocal timbre (chipmunk/goblin renders). 0\n"
            "                restores the old objective, for A/B only. [--depth-loss-frames\n"
            "                128] frames sampled per step; the term needs the full depth\n"
            "                decoder resident (+1.2 GB f16).\n"
            "                [--ckpt-segments N] gradient checkpointing over the block stack.\n"
            "                Peak attention is n_blk*n_heads*S^2*4 B, so crop 2584 (30 s) needs\n"
            "                ~30.8 GB monolithic and is impossible without this; 6 segments\n"
            "                make it ~5.1 GB for ~1 extra forward. ggml's flash-attn has no\n"
            "                backward, so this is the ONLY lever.\n"
            "                [--ckpt-verify] run both paths on one micro-batch and compare.\n"
            "                Gate before trusting any checkpointed run; exits non-zero on\n"
            "                disagreement. With no --ckpt-segments it verifies and exits.\n"
            "                [--export-every N] snapshot mm3_lora_step<N>.safetensors along the\n"
            "                way. For the delta ladder: measure each with relnorm, ear-test the\n"
            "                1-5%% band (0.074%% proven inaudible, 17%% proven destroyed).\n"
            "                [--target all|mlpv] mlpv trains ONLY the timbre groups: MLPs +\n"
            "                attention V + to_out. No q,k (ablation-proven structure poison),\n"
            "                no proj heads (seed-dependent fuzz). Concentrates the whole delta\n"
            "                budget in what survives, instead of filtering at export.\n"
            "                [--attn exact|flash|flash-f32] default exact. flash swaps the\n"
            "                manual attention chain for the fused FLASH_ATTN_TRAIN/_BACK ops\n"
            "                (no mask, bidirectional); flash-f32 pins strict F32 kernels.\n"
            "                [--attn-verify] run one micro-batch on exact and flash arms and\n"
            "                report loss/gradient drift, then exit (GGML_BACKEND=CPU for the\n"
            "                f32 parity rung).\n"
            "                [--sign-check] measure the velocity target's sign, train nothing\n"
            "                [--bwd outprod] restore the slow CPU mul_mat backward (510x slower)\n"
            "                [--tf32 on|off] default off\n"
            "                Writes <out>/mm3_lora.safetensors; load with MM3_ADAPTER=<path>.\n"
            "  heartmula-prepare  Sample list (audio, tags, lyrics) -> HeartCodec codes and\n"
            "                prompt ids, the cache the HeartMuLa trainer reads.\n"
            "                --dataset <json>  [{id, audio, tags, lyrics}] or {samples: [...]}\n"
            "                --out <dir>       holds codes/ and heartmula_prepare.json\n"
            "                --models <dir>    tokenizer and RVQ, as inference finds them\n"
            "                [--encoder <dir>] HeartCodec encoder pack; default <models>/heartmula\n"
            "                [--ffmpeg <path>] decodes non-WAV audio; default ffmpeg on PATH\n"
            "                [--force]         re-encode samples whose codes are cached\n"
            "  roundtrip     One track through a backend's training encode and straight back to\n"
            "                audio, to hear what an adapter can learn from it.\n"
            "                --backend ace|sa3|heartmula|mm3|yue2  --audio <file>  --models <dir>\n"
            "                --out <x.wav>     reconstruction; x.source.wav is the encoder's input\n"
            "                [--max-duration S] crop as that prep does (ace 600, sa3 384, else none)\n"
            "                [--ffmpeg <path>] default ffmpeg on PATH\n"
            "                ace:  --vae <name|path> [--normalize none|peak] [--target-db -1]\n"
            "                      [--dtype f32|bf16] [--vae-chunk 384] [--vae-overlap 48]\n"
            "                yue2: [--vae standard|legacy] [--loudness-lufs 0 = off, or a target]\n"
            "                mm3:  [--enc <mm3-enc-*.gguf>]   heartmula: [--seed 42]\n"
            "  flash-prepare  A labelled album folder -> tokens, top-k labels and optional DiT latents.\n"
            "                --dataset <dataset.json or its folder> --out <dir> --mert <yue2-tok-*.gguf>\n"
            "                --head <flash-token-head-*.gguf> [--ffmpeg <path>]\n"
            "                [--latent-encoder <id> --model-registry <json> --models <dir>\n"
            "                 [--decoder <flash-decoder.gguf>: required by MS2] [--no-bass-patch: MS2 trunk only]]\n"
            "                [--plan-lm <flash-lm.gguf> [--plan-depth 2]: the base LM writes each plan].\n"
            "  flash-rerank   The base Flash LM re-ranks a flash-prepare corpus's music tokens, in place.\n"
            "                --lm <flash-lm.gguf> --corpus <dir> [--strength 3]. Scores must be in the manifest.\n"
            "  flash-plan-sample  Debugging: write Flash plans as compose() does, with an optional LM adapter,\n"
            "                and print every attempt write_plan rejects. --lm <lm.gguf> --caption <text> [--lora]\n"
            "                [--lyrics] [--bpm] [--duration] [--keyscale] [--timesignature] [--seed] [--takes].\n"
            "  flash-lm-train  ACE Music Flash LM LoRA on flash-corpus songs (exact music tokens).\n"
            "                --lm <lm.gguf> --corpus <dir> --out <dir> [--match <caption text>] [--holdout 3]\n"
            "                [--rank 16] [--alpha 16] [--lr 1e-4] [--steps 2000] [--save-every 250]\n"
            "                [--window 512] [--chunk 1024] [--depth 2] [--soft: the manifest's top-k as labels]\n"
            "                [--device CUDA0|CPU|...] [--pause-at N: save at N, exit 0]\n"
            "                [--resume <out>/state-stepN.bin: continue exactly; same recipe and songs].\n"
            "                <out>/STOP or Ctrl+C saves after the current step and exits 130.\n"
            "                Held-out loss prints at every save. Notes: train/flash-lm-train-run.h.\n"
            "                [--dit <dit.gguf> --dit-out <dir> [--dit-resume <dit-out>/state-stepN.bin]:\n"
            "                 train a flash-dit-train adapter in the same process, one DiT step per LM step\n"
            "                 [--dit-alpha 16]].\n"
            "  flash-dit-train  ACE Music Flash DiT LoRA on songs with exact tokens and latents (flash-corpus or an album).\n"
            "                --dit <dit.gguf> --lm <lm.gguf, for the tokenizer> --corpus <dir> --out <dir>\n"
            "                [--match <caption text>] [--rank 16] [--alpha 16] [--lr 1e-4] [--steps 2000]\n"
            "                [--save-every 250] [--window 768] [--accum 1] [--seed 1]\n"
            "                [--device CUDA0|CPU|...] [--pause-at N: save at N, exit 0]\n"
            "                [--resume <out>/state-stepN.bin: continue exactly; same recipe, DiT and songs].\n"
            "                <out>/STOP or Ctrl+C saves after the current step and exits 130.\n"
            "                Notes: train/flash-dit-train-run.h.\n"
            "  heartmula-train  HeartMuLa backbone LoRA (global q/k/v/o[, mlp]) on a heartmula-prepare\n"
            "                cache. Contract: engine/docs/HEARTMULA_TRAINING_CONTRACT.md.\n"
            "                --data <dir>      the heartmula-prepare --out directory\n"
            "                --out <dir>       state, adapters/step-N.gguf, control/\n"
            "                --models <dir> [--variant 3B] [--type F16], or --global/--local <gguf>\n"
            "                [--steps 480] [--rank 64] [--alpha 64] [--lr 1e-4] [--weight-decay 0.01]\n"
            "                [--grad-accum 4] [--seed 0] [--max-frames 0] [--max-grad-norm 0]\n"
            "                [--save-every 100] [--stop-after N] [--resume] [--name <adapter>]\n"
            "                [--weights f16|bf16] [--local-chunk 0 = auto]\n"
            "                [--attn auto|flash-bf16|flash|exact] global attention (auto: best the GPU runs)\n"
            "                [--keep-layers auto|-1|0..28] global blocks trained without recompute\n"
            "                (auto: most that fit; -1 recomputes every block and the local decoder)\n"
            "                [--lora-mlp] also train the backbone MLP (w1/w2/w3)\n"
            "                [--trigger <word>] stored in the adapter for generation to prepend\n"
            "                [--eos] train the end-of-song frame; [--crop-frames N] start-anchored crops\n"
            "                [--cb0-weighted] loss factors CB0 2.0, CB1..7 0.7..0.1 (normalised)\n"
            "                --eval base|<adapter.gguf> (repeatable) [--eval-samples id,id]: forward-only\n"
            "                held-out CE of --data, no training (stdout: HMTRAIN eval events)\n"
            "                control/checkpoint-now: checkpoint after this step, exit 3;\n"
            "                control/cancel: stop now, exit 4. stdout: HMTRAIN {json} events.\n"
            "                [--selftest <fixture dir>] check contract section 5 against the oracle\n"
            "  yue2-preprocess  Folder of audio -> cached YuE2 VAE latents + the manifest\n"
            "                yue2-nar-train reads. Encodes each source ONCE (posterior mean,\n"
            "                [64, frames] f32 channel-major) and cuts fixed clips out of the\n"
            "                cache, so a rerun over an unchanged folder re-encodes nothing.\n"
            "                --audio <folder>  flat scan for .wav/.flac/.mp3/.ogg/.m4a\n"
            "                --out <dir>       holds latents/ and yue2_preprocess.json\n"
            "                --models <dir>    (or --vae <path to a yue2-vae-*.gguf>)\n"
            "                [--vae standard|legacy|<path>]  default standard. A path also\n"
            "                pins the variant, and is refused if discovery would pick a\n"
            "                different quant than the one named.\n"
            "                [--clip-seconds <f>]  default 10 (= 250 frames at 25 fps). The\n"
            "                short tail of each file is dropped and a file shorter than one\n"
            "                clip is skipped with a warning, as upstream does.\n"
            "                [--caption-mode ace|yue2|txt|default|none]  default txt: the whole\n"
            "                same-named .txt as the caption. `yue2` is `ace` with the style\n"
            "                taken from <stem>.yue2.txt when present (the one-sentence\n"
            "                planner caption). `ace` parses it as a HOT-Step\n"
            "                Option-A dataset sidecar instead, taking `caption:` as the STYLE\n"
            "                and `lyrics:` as the LYRICS and discarding genre/bpm/key — which\n"
            "                is what the YuE2 AR prefix needs and what `txt` gets wrong, by\n"
            "                putting bpm and the whole lyric sheet inside [Tags]. `default`\n"
            "                uses --default-caption for every clip; `none` trains on the\n"
            "                empty-style prefix. The mode is recorded as `caption_format`.\n"
            "                [--default-caption \"...\"]\n"
            "                [--captions-only]  refill `caption` and `lyrics` in an EXISTING\n"
            "                <out>/yue2_preprocess.json and change nothing else. No VAE, no\n"
            "                decode, no CUDA; latents, codes and codec_ids are carried\n"
            "                through untouched. Only --out and --caption-mode apply.\n"
            "                [--decode auto|ffmpeg]  auto = the repo's own WAV/MP3 decoder\n"
            "                (+ its polyphase resampler) for those two, ffmpeg for the rest.\n"
            "                `ffmpeg` forces one resampler across a mixed corpus.\n"
            "                [--ffmpeg <path>]  default \"ffmpeg\"; required for FLAC/OGG/M4A\n"
            "                [--only <substr>] [--limit <n>]  case-insensitive name filter\n"
            "                [--tile-frames <n>] [--halo-frames <n>]  encoder tiling, default\n"
            "                750 / 20; the halo floor is the encoder's own receptive field.\n"
            "                [--force]  re-cut over an existing manifest built with a\n"
            "                different --clip-seconds. Cheap: the cached latents are\n"
            "                clip-length independent, so nothing is re-encoded.\n"
            "                [--loudness-lufs <f>]  default -14: every track is brought to this\n"
            "                integrated loudness (BS.1770) before encoding, boosts capped at a\n"
            "                -1 dBFS peak. Each source's gain is recorded for yue2-tokenize and\n"
            "                yue2-sheet. 0 = off (the old, unnormalized cache keys).\n"
            "                TF32 is forced off (the encoder is 50x outside its parity gate\n"
            "                on a TF32 cuBLAS handle) and there is no escape hatch.\n"
            "  yue2-guide     Source guide for YuE2 Cover renders: run the real-audio tokenizer\n"
            "                over one file and keep its top-K codes per 25 Hz frame.\n"
            "                --audio <file> --out <file.y2gd> [--topk 64] [--lufs -14|0]\n"
            "                [--tok <yue2-tok-*.gguf> | --models <dir>] [--ffmpeg <exe>]\n"
            "  yue2-tokenize  Fill the codec_ids slot yue2-preprocess reserves: run the YuE2\n"
            "                real-audio semantic tokenizer (MERT-v2-FullSong block 20 + the\n"
            "                8-layer head) over every source the manifest lists, write the\n"
            "                codes beside the latents, and add each clip its own sliced\n"
            "                codec_ids. The NAR trainer then conditions exactly as inference\n"
            "                does instead of training text-only.\n"
            "                --manifest <yue2_preprocess.json>  rewritten in place\n"
            "                --tok <yue2-tok-*.gguf>  (or --models <dir> to discover one)\n"
            "                [--only <substr>] [--limit <n>]  case-insensitive name filter.\n"
            "                A partial run leaves the rest of the clips text-only, which the\n"
            "                trainer accepts and says so.\n"
            "                [--decode auto|ffmpeg] [--ffmpeg <path>]  the same two routes\n"
            "                yue2-preprocess uses, at 48 kHz, so codes and latents come from\n"
            "                identical decoded samples.\n"
            "                [--force]  re-encode sources whose codes are already cached\n"
            "                [--dump-mert]  also write codes/<stem>.mert.f16, the head's instance-normed\n"
            "                [T25, 1024] input (fp16), for tokenizer-head training\n"
            "                [--dump-mert-blocks 4,8,12]  also write codes/<stem>.mert.bNN.f16 per\n"
            "                Conformer block NN (0..20), same treatment (implies --dump-mert)\n"
            "                Codes are RAW, in [0, 32768). The + codec_offset (151853) is\n"
            "                added once, at conditioning time, by the trainer.\n"
            "                TF32 is forced off, same rule as yue2-preprocess.\n"
            "  yue2-align     Fill the cursor_words slot the AR trainer's lyric-cursor loss\n"
            "                reads: CTC forced alignment (native MMS_FA) of each source's\n"
            "                own lyrics against its vocal stem, writing per-word spans to\n"
            "                <cache>/cursor/<name>.f32. Retires yue2-cursor-bridge.py and\n"
            "                the torchaudio install behind it.\n"
            "                --manifest <yue2_preprocess.json>  rewritten in place (.bak kept)\n"
            "                --mmsfa <mms-fa-f32.gguf>  the converted MMS_FA weights\n"
            "                --stems <dir>  holding <source name>/vocals.wav (Demucs htdemucs\n"
            "                layout). A source with no stem, or no lyrics, is skipped by name.\n"
            "                [--only <substr>] [--limit <n>]  case-insensitive name filter\n"
            "                [--cpu]  pin the backend to CPU (default: best available)\n"
            "                Each track runs as ONE forward: MMS_FA normalises the waveform\n"
            "                per utterance, so a chunked track is a different model input.\n"
            "                Budget ~5 GB and ~100 s per 4 minutes on 16 CPU threads.\n"
            "  yue2-sheet     Fill the abc/abc_error slot with a SheetSage2 lead-sheet\n"
            "                transcription of each source's own audio (ABC text: key, meter,\n"
            "                chords, melody). A source can decode fine and still fail to\n"
            "                RENDER a sheet (an interval too short for the notation grid, a\n"
            "                non-consecutive beat ID, no key decoded, ...) — a narrow, known\n"
            "                family of these is repaired and re-rendered automatically (see\n"
            "                --no-repair); anything else is written as abc_error, not a run\n"
            "                failure, and trains cot=off only (a later phase).\n"
            "                --manifest <yue2_preprocess.json>  rewritten in place, atomically,\n"
            "                after EVERY source (a transcription can run minutes)\n"
            "                --model <sheetsage2-*.gguf>  (or --models <dir> to discover one)\n"
            "                [--only <substr>]  case-insensitive name filter\n"
            "                [--force]  re-transcribe sources that already have abc/abc_error\n"
            "                [--melody-only]  write melody ABC without decoded harmony\n"
            "                [--refined]      SheetSage2-Refined (sheetsage2-refined-*.gguf beside the base)\n"
            "                [--key-mode]     with --refined: keys with modes (dorian, mixolydian, ...)\n"
            "                [--octave-register-gate]  with --refined: keep the model's octave in a window whose\n"
            "                sung-line median is already at/above the floor (default off: every window lifted +12)\n"
            "                [--register-floor <midi>]  floor for that gate, 0-127 (default 60; needs --octave-register-gate)\n"
            "                [--threads <n>]  pin the backend's thread count for this run\n"
            "                [--fast]  skip the encoder's exact-precision load (default: exact,\n"
            "                doc 23's fix for the F16-weight matmul narrowing that otherwise\n"
            "                fails G1 on long/dense windows)\n"
            "                [--no-repair]  disable the notation repair pass (yue2/sheetsage-\n"
            "                repair.h): a source that fails notation is always abc_error, exactly\n"
            "                as before that pass existed\n"
            "  yue2-nar-train  YuE2 NAR-half LoRA training (rectified flow; AR stays frozen).\n"
            "                --lm <yue2-lm-<type>.gguf> (or --models <dir>)\n"
            "                --manifest <yue2_preprocess.json>  the clip set to train on\n"
            "                --out <dir>  checkpoints, snapshots and the exported adapter\n"
            "                --style-template upstream|bare  (default upstream) how the artist\n"
            "                style string is built from trigger + caption: upstream's\n"
            "                \"<trig>, in the style of <trig>. <caption>. <genre>, <bpm> BPM,\n"
            "                key of <key>.\" (genre/bpm/key from the manifest, written by\n"
            "                preprocess from the ACE sidecar), or the bare \"<trig>, <caption>\".\n"
            "                Generation must compose the SAME string; the choice is stored in\n"
            "                the adapter's metadata as style_template.\n"
            "                --trigger <word>  prepended to every caption, and the word the\n"
            "                trained style is addressed by at generation time. Without one the\n"
            "                adapter has no handle; the loop warns.\n"
            "                [--name yue2_nar_lora]  export stem\n"
            "                [--optimizer prodigy|adamw|muon] (default prodigy)\n"
            "                [--prodigy-d0 1e-6] Prodigy ignores --lr; schedule base is 1.0.\n"
            "                [--muon-lr-scale 1] [--muon-momentum 0.95] [--muon-ns-steps 5]\n"
            "                [--muon-min-dim 16] [--muon-bucket 16] [--no-muon-nesterov]\n"
            "                [--rank 16] [--alpha 16] [--lr 1e-4] [--steps 800] [--warmup 50]\n"
            "                [--lr-scheduler cosine|constant] [--grad-accum 1]\n"
            "                [--max-grad-norm 1.0] [--weight-decay 0.01] [--seed 42]\n"
            "                [--caption-dropout 0.1]  chance per micro-step of swapping in the\n"
            "                EMPTY-style prefix, which is what keeps the base style reachable.\n"
            "                [--t-sampling logit-normal|uniform]\n"
            "                [--clip-seconds 10]  clip length; --frames wins, and an unset one\n"
            "                takes the manifest's own clip_frames.\n"
            "                [--save-every N]  <out>/yue2_nar_ckpt.bin (adapter + AdamW moments\n"
            "                + step) plus a <name>_stepN.safetensors snapshot.\n"
            "                [--resume]  continue that checkpoint. EXACT within one machine and\n"
            "                build: every draw is a pure function of (seed, micro-step), so no\n"
            "                RNG state has to travel. A different GPU/driver/ggml build, base\n"
            "                GGUF or manifest breaks it and cannot be detected here.\n"
            "                REFUSED: rank/alpha/target/grad-accum/frames/seed, and a change to\n"
            "                --trigger/--lyrics/--t-sampling/--caption-dropout (they move the\n"
            "                conditioning or the draw stream). NOTED, not refused: --steps/--lr/\n"
            "                --warmup/--lr-scheduler/--weight-decay/--max-grad-norm, which only\n"
            "                reshape the schedule from here on.\n"
            "                [--log-every 10] [--kv-cache 8]  cached AR-prefix K/V canvases,\n"
            "                ~104 MB each at 10 s clips; over the cap the least recently used\n"
            "                one is freed and rebuilt on demand.\n"
            "                [--clip-block 64]  micro-steps one working set of clips is held\n"
            "                for. With per-clip codec_ids every clip is its own conditioning,\n"
            "                so a uniform draw hits the cache only cap/N of the time and pays\n"
            "                an AR prefill on nearly every step; sampling inside a set sized\n"
            "                to the cache keeps it warm. 0 draws from the whole corpus, which\n"
            "                is right for the text-only regime. Both this and --kv-cache are\n"
            "                part of the resume signature.\n"
            "                Writes <out>/<name>.safetensors in the 08 §4 / 10 §3 key scheme\n"
            "                (yue2.blk.N.nar_*.lora_{A,B}.weight); load it through\n"
            "                /yue2/select-model's adapter field.\n"
            "                --fd-check N   finite-difference gradient gate over N probes, then\n"
            "                exit. A falling loss is NOT evidence of a correct backward, and\n"
            "                with segments = 1 there is no second backward route to cross-check\n"
            "                against, so this is the ONLY gradient gate this trainer has.\n"
            "                [--nar-layers K] default 2, and REQUIRED for a verdict: it\n"
            "                truncates the NAR stack to K blocks and mirrors them (plus the\n"
            "                final norm and the four flow heads) to F32, so the residual floor\n"
            "                is F32 reassociation rather than BF16 rounding. K=0 skips\n"
            "                isolation and REPORTS only. Refused on a quantized base -- it\n"
            "                would measure the quantizer.\n"
            "                [--fd-eps E] default 1e-2, and a FLOOR on the step rather than the\n"
            "                step: each probe perturbs its WHOLE tensor along v = g/||g|| and\n"
            "                the step is raised if 2*eps*||g|| would not clear the forward's\n"
            "                own resolution. A raised step is CAPPED at 5%% of the probed\n"
            "                tensor's own norm -- past that the central difference leaves the\n"
            "                linear regime -- and a probe that hits the cap is reported\n"
            "                INCONCLUSIVE, not FAIL. Read h/||w|| in the table.\n"
            "                TF32 is forced off here and there is no --tf32 escape hatch: the\n"
            "                gate requires F32, and a knob whose only honest setting is off is\n"
            "                a knob that lies.\n"
            "                [--frames T] default 250 (10 s at 25 fps). Contract §8: the\n"
            "                T x S_kv x Nh attention term is why 10 s clips are structural\n"
            "                here, not a default someone picked -- MM3's whole-song lesson\n"
            "                does NOT transfer.\n"
            "                [--target nar_attn|nar_attn_mlp|nar_attn_mlp_proj] default\n"
            "                nar_attn_mlp; --fd-check promotes it to ..._proj unless given\n"
            "                explicitly, so the flow-head probes have tensors to address.\n"
            "                [--manifest <json>] may repeat: every cache listed trains as one\n"
            "                set (same latent_dim and clip length).\n"
            "                [--companion] merge the tokenizer's companion decoder adapter\n"
            "                (nar_lora_joint_v9) under the NAR first, as the server does at\n"
            "                render time, so the adapter trains on the decoder it ships on.\n"
            "                [--audio-loss <w>] add w * an audio-domain loss: the clean-latent\n"
            "                estimate x_t - t*v is decoded through the frozen VAE and scored\n"
            "                against the source recording (log-mel + multi-res STFT + stereo\n"
            "                width), on steps with t <= [--audio-tmax 0.4]. The decode covers\n"
            "                [--audio-frames 150] frames plus [--audio-margin 25] each side.\n"
            "                References are decoded like yue2-preprocess did ([--ffmpeg\n"
            "                ffmpeg] for non-WAV/MP3). With --fd-check it checks the decoder\n"
            "                against the inference VAE, then gates the audio term alone.\n"
            "                [--style \"text\"] [--lyrics \"text\"] conditioning for the gate's\n"
            "                cot=off prefix (the loop takes captions from the manifest, and\n"
            "                --lyrics only as the fallback for a clip that states none).\n"
            "                [--vae-dir <dir>] accepted and IGNORED: latents reach the trainer\n"
            "                through the preprocess manifest, never by encoding audio here.\n"
            "                [--abc-dropout 0.5] [--no-abc]: doc 19 decision 4, matching the AR\n"
            "                trainer's own knob. When a clip's SOURCE carries a manifest `abc`\n"
            "                (a SheetSage2 lead sheet, written by `yue2-sheet`), the conditioning\n"
            "                prefix is built cot=full w.p. (1 - abc_dropout) instead of cot=off,\n"
            "                sheet spliced in exactly as inference does (prefix + abc + codec\n"
            "                window + MUSIC_END). --no-abc ignores every sheet and trains exactly\n"
            "                as before this existed. Clips whose source has no `abc` always train\n"
            "                off. Included in the resume fingerprint, like --caption-dropout.\n"
            "                --dump-cond <name> <off|full> <out.json>: writes one manifest\n"
            "                source's NAR conditioning ids as JSON and exits -- no training, no\n"
            "                GGML graph. G8's gate against a Python reference of ai-toolkit's\n"
            "                own NAR conditioning protocol.\n"
            "                YUE2_FD_LOSSGRAD=2 is the negative control: every probe must then\n"
            "                report rel ~= 0.5 and the gate must FAIL.\n"
            "                Weights are CC BY-NC 4.0; trained adapters inherit NC.\n"
            "  yue2-prepare-aitk    Prepare full native YuE2 caches for joint training.\n"
            "  yue2-import-aitk-cache  Import existing Toolkit caches without running encoders.\n"
            "  yue2-joint-train  Native YuE2 AR+NAR joint training (CUDA, ConvRot raw checkpoint).\n"
            "                --checkpoint <file> --dataset <schema1-manifest> --output <new-dir>\n"
            "                --steps N --save-every N --seed N --device CUDA0 [--resume <record>]\n"
            "  yue2-ar-train  YuE2 AR-half LoRA training: the COMPOSER. Next-token cross-\n"
            "                entropy over the CODEC POSITIONS of a whole song, never the\n"
            "                instruction/[Tags]/style/[Lyrics] head. Needs codec_ids, so run\n"
            "                `yue2-tokenize` first. [--abc-dropout 0.5] [--no-abc]: when a\n"
            "                source carries a manifest `abc` (a SheetSage2 lead sheet, written\n"
            "                by `yue2-sheet`), it trains cot=full w.p. (1 - abc_dropout) instead\n"
            "                of cot=off -- and for `full` the sheet tokens (+ABC_END+MUSIC_START)\n"
            "                ARE in the loss too, not just the codec span. --no-abc ignores\n"
            "                every sheet and trains exactly as before this existed. Sources with\n"
            "                no `abc`, and every minted row, always train off. --dump-sequence\n"
            "                <name> <off|full> <out.json>: writes one source's ids + supervision\n"
            "                mask and exits (G7).\n"
            "                --lm <yue2-lm-<type>.gguf> (or --models <dir>)\n"
            "                --manifest <yue2_preprocess.json>  read as SOURCES, not clips:\n"
            "                the source-level codec_ids file is the whole-song code array.\n"
            "                --out <dir>  checkpoints, the ladder snapshots and the adapter\n"
            "                --style-template upstream|bare  (default upstream) how the artist\n"
            "                style string is built from trigger + caption: upstream's\n"
            "                \"<trig>, in the style of <trig>. <caption>. <genre>, <bpm> BPM,\n"
            "                key of <key>.\" (genre/bpm/key from the manifest, written by\n"
            "                preprocess from the ACE sidecar), or the bare \"<trig>, <caption>\".\n"
            "                Generation must compose the SAME string; the choice is stored in\n"
            "                the adapter's metadata as style_template.\n"
            "                --trigger <word>  prepended to every caption, and the word the\n"
            "                trained style is addressed by at generation time.\n"
            "                --minted <manifest.json>  THE REGULARIZER, and it is structural,\n"
            "                not garnish: our encoder repeats adjacent codes 3.3-6.6%% of the\n"
            "                time against YuE2's own 0.02-0.17%%, which is out of distribution\n"
            "                in the direction that produces LOOPING, and the 50/50 mix of true\n"
            "                YuE2 tokens is the counterweight. Without it the run REFUSES to\n"
            "                start unless --allow-no-minted is also passed, and then it prints\n"
            "                a banner, exports minted: \"absent\" in the metadata, and has NO\n"
            "                minted_val loss to watch. The pack is Mothersuperior/\n"
            "                yue2-minted-corpus -> regularizer/minted_regularizer_pack.pt\n"
            "                (~100 MB, 4,732 songs), a torch pickle: convert it once with\n"
            "                engine/tools/convert-yue2-minted.py and pass the\n"
            "                minted_manifest.json it writes. A .pt path is REFUSED, not\n"
            "                half-read. --trigger is NOT applied to minted styles and the\n"
            "                minted_val hold-out is excluded from training, both as upstream.\n"
            "                [--artist-frac 0.5]  one draw per micro-step.\n"
            "                [--optimizer prodigy|adamw|muon] (default prodigy)\n"
            "                [--prodigy-d0 1e-6] Prodigy ignores --lr; schedule base is 1.0.\n"
            "                [--muon-lr-scale 1] [--muon-momentum 0.95] [--muon-ns-steps 5]\n"
            "                [--muon-min-dim 16] [--muon-bucket 16] [--no-muon-nesterov]\n"
            "                [--rank 128] [--alpha 128] [--lr 1e-4] [--steps 1600] [--warmup 50]\n"
            "                [--sched-steps 3000]  the cosine HORIZON (upstream's SCHED_STEPS),\n"
            "                which is longer than the run, so the cosine never reaches its\n"
            "                floor of 0.2*lr. [--lr-scheduler cosine|constant]\n"
            "                [--grad-accum 2] [--max-grad-norm 1.0] [--weight-decay 0.0]\n"
            "                [--adam-beta1 0.9] [--adam-beta2 0.95]  upstream's betas. NOT\n"
            "                lm-optim.h's (0.9, 0.999) default: run side by side on the same\n"
            "                twelve songs, ours descended from an identical step-0 loss to\n"
            "                0.032 by step 800 where upstream was still at 0.165. beta2 is\n"
            "                how long AdamW's second moment remembers, so it sets how hard a\n"
            "                small set is memorised.\n"
            "                --steps > 1500 is REFUSED without --allow-overtrain: upstream's\n"
            "                README is emphatic that past ~1500 steps the model MEMORISES the\n"
            "                songs, and its own pick from the ladder was step 800.\n"
            "                [--target attn|attn_mlp] default attn_mlp = upstream's own group\n"
            "                (qkvo + gate/up/down on all 28 layers). attn_mlp_embed is NOT\n"
            "                IMPLEMENTED and says so: the chunked head computes dL/dh by hand,\n"
            "                so a trainable lm_head needs a different design.\n"
            "                [--max-len 12288]  upstream's MAXLEN. A song over it truncates\n"
            "                WITHOUT MUSIC_END, so a truncated song never teaches a fake\n"
            "                ending. There are NO --crop-* flags: whole songs fit, and random\n"
            "                crops teach that a song may begin mid-flow -- MM3 paid for that\n"
            "                lesson twice. This also SIZES the buffers (one [H,S] F32 per\n"
            "                layer), so lowering it is the VRAM lever.\n"
            "                [--attn exact|flash|flash-f32] default exact. Flash removes the\n"
            "                retained [S,S,Nh] softmax -- 6.0 GiB at S=10,001 -- and is probed\n"
            "                at the run's real shapes with a HARD ERROR on an unsupported\n"
            "                backend, because a silent CPU split looks like a pass on every\n"
            "                number the run reports.\n"
            "                [--weights f32|native] default f32: mul_mat's activation backward\n"
            "                is out_prod, which is F32-only on CUDA.\n"
            "                [--chunk 256] supervised rows per CE chunk. The CODEC-range loss\n"
            "                is scored over a 32,769-row SLICE (MUSIC_END + the 32,768 codec\n"
            "                tokens), which is exactly what the sampler draws from -- but it is\n"
            "                a NAMED divergence from upstream's full 184,704-way softmax, so our\n"
            "                CE numbers are not comparable to the README's. [--ce-slice] drops\n"
            "                the full-vocab number each eval also logs for that reason. A `full`\n"
            "                example's SHEET-token span (--abc-dropout) is the one exception:\n"
            "                it always trains against the real full vocabulary, since its\n"
            "                targets aren't a contiguous slice the way codec ids are.\n"
            "                [--eval-every 100] [--log-every 20]\n"
            "                [--save-every 200] [--ckpt-from 600]  upstream's ladder: pick the\n"
            "                checkpoint BY EAR, not by held-out loss.\n"
            "                [--sidecars on|off] default on: when the manifest carries no\n"
            "                lyrics (it does not yet), read HOT-Step's ACE dataset sidecar\n"
            "                <stem>.txt beside the source audio. Falls back to --style/\n"
            "                --lyrics. A style-less, lyric-less prefix trains and is wrong, so\n"
            "                the loop says so loudly rather than silently.\n"
            "                [--cursor-weight 0.08]  upstream's CUR_W: the lyric-cursor auxiliary\n"
            "                loss. A [H,H] cursor head scores every codec frame against the\n"
            "                lyric tokens in the prefix and is trained to point at the words\n"
            "                being sung, from per-word forced-alignment spans named per source\n"
            "                as `cursor_words` in the manifest (f32 [n,5]: start, end, score,\n"
            "                char0, char1; engine/tools/yue2-cursor-bridge.py produces them).\n"
            "                REFUSED above 0 when NO artist song binds; 0 = off on purpose.\n"
            "                Measured to matter: alignment loss 12.3 -> 1.6 with it, 10.8 -> 16.3\n"
            "                without, on the same songs. The head is not exported.\n"
            "                [--ckpt-from 200] [--save-every 200]  snapshot ladder; the floor is\n"
            "                below upstream's 600 because the coherent rungs are early.\n"
            "                [--resume]  <out>/yue2_ar_ckpt.bin. EXACT within one machine and\n"
            "                build. REFUSED across rank/alpha/target/grad-accum/seed and any\n"
            "                change to --manifest/--minted/--trigger/--style/--lyrics/\n"
            "                --sidecars/--artist-frac/--max-len/--attn. NOTED, not refused:\n"
            "                the schedule knobs.\n"
            "                --fd-check N   finite-difference gradient gate over N probes,\n"
            "                then exit. A falling loss is NOT evidence of a correct backward.\n"
            "                [--ar-layers K] default 2 and REQUIRED for a verdict: truncates\n"
            "                the stack to K blocks and mirrors them (plus output_norm) to F32.\n"
            "                K=0 REPORTS only. Refused on a quantized base.\n"
            "                [--fd-eps E] default 1e-2, a FLOOR on the step, capped at 5%% of\n"
            "                the probed tensor's norm; a capped probe is INCONCLUSIVE, not a\n"
            "                FAIL. RUN THE GATE AT --rank 64, not 16 -- at low rank the cap\n"
            "                sits below the step the loss floor needs and every probe comes\n"
            "                back INCONCLUSIVE.\n"
            "                [--fd-frames 128] synthetic codec stream length for the gate.\n"
            "                YUE2_FD_LOSSGRAD=2 is the negative control: every probe must then\n"
            "                report rel ~= 0.5 and the gate must FAIL.\n"
            "                --forward-check N  the two checks FD CANNOT SEE, over a real\n"
            "                manifest song ([--fc-song K], default 0), then exit. FD verifies\n"
            "                the backward against the forward, so a WRONG FORWARD passes it.\n"
            "                (1) zero-init identity: with B == 0 the trainer's logits must\n"
            "                match yue2_ar_forward's at N supervised rows, to within the F16\n"
            "                KV round trip the trainer drops -- a tolerance, not equality.\n"
            "                (2) step-0 loss, to run against YUE2_AT_SUP_SHIFT=-1: shifting\n"
            "                the supervised window one row must move the loss well clear of\n"
            "                ln(32769)=10.397. A loss that does not move is the finding.\n"
            "                Writes <out>/<name>.safetensors as yue2.blk.N.{attn_*,ffn_*}.\n"
            "                lora_{A,B}.weight with __metadata__.format \"yue2-ar-lora-v1\".\n"
            "                NOTE: yue2-adapter.h maps nar_* sites ONLY today, so the merge\n"
            "                path will reject an AR adapter key by key until contract §7.3\n"
            "                lands. That is the correct failure, not an exporter bug.\n"
            "                Weights are CC BY-NC 4.0; trained adapters inherit NC.\n"
            "\n"
            "ace-train preprocess  (all paths absolute; long options only; \"--flag value\" form)\n"
            "\n"
            "  Input (exactly one required):\n"
            "    --manifest <path>          preprocess_manifest.json (server path)\n"
            "    --dataset  <path>          Side-Step dataset.json (standalone path)\n"
            "\n"
            "  Output (required):\n"
            "    --out <dir>                output directory; created if missing\n"
            "\n"
            "  Models (required):\n"
            "    --models <dir>             root scanned for name lookups\n"
            "    --dit <name|path>          DiT GGUF/dir — cond-enc weights, silence_latent, variant identity\n"
            "    --vae <name|path>          VAE GGUF/safetensors (must NOT be .onnx)\n"
            "    --text-enc <name|path>     Qwen3-Embedding GGUF/dir (also supplies BPE vocab)\n"
            "\n"
            "  Options (defaults shown):\n"
            "    --max-duration <sec>          600      0 = no truncation\n"
            "    --normalize <none|peak>       peak\n"
            "    --target-db <db>              -1.0     peak-normalize target\n"
            "    --dtype <f32|bf16>            f32      storage dtype for every tensor\n"
            "    --compat <hotstep|sidestep>   hotstep\n"
            "    --timbre <silence|zeros>      silence\n"
            "    --max-caption-tokens <n>      256\n"
            "    --max-lyric-tokens <n>        512\n"
            "    --vae-chunk <latent-frames>   384\n"
            "    --vae-overlap <latent-frames> 48\n"
            "    --ffmpeg <path>               (none)   required for non-WAV/MP3 input\n"
            "    --overwrite                   off      re-encode songs that already have a cache\n"
            "    --limit <n>                   0        debug: stop after n songs (0 = all)\n"
            "    --jsonl                       off      emit machine-readable JSONL on stdout\n"
            "    --verify <file>               debug: re-open a written .safetensors and report it\n"
            "    -h, --help\n"
            "\n"
            "ace-train train-lm  (all paths absolute; long options only; \"--flag value\" form)\n"
            "\n"
            "  Stages (default: extract,train,export):\n"
            "    --stages <csv>              subset of extract,train,export in that order\n"
            "\n"
            "  Input:\n"
            "    --tensors <dir>             preprocess variant dir (required for `extract`;\n"
            "                                also the default location of the codes file)\n"
            "    --codes <path>              lm_codes.jsonl  (default <tensors>/lm_codes.jsonl)\n"
            "    --out <dir>                 adapter output dir (required for train/export)\n"
            "\n"
            "  Models:\n"
            "    --models <dir>              root scanned by registry_scan() for name lookups\n"
            "    --dit <name|path>           FSQ-tokenizer source for `extract`\n"
            "                                (default: dit_path from <tensors>/preprocess_meta.json)\n"
            "    --lm <name|path>            LM base GGUF (required for `train`)\n"
            "    --lm-size <0.6B|1.7B|4B>    label written into adapter_config/base_model_name_or_path\n"
            "                                (default: inferred from the LM's hidden_size/n_layers)\n"
            "\n"
            "  LoRA:\n"
            "    --rank <n>                  16\n"
            "    --alpha <n>                 32\n"
            "\n"
            "  Resume:\n"
            "    --init-adapter <dir>        continue training from an exported run (PEFT LoRA or\n"
            "                                LoKr dir). Identity hyperparams (adapter type, rank/\n"
            "                                alpha, lokr dim/alpha/factor, --weights, base size)\n"
            "                                are ADOPTED from its lm_train_log.json; an explicit\n"
            "                                contradicting flag is refused. Fresh warmup+cosine;\n"
            "                                optimizer momentum starts cold. Epoch 1 should land\n"
            "                                near the source's saved_loss (logged as a check).\n"
            "\n"
            "  Optimizer / schedule:\n"
            "    --lr <f>                    1e-4\n"
            "    --epochs <n>                16          hard cap; target-loss usually stops earlier\n"
            "    --grad-accum <n>            4\n"
            "    --warmup-ratio <f>          0.05\n"
            "    --grad-clip <f>             1.0         0 = disabled\n"
            "    --weight-decay <f>          0.01\n"
            "    --seed <n>                  42\n"
            "    --target-loss <f>           0.4         0 = disabled (run to the epoch cap)\n"
            "    --order <shuffle|fixed>     shuffle     `fixed` = file order (A/B parity runs)\n"
            "\n"
            "  Sequence / memory:\n"
            "    --max-len <n>               0           0 = auto-fit from free VRAM\n"
            "    --vram-reserve-mb <n>       1024        headroom left unallocated\n"
            "    --low-vram <auto|on|off>    auto        per-layer checkpointing + chunked CE;\n"
            "                                            auto = ON iff --lm-size is 4B, or the naive\n"
            "                                            auto-fit would yield max-len < 2048\n"
            "    --attn-head-block <n>       -1          heads per attention block inside a segment;\n"
            "                                            0 = whole-head attention (naive behaviour),\n"
            "                                            -1 = engine picks (<=16 heads -> 0, else 8).\n"
            "                                            Must divide n_heads AND n*n_kv/n_heads >= 1\n"
            "    --lm-chunk <n>              128         trained positions per CE chunk (low-vram only)\n"
            "    --weights <f32-window|bf16> f32-window  projection GEMM dtype.\n"
            "                                            f32-window = the shipped per-segment F32 weight\n"
            "                                                         cast (cublasSgemm/TF32).\n"
            "                                            bf16       = BF16 projections + backward surgery\n"
            "                                                         (cublasGemmEx BF16). Needs a BF16\n"
            "                                                         base and low-VRAM mode, and CHANGES\n"
            "                                                         THE TRAINED WEIGHTS (the activation\n"
            "                                                         gradient is BF16-rounded at every\n"
            "                                                         layer). Not resume-compatible with\n"
            "                                                         an f32-window run.\n"
            "                                            EXPERIMENTAL, NOT ACCEPTED: its own parity gates\n"
            "                                            (--self-test T14/T15) measure OVER their bars —\n"
            "                                            max rel ~1.2e-1 vs a 2e-2 bar, cosine ~0.9995 vs\n"
            "                                            1-1e-4. Direction is close but not within spec;\n"
            "                                            judge a bf16 adapter by ear before trusting it.\n"
            "    --bwd <outprod|mm>          outprod     MUL_MAT activation-gradient formulation.\n"
            "                                            outprod = upstream ggml out_prod (F32-only on\n"
            "                                                      CUDA; forces an F32 weight, so the\n"
            "                                                      forward runs TF32).\n"
            "                                            mm      = mul_mat(cont(transpose(W)), grad) —\n"
            "                                                      identical maths, dtype-agnostic, so a\n"
            "                                                      BF16 weight uses BF16 tensor cores.\n"
            "                                                      ~1.7-1.8x per layer per step on an\n"
            "                                                      RTX 5090. Needs the HOT-ggml\n"
            "                                                      mm-backward change.\n"
            "    --attn <exact|flash|flash-f32>  exact   attention formulation.\n"
            "                                            exact = the shipped manual chain (mul_mat ->\n"
            "                                                    soft_max_ext -> mul_mat), which retains\n"
            "                                                    an [S,S,Nh] softmax per layer. Identical\n"
            "                                                    to what ran before this flag existed.\n"
            "                                            flash = fused FLASH_ATTN_TRAIN forward+backward,\n"
            "                                                    so that softmax is never materialised\n"
            "                                                    and attention memory is LINEAR in S. On\n"
            "                                                    the naive 0.6B/1.7B path the retained\n"
            "                                                    softmax is ~2034*S^2 bytes (29 GB at\n"
            "                                                    S 3800), which is what caps their\n"
            "                                                    sequence length today. EXPERIMENTAL: the\n"
            "                                                    gradients do NOT match exact bit for bit\n"
            "                                                    — they differ within a measured drift\n"
            "                                                    band, the same class as --bwd mm and\n"
            "                                                    --weights bf16. Aborts rather than fall\n"
            "                                                    back when the backend cannot run the\n"
            "                                                    ops: a CPU split would be correct,\n"
            "                                                    unusably slow, and look like a pass.\n"
            "                                                    Cannot be combined with\n"
            "                                                    --attn-head-block > 0 (exit 2).\n"
            "                                            flash-f32 = the same fused ops pinned to strict\n"
            "                                                    f32 (GGML_PREC_F32), i.e. the scalar\n"
            "                                                    kernels instead of the TF32 tensor-core\n"
            "                                                    ones `flash` selects. Slower; it exists\n"
            "                                                    to separate 'did fusion move the\n"
            "                                                    training' from 'did TF32 move it'.\n"
            "                                            lm_train_log.json records the requested mode AND\n"
            "                                            the arithmetic the backend actually launched.\n"
            "    --optimizer <adamw|muon|prodigy>  adamw  prodigy ESTIMATES ITS OWN step size (--lr is then a\n"
            "                                            schedule multiplier forced to 1.0; --prodigy-d0 <d>\n"
            "                                            is the initial estimate, default 1e-6) — the\n"
            "                                            Training Studio's default since 2026-09-03.\n"
            "                                            muon puts every 2-D parameter whose SHORT side is\n"
            "                                            >= --muon-min-dim on orthogonalized-momentum\n"
            "                                            (Newton-Schulz) updates. FOR A LoRA THE SHORT\n"
            "                                            SIDE IS THE RANK, so at rank 16 (the default)\n"
            "                                            every adapter matrix qualifies and at rank 8\n"
            "                                            none do — the startup line reports the split.\n"
            "                                            On the DiT this measured 1.41x fewer epochs to\n"
            "                                            target; it is untested on the LM.\n"
            "    --muon-lr-scale <f>         1.0         multiplies the shared LR schedule for Muon\n"
            "                                            params only. Muon's update is normalized, so its\n"
            "                                            LR does NOT mean AdamW's — the DiT needed ~20.\n"
            "    --muon-momentum <f>         0.95\n"
            "    --muon-ns-steps <n>         5           Newton-Schulz iterations\n"
            "    --muon-min-dim <n>          16          short-side floor for Muon eligibility\n"
            "    --muon-bucket <n>           16          params per batched Newton-Schulz (measured\n"
            "                                            optimum 8-16; larger is worse, the gather is\n"
            "                                            quadratic in bucket size)\n"
            "    --no-muon-nesterov                      use the plain momentum buffer, not g + mu*m\n"
            "    --batch <n|auto>            1           micro-batch size. NOT SUPPORTED in this build:\n"
            "                                            micro-batching was never written — the host\n"
            "                                            overhead it would amortise measures 9.3%% at 4B,\n"
            "                                            under the 10%% bar its build gate required.\n"
            "                                            Use --grad-accum to change effective batch size.\n"
            "    --loss-on-cot                           default ON\n"
            "    --no-loss-on-cot\n"
            "\n"
            "  Artist token (textual inversion):\n"
            "    --artist-token <name>       \"\"          train k embedding vectors bound to a trigger\n"
            "                                            instead of, or alongside, the LoRA. Touches no\n"
            "                                            weight: the vectors are spliced into the\n"
            "                                            caption span and learn from the gradient that\n"
            "                                            arrives through attention. Off by default, and\n"
            "                                            when off the prompt is byte-identical to a\n"
            "                                            pre-feature run (enabling it splits one\n"
            "                                            tokenizer call in two, which changes ids).\n"
            "                                            Works on BOTH the naive and the low-VRAM path;\n"
            "                                            the latter runs lm-ckpt.h's P1B backward over\n"
            "                                            the embedding stage, whose gradient has no\n"
            "                                            finite-difference rung yet.\n"
            "    --artist-token-k <n>        32          vectors, 1-256. 32 beat 8 on every eval metric.\n"
            "    --artist-token-init <word>  band        seed word; its FIRST token id becomes the\n"
            "                                            placeholder, and the learned tensor is a DELTA\n"
            "                                            on that token's embedding (zero-init = behaves\n"
            "                                            exactly like the seed word).\n"
            "    --artist-token-only                     freeze the LoRA and train only the vectors.\n"
            "                                            The adapter stays at its exactly-zero init, so\n"
            "                                            the run is a pure token train.\n"
            "    --artist-token-lr <f>       0           soft-prompt LR when training WITH the LoRA.\n"
            "                                            0 = same as --lr. TI wants ~50x a LoRA's rate,\n"
            "                                            so a joint run with one LR undertrains the\n"
            "                                            token or overcooks the adapter. Always AdamW,\n"
            "                                            never Muon, whatever --optimizer says.\n"
            "    --prefix-n <n>              0           trainable K/V prefix, n columns per layer\n"
            "                                            (prefix tuning). 0 = off. Learns 2*L*n vectors\n"
            "                                            of Nkv*D at DEPTH — ~60x a k=8 token's\n"
            "                                            parameters — and touches no weight. Shares\n"
            "                                            --artist-token-lr. Exact attention only.\n"
            "                                            Rides in the same adapter file as the LoRA.\n"
            "    --prefix-sigma <f>          0.02        init sigma for BOTH K and V (zero V would\n"
            "                                            give K exactly zero gradient forever).\n"
            "    --rslora                                alpha/sqrt(r) scaling (see train-dit). Written as\n"
            "                                            use_rslora; lm-adapter.h re-derives it at load.\n"
            "    --dora                                  learn a per-output-row magnitude on top of the\n"
            "                                            LoRA direction: y = (m/||W+sBA||)(W+sBA)x. m\n"
            "                                            starts at ||W||, so step 0 is a no-op. Written\n"
            "                                            as use_dora + lora_magnitude_vector; the LM\n"
            "                                            runtime computes the norm ONCE at load (W, A\n"
            "                                            and B are all frozen there) and applies it.\n"
            "                                            LoRA only, not with --hira/--loha.\n"
            "    --hira                                  HiRA: W (.) (s*BA). Same parameter count, high\n"
            "                                            effective rank. TRAINS AND EXPORTS, but the\n"
            "                                            AS1.5 planner LM has no merge mode and the\n"
            "                                            delta is not low-rank, so THIS ENGINE CANNOT\n"
            "                                            LOAD the result — you get a warning, not a\n"
            "                                            refusal. Use mm3-lm-train for a usable one.\n"
            "    --loha                                  LoHa: (A1B1) (.) (A2B2), LyCORIS hada_w* on\n"
            "                                            disk. Same load caveat as --hira.\n"
            "    --pissa                                 PiSSA init: A/B start on the weight's top-r\n"
            "                                            singular directions (randomized SVD), with the\n"
            "                                            residual folded into a frozen A0/B0 pair rather\n"
            "                                            than written into the base. Exports a plain\n"
            "                                            rank-2r LoRA, which this engine CAN load. Plain\n"
            "                                            LoRA only; not resumable.\n"
            "    --hot-pizza                             HOT-PiZZA: PiSSA whose rank-dropout mask hits the\n"
            "                                            principal component itself, not the delta, so a\n"
            "                                            random --rank-dropout share of the base's top-r\n"
            "                                            subspace is deleted every micro-step while the\n"
            "                                            album is fitted. Implies --pissa; same export.\n"
            "                                            Won the 2026-09-06 MM3 blind tests. Train loss\n"
            "                                            reads high under it: stop on steps, not loss.\n"
            "    --pissa-cache-dir <dir>                 cache the SVD init factors per base file / rank /\n"
            "                                            oversample / iters / layer range; a hit skips the\n"
            "                                            SVD and uploads identical bytes.\n"
            "    --pissa-frozen-f16                      hold the frozen A0/B0 pair in F16 (half the VRAM;\n"
            "                                            init cancels to f16 precision). Unheard.\n"
            "    --pissa-standalone                      export plain rank-2r LoRA on the original base, no\n"
            "                                            residual file: for loaders that merge PEFT files\n"
            "    --pissa-oversample <n>      8           extra SVD columns beyond the rank.\n"
            "    --pissa-iters <n>           2           power iterations (0-4).\n"
            "    --hra                                   HRA: --rank (even) Householder reflections on\n"
            "                                            each site's input, y = W(Rx). Exports an exact\n"
            "                                            rank-r plain LoRA, so unlike --hira/--loha this\n"
            "                                            engine CAN load the result. Own slot: not with\n"
            "                                            --dora/--hira/--loha/--pissa/--rslora.\n"
            "    --lora-plus-ratio <f>       1           LoRA+: B at f x A's learning rate (paper: ~16).\n"
            "                                            AdamW-rule tensors only, Muon ignores it.\n"
            "\n"
            "  Adapter identity:\n"
            "    --trigger <word>            \"\"          trigger word embedded in the adapter's\n"
            "                                            metadata. Default: custom_tag from the\n"
            "                                            variant's preprocess_meta.json.\n"
            "    --trigger-position <prepend|append>     where the trigger sat in the training\n"
            "                                            captions. Default: that file's tag_position.\n"
            "\n"
            "  Caption dropout (default OFF; with it off the run is byte-identical to before it existed):\n"
            "    --caption-dropout <p>       0           probability that a micro-step swaps the song's\n"
            "                                            full caption for THE TRIGGER WORD ALONE. The\n"
            "                                            prompt (and its CoT, whose `caption:` line IS\n"
            "                                            the caption) is rebuilt by the engine's own\n"
            "                                            prompt code, so a dropped row is exactly the\n"
            "                                            sequence a bare-trigger prompt makes at\n"
            "                                            inference. Requires a trigger — from --trigger\n"
            "                                            or the variant's custom_tag; without one this\n"
            "                                            exits 2 rather than dropping to an empty\n"
            "                                            caption, which is far out of distribution.\n"
            "                                            0.1-0.5 is the useful range; 1.0 would leave\n"
            "                                            the descriptor path untrained, so the adapter\n"
            "                                            could summon the album but never be steered.\n"
            "                                            Drawn from a per-epoch seed-derived stream, so\n"
            "                                            it is reproducible and survives a resume; the\n"
            "                                            per-epoch count is logged.\n"
            "\n"
            "  Prior preservation (default OFF; low-VRAM/checkpointed path only):\n"
            "    --reg-codes <path[,path...]>            one or more OTHER artists' lm_codes.jsonl.\n"
            "                                            A reg step trains on one of those rows against\n"
            "                                            the FROZEN BASE's own cached top-K next-token\n"
            "                                            distribution instead of its ground-truth codes,\n"
            "                                            so the adapter is punished for changing its\n"
            "                                            mind about material that has nothing to do with\n"
            "                                            this artist. Reg rows always use their own full\n"
            "                                            captions — never caption dropout.\n"
            "    --reg-songs <n>             24          rows sampled across those files (seed-derived)\n"
            "    --reg-every <n>             0           0 = off. n = every nth micro-step is a prior\n"
            "                                            step, INSERTED into the epoch rather than\n"
            "                                            replacing a song, so an epoch still means one\n"
            "                                            pass over the album. 3 = bghira's ratio (one\n"
            "                                            prior step per two style steps) and costs 1.5x\n"
            "                                            the micro-steps per epoch. Reg steps count\n"
            "                                            toward the step counter and are EXCLUDED from\n"
            "                                            the reported style loss (see the reg_epoch\n"
            "                                            event's regCe). Must be 2..<usable songs> and\n"
            "                                            needs --grad-accum >= 2; both are refused rather\n"
            "                                            than silently scheduling zero prior steps or\n"
            "                                            reporting a style loss nothing measured.\n"
            "    --reg-topk <k>              64          classes kept per position, 1-256. The capture\n"
            "                                            logs the probability mass the top-K covers, and\n"
            "                                            that number matters on ACE: a 217k-class head\n"
            "                                            gives 18-24%%, so the target row is the captured\n"
            "                                            K at their TRUE probabilities plus the missing\n"
            "                                            mass spread flat over the audio-code range. That\n"
            "                                            keeps the adapter flat rather than pinning it to\n"
            "                                            the base's exact distribution; raising k sharpens\n"
            "                                            the picture a little; --reg-teacher live fixes it.\n"
            "    --reg-teacher <cached|live> cached      which teacher a reg step scores against.\n"
            "                                            cached = the shipped path: the frozen base's\n"
            "                                            top-K captured once before the first optimizer\n"
            "                                            step and cached to disk, the rest of every row a\n"
            "                                            flat floor over the audio-code range. On ACE's\n"
            "                                            217k-class head that floor is 76-82%% of the\n"
            "                                            target, so the term holds the adapter FLAT more\n"
            "                                            than it holds it to the base.\n"
            "                                            live = no cache, no K. Every reg micro-step runs\n"
            "                                            one extra FORWARD-ONLY pass of the same row with\n"
            "                                            the adapter delta switched off, and the softmax\n"
            "                                            of that IS the target: over the audio-code range\n"
            "                                            at code positions, full-width at the CoT text\n"
            "                                            positions --loss-on-cot also supervises (a\n"
            "                                            code-only target there would be noise, and would\n"
            "                                            teach the model to emit codes instead of a\n"
            "                                            plan). 100%% coverage. Costs one extra\n"
            "                                            forward per reg step, and reg steps are 1 in\n"
            "                                            --reg-every. --reg-topk and --reg-prior-dir are\n"
            "                                            IGNORED in live mode: nothing is captured and\n"
            "                                            nothing is written, so a --init-adapter resume\n"
            "                                            needs no cache either (the teacher is the base\n"
            "                                            itself, every time). At init the adapter delta is\n"
            "                                            zero, so the run checks that the live reg CE\n"
            "                                            equals the base's own answer on one row and\n"
            "                                            refuses to start if it does not.\n"
            "    --reg-prior-dir <dir>       <out>/prior where the captured distributions are cached\n"
            "                                            (cached teacher only).\n"
            "                                            Capture happens ONCE, before the first\n"
            "                                            optimizer step, while the adapter delta is\n"
            "                                            exactly zero. A --init-adapter resume cannot\n"
            "                                            regenerate it (the model is no longer the\n"
            "                                            base), so a missing or stale cache is a hard\n"
            "                                            refusal — point this at the original.\n"
            "\n"
            "  Run management:\n"
            "    --milestone-step <f>        0.1         0 = disabled\n"
            "    --milestone-keep <n>        6\n"
            "    --no-milestones\n"
            "    --overwrite                 off         re-extract every song / overwrite <out>\n"
            "    --limit <n>                 0           debug: first n songs only\n"
            "    --self-test                 off         run the correctness gates and exit\n"
            "    --jsonl                     off         machine-readable JSONL on stdout\n"
            "    -h, --help\n"
            "\n"
            "ace-train train-dit  (all paths absolute; long options only; \"--flag value\" form)\n"
            "\n"
            "  Stages (default: train,export):\n"
            "    --stages <csv>              subset of train,export in that order\n"
            "\n"
            "  Input / output:\n"
            "    --tensors <dir>             preprocess variant dir (required)\n"
            "    --out <dir>                 adapter output dir (required)\n"
            "    --models <dir>              root scanned by registry_scan() for name lookups\n"
            "    --dit <name|path>           base DiT GGUF (default: dit_path from\n"
            "                                <tensors>/preprocess_meta.json — must match the\n"
            "                                variant the latents were made against)\n"
            "\n"
            "  Adapter:\n"
            "    --adapter-type <lora|lokr>  lora\n"
            "    --rank <n>                  128             lora only\n"
            "    --alpha <n>                 256             lora only\n"
            "    --lokr-dim <n>              512             lokr only, 4-4096\n"
            "    --lokr-alpha <f>            512             lokr only, 0-8192; 0 = dim. LyCORIS\n"
            "                                                forces alpha = dim (scale 1) wherever\n"
            "                                                both kron factors are monolithic.\n"
            "    --lokr-factor <n>           6               lokr only, -1 or 2-64\n"
            "    --lokr-decompose-both / --no-lokr-decompose-both   default ON (parity knob;\n"
            "                                                inert at dim 512 — w1 is always monolithic)\n"
            "    --target-mlp / --no-target-mlp   default ON  also LoRA mlp gate/up/down\n"
            "\n"
            "  Artist token (textual inversion), V1 — conditioning soft prompt:\n"
            "    --artist-token <name>       \"\"          learn k EXTRA encoder rows, appended to the\n"
            "                                            padded encoder sequence and read by every\n"
            "                                            cross-attention through the same frozen\n"
            "                                            cond_emb a real caption row passes. Touches no\n"
            "                                            weight, so it cannot damage the base.\n"
            "                                            enc_S grows by k; the rows are UNMASKED, unlike\n"
            "                                            ordinary padding.\n"
            "                                            UNVERIFIED UNDER CHECKPOINTING: dit_train_cond\n"
            "                                            is recomputed per segment, so the parameter\n"
            "                                            takes one gradient contribution per segment.\n"
            "                                            The sum is believed correct but has no\n"
            "                                            finite-difference rung yet — it will train to\n"
            "                                            something plausible either way.\n"
            "    --artist-token-k <n>        8           rows, 1-64\n"
            "    --artist-token-only                     freeze the adapter and train only the rows\n"
            "\n"
            "  DoRA (weight-decomposed LoRA):\n"
            "    --dora                                  learn a per-output-row magnitude m on top of\n"
            "                                            the LoRA direction: y = (m / ||W + BA||) (W+BA)x.\n"
            "                                            m starts at ||W||, so step 0 is a no-op. The\n"
            "                                            norm is refreshed once per optimizer window\n"
            "                                            (A/B do not change between), PEFT's detached\n"
            "                                            form. Exported as lora_magnitude_vector, which\n"
            "                                            adapter-merge.h already reads. LoRA only.\n"
            "    --rslora                                alpha/sqrt(r) scaling instead of alpha/r, so the\n"
            "                                            update does not shrink with rank (11x at r128).\n"
            "                                            Written as use_rslora and honoured by the merge\n"
            "                                            and runtime paths. LoRA only.\n"
            "    --lora-plus-ratio <f>       1           LoRA+: B at f x A's learning rate (paper: ~16).\n"
            "                                            Fixes the A=kaiming/B=zero asymmetry; AdamW-rule\n"
            "                                            tensors only, Muon ignores it.\n"
            "    --hra                                   HRA: orthogonal fine-tuning by --rank Householder\n"
            "                                            reflections (even) on each site's input. Exported\n"
            "                                            as an exact rank-r LoRA; loaders need nothing.\n"
            "    --pissa                                 PiSSA init: A/B start on the weight's top-r singular\n"
            "                                            directions (GPU randomized SVD), base keeps the\n"
            "                                            residual. Exports a rank-2r plain LoRA. Plain LoRA\n"
            "                                            only; not resumable.\n"
            "    --hot-pizza                             HOT-PiZZA: PiSSA with the rank-dropout mask on the\n"
            "                                            principal component itself (implies --pissa; same\n"
            "                                            export). MM3's winning recipe 2026-09-06; not yet\n"
            "                                            heard on the AS1.5 LM. Stop on steps, not loss.\n"
            "    --pissa-oversample <n>      8           extra SVD columns beyond the rank.\n"
            "    --pissa-iters <n>           2           power iterations (0-4).\n"
            "    --loha                                  LoHa (LyCORIS): W + (B1A1) (.) (B2A2). Two LoRA\n"
            "                                            pairs, effective rank up to r^2. Exported in\n"
            "                                            the LyCORIS hada_w* layout; merge mode only\n"
            "                                            (no low-rank runtime form). Not with --dora/--hira.\n"
            "    --hira                                  HiRA (ICLR 2025): W + W (.) (BA). Same A/B as\n"
            "                                            LoRA, high effective rank because the base\n"
            "                                            modulates the update. Materialises a full\n"
            "                                            [in,out] delta per site in-graph: needs the\n"
            "                                            checkpointed path and more arena. Merge-only\n"
            "                                            (no runtime low-rank path, no NVFP4/MXFP4\n"
            "                                            split merge). LoRA only, not with --dora.\n"
            "    --layers <n>                0               0 = auto; else train the top n layers\n"
            "\n"
            "  Objective (design 4.5):\n"
            "    --loss-weighting <none|flow_snr>   flow_snr\n"
            "    --snr-gamma <f>             5.0\n"
            "    --t-bias <f>                0.5\n"
            "    --channel-balance / --no-channel-balance    default ON\n"
            "    --timestep-mu <f>           -0.4\n"
            "    --timestep-sigma <f>        1.0\n"
            "    --t-min <f>                 0.0             interval-expert window (rejection resample)\n"
            "    --t-max <f>                 1.0\n"
            "    --cfg-ratio <f>             0.15\n"
            "    --genre-ratio <n>           30              percent, 0-100\n"
            "\n"
            "  Optimizer / schedule:\n"
            "    --lr <f>                    5e-4\n"
            "    --epochs <n>                400         hard cap; target-loss usually stops earlier\n"
            "    --batch <n>                 1           1-16; crops per micro-batch, from that many\n"
            "                                            DIFFERENT songs. Reduced with a warn when the\n"
            "                                            variant has fewer songs, or when\n"
            "                                            n_kv_heads*max(S,enc_S)*B would exceed ggml's\n"
            "                                            CUDA repeat_back cap. Default 1 (off): measured\n"
            "                                            ~2.5x SLOWER at full depth on a 32 GB card, but\n"
            "                                            ~2.4x FASTER on shallow/partial-depth runs.\n"
            "    --grad-accum <n>            4           counts MICRO-BATCHES, so an optimizer step sees\n"
            "                                            batch x grad-accum songs (4 at the defaults).\n"
            "    --ckpt <n>                  1           gradient checkpointing: 0 = off (one monolithic\n"
            "                                            fwd+bwd graph), 1 = auto (the VRAM fit picks the\n"
            "                                            segment count), 2-32 = exactly that many segments.\n"
            "                                            Segments trade one extra no-grad forward (~+30-40%%\n"
            "                                            of forward time) for an activation set divided by\n"
            "                                            the segment count. Clamped to the trained depth.\n"
            "    --warmup-ratio <f>          0.05\n"
            "    --grad-clip <f>             1.0         0 = disabled\n"
            "    --weight-decay <f>          0.01\n"
            "    --seed <n>                  42\n"
            "    --target-loss <f>           0.4         0 = disabled (run to the epoch cap)\n"
            "    --order <shuffle|fixed>     shuffle\n"
            "\n"
            "  Resume:\n"
            "    --init-adapter <dir>        continue training from an exported run (PEFT LoRA or\n"
            "                                LoKr dir). Identity hyperparams (adapter type, rank/\n"
            "                                alpha, lokr dims, target-mlp, layers, base model) are\n"
            "                                ADOPTED from its dit_train_log.json; an explicit\n"
            "                                contradicting flag is refused. Layer-window coverage is\n"
            "                                tolerant: uncovered sites start at zero delta. mirror\n"
            "                                and --bwd may differ (measured ~7e-5 loss drift).\n"
            "\n"
            "  Checkpoint previews (dit-pause.h):\n"
            "    --pause-at <step>           0           at the first window boundary at or past this\n"
            "                                            optimizer step: write <out>/checkpoints/step-N and\n"
            "                                            <out>/pause-state.bin, print a pause event, exit 3\n"
            "    --resume-state <file>                   continue a paused run exactly (weights, moments,\n"
            "                                            RNG, position, and its resolved crop/depth/batch)\n"
            "    --checkpoint-every <n>      0           write <out>/checkpoints/step-N every n steps and\n"
            "                                            keep training (previews rendered alongside)\n"
            "    --params-file <json>                    live {rev, pause_at, checkpoint_every}, re-read\n"
            "    --params-rev <n>            0           between windows; only a rev above this applies\n"
            "\n"
            "  Crop / memory:\n"
            "    --crop <n>                  0           latent frames; 0 = auto-fit\n"
            "    --crop-min <n>              375\n"
            "    --crop-max <n>              800         cap on the auto-fit walk, in EVERY attention\n"
            "                                            mode. Was 1250, and flash used to lift it to\n"
            "                                            the longest track: adapters trained at ~1500\n"
            "                                            lost three clean ear A/Bs to ~550 ones\n"
            "                                            (2026-09-03). Raise it deliberately.\n"
            "    --crop-anchor <song|zero>   song       song = RoPE positions carry the crop's true\n"
            "                                            offset in the track (the MM3 crop-anchor fix,\n"
            "                                            ported 2026-08-29). zero = the legacy lie:\n"
            "                                            every crop presented as the song's opening.\n"
            "                                            Runs across this divide are NOT comparable.\n"
            "    --crop-mode <structured|random> structured  structured spends --crop-start-frac of\n"
            "                                            draws on the opening REGION (every crop\n"
            "                                            that still touches it) and --crop-end-frac\n"
            "                                            flush to the track end (skipped for a\n"
            "                                            song the preprocess cap truncated); the\n"
            "                                            rest are uniform.\n"
            "                                            random = the legacy sampler.\n"
            "    --crop-start-frac <f>       0.2         CEILING, not a quota: scaled down by the\n"
            "                                            crop's coverage of a track (see\n"
            "                                            --crop-endpoint-k), so a short crop relaxes\n"
            "                                            toward uniform instead of spiking frame 0.\n"
            "    --trim-trailing-silence     off         drop frames after <codes>/trim.json's keep_frames\n"
            "                                            (audio-derived, tools/mm3-trim-silence) so EOS\n"
            "                                            follows the last musical frame, not the rip's\n"
            "                                            digital-silence tail. Style corpus only.\n"
            "    --crop-end-frac <f>         0.2         same ceiling scaling as the start share.\n"
            "                                            Splits half flush-jitter (crop flush with\n"
            "                                            the track end, length jittered crop/2..crop\n"
            "                                            so the real decay-to-silence is in every\n"
            "                                            draw without repeating one window), half\n"
            "                                            closing-region (the opening window's\n"
            "                                            mirror). 0 here = endings untrained; the\n"
            "                                            2026-08-31 overnight adapters proved that\n"
            "                                            cuts renders off mid-stream.\n"
            "    --crop-start-window <n>     1           opening window the start share spreads over,\n"
            "                                            in crop lengths.\n"
            "    --crop-endpoint-k <f>       2.0         endpoint share ceiling as a multiple of the\n"
            "                                            crop's natural coverage (crop / median T).\n"
            "    --crop-jitter               off         each draw's length uniform over the aligned\n"
            "                                            lengths in [--crop-min, crop]: a long-cap run\n"
            "                                            still gets optimizer steps that are ONLY a quiet\n"
            "                                            intro or breakdown. Experimental (2026-09-03).\n"
            "    --vram-reserve-mb <n>       2048        desktop/OS headroom left unallocated\n"
            "    --vram-safety <f>           0.05        extra margin on the footprint model\n"
            "                                            (same 0.05 for lokr since 2026-08-30)\n"
            "    --mirror <f32|bf16|         f32         frozen-weight mirror precision.\n"
            "              bf16-f32>\n"
            "                                            f32       = every trainable layer's weight is\n"
            "                                                        promoted to F32. Storage and\n"
            "                                                        arithmetic both f32; ~8 GB more\n"
            "                                                        resident on a 32-layer XL base,\n"
            "                                                        which costs crop under --attn flash.\n"
            "                                            bf16      = those weights stay in the base's\n"
            "                                                        native BF16, roughly halving the\n"
            "                                                        mirror. CUDA only\n"
            "                                                        (HOT-ggml bf16-out-prod).\n"
            "                                                        Note this also rounds ACTIVATIONS\n"
            "                                                        and GRADIENTS to bf16 at every\n"
            "                                                        trainable-layer GEMM.\n"
            "                                            bf16-f32  = bf16 storage, f32 compute. Same\n"
            "                                                        mirror bytes as bf16, but the graph\n"
            "                                                        casts each weight to F32 at its\n"
            "                                                        mul_mat site, so the arithmetic\n"
            "                                                        matches --mirror f32 while the\n"
            "                                                        residency matches --mirror bf16.\n"
            "                                                        Costs one transient F32 layer of\n"
            "                                                        arena (~0.5 GB). CUDA only.\n"
            "    --bwd <outprod|mm>          outprod     MUL_MAT activation-gradient formulation.\n"
            "                                            outprod = upstream ggml out_prod (F32-only on\n"
            "                                                      CUDA; forces an F32 weight, so the\n"
            "                                                      forward runs TF32).\n"
            "                                            mm      = mul_mat(cont(transpose(W)), grad) —\n"
            "                                                      identical maths, dtype-agnostic, so a\n"
            "                                                      BF16 mirror uses BF16 tensor cores.\n"
            "                                                      ~1.7-1.8x per layer per step on an\n"
            "                                                      RTX 5090. Needs the HOT-ggml\n"
            "                                                      mm-backward change.\n"
            "    --attn <exact|flash|        exact       attention formulation.\n"
            "            flash-f32>\n"
            "                                            exact = dit_attn_f32 (mul_mat / soft_max_ext /\n"
            "                                                    mul_mat). The shipped graph, identical\n"
            "                                                    to what ran before this flag existed.\n"
            "                                            flash = fused FLASH_ATTN_TRAIN forward+backward\n"
            "                                                    on BOTH the self- and cross-attention\n"
            "                                                    sites, so no [S_kv,S,Nh,B] softmax is\n"
            "                                                    ever materialised. EXPERIMENTAL:\n"
            "                                                    markedly lower VRAM per token, but\n"
            "                                                    currently SLOWER per step, and its\n"
            "                                                    gradients do NOT match exact bit for\n"
            "                                                    bit — they differ within a measured\n"
            "                                                    drift band, the same class as --bwd mm\n"
            "                                                    and --mirror bf16. Aborts rather than\n"
            "                                                    fall back when the backend cannot run\n"
            "                                                    the ops: a CPU split would be correct,\n"
            "                                                    unusably slow, and look like a pass.\n"
            "                                            flash-f32 = the same fused ops pinned to strict\n"
            "                                                    f32 (GGML_PREC_F32), i.e. the original\n"
            "                                                    scalar kernels instead of the TF32\n"
            "                                                    tensor-core ones `flash` selects.\n"
            "                                                    Slower; it exists to separate 'did\n"
            "                                                    fusion move the training' from 'did\n"
            "                                                    TF32 move it'. Note exact mode is NOT\n"
            "                                                    the tighter of the two on CUDA: its\n"
            "                                                    attention mul_mats have always run on\n"
            "                                                    cuBLAS TF32 tensor cores.\n"
            "\n"
            "  Optimizer:\n"
            "    --optimizer <adamw|muon|prodigy>  adamw  prodigy ESTIMATES ITS OWN step size (--lr is then a\n"
            "                                            schedule multiplier forced to 1.0; --prodigy-d0 <d>\n"
            "                                            seeds the estimate, default 1e-6) — the Training\n"
            "                                            Studio's default since 2026-09-03.\n"
            "                                            muon puts every 2-D parameter whose SHORT side is\n"
            "                                            >= --muon-min-dim on orthogonalized-momentum\n"
            "                                            (Newton-Schulz) updates, and leaves the rest on\n"
            "                                            AdamW — a LoKR w1 is [4,5], where orthogonalizing\n"
            "                                            means nothing. Muon needs only ONE momentum\n"
            "                                            buffer where AdamW needs two (~900 MB at dim512).\n"
            "    --muon-lr-scale <f>         1.0         multiplies the shared LR schedule, for Muon\n"
            "                                            parameters only. Muon's update is normalized by\n"
            "                                            construction, so its LR does NOT mean AdamW's —\n"
            "                                            expect to retune before comparing.\n"
            "    --muon-momentum <f>         0.95\n"
            "    --muon-ns-steps <n>         5           Newton-Schulz iterations\n"
            "    --muon-min-dim <n>          16          short-side floor for Muon eligibility\n"
            "    --no-muon-nesterov                      use the plain momentum buffer instead of g + mu*m\n"
            "\n"
            "  Diagnostics:\n"
            "    --profile-step <n>          0           0 = off. n > 0 times every micro-step into\n"
            "                                            assemble / upload / build / backward / alloc /\n"
            "                                            compute / readback / free and prints the mean\n"
            "                                            every n steps, with graph node, leaf and\n"
            "                                            scheduler split counts. The run-mean lands in\n"
            "                                            dit_train_log.json under runtime.profile_ms.\n"
            "                                            Needs --ckpt 0 (the segmented path is not\n"
            "                                            instrumented). Off, the graph compute path is\n"
            "                                            byte-identical to a build without this flag.\n"
            "    --profile-ops               off         times ONE warmed-up micro-step node by node and\n"
            "                                            prints the top op/shape keys by share. The eval\n"
            "                                            callback serialises the graph, so absolute times\n"
            "                                            are inflated - read the shares, not the ms.\n"
            "\n"
            "  Adapter identity:\n"
            "    --trigger <word>            \"\"          trigger word embedded in the adapter's\n"
            "                                            metadata. Default: custom_tag from the\n"
            "                                            variant's preprocess_meta.json.\n"
            "    --trigger-position <prepend|append>     where the trigger sat in the training\n"
            "                                            captions. Default: that file's tag_position.\n"
            "\n"
            "  Run management:\n"
            "    --milestone-step <f>        0.1         0 = disabled\n"
            "    --milestone-keep <n>        6\n"
            "    --no-milestones\n"
            "    --overwrite                 off\n"
            "    --limit <n>                 0           debug: first n songs only\n"
            "    --self-test                 off         run the correctness gates and exit\n"
            "    --jsonl                     off         machine-readable JSONL on stdout\n"
            "    -h, --help\n",
            ACE_VERSION);
}

// ─── path helpers ───────────────────────────────────────────────────────────

static bool looks_like_path(const std::string & v) {
    return v.find('/') != std::string::npos || v.find('\\') != std::string::npos || pm_path_exists(v);
}

// Resolve a model argument: explicit path, else exact `name` lookup in a registry bucket.
static bool resolve_model(const std::string & arg, const std::vector<ModelEntry> & bucket, bool non_onnx,
                          std::string & out, std::string & name_out) {
    if (arg.empty()) {
        return false;
    }
    if (looks_like_path(arg)) {
        if (!pm_path_exists(arg)) {
            return false;
        }
        // The registry branch below filters ONNX out via registry_find_non_onnx;
        // an explicit path must obey the same rule or a decoder-only ONNX VAE
        // reaches vae_enc_load(), which fatal-exits with no diagnostic.
        if (non_onnx && arg.size() >= 5 && pm_lower(arg.substr(arg.size() - 5)) == ".onnx") {
            return false;
        }
        out      = arg;
        name_out = pm_basename(arg);
        return true;
    }
    const ModelEntry * e = non_onnx ? registry_find_non_onnx(bucket, arg.c_str()) : registry_find(bucket, arg.c_str());
    if (!e) {
        return false;
    }
    out      = e->path;
    name_out = e->name;
    return true;
}

// Delete every file in `dir` whose name ends with `suffix` (non-recursive).
static void purge_suffix(const std::string & dir, const char * suffix) {
    std::vector<std::string> names;
    registry_list_dir(dir.c_str(), &names);
    const size_t slen = strlen(suffix);
    for (size_t i = 0; i < names.size(); i++) {
        if (names[i].size() >= slen && names[i].compare(names[i].size() - slen, slen, suffix) == 0) {
            hs_remove(dir + "/" + names[i]);
        }
    }
}

static void purge_all(const std::string & dir) {
    std::vector<std::string> names;
    registry_list_dir(dir.c_str(), &names);
    for (size_t i = 0; i < names.size(); i++) {
        hs_remove(dir + "/" + names[i]);
    }
}

// ─── --verify (debug round-trip reader, §6.2 assertion 6) ───────────────────

static int cmd_verify(const std::string & file) {
    STFile st;
    if (!st_open(&st, file.c_str())) {
        fprintf(stderr, "[verify] cannot open %s\n", file.c_str());
        return 1;
    }
    bool ok = true;
    fprintf(stderr, "[verify] %s — %zu tensors, data_offset=%zu, size=%zu\n", file.c_str(), st.entries.size(),
            st.data_offset, st.file_size);
    for (size_t i = 0; i < st.entries.size(); i++) {
        const STEntry & e = st.entries[i];
        long long       n = 1;
        for (int d = 0; d < e.n_dims; d++) {
            n *= e.shape[d];
        }
        const size_t esz   = (e.dtype == "F32") ? 4u : 2u;
        const size_t want  = (size_t) n * esz;
        const size_t have  = e.data_end - e.data_start;
        const bool   inrng = st.data_offset + e.data_end <= st.file_size;
        bool         fin   = true;
        double       mn = 0, mx = 0, sum = 0;
        const void * d = st_data(st, e);
        if (d && inrng && want == have) {
            for (long long k = 0; k < n; k++) {
                float v = (e.dtype == "F32") ? ((const float *) d)[k] : pm_bf16_to_f32(((const uint16_t *) d)[k]);
                if (!std::isfinite(v)) {
                    fin = false;
                }
                if (k == 0 || v < mn) {
                    mn = v;
                }
                if (k == 0 || v > mx) {
                    mx = v;
                }
                sum += v;
            }
        }
        const bool entry_ok = d && inrng && want == have && fin;
        ok                  = ok && entry_ok;
        fprintf(stderr, "[verify]   %-32s %-5s [", e.name.c_str(), e.dtype.c_str());
        for (int d2 = 0; d2 < e.n_dims; d2++) {
            fprintf(stderr, "%s%lld", d2 ? "," : "", (long long) e.shape[d2]);
        }
        fprintf(stderr, "] bytes=%zu/%zu finite=%s min=%.6g max=%.6g mean=%.6g %s\n", have, want, fin ? "yes" : "NO",
                mn, mx, n ? sum / (double) n : 0.0, entry_ok ? "OK" : "FAIL");
        if (g_jsonl) {
            std::string shape;
            for (int d2 = 0; d2 < e.n_dims; d2++) {
                char b[32];
                snprintf(b, sizeof(b), "%s%lld", d2 ? "," : "", (long long) e.shape[d2]);
                shape += b;
            }
            jl("{\"type\":\"verify\",\"name\":\"%s\",\"dtype\":\"%s\",\"shape\":[%s],\"bytes\":%zu,\"expected\":%zu,"
               "\"finite\":%s,\"min\":%.9g,\"max\":%.9g,\"mean\":%.9g,\"ok\":%s}",
               json_escape(e.name).c_str(), e.dtype.c_str(), shape.c_str(), have, want, fin ? "true" : "false", mn, mx,
               n ? sum / (double) n : 0.0, entry_ok ? "true" : "false");
        }
    }
    st_close(&st);
    return ok ? 0 : 1;
}

// ─── preprocess ─────────────────────────────────────────────────────────────

static int cmd_preprocess(int argc, char ** argv) {
    PreprocessOpts o;
    std::string    manifest_path, dataset_path, models_dir;
    std::string    dit_arg, vae_arg, text_arg, verify_file;
    std::string    normalize = "peak", dtype = "f32", compat = "hotstep", timbre = "silence";
    int            limit = 0;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--manifest") && i + 1 < argc) manifest_path = argv[++i];
        else if (!strcmp(argv[i], "--dataset") && i + 1 < argc) dataset_path = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) o.out_dir = argv[++i];
        else if (!strcmp(argv[i], "--models") && i + 1 < argc) models_dir = argv[++i];
        else if (!strcmp(argv[i], "--dit") && i + 1 < argc) dit_arg = argv[++i];
        else if (!strcmp(argv[i], "--vae") && i + 1 < argc) vae_arg = argv[++i];
        else if (!strcmp(argv[i], "--text-enc") && i + 1 < argc) text_arg = argv[++i];
        else if (!strcmp(argv[i], "--max-duration") && i + 1 < argc) o.max_duration = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--normalize") && i + 1 < argc) normalize = argv[++i];
        else if (!strcmp(argv[i], "--target-db") && i + 1 < argc) o.target_db = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--dtype") && i + 1 < argc) dtype = argv[++i];
        else if (!strcmp(argv[i], "--compat") && i + 1 < argc) compat = argv[++i];
        else if (!strcmp(argv[i], "--timbre") && i + 1 < argc) timbre = argv[++i];
        else if (!strcmp(argv[i], "--max-caption-tokens") && i + 1 < argc) o.max_caption_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-lyric-tokens") && i + 1 < argc) o.max_lyric_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--vae-chunk") && i + 1 < argc) o.vae_chunk = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--vae-overlap") && i + 1 < argc) o.vae_overlap = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ffmpeg") && i + 1 < argc) o.ffmpeg = argv[++i];
        else if (!strcmp(argv[i], "--limit") && i + 1 < argc) limit = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--verify") && i + 1 < argc) verify_file = argv[++i];
        else if (!strcmp(argv[i], "--overwrite")) o.overwrite = true;
        else if (!strcmp(argv[i], "--jsonl")) g_jsonl = true;
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { print_usage(); return 0; }
        else {
            fprintf(stderr, "ace-train: unknown option '%s'\n", argv[i]);
            print_usage();
            return 2;
        }
    }

    if (!verify_file.empty()) {
        return cmd_verify(verify_file);
    }

    // ── validate arguments ──────────────────────────────────────────────
    if (manifest_path.empty() && dataset_path.empty()) {
        fprintf(stderr, "ace-train preprocess: --manifest or --dataset is required\n");
        return 2;
    }
    if (o.out_dir.empty()) {
        fprintf(stderr, "ace-train preprocess: --out is required\n");
        return 2;
    }
    if (models_dir.empty()) {
        fprintf(stderr, "ace-train preprocess: --models is required\n");
        return 2;
    }
    if (dit_arg.empty() || vae_arg.empty() || text_arg.empty()) {
        fprintf(stderr, "ace-train preprocess: --dit, --vae and --text-enc are all required\n");
        return 2;
    }
    if (normalize != "none" && normalize != "peak") {
        fprintf(stderr, "ace-train preprocess: --normalize must be none|peak\n");
        return 2;
    }
    if (dtype != "f32" && dtype != "bf16") {
        fprintf(stderr, "ace-train preprocess: --dtype must be f32|bf16\n");
        return 2;
    }
    if (compat != "hotstep" && compat != "sidestep") {
        fprintf(stderr, "ace-train preprocess: --compat must be hotstep|sidestep\n");
        return 2;
    }
    if (timbre != "silence" && timbre != "zeros") {
        fprintf(stderr, "ace-train preprocess: --timbre must be silence|zeros\n");
        return 2;
    }
    if (o.max_duration < 0 || o.vae_chunk < 64 || o.vae_overlap < 0 || o.vae_overlap >= o.vae_chunk ||
        o.max_caption_tokens < 16 || o.max_lyric_tokens < 16) {
        fprintf(stderr, "ace-train preprocess: numeric option out of range\n");
        return 2;
    }

    o.normalize_peak  = (normalize == "peak");
    o.dtype           = (dtype == "bf16") ? STW_BF16 : STW_F32;
    o.sidestep_compat = (compat == "sidestep");
    o.timbre_zeros    = (timbre == "zeros");

    // ── resolve models ──────────────────────────────────────────────────
    ModelRegistry reg;
    registry_scan(&reg, models_dir.c_str());

    std::string dit_name, vae_name, text_name;
    if (!resolve_model(dit_arg, reg.dit, false, o.dit_path, dit_name)) {
        fprintf(stderr, "ace-train preprocess: cannot resolve --dit '%s' in %s\n", dit_arg.c_str(), models_dir.c_str());
        return 2;
    }
    if (!resolve_model(vae_arg, reg.vae, true, o.vae_path, vae_name)) {
        fprintf(stderr, "ace-train preprocess: cannot resolve --vae '%s' in %s (ONNX VAEs cannot encode)\n",
                vae_arg.c_str(), models_dir.c_str());
        return 2;
    }
    if (!resolve_model(text_arg, reg.text_enc, false, o.text_enc_path, text_name)) {
        fprintf(stderr, "ace-train preprocess: cannot resolve --text-enc '%s' in %s\n", text_arg.c_str(),
                models_dir.c_str());
        return 2;
    }
    o.model_variant = dit_name;

    // ── output dir ──────────────────────────────────────────────────────
    if (!pm_mkdir_p(o.out_dir)) {
        fprintf(stderr, "ace-train preprocess: cannot create output directory %s\n", o.out_dir.c_str());
        return 1;
    }
    pm_mkdir_p(o.out_dir + "/.tmp");
    purge_suffix(o.out_dir, ".__writing__");
    purge_suffix(o.out_dir, ".__old__");  // aside copies from an interrupted replace
    purge_all(o.out_dir + "/.tmp");

    // ── load the manifest ───────────────────────────────────────────────
    PManifest   mf;
    std::string err;
    bool        loaded = false;
    if (!manifest_path.empty()) {
        loaded = pm_load_manifest(manifest_path.c_str(), mf, err);  // --manifest wins if both given
    } else {
        loaded = pm_load_dataset_json(dataset_path.c_str(), mf, err);
    }
    if (!loaded) {
        fprintf(stderr, "ace-train preprocess: %s\n", err.c_str());
        return 1;
    }

    int total = (int) mf.samples.size();
    if (limit > 0 && limit < total) {
        total = limit;
    }

    ggml_time_init();
    const int64_t t_run0 = ggml_time_ms();

    jl("{\"type\":\"start\",\"total\":%d,\"out\":\"%s\",\"variant\":\"%s\",\"compat\":\"%s\",\"dtype\":\"%s\","
       "\"timbre\":\"%s\",\"maxDuration\":%d,\"normalize\":\"%s\"}",
       total, json_escape(o.out_dir).c_str(), json_escape(dit_name).c_str(), compat.c_str(), dtype.c_str(),
       timbre.c_str(), o.max_duration, normalize.c_str());
    fprintf(stderr, "[ace-train] preprocess: %d songs -> %s\n", total, o.out_dir.c_str());

    // ── load models (each stage timed) ──────────────────────────────────
    PreprocessCtx ctx;
    if (!pctx_load(ctx, o, err, jl_stage)) {
        fprintf(stderr, "ace-train preprocess: %s\n", err.c_str());
        jl("{\"type\":\"log\",\"level\":\"error\",\"message\":\"%s\"}", json_escape(err).c_str());
        pctx_free(ctx);
        return 1;
    }

    // ── driver loop ─────────────────────────────────────────────────────
    PreprocessMeta meta;
    meta.producer          = std::string("ace-train ") + ACE_VERSION;
    meta.created_at        = pm_iso8601_utc_now();
    meta.manifest          = manifest_path;
    meta.dataset_json      = manifest_path.empty() ? dataset_path : mf.dataset_json_path;
    meta.audio_dir         = mf.source_dir;
    meta.model_variant     = dit_name;
    meta.dit_path          = o.dit_path;
    meta.vae_path          = o.vae_path;
    meta.text_encoder_path = o.text_enc_path;
    meta.compat            = compat;
    meta.dtype             = (o.dtype == STW_F32) ? "F32" : "BF16";
    meta.timbre            = timbre;
    meta.normalize         = normalize;
    meta.target_db         = o.target_db;
    meta.max_duration      = o.max_duration;
    meta.max_caption_tokens = o.max_caption_tokens;
    meta.max_lyric_tokens   = o.max_lyric_tokens;
    meta.vae_chunk          = o.vae_chunk;
    meta.vae_overlap        = o.vae_overlap;
    meta.custom_tag         = mf.custom_tag;
    meta.tag_position       = mf.tag_position;
    meta.genre_ratio        = mf.genre_ratio;
    meta.total              = total;

    double    ch_sum[64] = { 0 }, ch_sqsum[64] = { 0 };
    long long n_frames  = 0;
    int       n_samples = 0;
    int       processed = 0, skipped = 0, failed = 0;

    for (int i = 0; i < total; i++) {
        const PSample & s     = mf.samples[(size_t) i];
        const std::string out = o.out_dir + "/" + s.out_stem + ".safetensors";

        PSampleMeta sm;
        sm.id           = s.id;
        sm.rel_path     = s.rel_path;
        sm.audio_path   = s.audio_path;
        sm.src_bytes    = s.src_bytes;
        sm.src_mtime_ms = s.src_mtime_ms;

        // Resume (P20): skip when the final file already exists — but ONLY when
        // it was produced with the settings this run is using. Skipping on
        // filename existence alone makes preprocess_meta.json (which the server
        // reports to the UI as provenance) claim the CURRENT compat / dtype /
        // timbre / max_duration for files whose own __metadata__ says otherwise;
        // a trainer that trusts the meta then trains on the wrong prompts.
        // A settings change re-encodes; an unchanged re-run is still instant.
        std::string resume_diff;
        if (!o.overwrite && pm_file_exists(out)) {
            PCacheSettings cs;
            if (pm_read_cached_settings(out.c_str(), cs)) {
                auto cmp_s = [&](const char * k, const std::string & had, const std::string & want) {
                    if (!had.empty() && had != want) {
                        if (!resume_diff.empty()) resume_diff += ", ";
                        resume_diff += std::string(k) + " " + had + "\xE2\x86\x92" + want;
                    }
                };
                auto cmp_i = [&](const char * k, int had, int want) {
                    if (had >= 0 && had != want) {
                        char b[96];
                        snprintf(b, sizeof(b), "%s %d\xE2\x86\x92%d", k, had, want);
                        if (!resume_diff.empty()) resume_diff += ", ";
                        resume_diff += b;
                    }
                };
                cmp_s("compat", cs.compat, compat);
                cmp_s("dtype", cs.dtype, (o.dtype == STW_F32) ? "F32" : "BF16");
                cmp_s("timbre", cs.timbre, timbre);
                cmp_s("normalize", cs.normalize, normalize);
                cmp_s("model_variant", cs.model_variant, dit_name);
                cmp_i("max_duration", cs.max_duration, o.max_duration);
                cmp_i("max_caption_tokens", cs.max_caption_tokens, o.max_caption_tokens);
                cmp_i("max_lyric_tokens", cs.max_lyric_tokens, o.max_lyric_tokens);
                cmp_i("vae_chunk", cs.vae_chunk, o.vae_chunk);
                cmp_i("vae_overlap", cs.vae_overlap, o.vae_overlap);

                // Trigger pair — resolved exactly the way pp_caption_text does,
                // because it decides the CAPTION that got text-encoded into
                // this file. NOT cmp_s: that skips an empty `had`, and the
                // costliest change here (a cache written before the dataset had
                // a tag, or with the key absent) has precisely that shape. An
                // empty position means "prepend", and position is meaningless
                // without a tag, so both sides normalise before comparing.
                const std::string want_tag = s.custom_tag.empty() ? mf.custom_tag : s.custom_tag;
                const std::string want_pos_raw = s.tag_position.empty() ? mf.tag_position : s.tag_position;
                auto norm_pos = [](const std::string & tag, const std::string & pos) {
                    return tag.empty() ? std::string() : (pos.empty() ? std::string("prepend") : pos);
                };
                const std::string had_pos  = norm_pos(cs.custom_tag, cs.tag_position);
                const std::string want_pos = norm_pos(want_tag, want_pos_raw);
                if (cs.custom_tag != want_tag) {
                    if (!resume_diff.empty()) resume_diff += ", ";
                    resume_diff += "custom_tag " + (cs.custom_tag.empty() ? std::string("(none)") : cs.custom_tag)
                                 + "\xE2\x86\x92" + (want_tag.empty() ? std::string("(none)") : want_tag);
                }
                if (had_pos != want_pos) {
                    if (!resume_diff.empty()) resume_diff += ", ";
                    resume_diff += "tag_position " + (had_pos.empty() ? std::string("(none)") : had_pos)
                                 + "\xE2\x86\x92" + (want_pos.empty() ? std::string("(none)") : want_pos);
                }
            }
            if (!resume_diff.empty()) {
                char wb[640];
                snprintf(wb, sizeof(wb), "%s: cache was built with different settings (%s) - re-encoding",
                         s.rel_path.c_str(), resume_diff.c_str());
                fprintf(stderr, "[ace-train] %s\n", wb);
                jl("{\"type\":\"log\",\"level\":\"warn\",\"message\":\"%s\"}", json_escape(wb).c_str());
            }
        }

        if (!o.overwrite && resume_diff.empty() && pm_file_exists(out)) {
            std::vector<float> cached;
            int                T = 0;
            if (pm_read_cached_latents(out.c_str(), cached, &T, &sm) && T > 0) {
                for (int t = 0; t < T; t++) {
                    const float * row = cached.data() + (size_t) t * 64;
                    for (int ch = 0; ch < 64; ch++) {
                        ch_sum[ch] += row[ch];
                        ch_sqsum[ch] += (double) row[ch] * (double) row[ch];
                    }
                }
                n_frames += T;
                n_samples++;
            }
            long long bytes = 0;
            pm_stat_file(out, &bytes, NULL);
            sm.file    = pm_basename(out);
            sm.bytes   = bytes;
            sm.ok      = true;
            sm.skipped = true;
            meta.samples.push_back(sm);
            skipped++;
            jl("{\"type\":\"song_skip\",\"index\":%d,\"id\":\"%s\",\"file\":\"%s\",\"reason\":\"exists\"}", i,
               json_escape(s.id).c_str(), json_escape(s.rel_path).c_str());
            jl("{\"type\":\"progress\",\"completed\":%d,\"total\":%d,\"processed\":%d,\"skipped\":%d,\"failed\":%d}",
               processed + skipped + failed, total, processed, skipped, failed);
            continue;
        }

        // A song that cannot be attempted is a SKIP, not a failure (§2.2). Left
        // as song_fail these count toward `failed`, and an all-FLAC dataset run
        // without --ffmpeg exits 1 — which the server surfaces as a hard job
        // failure with no hint that the cause is per-song and per-format.
        if (const char * skip_reason = pp_skip_reason(o, s)) {
            sm.file    = "";
            sm.ok      = false;
            sm.skipped = true;
            sm.error   = (strcmp(skip_reason, "missing-file") == 0)
                             ? ("audio file not found: " + s.audio_path)
                             : ("unsupported audio format " + pm_ext_of(s.audio_path) + "; ffmpeg not configured");
            meta.samples.push_back(sm);
            skipped++;
            fprintf(stderr, "[ace-train] SKIP %s: %s\n", s.rel_path.c_str(), sm.error.c_str());
            jl("{\"type\":\"song_skip\",\"index\":%d,\"id\":\"%s\",\"file\":\"%s\",\"reason\":\"%s\"}", i,
               json_escape(s.id).c_str(), json_escape(s.rel_path).c_str(), skip_reason);
            jl("{\"type\":\"log\",\"level\":\"warn\",\"message\":\"%s\"}", json_escape(sm.error).c_str());
            jl("{\"type\":\"progress\",\"completed\":%d,\"total\":%d,\"processed\":%d,\"skipped\":%d,\"failed\":%d}",
               processed + skipped + failed, total, processed, skipped, failed);
            continue;
        }

        jl("{\"type\":\"song_start\",\"index\":%d,\"id\":\"%s\",\"file\":\"%s\"}", i, json_escape(s.id).c_str(),
           json_escape(s.rel_path).c_str());
        fprintf(stderr, "[ace-train] [%d/%d] %s\n", i + 1, total, s.rel_path.c_str());

        const int64_t t0 = ggml_time_ms();
        SongResult    r  = preprocess_song(ctx, o, mf, s, out, jl_warn);
        const int64_t ms = ggml_time_ms() - t0;

        if (r.ok) {
            for (int t = 0; t < r.t_latent; t++) {
                const float * row = r.latents.data() + (size_t) t * 64;
                for (int ch = 0; ch < 64; ch++) {
                    ch_sum[ch] += row[ch];
                    ch_sqsum[ch] += (double) row[ch] * (double) row[ch];
                }
            }
            n_frames += r.t_latent;
            n_samples++;
            processed++;

            sm.file          = pm_basename(out);
            sm.bytes         = r.bytes;
            sm.t_latent      = r.t_latent;
            sm.s_total       = r.s_total;
            sm.s_text        = r.s_text;
            sm.s_lyric       = r.s_lyric;
            sm.s_total_genre = r.s_total_genre;
            sm.has_genre     = r.has_genre;
            sm.ok            = true;
            meta.samples.push_back(sm);

            jl("{\"type\":\"song_done\",\"index\":%d,\"id\":\"%s\",\"file\":\"%s\",\"out\":\"%s\",\"tLatent\":%d,"
               "\"sTotal\":%d,\"sText\":%d,\"sLyric\":%d,\"sTotalGenre\":%d,\"hasGenre\":%s,\"bytes\":%lld,"
               "\"ms\":%lld}",
               i, json_escape(s.id).c_str(), json_escape(s.rel_path).c_str(), json_escape(sm.file).c_str(), r.t_latent,
               r.s_total, r.s_text, r.s_lyric, r.s_total_genre, r.has_genre ? "true" : "false", (long long) r.bytes,
               (long long) ms);
        } else {
            failed++;
            sm.ok    = false;
            sm.error = r.error;
            meta.samples.push_back(sm);
            fprintf(stderr, "[ace-train] FAILED %s: %s\n", s.rel_path.c_str(), r.error.c_str());
            jl("{\"type\":\"song_fail\",\"index\":%d,\"id\":\"%s\",\"file\":\"%s\",\"error\":\"%s\"}", i,
               json_escape(s.id).c_str(), json_escape(s.rel_path).c_str(), json_escape(r.error).c_str());
        }

        jl("{\"type\":\"progress\",\"completed\":%d,\"total\":%d,\"processed\":%d,\"skipped\":%d,\"failed\":%d}",
           processed + skipped + failed, total, processed, skipped, failed);
    }

    // Free the GPU as early as possible — before the stats/meta writes.
    pctx_free(ctx);

    meta.processed = processed;
    meta.skipped   = skipped;
    meta.failed    = failed;

    if (n_frames > 0) {
        const std::string stats_path = o.out_dir + "/channel_stats.json";
        if (pm_write_channel_stats(stats_path.c_str(), ch_sum, ch_sqsum, n_frames, n_samples)) {
            jl("{\"type\":\"stats\",\"nSamples\":%d,\"nFrames\":%lld}", n_samples, (long long) n_frames);
        } else {
            fprintf(stderr, "[ace-train] WARNING: failed to write %s\n", stats_path.c_str());
        }
    }

    const std::string meta_path = o.out_dir + "/preprocess_meta.json";
    if (!pm_write_meta_json(meta_path.c_str(), meta)) {
        fprintf(stderr, "[ace-train] FATAL: failed to write %s\n", meta_path.c_str());
        return 1;
    }

    const long long run_ms = (long long) (ggml_time_ms() - t_run0);
    jl("{\"type\":\"done\",\"processed\":%d,\"skipped\":%d,\"failed\":%d,\"out\":\"%s\",\"ms\":%lld}", processed,
       skipped, failed, json_escape(o.out_dir).c_str(), run_ms);
    fprintf(stderr, "[ace-train] done: %d processed, %d skipped, %d failed (%.1f s)\n", processed, skipped, failed,
            (double) run_ms / 1000.0);

    if (!g_jsonl) {
        printf("preprocess: %d processed, %d skipped, %d failed -> %s\n", processed, skipped, failed, o.out_dir.c_str());
        fflush(stdout);
    }

    const int attempted = processed + failed;
    return (processed == 0 && attempted > 0) ? 1 : 0;
}

// ─── --bwd: MUL_MAT activation-gradient formulation ─────────────────────────
//
// HOT-ggml's mm-backward change teaches ggml_compute_backward a second way to
// emit the gradient wrt src1 of a MUL_MAT:
//     mm      : mul_mat(cont(transpose(src0)), grad)
//     outprod : out_prod(src0, transpose(grad))          <- upstream ggml
// The two are shape- and maths-identical, but out_prod is F32-only on CUDA
// (cublasSgemm), which forces the frozen weight to F32 and drags the FORWARD
// mul_mat onto TF32 as well. The mul_mat arm is dtype-agnostic, so a BF16 weight
// rides real BF16 tensor cores in both directions. Measured on an RTX 5090:
// ~1.7-1.8x per layer per step (engine/src/train/spike-gemmbench.h).
//
// The patch reads GGML_BACKWARD_MM ONCE, at the first backward graph build, so
// this MUST run before any model load or graph construction — hence it lives in
// the argv handlers rather than inside the trainers, and covers --self-test too.
//
// `outprod` deliberately does NOT clear the variable. The self-test battery is
// A/B'd by exporting GGML_BACKWARD_MM in the environment, and clearing it here
// would make the default `--bwd outprod` silently defeat that. The exception is
// a Metal GPU where mm is not verified for the trainer: bwd_apply turns it off.
static bool bwd_valid(const std::string & v) {
    return v == "outprod" || v == "mm";
}

// True when this Metal GPU runs a training graph's F32 mul_mat in float tiles. ggml-metal does
// that on GPUs without the tensor API, which it turns on from M5. ggml has no public query for
// it, so this lists the chips we know; a new or unknown one gets outprod. The two switches put
// the half-tile paths back.
static bool metal_mm_f32_is_float(ggml_backend_dev_t gpu) {
    if (getenv("GGML_METAL_TENSOR_ENABLE") || getenv("GGML_METAL_MM_F32_HALF")) {
        return false;
    }
    const char * d = ggml_backend_dev_description(gpu);  // "Apple M2 Max"
    return !strncmp(d, "Apple M", 7) && d[7] >= '1' && d[7] <= '4' && (d[8] == ' ' || d[8] == '\0');
}

// On Metal, mm needs those float tiles. Half tiles do not hurt the forward, but they lose the
// small backward gradients: train-dit --bwd mm on an M2 Max was -43% to +6% off CUDA in gradient
// norm, while outprod (true F32 on Metal) stayed within 0.3% (GH #396). So M5 and later, whose
// tensor-API mul_mat narrows the weight to half and which we have not measured, stay on outprod.
// So does every trainer that has not been checked against CUDA with mm on Metal (metal_mm false):
// train-lm, whose self-test cannot run its low-VRAM ladder under mm. Both trainers hold F32
// weights off CUDA, so outprod runs there. v is rewritten so the run logs the formulation it
// really used. Same device pick as the trainers' ggml_backend_init_best: the first GPU.
static void bwd_apply(std::string & v, bool metal_mm) {
    const char * env    = getenv("GGML_BACKWARD_MM");  // ggml.c reads it the same way
    const bool   env_mm = env && env[0] && strcmp(env, "0") != 0;
    if (v != "mm" && !env_mm) {
        return;
    }
    ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (gpu && !strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(gpu)), "MTL") &&
        !(metal_mm && metal_mm_f32_is_float(gpu))) {
        // An inherited GGML_BACKWARD_MM=1 would latch mm whatever --bwd says; "0" is off.
#ifdef _WIN32
        _putenv("GGML_BACKWARD_MM=0");
#else
        setenv("GGML_BACKWARD_MM", "0", 1);
#endif
        fprintf(stderr, "[ace-train] %s: using outprod on %s (%s), mm gradients are not verified there for "
                        "this trainer\n", v == "mm" ? "--bwd mm" : "GGML_BACKWARD_MM", ggml_backend_dev_name(gpu),
                ggml_backend_dev_description(gpu));
        v = "outprod";
        return;
    }
    if (v != "mm") {
        return;
    }
#ifdef _WIN32
    _putenv("GGML_BACKWARD_MM=1");
#else
    setenv("GGML_BACKWARD_MM", "1", 1);
#endif
    fprintf(stderr, "[ace-train] --bwd mm: GGML_BACKWARD_MM=1 (mul_mat activation backward)\n");
}

// ─── train-lm ───────────────────────────────────────────────────────────────
//
// docs/plans/2026-07-27-lm-trainer-implementation.md §2.1, §3.1

// ─── mm3-encode ─────────────────────────────────────────────────────────────
//
// Bring-up + parity driver for the MM3 DAV encoder (training path step 2).
// Reads raw f32 planar audio (as dumped by mm3-weights/encode_ref.py) and
// writes raw f32 latents [128][L], so the two can be compared directly.
//
//   ace-train mm3-encode --enc <mm3-enc-*.gguf> --audio <in.f32> --out <out.f32>
//                        [--channels 2] [--ref <latents.f32>]
//
// With --ref it does the comparison itself and exits non-zero if the parity
// floor is missed, so it can be used as a gate and not just a dumper.
static int cmd_mm3_encode(int argc, char ** argv) {
    std::string enc_path, audio_path, out_path, ref_path;
    int         channels = 2;
    bool        tf32     = false;

    for (int i = 1; i < argc; i++) {
        auto next = [&](const char * what) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "ace-train: %s needs a value\n", what); exit(2); }
            return argv[++i];
        };
        if      (!strcmp(argv[i], "--enc"))      enc_path   = next("--enc");
        else if (!strcmp(argv[i], "--audio"))    audio_path = next("--audio");
        else if (!strcmp(argv[i], "--out"))      out_path   = next("--out");
        else if (!strcmp(argv[i], "--ref"))      ref_path   = next("--ref");
        else if (!strcmp(argv[i], "--channels")) channels   = atoi(next("--channels"));
        else if (!strcmp(argv[i], "--tf32"))     tf32       = !strcmp(next("--tf32"), "on");
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { print_usage(); return 0; }
        else { fprintf(stderr, "ace-train: unknown option %s\n", argv[i]); return 2; }
    }

    // TF32 is OFF by default here, which is the opposite of the engine's usual
    // preference, and the reason is measured rather than assumed:
    //
    //   TF32 on : corr 0.999988843  rel-RMSE 4.725e-03  max-abs-diff 1.70e-01
    //   TF32 off: corr 1.000000000  rel-RMSE 7.493e-07  max-abs-diff 4.49e-05
    //
    // cuBLAS uses TF32 tensor cores for F32 GEMMs on Ampere+, and TF32 carries
    // 10 explicit mantissa bits (~1e-3 relative), which compounds over ~30
    // convolutions into ~5e-3 on the latents. These latents are the flow DiT's
    // TRAINING TARGETS: they are computed once and then re-read for hundreds of
    // epochs, so a systematic 0.5% error would be baked into every gradient for
    // the life of the dataset. Preprocessing is not the place to trade accuracy
    // for speed — and the speed it buys is a few seconds per dataset.
    //
    // Must be set BEFORE the CUDA backend initialises (mm3_enc_load ->
    // backend_init), since cuBLAS reads it at context creation. Same lever
    // dit-selftest.h uses for its finite-difference child process.
    if (!tf32) {
#ifdef _WIN32
        _putenv_s("NVIDIA_TF32_OVERRIDE", "0");
#else
        setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
#endif
    }
    if (enc_path.empty() || audio_path.empty()) {
        fprintf(stderr, "ace-train mm3-encode: --enc and --audio are required\n");
        return 2;
    }
    if (channels != 1 && channels != 2) {
        fprintf(stderr, "ace-train mm3-encode: --channels must be 1 or 2\n");
        return 2;
    }

    // Planar f32: channel 0 in full, then channel 1.
    FILE * f = fopen(audio_path.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", audio_path.c_str()); return 1; }
    fseek(f, 0, SEEK_END);
    const long   bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    const int64_t total = (int64_t) (bytes / (long) sizeof(float));
    const int64_t n     = total / channels;
    std::vector<float> raw((size_t) total);
    if (fread(raw.data(), sizeof(float), (size_t) total, f) != (size_t) total) {
        fclose(f); fprintf(stderr, "short read on %s\n", audio_path.c_str()); return 1;
    }
    fclose(f);
    fprintf(stderr, "[mm3-encode] %s: %lld samples x %d ch\n", audio_path.c_str(), (long long) n, channels);

    // Mono is duplicated, matching the reference's _prepare_waveform.
    const float * chans[2] = { raw.data(), channels == 2 ? raw.data() + n : raw.data() };

    MM3Enc      enc = {};
    std::string err;
    if (!mm3_enc_load(&enc, enc_path.c_str(), &err)) {
        fprintf(stderr, "[mm3-encode] load failed: %s\n", err.c_str());
        return 1;
    }

    std::vector<float> lat;
    int64_t            L = 0;
    const int64_t      t0 = ggml_time_ms();
    if (!mm3_enc_encode(&enc, chans, n, &lat, &L, &err)) {
        fprintf(stderr, "[mm3-encode] encode failed: %s\n", err.c_str());
        mm3_enc_free(&enc);
        return 1;
    }
    const int64_t ms = ggml_time_ms() - t0;
    fprintf(stderr, "[mm3-encode] -> [%u, %lld] in %lld ms\n", enc.cfg.latent_channels, (long long) L,
            (long long) ms);

    int rc = 0;

    if (!out_path.empty()) {
        FILE * o = fopen(out_path.c_str(), "wb");
        if (!o) { fprintf(stderr, "cannot write %s\n", out_path.c_str()); rc = 1; }
        else {
            fwrite(lat.data(), sizeof(float), lat.size(), o);
            fclose(o);
            fprintf(stderr, "[mm3-encode] wrote %s (%zu floats)\n", out_path.c_str(), lat.size());
        }
    }

    if (!ref_path.empty()) {
        FILE * r = fopen(ref_path.c_str(), "rb");
        if (!r) { fprintf(stderr, "cannot open ref %s\n", ref_path.c_str()); mm3_enc_free(&enc); return 1; }
        fseek(r, 0, SEEK_END);
        const size_t rn = (size_t) (ftell(r) / (long) sizeof(float));
        fseek(r, 0, SEEK_SET);
        std::vector<float> ref(rn);
        if (fread(ref.data(), sizeof(float), rn, r) != rn) {
            fclose(r); fprintf(stderr, "short read on ref\n"); mm3_enc_free(&enc); return 1;
        }
        fclose(r);
        if (rn != lat.size()) {
            fprintf(stderr, "[mm3-encode] PARITY FAIL: ref has %zu floats, ours %zu\n", rn, lat.size());
            mm3_enc_free(&enc);
            return 1;
        }
        // Correlation + relative RMSE, the standing MM3 per-module bar.
        double sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0, sd = 0, sr = 0, amax = 0;
        for (size_t i = 0; i < rn; i++) {
            const double a = ref[i], b = lat[i], d = b - a;
            sa += a; sb += b; saa += a * a; sbb += b * b; sab += a * b;
            sd += d * d; sr += a * a;
            amax = std::max(amax, std::abs(d));
        }
        const double nn   = (double) rn;
        const double cov  = sab / nn - (sa / nn) * (sb / nn);
        const double va   = saa / nn - (sa / nn) * (sa / nn);
        const double vb   = sbb / nn - (sb / nn) * (sb / nn);
        const double corr = cov / std::sqrt(va * vb);
        const double rel  = std::sqrt(sd / sr);
        fprintf(stderr, "[mm3-encode] PARITY corr=%.9f rel-RMSE=%.3e max-abs-diff=%.4e\n", corr, rel, amax);
        // The bar for an fp32-vs-fp32 module port: this is not a bf16 dump
        // comparison, both sides are f32, so it should be tight.
        if (!(corr >= 0.9999 && rel <= 1e-3)) {
            fprintf(stderr, "[mm3-encode] PARITY FAIL (want corr >= 0.9999 and rel-RMSE <= 1e-3)\n");
            rc = 1;
        } else {
            fprintf(stderr, "[mm3-encode] PARITY OK\n");
        }
    }

    mm3_enc_free(&enc);
    return rc;
}

// ─── detok-table ────────────────────────────────────────────────────────────
//
// Dump the FSQ detokenizer's output for EVERY code (0..63999) once, so a
// render-free probe can represent a planner-LM code by what the model itself
// says it means (tools/lm-attr-probe). The detokenizer is per-token — one code
// in, 5 latent frames of 64 channels out, no cross-token context — so this table
// is the exact function, not an approximation.
//
//   ace-train detok-table --dit <dit-*.gguf> --out <table.f32>
//
// Output: raw little-endian f32, [64000][5][64] (82 MB). No header; the reader
// knows the shape from FSQ_LEVELS.
static int cmd_detok_table(int argc, char ** argv) {
    std::string dit_path, out_path;
    for (int i = 1; i < argc; i++) {
        if      (!strcmp(argv[i], "--dit") && i + 1 < argc) dit_path = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { print_usage(); return 0; }
        else { fprintf(stderr, "ace-train: unknown option %s\n", argv[i]); return 2; }
    }
    if (dit_path.empty() || out_path.empty()) {
        fprintf(stderr, "ace-train detok-table: --dit and --out are required\n");
        return 2;
    }
    int n_codes = 1;
    for (int d = 0; d < FSQ_NDIMS; d++) {
        n_codes *= FSQ_LEVELS[d];
    }
    DetokGGML detok = {};
    if (!detok_ggml_load(&detok, dit_path.c_str())) {
        fprintf(stderr, "[detok-table] cannot load the detokenizer from %s\n", dit_path.c_str());
        return 1;
    }
    std::vector<int>   codes((size_t) n_codes);
    for (int i = 0; i < n_codes; i++) {
        codes[(size_t) i] = i;
    }
    std::vector<float> out((size_t) n_codes * 5 * 64);
    const int64_t      t0 = ggml_time_ms();
    // Chunked so one graph loop never holds the whole table's output tensor.
    const int chunk = 4096;
    for (int c0 = 0; c0 < n_codes; c0 += chunk) {
        const int n = std::min(chunk, n_codes - c0);
        if (detok_ggml_decode(&detok, codes.data() + c0, n, out.data() + (size_t) c0 * 5 * 64) < 0) {
            fprintf(stderr, "[detok-table] decode failed at code %d\n", c0);
            detok_ggml_free(&detok);
            return 1;
        }
    }
    fprintf(stderr, "[detok-table] %d codes -> [%d][5][64] in %lld ms\n", n_codes, n_codes,
            (long long) (ggml_time_ms() - t0));
    FILE * f = fopen(out_path.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "[detok-table] cannot write %s\n", out_path.c_str());
        detok_ggml_free(&detok);
        return 1;
    }
    fwrite(out.data(), sizeof(float), out.size(), f);
    fclose(f);
    fprintf(stderr, "[detok-table] wrote %s (%zu floats)\n", out_path.c_str(), out.size());
    detok_ggml_free(&detok);
    return 0;
}

// ─── mm3-lm-train ───────────────────────────────────────────────────────────
//
// S2 rung 3: the MiniMax-Music3 LM LoRA trainer. Implementation and the design
// notes live in train/mm3-lm-train-run.h; this is argument parsing.
//
//   ace-train mm3-lm-train --lm <mm3-lm-*.gguf> --depth <mm3-depth-*.gguf>
//       --manifest <mm3_preprocess.json> --captions <dataset dir>
//       --codes <dir from mm3-codes> --out <dir>
//       [--rank 64] [--alpha 64] [--lr 5e-5] [--lr-end-frac 0.008]
//       [--steps 1000] [--save-every 100] [--warmup 50]
//       [--max-frames 4096] [--crop-mode beginning|random] [--grad-accum 1]
//       [--optimizer adamw|muon] [--muon-*] [--trigger word] [--trigger-prepend]
//       [--caption-dropout 0.2] [--rank-dropout 0.1] [--caption-file <txt>]
//       [--seed 42]
//       [--crop-anchor song|zero] [--prefix-frames N] [--prefix-chunk N]
//       [--prefix-selftest] [--attn exact|flash|flash-f32]
//       [--target-loss <f>] [--target-loss-epochs 5] [--target-loss-metric train|eval]
//       [--resume <state>] [--pause-file <path>] [--no-final-state]
//       [--no-pause]
//       [--reg-manifest <json> --reg-captions <dir> --reg-codes <dir>
//        --reg-every 3 [--reg-topk 64] [--reg-prior <dir>]]
//
// --crop-anchor song (the default) presents a crop at its TRUE position in the
// track. `zero` is the legacy convention, where every crop claimed to be the
// song's opening — a train/inference mismatch, since generation always starts
// at frame 0. Kept only so a pre-2026-08-23 run can be reproduced.
//
// --prefix-frames N places N frames of REAL history in front of every crop,
// run forward-only with no gradient (train/lm-kvprefix.h). Without it a crop
// carries its true RoPE position but an EMPTY context, which is what teaches
// the middle third of the stack to fake long-horizon behaviour from a
// short-horizon view. Costs one forward pass over the prefix per micro-step
// plus ~288 KB of K/V per prefix frame; needs --crop-anchor song. 0 = off.
//
// --attn flash swaps the manual attention chain for the fused
// GGML_OP_FLASH_ATTN_TRAIN / _BACK pair, so the [S_kv, S, Nh] softmax is never
// materialised and attention memory is linear in the sequence rather than
// quadratic. MM3 crops are long — S is the caption prompt (~1.1k tokens) plus
// 1500-4096 frames — which is exactly where that term dominates. Aborts rather
// than falls back when the backend cannot run the ops: a CPU split would be
// correct, unusably slow, and look like a pass. Cannot be combined with
// --prefix-frames > 0 (exit 2). flash-f32 pins the same ops to strict f32, which
// is the mode --fd-check should use. Gradients under flash are NOT bit-identical
// to exact; default is exact.
//
// --reg-* turns on PRIOR PRESERVATION: every --reg-every'th step trains on an
// unrelated corpus against the FROZEN BASE MODEL'S OWN next-token distribution
// rather than that corpus's real codes, so the adapter is penalised for
// changing its mind about material that has nothing to do with the artist. The
// base distributions are captured once before step 1 (while the adapter is
// still inert) and cached; see train/mm3-lm-prior.h. Off by default.
//
// --target-loss is the second stopping strategy: instead of "run N steps", run
// until the loss reaches a number. --steps STAYS THE HARD CAP, so a target that
// is never met still ends the run — the same relationship --epochs has with
// --target-loss in the ACE trainers. The metric is either the mean of the last
// --target-loss-epochs completed passes over the album (default) or the
// held-out loss, which needs --holdout and --eval-every. Whole passes, not a
// step window: a step window that is not a multiple of the album weighs some
// tracks more than others and swings with the phase of the pass. The cosine schedule is still laid out
// over --steps, so an early stop stops part-way down the LR curve.
//
// --no-final-state suppresses the resume state a clean exit otherwise writes.
// That state is what makes "continue this finished run for another N steps"
// land on the step it actually reached rather than on its last preview point.
//
// --resume / --pause-file drive the preview loop: the server touches the
// sentinel, this program saves LoRA + optimizer momentum + RNG + epoch cursor
// and exits 0 with a `paused` event, the server renders the checkpoint on the
// freed card, then relaunches with --resume. See train/mm3-lm-resume.h.
//
// Defaults MIRROR bghira's published SimpleTuner recipe as of 2026-08-23 —
// r64/alpha64, AdamW at lr 5e-5 cosine with 50 warmup steps, 1000 steps,
// checkpoint every 100, whole tracks truncated from the start. The reasoning,
// the two settings of his that are deliberately NOT copied, and what the old
// numbers were live on MM3LmTrainArgs in train/mm3-lm-train-run.h.
static int cmd_mm3_lm_train(int argc, char ** argv) {
    MM3LmTrainArgs a;
    // --fd-check N runs the finite-difference gradient gate instead of
    // training. Same data path, same graphs, no optimiser steps.
    int     fd_probes = 0;
    double  fd_eps    = 1e-2;
    int64_t fd_frames = 48;
    int64_t fd_prompt = 64;   // see the truncation note in mm3_lm_fdcheck_main
    // --f32-layers N turns the gate from a REPORT into a VERDICT: it truncates
    // the trunk to N layers and mirrors their weights (and the scored head
    // slice) to F32, so the checkpointed-vs-naive gradient comparison is left
    // with only F32 reassociation to explain. 0 = the old reporting behaviour.
    int     fd_f32    = 0;

    for (int i = 1; i < argc; i++) {
        auto next = [&](const char * what) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "ace-train: %s needs a value\n", what); exit(2); }
            return argv[++i];
        };
        if      (!strcmp(argv[i], "--lm"))            a.lm_path      = next("--lm");
        else if (!strcmp(argv[i], "--depth"))         a.depth_path   = next("--depth");
        else if (!strcmp(argv[i], "--manifest"))      a.manifest     = next("--manifest");
        else if (!strcmp(argv[i], "--captions"))      a.captions_dir = next("--captions");
        else if (!strcmp(argv[i], "--codes"))         a.codes_dir    = next("--codes");
        else if (!strcmp(argv[i], "--out"))           a.out_dir      = next("--out");
        else if (!strcmp(argv[i], "--rank"))          a.rank         = atoi(next("--rank"));
        else if (!strcmp(argv[i], "--alpha"))         a.alpha        = atoi(next("--alpha"));
        else if (!strcmp(argv[i], "--adapter-type")) a.adapter_type = next("--adapter-type");
        else if (!strcmp(argv[i], "--prodigy-d0")) a.prodigy_d0 = atof(next("--prodigy-d0"));
        else if (!strcmp(argv[i], "--lokr-dim"))      a.lokr_dim     = atoi(next("--lokr-dim"));
        else if (!strcmp(argv[i], "--lokr-alpha"))    a.lokr_alpha   = (float) atof(next("--lokr-alpha"));
        else if (!strcmp(argv[i], "--lokr-factor"))   a.lokr_factor  = atoi(next("--lokr-factor"));
        else if (!strcmp(argv[i], "--lokr-w1-only"))  a.lokr_decompose_both = false;
        else if (!strcmp(argv[i], "--lr"))            a.lr           = atof(next("--lr"));
        else if (!strcmp(argv[i], "--lr-end-frac"))   a.lr_end_frac  = atof(next("--lr-end-frac"));
        else if (!strcmp(argv[i], "--weight-decay"))  a.weight_decay = atof(next("--weight-decay"));
        else if (!strcmp(argv[i], "--grad-clip"))     a.grad_clip    = atof(next("--grad-clip"));
        else if (!strcmp(argv[i], "--steps"))         a.steps        = atoi(next("--steps"));
        else if (!strcmp(argv[i], "--save-every"))    a.save_every   = atoi(next("--save-every"));
        else if (!strcmp(argv[i], "--warmup"))        a.warmup       = atoi(next("--warmup"));
        else if (!strcmp(argv[i], "--max-frames"))    a.max_frames   = atoll(next("--max-frames"));
        else if (!strcmp(argv[i], "--drop-over-frames")) a.drop_over_frames = atoll(next("--drop-over-frames"));
        else if (!strcmp(argv[i], "--crop-mode"))     a.crop_mode    = next("--crop-mode");
        else if (!strcmp(argv[i], "--weights"))       a.weights      = next("--weights");
        else if (!strcmp(argv[i], "--tf32"))          a.tf32         = !strcmp(next("--tf32"), "on");
        else if (!strcmp(argv[i], "--pissa-fold"))    a.pissa_fold   = !strcmp(next("--pissa-fold"), "on");
        else if (!strcmp(argv[i], "--ckpt-offload"))  a.ckpt_offload = !strcmp(next("--ckpt-offload"), "on");
        else if (!strcmp(argv[i], "--depth-loss-weight")) a.depth_loss_weight = atof(next("--depth-loss-weight"));
        else if (!strcmp(argv[i], "--depth-loss-frames")) a.depth_loss_frames = atoi(next("--depth-loss-frames"));
        else if (!strcmp(argv[i], "--crop-start-frac")) a.crop_start_frac = atof(next("--crop-start-frac"));
        else if (!strcmp(argv[i], "--crop-end-frac"))   a.crop_end_frac   = atof(next("--crop-end-frac"));
        else if (!strcmp(argv[i], "--crop-start-tiles")) a.crop_start_tiles = atoi(next("--crop-start-tiles"));
        else if (!strcmp(argv[i], "--end-crop-vary"))  a.end_crop_vary = true;
        else if (!strcmp(argv[i], "--end-crop-min"))   a.end_crop_min  = atoll(next("--end-crop-min"));
        else if (!strcmp(argv[i], "--crop-anchor"))   a.crop_anchor  = next("--crop-anchor");
        else if (!strcmp(argv[i], "--prefix-frames")) a.prefix_frames = atoll(next("--prefix-frames"));
        else if (!strcmp(argv[i], "--prefix-n"))     a.prefix_n     = atoi(next("--prefix-n"));
        else if (!strcmp(argv[i], "--prefix-sigma")) a.prefix_sigma = (float) atof(next("--prefix-sigma"));
        else if (!strcmp(argv[i], "--prefix-chunk"))  a.prefix_chunk  = atoi(next("--prefix-chunk"));
        else if (!strcmp(argv[i], "--prefix-selftest")) a.prefix_selftest = true;
        else if (!strcmp(argv[i], "--trim-trailing-silence")) a.trim_trailing_silence = true;
        else if (!strcmp(argv[i], "--target-loss"))   a.target_loss  = (float) atof(next("--target-loss"));
        else if (!strcmp(argv[i], "--target-loss-epochs"))
                                                     a.target_loss_epochs = atoi(next("--target-loss-epochs"));
        else if (!strcmp(argv[i], "--target-loss-metric"))
                                                     a.target_loss_metric = next("--target-loss-metric");
        else if (!strcmp(argv[i], "--no-final-state")) a.final_state = false;
        else if (!strcmp(argv[i], "--resume"))        a.resume_path  = next("--resume");
        else if (!strcmp(argv[i], "--pause-file"))    a.pause_file   = next("--pause-file");
        else if (!strcmp(argv[i], "--no-pause"))      a.no_pause     = true;
        else if (!strcmp(argv[i], "--reg-manifest")) a.reg_manifest = next("--reg-manifest");
        else if (!strcmp(argv[i], "--reg-captions")) a.reg_captions_dir = next("--reg-captions");
        else if (!strcmp(argv[i], "--reg-codes"))    a.reg_codes_dir = next("--reg-codes");
        else if (!strcmp(argv[i], "--reg-prior"))    a.reg_prior_dir = next("--reg-prior");
        else if (!strcmp(argv[i], "--reg-every"))    a.reg_every    = atoi(next("--reg-every"));
        else if (!strcmp(argv[i], "--reg-topk"))     a.reg_topk     = atoi(next("--reg-topk"));
        else if (!strcmp(argv[i], "--reg-score-last")) a.reg_score_last = atoi(next("--reg-score-last"));
        else if (!strcmp(argv[i], "--score-last"))     a.score_last     = atoi(next("--score-last"));
        else if (!strcmp(argv[i], "--score-last-end-only")) a.score_last_end_only = true;
        else if (!strcmp(argv[i], "--lyrics-dropout")) a.lyrics_dropout = atof(next("--lyrics-dropout"));
        else if (!strcmp(argv[i], "--jsonl"))         g_jsonl        = true;
        else if (!strcmp(argv[i], "--no-ckpt"))       a.ckpt         = false;
        else if (!strcmp(argv[i], "--fd-check"))      fd_probes      = atoi(next("--fd-check"));
        else if (!strcmp(argv[i], "--artist-token"))      a.artist_token = next("--artist-token");
        else if (!strcmp(argv[i], "--artist-token-k"))    a.artist_k     = atoi(next("--artist-token-k"));
        else if (!strcmp(argv[i], "--artist-token-init")) a.artist_init  = next("--artist-token-init");
        else if (!strcmp(argv[i], "--artist-token-only")) a.artist_only  = true;
        else if (!strcmp(argv[i], "--artist-token-lr"))   a.artist_lr    = (float) atof(next("--artist-token-lr"));
        else if (!strcmp(argv[i], "--lora-plus-ratio"))   a.lora_plus_ratio = (float) atof(next("--lora-plus-ratio"));
        else if (!strcmp(argv[i], "--rslora"))            a.rslora       = true;
        else if (!strcmp(argv[i], "--dora"))              a.dora         = true;
        else if (!strcmp(argv[i], "--hira"))              a.hira         = true;
        else if (!strcmp(argv[i], "--loha"))              a.loha         = true;
        else if (!strcmp(argv[i], "--pissa"))             a.pissa        = true;
        else if (!strcmp(argv[i], "--hot-pizza") || !strcmp(argv[i], "--hot-pissa")) { a.pissa = true; a.hot_pizza = true; }  // old spelling accepted
        else if (!strcmp(argv[i], "--pissa-cache-dir"))   a.pissa_cache_dir = next("--pissa-cache-dir");
        else if (!strcmp(argv[i], "--pissa-frozen-f16"))  a.pissa_f16    = true;
        else if (!strcmp(argv[i], "--pissa-standalone"))  a.pissa_standalone = true;
        else if (!strcmp(argv[i], "--pissa-oversample"))  a.pissa_oversample = atoi(next("--pissa-oversample"));
        else if (!strcmp(argv[i], "--pissa-iters"))       a.pissa_iters  = atoi(next("--pissa-iters"));
        else if (!strcmp(argv[i], "--hra"))               a.hra          = true;
        else if (!strcmp(argv[i], "--verify-export"))     a.verify_export = true;
        else if (!strcmp(argv[i], "--attn"))              a.attn         = next("--attn");
        else if (!strcmp(argv[i], "--fd-eps"))        fd_eps         = atof(next("--fd-eps"));
        else if (!strcmp(argv[i], "--fd-frames"))     fd_frames      = atoll(next("--fd-frames"));
        else if (!strcmp(argv[i], "--fd-prompt"))     fd_prompt      = atoll(next("--fd-prompt"));
        else if (!strcmp(argv[i], "--f32-layers"))    fd_f32         = atoi(next("--f32-layers"));
        else if (!strcmp(argv[i], "--ckpt-chunk"))    a.ckpt_chunk   = atoi(next("--ckpt-chunk"));
        else if (!strcmp(argv[i], "--holdout"))       a.holdout      = (float) atof(next("--holdout"));
        else if (!strcmp(argv[i], "--eval-every"))    a.eval_every   = atoi(next("--eval-every"));
        else if (!strcmp(argv[i], "--eval-crop"))     a.eval_crop    = atoll(next("--eval-crop"));
        else if (!strcmp(argv[i], "--eval-crops"))    a.eval_crops   = atoi(next("--eval-crops"));
        else if (!strcmp(argv[i], "--grad-accum"))    a.grad_accum   = atoi(next("--grad-accum"));
        else if (!strcmp(argv[i], "--seed"))          a.seed         = atoi(next("--seed"));
        else if (!strcmp(argv[i], "--trigger"))       a.trigger      = next("--trigger");
        else if (!strcmp(argv[i], "--trigger-prepend")) a.trigger_prepend = true;
        else if (!strcmp(argv[i], "--caption-dropout")) a.caption_dropout = atof(next("--caption-dropout"));
        else if (!strcmp(argv[i], "--rank-dropout")) a.rank_dropout = atof(next("--rank-dropout"));
        else if (!strcmp(argv[i], "--caption-file")) a.caption_file = next("--caption-file");
        else if (!strcmp(argv[i], "--dataset-name"))  a.dataset_name = next("--dataset-name");
        else if (!strcmp(argv[i], "--optimizer"))     a.optimizer    = next("--optimizer");
        else if (!strcmp(argv[i], "--muon-lr-scale")) a.muon_lr_scale = (float) atof(next("--muon-lr-scale"));
        else if (!strcmp(argv[i], "--muon-momentum")) a.muon_momentum = (float) atof(next("--muon-momentum"));
        else if (!strcmp(argv[i], "--muon-ns-steps")) a.muon_ns_steps = atoi(next("--muon-ns-steps"));
        else if (!strcmp(argv[i], "--muon-min-dim"))  a.muon_min_dim  = atoi(next("--muon-min-dim"));
        else if (!strcmp(argv[i], "--muon-bucket"))   a.muon_bucket   = atoi(next("--muon-bucket"));
        else if (!strcmp(argv[i], "--muon-nesterov")) a.muon_nesterov = strcmp(next("--muon-nesterov"), "off") != 0;
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { print_usage(); return 0; }
        else { fprintf(stderr, "ace-train: unknown option %s\n", argv[i]); return 2; }
    }
    if (a.lm_path.empty() || a.depth_path.empty() || a.manifest.empty() || a.captions_dir.empty() ||
        a.codes_dir.empty() || a.out_dir.empty()) {
        fprintf(stderr, "ace-train mm3-lm-train: --lm, --depth, --manifest, --captions, --codes and --out "
                        "are all required\n");
        return 2;
    }
    // --attn is validated BEFORE the --fd-check early return, not with the rest
    // of the validation below it: the gate runs the same graphs under the same
    // flag, so a typo that silently fell through to "exact" there would report a
    // PASS for a formulation the run never used.
    if (a.attn != "exact" && a.attn != "flash" && a.attn != "flash-f32" && a.attn != "flash-bf16") {
        fprintf(stderr, "ace-train mm3-lm-train: --attn must be exact|flash|flash-f32|flash-bf16\n");
        return 2;
    }
    // Parameterization exclusivity, the same block train-dit carries
    // (dit-train-run.h). Validated BEFORE the --fd-check early return for the
    // same reason --attn is: the gate builds the same graphs from the same
    // flags, so a combination that fell through here would be gated in one
    // shape and trained in another.
    // HRA is its own parameterization, not a modifier on the LoRA pair: it has
    // no B at all, so every flag that describes what to do WITH a B is a
    // contradiction rather than a combination.
    if (a.hra && (a.adapter_type != "lora" || a.dora || a.hira || a.loha || a.pissa || a.rslora)) {
        fprintf(stderr, "ace-train mm3-lm-train: --hra is its own parameterization: plain LoRA slot, not with "
                        "--dora/--hira/--loha/--pissa/--rslora\n");
        return 2;
    }
    if (a.hra && (a.rank < 2 || (a.rank % 2) != 0)) {
        fprintf(stderr, "ace-train mm3-lm-train: --hra needs an even --rank (reflection pairs start as the "
                        "identity, which is what makes step 0 the frozen base)\n");
        return 2;
    }
    if (a.pissa && (a.adapter_type != "lora" || a.dora || a.hira || a.loha)) {
        fprintf(stderr, "ace-train mm3-lm-train: --pissa is an initialisation for the plain LoRA "
                        "parameterization only\n");
        return 2;
    }
    // --pissa --resume is allowed: the frozen A0/B0 are rebuilt from the base
    // at init (deterministic SVD, or its cache / residual file), and the
    // resume state's v5 init hash refuses a rebuild that came out different.
    if (a.loha && (a.adapter_type != "lora" || a.dora || a.hira)) {
        fprintf(stderr, "ace-train mm3-lm-train: --loha applies to the LoRA parameterization only and cannot "
                        "combine with --dora or --hira\n");
        return 2;
    }
    if (a.hira && (a.adapter_type != "lora" || a.dora)) {
        fprintf(stderr, "ace-train mm3-lm-train: --hira applies to the LoRA parameterization only and cannot "
                        "combine with --dora\n");
        return 2;
    }
    if (a.dora && a.adapter_type != "lora") {
        fprintf(stderr, "ace-train mm3-lm-train: --dora applies to the LoRA parameterization only "
                        "(LoKr has no per-row direction to rescale)\n");
        return 2;
    }
    if (a.rslora && a.adapter_type != "lora") {
        fprintf(stderr, "ace-train mm3-lm-train: --rslora applies to the LoRA parameterization only "
                        "(LoKr's scale is alpha/dim by LyCORIS rule)\n");
        return 2;
    }
    // COLLISION, refused rather than coerced — the shape train-lm uses for
    // --attn flash + --attn-head-block.
    //
    // The frozen KV prefix (train/lm-kvprefix.h) puts `n` stored history columns
    // in front of the window, so the mask becomes rectangular ([n + S, S]) and
    // S_kv != S. That is outside what the capability probe asks about and what
    // lm_build_trunk_embeds' flash arm accepts — it carries a GGML_ASSERT on the
    // pair. Caught here, before the model load, rather than as an assert forty
    // minutes into a run.
    // --attn flash with --prefix-frames was refused until 2026-09-06; the trainer now probes the
    // backend at S_kv = n_pfx + S and runs the fused op on the spliced K/V. Nothing to brace here.
    if (fd_probes > 0) {
        // The gate needs a rank small enough that the NAIVE graph fits beside
        // the checkpointed one; --rank still overrides if asked.
        if (a.rank > 8) { a.rank = 4; a.alpha = 4; }
        ggml_time_init();
        return mm3_lm_fdcheck_main(a, fd_probes, fd_eps, fd_frames, fd_prompt, fd_f32);
    }
    if (a.optimizer != "adamw" && a.optimizer != "muon" && a.optimizer != "prodigy") {
        fprintf(stderr, "ace-train mm3-lm-train: --optimizer must be adamw, muon or prodigy\n");
        return 2;
    }
    if (a.crop_anchor != "song" && a.crop_anchor != "zero") {
        fprintf(stderr, "ace-train mm3-lm-train: --crop-anchor must be song or zero\n");
        return 2;
    }
    if (a.prefix_frames < 0 || a.prefix_chunk < 1) {
        fprintf(stderr, "ace-train mm3-lm-train: --prefix-frames must be >= 0, --prefix-chunk >= 1\n");
        return 2;
    }
    if (a.prefix_n < 0 || a.prefix_n > 512) {
        fprintf(stderr, "ace-train mm3-lm-train: --prefix-n must be 0..512\n");
        return 2;
    }
    // --prefix-n (learned K/V columns) and --prefix-frames (frozen audio
    // history) both reach attention through lm_kv_splice, and lm_train_layer
    // asserts they are never both set. Say so here rather than let the assert.
    if (a.prefix_n > 0 && a.prefix_frames > 0) {
        fprintf(stderr,
                "ace-train mm3-lm-train: --prefix-n %d cannot be combined with --prefix-frames %lld.\n"
                "  They are different features sharing one KV-splice mechanism: --prefix-n learns\n"
                "  positionless K/V columns, --prefix-frames places real no-grad history. Pick one.\n",
                a.prefix_n, (long long) a.prefix_frames);
        return 2;
    }
    // --prefix-n under flash: same rectangle as --prefix-frames, same probe (2026-09-06).
    // Prior preservation captures the base's distributions BEFORE the first
    // step, with the adapter still inert. A prefix is not inert: it is
    // initialised at sigma 0.02 and is in the graph from node one, so the
    // "base" the teacher captured would already carry it and every reg step
    // would score the student against a contaminated teacher.
    if (a.prefix_n > 0 && a.reg_every > 0) {
        fprintf(stderr,
                "ace-train mm3-lm-train: --prefix-n cannot be combined with --reg-every. The prior capture\n"
                "  needs a genuinely inert model, and a prefix is non-zero from initialisation.\n");
        return 2;
    }
    // Both prefixes need the checkpointed path: the naive path builds one
    // whole-trunk graph from a single LmLayerOpts and has nowhere to splice a
    // store in. Decided here, from the flags alone, rather than after the 8.5 GB
    // base load — where the run body's copy of this refusal used to sit.
    if ((a.prefix_n > 0 || a.prefix_frames > 0) && !a.ckpt) {
        fprintf(stderr, "ace-train mm3-lm-train: %s needs the checkpointed path (drop --no-ckpt)\n",
                a.prefix_n > 0 ? "--prefix-n" : "--prefix-frames");
        return 2;
    }
    // A frozen history at positions the window then re-uses is not a history,
    // it is a contradiction. (--prefix-n has no position, so it is unaffected.)
    if (a.prefix_frames > 0 && a.crop_anchor == "zero") {
        fprintf(stderr, "ace-train mm3-lm-train: --prefix-frames needs --crop-anchor song\n");
        return 2;
    }
    if (a.target_loss_metric != "train" && a.target_loss_metric != "eval") {
        fprintf(stderr, "ace-train mm3-lm-train: --target-loss-metric must be train or eval\n");
        return 2;
    }
    if (a.target_loss_epochs < 1) {
        fprintf(stderr, "ace-train mm3-lm-train: --target-loss-epochs must be >= 1\n");
        return 2;
    }
    // A target on a metric the run never computes would never fire, and the run
    // would silently become an ordinary --steps run. Refuse instead.
    if (a.target_loss > 0.0f && a.target_loss_metric == "eval"
        && (a.eval_every <= 0 || a.holdout <= 0.0f)) {
        fprintf(stderr, "ace-train mm3-lm-train: --target-loss-metric eval needs --holdout > 0 and "
                        "--eval-every > 0\n");
        return 2;
    }
    if (a.crop_mode != "random" && a.crop_mode != "beginning" && a.crop_mode != "structured") {
        fprintf(stderr, "ace-train mm3-lm-train: --crop-mode must be random, beginning or structured\n");
        return 2;
    }
    if (a.weights != "f32-window" && a.weights != "bf16") {
        fprintf(stderr, "ace-train mm3-lm-train: --weights must be f32-window or bf16\n");
        return 2;
    }
    if (a.pissa_fold && (a.weights != "bf16" || !(a.pissa || a.hot_pizza))) {
        fprintf(stderr, "ace-train mm3-lm-train: --pissa-fold on needs --weights bf16 and --pissa or --hot-pizza\n");
        return 2;
    }
    if (a.depth_loss_weight < 0.0 || a.depth_loss_frames < 1 || a.depth_loss_frames > 1024) {
        fprintf(stderr, "ace-train mm3-lm-train: --depth-loss-weight must be >= 0 and "
                        "--depth-loss-frames 1..1024\n");
        return 2;
    }
    if (a.crop_start_tiles < 1 || a.crop_start_tiles > 64) {
        fprintf(stderr, "ace-train mm3-lm-train: --crop-start-tiles must be 1..64\n");
        return 2;
    }
    if (a.crop_start_frac < 0.0 || a.crop_end_frac < 0.0
        || a.crop_start_frac + a.crop_end_frac > 1.0) {
        fprintf(stderr, "ace-train mm3-lm-train: --crop-start-frac and --crop-end-frac must be >= 0 "
                        "and sum to <= 1\n");
        return 2;
    }
    if (a.rank_dropout < 0.0 || a.rank_dropout >= 1.0) {
        fprintf(stderr, "ace-train mm3-lm-train: --rank-dropout must be 0..<1\n");
        return 2;
    }
    if (a.caption_dropout < 0.0 || a.caption_dropout > 1.0) {
        fprintf(stderr, "ace-train mm3-lm-train: --caption-dropout must be 0..1\n");
        return 2;
    }
    if (a.caption_dropout > 0.0 && !a.trigger_prepend) {
        fprintf(stderr, "ace-train mm3-lm-train: --caption-dropout needs --trigger-prepend — it drops "
                        "the caption TO the trigger, and without a trained trigger there is nothing "
                        "to drop to\n");
        return 2;
    }
    if (a.reg_every > 0) {
        if (a.reg_manifest.empty() || a.reg_captions_dir.empty() || a.reg_codes_dir.empty()) {
            fprintf(stderr, "ace-train mm3-lm-train: --reg-every needs --reg-manifest, --reg-captions "
                            "and --reg-codes (the unrelated corpus to preserve the prior over)\n");
            return 2;
        }
        if (a.reg_every < 2) {
            fprintf(stderr, "ace-train mm3-lm-train: --reg-every must be >= 2 (at 1 every step would "
                            "be a regularisation step and nothing would learn the artist)\n");
            return 2;
        }
        if (a.reg_topk < 1 || a.reg_topk > LM_CAPTURE_K_MAX) {
            fprintf(stderr, "ace-train mm3-lm-train: --reg-topk must be 1..%d\n", LM_CAPTURE_K_MAX);
            return 2;
        }
    }
    if (!pm_mkdir_p(a.out_dir)) {
        fprintf(stderr, "ace-train mm3-lm-train: cannot create %s\n", a.out_dir.c_str());
        return 1;
    }
    ggml_time_init();
    return mm3_lm_train_main(a);
}

// ─── mm3-lm-loss ────────────────────────────────────────────────────────────
//
// S2 rung 2: the teacher-forced training FORWARD, end to end, scored.
//
//   ace-train mm3-lm-loss --lm <mm3-lm-*.gguf> --depth <mm3-depth-*.gguf>
//                         --codes <id.codes> --caption <f.txt> [--lyrics <f.txt>]
//                         [--max-frames N] [--crop-offset N]
//
// WHY A LOSS COMMAND BEFORE A TRAINER
//
// Everything that can be silently wrong about MM3 LM training is in the INPUT
// CONSTRUCTION, not in the optimiser: the prompt template (the reference says
// outright that "even whitespace-level changes to the assembled prompt change
// the generated audio"), the frame embedding (two tables in two different
// files, summed then scaled by 1/sqrt(8)), and the off-by-one between codes,
// frames and targets. A backward pass over a wrong sequence trains perfectly
// well and produces a useless adapter — which is exactly how the DiT-trainer
// delta fiasco happened.
//
// So this rung computes ONE number with no optimiser attached: the mean
// cross-entropy of the frozen base over the semantic codebook. That number is
// independently known. The encoder scoreboard (docs/plans/2026-08-18-encoder-
// training-plan.md) measures the same quantity from the python side with the
// same frozen LM, and for the adopted 53k-pooled encoder on album A it is
// **~6.9 nats**. Uniform over 16384 codes would be ln(16384) = 9.70. So:
//
//   ~6.5-7.5  -> the whole input path is right
//   ~9.7      -> the model is learning nothing from the sequence: alignment,
//                prompt or embedding is broken
//   >9.7      -> actively misaligned
//
// A gate that can only be passed by being correct, costing one forward.
//
// ── THE OFF-BY-ONE, WRITTEN OUT ─────────────────────────────────────────────
//
// A `.codes` file is [F+1, 8] where row 0 duplicates row 1 (the un-emitted
// warm-up row the cache format carries). Dropping it gives arr[0..F-1], frame
// i's own eight codes.
//
// In inference: prefill over the P prompt tokens predicts frame 0; feeding
// frame i's embedding predicts frame i+1. So teacher-forced:
//
//   inputs   = [prompt tokens 0..P-1] ++ [frame embeddings 0..F-2]
//   position   P-1  predicts frame 0
//   position   P+i  predicts frame i+1
//   supervised positions = P-1 .. P+F-2   (F of them, targets frames 0..F-1)
//
// The last frame (F-1) is a TARGET but never an INPUT, which is why the
// sequence is P+F-1 long and not P+F.
static int cmd_mm3_lm_loss(int argc, char ** argv) {
    std::string lm_path, depth_path, codes_path, caption_path, lyrics_path;
    int64_t     max_frames = 400, crop_offset = 0;
    // Diagnostics. Neither belongs in training; both exist so this gate can be
    // FALSIFIED, which is the only thing that makes a good-looking number mean
    // anything.
    int         target_shift = 0;   // -1 turns the task into "copy the input"
    bool        no_prompt    = false;

    for (int i = 1; i < argc; i++) {
        auto next = [&](const char * what) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "ace-train: %s needs a value\n", what); exit(2); }
            return argv[++i];
        };
        if      (!strcmp(argv[i], "--lm"))          lm_path      = next("--lm");
        else if (!strcmp(argv[i], "--depth"))       depth_path   = next("--depth");
        else if (!strcmp(argv[i], "--codes"))       codes_path   = next("--codes");
        else if (!strcmp(argv[i], "--caption"))     caption_path = next("--caption");
        else if (!strcmp(argv[i], "--lyrics"))      lyrics_path  = next("--lyrics");
        else if (!strcmp(argv[i], "--max-frames"))  max_frames   = atoll(next("--max-frames"));
        else if (!strcmp(argv[i], "--crop-offset")) crop_offset  = atoll(next("--crop-offset"));
        else if (!strcmp(argv[i], "--target-shift")) target_shift = atoi(next("--target-shift"));
        else if (!strcmp(argv[i], "--no-prompt"))    no_prompt    = true;
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { print_usage(); return 0; }
        else { fprintf(stderr, "ace-train: unknown option %s\n", argv[i]); return 2; }
    }
    if (lm_path.empty() || depth_path.empty() || codes_path.empty() || caption_path.empty()) {
        fprintf(stderr, "ace-train mm3-lm-loss: --lm, --depth, --codes and --caption are required\n");
        return 2;
    }
#ifdef _WIN32
    _putenv_s("NVIDIA_TF32_OVERRIDE", "0");
#else
    setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
#endif

    auto slurp = [](const std::string & path, std::string * out) -> bool {
        FILE * f = hs_fopen(path, "rb");
        if (!f) return false;
        fseek(f, 0, SEEK_END);
        const long n = ftell(f);
        fseek(f, 0, SEEK_SET);
        out->assign((size_t) n, '\0');
        const bool ok = n == 0 || fread(&(*out)[0], 1, (size_t) n, f) == (size_t) n;
        fclose(f);
        return ok;
    };

    std::string caption, lyrics;
    if (!slurp(caption_path, &caption)) {
        fprintf(stderr, "[mm3-lm-loss] cannot read %s\n", caption_path.c_str());
        return 1;
    }
    if (!lyrics_path.empty() && !slurp(lyrics_path, &lyrics)) {
        fprintf(stderr, "[mm3-lm-loss] cannot read %s\n", lyrics_path.c_str());
        return 1;
    }

    // ── codes ──
    std::vector<int32_t> rows;
    {
        FILE * f = hs_fopen(codes_path, "rb");
        if (!f) { fprintf(stderr, "[mm3-lm-loss] cannot read %s\n", codes_path.c_str()); return 1; }
        fseek(f, 0, SEEK_END);
        const long n = ftell(f);
        fseek(f, 0, SEEK_SET);
        rows.resize((size_t) (n / (long) sizeof(int32_t)));
        const bool ok = fread(rows.data(), sizeof(int32_t), rows.size(), f) == rows.size();
        fclose(f);
        if (!ok || rows.size() % 8 != 0 || rows.size() < 16) {
            fprintf(stderr, "[mm3-lm-loss] %s is not an int32 [n,8] codes file\n", codes_path.c_str());
            return 1;
        }
    }
    // Drop the warm-up row: arr[i] is frame i's own eight codes.
    const int32_t * arr     = rows.data() + 8;
    const int64_t   n_avail = (int64_t) rows.size() / 8 - 1;

    if (crop_offset < 0 || crop_offset >= n_avail) crop_offset = 0;
    int64_t F = n_avail - crop_offset;
    if (max_frames > 0 && F > max_frames) F = max_frames;
    if (F < 2) {
        fprintf(stderr, "[mm3-lm-loss] only %lld frames available\n", (long long) F);
        return 1;
    }
    arr += crop_offset * 8;

    // ── model ──
    std::string err;
    MM3TrainLm  t = {};
    if (!mm3_train_lm_load(&t, lm_path.c_str(), &err)) {
        fprintf(stderr, "[mm3-lm-loss] LM load failed: %s\n", err.c_str());
        return 1;
    }
    if (!mm3_train_lm_load_audio_embd(&t, depth_path.c_str(), &err)) {
        fprintf(stderr, "[mm3-lm-loss] audio_embd load failed: %s\n", err.c_str());
        mm3_train_lm_free(&t);
        return 1;
    }

    // ── prompt ──
    // The tokenizer reads the LM GGUF's own vocab; a stub MM3Model is all it
    // needs, and building one here keeps this command free of the residency
    // machinery /mm3/warm exists for.
    std::vector<int32_t> prompt_ids;
    {
        MM3Model stub = {};
        stub.lm_file.found = true;
        stub.lm_file.path  = lm_path;
        stub.lm_file.name  = lm_path;
        stub.lm_cfg.semantic_vocab_offset = t.semantic_vocab_offset;
        MM3Tokenizer tok = {};
        if (!mm3_tokenizer_load(stub, &tok, &err)) {
            fprintf(stderr, "[mm3-lm-loss] tokenizer: %s\n", err.c_str());
            mm3_train_lm_free(&t);
            return 1;
        }
        // The SAME assembler inference uses — whitespace included, deliberately.
        // --no-prompt keeps the template but empties the caption and lyrics, so
        // the frame structure the model expects is intact and only the CONTENT
        // is gone: that measures what the prompt is worth, rather than feeding
        // the model an out-of-distribution sequence and calling it a control.
        const std::string text = no_prompt ? mm3_assemble_prompt("", "")
                                           : mm3_assemble_prompt(caption, lyrics);
        mm3_tokenizer_encode(tok, text, &prompt_ids);
    }
    const int64_t P = (int64_t) prompt_ids.size();
    if (P < 1) {
        fprintf(stderr, "[mm3-lm-loss] the assembled prompt tokenised to nothing\n");
        mm3_train_lm_free(&t);
        return 1;
    }

    const int64_t Fin = F - 1;               // frames used as INPUT
    const int64_t S   = P + Fin;             // sequence length
    const int64_t H   = t.lm.cfg.hidden_size;
    const int64_t SV  = t.semantic_vocab_size;
    const int64_t NC  = (int64_t) t.num_codebooks - 1;   // 7 acoustic books
    const int64_t AV  = t.acoustic_vocab_size;

    fprintf(stderr, "[mm3-lm-loss] prompt %lld tok + %lld frames (of %lld, offset %lld) = seq %lld\n",
            (long long) P, (long long) F, (long long) n_avail, (long long) crop_offset, (long long) S);

    // ── host-side index buffers ──
    std::vector<int32_t> sem_in((size_t) Fin);        // LM vocab ids of frames 0..Fin-1
    std::vector<int32_t> ac_in((size_t) (Fin * NC));  // BOOK-MAJOR flat rows into audio_embd
    std::vector<int32_t> targets((size_t) F);         // semantic CODE (0..SV) of frames 0..F-1
    for (int64_t i = 0; i < Fin; i++) {
        sem_in[(size_t) i] = arr[i * 8] + (int32_t) t.semantic_vocab_offset;
        for (int64_t c = 0; c < NC; c++) {
            // Book-major so the gather comes back as [H, Fin, NC] and the sum
            // over books is NC-1 whole-slab adds instead of a strided gather.
            ac_in[(size_t) (c * Fin + i)] = arr[i * 8 + 1 + c] + (int32_t) (c * AV);
        }
    }
    for (int64_t i = 0; i < F; i++) {
        targets[(size_t) i] = arr[i * 8];
    }

    // ── graph ──
    std::vector<uint8_t> arena((size_t) 256 << 20);
    ggml_init_params     ip  = { arena.size(), arena.data(), true };
    ggml_context *       ctx = ggml_init(ip);
    if (!ctx) { fprintf(stderr, "[mm3-lm-loss] ggml_init failed\n"); mm3_train_lm_free(&t); return 1; }

    ggml_tensor * t_prompt = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, P);
    ggml_tensor * t_sem    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, Fin);
    ggml_tensor * t_ac     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, Fin * NC);
    ggml_tensor * t_pos    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);
    ggml_tensor * t_msk    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S * S);
    for (ggml_tensor * x : { t_prompt, t_sem, t_ac, t_pos, t_msk }) ggml_set_input(x);

    ggml_tensor * e_prompt = ggml_get_rows(ctx, t.lm.embed_tokens, t_prompt);       // [H, P]
    ggml_tensor * e_sem    = ggml_get_rows(ctx, t.lm.embed_tokens, t_sem);          // [H, Fin]
    ggml_tensor * e_ac     = ggml_get_rows(ctx, t.audio_embd, t_ac);                // [H, Fin*NC]
    e_ac = ggml_reshape_3d(ctx, e_ac, H, Fin, NC);
    ggml_tensor * acc = ggml_view_2d(ctx, e_ac, H, Fin, e_ac->nb[1], 0);
    for (int64_t c = 1; c < NC; c++) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, e_ac, H, Fin, e_ac->nb[1], (size_t) c * e_ac->nb[2]));
    }
    // The reference's _embed_audio_frame, verbatim: sum both tables, then scale
    // by num_codebooks^-0.5 (mm3.ar.embedding_scale).
    ggml_tensor * e_frame = ggml_scale(ctx, ggml_add(ctx, e_sem, acc), t.embedding_scale);   // [H, Fin]
    ggml_tensor * h_in    = ggml_concat(ctx, e_prompt, e_frame, 1);                          // [H, S]

    ggml_tensor * hidden = lm_build_trunk_embeds(ctx, &t.lm, h_in, t_pos, t_msk, (int) S);
    // Semantic slice of the untied head: 16384 of 200000 rows, one view.
    ggml_tensor * logits = ggml_mul_mat(ctx, mm3_lm_train_sem_head(ctx, t), hidden);          // [SV, S]
    ggml_set_output(logits);

    ggml_cgraph * gf2 = ggml_new_graph_custom(ctx, 65536, false);
    ggml_build_forward_expand(gf2, logits);

    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(t.lm.backend));
    if (!alloc || !ggml_gallocr_alloc_graph(alloc, gf2)) {
        fprintf(stderr, "[mm3-lm-loss] graph allocation failed (out of VRAM? try --max-frames)\n");
        mm3_train_lm_free(&t);
        return 1;
    }
    std::vector<int32_t> pos((size_t) S);
    for (int64_t i = 0; i < S; i++) pos[(size_t) i] = (int32_t) i;
    std::vector<float> msk;
    lm_causal_mask((int) S, &msk);
    ggml_backend_tensor_set(t_prompt, prompt_ids.data(), 0, (size_t) P * sizeof(int32_t));
    ggml_backend_tensor_set(t_sem, sem_in.data(), 0, sem_in.size() * sizeof(int32_t));
    ggml_backend_tensor_set(t_ac, ac_in.data(), 0, ac_in.size() * sizeof(int32_t));
    ggml_backend_tensor_set(t_pos, pos.data(), 0, pos.size() * sizeof(int32_t));
    ggml_backend_tensor_set(t_msk, msk.data(), 0, msk.size() * sizeof(float));

    const int64_t tc0 = ggml_time_ms();
    if (ggml_backend_graph_compute(t.lm.backend, gf2) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "[mm3-lm-loss] forward compute failed\n");
        mm3_train_lm_free(&t);
        return 1;
    }
    const int64_t fwd_ms = ggml_time_ms() - tc0;

    std::vector<float> lg((size_t) (SV * S));
    ggml_backend_tensor_get(logits, lg.data(), 0, lg.size() * sizeof(float));

    // ── cross-entropy over the supervised positions ──
    // Position P-1+i predicts frame i, for i in [0, F).
    double  sum_ce = 0.0;
    int64_t n_ce = 0, n_top1 = 0;
    for (int64_t i = 0; i < F; i++) {
        const int64_t p = P - 1 + i;
        const int64_t ti = i + target_shift;
        if (p >= S || ti < 0 || ti >= F) continue;
        const float * row = lg.data() + (size_t) (p * SV);
        const int32_t tgt = targets[(size_t) ti];
        if (tgt < 0 || tgt >= SV) continue;
        float mx = row[0];
        int64_t best = 0;
        for (int64_t j = 1; j < SV; j++) {
            if (row[j] > mx) { mx = row[j]; best = j; }
        }
        double se = 0.0;
        for (int64_t j = 0; j < SV; j++) se += std::exp((double) row[j] - (double) mx);
        sum_ce += (double) mx + std::log(se) - (double) row[tgt];
        if (best == tgt) n_top1++;
        n_ce++;
    }

    const double ce = n_ce ? sum_ce / (double) n_ce : 0.0;
    fprintf(stderr, "[mm3-lm-loss] forward %lld ms for seq %lld\n", (long long) fwd_ms, (long long) S);
    fprintf(stderr, "[mm3-lm-loss] semantic CE = %.4f nats over %lld frames   top-1 = %.2f%%\n", ce,
            (long long) n_ce, 100.0 * (double) n_top1 / (double) (n_ce ? n_ce : 1));
    fprintf(stderr, "[mm3-lm-loss] (uniform over %lld codes would be %.2f)\n", (long long) SV,
            std::log((double) SV));
    if (target_shift || no_prompt) {
        fprintf(stderr, "[mm3-lm-loss] DIAGNOSTIC RUN: target_shift=%d no_prompt=%d — not a training number\n",
                target_shift, (int) no_prompt);
        if (target_shift == -1) {
            fprintf(stderr, "[mm3-lm-loss]   shift -1 asks the model to repeat the semantic code it was just\n"
                            "[mm3-lm-loss]   FED. Near-zero CE here is the expected result and proves the\n"
                            "[mm3-lm-loss]   frame embeddings really reach the model; if the UNSHIFTED run\n"
                            "[mm3-lm-loss]   were also near zero, that would be a leak.\n");
        }
    }

    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    mm3_train_lm_free(&t);
    return 0;
}

// ─── mm3-lm-probe ───────────────────────────────────────────────────────────
//
// S2 rung 1: does the MiniMax-Music3 LM load correctly into the ACE LM
// TRAINER's model struct and produce the same forward as the engine's own
// inference path?
//
//   ace-train mm3-lm-probe --lm <mm3-lm-*.gguf> [--tokens a,b,c,...] [--layers N]
//
// WHY THIS IS THE FIRST THING TO BUILD
//
// train/lm-graph.h is already a trainable, cache-free, unfused Qwen3 forward,
// and MM3's LM is Qwen3-8B. So the trainer is a RETARGET, and the only part of
// the retarget that can be silently wrong is the weight WIRING: names, the
// untied head, q_norm/k_norm placement, RoPE theta, RMS eps. Shapes catch some
// of that; only a numeric comparison catches the rest.
//
// Both sides run in ONE process, SEQUENTIALLY, with the reference fully freed
// before the trainer side loads — two 17 GB copies of an 8.6B LM do not fit on
// a 32 GB card, and discovering that as an allocation failure would say nothing
// about the wiring.
//
// The reference is the engine's own mm3_lm_prefill (parity-proven against
// diffusers module by module), fed the SAME ids on both CFG rows.
static int cmd_mm3_lm_probe(int argc, char ** argv) {
    std::string          lm_path, depth_path;
    std::vector<int32_t> ids;
    int                  layers = 0;   // 0 = all
    // The trainer's arithmetic options, so the probe can measure what the
    // BF16 levers do to the forward: --weights bf16, --attn flash|flash-bf16.
    std::string          weights = "f32-window", attn = "exact";

    for (int i = 1; i < argc; i++) {
        auto next = [&](const char * what) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "ace-train: %s needs a value\n", what); exit(2); }
            return argv[++i];
        };
        if      (!strcmp(argv[i], "--lm"))     lm_path    = next("--lm");
        else if (!strcmp(argv[i], "--depth"))  depth_path = next("--depth");
        else if (!strcmp(argv[i], "--layers")) layers     = atoi(next("--layers"));
        else if (!strcmp(argv[i], "--weights")) weights   = next("--weights");
        else if (!strcmp(argv[i], "--attn"))   attn       = next("--attn");
        else if (!strcmp(argv[i], "--tokens")) {
            std::string v = next("--tokens");
            size_t      a = 0;
            while (a < v.size()) {
                size_t b = v.find(',', a);
                if (b == std::string::npos) b = v.size();
                ids.push_back((int32_t) atoi(v.substr(a, b - a).c_str()));
                a = b + 1;
            }
        }
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { print_usage(); return 0; }
        else { fprintf(stderr, "ace-train: unknown option %s\n", argv[i]); return 2; }
    }
    if (lm_path.empty()) {
        fprintf(stderr, "ace-train mm3-lm-probe: --lm is required\n");
        return 2;
    }
    // A deliberately boring default prompt: the MM3 chat/caption special tokens
    // around a few ordinary ids, so the run exercises real embedding rows and a
    // real position range without needing the tokenizer.
    if (ids.empty()) {
        ids = { 151644, 151671, 9707, 11, 1879, 0, 151672, 151673, 15191, 151674, 151669 };
    }
    const int64_t S = (int64_t) ids.size();

    // The reference prefill guards on FULL AR residency because its sibling
    // decode graph reads depth.audio_embd (the AR feedback embedding). Prefill
    // itself never touches it, but the guard is unconditional and rightly so —
    // so the depth file has to be resident even for a forward-only probe.
    // Default to the sibling next to the LM; f16 keeps the probe's numerics
    // uniform even though nothing here reads those weights.
    if (depth_path.empty()) {
        const size_t slash = lm_path.find_last_of("/\\");
        depth_path = (slash == std::string::npos ? std::string() : lm_path.substr(0, slash + 1))
                   + "mm3-depth-f16.gguf";
    }

    // TF32 off: this is a PARITY measurement, and TF32's ~1e-3 would sit right
    // on top of the wiring error we are trying to see. Same lever as mm3-encode.
#ifdef _WIN32
    _putenv_s("NVIDIA_TF32_OVERRIDE", "0");
#else
    setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
#endif

    std::string        err;
    std::vector<float> ref_logits;
    int64_t            V = 0, H = 0;

    // ── reference: the engine's own LM prefill ──
    {
        MM3Model  rm = {};
        GGUFModel gf = {};
        if (!gf_load(&gf, lm_path.c_str())) {
            fprintf(stderr, "[mm3-lm-probe] cannot open %s\n", lm_path.c_str());
            return 1;
        }
        mm3_parse_lm_config(gf, &rm.lm_cfg);
        V = rm.lm_cfg.vocab_size;
        H = rm.lm_cfg.embedding_length;

        std::vector<std::string> errs;
        bool                     ok = mm3_load_lm_tensors(&rm, gf, &errs);
        if (ok) {
            BackendPair bp = backend_init("MM3RefLM");
            rm.backend     = bp.backend;
            rm.cpu_backend = bp.cpu_backend;
            rm.backend_ref = true;
            ok             = wctx_alloc(&rm.wctx_lm, rm.backend);
            if (!ok) errs.push_back("backend buffer allocation failed for the reference LM");
        }
        gf_close(&gf);

        GGUFModel gfd = {};
        if (ok) {
            if (!gf_load(&gfd, depth_path.c_str())) {
                fprintf(stderr, "[mm3-lm-probe] cannot open %s (pass --depth)\n", depth_path.c_str());
                return 1;
            }
            mm3_parse_depth_config(gfd, &rm.synth_cfg);
            ok = mm3_load_depth_tensors(&rm, gfd, &errs);
            if (ok) {
                ok = wctx_alloc(&rm.wctx_depth, rm.backend);
                if (!ok) errs.push_back("backend buffer allocation failed for the depth decoder");
            }
            gf_close(&gfd);
        }
        if (!ok) {
            fprintf(stderr, "[mm3-lm-probe] reference load failed: %s\n",
                    errs.empty() ? "unknown" : errs[0].c_str());
            return 1;
        }
        rm.lm_resident    = true;
        rm.depth_resident = true;

        MM3LmGraph g = {};
        if (!mm3_lm_prepare(rm, &g, S + 16, &err)) {
            fprintf(stderr, "[mm3-lm-probe] reference prepare failed: %s\n", err.c_str());
            return 1;
        }
        std::vector<float> hidden((size_t) (H * MM3_LM_CFG_ROWS));
        std::vector<float> logits((size_t) (V * MM3_LM_CFG_ROWS));
        // Same ids on both CFG rows: we are measuring the trunk, not guidance.
        if (!mm3_lm_prefill(rm, &g, ids.data(), ids.data(), S, hidden.data(), logits.data(), &err)) {
            fprintf(stderr, "[mm3-lm-probe] reference prefill failed: %s\n", err.c_str());
            return 1;
        }
        ref_logits.assign(logits.begin(), logits.begin() + (size_t) V);   // cond row

        mm3_lm_free(&g);
        if (rm.wctx_lm.buffer)    ggml_backend_buffer_free(rm.wctx_lm.buffer);
        if (rm.wctx_lm.ctx)       ggml_free(rm.wctx_lm.ctx);
        if (rm.wctx_depth.buffer) ggml_backend_buffer_free(rm.wctx_depth.buffer);
        if (rm.wctx_depth.ctx)    ggml_free(rm.wctx_depth.ctx);
        rm.wctx_lm    = {};
        rm.wctx_depth = {};
        backend_release(rm.backend, rm.cpu_backend);
        fprintf(stderr, "[mm3-lm-probe] reference done, %lld tokens, released\n", (long long) S);
    }

    // ── trainer side: the shim + lm-graph.h's cache-free trunk ──
    MM3TrainLm t = {};
    if (!mm3_train_lm_load(&t, lm_path.c_str(), &err)) {
        fprintf(stderr, "[mm3-lm-probe] trainer-side load failed: %s\n", err.c_str());
        return 1;
    }
    const int L = layers > 0 && layers < t.lm.cfg.n_layers ? layers : t.lm.cfg.n_layers;

    std::vector<uint8_t> arena((size_t) 256 << 20);
    ggml_init_params     ip  = { arena.size(), arena.data(), true };
    ggml_context *       ctx = ggml_init(ip);
    if (!ctx) { fprintf(stderr, "[mm3-lm-probe] ggml_init failed\n"); mm3_train_lm_free(&t); return 1; }

    ggml_tensor * t_tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);
    ggml_tensor * t_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);
    LmLayerOpts popts;
    popts.weights_bf16  = weights == "bf16";
    popts.attn_flash    = attn != "exact";
    popts.attn_prec     = mm3_lm_attn_prec(attn);
    ggml_tensor * t_msk = lm_mask_alloc(ctx, S * S, popts.attn_flash);
    ggml_set_input(t_tok);
    ggml_set_input(t_pos);
    ggml_set_input(t_msk);
    fprintf(stderr, "[mm3-lm-probe] trainer side: --weights %s --attn %s\n", weights.c_str(), attn.c_str());

    ggml_tensor * hidden = lm_build_trunk(ctx, &t.lm, t_tok, t_pos, t_msk, (int) S, 0, L, popts);
    // The UNTIED head — the one wiring difference from ACE that a copy-paste of
    // the trainer's `mul_mat(lm.embed_tokens, h)` would get silently wrong.
    ggml_tensor * logits = ggml_mul_mat(ctx, t.lm_head, hidden);          // [V, S]
    ggml_set_output(logits);

    ggml_cgraph * gf2 = ggml_new_graph_custom(ctx, 65536, false);
    ggml_build_forward_expand(gf2, logits);

    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(t.lm.backend));
    if (!alloc || !ggml_gallocr_alloc_graph(alloc, gf2)) {
        fprintf(stderr, "[mm3-lm-probe] graph allocation failed (out of VRAM?)\n");
        mm3_train_lm_free(&t);
        return 1;
    }
    std::vector<int32_t> pos((size_t) S);
    for (int64_t i = 0; i < S; i++) pos[(size_t) i] = (int32_t) i;
    ggml_backend_tensor_set(t_tok, ids.data(), 0, (size_t) S * sizeof(int32_t));
    ggml_backend_tensor_set(t_pos, pos.data(), 0, (size_t) S * sizeof(int32_t));
    lm_mask_set_causal(t_msk, 0, 0, (int) S, 0);

    if (ggml_backend_graph_compute(t.lm.backend, gf2) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "[mm3-lm-probe] forward compute failed\n");
        mm3_train_lm_free(&t);
        return 1;
    }
    std::vector<float> ours((size_t) (V * S));
    ggml_backend_tensor_get(logits, ours.data(), 0, ours.size() * sizeof(float));
    const float * last = ours.data() + (size_t) ((S - 1) * V);

    // ── compare the last position's logits ──
    double sd = 0, sr = 0, amax = 0, dot = 0, na = 0, nb = 0;
    for (int64_t i = 0; i < V; i++) {
        const double a = ref_logits[(size_t) i], b = last[i], d = b - a;
        sd += d * d; sr += a * a; dot += a * b; na += a * a; nb += b * b;
        if (std::abs(d) > amax) amax = std::abs(d);
    }
    const double cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
    const double rel = std::sqrt(sd / (sr + 1e-30));

    int64_t ta = 0, tb = 0;
    for (int64_t i = 1; i < V; i++) {
        if (ref_logits[(size_t) i] > ref_logits[(size_t) ta]) ta = i;
        if (last[i] > last[tb]) tb = i;
    }
    fprintf(stderr, "[mm3-lm-probe] logits[%lld] cos=%.9f rel-RMSE=%.3e max-abs=%.4e\n", (long long) (S - 1),
            cos, rel, amax);
    fprintf(stderr, "[mm3-lm-probe] argmax  reference %lld (%.4f)   trainer %lld (%.4f)\n", (long long) ta,
            ref_logits[(size_t) ta], (long long) tb, last[tb]);

    // Full layer stack only: a --layers slice is a debugging aid and cannot
    // match a full-depth reference, so it reports and never claims a pass.
    const bool full = (L == t.lm.cfg.n_layers);
    const bool pass = full && cos >= 0.9999 && rel <= 1e-3 && ta == tb;
    if (!full) {
        fprintf(stderr, "[mm3-lm-probe] (%d of %d layers — comparison is informational)\n", L, t.lm.cfg.n_layers);
    }
    fprintf(stderr, "[mm3-lm-probe] %s\n", pass ? "PROBE OK" : (full ? "PROBE FAIL" : "PROBE PARTIAL"));

    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    mm3_train_lm_free(&t);
    return pass ? 0 : 1;
}

// ─── mm3-retarget ────────────────────────────────────────────────────────────
//
// Rescue dataset tracks longer than MM3's 6:00 cap by excising one repeated section, and write a derived
// dataset.json that mm3-codes and mm3-lm-train both read. See train/mm3-retarget-run.h.
static int cmd_mm3_retarget(int argc, char ** argv) {
    MM3RetargetArgs a;
    for (int i = 1; i < argc; i++) {
        auto next = [&](const char * what) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "ace-train: %s needs a value\n", what); exit(2); }
            return argv[++i];
        };
        if      (!strcmp(argv[i], "--dataset"))          a.dataset         = next("--dataset");
        else if (!strcmp(argv[i], "--out"))              a.out_dir         = next("--out");
        else if (!strcmp(argv[i], "--ffmpeg"))           a.ffmpeg          = next("--ffmpeg");
        else if (!strcmp(argv[i], "--essentia"))         a.essentia        = next("--essentia");
        else if (!strcmp(argv[i], "--vocal-dir"))        a.vocal_dir       = next("--vocal-dir");
        else if (!strcmp(argv[i], "--target"))           a.target          = atof(next("--target"));
        else if (!strcmp(argv[i], "--margin"))           a.margin          = atof(next("--margin"));
        else if (!strcmp(argv[i], "--protect-head"))     a.protect_head    = atof(next("--protect-head"));
        else if (!strcmp(argv[i], "--protect-tail"))     a.protect_tail    = atof(next("--protect-tail"));
        else if (!strcmp(argv[i], "--max-cost"))         a.max_cost        = atof(next("--max-cost"));
        else if (!strcmp(argv[i], "--guard"))            a.guard           = atof(next("--guard"));
        else if (!strcmp(argv[i], "--xfade"))            a.xfade_ms        = atof(next("--xfade"));
        else if (!strcmp(argv[i], "--snippet"))          a.snippet         = atof(next("--snippet"));
        else if (!strcmp(argv[i], "--bpb"))              a.bpb             = atoi(next("--bpb"));
        else if (!strcmp(argv[i], "--phrase"))           a.phrase          = atoi(next("--phrase"));
        else if (!strcmp(argv[i], "--lookback"))         a.lookback        = atoi(next("--lookback"));
        else if (!strcmp(argv[i], "--alts"))             a.alts            = atoi(next("--alts"));
        else if (!strcmp(argv[i], "--dry"))              a.dry             = true;
        else if (!strcmp(argv[i], "--jsonl"))            g_jsonl           = true;
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { print_usage(); return 0; }
        else { fprintf(stderr, "ace-train: unknown option %s\n", argv[i]); return 2; }
    }
    return mm3_retarget_run(a);
}

// One source-guide frame (yue2-guide.h layout, MM3ArOptions::guide): the k
// best semantic ids of an [SV] encoder logits row, best first, with their
// log-softmax over all SV codes. Written next to the argmax that becomes the
// .codes file, so the guide and the plank describe the same frames.
static void mm3_guide_topk(const float * row, int64_t SV, int64_t k, int32_t * ids, float * lp) {
    float mx = row[0];
    for (int64_t v = 1; v < SV; v++) mx = std::max(mx, row[v]);
    double z = 0.0;
    for (int64_t v = 0; v < SV; v++) z += std::exp((double) (row[v] - mx));
    const float lse = mx + (float) std::log(z);
    std::vector<int32_t> order((size_t) SV);
    for (int64_t v = 0; v < SV; v++) order[(size_t) v] = (int32_t) v;
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](int32_t a, int32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
    for (int64_t j = 0; j < k; j++) {
        ids[j] = order[(size_t) j];
        lp[j]  = row[order[(size_t) j]] - lse;
    }
}

// ─── mm3-codes ──────────────────────────────────────────────────────────────
//
// Audio -> RVQ codes, the input side of MM3 LM training. Replaces the WSL
// python exporter (docs/plans/mm3-rvq-support/export_codes_purpleorc.py) whose
// code path this reproduces verbatim; see minimax/mm3-rvq-encode.h for the
// contract and the traps.
//
//   ace-train mm3-codes --dataset <dataset.json> --rvq <mm3-rvq-*.gguf>
//                       --enc <mm3-enc-*.gguf> --out <dir>
//   ace-train mm3-codes --rvq <mm3-rvq-*.gguf> --fixture <file.fix>
//
// Output per song: `<out>/codes/<id>.codes`, int32 [n_frames+1, 8], row 0 the
// DUPLICATED warm-up row the cache format carries and the LM path expects.
static int cmd_mm3_codes(int argc, char ** argv) {
    std::string ds_path, rvq_path, enc_path, out_dir, fixture, ffmpeg = "ffmpeg";
    int         max_duration = 0, guide_k = 0;
    bool        tf32 = false;

    for (int i = 1; i < argc; i++) {
        auto next = [&](const char * what) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "ace-train: %s needs a value\n", what); exit(2); }
            return argv[++i];
        };
        if      (!strcmp(argv[i], "--dataset"))      ds_path      = next("--dataset");
        else if (!strcmp(argv[i], "--rvq"))          rvq_path     = next("--rvq");
        else if (!strcmp(argv[i], "--enc"))          enc_path     = next("--enc");
        else if (!strcmp(argv[i], "--out"))          out_dir      = next("--out");
        else if (!strcmp(argv[i], "--fixture"))      fixture      = next("--fixture");
        else if (!strcmp(argv[i], "--guide-k"))      guide_k      = atoi(next("--guide-k"));
        else if (!strcmp(argv[i], "--ffmpeg"))       ffmpeg       = next("--ffmpeg");
        else if (!strcmp(argv[i], "--max-duration")) max_duration = atoi(next("--max-duration"));
        else if (!strcmp(argv[i], "--tf32"))         tf32         = !strcmp(next("--tf32"), "on");
        else if (!strcmp(argv[i], "--jsonl"))        g_jsonl      = true;
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { print_usage(); return 0; }
        else { fprintf(stderr, "ace-train: unknown option %s\n", argv[i]); return 2; }
    }
    if (rvq_path.empty()) {
        fprintf(stderr, "ace-train mm3-codes: --rvq is required\n");
        return 2;
    }
    // Same reasoning as mm3-encode/mm3-preprocess, and stronger here: these
    // codes are the training corpus itself, computed once and re-read for the
    // life of the dataset. TF32's ~1e-3 is enough to flip a near-tie argmax.
    if (!tf32) {
#ifdef _WIN32
        _putenv_s("NVIDIA_TF32_OVERRIDE", "0");
#else
        setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
#endif
    }

    MM3Rvq      rvq = {};
    std::string err;
    if (!mm3_rvq_load(&rvq, rvq_path.c_str(), &err)) {
        fprintf(stderr, "[mm3-codes] RVQ encoder load failed: %s\n", err.c_str());
        return 1;
    }
    const MM3RvqConfig & rc  = rvq.cfg;
    const int64_t        F   = (int64_t) rc.frames;
    const int64_t        D   = (int64_t) rc.d_model;
    const int64_t        CH  = (int64_t) rc.latent_channels;
    const int64_t        LMX = (int64_t) rc.latent_window_max;
    const int64_t        NAC = (int64_t) rc.n_ac;
    const int64_t        SV  = (int64_t) rc.sem_vocab;

    std::vector<float> wlat((size_t) (LMX * CH));
    std::vector<float> wpool((size_t) (F * LMX));
    std::vector<float> wfeats((size_t) (F * D));
    std::vector<float> wlogits((size_t) (F * SV));

    // Semantic argmax over one window's logits, laid out [F][sem_vocab].
    auto argmax_sem = [&](const float * lg, int64_t f) -> int32_t {
        const float * row = lg + (size_t) (f * SV);
        int64_t       best = 0;
        float         bv = row[0];
        for (int64_t j = 1; j < SV; j++) {
            if (row[j] > bv) { bv = row[j]; best = j; }
        }
        return (int32_t) best;
    };

    // ── fixture mode: the unit rung, no audio and no DAV encoder ──
    if (!fixture.empty()) {
        FILE * ff = hs_fopen(fixture, "rb");
        if (!ff) { fprintf(stderr, "cannot open %s\n", fixture.c_str()); mm3_rvq_free(&rvq); return 1; }
        char     magic[8] = {};
        uint32_t hdr[6]   = {};
        if (fread(magic, 1, 8, ff) != 8 || memcmp(magic, "RVQFIX01", 8) != 0 ||
            fread(hdr, sizeof(uint32_t), 6, ff) != 6) {
            fclose(ff);
            fprintf(stderr, "[mm3-codes] %s is not an RVQFIX01 fixture\n", fixture.c_str());
            mm3_rvq_free(&rvq);
            return 1;
        }
        const int64_t f_lat = hdr[0], f_ch = hdr[1], f_fr = hdr[2], f_d = hdr[3], f_sv = hdr[4], f_nac = hdr[5];
        if (f_lat != LMX || f_ch != CH || f_fr != F || f_d != D || f_sv != SV || f_nac != NAC) {
            fclose(ff);
            fprintf(stderr, "[mm3-codes] fixture shape does not match this checkpoint\n");
            mm3_rvq_free(&rvq);
            return 1;
        }
        std::vector<float>   in_lat((size_t) (f_lat * f_ch)), in_pool((size_t) (f_fr * f_lat));
        std::vector<float>   ref_feats((size_t) (f_fr * f_d)), ref_logits((size_t) (f_fr * f_sv));
        std::vector<int32_t> ref_codes((size_t) (f_fr * (1 + f_nac)));
        const bool okr = fread(in_lat.data(), sizeof(float), in_lat.size(), ff) == in_lat.size()
                      && fread(in_pool.data(), sizeof(float), in_pool.size(), ff) == in_pool.size()
                      && fread(ref_feats.data(), sizeof(float), ref_feats.size(), ff) == ref_feats.size()
                      && fread(ref_logits.data(), sizeof(float), ref_logits.size(), ff) == ref_logits.size()
                      && fread(ref_codes.data(), sizeof(int32_t), ref_codes.size(), ff) == ref_codes.size();
        fclose(ff);
        if (!okr) { fprintf(stderr, "[mm3-codes] short read on fixture\n"); mm3_rvq_free(&rvq); return 1; }

        // The fixture stores latents as [n_lat, 128] (torch order); the graph
        // wants [128][n_lat] channel-major, which is also the DAV output order.
        std::vector<float> lat_cm((size_t) (LMX * CH));
        for (int64_t t = 0; t < LMX; t++) {
            for (int64_t c = 0; c < CH; c++) {
                lat_cm[(size_t) (c * LMX + t)] = in_lat[(size_t) (t * CH + c)];
            }
        }
        if (!mm3_rvq_encode_window(&rvq, lat_cm.data(), in_pool.data(), wfeats.data(), wlogits.data(), &err)) {
            fprintf(stderr, "[mm3-codes] fixture encode failed: %s\n", err.c_str());
            mm3_rvq_free(&rvq);
            return 1;
        }

        auto stats = [](const float * a, const float * b, size_t n, const char * what) -> double {
            double sd = 0, sr = 0, amax = 0, dot = 0, na = 0, nb = 0;
            for (size_t i = 0; i < n; i++) {
                const double x = a[i], y = b[i], d = y - x;
                sd += d * d; sr += x * x; dot += x * y; na += x * x; nb += y * y;
                if (std::abs(d) > amax) amax = std::abs(d);
            }
            const double cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
            fprintf(stderr, "[mm3-codes] %-11s cos=%.9f rel-RMSE=%.3e max-abs=%.4e\n", what, cos,
                    std::sqrt(sd / (sr + 1e-30)), amax);
            return cos;
        };
        const double cos_f = stats(ref_feats.data(), wfeats.data(), ref_feats.size(), "feats");
        const double cos_l = stats(ref_logits.data(), wlogits.data(), ref_logits.size(), "sem_logits");

        std::vector<int32_t> sem((size_t) F);
        for (int64_t i = 0; i < F; i++) {
            sem[(size_t) i] = argmax_sem(wlogits.data(), i);
        }
        std::vector<int32_t> ac((size_t) (F * NAC), 0);
        if (!mm3_rvq_depth_greedy(&rvq, wfeats.data(), sem.data(), F, ac.data(), &err)) {
            fprintf(stderr, "[mm3-codes] fixture depth failed: %s\n", err.c_str());
            mm3_rvq_free(&rvq);
            return 1;
        }

        // Semantic mismatches are split by ARGMAX MARGIN: a flip where the top
        // two reference logits are within noise is arithmetic order, not a port
        // bug, and reporting them together would hide the one that matters.
        // 0.05 is the fixture's own reported p05.
        int64_t sem_bad = 0, sem_bad_tight = 0, ac_bad = 0;
        for (int64_t i = 0; i < F; i++) {
            const float * row = ref_logits.data() + (size_t) (i * f_sv);
            if (sem[(size_t) i] != ref_codes[(size_t) (i * (1 + NAC))]) {
                float b0 = -1e30f, b1 = -1e30f;
                for (int64_t j = 0; j < f_sv; j++) {
                    if (row[j] > b0) { b1 = b0; b0 = row[j]; }
                    else if (row[j] > b1) { b1 = row[j]; }
                }
                sem_bad++;
                if (b0 - b1 < 0.05f) sem_bad_tight++;
            }
            for (int64_t k = 0; k < NAC; k++) {
                if (ac[(size_t) (i * NAC + k)] != ref_codes[(size_t) (i * (1 + NAC) + 1 + k)]) {
                    ac_bad++;
                }
            }
        }
        fprintf(stderr, "[mm3-codes] semantic codes: %lld/%lld differ (%lld of them at margin < 0.05)\n",
                (long long) sem_bad, (long long) F, (long long) sem_bad_tight);
        fprintf(stderr, "[mm3-codes] acoustic codes: %lld/%lld differ\n", (long long) ac_bad,
                (long long) (F * NAC));

        // The bar: the graph must be right, which shows up in the CONTINUOUS
        // outputs. Code flips at tiny margins are tolerated; anything else is
        // not. Acoustic codes cascade, so one early flip shows up here as many
        // — they are reported but not gated on, for exactly that reason.
        const bool pass = cos_f >= 0.9999 && cos_l >= 0.9999 && (sem_bad - sem_bad_tight) == 0;
        fprintf(stderr, "[mm3-codes] FIXTURE %s\n", pass ? "OK" : "FAIL");
        mm3_rvq_free(&rvq);
        return pass ? 0 : 1;
    }

    // ── dataset mode ──
    if (ds_path.empty() || enc_path.empty() || out_dir.empty()) {
        fprintf(stderr, "ace-train mm3-codes: --dataset, --enc and --out are required (or use --fixture)\n");
        mm3_rvq_free(&rvq);
        return 2;
    }

    FILE * df = hs_fopen(ds_path, "rb");
    if (!df) { fprintf(stderr, "cannot open %s\n", ds_path.c_str()); mm3_rvq_free(&rvq); return 1; }
    fseek(df, 0, SEEK_END);
    const long dsz = ftell(df);
    fseek(df, 0, SEEK_SET);
    std::string dbuf((size_t) dsz, '\0');
    const bool  dread = fread(&dbuf[0], 1, (size_t) dsz, df) == (size_t) dsz;
    fclose(df);
    if (!dread) { fprintf(stderr, "short read on %s\n", ds_path.c_str()); mm3_rvq_free(&rvq); return 1; }

    yyjson_doc * doc = yyjson_read(dbuf.c_str(), dbuf.size(), 0);
    if (!doc) { fprintf(stderr, "%s is not valid JSON\n", ds_path.c_str()); mm3_rvq_free(&rvq); return 1; }
    yyjson_val * root    = yyjson_doc_get_root(doc);
    yyjson_val * samples = yyjson_obj_get(root, "samples");
    if (!samples || !yyjson_is_arr(samples)) {
        yyjson_doc_free(doc);
        fprintf(stderr, "%s has no `samples` array\n", ds_path.c_str());
        mm3_rvq_free(&rvq);
        return 1;
    }
    auto jstr = [](yyjson_val * o, const char * k) -> std::string {
        yyjson_val * v = yyjson_obj_get(o, k);
        return (v && yyjson_is_str(v)) ? std::string(yyjson_get_str(v)) : std::string();
    };

    if (!pm_mkdir_p(out_dir) || !pm_mkdir_p(out_dir + "/codes")) {
        yyjson_doc_free(doc);
        fprintf(stderr, "cannot create %s\n", out_dir.c_str());
        mm3_rvq_free(&rvq);
        return 1;
    }

    MM3Enc enc = {};
    if (!mm3_enc_load(&enc, enc_path.c_str(), &err)) {
        yyjson_doc_free(doc);
        fprintf(stderr, "[mm3-codes] DAV encoder load failed: %s\n", err.c_str());
        mm3_rvq_free(&rvq);
        return 1;
    }
    const int64_t SR = (int64_t) enc.cfg.sampling_rate;
    if ((int64_t) enc.cfg.latent_channels != CH) {
        fprintf(stderr, "[mm3-codes] DAV latent_channels %u != RVQ latent_channels %lld\n",
                enc.cfg.latent_channels, (long long) CH);
        yyjson_doc_free(doc);
        mm3_enc_free(&enc);
        mm3_rvq_free(&rvq);
        return 1;
    }

    const std::string tmp_wav = out_dir + "/_mm3_codes_tmp.wav";
    size_t            idx = 0, ok_n = 0, fail_n = 0, missing_n = 0;
    const size_t      n_samples = yyjson_arr_size(samples);

    yyjson_val *    s2;
    yyjson_arr_iter it = yyjson_arr_iter_with(samples);
    while ((s2 = yyjson_arr_iter_next(&it))) {
        idx++;
        const std::string id       = jstr(s2, "id");
        const std::string filename = jstr(s2, "filename");
        const std::string audio    = pm_resolve_audio(jstr(s2, "audio_path"), ds_path);
        if (audio.empty()) {
            fprintf(stderr, "[mm3-codes] %zu/%zu SKIP %s: no audio_path\n", idx, n_samples, filename.c_str());
            fail_n++;
            continue;
        }
        if (!pm_file_exists(audio)) {
            fprintf(stderr, "[mm3-codes] %zu/%zu FAIL %s: audio file not found: %s\n", idx, n_samples,
                    filename.c_str(), audio.c_str());
            fail_n++;
            missing_n++;
            continue;
        }

        const auto t_dec0 = std::chrono::steady_clock::now();

        // --ffmpeg none: the caller already wrote a stereo WAV at the encoder's
        // rate, and it is read as it stands.
        const bool        direct = ffmpeg == "none";
        const std::string wav_in = direct ? audio : tmp_wav;
        if (!direct) {
            char cmd[4096];
            if (max_duration > 0) {
                snprintf(cmd, sizeof(cmd),
                         "\"%s\" -y -v error -i \"%s\" -ac 2 -ar %lld -t %d -c:a pcm_f32le -f wav \"%s\"",
                         ffmpeg.c_str(), audio.c_str(), (long long) SR, max_duration, tmp_wav.c_str());
            } else {
                snprintf(cmd, sizeof(cmd),
                         "\"%s\" -y -v error -i \"%s\" -ac 2 -ar %lld -c:a pcm_f32le -f wav \"%s\"",
                         ffmpeg.c_str(), audio.c_str(), (long long) SR, tmp_wav.c_str());
            }
#ifdef _WIN32
            const std::string wrapped = "\"" + std::string(cmd) + "\"";
            const int         rcode   = hs_system(wrapped);
#else
            const int rcode = hs_system(cmd);
#endif
            if (rcode != 0 || !pm_file_exists(tmp_wav)) {
                fprintf(stderr, "[mm3-codes] %zu/%zu FAIL %s: ffmpeg exit %d\n", idx, n_samples,
                        filename.c_str(), rcode);
                fail_n++;
                continue;
            }
        }

        // PLANAR reader — see the long note in cmd_mm3_preprocess about what
        // the interleaved one silently did to five LoRA runs.
        FILE * wf = hs_fopen(wav_in, "rb");
        if (!wf) { fprintf(stderr, "[mm3-codes] cannot reopen temp wav\n"); fail_n++; continue; }
        fseek(wf, 0, SEEK_END);
        const long wsz = ftell(wf);
        fseek(wf, 0, SEEK_SET);
        std::vector<uint8_t> wbuf((size_t) wsz);
        const bool           wread = fread(wbuf.data(), 1, (size_t) wsz, wf) == (size_t) wsz;
        fclose(wf);
        int     T = 0, got_sr = 0;
        float * planar = wread ? audio_io_read_wav_buf(wbuf.data(), wbuf.size(), &T, &got_sr) : nullptr;
        if (!planar || T <= 0 || got_sr != (int) SR) {
            fprintf(stderr, "[mm3-codes] %zu/%zu FAIL %s: %s\n", idx, n_samples, filename.c_str(),
                    direct ? "not a stereo WAV at the encoder rate (--ffmpeg none reads it as is)" : "cannot decode transcode");
            free(planar);
            fail_n++;
            continue;
        }

        const auto t_enc0 = std::chrono::steady_clock::now();
        const float *      chans[2] = { planar, planar + T };
        std::vector<float> lat;
        int64_t            L = 0;
        const bool         encoded = mm3_enc_encode(&enc, chans, (int64_t) T, &lat, &L, &err);
        free(planar);
        if (!encoded) {
            fprintf(stderr, "[mm3-codes] %zu/%zu FAIL %s: %s\n", idx, n_samples, filename.c_str(), err.c_str());
            fail_n++;
            continue;
        }

        // n_frames comes from SAMPLES, not from L: the reference derives the
        // frame count from the waveform (samples * 25 // 44100) and then shrinks
        // it until the windowing fits the latents it actually got.
        int64_t n_frames = (int64_t) T * 25 / SR;
        // `starts` is computed ONCE at the original n_frames and then indexed as
        // n_frames shrinks — the reference does exactly this, and recomputing it
        // inside the loop would move the boundaries.
        std::vector<int64_t> starts = mm3_rvq_frame_starts(rc, n_frames);
        while (n_frames > 0 && starts[(size_t) n_frames] > L) {
            n_frames--;
        }
        if (n_frames < F) {
            fprintf(stderr, "[mm3-codes] %zu/%zu SKIP %s: %lld frames < one %lld-frame window\n", idx,
                    n_samples, filename.c_str(), (long long) n_frames, (long long) F);
            fail_n++;
            continue;
        }
        starts.resize((size_t) n_frames + 1);

        std::vector<int64_t> win;
        for (int64_t t0 = 0; t0 <= n_frames - F; t0 += F) {
            win.push_back(t0);
        }
        if (win.back() != n_frames - F) {
            win.push_back(n_frames - F);   // flush against the end
        }

        std::vector<float>   feats((size_t) (n_frames * D));
        std::vector<int32_t> sem((size_t) n_frames, 0);
        std::vector<char>    done((size_t) n_frames, 0);
        bool                 song_ok = true;
        const int64_t        GK = std::min<int64_t>(guide_k, SV);
        Yue2Guide            guide;
        if (GK > 0) {
            guide.T = n_frames;
            guide.K = GK;
            guide.ids.resize((size_t) (n_frames * GK));
            guide.lp.resize((size_t) (n_frames * GK));
        }

        for (size_t wi = 0; wi < win.size() && song_ok; wi++) {
            const int64_t        t0   = win[wi];
            const int64_t        base = starts[(size_t) t0];
            std::vector<int64_t> bounds((size_t) F + 1);
            for (int64_t j = 0; j <= F; j++) {
                bounds[(size_t) j] = starts[(size_t) (t0 + j)] - base;
            }
            const int64_t n_lat = bounds[(size_t) F];
            if (n_lat > LMX || base + n_lat > L) {
                fprintf(stderr, "[mm3-codes] %s: window at %lld spans %lld latents (max %lld, have %lld)\n",
                        filename.c_str(), (long long) t0, (long long) n_lat, (long long) LMX,
                        (long long) (L - base));
                song_ok = false;
                break;
            }
            // Zero-padded [CH][LMX], copied straight out of the DAV output's own
            // [CH][L] channel-major layout.
            std::fill(wlat.begin(), wlat.end(), 0.0f);
            for (int64_t c = 0; c < CH; c++) {
                memcpy(&wlat[(size_t) (c * LMX)], &lat[(size_t) (c * L + base)],
                       (size_t) n_lat * sizeof(float));
            }
            mm3_rvq_pool_matrix(rc, bounds.data(), wpool.data());

            if (!mm3_rvq_encode_window(&rvq, wlat.data(), wpool.data(), wfeats.data(), wlogits.data(), &err)) {
                fprintf(stderr, "[mm3-codes] %s: %s\n", filename.c_str(), err.c_str());
                song_ok = false;
                break;
            }
            // FIRST WINS (design note 5): only the tail window overlaps, and the
            // earlier window's codes stand.
            for (int64_t j = 0; j < F; j++) {
                const int64_t t = t0 + j;
                if (done[(size_t) t]) {
                    continue;
                }
                memcpy(&feats[(size_t) (t * D)], &wfeats[(size_t) (j * D)], (size_t) D * sizeof(float));
                sem[(size_t) t]  = argmax_sem(wlogits.data(), j);
                done[(size_t) t] = 1;
                if (GK > 0) {
                    mm3_guide_topk(wlogits.data() + (size_t) (j * SV), SV, GK, &guide.ids[(size_t) (t * GK)],
                                   &guide.lp[(size_t) (t * GK)]);
                }
            }
        }
        if (!song_ok) { fail_n++; continue; }

        // Depth decode every frame at once (batched, not per window): the
        // acoustic chain depends only on (feats, sem) per frame, so batching
        // turns 7 x n_windows tiny computes into 7 x n_batches.
        std::vector<int32_t> ac((size_t) (n_frames * NAC), 0);
        const int64_t        BATCH = 1024;
        for (int64_t b0 = 0; b0 < n_frames && song_ok; b0 += BATCH) {
            const int64_t nb = std::min<int64_t>(BATCH, n_frames - b0);
            if (!mm3_rvq_depth_greedy(&rvq, &feats[(size_t) (b0 * D)], &sem[(size_t) b0], nb,
                                      &ac[(size_t) (b0 * NAC)], &err)) {
                fprintf(stderr, "[mm3-codes] %s: depth %s\n", filename.c_str(), err.c_str());
                song_ok = false;
            }
        }
        if (!song_ok) { fail_n++; continue; }

        // int32 [n_frames+1, 8], row 0 duplicating frame 0 — the cache format's
        // un-emitted warm-up row.
        std::vector<int32_t> rows((size_t) ((n_frames + 1) * 8));
        for (int64_t t = 0; t < n_frames; t++) {
            int32_t * dst = &rows[(size_t) ((t + 1) * 8)];
            dst[0] = sem[(size_t) t];
            for (int64_t k = 0; k < NAC; k++) {
                dst[1 + k] = ac[(size_t) (t * NAC + k)];
            }
        }
        memcpy(&rows[0], &rows[8], 8 * sizeof(int32_t));

        const std::string stem = id.empty() ? std::to_string(idx) : id;
        const std::string cp   = out_dir + "/codes/" + stem + ".codes";
        FILE *            cf   = hs_fopen(cp, "wb");
        if (!cf) { fprintf(stderr, "[mm3-codes] cannot write %s\n", cp.c_str()); fail_n++; continue; }
        fwrite(rows.data(), sizeof(int32_t), rows.size(), cf);
        fclose(cf);
        if (GK > 0 && !yue2_guide_write(out_dir + "/codes/" + stem + ".guide", guide, &err)) {
            fprintf(stderr, "[mm3-codes] %s\n", err.c_str());
            fail_n++;
            continue;
        }
        ok_n++;
        fprintf(stderr, "[mm3-codes] %zu/%zu %s  %lld frames -> %s\n", idx, n_samples, stem.c_str(),
                (long long) n_frames, cp.c_str());
        const auto t_end = std::chrono::steady_clock::now();
        fprintf(stderr, "[mm3-codes] %zu/%zu OK %s: decode %lld ms, encode %lld ms\n", idx, n_samples,
                stem.c_str(),
                (long long) std::chrono::duration_cast<std::chrono::milliseconds>(t_enc0 - t_dec0).count(),
                (long long) std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_enc0).count());
        jl("{\"type\":\"progress\",\"completed\":%zu,\"total\":%zu,\"failed\":%zu,\"phase\":\"codes\"}",
           idx, n_samples, fail_n);
    }

    yyjson_doc_free(doc);
    remove(tmp_wav.c_str());

    // codes.json — the same informational sidecar the python exporter writes,
    // so a cache produced here is indistinguishable downstream. Nothing reads
    // it to decode (mm3-condition --codes takes the .codes files directly); it
    // exists so a cache can say which encoder made it.
    {
        yyjson_mut_doc * cdoc = yyjson_mut_doc_new(NULL);
        yyjson_mut_val * croot = yyjson_mut_obj(cdoc);
        yyjson_mut_doc_set_root(cdoc, croot);
        yyjson_mut_obj_add_str(cdoc, croot, "kind", "mm3_forced_codes");
        yyjson_mut_obj_add_strcpy(cdoc, croot, "encoder", rvq_path.c_str());
        yyjson_mut_obj_add_strcpy(cdoc, croot, "dav", enc_path.c_str());
        yyjson_mut_obj_add_str(cdoc, croot, "producer", "ace-train mm3-codes");
        yyjson_mut_obj_add_uint(cdoc, croot, "tracks", (uint64_t) ok_n);
        yyjson_mut_obj_add_bool(cdoc, croot, "warmup_row", true);
        yyjson_mut_obj_add_str(cdoc, croot, "columns", "semantic,acoustic1..7");
        yyjson_mut_obj_add_str(cdoc, croot, "windowing", "their stitched frame_latent_starts");
        const std::string cjp = out_dir + "/codes/codes.json";
        yyjson_mut_write_file(cjp.c_str(), cdoc, YYJSON_WRITE_PRETTY, NULL, NULL);
        yyjson_mut_doc_free(cdoc);
    }

    mm3_enc_free(&enc);
    mm3_rvq_free(&rvq);
    fprintf(stderr, "[mm3-codes] done: %zu ok, %zu failed\n", ok_n, fail_n);
    if (ok_n == 0 && missing_n == fail_n && fail_n > 0) {
        // The job card shows only this line, so say why rather than send the
        // user digging through train-console.log.
        jl("{\"type\":\"fatal\",\"message\":\"every track failed to encode: no audio file found at the "
           "paths in dataset.json or beside it. Rebuild the dataset if its audio moved.\"}");
    } else if (ok_n == 0 && fail_n > 0) {
        jl("{\"type\":\"fatal\",\"message\":\"every track failed to encode\"}");
    } else {
        jl("{\"type\":\"done\",\"ok\":%zu,\"failed\":%zu}", ok_n, fail_n);
    }
    return (ok_n == 0 && fail_n > 0) ? 1 : 0;
}

// ─── mm3-preprocess ─────────────────────────────────────────────────────────
//
// Training path step 3a: dataset -> flow-DiT TARGET latents, one file per song.
//
//   ace-train mm3-preprocess --dataset <dataset.json> --enc <mm3-enc-*.gguf>
//                            --out <dir> [--ffmpeg <path>] [--max-duration <s>]
//
// Consumes the EXISTING Training Studio dataset format unchanged — the same
// dataset.json + `<stem>.txt` sidecars the ACE path uses. MM3 needs only three
// fields per sample (audio, caption, lyrics); duration comes from the audio.
// Caption and lyrics are copied into the manifest for step 3b (the AR
// conditioning rollout), which is the other half of a preprocessed sample.
//
// Audio goes through ffmpeg at **44100 Hz**, not the ACE path's 48000: the DAV
// hop is 512 samples and 44100/512 = 86.1328125 Hz is the latent rate the flow
// DiT and the condition resampler are both built around. Resampling in ffmpeg
// rather than in-engine keeps the one high-quality resampler we already depend
// on, and means read_wav_buf can take the result verbatim.
static int cmd_mm3_preprocess(int argc, char ** argv) {
    std::string ds_path, enc_path, out_dir, ffmpeg = "ffmpeg";
    int         max_duration = 0;
    bool        tf32         = false;

    for (int i = 1; i < argc; i++) {
        auto next = [&](const char * what) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "ace-train: %s needs a value\n", what); exit(2); }
            return argv[++i];
        };
        if      (!strcmp(argv[i], "--dataset"))      ds_path      = next("--dataset");
        else if (!strcmp(argv[i], "--enc"))          enc_path     = next("--enc");
        else if (!strcmp(argv[i], "--out"))          out_dir      = next("--out");
        else if (!strcmp(argv[i], "--ffmpeg"))       ffmpeg       = next("--ffmpeg");
        else if (!strcmp(argv[i], "--max-duration")) max_duration = atoi(next("--max-duration"));
        else if (!strcmp(argv[i], "--tf32"))         tf32         = !strcmp(next("--tf32"), "on");
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { print_usage(); return 0; }
        else { fprintf(stderr, "ace-train: unknown option %s\n", argv[i]); return 2; }
    }
    if (ds_path.empty() || enc_path.empty() || out_dir.empty()) {
        fprintf(stderr, "ace-train mm3-preprocess: --dataset, --enc and --out are required\n");
        return 2;
    }
    // Same reasoning as mm3-encode: these are training targets, computed once
    // and re-read for hundreds of epochs. See cmd_mm3_encode for the numbers.
    if (!tf32) {
#ifdef _WIN32
        _putenv_s("NVIDIA_TF32_OVERRIDE", "0");
#else
        setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
#endif
    }

    // ── read dataset.json ──
    FILE * df = hs_fopen(ds_path, "rb");
    if (!df) { fprintf(stderr, "cannot open %s\n", ds_path.c_str()); return 1; }
    fseek(df, 0, SEEK_END);
    const long dsz = ftell(df);
    fseek(df, 0, SEEK_SET);
    std::string dbuf((size_t) dsz, '\0');
    if (fread(&dbuf[0], 1, (size_t) dsz, df) != (size_t) dsz) {
        fclose(df); fprintf(stderr, "short read on %s\n", ds_path.c_str()); return 1;
    }
    fclose(df);

    yyjson_doc * doc = yyjson_read(dbuf.c_str(), dbuf.size(), 0);
    if (!doc) { fprintf(stderr, "%s is not valid JSON\n", ds_path.c_str()); return 1; }
    yyjson_val * root    = yyjson_doc_get_root(doc);
    yyjson_val * samples = yyjson_obj_get(root, "samples");
    if (!samples || !yyjson_is_arr(samples)) {
        yyjson_doc_free(doc);
        fprintf(stderr, "%s has no `samples` array\n", ds_path.c_str());
        return 1;
    }
    auto jstr = [](yyjson_val * o, const char * k) -> std::string {
        yyjson_val * v = yyjson_obj_get(o, k);
        return (v && yyjson_is_str(v)) ? std::string(yyjson_get_str(v)) : std::string();
    };
    auto jnum = [](yyjson_val * o, const char * k) -> double {
        yyjson_val * v = yyjson_obj_get(o, k);
        return (v && yyjson_is_num(v)) ? yyjson_get_num(v) : 0.0;
    };

    if (!pm_mkdir_p(out_dir) || !pm_mkdir_p(out_dir + "/latents")) {
        yyjson_doc_free(doc);
        fprintf(stderr, "cannot create %s\n", out_dir.c_str());
        return 1;
    }

    MM3Enc      enc = {};
    std::string err;
    if (!mm3_enc_load(&enc, enc_path.c_str(), &err)) {
        yyjson_doc_free(doc);
        fprintf(stderr, "[mm3-preprocess] encoder load failed: %s\n", err.c_str());
        return 1;
    }
    const int64_t hop = (int64_t) enc.cfg.total_downsample;
    const int64_t SR  = (int64_t) enc.cfg.sampling_rate;

    yyjson_mut_doc * mdoc = yyjson_mut_doc_new(NULL);
    yyjson_mut_val * mroot = yyjson_mut_obj(mdoc);
    yyjson_mut_doc_set_root(mdoc, mroot);
    yyjson_mut_obj_add_str(mdoc, mroot, "kind", "mm3_preprocess");
    yyjson_mut_obj_add_int(mdoc, mroot, "version", 1);
    yyjson_mut_obj_add_uint(mdoc, mroot, "sample_rate", (uint64_t) SR);
    yyjson_mut_obj_add_uint(mdoc, mroot, "hop", (uint64_t) hop);
    yyjson_mut_obj_add_uint(mdoc, mroot, "latent_channels", enc.cfg.latent_channels);
    yyjson_mut_obj_add_real(mdoc, mroot, "latent_rate_hz", (double) SR / (double) hop);
    yyjson_mut_obj_add_strcpy(mdoc, mroot, "dataset", ds_path.c_str());
    yyjson_mut_val * marr = yyjson_mut_arr(mdoc);
    yyjson_mut_obj_add_val(mdoc, mroot, "samples", marr);

    const std::string tmp_wav = out_dir + "/_mm3_tmp.wav";
    size_t            idx = 0, ok_n = 0, fail_n = 0;
    double            total_sec = 0.0;
    const size_t      n_samples = yyjson_arr_size(samples);

    yyjson_val * s;
    yyjson_arr_iter it = yyjson_arr_iter_with(samples);
    while ((s = yyjson_arr_iter_next(&it))) {
        idx++;
        const std::string id       = jstr(s, "id");
        const std::string filename = jstr(s, "filename");
        const std::string audio    = pm_resolve_audio(jstr(s, "audio_path"), ds_path);
        if (audio.empty()) {
            fprintf(stderr, "[mm3-preprocess] %zu/%zu SKIP %s: no audio_path\n", idx, n_samples, filename.c_str());
            fail_n++;
            continue;
        }

        char cmd[4096];
        if (max_duration > 0) {
            snprintf(cmd, sizeof(cmd),
                     "\"%s\" -y -v error -i \"%s\" -ac 2 -ar %lld -t %d -c:a pcm_f32le -f wav \"%s\"",
                     ffmpeg.c_str(), audio.c_str(), (long long) SR, max_duration, tmp_wav.c_str());
        } else {
            snprintf(cmd, sizeof(cmd),
                     "\"%s\" -y -v error -i \"%s\" -ac 2 -ar %lld -c:a pcm_f32le -f wav \"%s\"",
                     ffmpeg.c_str(), audio.c_str(), (long long) SR, tmp_wav.c_str());
        }
#ifdef _WIN32
        const std::string wrapped = "\"" + std::string(cmd) + "\"";  // cmd.exe strips the outer pair
        const int         rc      = hs_system(wrapped);
#else
        const int rc = hs_system(cmd);
#endif
        if (rc != 0 || !pm_file_exists(tmp_wav)) {
            fprintf(stderr, "[mm3-preprocess] %zu/%zu FAIL %s: ffmpeg exit %d\n", idx, n_samples,
                    filename.c_str(), rc);
            fail_n++;
            continue;
        }

        // Read the transcode back. It is already 44.1 kHz stereo f32, so there
        // is no in-engine resample.
        //
        // USE audio_io_read_wav_buf, NOT read_wav_buf. The raw reader returns
        // INTERLEAVED [T,2] (see the header comment in wav.h); the encoder
        // wants PLANAR [L:T][R:T]. This call site used to take the raw reader's
        // output and slice it as { p, p + T }, which silently made "left" the
        // FIRST HALF of the song with L and R alternating, and "right" the
        // second half. Because L ~= R in most music, alternating them
        // duplicates every sample -- an exact 2x time stretch, exactly one
        // octave down. Every cached training target was the song in slow
        // motion, and five LoRA runs learned to produce slow motion.
        //
        // Nothing caught it for a day because T is PER-CHANNEL frames, so
        // latent_frames / duration still came out at exactly 86.1328 Hz and
        // every arithmetic check passed. The DAV encoder's own parity gate
        // passed too -- it is fed encode_ref.py's dump, which really is planar.
        // The encoder was never wrong; only this wiring into it was.
        //
        // Judge preprocessing by DECODING A TARGET AND LISTENING TO IT. That
        // found this in one listen after metadata checks found nothing.
        FILE * wf = hs_fopen(tmp_wav, "rb");
        if (!wf) { fprintf(stderr, "[mm3-preprocess] cannot reopen temp wav\n"); fail_n++; continue; }
        fseek(wf, 0, SEEK_END);
        const long wsz = ftell(wf);
        fseek(wf, 0, SEEK_SET);
        std::vector<uint8_t> wbuf((size_t) wsz);
        const bool           wread = fread(wbuf.data(), 1, (size_t) wsz, wf) == (size_t) wsz;
        fclose(wf);
        int      T = 0, got_sr = 0;
        float *  planar = wread ? audio_io_read_wav_buf(wbuf.data(), wbuf.size(), &T, &got_sr) : nullptr;
        if (!planar || T <= 0) {
            fprintf(stderr, "[mm3-preprocess] %zu/%zu FAIL %s: cannot decode transcode\n", idx, n_samples,
                    filename.c_str());
            free(planar);
            fail_n++;
            continue;
        }
        if (got_sr != (int) SR) {
            fprintf(stderr, "[mm3-preprocess] %zu/%zu FAIL %s: ffmpeg produced %d Hz, wanted %lld\n", idx,
                    n_samples, filename.c_str(), got_sr, (long long) SR);
            free(planar);
            fail_n++;
            continue;
        }

        const float * chans[2] = { planar, planar + T };
        std::vector<float> lat;
        int64_t            L = 0;
        if (!mm3_enc_encode(&enc, chans, (int64_t) T, &lat, &L, &err)) {
            fprintf(stderr, "[mm3-preprocess] %zu/%zu FAIL %s: %s\n", idx, n_samples, filename.c_str(),
                    err.c_str());
            free(planar);
            fail_n++;
            continue;
        }
        free(planar);

        const std::string stem = id.empty() ? std::to_string(idx) : id;
        const std::string lp   = out_dir + "/latents/" + stem + ".f32";
        FILE *            lf   = hs_fopen(lp, "wb");
        if (!lf) { fprintf(stderr, "[mm3-preprocess] cannot write %s\n", lp.c_str()); fail_n++; continue; }
        fwrite(lat.data(), sizeof(float), lat.size(), lf);
        fclose(lf);

        const double secs = (double) T / (double) SR;
        total_sec += secs;
        ok_n++;

        yyjson_mut_val * m = yyjson_mut_obj(mdoc);
        yyjson_mut_obj_add_strcpy(mdoc, m, "id", stem.c_str());
        yyjson_mut_obj_add_strcpy(mdoc, m, "filename", filename.c_str());
        yyjson_mut_obj_add_strcpy(mdoc, m, "latents", ("latents/" + stem + ".f32").c_str());
        yyjson_mut_obj_add_int(mdoc, m, "latent_frames", (int64_t) L);
        yyjson_mut_obj_add_int(mdoc, m, "n_samples", (int64_t) T);
        yyjson_mut_obj_add_real(mdoc, m, "duration_sec", secs);
        // Carried for step 3b (the AR conditioning rollout), so that stage does
        // not have to re-open the dataset or re-resolve sidecars.
        yyjson_mut_obj_add_strcpy(mdoc, m, "caption", jstr(s, "caption").c_str());
        yyjson_mut_obj_add_strcpy(mdoc, m, "lyrics", jstr(s, "lyrics").c_str());
        yyjson_mut_obj_add_real(mdoc, m, "bpm", jnum(s, "bpm"));
        yyjson_mut_obj_add_strcpy(mdoc, m, "keyscale", jstr(s, "keyscale").c_str());
        yyjson_mut_obj_add_strcpy(mdoc, m, "timesignature", jstr(s, "timesignature").c_str());
        yyjson_mut_arr_append(marr, m);

        fprintf(stderr, "[mm3-preprocess] %zu/%zu ok %-44s %6.1fs -> [%u, %lld]\n", idx, n_samples,
                filename.c_str(), secs, enc.cfg.latent_channels, (long long) L);
    }

    hs_remove(tmp_wav);
    yyjson_doc_free(doc);
    mm3_enc_free(&enc);

    yyjson_mut_obj_add_uint(mdoc, mroot, "n_ok", (uint64_t) ok_n);
    yyjson_mut_obj_add_uint(mdoc, mroot, "n_failed", (uint64_t) fail_n);
    yyjson_mut_obj_add_real(mdoc, mroot, "total_audio_sec", total_sec);

    const std::string mpath = out_dir + "/mm3_preprocess.json";
    size_t            mlen  = 0;
    char *            mjson = yyjson_mut_write(mdoc, YYJSON_WRITE_PRETTY, &mlen);
    int               rc    = 0;
    if (mjson) {
        FILE * mf = hs_fopen(mpath, "wb");
        if (mf) { fwrite(mjson, 1, mlen, mf); fclose(mf); }
        else    { fprintf(stderr, "cannot write %s\n", mpath.c_str()); rc = 1; }
        free(mjson);
    } else {
        rc = 1;
    }
    yyjson_mut_doc_free(mdoc);

    fprintf(stderr, "[mm3-preprocess] done: %zu ok, %zu failed, %.1f min of audio -> %s\n", ok_n, fail_n,
            total_sec / 60.0, mpath.c_str());
    return (fail_n && !ok_n) ? 1 : rc;
}

// ─── mm3-condition ──────────────────────────────────────────────────────────
//
// Training path step 3b: the flow DiT's CONDITIONING, cached per song.
//
//   ace-train mm3-condition --manifest <mm3_preprocess.json> --models <dir>
//                           --captions <dataset dir> [--seed N] [--dit-quant Q]
//
// Per song: caption + lyrics -> AR rollout (LM + depth decoder) -> frame_hiddens
// -> condition encoder -> condition, stored f16 beside the latents.
//
// ── The thing to understand before trusting this output ─────────────────────
//
// The rollout is SAMPLED FROM THE CAPTION. It is not, and cannot be, derived
// from the training audio: MiniMax ships no audio->code encoder, so there are no
// ground-truth codes for a real song and the conditioning cannot be
// teacher-forced (see docs/plans/2026-08-14-mm3-training-feasibility.md). The
// conditioning therefore matches the target only in caption, lyrics and
// duration — never in musical content. That is a property of the release, not a
// shortcut here, and it is why the DiT can learn the target's timbre/production
// marginal but not its note content.
//
// ── Why the DiT is loaded at a tiny quant ───────────────────────────────────
//
// mm3_load_parts' `rest` covers cond+dit+voc, and only `cond` is used here. The
// DiT is dead weight, so its role is pointed at the smallest quant on disk:
// f16 is 4.8 GB against Q2_K's 0.83 GB, and at f16 the LM (17 GB) + depth +
// DiT + KV (288 kB/position, ~2 GB at 6990 frames) + compute headroom does not
// fit the card alongside a desktop. Nothing here ever executes a DiT graph.
// Load a teacher-forcing code stream: int32 little-endian, [n_iter, 8], one row
// per AR ITERATION with columns [semantic, acoustic1..7].
//
// Row 0 is the WARM-UP iteration: it is fed back into the LM but emits no audio,
// so the file carries one more row than there are frames (audio frame j pairs
// with row j+1). That is the reference's own indexing, and getting it wrong
// degrades conditioning parity 49x while passing every per-module check — see
// trap 4 and the off-by-one note in mm3-ar-loop.h.
static bool load_forced_codes(const std::string & path, int64_t NC, std::vector<int32_t> & sem,
                              std::vector<int32_t> & ac, int64_t * n_iter, std::string * err) {
    FILE * f = hs_fopen(path, "rb");
    if (!f) { *err = "cannot open " + path; return false; }
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    const int64_t stride = NC + 1;
    if (sz <= 0 || (size_t) sz % (sizeof(int32_t) * (size_t) stride) != 0) {
        fclose(f);
        *err = path + ": size " + std::to_string(sz) + " is not a multiple of " + std::to_string(stride) +
               " int32 columns";
        return false;
    }
    std::vector<int32_t> raw((size_t) sz / sizeof(int32_t));
    const bool           ok = fread(raw.data(), 1, (size_t) sz, f) == (size_t) sz;
    fclose(f);
    if (!ok) { *err = "short read on " + path; return false; }

    const int64_t rows = (int64_t) raw.size() / stride;
    if (rows < 2) { *err = path + " has " + std::to_string(rows) + " rows, needs >= 2 (warm-up + 1 frame)"; return false; }
    sem.resize((size_t) rows);
    ac.resize((size_t) (rows * NC));
    for (int64_t r = 0; r < rows; r++) {
        sem[(size_t) r] = raw[(size_t) (r * stride)];
        for (int64_t c = 0; c < NC; c++) {
            ac[(size_t) (r * NC + c)] = raw[(size_t) (r * stride + 1 + c)];
        }
    }
    *n_iter = rows;
    return true;
}

static int cmd_mm3_condition(int argc, char ** argv) {
    std::string manifest_path, models_dir, captions_dir, codes_dir, codes_mode = "full";
    std::string dit_quant = "Q2_K", lm_quant;
    int64_t     seed        = 42;
    double      segment_sec = 60.0;   // 0 = one rollout per song
    bool        tf32        = false;
    // Stacked-adapter conditioning (2026-09-13): roll out through a trained
    // planner adapter so the DiT trains on the hiddens it will actually be fed
    // when the two are used together. The old caches (base LM) were the
    // conditioning the DiT never sees once an LM adapter is on.
    std::string        lm_adapter_path, trigger;
    MM3LmAdapterScales lm_scales;

    for (int i = 1; i < argc; i++) {
        auto next = [&](const char * what) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "ace-train: %s needs a value\n", what); exit(2); }
            return argv[++i];
        };
        if      (!strcmp(argv[i], "--manifest"))  manifest_path = next("--manifest");
        else if (!strcmp(argv[i], "--models"))    models_dir    = next("--models");
        else if (!strcmp(argv[i], "--captions"))  captions_dir  = next("--captions");
        else if (!strcmp(argv[i], "--codes"))     codes_dir     = next("--codes");
        else if (!strcmp(argv[i], "--codes-mode")) codes_mode   = next("--codes-mode");
        else if (!strcmp(argv[i], "--dit-quant")) dit_quant     = next("--dit-quant");
        else if (!strcmp(argv[i], "--lm-quant"))  lm_quant      = next("--lm-quant");
        else if (!strcmp(argv[i], "--seed"))      seed          = atoll(next("--seed"));
        else if (!strcmp(argv[i], "--segment-sec")) segment_sec = atof(next("--segment-sec"));
        else if (!strcmp(argv[i], "--tf32"))      tf32          = !strcmp(next("--tf32"), "on");
        else if (!strcmp(argv[i], "--lm-adapter")) lm_adapter_path = next("--lm-adapter");
        else if (!strcmp(argv[i], "--lm-adapter-scale"))      lm_scales.global = (float) atof(next("--lm-adapter-scale"));
        else if (!strcmp(argv[i], "--lm-adapter-scale-attn")) lm_scales.attn   = (float) atof(next("--lm-adapter-scale-attn"));
        else if (!strcmp(argv[i], "--lm-adapter-scale-mlp"))  lm_scales.mlp    = (float) atof(next("--lm-adapter-scale-mlp"));
        else if (!strcmp(argv[i], "--trigger"))   trigger       = next("--trigger");
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { print_usage(); return 0; }
        else { fprintf(stderr, "ace-train: unknown option %s\n", argv[i]); return 2; }
    }
    if (manifest_path.empty() || models_dir.empty() || captions_dir.empty()) {
        fprintf(stderr, "ace-train mm3-condition: --manifest, --models and --captions are required\n");
        return 2;
    }
    if (!tf32) {
#ifdef _WIN32
        _putenv_s("NVIDIA_TF32_OVERRIDE", "0");
#else
        setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
#endif
    }

    // ── manifest ──
    FILE * mf = hs_fopen(manifest_path, "rb");
    if (!mf) { fprintf(stderr, "cannot open %s\n", manifest_path.c_str()); return 1; }
    fseek(mf, 0, SEEK_END);
    const long msz = ftell(mf);
    fseek(mf, 0, SEEK_SET);
    std::string mbuf((size_t) msz, '\0');
    if (fread(&mbuf[0], 1, (size_t) msz, mf) != (size_t) msz) { fclose(mf); fprintf(stderr, "short read\n"); return 1; }
    fclose(mf);

    yyjson_doc * doc = yyjson_read(mbuf.c_str(), mbuf.size(), 0);
    if (!doc) { fprintf(stderr, "%s is not valid JSON\n", manifest_path.c_str()); return 1; }
    yyjson_val * mroot = yyjson_doc_get_root(doc);
    yyjson_val * arr   = yyjson_obj_get(mroot, "samples");
    if (!arr || !yyjson_is_arr(arr)) {
        yyjson_doc_free(doc);
        fprintf(stderr, "manifest has no `samples` array\n");
        return 1;
    }
    std::string out_dir = manifest_path;
    {
        size_t s = out_dir.find_last_of("/\\");
        out_dir  = (s == std::string::npos) ? std::string(".") : out_dir.substr(0, s);
    }
    if (!pm_mkdir_p(out_dir + "/condition")) {
        yyjson_doc_free(doc);
        fprintf(stderr, "cannot create %s/condition\n", out_dir.c_str());
        return 1;
    }

    // ── model: LM + depth + rest, DiT pinned tiny ──
    static MM3Model model;
    std::string     roles[MM3_R_COUNT];
    roles[MM3_R_DIT] = dit_quant;
    mm3_discover(&model, models_dir.c_str(), lm_quant, roles);
    std::string err;
    if (!mm3_load_parts(&model, /*lm*/ true, /*depth*/ true, /*rest*/ true, &err)) {
        yyjson_doc_free(doc);
        fprintf(stderr, "[mm3-condition] load failed: %s\n", err.c_str());
        return 1;
    }
    fprintf(stderr, "[mm3-condition] lm=%s dit=%s (unused) cond=%s\n",
            model.lm_file.name.c_str(), model.role_file[MM3_R_DIT].name.c_str(),
            model.role_file[MM3_R_COND].name.c_str());

    MM3Tokenizer tok;
    if (!mm3_tokenizer_load(model, &tok, &err)) {
        fprintf(stderr, "[mm3-condition] tokenizer: %s\n", err.c_str());
        return 1;
    }

    // Planner adapter: the same loader and the same global the server's
    // /mm3/synth runtime path uses, so the rollout here is the rollout a
    // stacked render performs. Runtime-only — LoHa/HiRA deltas are not low
    // rank and have no runtime path.
    if (!lm_adapter_path.empty()) {
        g_mm3_lm_adapter = mm3_lm_adapter_load(lm_adapter_path.c_str(), &err,
                                               model.lm_file.found ? model.lm_file.path.c_str() : nullptr);
        if (!g_mm3_lm_adapter) {
            fprintf(stderr, "[mm3-condition] --lm-adapter: %s\n", err.c_str());
            return 1;
        }
        if (g_mm3_lm_adapter->is_loha || g_mm3_lm_adapter->is_hira) {
            fprintf(stderr, "[mm3-condition] --lm-adapter: LoHa/HiRA adapters have no runtime path\n");
            mm3_lm_adapter_drop();
            return 1;
        }
        fprintf(stderr, "[mm3-condition] lm adapter: %s (rank %d) scales global %.2f attn %.2f mlp %.2f\n",
                lm_adapter_path.c_str(), g_mm3_lm_adapter->rank, (double) lm_scales.global,
                (double) lm_scales.attn, (double) lm_scales.mlp);
    }
    if (!trigger.empty()) {
        fprintf(stderr, "[mm3-condition] trigger: every caption becomes \"%s, <caption>\"\n", trigger.c_str());
    }

    const int64_t H   = (int64_t) model.lm_cfg.embedding_length;
    const int64_t LAY = (int64_t) model.lm_cfg.num_codebooks;   // 8 = LM hidden + 7 depth
    const int64_t FPS = (int64_t) model.lm_cfg.frame_rate;

    yyjson_mut_doc * odoc  = yyjson_mut_doc_new(NULL);
    yyjson_mut_val * oroot = yyjson_mut_obj(odoc);
    yyjson_mut_doc_set_root(odoc, oroot);
    yyjson_mut_val * oarr = yyjson_mut_arr(odoc);

    size_t idx = 0, n_ok = 0, n_fail = 0;
    double ar_ms_total = 0.0;
    const size_t n_total = yyjson_arr_size(arr);

    yyjson_val *    s;
    yyjson_arr_iter it = yyjson_arr_iter_with(arr);
    while ((s = yyjson_arr_iter_next(&it))) {
        idx++;
        auto js = [&](const char * k) -> std::string {
            yyjson_val * v = yyjson_obj_get(s, k);
            return (v && yyjson_is_str(v)) ? std::string(yyjson_get_str(v)) : std::string();
        };
        const std::string id       = js("id");
        const std::string filename = js("filename");
        const std::string lyrics   = js("lyrics");
        yyjson_val *      vL       = yyjson_obj_get(s, "latent_frames");
        const int64_t     L_target = vL ? (int64_t) yyjson_get_int(vL) : 0;
        yyjson_val *      vD       = yyjson_obj_get(s, "duration_sec");
        const double      dur      = vD ? yyjson_get_num(vD) : 0.0;

        // The MM3 caption lives beside the audio as <stem>.mm3.txt, NOT in the
        // sidecar (see mm3-caption-restructure.py). Refuse rather than silently
        // fall back to the ACE caption: an ACE caption produces the wrong genre
        // (measured), so a silent fallback would poison the cache invisibly.
        std::string stem = filename;
        {
            size_t d = stem.find_last_of('.');
            if (d != std::string::npos) stem = stem.substr(0, d);
        }
        const std::string cap_path = captions_dir + "/" + stem + ".mm3.txt";
        FILE *            cf       = hs_fopen(cap_path, "rb");
        if (!cf) {
            fprintf(stderr, "[mm3-condition] %zu/%zu SKIP %s: no %s.mm3.txt\n", idx, n_total,
                    filename.c_str(), stem.c_str());
            n_fail++;
            continue;
        }
        std::string caption;
        {
            char   b[8192];
            size_t r;
            while ((r = fread(b, 1, sizeof(b), cf)) > 0) caption.append(b, r);
            fclose(cf);
        }
        // The training-row shape mm3-lm-train --trigger-prepend teaches:
        // "<trigger>, Global Metadata..." on the same line. Idempotent.
        if (!trigger.empty() && caption.compare(0, trigger.size() + 2, trigger + ", ") != 0) {
            caption = trigger + ", " + caption;
        }

        // ── segmented AR rollout ──
        //
        // A single rollout for a whole song UNDER-COVERS it: the LM emits EOS
        // long before a 4-minute request is satisfied. Measured on this dataset,
        // one-shot: sadie asked for 6990 frames and stopped at 4540 (65 % of the
        // song), mercy_me 83 %, burn 84 %. Nothing is corrupt, but a third of
        // some songs would silently have no conditioning and so could never be
        // trained on. MM3's reference generates 30-40 s clips; 4.5 minutes in one
        // unbroken rollout is far outside what it sustains.
        //
        // So roll out in segments and concatenate. This costs nothing musically:
        // the conditioning is caption-derived and content-misaligned with the
        // target audio by construction, so a seam every --segment-sec is no less
        // faithful than the middle of a segment. Segment boundaries ARE recorded,
        // so the trainer can decline to sample a window that straddles one.
        //
        // Lyrics are split proportionally across segments rather than repeated:
        // handing every 60 s segment the whole song's lyrics would make each one
        // try to sing all of them, giving implausibly dense vocal conditioning.
        const int64_t frames_want = std::min<int64_t>((int64_t) llround(dur * (double) FPS),
                                                      (int64_t) model.lm_cfg.max_audio_frames);
        const int64_t seg_frames  = (segment_sec > 0.0)
                                        ? std::max<int64_t>(1, (int64_t) llround(segment_sec * (double) FPS))
                                        : frames_want;
        const int64_t n_seg       = (frames_want + seg_frames - 1) / seg_frames;

        std::vector<std::string> lyric_parts;
        {
            std::vector<std::string> lines;
            size_t                   p = 0;
            while (p <= lyrics.size()) {
                size_t nl = lyrics.find('\n', p);
                if (nl == std::string::npos) { lines.push_back(lyrics.substr(p)); break; }
                lines.push_back(lyrics.substr(p, nl - p));
                p = nl + 1;
            }
            lyric_parts.assign((size_t) n_seg, std::string());
            for (size_t li = 0; li < lines.size(); li++) {
                const size_t sidx = std::min<size_t>((size_t) n_seg - 1, li * (size_t) n_seg / std::max<size_t>(1, lines.size()));
                if (!lyric_parts[sidx].empty()) lyric_parts[sidx] += "\n";
                lyric_parts[sidx] += lines[li];
            }
        }

        std::vector<float>   hiddens;      // [F_total, LAY, H]
        std::vector<int64_t> seg_bounds;   // frame index of each segment start
        int64_t              F        = 0;
        int64_t              n_eos    = 0;
        bool                 song_ok  = true;
        const int64_t        t0       = ggml_time_ms();

        // ── ALIGNED (teacher-forced) conditioning ────────────────────────────
        //
        // With --codes the conditioning stops being sampled from the caption and
        // becomes derived from THE ACTUAL AUDIO, via an RVQ encoder run offline
        // (docs/plans/2026-08-16-mm3-rvq-encoder-plan.md). Frame j of the
        // conditioning now describes frame j of the target instead of merely
        // sharing its caption, which is the entire point of the exercise.
        //
        // Three consequences, all good:
        //   - ONE replay covers the whole song (max_audio_frames 9000 ~ 6 min),
        //     so there are no segments and no seams. The seam machinery below
        //     and trap 17's reject-and-retry become vestigial for these caches.
        //   - No EOS risk: the loop is driven by the code stream, not by the LM
        //     deciding it is finished, so the under-coverage that forced
        //     segmentation in the sampled path cannot occur.
        //   - Lyrics are passed WHOLE rather than split proportionally; there is
        //     no segment to apportion them across.
        if (!codes_dir.empty()) {
            std::vector<int32_t> fsem, fac;
            int64_t              n_iter = 0;
            const int64_t        NC     = LAY - 1;   // 8 layers = LM hidden + 7 acoustic
            if (!load_forced_codes(codes_dir + "/" + id + ".codes", NC, fsem, fac, &n_iter, &err)) {
                fprintf(stderr, "[mm3-condition] %zu/%zu SKIP %s: %s\n", idx, n_total, filename.c_str(),
                        err.c_str());
                n_fail++;
                continue;
            }
            // The KV cache is 288 kB/position, so an over-long stream is a VRAM
            // failure rather than a quality one. Clamp and say so.
            if (n_iter - 1 > (int64_t) model.lm_cfg.max_audio_frames) {
                fprintf(stderr, "[mm3-condition] %s: %lld frames clamped to max_audio_frames %lld\n",
                        filename.c_str(), (long long) (n_iter - 1),
                        (long long) model.lm_cfg.max_audio_frames);
                n_iter = (int64_t) model.lm_cfg.max_audio_frames + 1;
            }

            MM3SynthRequest req;
            req.caption    = caption;
            req.lyrics     = lyrics;
            req.duration   = (double) (n_iter - 1) / (double) FPS;
            req.prompt     = mm3_assemble_prompt(req.caption, req.lyrics, &req.instrumental);
            req.max_frames = n_iter - 1;
            req.seed_in    = seed;
            if (!mm3_request_tokenize(model, &tok, &req, &err)) {
                fprintf(stderr, "[mm3-condition] %zu/%zu FAIL %s: tokenize: %s\n", idx, n_total,
                        filename.c_str(), err.c_str());
                n_fail++;
                continue;
            }

            MM3ArOptions aopt;
            aopt.max_frames      = n_iter - 1;
            aopt.seed            = (uint64_t) seed;
            aopt.collect_hiddens = true;
            aopt.lm_adapter        = g_mm3_lm_adapter;
            aopt.lm_adapter_scales = lm_scales;
            aopt.lm_soft           = g_mm3_lm_adapter;
            aopt.forced_semantic = fsem.data();
            // --codes-mode semantic pins CONTENT (what happens when) to the real
            // audio but lets the depth decoder sample TIMBRE from its own
            // distribution. Full alignment describes the target so completely
            // that the base DiT can render it without the adapter learning
            // anything -- measured 2026-08-16: aligned conditioning trained an
            // adapter that was audibly identical to base. Leaving timbre
            // unspecified is what forces the adapter to store it.
            aopt.forced_acoustic = (codes_mode == "semantic") ? nullptr : fac.data();
            aopt.forced_len      = n_iter;
            MM3ArResult arf;
            if (!mm3_ar_plan(model, req.gen.ids_cond.data(), req.gen.ids_uncond.data(),
                             (int64_t) req.gen.ids_cond.size(), aopt, &arf, &err)) {
                fprintf(stderr, "[mm3-condition] %zu/%zu FAIL %s: forced AR: %s\n", idx, n_total,
                        filename.c_str(), err.c_str());
                n_fail++;
                continue;
            }
            seg_bounds.push_back(0);
            hiddens.swap(arf.frame_hiddens);
            F = arf.n_frames;
        }

        for (int64_t sg = 0; sg < n_seg && song_ok && codes_dir.empty(); sg++) {
            const int64_t want = std::min<int64_t>(seg_frames, frames_want - sg * seg_frames);
            if (want <= 0) break;

            MM3SynthRequest req;
            req.caption  = caption;
            req.lyrics   = lyric_parts[(size_t) sg];
            req.duration = (double) want / (double) FPS;
            req.prompt   = mm3_assemble_prompt(req.caption, req.lyrics, &req.instrumental);
            req.max_frames = want;
            req.seed_in    = seed + sg;
            if (!mm3_request_tokenize(model, &tok, &req, &err)) {
                fprintf(stderr, "[mm3-condition] %zu/%zu FAIL %s seg %lld: %s\n", idx, n_total,
                        filename.c_str(), (long long) sg, err.c_str());
                song_ok = false;
                break;
            }

            MM3ArOptions aopt;
            aopt.max_frames      = want;
            // Per-segment seed: identical segments would otherwise produce
            // identical conditioning, which is a degenerate signal to train on.
            aopt.seed            = (uint64_t) (seed + sg);
            aopt.collect_hiddens = true;
            aopt.lm_adapter        = g_mm3_lm_adapter;
            aopt.lm_adapter_scales = lm_scales;
            aopt.lm_soft           = g_mm3_lm_adapter;
            MM3ArResult ar;
            if (!mm3_ar_plan(model, req.gen.ids_cond.data(), req.gen.ids_uncond.data(),
                             (int64_t) req.gen.ids_cond.size(), aopt, &ar, &err)) {
                fprintf(stderr, "[mm3-condition] %zu/%zu FAIL %s seg %lld: AR: %s\n", idx, n_total,
                        filename.c_str(), (long long) sg, err.c_str());
                song_ok = false;
                break;
            }
            seg_bounds.push_back(F);
            hiddens.insert(hiddens.end(), ar.frame_hiddens.begin(), ar.frame_hiddens.end());
            F += ar.n_frames;
            if (ar.eos_hit) n_eos++;
        }
        if (!song_ok || F <= 0) {
            n_fail++;
            continue;
        }
        ar_ms_total += (double) (ggml_time_ms() - t0);
        MM3ArResult ar;              // aggregate stand-in for the fields used below
        ar.n_frames     = F;
        ar.eos_hit      = n_eos > 0;
        ar.total_ms     = (double) (ggml_time_ms() - t0);
        ar.frame_hiddens.swap(hiddens);

        // ── condition encode, chunked ──
        //
        // MM3_COND_MAX_FRAMES is 4096 and a 280 s song is ~6990 frames, so long
        // songs need more than one pass. Chunks carry OVERLAP frames of context
        // on each side and keep only their core; the frame->latent map is
        // non-integer (x3.4453125, truncated), so each chunk's destination
        // offset is taken from mm3_cond_latent_length() of its core start
        // rather than computed by multiplication.
        // F is the total across all segments, set by the rollout loop above.
        const int64_t L_all = mm3_cond_latent_length(model.synth_cfg.cond, F);
        const int64_t CHUNK = 3072, OVER = 128;
        std::vector<float> cond_all((size_t) (L_all * (int64_t) model.synth_cfg.cond.out_dim), 0.0f);
        const int64_t      CD = (int64_t) model.synth_cfg.cond.out_dim;
        bool               cond_ok = true;

        for (int64_t start = 0; start < F && cond_ok; start += CHUNK) {
            const int64_t lead  = std::min<int64_t>(OVER, start);
            const int64_t begin = start - lead;
            const int64_t want  = std::min<int64_t>(CHUNK + lead + OVER, F - begin);
            std::vector<float> part;
            int64_t            pl = 0;
            if (!mm3_cond_encode(model, ar.frame_hiddens.data() + (size_t) (begin * LAY * H), want, part, &pl,
                                 &err)) {
                fprintf(stderr, "[mm3-condition] %zu/%zu FAIL %s: cond: %s\n", idx, n_total, filename.c_str(),
                        err.c_str());
                cond_ok = false;
                break;
            }
            const int64_t l_dst  = mm3_cond_latent_length(model.synth_cfg.cond, start);
            const int64_t l_skip = mm3_cond_latent_length(model.synth_cfg.cond, begin + lead) -
                                   mm3_cond_latent_length(model.synth_cfg.cond, begin);
            const int64_t l_core = std::min<int64_t>(pl - l_skip, L_all - l_dst);
            if (l_core > 0) {
                memcpy(cond_all.data() + (size_t) (l_dst * CD), part.data() + (size_t) (l_skip * CD),
                       (size_t) (l_core * CD) * sizeof(float));
            }
        }
        if (!cond_ok) {
            n_fail++;
            continue;
        }

        // f16 on disk: this is conditioning, not a gradient target, and it
        // halves a cache that is already the largest artifact in the pipeline.
        std::vector<ggml_fp16_t> half(cond_all.size());
        ggml_fp32_to_fp16_row(cond_all.data(), half.data(), (int) cond_all.size());
        const std::string cp = out_dir + "/condition/" + id + ".f16";
        FILE *            of = hs_fopen(cp, "wb");
        if (!of) { fprintf(stderr, "[mm3-condition] cannot write %s\n", cp.c_str()); n_fail++; continue; }
        fwrite(half.data(), sizeof(ggml_fp16_t), half.size(), of);
        fclose(of);

        yyjson_mut_val * e = yyjson_mut_obj(odoc);
        yyjson_mut_obj_add_strcpy(odoc, e, "id", id.c_str());
        yyjson_mut_obj_add_strcpy(odoc, e, "filename", filename.c_str());
        yyjson_mut_obj_add_strcpy(odoc, e, "condition", ("condition/" + id + ".f16").c_str());
        yyjson_mut_obj_add_int(odoc, e, "cond_frames", F);
        yyjson_mut_obj_add_int(odoc, e, "cond_latents", L_all);
        yyjson_mut_obj_add_int(odoc, e, "cond_dim", CD);
        yyjson_mut_obj_add_int(odoc, e, "latent_frames", L_target);
        yyjson_mut_obj_add_bool(odoc, e, "eos_hit", ar.eos_hit);
        // Latent index of each segment start. A training window that straddles
        // one of these spans two independent rollouts, so the trainer should
        // either skip it or accept the seam knowingly.
        yyjson_mut_val * sb = yyjson_mut_arr(odoc);
        for (int64_t fb : seg_bounds) {
            yyjson_mut_arr_add_int(odoc, sb, mm3_cond_latent_length(model.synth_cfg.cond, fb));
        }
        yyjson_mut_obj_add_val(odoc, e, "segment_latent_starts", sb);
        yyjson_mut_obj_add_int(odoc, e, "n_segments", (int64_t) seg_bounds.size());
        // The trainer must be able to tell the two cache kinds apart without
        // guessing: an aligned cache pairs conditioning with the SAME music as
        // the target, a sampled one only shares its caption. They warrant
        // different expectations, and mixing them silently would be its own trap.
        yyjson_mut_obj_add_bool(odoc, e, "aligned", !codes_dir.empty());
        yyjson_mut_arr_append(oarr, e);
        n_ok++;

        const double cover = L_target > 0 ? 100.0 * (double) std::min<int64_t>(L_all, L_target) / (double) L_target
                                          : 0.0;
        fprintf(stderr, "[mm3-condition] %zu/%zu ok %-42s F=%-5lld cond L=%-6lld (audio L=%-6lld %5.1f%%) "
                        "%lld seg %.1fs\n",
                idx, n_total, filename.c_str(), (long long) F, (long long) L_all, (long long) L_target, cover,
                (long long) seg_bounds.size(), ar.total_ms / 1000.0);
    }

    yyjson_doc_free(doc);

    yyjson_mut_obj_add_str(odoc, oroot, "kind", "mm3_condition");
    yyjson_mut_obj_add_int(odoc, oroot, "version", 1);
    yyjson_mut_obj_add_int(odoc, oroot, "seed", seed);
    yyjson_mut_obj_add_strcpy(odoc, oroot, "lm", model.lm_file.name.c_str());
    yyjson_mut_obj_add_str(odoc, oroot, "dtype", "f16");
    yyjson_mut_obj_add_strcpy(odoc, oroot, "codes_mode", codes_dir.empty() ? "sampled" : codes_mode.c_str());
    yyjson_mut_obj_add_strcpy(odoc, oroot, "lm_adapter", lm_adapter_path.c_str());
    yyjson_mut_obj_add_real(odoc, oroot, "lm_adapter_scale", (double) lm_scales.global);
    yyjson_mut_obj_add_real(odoc, oroot, "lm_adapter_scale_attn", (double) lm_scales.attn);
    yyjson_mut_obj_add_real(odoc, oroot, "lm_adapter_scale_mlp", (double) lm_scales.mlp);
    yyjson_mut_obj_add_strcpy(odoc, oroot, "trigger", trigger.c_str());
    yyjson_mut_obj_add_uint(odoc, oroot, "n_ok", (uint64_t) n_ok);
    yyjson_mut_obj_add_uint(odoc, oroot, "n_failed", (uint64_t) n_fail);
    yyjson_mut_obj_add_val(odoc, oroot, "samples", oarr);
    mm3_lm_adapter_drop();

    const std::string opath = out_dir + "/mm3_condition.json";
    size_t            olen  = 0;
    char *            ojson = yyjson_mut_write(odoc, YYJSON_WRITE_PRETTY, &olen);
    int               rc    = 0;
    if (ojson) {
        FILE * o = hs_fopen(opath, "wb");
        if (o) { fwrite(ojson, 1, olen, o); fclose(o); } else { rc = 1; }
        free(ojson);
    } else {
        rc = 1;
    }
    yyjson_mut_doc_free(odoc);

    fprintf(stderr, "[mm3-condition] done: %zu ok, %zu failed, %.1f min of AR -> %s\n", n_ok, n_fail,
            ar_ms_total / 60000.0, opath.c_str());
    return (n_fail && !n_ok) ? 1 : rc;
}


// ─── mm3-train-dit ──────────────────────────────────────────────────────────
static int cmd_mm3_train_dit(int argc, char ** argv) {
    MM3TrainArgs a;
    bool tf32 = false;
    bool bwd_outprod = false;   // --bwd outprod restores the slow CPU path
    for (int i = 1; i < argc; i++) {
        auto next = [&](const char * w) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "ace-train: %s needs a value\n", w); exit(2); }
            return argv[++i];
        };
        if      (!strcmp(argv[i], "--cache"))      a.cache_dir  = next("--cache");
        else if (!strcmp(argv[i], "--models"))     a.models_dir = next("--models");
        else if (!strcmp(argv[i], "--out"))        a.out_dir    = next("--out");
        else if (!strcmp(argv[i], "--dora"))       a.dora       = true;
        else if (!strcmp(argv[i], "--rank"))       a.rank       = atoll(next("--rank"));
        else if (!strcmp(argv[i], "--alpha"))      a.alpha      = (float) atof(next("--alpha"));
        else if (!strcmp(argv[i], "--lr"))         a.lr         = (float) atof(next("--lr"));
        else if (!strcmp(argv[i], "--steps"))      a.steps      = atoll(next("--steps"));
        else if (!strcmp(argv[i], "--crop"))       a.crop       = atoll(next("--crop"));
        else if (!strcmp(argv[i], "--grad-accum")) a.grad_accum = atoll(next("--grad-accum"));
        else if (!strcmp(argv[i], "--seed"))       a.seed       = (uint64_t) atoll(next("--seed"));
        else if (!strcmp(argv[i], "--song"))       a.only_song  = next("--song");
        // Sigma is 1 - sigmoid(N(mean, std)), so a POSITIVE mean pushes sigma
        // toward 0, i.e. toward crops that are mostly REAL AUDIO. That is the
        // knob that decides what the run can learn at all. At mean 0 most steps
        // land near sigma 1 (near-pure noise), where the only signal available
        // is the caption marginal -- and because our conditioning is sampled
        // from the caption rather than teacher-forced from the target, those
        // steps can only ever teach "what does this genre average to". Run 01
        // did exactly that: loss fell 2% over 3000 steps and the adapter was
        // only usable at scale 0.2 because most of what it learned was the mean.
        else if (!strcmp(argv[i], "--logit-mean")) a.logit_mean = (float) atof(next("--logit-mean"));
        else if (!strcmp(argv[i], "--logit-std"))  a.logit_std  = (float) atof(next("--logit-std"));
        // Fixed stratified-sigma holdout. This is the ONLY number comparable
        // between runs -- training loss is measured at whatever sigmas
        // logit_mean happens to draw, so it changes meaning when that changes.
        else if (!strcmp(argv[i], "--eval-every")) a.eval_every = atoll(next("--eval-every"));
        else if (!strcmp(argv[i], "--eval-n"))     a.eval_n     = atoll(next("--eval-n"));
        // Keep this PINNED across crop experiments. Default 689 so every run
        // stays comparable to runs 06/07; 0 means "follow --crop", which makes
        // the eval move with the variable under test.
        else if (!strcmp(argv[i], "--eval-crop"))  a.eval_crop  = atoll(next("--eval-crop"));
        else if (!strcmp(argv[i], "--crop-mode"))  a.crop_mode  = next("--crop-mode");
        else if (!strcmp(argv[i], "--ckpt-segments")) a.ckpt_segments = atoll(next("--ckpt-segments"));
        else if (!strcmp(argv[i], "--ckpt-verify"))   a.ckpt_verify   = true;
        else if (!strcmp(argv[i], "--export-every"))  a.export_every  = atoll(next("--export-every"));
        else if (!strcmp(argv[i], "--target")) {
            a.target = next("--target");
            if (a.target != "all" && a.target != "mlpv") {
                fprintf(stderr, "ace-train: --target must be all or mlpv\n"); return 2;
            }
        }
        else if (!strcmp(argv[i], "--attn")) {
            a.attn = next("--attn");
            if (a.attn != "exact" && a.attn != "flash" && a.attn != "flash-f32") {
                fprintf(stderr, "ace-train mm3-train-dit: --attn must be exact|flash|flash-f32\n"); return 2;
            }
        }
        else if (!strcmp(argv[i], "--attn-verify")) a.attn_verify = true;
        else if (!strcmp(argv[i], "--sign-check")) a.sign_check = true;
        else if (!strcmp(argv[i], "--tf32"))       tf32         = !strcmp(next("--tf32"), "on");
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { print_usage(); return 0; }
        else { fprintf(stderr, "ace-train: unknown option %s\n", argv[i]); return 2; }
    }
    if (a.cache_dir.empty() || a.models_dir.empty()) {
        fprintf(stderr, "ace-train mm3-train-dit: --cache and --models are required\n");
        return 2;
    }
    if (!tf32) {
#ifdef _WIN32
        _putenv_s("NVIDIA_TF32_OVERRIDE", "0");
#else
        setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
#endif
    }
    // THE mul_mat BACKWARD REFORMULATION. Without it every LoRA weight gradient
    // is an OUT_PROD, ggml-cuda cannot take it, and all 146 of them run on the
    // CPU with a round trip each way -- measured as 292 backend crossings and
    // 46 s per step at crop 344 while the GPU sat at 6%. HOT-ggml's
    // mm-backward change rewrites out_prod(W, transpose(grad)) into the provably
    // identical mul_mat(cont(transpose(W)), grad), which CUDA does implement.
    //
    // Must be set BEFORE any backward is built: the patch latches it into a
    // static on first use. Same call ACE's train-lm/train-dit make for --bwd mm.
    if (!bwd_outprod) {
#ifdef _WIN32
        _putenv("GGML_BACKWARD_MM=1");
#else
        setenv("GGML_BACKWARD_MM", "1", 1);
#endif
    }
    return mm3_train_dit_run(a);
}

// ─── sa3-train / sa3-train-check ────────────────────────────────────────────
//
// Same two environment latches as mm3-train-dit, set before any backward is
// built: GGML_BACKWARD_MM=1 (HOT-ggml mm-backward) unless --bwd outprod, and
// NVIDIA_TF32_OVERRIDE=0 unless --tf32 on.
static void sa3_train_latches(bool bwd_mm, bool tf32) {
#ifdef _WIN32
    if (bwd_mm) _putenv("GGML_BACKWARD_MM=1");
    if (!tf32) _putenv_s("NVIDIA_TF32_OVERRIDE", "0");
#else
    if (bwd_mm) setenv("GGML_BACKWARD_MM", "1", 1);
    if (!tf32) setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
#endif
}

static int cmd_sa3_train(int argc, char ** argv) {
    Sa3TrainArgs a;
    bool         bwd_mm = true, tf32 = false;
    std::string  fixtures;
    const bool   check = !strcmp(argv[0], "sa3-train-check");
    for (int i = 1; i < argc; i++) {
        auto next = [&](const char * w) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "ace-train: %s needs a value\n", w); exit(2); }
            return argv[++i];
        };
        if      (!strcmp(argv[i], "--manifest"))         a.manifest      = next("--manifest");
        else if (!strcmp(argv[i], "--models"))           a.models_dir    = next("--models");
        else if (!strcmp(argv[i], "--base-dit"))         a.base_dit      = next("--base-dit");
        else if (!strcmp(argv[i], "--inference-dit"))    a.inference_dit = next("--inference-dit");
        else if (!strcmp(argv[i], "--out"))              a.out_dir       = next("--out");
        else if (!strcmp(argv[i], "--cache"))            a.cache_dir     = next("--cache");
        else if (!strcmp(argv[i], "--fixtures"))         fixtures        = next("--fixtures");
        else if (!strcmp(argv[i], "--steps"))            a.steps         = atoll(next("--steps"));
        else if (!strcmp(argv[i], "--rank"))             a.rank          = atoll(next("--rank"));
        else if (!strcmp(argv[i], "--alpha"))            a.alpha         = (float) atof(next("--alpha"));
        else if (!strcmp(argv[i], "--lr"))               a.lr            = (float) atof(next("--lr"));
        else if (!strcmp(argv[i], "--duration"))         a.duration      = atof(next("--duration"));
        else if (!strcmp(argv[i], "--seed"))             a.seed          = (uint64_t) atoll(next("--seed"));
        else if (!strcmp(argv[i], "--checkpoint-every")) a.ckpt_every    = atoll(next("--checkpoint-every"));
        else if (!strcmp(argv[i], "--export-every"))     a.export_every  = atoll(next("--export-every"));
        else if (!strcmp(argv[i], "--resume"))           a.resume        = true;
        else if (!strcmp(argv[i], "--train-seconds"))    a.train_seconds = true;
        else if (!strcmp(argv[i], "--bwd"))              bwd_mm          = strcmp(next("--bwd"), "outprod") != 0;
        else if (!strcmp(argv[i], "--tf32"))             tf32            = !strcmp(next("--tf32"), "on");
        else if (!strcmp(argv[i], "--jsonl"))            g_jsonl         = true;
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { print_usage(); return 0; }
        else { fprintf(stderr, "ace-train: unknown option %s\n", argv[i]); return 2; }
    }
    sa3_train_latches(bwd_mm, tf32);
    if (check) {
        if (fixtures.empty() || a.base_dit.empty() || a.models_dir.empty()) {
            fprintf(stderr, "ace-train sa3-train-check: --fixtures, --base-dit and --models are required\n");
            return 2;
        }
        return sa3_train_check(fixtures, a.base_dit, a.models_dir);
    }
    if (a.manifest.empty() || a.models_dir.empty() || a.base_dit.empty() || a.out_dir.empty()) {
        fprintf(stderr, "ace-train sa3-train: --manifest, --models, --base-dit and --out are required\n");
        return 2;
    }
    return sa3_train_run(a);
}

// ─── yue2-nar-train ─────────────────────────────────────────────────────────
//
// YuE2 NAR-half LoRA trainer. Modelled on cmd_mm3_train_dit above, including
// the two environment latches, which are NOT optional here either:
//
//   * GGML_BACKWARD_MM=1 rewrites the activation-gradient arm of MUL_MAT's
//     backward from OUT_PROD into an equivalent mul_mat (HOT-ggml
//     mm-backward). ggml-cuda implements OUT_PROD F32-only, so without
//     it every frozen-weight backward falls to the CPU with a round trip each
//     way — 46 s/step on MM3. The patch latches it into a static on FIRST USE,
//     so it has to be set before any backward is built.
//   * NVIDIA_TF32_OVERRIDE=0 (set inside the gate as well, belt and braces):
//     TF32 makes an F32 matmul ~1e-3 accurate, the same order as the defect
//     --fd-check looks for.
//
// The other trainers take a `--tf32 on` escape hatch; this one deliberately
// does NOT. Contract §10 requires TF32 off for the gate, yue2_nar_fdcheck_main
// sets the variable itself, and the loop trains against latents that were
// encoded with it off (yue2-preprocess refuses otherwise) — so the flag could
// only ever be parsed and then overridden, which is a knob that lies.
//
// Phases 2 and 4 of docs/plans/yue2/08-nar-lora-trainer.md: --fd-check runs the
// gradient gate, anything else runs the training loop over --manifest.
static int cmd_yue2_nar_train(int argc, char ** argv) {
    Yue2NarTrainArgs a;
    for (int i = 1; i < argc; i++) {
        auto next = [&](const char * w) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "ace-train: %s needs a value\n", w); exit(2); }
            return argv[++i];
        };
        if      (!strcmp(argv[i], "--lm"))          a.lm_path    = next("--lm");
        else if (!strcmp(argv[i], "--models"))      a.models_dir = next("--models");
        else if (!strcmp(argv[i], "--vae-dir"))     a.vae_dir    = next("--vae-dir");
        else if (!strcmp(argv[i], "--manifest")) {
            const char * v = next("--manifest");
            if (a.manifest.empty()) a.manifest = v; else a.extra_manifests.push_back(v);
        }
        else if (!strcmp(argv[i], "--companion"))   a.companion  = true;
        else if (!strcmp(argv[i], "--out"))         a.out_dir    = next("--out");
        else if (!strcmp(argv[i], "--style"))       a.style      = next("--style");
        else if (!strcmp(argv[i], "--lyrics"))      a.lyrics     = next("--lyrics");
        // target_set, not just target: --fd-check promotes an UNSET preset to
        // nar_attn_mlp_proj, and must not override a preset the user typed.
        else if (!strcmp(argv[i], "--target"))    { a.target = next("--target"); a.target_set = true; }
        else if (!strcmp(argv[i], "--rank"))        a.rank       = atoll(next("--rank"));
        else if (!strcmp(argv[i], "--alpha"))       a.alpha      = (float) atof(next("--alpha"));
        // frames_set, not just frames: the loop promotes an UNSET clip length
        // to the manifest's own clip_frames, and must not override one typed.
        else if (!strcmp(argv[i], "--frames"))    { a.frames = atoll(next("--frames")); a.frames_set = true; }
        else if (!strcmp(argv[i], "--clip-seconds")) a.clip_seconds = atof(next("--clip-seconds"));
        else if (!strcmp(argv[i], "--seed"))        a.seed       = (uint64_t) atoll(next("--seed"));
        else if (!strcmp(argv[i], "--lr"))          a.lr         = (float) atof(next("--lr"));
        else if (!strcmp(argv[i], "--steps"))       a.steps      = atoll(next("--steps"));
        else if (!strcmp(argv[i], "--warmup"))      a.warmup     = atoll(next("--warmup"));
        else if (!strcmp(argv[i], "--optimizer")) a.optimizer = next("--optimizer");
        else if (!strcmp(argv[i], "--prodigy-d0")) a.prodigy_d0 = (float) atof(next("--prodigy-d0"));
        else if (!strcmp(argv[i], "--muon-lr-scale")) a.muon.lr_scale = (float) atof(next("--muon-lr-scale"));
        else if (!strcmp(argv[i], "--muon-momentum")) a.muon.momentum = (float) atof(next("--muon-momentum"));
        else if (!strcmp(argv[i], "--muon-ns-steps")) a.muon.ns_steps = atoi(next("--muon-ns-steps"));
        else if (!strcmp(argv[i], "--muon-min-dim")) a.muon.min_dim = atoi(next("--muon-min-dim"));
        else if (!strcmp(argv[i], "--muon-bucket")) a.muon.bucket = atoi(next("--muon-bucket"));
        else if (!strcmp(argv[i], "--no-muon-nesterov")) a.muon.nesterov = false;
        else if (!strcmp(argv[i], "--lr-scheduler")) a.lr_scheduler = next("--lr-scheduler");
        else if (!strcmp(argv[i], "--grad-accum"))  a.grad_accum = atoll(next("--grad-accum"));
        else if (!strcmp(argv[i], "--t-sampling"))  a.t_sampling = next("--t-sampling");
        else if (!strcmp(argv[i], "--max-grad-norm")) a.max_grad_norm = (float) atof(next("--max-grad-norm"));
        else if (!strcmp(argv[i], "--weight-decay")) a.weight_decay = (float) atof(next("--weight-decay"));
        else if (!strcmp(argv[i], "--caption-dropout")) a.caption_dropout = (float) atof(next("--caption-dropout"));
        else if (!strcmp(argv[i], "--trigger"))     a.trigger    = next("--trigger");
        else if (!strcmp(argv[i], "--style-template")) a.style_template = yue2_style_template_check(next("--style-template"));
        else if (!strcmp(argv[i], "--name"))        a.name       = next("--name");
        else if (!strcmp(argv[i], "--save-every"))  a.save_every = atoll(next("--save-every"));
        else if (!strcmp(argv[i], "--log-every"))   a.log_every  = atoll(next("--log-every"));
        else if (!strcmp(argv[i], "--kv-cache"))    a.kv_cache   = atoll(next("--kv-cache"));
        else if (!strcmp(argv[i], "--clip-block"))  a.clip_block = atoll(next("--clip-block"));
        else if (!strcmp(argv[i], "--resume"))      a.resume     = true;
        else if (!strcmp(argv[i], "--fd-check"))    a.fd_check   = atoi(next("--fd-check"));
        else if (!strcmp(argv[i], "--fd-eps"))      a.fd_eps     = atof(next("--fd-eps"));
        else if (!strcmp(argv[i], "--nar-layers"))  a.nar_layers = atoi(next("--nar-layers"));
        else if (!strcmp(argv[i], "--abc-dropout")) a.abc_dropout = (float) atof(next("--abc-dropout"));
        else if (!strcmp(argv[i], "--no-abc"))      a.no_abc     = true;
        else if (!strcmp(argv[i], "--audio-loss"))  a.audio_loss = (float) atof(next("--audio-loss"));
        else if (!strcmp(argv[i], "--audio-tmax"))  a.audio_tmax = (float) atof(next("--audio-tmax"));
        else if (!strcmp(argv[i], "--audio-frames")) a.audio_frames = atoll(next("--audio-frames"));
        else if (!strcmp(argv[i], "--audio-margin")) a.audio_margin = atoll(next("--audio-margin"));
        else if (!strcmp(argv[i], "--ffmpeg"))      a.ffmpeg     = next("--ffmpeg");
        else if (!strcmp(argv[i], "--dump-cond")) {
            a.dump_cond_name = next("--dump-cond");
            a.dump_cond_mode = next("--dump-cond");
            a.dump_cond_out  = next("--dump-cond");
        }
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { print_usage(); return 0; }
        else { fprintf(stderr, "ace-train: unknown option %s\n", argv[i]); return 2; }
    }
    if (!yue2_optim_valid(a)) return 2;
    if (a.lm_path.empty() && a.models_dir.empty()) {
        fprintf(stderr, "ace-train yue2-nar-train: one of --lm <yue2-lm-*.gguf> or --models <dir> "
                        "is required\n");
        return 2;
    }
    if (a.t_sampling != "logit-normal" && a.t_sampling != "uniform") {
        fprintf(stderr, "ace-train: --t-sampling must be logit-normal or uniform\n");
        return 2;
    }
#ifdef _WIN32
    _putenv_s("NVIDIA_TF32_OVERRIDE", "0");
#else
    setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
#endif
#ifdef _WIN32
    _putenv("GGML_BACKWARD_MM=1");
#else
    setenv("GGML_BACKWARD_MM", "1", 1);
#endif
    // MANDATORY: ggml_time_ms() divides by an uninitialised frequency otherwise.
    ggml_time_init();
    return yue2_nar_train_run(a);
}

// ─── heartmula-prepare ──────────────────────────────────────────────────────
//
// Sample list -> HeartCodec codes + prompt ids (train/heartmula-prepare.h).
// TF32 off first, before any CUDA context: the driver reads it at creation.
static int cmd_heartmula_prepare(int argc, char ** argv) {
#ifdef _WIN32
    _putenv_s("NVIDIA_TF32_OVERRIDE", "0");
#else
    setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
#endif
    HeartmulaPrepareArgs a;
    for (int i = 1; i < argc; i++) {
        auto next = [&](const char * w) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "ace-train: %s needs a value\n", w); exit(2); }
            return argv[++i];
        };
        if      (!strcmp(argv[i], "--dataset")) a.dataset     = next("--dataset");
        else if (!strcmp(argv[i], "--out"))     a.out_dir     = next("--out");
        else if (!strcmp(argv[i], "--models"))  a.models_dir  = next("--models");
        else if (!strcmp(argv[i], "--encoder")) a.encoder_dir = next("--encoder");
        else if (!strcmp(argv[i], "--ffmpeg"))  a.ffmpeg      = next("--ffmpeg");
        else if (!strcmp(argv[i], "--force"))   a.force       = true;
        else { fprintf(stderr, "ace-train heartmula-prepare: unknown option %s\n", argv[i]); return 2; }
    }
    try {
        return heartmula_prepare_run(a);
    } catch (const std::exception & e) {
        fprintf(stderr, "heartmula-prepare: %s\n", e.what());
        return 1;
    }
}

// ─── flash-plan-sample ──────────────────────────────────────────────────────
//
// Debugging: the plan stage as compose() runs it (chat prompt with use_abc on, write_plan with the
// given fields), with an optional LM adapter; prints every attempt write_plan rejects and why, then
// the plan it accepts.
static int cmd_flash_plan_sample(int argc, char ** argv) {
    std::string lm_path, lora, caption, lyrics, bpm, duration, keyscale, timesig;
    uint64_t    seed = 1;
    int         depth = 2, takes = 1;
    for (int i = 1; i < argc; i++) {
        const char * k = argv[i];
        const char * v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (!v) { fprintf(stderr, "ace-train flash-plan-sample: %s needs a value\n", k); return 2; }
        if (!strcmp(k, "--lm")) lm_path = v;
        else if (!strcmp(k, "--lora")) lora = v;
        else if (!strcmp(k, "--caption")) caption = v;
        else if (!strcmp(k, "--lyrics")) lyrics = v;
        else if (!strcmp(k, "--bpm")) bpm = v;
        else if (!strcmp(k, "--duration")) duration = v;
        else if (!strcmp(k, "--keyscale")) keyscale = v;
        else if (!strcmp(k, "--timesignature")) timesig = v;
        else if (!strcmp(k, "--seed")) seed = strtoull(v, nullptr, 10);
        else if (!strcmp(k, "--depth")) depth = atoi(v);
        else if (!strcmp(k, "--takes")) takes = atoi(v);
        else { fprintf(stderr, "ace-train flash-plan-sample: unknown option %s\n", k); return 2; }
        i++;
    }
    if (lm_path.empty() || caption.empty()) {
        fprintf(stderr, "usage: ace-train flash-plan-sample --lm <lm.gguf> --caption <text> [--lyrics <text>] [--lora <adapter>]\n"
                        "         [--bpm N] [--duration S] [--keyscale K] [--timesignature T] [--seed 1] [--takes 1] [--depth 2]\n");
        return 2;
    }
    FlashTokenizer tokenizer;
    if (!flash_tokenizer_load(&tokenizer, lm_path.c_str())) { fprintf(stderr, "cannot read the tokenizer\n"); return 1; }
    FlashLM lm{};
    if (!flash_lm_load(&lm, lm_path.c_str(), (int) GGML_PAD(flash::plan_limit + 4608, 256), depth) ||
        (!lora.empty() && !flash_lm_load_lora(&lm, lora.c_str(), 1.0f))) {
        fprintf(stderr, "cannot load the LM or the adapter\n");
        return 1;
    }
    std::atomic<bool>   cancel{ false };
    flash::SongPipeline pipeline(tokenizer, cancel, [](flash::Stage, int, int) {});
    pipeline.on_plan_reject = [](int attempt, const std::string & plan, const char * why) {
        printf("--- attempt %d rejected: %s\n%s\n", attempt, why, plan.c_str());
    };
    std::map<std::string, std::string> given;
    if (!bpm.empty()) given["bpm"] = bpm;
    if (!duration.empty()) given["duration"] = duration;
    if (!keyscale.empty()) given["keyscale"] = flash::quoted_plan_text(keyscale);
    if (!timesig.empty()) given["timesignature"] = flash::quoted_plan_text(timesig);
    const bool compose_rule = given.size() == (duration.empty() ? 0u : 1u);
    const std::string chat = flash::chat_prompt(caption, lyrics, true);
    int ok = 0;
    for (int t = 0; t < takes; t++) {
        std::map<std::string, flash::PlanField> fields;
        flash::Plan plan;
        try {
            const std::string text = pipeline.write_plan(lm, chat, pipeline.plan_recipe(flash::Request{}.plan_sampling), given,
                                                         seed + t, fields, plan, compose_rule);
            printf("=== take %d accepted (bpm %s, key %s, metre %s, duration %g):\n%s\n", t, plan.bpm.c_str(), plan.key.c_str(),
                   plan.metre.c_str(), plan.duration, text.c_str());
            ok++;
        } catch (const std::exception & e) {
            printf("=== take %d failed: %s\n", t, e.what());
        }
    }
    printf("plans: %d of %d complete\n", ok, takes);
    flash_lm_free(&lm);
    return ok == takes ? 0 : 1;
}

// ─── flash-prepare ──────────────────────────────────────────────────────────
//
// Album folder -> Flash LM/DiT training songs (flash/flash-prepare-run.h). TF32 off first, before any
// CUDA context: the driver reads it at creation.
static int cmd_flash_prepare(int argc, char ** argv) {
#ifdef _WIN32
    _putenv_s("NVIDIA_TF32_OVERRIDE", "0");
#else
    setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
#endif
    FlashPrepareArgs a;
    for (int i = 1; i < argc; i++) {
        auto next = [&](const char * w) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "ace-train: %s needs a value\n", w); exit(2); }
            return argv[++i];
        };
        if      (!strcmp(argv[i], "--dataset")) a.dataset = next("--dataset");
        else if (!strcmp(argv[i], "--out"))     a.out     = next("--out");
        else if (!strcmp(argv[i], "--mert"))    a.mert    = next("--mert");
        else if (!strcmp(argv[i], "--head"))    a.head    = next("--head");
        else if (!strcmp(argv[i], "--ffmpeg"))  a.ffmpeg  = next("--ffmpeg");
        else if (!strcmp(argv[i], "--latent-encoder")) a.latent_encoder = next("--latent-encoder");
        else if (!strcmp(argv[i], "--model-registry")) a.model_registry = next("--model-registry");
        else if (!strcmp(argv[i], "--models")) a.models = next("--models");
        else if (!strcmp(argv[i], "--decoder")) a.decoder = next("--decoder");
        else if (!strcmp(argv[i], "--no-bass-patch")) a.no_bass_patch = true;
        else if (!strcmp(argv[i], "--plan-lm")) a.plan_lm = next("--plan-lm");
        else if (!strcmp(argv[i], "--plan-depth")) a.plan_depth = atoi(next("--plan-depth"));
        else { fprintf(stderr, "ace-train flash-prepare: unknown option %s\n", argv[i]); return 2; }
    }
    if (a.dataset.empty() || a.out.empty() || a.mert.empty() || a.head.empty()) {
        fprintf(stderr, "ace-train flash-prepare: --dataset, --out, --mert and --head are required\n");
        return 2;
    }
    if ((!a.latent_encoder.empty() || !a.model_registry.empty() || !a.models.empty()) &&
        (a.latent_encoder.empty() || a.model_registry.empty() || a.models.empty())) {
        fprintf(stderr, "ace-train flash-prepare: --latent-encoder, --model-registry and --models must be set together\n");
        return 2;
    }
    ggml_time_init();
    return flash_prepare_run(a);
}

// ─── flash-rerank ───────────────────────────────────────────────────────────
//
// flash/flash-rerank-run.h. Its own command, not a step of flash-prepare: the scores are merged into the
// manifest after that one ends, and it turns TF32 off for MERT, while the LM runs here as at generation.
static int cmd_flash_rerank(int argc, char ** argv) {
    FlashRerankArgs a;
    for (int i = 1; i < argc; i++) {
        auto next = [&](const char * w) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "ace-train: %s needs a value\n", w); exit(2); }
            return argv[++i];
        };
        if      (!strcmp(argv[i], "--lm"))       a.lm       = next("--lm");
        else if (!strcmp(argv[i], "--corpus"))   a.corpus   = next("--corpus");
        else if (!strcmp(argv[i], "--strength")) a.strength = (float) atof(next("--strength"));
        else { fprintf(stderr, "ace-train flash-rerank: unknown option %s\n", argv[i]); return 2; }
    }
    if (a.lm.empty() || a.corpus.empty() || !(a.strength > 0.0f && a.strength <= 100.0f)) {
        fprintf(stderr, "ace-train flash-rerank: --lm and --corpus are required, and --strength must be above 0, up to 100\n");
        return 2;
    }
    ggml_time_init();
    return flash_rerank_run(a);
}

// ─── heartmula-train ────────────────────────────────────────────────────────
//
// HeartMuLa backbone LoRA (train/heartmula-train-run.h). TF32 off and the
// mul_mat backward arm on before any CUDA context or graph: the frozen weights
// are F16/BF16 and the default arm emits an OUT_PROD CUDA refuses for F16
// (contract section 6.2, G1).
static int cmd_heartmula_train(int argc, char ** argv) {
#ifdef _WIN32
    _putenv_s("NVIDIA_TF32_OVERRIDE", "0");
    _putenv("GGML_BACKWARD_MM=1");
#else
    setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
    setenv("GGML_BACKWARD_MM", "1", 1);
#endif
    HeartmulaTrainArgs a;
    for (int i = 1; i < argc; i++) {
        auto next = [&](const char * w) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "ace-train: %s needs a value\n", w); exit(2); }
            return argv[++i];
        };
        const char * o = argv[i];
        if      (!strcmp(o, "--data"))          a.data_dir    = next(o);
        else if (!strcmp(o, "--out"))           a.out_dir     = next(o);
        else if (!strcmp(o, "--models"))        a.models_dir  = next(o);
        else if (!strcmp(o, "--variant"))       a.variant     = next(o);
        else if (!strcmp(o, "--type"))          a.type        = next(o);
        else if (!strcmp(o, "--global"))        a.global_path = next(o);
        else if (!strcmp(o, "--local"))         a.local_path  = next(o);
        else if (!strcmp(o, "--name"))          a.name        = next(o);
        else if (!strcmp(o, "--selftest"))      a.selftest    = next(o);
        else if (!strcmp(o, "--weights"))       a.weights     = next(o);
        else if (!strcmp(o, "--steps"))         a.steps       = atoll(next(o));
        else if (!strcmp(o, "--rank"))          a.rank        = atoi(next(o));
        else if (!strcmp(o, "--alpha"))         a.alpha       = (float) atof(next(o));
        else if (!strcmp(o, "--lr"))            a.lr          = (float) atof(next(o));
        else if (!strcmp(o, "--weight-decay"))  a.wd          = (float) atof(next(o));
        else if (!strcmp(o, "--grad-accum"))    a.accum       = atoi(next(o));
        else if (!strcmp(o, "--seed"))          a.seed        = strtoull(next(o), nullptr, 10);
        else if (!strcmp(o, "--max-frames"))    a.max_frames  = atoll(next(o));
        else if (!strcmp(o, "--max-grad-norm")) a.clip        = (float) atof(next(o));
        else if (!strcmp(o, "--save-every"))    a.save_every  = atoi(next(o));
        else if (!strcmp(o, "--stop-after"))    a.stop_after  = atoll(next(o));
        else if (!strcmp(o, "--local-chunk"))   a.local_chunk = atoll(next(o));
        else if (!strcmp(o, "--keep-layers"))   { const char * v = next(o); a.keep = strcmp(v, "auto") ? atoi(v) : -2; }
        else if (!strcmp(o, "--attn"))          a.attn        = next(o);
        else if (!strcmp(o, "--lora-dropout"))  a.dropout     = (float) atof(next(o));
        else if (!strcmp(o, "--lora-mlp"))      a.mlp         = true;
        else if (!strcmp(o, "--trigger"))       a.trigger     = next(o);
        else if (!strcmp(o, "--eos"))           a.eos         = true;
        else if (!strcmp(o, "--crop-frames"))   a.crop_frames = atoll(next(o));
        else if (!strcmp(o, "--cb0-weighted"))  a.cb0_weighted = true;
        else if (!strcmp(o, "--eval"))          a.eval.push_back(next(o));
        else if (!strcmp(o, "--eval-samples"))  a.eval_samples = next(o);
        else if (!strcmp(o, "--resume"))        a.resume      = true;
        else { fprintf(stderr, "ace-train heartmula-train: unknown option %s\n", o); return 2; }
    }
    ggml_time_init();
    try {
        return heartmula_train_run(a);
    } catch (const std::exception & e) {
        fprintf(stderr, "heartmula-train: %s\n", e.what());
        return 1;
    }
}

// ─── yue2-preprocess ────────────────────────────────────────────────────────
//
// Folder of audio -> cached YuE2 VAE latents + yue2_preprocess.json, the
// manifest yue2-nar-train reads. Phase 4 of docs/plans/yue2/08-nar-lora-trainer.md,
// native port of the upstream trainer's trainer_core/data.py. All the detail
// (decode routes, cache identity, the channel-major latent layout, the reserved
// codec_ids slot) lives in train/yue2-preprocess-run.h's header.
//
// TF32 IS TURNED OFF HERE, AS THE FIRST STATEMENT, AND THAT PLACEMENT IS LOAD
// BEARING. The CUDA driver reads NVIDIA_TF32_OVERRIDE when the context is
// CREATED, so setting it after anything has touched a backend is a silent
// no-op. On a TF32 cuBLAS handle the YuE2 encoder measures rel-L2 5.0e-2
// against the oracle — 50x its own parity gate, snowballed through six blocks
// (yue2-vae-encode.h's "Precision" note) — and every cached latent would carry
// that with no symptom but a trainer quietly learning the wrong target.
// yue2_preprocess_run() re-checks and REFUSES if it is not set, so moving this
// line fails loudly rather than corrupting a corpus.
//
// No --tf32 escape hatch, for the same reason cmd_yue2_nar_train has none: a
// knob whose only honest setting is "off" is a knob that lies.
static int cmd_yue2_preprocess(int argc, char ** argv) {
#ifdef _WIN32
    _putenv_s("NVIDIA_TF32_OVERRIDE", "0");
#else
    setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
#endif
    Yue2PreprocessArgs a;
    for (int i = 1; i < argc; i++) {
        auto next = [&](const char * w) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "ace-train: %s needs a value\n", w); exit(2); }
            return argv[++i];
        };
        if      (!strcmp(argv[i], "--audio"))           a.audio_dir       = next("--audio");
        else if (!strcmp(argv[i], "--out"))             a.out_dir         = next("--out");
        else if (!strcmp(argv[i], "--models"))          a.models_dir      = next("--models");
        else if (!strcmp(argv[i], "--vae"))             a.vae_arg         = next("--vae");
        else if (!strcmp(argv[i], "--caption-mode"))    a.caption_mode    = next("--caption-mode");
        else if (!strcmp(argv[i], "--default-caption")) a.default_caption = next("--default-caption");
        else if (!strcmp(argv[i], "--only"))            a.only            = next("--only");
        else if (!strcmp(argv[i], "--ffmpeg"))          a.ffmpeg          = next("--ffmpeg");
        else if (!strcmp(argv[i], "--decode"))          a.decode          = next("--decode");
        else if (!strcmp(argv[i], "--clip-seconds"))    a.clip_seconds    = atof(next("--clip-seconds"));
        else if (!strcmp(argv[i], "--tile-frames"))     a.tile_frames     = atoll(next("--tile-frames"));
        else if (!strcmp(argv[i], "--halo-frames"))     a.halo_frames     = atoll(next("--halo-frames"));
        else if (!strcmp(argv[i], "--limit"))           a.limit           = atoi(next("--limit"));
        else if (!strcmp(argv[i], "--force"))           a.force           = true;
        else if (!strcmp(argv[i], "--captions-only"))   a.captions_only   = true;
        else if (!strcmp(argv[i], "--loudness-lufs"))   a.loudness_lufs   = atof(next("--loudness-lufs"));
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { print_usage(); return 0; }
        else { fprintf(stderr, "ace-train: unknown option %s\n", argv[i]); return 2; }
    }
    // --captions-only rewrites the caption/lyrics fields of an EXISTING manifest
    // and nothing else. No audio is read and no VAE is loaded, so --audio and
    // --models are not part of the job: every source row already carries its own
    // path. Demanding them would be a lie about what the run does.
    if (a.captions_only) {
        if (a.out_dir.empty()) {
            fprintf(stderr, "ace-train yue2-preprocess --captions-only: --out <dir> is required "
                            "(the cache holding yue2_preprocess.json)\n");
            return 2;
        }
        ggml_time_init();
        return yue2_preprocess_run(a);
    }
    if (a.audio_dir.empty() || a.out_dir.empty()) {
        fprintf(stderr, "ace-train yue2-preprocess: --audio <folder> and --out <dir> are required\n");
        return 2;
    }
    if (a.models_dir.empty() && a.vae_arg.find("yue2-vae-") == std::string::npos) {
        fprintf(stderr, "ace-train yue2-preprocess: --models <dir> is required "
                        "(or pass --vae <path to a yue2-vae-*.gguf>)\n");
        return 2;
    }
    // MANDATORY: ggml_time_ms() divides by an uninitialised frequency otherwise.
    ggml_time_init();
    return yue2_preprocess_run(a);
}

// ─── yue2-tokenize ──────────────────────────────────────────────────────────
//
// The second half of the yue2-preprocess data path: run Mothersuperior's
// real-audio semantic tokenizer over every source the manifest lists and fill
// the `codec_ids` slot yue2-preprocess reserved and left empty. With it, the
// NAR trainer conditions on ground-truth codes exactly as inference does;
// without it, it trains in the upstream text-only regime.
//
// All the detail — the per-clip slicing, the one-frame alignment resize, the
// RAW-codes-not-token-ids rule, and why the source-level array is a cache and
// never what a clip names — lives in train/yue2-tokenize-run.h's header.
//
// TF32 IS TURNED OFF HERE, AS THE FIRST STATEMENT, for the same load-bearing
// reason cmd_yue2_preprocess does it: the CUDA driver reads
// NVIDIA_TF32_OVERRIDE when the context is CREATED. The tokenizer's parity run
// (yue2-probe --mert-block-parity, 7/7 at 4.0e-3) was gated with it off.
// yue2_tokenize_run() re-checks and REFUSES otherwise.
static int cmd_yue2_tokenize(int argc, char ** argv) {
#ifdef _WIN32
    _putenv_s("NVIDIA_TF32_OVERRIDE", "0");
#else
    setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
#endif
    Yue2TokenizeArgs a;
    for (int i = 1; i < argc; i++) {
        auto next = [&](const char * w) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "ace-train: %s needs a value\n", w); exit(2); }
            return argv[++i];
        };
        if      (!strcmp(argv[i], "--manifest")) a.manifest   = next("--manifest");
        else if (!strcmp(argv[i], "--tok"))      a.tok_path   = next("--tok");
        else if (!strcmp(argv[i], "--models"))   a.models_dir = next("--models");
        else if (!strcmp(argv[i], "--only"))     a.only       = next("--only");
        else if (!strcmp(argv[i], "--ffmpeg"))   a.ffmpeg     = next("--ffmpeg");
        else if (!strcmp(argv[i], "--decode"))   a.decode     = next("--decode");
        else if (!strcmp(argv[i], "--limit"))    a.limit      = atoi(next("--limit"));
        else if (!strcmp(argv[i], "--force"))    a.force      = true;
        else if (!strcmp(argv[i], "--dump-mert")) a.dump_mert = true;
        else if (!strcmp(argv[i], "--dump-mert-blocks")) {
            a.dump_mert = true;
            // Comma-separated block numbers; empty entries ("4,", "4,,8") and out-of-range values are errors.
            for (const char * p = next("--dump-mert-blocks");; ) {
                char *     e;
                const long v = strtol(p, &e, 10);
                if (e == p || v < 0 || v > 255 || (*e && *e != ',')) { fprintf(stderr, "ace-train: --dump-mert-blocks wants e.g. 4,8,12\n"); return 2; }
                a.dump_mert_blocks.push_back((int) v);
                if (!*e) break;
                p = e + 1;
            }
        }
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { print_usage(); return 0; }
        else { fprintf(stderr, "ace-train: unknown option %s\n", argv[i]); return 2; }
    }
    if (a.manifest.empty()) {
        fprintf(stderr, "ace-train yue2-tokenize: --manifest <yue2_preprocess.json> is required\n");
        return 2;
    }
    if (a.tok_path.empty() && a.models_dir.empty()) {
        fprintf(stderr, "ace-train yue2-tokenize: one of --tok <yue2-tok-*.gguf> or --models <dir> is required\n");
        return 2;
    }
    // MANDATORY: ggml_time_ms() divides by an uninitialised frequency otherwise.
    ggml_time_init();
    return yue2_tokenize_run(a);
}

// ─── yue2-guide ─────────────────────────────────────────────────────────────
//
// One file in, one source-guide file out (train/yue2-guide-run.h). TF32 off
// first, for the same reason as yue2-tokenize.
static int cmd_yue2_guide(int argc, char ** argv) {
#ifdef _WIN32
    _putenv_s("NVIDIA_TF32_OVERRIDE", "0");
#else
    setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
#endif
    Yue2GuideArgs a;
    for (int i = 1; i < argc; i++) {
        auto next = [&](const char * w) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "ace-train: %s needs a value\n", w); exit(2); }
            return argv[++i];
        };
        if      (!strcmp(argv[i], "--audio"))  a.audio      = next("--audio");
        else if (!strcmp(argv[i], "--out"))    a.out        = next("--out");
        else if (!strcmp(argv[i], "--tok"))    a.tok_path   = next("--tok");
        else if (!strcmp(argv[i], "--models")) a.models_dir = next("--models");
        else if (!strcmp(argv[i], "--ffmpeg")) a.ffmpeg     = next("--ffmpeg");
        else if (!strcmp(argv[i], "--topk"))   a.topk       = atoi(next("--topk"));
        else if (!strcmp(argv[i], "--lufs"))   a.lufs       = atof(next("--lufs"));
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { print_usage(); return 0; }
        else { fprintf(stderr, "ace-train: unknown option %s\n", argv[i]); return 2; }
    }
    ggml_time_init();
    return yue2_guide_run(a);
}

// ─── yue2-align ─────────────────────────────────────────────────────────────
//
// Native forced alignment: fill the `cursor_words` slot the AR trainer's
// lyric-cursor loss reads, from each source's vocal stem and the manifest's own
// lyrics. This is engine/tools/yue2-cursor-bridge.py and upstream's
// cursor_prep.py — and the torchaudio install behind them — retired.
//
// All the detail (the whole-track rule, the codepoint offsets, why there is no
// cache-skip) lives in train/yue2-align-run.h's header.
//
// --cpu pins the backend BEFORE any context exists, which is the only moment
// it can be pinned: ggml_backend_init_best() is called the first time a model
// is loaded and there is no later override. TF32 is forced off for the GPU
// default, exactly as cmd_yue2_tokenize does it and for the same reason — the
// driver reads NVIDIA_TF32_OVERRIDE when the CUDA context is CREATED, and the
// MMS_FA port's stage gates (14/14) were measured in fp32 with it off.
static int cmd_yue2_align(int argc, char ** argv) {
    Yue2AlignArgs a;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--cpu")) {
            a.cpu = true;
        }
    }
#ifdef _WIN32
    _putenv_s("NVIDIA_TF32_OVERRIDE", "0");
    if (a.cpu) {
        _putenv_s("GGML_BACKEND", "CPU");
    }
#else
    setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
    if (a.cpu) {
        setenv("GGML_BACKEND", "CPU", 1);
    }
#endif
    for (int i = 1; i < argc; i++) {
        auto next = [&](const char * w) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "ace-train: %s needs a value\n", w); exit(2); }
            return argv[++i];
        };
        if      (!strcmp(argv[i], "--manifest")) a.manifest = next("--manifest");
        else if (!strcmp(argv[i], "--mmsfa"))    a.mmsfa    = next("--mmsfa");
        else if (!strcmp(argv[i], "--stems"))    a.stems    = next("--stems");
        else if (!strcmp(argv[i], "--only"))     a.only     = next("--only");
        else if (!strcmp(argv[i], "--limit"))    a.limit    = atoi(next("--limit"));
        else if (!strcmp(argv[i], "--cpu"))      a.cpu      = true;  // already consumed above
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { print_usage(); return 0; }
        else { fprintf(stderr, "ace-train: unknown option %s\n", argv[i]); return 2; }
    }
    // MANDATORY: ggml_time_ms() divides by an uninitialised frequency otherwise.
    ggml_time_init();
    return yue2_align_run(a);
}

// ─── yue2-sheet ─────────────────────────────────────────────────────────────
//
// SheetSage2 lead-sheet transcription: fills the abc/abc_error slot the
// cot=full AR/NAR conditioning (a later phase) reads, from each source's own
// audio. All the detail — the soft-failure convention, why a decode failure
// is deliberately NOT written as abc_error, and why the manifest is rewritten
// after every source rather than once at the end — lives in
// train/yue2-sheet-run.h's header.
static int cmd_yue2_sheet(int argc, char ** argv) {
    Yue2SheetArgs a;
    for (int i = 1; i < argc; i++) {
        auto next = [&](const char * w) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "ace-train: %s needs a value\n", w); exit(2); }
            return argv[++i];
        };
        if      (!strcmp(argv[i], "--manifest")) a.manifest   = next("--manifest");
        else if (!strcmp(argv[i], "--model"))    a.model_path = next("--model");
        else if (!strcmp(argv[i], "--models"))   a.models_dir = next("--models");
        else if (!strcmp(argv[i], "--only"))     a.only       = next("--only");
        else if (!strcmp(argv[i], "--threads"))  a.threads    = atoi(next("--threads"));
        else if (!strcmp(argv[i], "--force"))    a.force      = true;
        else if (!strcmp(argv[i], "--fast"))     a.fast       = true;
        else if (!strcmp(argv[i], "--no-repair")) a.repair    = false;
        else if (!strcmp(argv[i], "--melody-only")) a.melody_only = true;
        else if (!strcmp(argv[i], "--refined"))  a.refined    = true;
        else if (!strcmp(argv[i], "--key-mode")) a.key_mode   = true;
        else if (int gr = sheetsage_register_gate_cli_opt(a.gate_cli, argv[i], i + 1 < argc ? argv[i + 1] : nullptr)) {
            if (gr < 0) { fprintf(stderr, "ace-train: %s needs an integer MIDI pitch 0-127\n", argv[i]); return 2; }
            if (gr == 2) i++;
        }
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { print_usage(); return 0; }
        else { fprintf(stderr, "ace-train: unknown option %s\n", argv[i]); return 2; }
    }
    if (a.manifest.empty()) {
        fprintf(stderr, "ace-train yue2-sheet: --manifest <yue2_preprocess.json> is required\n");
        return 2;
    }
    if (a.model_path.empty() && a.models_dir.empty()) {
        fprintf(stderr, "ace-train yue2-sheet: one of --model <sheetsage2-*.gguf> or --models <dir> is required\n");
        return 2;
    }
    if (!sheetsage_register_gate_cli_valid(a.gate_cli)) {
        fprintf(stderr, "ace-train yue2-sheet: --register-floor needs --octave-register-gate\n");
        return 2;
    }
    // MANDATORY: ggml_time_ms() divides by an uninitialised frequency otherwise.
    ggml_time_init();
    return yue2_sheet_run(a);
}

// ─── yue2-ar-train ──────────────────────────────────────────────────────────
//
// YuE2 AR-half LoRA trainer — the branch that could never be trained before.
// The AR half is YuE2's COMPOSER: it writes the semantic token stream that
// decides melody, phrasing and structure, and the NAR half and the VAE only
// render what it decided. Training it needed ground-truth codec tokens for real
// audio, which did not exist until `ace-train yue2-tokenize` landed.
//
// Implements docs/plans/yue2/14-ar-lora-contract.md; the recipe is
// Mothersuperior's ar_lora_cursor.py (rank 64, lr 1e-4, ACC 2, cosine over
// 3000, warmup 50, grad-norm 1.0, checkpoints from 600 every 200, 50/50 artist
// vs minted). Every default below is that recipe's, unchanged, because nothing
// has been heard yet.
//
// The two environment latches are NOT optional here either, for exactly the
// reasons cmd_yue2_nar_train gives:
//
//   * GGML_BACKWARD_MM=1 rewrites the activation-gradient arm of MUL_MAT's
//     backward from OUT_PROD into an equivalent mul_mat. It latches into a
//     static on FIRST USE, so it has to be set before any backward is built.
//   * NVIDIA_TF32_OVERRIDE=0 — TF32 makes an F32 matmul ~1e-3 accurate, the
//     same order as the defect --fd-check looks for. No --tf32 escape hatch,
//     because a knob whose only honest setting is off is a knob that lies.
static int cmd_yue2_ar_train(int argc, char ** argv) {
    Yue2ArTrainArgs a;
    for (int i = 1; i < argc; i++) {
        auto next = [&](const char * w) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "ace-train: %s needs a value\n", w); exit(2); }
            return argv[++i];
        };
        if      (!strcmp(argv[i], "--lm"))            a.lm_path    = next("--lm");
        else if (!strcmp(argv[i], "--models"))        a.models_dir = next("--models");
        else if (!strcmp(argv[i], "--manifest"))      a.manifest   = next("--manifest");
        else if (!strcmp(argv[i], "--minted"))        a.minted     = next("--minted");
        else if (!strcmp(argv[i], "--allow-no-minted")) a.allow_no_minted = true;
        else if (!strcmp(argv[i], "--out"))           a.out_dir    = next("--out");
        else if (!strcmp(argv[i], "--name"))          a.name       = next("--name");
        else if (!strcmp(argv[i], "--style"))         a.style      = next("--style");
        else if (!strcmp(argv[i], "--lyrics"))        a.lyrics     = next("--lyrics");
        else if (!strcmp(argv[i], "--trigger"))       a.trigger    = next("--trigger");
        else if (!strcmp(argv[i], "--style-template")) a.style_template = yue2_style_template_check(next("--style-template"));
        else if (!strcmp(argv[i], "--sidecars"))      a.sidecars   = strcmp(next("--sidecars"), "off") != 0;
        else if (!strcmp(argv[i], "--target"))        a.target     = next("--target");
        else if (!strcmp(argv[i], "--rank"))          a.rank       = atoll(next("--rank"));
        else if (!strcmp(argv[i], "--alpha"))         a.alpha      = (float) atof(next("--alpha"));
        else if (!strcmp(argv[i], "--seed"))          a.seed       = (uint64_t) atoll(next("--seed"));
        else if (!strcmp(argv[i], "--lr"))            a.lr         = (float) atof(next("--lr"));
        else if (!strcmp(argv[i], "--steps"))         a.steps      = atoll(next("--steps"));
        else if (!strcmp(argv[i], "--warmup"))        a.warmup     = atoll(next("--warmup"));
        else if (!strcmp(argv[i], "--optimizer")) a.optimizer = next("--optimizer");
        else if (!strcmp(argv[i], "--prodigy-d0")) a.prodigy_d0 = (float) atof(next("--prodigy-d0"));
        else if (!strcmp(argv[i], "--muon-lr-scale")) a.muon.lr_scale = (float) atof(next("--muon-lr-scale"));
        else if (!strcmp(argv[i], "--muon-momentum")) a.muon.momentum = (float) atof(next("--muon-momentum"));
        else if (!strcmp(argv[i], "--muon-ns-steps")) a.muon.ns_steps = atoi(next("--muon-ns-steps"));
        else if (!strcmp(argv[i], "--muon-min-dim")) a.muon.min_dim = atoi(next("--muon-min-dim"));
        else if (!strcmp(argv[i], "--muon-bucket")) a.muon.bucket = atoi(next("--muon-bucket"));
        else if (!strcmp(argv[i], "--no-muon-nesterov")) a.muon.nesterov = false;
        else if (!strcmp(argv[i], "--lr-scheduler"))  a.lr_scheduler = next("--lr-scheduler");
        else if (!strcmp(argv[i], "--sched-steps"))   a.sched_steps  = atoll(next("--sched-steps"));
        else if (!strcmp(argv[i], "--grad-accum"))    a.grad_accum   = atoll(next("--grad-accum"));
        else if (!strcmp(argv[i], "--max-grad-norm")) a.max_grad_norm = (float) atof(next("--max-grad-norm"));
        else if (!strcmp(argv[i], "--weight-decay"))  a.weight_decay = (float) atof(next("--weight-decay"));
        // Default to upstream's (0.9, 0.95). Exposed so the divergence that
        // used to be reported in the log can be measured rather than argued.
        else if (!strcmp(argv[i], "--adam-beta1"))    a.adam_beta1   = (float) atof(next("--adam-beta1"));
        else if (!strcmp(argv[i], "--adam-beta2"))    a.adam_beta2   = (float) atof(next("--adam-beta2"));
        else if (!strcmp(argv[i], "--artist-frac"))   a.artist_frac  = atof(next("--artist-frac"));
        else if (!strcmp(argv[i], "--max-len"))       a.max_len      = atoll(next("--max-len"));
        else if (!strcmp(argv[i], "--allow-overtrain")) a.allow_overtrain = true;
        else if (!strcmp(argv[i], "--attn"))          a.attn         = next("--attn");
        else if (!strcmp(argv[i], "--weights"))       a.weights_f32  = strcmp(next("--weights"), "native") != 0;
        else if (!strcmp(argv[i], "--ce-full"))       a.eval_full_vocab = true;
        else if (!strcmp(argv[i], "--ce-slice"))      a.eval_full_vocab = false;
        else if (!strcmp(argv[i], "--chunk"))         a.chunk        = atoll(next("--chunk"));
        else if (!strcmp(argv[i], "--save-every"))    a.save_every   = atoll(next("--save-every"));
        else if (!strcmp(argv[i], "--ckpt-from"))     a.ckpt_from    = atoll(next("--ckpt-from"));
        else if (!strcmp(argv[i], "--eval-every"))    a.eval_every   = atoll(next("--eval-every"));
        else if (!strcmp(argv[i], "--log-every"))     a.log_every    = atoll(next("--log-every"));
        else if (!strcmp(argv[i], "--resume"))        a.resume       = true;
        else if (!strcmp(argv[i], "--cursor-weight")) a.cursor_weight = atof(next("--cursor-weight"));
        else if (!strcmp(argv[i], "--caption-dropout")) a.caption_dropout = (float) atof(next("--caption-dropout"));
        else if (!strcmp(argv[i], "--abc-dropout"))   a.abc_dropout  = (float) atof(next("--abc-dropout"));
        else if (!strcmp(argv[i], "--no-abc"))        a.no_abc       = true;
        else if (!strcmp(argv[i], "--dump-sequence")) {
            a.dump_seq_name = next("--dump-sequence");
            a.dump_seq_mode = next("--dump-sequence");
            a.dump_seq_out  = next("--dump-sequence");
        }
        else if (!strcmp(argv[i], "--fd-check"))      a.fd_check     = atoi(next("--fd-check"));
        else if (!strcmp(argv[i], "--fd-eps"))        a.fd_eps       = atof(next("--fd-eps"));
        else if (!strcmp(argv[i], "--ar-layers"))     a.ar_layers    = atoi(next("--ar-layers"));
        else if (!strcmp(argv[i], "--fd-frames"))     a.fd_frames    = atoll(next("--fd-frames"));
        else if (!strcmp(argv[i], "--forward-check")) a.fwd_check    = atoi(next("--forward-check"));
        else if (!strcmp(argv[i], "--fc-song"))       a.fc_song      = atoll(next("--fc-song"));
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { print_usage(); return 0; }
        else { fprintf(stderr, "ace-train: unknown option %s\n", argv[i]); return 2; }
    }
    if (!yue2_optim_valid(a)) return 2;
    if (a.lm_path.empty() && a.models_dir.empty()) {
        fprintf(stderr, "ace-train yue2-ar-train: one of --lm <yue2-lm-*.gguf> or --models <dir> "
                        "is required\n");
        return 2;
    }
#ifdef _WIN32
    _putenv_s("NVIDIA_TF32_OVERRIDE", "0");
#else
    setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
#endif
#ifdef _WIN32
    _putenv("GGML_BACKWARD_MM=1");
#else
    setenv("GGML_BACKWARD_MM", "1", 1);
#endif
    // MANDATORY: ggml_time_ms() divides by an uninitialised frequency otherwise.
    ggml_time_init();
    return yue2_ar_train_run(a);
}

static int cmd_train_lm(int argc, char ** argv) {
    LmTrainArgs      a;
    LmResumeExplicit saw;   // which identity flags were typed (resume adopt-or-refuse)
    std::string stages_csv, dit_arg, lm_arg, lm_size_arg;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--stages") && i + 1 < argc) stages_csv = argv[++i];
        else if (!strcmp(argv[i], "--tensors") && i + 1 < argc) a.tensors_dir = argv[++i];
        else if (!strcmp(argv[i], "--codes") && i + 1 < argc) a.codes_path = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) a.out_dir = argv[++i];
        else if (!strcmp(argv[i], "--models") && i + 1 < argc) a.models_dir = argv[++i];
        else if (!strcmp(argv[i], "--dit") && i + 1 < argc) dit_arg = argv[++i];
        else if (!strcmp(argv[i], "--lm") && i + 1 < argc) lm_arg = argv[++i];
        else if (!strcmp(argv[i], "--lm-size") && i + 1 < argc) lm_size_arg = argv[++i];
        else if (!strcmp(argv[i], "--init-adapter") && i + 1 < argc) a.init_adapter = argv[++i];
        else if (!strcmp(argv[i], "--rank") && i + 1 < argc) { a.rank = atoi(argv[++i]); saw.rank = true; }
        else if (!strcmp(argv[i], "--alpha") && i + 1 < argc) { a.alpha = atoi(argv[++i]); saw.alpha = true; }
        else if (!strcmp(argv[i], "--lr") && i + 1 < argc) a.lr = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--epochs") && i + 1 < argc) a.epochs = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--grad-accum") && i + 1 < argc) a.grad_accum = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warmup-ratio") && i + 1 < argc) a.warmup_ratio = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--grad-clip") && i + 1 < argc) a.grad_clip = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--weight-decay") && i + 1 < argc) a.weight_decay = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) a.seed = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--target-loss") && i + 1 < argc) a.target_loss = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--order") && i + 1 < argc) a.order = argv[++i];
        else if (!strcmp(argv[i], "--max-len") && i + 1 < argc) a.max_len = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--vram-reserve-mb") && i + 1 < argc) a.vram_reserve_mb = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--low-vram") && i + 1 < argc) a.low_vram = argv[++i];
        else if (!strcmp(argv[i], "--attn-head-block") && i + 1 < argc) a.attn_head_block = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--lm-chunk") && i + 1 < argc) a.chunk = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--weights") && i + 1 < argc) { a.weights = argv[++i]; saw.weights = true; }
        else if (!strcmp(argv[i], "--optimizer") && i + 1 < argc) a.optimizer = argv[++i];
        else if (!strcmp(argv[i], "--prodigy-d0") && i + 1 < argc) { a.prodigy_d0 = atof(argv[++i]); saw.prodigy_d0 = true; }
        else if (!strcmp(argv[i], "--muon-lr-scale") && i + 1 < argc) a.muon_lr_scale = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--muon-momentum") && i + 1 < argc) a.muon_momentum = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--muon-ns-steps") && i + 1 < argc) a.muon_ns_steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--muon-min-dim") && i + 1 < argc) a.muon_min_dim = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--muon-bucket") && i + 1 < argc) a.muon_bucket = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--no-muon-nesterov")) a.muon_nesterov = false;
        else if (!strcmp(argv[i], "--adapter-type") && i + 1 < argc) { a.adapter_type = argv[++i]; saw.adapter_type = true; }
        else if (!strcmp(argv[i], "--lokr-dim") && i + 1 < argc) { a.lokr_dim = atoi(argv[++i]); saw.lokr_dim = true; }
        else if (!strcmp(argv[i], "--lokr-alpha") && i + 1 < argc) { a.lokr_alpha = (float) atof(argv[++i]); saw.lokr_alpha = true; }
        else if (!strcmp(argv[i], "--lokr-factor") && i + 1 < argc) { a.lokr_factor = atoi(argv[++i]); saw.lokr_factor = true; }
        else if (!strcmp(argv[i], "--no-lokr-decompose-both")) a.lokr_decompose_both = false;
        else if (!strcmp(argv[i], "--bwd") && i + 1 < argc) a.bwd = argv[++i];
        else if (!strcmp(argv[i], "--attn") && i + 1 < argc) a.attn = argv[++i];
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) a.batch = argv[++i];
        else if (!strcmp(argv[i], "--trigger") && i + 1 < argc) a.trigger = argv[++i];
        else if (!strcmp(argv[i], "--trigger-position") && i + 1 < argc) a.trigger_position = argv[++i];
        else if (!strcmp(argv[i], "--caption-dropout") && i + 1 < argc) a.caption_dropout = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--reg-codes") && i + 1 < argc) {
            // Comma-separated so one flag can name several artists. Windows
            // paths carry ':' and '\' but never ',' in practice, and an empty
            // field is dropped rather than turned into a bogus lookup.
            const std::string csv = argv[++i];
            size_t            p0  = 0;
            while (p0 <= csv.size()) {
                const size_t      p1 = csv.find(',', p0);
                const std::string one = csv.substr(p0, (p1 == std::string::npos ? csv.size() : p1) - p0);
                if (!one.empty()) a.reg_codes.push_back(one);
                if (p1 == std::string::npos) break;
                p0 = p1 + 1;
            }
        }
        else if (!strcmp(argv[i], "--reg-songs") && i + 1 < argc) a.reg_songs = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reg-every") && i + 1 < argc) a.reg_every = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reg-topk") && i + 1 < argc) a.reg_topk = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reg-prior-dir") && i + 1 < argc) a.reg_prior_dir = argv[++i];
        else if (!strcmp(argv[i], "--reg-teacher") && i + 1 < argc) a.reg_teacher = argv[++i];
        else if (!strcmp(argv[i], "--milestone-step") && i + 1 < argc) a.milestone_step = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--milestone-keep") && i + 1 < argc) a.milestone_keep = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--limit") && i + 1 < argc) a.limit = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--loss-on-cot")) a.loss_on_cot = true;
        else if (!strcmp(argv[i], "--no-loss-on-cot")) a.loss_on_cot = false;
        else if (!strcmp(argv[i], "--artist-token") && i + 1 < argc) a.artist_token = argv[++i];
        else if (!strcmp(argv[i], "--artist-token-k") && i + 1 < argc) a.artist_k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--artist-token-init") && i + 1 < argc) a.artist_init = argv[++i];
        else if (!strcmp(argv[i], "--artist-token-only")) a.artist_only = true;
        else if (!strcmp(argv[i], "--artist-token-lr") && i + 1 < argc) a.artist_lr = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--prefix-n") && i + 1 < argc) a.prefix_n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--prefix-sigma") && i + 1 < argc) a.prefix_sigma = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--rslora")) { a.rslora = true; saw.rslora = true; }
        else if (!strcmp(argv[i], "--dora")) { a.dora = true; saw.method = true; }
        else if (!strcmp(argv[i], "--hira")) { a.hira = true; saw.method = true; }
        else if (!strcmp(argv[i], "--loha")) { a.loha = true; saw.method = true; }
        else if (!strcmp(argv[i], "--hra")) { a.hra = true; saw.method = true; }
        else if (!strcmp(argv[i], "--pissa")) a.pissa = true;
        else if (!strcmp(argv[i], "--hot-pizza") || !strcmp(argv[i], "--hot-pissa")) { a.pissa = true; a.hot_pizza = true; }
        else if (!strcmp(argv[i], "--pissa-cache-dir") && i + 1 < argc) a.pissa_cache_dir = argv[++i];
        else if (!strcmp(argv[i], "--pissa-frozen-f16")) a.pissa_f16 = true;
        else if (!strcmp(argv[i], "--pissa-oversample") && i + 1 < argc) a.pissa_oversample = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--pissa-iters") && i + 1 < argc) a.pissa_iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--lora-plus-ratio") && i + 1 < argc) a.lora_plus_ratio = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--no-milestones")) a.milestone_step = 0.0f;
        else if (!strcmp(argv[i], "--overwrite")) a.overwrite = true;
        else if (!strcmp(argv[i], "--self-test")) a.self_test = true;
        else if (!strcmp(argv[i], "--jsonl")) g_jsonl = true;
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { print_usage(); return 0; }
        else {
            fprintf(stderr, "ace-train train-lm: unknown option '%s'\n", argv[i]);
            print_usage();
            return 2;
        }
    }

    // ── stages ──────────────────────────────────────────────────────────
    if (!stages_csv.empty()) {
        const bool want_ex = stages_csv.find("extract") != std::string::npos;
        const bool want_tr = stages_csv.find("train") != std::string::npos;
        const bool want_xp = stages_csv.find("export") != std::string::npos;
        a.stages.clear();
        if (want_ex) a.stages.push_back("extract");
        if (want_tr) a.stages.push_back("train");
        if (want_xp) a.stages.push_back("export");
        if (a.stages.empty()) {
            fprintf(stderr, "ace-train train-lm: --stages must name at least one of extract,train,export\n");
            return 2;
        }
    }

    // ── resume (--init-adapter): adopt the source run's identity ─────────
    //
    // BEFORE the sanity/lever checks so they validate the ADOPTED values, and
    // before model resolution so the lm_size refuse below can use the source's
    // recorded size. Explicit CLI contradictions exit 2 inside prepare.
    LmResumeSource resume_src;
    if (!a.init_adapter.empty()) {
        std::string err;
        if (!lm_resume_prepare(&a, saw, &resume_src, &err)) {
            fprintf(stderr, "ace-train train-lm: %s\n", err.c_str());
            return 2;
        }
        a.init_from_loss = resume_src.saved_loss;
        if (!lm_size_arg.empty() && !resume_src.lm_size.empty() && lm_size_arg != resume_src.lm_size) {
            fprintf(stderr,
                    "ace-train train-lm: --init-adapter %s was trained on a %s base but --lm-size says %s — "
                    "a resumed adapter must stay on its own base size\n",
                    a.init_adapter.c_str(), resume_src.lm_size.c_str(), lm_size_arg.c_str());
            return 2;
        }
        fprintf(stderr,
                "[train-lm] resuming %s (%s, saved_loss %.4f @ epoch %d) — identity adopted from its log\n",
                a.init_adapter.c_str(), resume_src.adapter_type.c_str(), resume_src.saved_loss,
                resume_src.saved_epoch);
        fprintf(stderr, "[train-lm] --epochs %d is ADDITIONAL: this run's epoch 1 is cumulative epoch %d, cap = cumulative %d\n",
                a.epochs, resume_src.saved_epoch + 1, resume_src.saved_epoch + a.epochs);
    }

    // ── parameterization exclusivity (the train-dit block, dit-train-run.h) ─
    //
    // AFTER lm_resume_prepare, so a resumed run validates the ADOPTED method
    // rather than the empty CLI. A refusal names the conflicting pair; nothing
    // here is coerced.
    if (a.hra && (a.adapter_type != "lora" || a.dora || a.hira || a.loha || a.pissa || a.rslora)) {
        fprintf(stderr, "ace-train train-lm: --hra is its own parameterization: plain LoRA slot, not with "
                        "--dora/--hira/--loha/--pissa/--rslora\n");
        return 2;
    }
    if (a.hra && (a.rank < 2 || (a.rank % 2) != 0)) {
        fprintf(stderr, "ace-train train-lm: --hra needs an even --rank (reflection pairs start as the identity, "
                        "which is what makes step 0 the frozen base)\n");
        return 2;
    }
    if (a.pissa && (a.adapter_type != "lora" || a.dora || a.hira || a.loha)) {
        fprintf(stderr, "ace-train train-lm: --pissa is an initialisation for the plain LoRA parameterization "
                        "only\n");
        return 2;
    }
    if (a.pissa && !a.init_adapter.empty()) {
        fprintf(stderr, "ace-train train-lm: --pissa cannot --init-adapter: the init rewrites A/B from the base "
                        "weight's singular vectors, discarding everything the source run learned\n");
        return 2;
    }
    if (a.loha && (a.adapter_type != "lora" || a.dora || a.hira)) {
        fprintf(stderr, "ace-train train-lm: --loha applies to the LoRA parameterization only and cannot combine "
                        "with --dora or --hira\n");
        return 2;
    }
    if (a.hira && (a.adapter_type != "lora" || a.dora)) {
        fprintf(stderr, "ace-train train-lm: --hira applies to the LoRA parameterization only and cannot combine "
                        "with --dora\n");
        return 2;
    }
    if (a.dora && a.adapter_type != "lora") {
        fprintf(stderr, "ace-train train-lm: --dora applies to the LoRA parameterization only (LoKr has no "
                        "per-row direction to rescale)\n");
        return 2;
    }
    if (a.rslora && a.adapter_type != "lora") {
        fprintf(stderr, "ace-train train-lm: --rslora applies to the LoRA parameterization only (LoKr's scale is "
                        "alpha/dim by LyCORIS rule)\n");
        return 2;
    }
    // HiRA and LoHa have no unmerged runtime path (the delta is a full [in,out]
    // tensor per module PER TOKEN) and the AS1.5 planner LM has no merge mode
    // at all — lm-adapter.h is runtime-only. The training path is real and
    // FD-gated, and the file is a valid LyCORIS/PEFT artefact, so this is a
    // WARNING and not a refusal; but the adapter will not load in HOT-Step and
    // the user has to hear that before the run, not after it.
    if (a.hira || a.loha) {
        fprintf(stderr,
                "ace-train train-lm: WARNING — --%s trains, but the AS1.5 planner LM has no merge path and its\n"
                "  runtime loader refuses non-low-rank deltas, so THIS ENGINE WILL NOT LOAD the resulting\n"
                "  adapter. The export is a valid LyCORIS/PEFT file for external tools. For an adapter you can\n"
                "  render with, use --dora or --rslora here, or mm3-lm-train (which has merge mode).\n",
                a.hira ? "hira" : "loha");
    }

    // ── numeric sanity (the server clamps these too; be defensive) ───────
    if (a.rank < 1 || a.rank > 256 || a.alpha < 1 || a.alpha > 1024 || a.epochs < 1 || a.epochs > 200 ||
        a.grad_accum < 1 || a.grad_accum > 64 || a.lr <= 0.0f || a.lr > 1.0f || a.grad_clip < 0.0f ||
        a.warmup_ratio < 0.0f || a.warmup_ratio > 0.5f || a.weight_decay < 0.0f || a.weight_decay > 1.0f ||
        a.target_loss < 0.0f || a.target_loss > 20.0f || a.milestone_keep < 0 || a.milestone_keep > 64 ||
        a.vram_reserve_mb < 0 || (a.max_len != 0 && (a.max_len < 512 || a.max_len > 16384))) {
        fprintf(stderr, "ace-train train-lm: numeric option out of range\n");
        return 2;
    }
    if (a.order != "shuffle" && a.order != "fixed") {
        fprintf(stderr, "ace-train train-lm: --order must be shuffle|fixed\n");
        return 2;
    }
    // "replace" never applies the tag during preprocessing (preprocess-run.h:203),
    // so an adapter trained from it carried no trigger and must not claim one.
    if (!a.trigger_position.empty() && a.trigger_position != "prepend" && a.trigger_position != "append") {
        fprintf(stderr, "ace-train train-lm: --trigger-position must be prepend|append\n");
        return 2;
    }
    if (a.trigger.size() > 128) {
        fprintf(stderr, "ace-train train-lm: --trigger must be 128 characters or fewer\n");
        return 2;
    }
    if (a.low_vram != "auto" && a.low_vram != "on" && a.low_vram != "off") {
        fprintf(stderr, "ace-train train-lm: --low-vram must be auto|on|off\n");
        return 2;
    }
    if (a.attn_head_block < -1 || a.attn_head_block > 128 || a.chunk < 16 || a.chunk > 1024) {
        fprintf(stderr, "ace-train train-lm: --attn-head-block must be -1..128 and --lm-chunk 16..1024\n");
        return 2;
    }

    // ── Levers C and D (2026-09-02) ─────────────────────────────────────
    //
    // Everything checkable without a model load is checked here, so the server
    // never pays an engine stop/restart for a typo. The two that cannot be:
    // "--caption-dropout needs a trigger" (the trigger may come from the
    // variant's preprocess_meta.json, read in lm_train_main) and "prior
    // preservation needs the low-VRAM path" (the mode is chosen against live
    // free VRAM). Both refuse at exit 2 from there instead.
    if (a.caption_dropout < 0.0f || a.caption_dropout > 1.0f) {
        fprintf(stderr, "ace-train train-lm: --caption-dropout must be 0..1\n");
        return 2;
    }
    // Checked even with prior preservation OFF: a preset that carries a typo'd
    // --reg-teacher should say so rather than be silently ignored the day
    // someone adds --reg-every next to it.
    if (a.reg_teacher != "cached" && a.reg_teacher != "live") {
        fprintf(stderr, "ace-train train-lm: --reg-teacher must be cached|live (got '%s')\n",
                a.reg_teacher.c_str());
        return 2;
    }
    if (!a.reg_codes.empty() && a.reg_every <= 0) {
        fprintf(stderr, "ace-train train-lm: --reg-codes was given but --reg-every is 0 (prior preservation off) — "
                        "pass --reg-every 3 for bghira's 1 prior step per 2 style steps\n");
        return 2;
    }
    if (a.optimizer != "adamw" && a.optimizer != "muon" && a.optimizer != "prodigy") {
        fprintf(stderr, "ace-train train-lm: --optimizer must be adamw, muon or prodigy (got %s)\n", a.optimizer.c_str());
        return 2;
    }
    if (a.prodigy_d0 <= 0.0) {
        fprintf(stderr, "ace-train train-lm: --prodigy-d0 must be > 0\n");
        return 2;
    }
    if (a.reg_every > 0) {
        if (a.reg_codes.empty()) {
            fprintf(stderr, "ace-train train-lm: --reg-every %d needs --reg-codes <path[,path...]> — one or more "
                            "OTHER artists' lm_codes.jsonl to hold the base still against\n", a.reg_every);
            return 2;
        }
        // reg_every 1 would make EVERY step a prior step and train no style at
        // all; 2 is the densest ratio that still trains the album.
        if (a.reg_every < 2) {
            fprintf(stderr, "ace-train train-lm: --reg-every must be 0 (off) or >= 2 — at 1 every micro-step "
                            "would be a prior step and the album would never be trained\n");
            return 2;
        }
        // At --grad-accum 1 every reg micro-step is its OWN optimizer window, so
        // that window contains zero style micro-steps and `step.loss` — the
        // number the Training Studio charts — would be published as a fabricated
        // 0.0 between real losses. From 2 up it cannot happen: reg steps are at
        // least 2 apart, so a window of >= 2 always holds a style step, and the
        // final short window lands on the last micro-step, which is a style step
        // by construction (micro_per_ep is never a multiple of reg_every).
        // Refused rather than papered over, because the alternative is inventing
        // a loss to report for a window that measured none.
        if (a.grad_accum < 2) {
            fprintf(stderr, "ace-train train-lm: --reg-every needs --grad-accum >= 2 (got %d) — at 1 every "
                            "prior step is its own optimizer step, so that step would report a style loss "
                            "it never measured\n",
                    a.grad_accum);
            return 2;
        }
        if (a.reg_songs < 1 || a.reg_songs > 512) {
            fprintf(stderr, "ace-train train-lm: --reg-songs must be 1..512\n");
            return 2;
        }
        if (a.reg_topk < 1 || a.reg_topk > LM_CAPTURE_K_MAX) {
            fprintf(stderr, "ace-train train-lm: --reg-topk must be 1..%d\n", LM_CAPTURE_K_MAX);
            return 2;
        }
        for (size_t i = 0; i < a.reg_codes.size(); i++) {
            if (!pm_file_exists(a.reg_codes[i])) {
                fprintf(stderr, "ace-train train-lm: --reg-codes entry not found: %s\n", a.reg_codes[i].c_str());
                return 2;
            }
            // --codes is defaulted from --tensors further down, so compare
            // against both spellings or the check misses the common invocation.
            const std::string own = a.codes_path.empty()
                                        ? (a.tensors_dir.empty() ? std::string()
                                                                 : lm_join(a.tensors_dir, "lm_codes.jsonl"))
                                        : a.codes_path;
            if (!own.empty() && a.reg_codes[i] == own) {
                fprintf(stderr, "ace-train train-lm: --reg-codes names the SAME file as --codes (%s). Prior "
                                "preservation exists to hold the base still on OTHER material; regularising "
                                "against the album being trained is a no-op dressed as a safeguard.\n",
                        own.c_str());
                return 2;
            }
        }
        if (a.low_vram == "off") {
            fprintf(stderr, "ace-train train-lm: --reg-every requires the low-VRAM/checkpointed path (the base "
                            "distribution capture reuses its chunked head) — drop --low-vram off\n");
            return 2;
        }
    }

    // ── speed levers (2026-07-28 plan §2.1) ─────────────────────────────
    //
    // Every one of these is raised BEFORE any model load, so the server never
    // pays an engine stop/restart for a bad flag.
    if (a.weights != "f32-window" && a.weights != "bf16") {
        fprintf(stderr, "ace-train train-lm: --weights must be f32-window|bf16\n");
        return 2;
    }
    if (!bwd_valid(a.bwd)) {
        fprintf(stderr, "ace-train train-lm: --bwd must be outprod|mm\n");
        return 2;
    }
    if (a.attn != "exact" && a.attn != "flash" && a.attn != "flash-f32") {
        fprintf(stderr, "ace-train train-lm: --attn must be exact|flash|flash-f32\n");
        return 2;
    }
    // D3: COLLISION, refused rather than coerced — the same shape as the
    // --weights bf16 / --bwd mm refusal below.
    //
    // Head blocking exists for one reason: to cap the `3 * hb * S^2 * 4` bytes
    // of score/softmax state soft_max_ext_back holds live. The fused op has no
    // S^2 term at all, so under --attn flash the blocking would buy nothing and
    // cost four ggml_acc reassembly copies per layer — and there is no fused
    // head-blocked graph to run either way (lm_attn_head_blocked asserts).
    // Refused HERE, before the model load, rather than silently ignored: a flag
    // that reads as "set" in the log while doing nothing is the dead-knob
    // failure mode this codebase has been burned by repeatedly.
    if (a.attn != "exact" && a.attn_head_block > 0) {
        fprintf(stderr,
                "ace-train train-lm: --attn %s cannot be combined with --attn-head-block %d.\n"
                "  Head blocking caps the [S,S] score/softmax transient; the fused attention ops never\n"
                "  materialise one, so blocking costs four acc copies per layer and saves nothing.\n"
                "  Drop --attn-head-block (or pass 0), or use --attn exact.\n",
                a.attn.c_str(), a.attn_head_block);
        return 2;
    }
    // COLLISION, refused rather than coerced.
    //
    // `--weights bf16` (lm-bf16.h, Lever A) reaches the SAME mul_mat backward by
    // a different route: it lets ggml build the out_prod form and then rewrites
    // those nodes in place, asserting EXACTLY 7 rewrites / 0 skipped / 0 residual
    // per segment (its S18 tripwire). `--bwd mm` makes ggml emit mul_mat directly,
    // so the surgery finds nothing to rewrite and the tripwire GGML_ABORTs — which
    // is the tripwire doing its job, but it would abort mid-run, after the model
    // load, rather than here.
    //
    // There is no version of this pair worth building: on the f32-window path
    // `--bwd mm` has nothing to gain either, because the weight it transposes is
    // the F32 window, so the GEMM stays F32/TF32 and the extra `cont` is pure
    // cost. The LM already solved this problem its own way; `--bwd mm` is a win
    // for train-dit, whose bf16 mirror has no such surgery.
    if (a.weights == "bf16" && a.bwd == "mm") {
        fprintf(stderr,
                "ace-train train-lm: --weights bf16 and --bwd mm are two routes to the SAME\n"
                "  mul_mat backward and cannot be combined. --weights bf16 rewrites ggml's out_prod\n"
                "  nodes in place and asserts it found exactly 7 per segment (lm-bf16.h S18); --bwd mm\n"
                "  makes ggml emit mul_mat directly, so that surgery finds nothing and aborts the run.\n"
                "  Use --weights bf16 (it already gives you the BF16 tensor-core backward) or pair\n"
                "  --bwd mm with --weights f32-window.\n");
        return 2;
    }
    int batch_n = 1;
    if (a.batch != "auto") {
        char *     end = nullptr;
        const long bv  = strtol(a.batch.c_str(), &end, 10);
        if (!end || *end != '\0' || bv < 1 || bv > 8) {
            fprintf(stderr, "ace-train train-lm: --batch must be 1..8 or auto\n");
            return 2;
        }
        batch_n = (int) bv;
    }
    // bf16 has no F32 mirror to fall back on, so it is only meaningful under
    // checkpointing. An explicit `--low-vram off` is a direct contradiction,
    // not something to silently override.
    if (a.weights == "bf16" && a.low_vram == "off") {
        fprintf(stderr, "ace-train train-lm: --weights bf16 requires low-VRAM mode "
                        "(the naive path mirrors every weight to F32) — drop --low-vram off\n");
        return 2;
    }
    // LEVER B IS NOT BUILT — see the §6.1 Phase-0 measurement, and read the
    // numbers rather than the headline, because they are more equivocal than a
    // one-word verdict suggests. Batching cannot make the GEMMs cheaper (S7);
    // its whole win is spreading per-micro-step HOST cost over B samples, so the
    // design made it conditional on that cost reaching 10 %. Measured
    // (HOTSTEP_LM_PHASE_TIMER=1, 20 micro-steps, S=2427):
    //
    //   4B  low-VRAM: build 2.35 % + reset 0.01 % + plan 0.20 % + submit 6.75 %
    //                 = 9.31 % — under the bar even counting all of submit.
    //   0.6B low-VRAM: 7.43 + 0.03 + 0.35 + 12.43 = 20.24 %, BUT `submit` is an
    //                 upper bound (async launches absorb GPU wait when the queue
    //                 backs up), so the true figure is bracketed [7.81 %,
    //                 20.24 %] — the bar sits INSIDE the bracket. Inconclusive,
    //                 not a miss.
    //
    // So: definitively closed at 4B (the case that costs real wall clock), and
    // unresolved at 0.6B low-VRAM — which is the narrowest slice there is, since
    // 0.6B runs naive by default and is FASTER that way (257 vs 368 ms). Not
    // worth ~600 lines through the hottest code in the trainer on that basis.
    // Accepting the flag and silently packing batches of 1 is exactly the
    // failure mode S18 forbids, so this refuses loudly instead.
    //
    // THIS CHECK RUNS BEFORE THE --low-vram INTERACTION BELOW, deliberately.
    // `--batch 2 --low-vram off` used to answer "--batch >1 requires low-VRAM
    // mode", which sends the user off to fix something that still would not
    // work. The unconditional refusal is the true reason, so it speaks first.
    if (a.batch == "auto" || batch_n > 1) {
        fprintf(stderr,
                "ace-train train-lm: --batch %s is not supported in this build.\n"
                "  Micro-batching was never written. It cannot make the maths cheaper — it only\n"
                "  spreads per-micro-step host overhead over B samples, and that overhead measures\n"
                "  9.3%% at 4B (under the 10%% bar the design required) and at most 20%% at 0.6B in\n"
                "  low-VRAM mode, which is a mode 0.6B does not need. Use --grad-accum instead — it\n"
                "  changes the effective batch size with none of the padding waste.\n",
                a.batch.c_str());
        return 2;
    }
    // Kept for the day Lever B is built: at that point this is the rule, and
    // until then it is unreachable-by-construction rather than wrong.
    if ((a.batch == "auto" || batch_n > 1) && a.low_vram == "off") {
        fprintf(stderr, "ace-train train-lm: --batch >1 requires low-VRAM mode — drop --low-vram off\n");
        return 2;
    }

    // ── model resolution (same rule as preprocess) ──────────────────────
    ModelRegistry reg;
    if (!a.models_dir.empty()) {
        registry_scan(&reg, a.models_dir.c_str());
    }
    if (!lm_arg.empty()) {
        std::string name;
        if (!resolve_model(lm_arg, reg.lm, false, a.lm_path, name)) {
            fprintf(stderr, "ace-train train-lm: cannot resolve --lm '%s' in %s\n", lm_arg.c_str(),
                    a.models_dir.c_str());
            return 2;
        }
        a.lm_name = name;
        // Resume base check: same SIZE is a hard rule (the shapes differ);
        // a different file of the same size (quant/bf16 variant) only warns.
        if (!a.init_adapter.empty() && !resume_src.lm_size.empty()) {
            const std::string token = "-" + resume_src.lm_size + "-";
            if (a.lm_name.find(token) == std::string::npos) {
                fprintf(stderr,
                        "ace-train train-lm: --init-adapter %s was trained on a %s base but --lm resolved to %s — "
                        "a resumed adapter must stay on its own base size\n",
                        a.init_adapter.c_str(), resume_src.lm_size.c_str(), a.lm_name.c_str());
                return 2;
            }
            const std::string src_base = resume_src.lm_path.substr(resume_src.lm_path.find_last_of("/\\") + 1);
            if (!src_base.empty() && src_base != a.lm_name) {
                fprintf(stderr, "[train-lm] note: resuming on %s; the source run used %s (same size — proceeding)\n",
                        a.lm_name.c_str(), src_base.c_str());
            }
        }
    }
    if (!dit_arg.empty()) {
        std::string name;
        if (!resolve_model(dit_arg, reg.dit, false, a.dit_path, name)) {
            fprintf(stderr, "ace-train train-lm: cannot resolve --dit '%s' in %s\n", dit_arg.c_str(),
                    a.models_dir.c_str());
            return 2;
        }
    }

    // ── required arguments per stage ────────────────────────────────────
    if (a.self_test) {
        if (a.lm_path.empty()) {
            fprintf(stderr, "ace-train train-lm --self-test: --lm is required\n");
            return 2;
        }
    } else {
        if (lm_has_stage(a, "extract") && a.tensors_dir.empty()) {
            fprintf(stderr, "ace-train train-lm: --tensors is required for the extract stage\n");
            return 2;
        }
        if (lm_has_stage(a, "train") && a.lm_path.empty()) {
            fprintf(stderr, "ace-train train-lm: --lm is required for the train stage\n");
            return 2;
        }
        if ((lm_has_stage(a, "train") || lm_has_stage(a, "export")) && a.out_dir.empty()) {
            fprintf(stderr, "ace-train train-lm: --out is required for the train/export stages\n");
            return 2;
        }
    }
    if (a.codes_path.empty()) {
        if (a.tensors_dir.empty()) {
            if (!a.self_test) {
                fprintf(stderr, "ace-train train-lm: --codes or --tensors is required\n");
                return 2;
            }
        } else {
            a.codes_path = lm_join(a.tensors_dir, "lm_codes.jsonl");
        }
    }

    // ── lm_size label ───────────────────────────────────────────────────
    if (!lm_size_arg.empty()) {
        a.lm_size = lm_size_arg;
    } else if (!a.lm_path.empty()) {
        const Qwen3LMConfig c = qw3lm_load_config(a.lm_path.c_str(), !ends_with_gguf(a.lm_path.c_str()));
        a.lm_size             = lm_size_label_from_config(c);
    }

    // MUST precede every model load and graph build — the ggml patch latches
    // GGML_BACKWARD_MM on the first backward it emits.
    bwd_apply(a.bwd, /*metal_mm=*/false);

    // MANDATORY: ggml_time_ms() divides by an uninitialised frequency otherwise.
    ggml_time_init();
    return lm_train_main(a);
}

// ─── train-dit (plan §2.1) ──────────────────────────────────────────────────

static int cmd_train_dit(int argc, char ** argv) {
    DitTrainArgs      a;
    DitResumeExplicit saw;   // which identity flags were typed (resume adopt-or-refuse)
    std::string  stages_csv, dit_arg;
    bool         safety_user = false;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--stages") && i + 1 < argc) stages_csv = argv[++i];
        else if (!strcmp(argv[i], "--tensors") && i + 1 < argc) a.tensors_dir = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) a.out_dir = argv[++i];
        else if (!strcmp(argv[i], "--models") && i + 1 < argc) a.models_dir = argv[++i];
        else if (!strcmp(argv[i], "--dit") && i + 1 < argc) dit_arg = argv[++i];
        else if (!strcmp(argv[i], "--init-adapter") && i + 1 < argc) a.init_adapter = argv[++i];
        else if (!strcmp(argv[i], "--pause-at") && i + 1 < argc) a.pause_at = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--checkpoint-every") && i + 1 < argc) a.checkpoint_every = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--resume-state") && i + 1 < argc) a.resume_state = argv[++i];
        else if (!strcmp(argv[i], "--params-file") && i + 1 < argc) a.params_file = argv[++i];
        else if (!strcmp(argv[i], "--params-rev") && i + 1 < argc) a.params_rev = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--adapter-type") && i + 1 < argc) { a.adapter_type = argv[++i]; saw.adapter_type = true; }
        else if (!strcmp(argv[i], "--rank") && i + 1 < argc) { a.rank = atoi(argv[++i]); saw.rank = true; }
        else if (!strcmp(argv[i], "--alpha") && i + 1 < argc) { a.alpha = atoi(argv[++i]); saw.alpha = true; }
        else if (!strcmp(argv[i], "--lokr-dim") && i + 1 < argc) { a.lokr_dim = atoi(argv[++i]); saw.lokr_dim = true; }
        else if (!strcmp(argv[i], "--lokr-alpha") && i + 1 < argc) { a.lokr_alpha = (float) atof(argv[++i]); saw.lokr_alpha = true; }
        else if (!strcmp(argv[i], "--lokr-factor") && i + 1 < argc) { a.lokr_factor = atoi(argv[++i]); saw.lokr_factor = true; }
        else if (!strcmp(argv[i], "--lokr-decompose-both")) a.lokr_decompose_both = true;
        else if (!strcmp(argv[i], "--no-lokr-decompose-both")) a.lokr_decompose_both = false;
        else if (!strcmp(argv[i], "--layers") && i + 1 < argc) { a.layers = atoi(argv[++i]); saw.layers = true; }
        else if (!strcmp(argv[i], "--target-mlp")) { a.target_mlp = true; saw.target_mlp = true; }
        else if (!strcmp(argv[i], "--no-target-mlp")) { a.target_mlp = false; saw.target_mlp = true; }
        else if (!strcmp(argv[i], "--dora")) a.dora = true;
        else if (!strcmp(argv[i], "--hira")) a.hira = true;
        else if (!strcmp(argv[i], "--loha")) a.loha = true;
        else if (!strcmp(argv[i], "--pissa")) a.pissa = true;
        else if (!strcmp(argv[i], "--hra")) a.hra = true;
        else if (!strcmp(argv[i], "--pissa-oversample") && i + 1 < argc) a.pissa_oversample = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--pissa-iters") && i + 1 < argc) a.pissa_iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--rslora")) a.rslora = true;
        else if (!strcmp(argv[i], "--lora-plus-ratio") && i + 1 < argc) a.lora_plus_ratio = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--artist-token") && i + 1 < argc) a.artist_token = argv[++i];
        else if (!strcmp(argv[i], "--artist-token-k") && i + 1 < argc) a.artist_k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--artist-token-only")) a.artist_only = true;
        else if (!strcmp(argv[i], "--loss-weighting") && i + 1 < argc) a.loss_weighting = argv[++i];
        else if (!strcmp(argv[i], "--snr-gamma") && i + 1 < argc) a.snr_gamma = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--t-bias") && i + 1 < argc) a.t_bias = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--channel-balance")) a.channel_balance = true;
        else if (!strcmp(argv[i], "--no-channel-balance")) a.channel_balance = false;
        else if (!strcmp(argv[i], "--timestep-mu") && i + 1 < argc) a.timestep_mu = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--timestep-sigma") && i + 1 < argc) a.timestep_sigma = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--t-min") && i + 1 < argc) a.t_min = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--t-max") && i + 1 < argc) a.t_max = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--cfg-ratio") && i + 1 < argc) a.cfg_ratio = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--genre-ratio") && i + 1 < argc) a.genre_ratio = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--lr") && i + 1 < argc) a.lr = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--epochs") && i + 1 < argc) a.epochs = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--grad-accum") && i + 1 < argc) a.grad_accum = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warmup-ratio") && i + 1 < argc) a.warmup_ratio = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--grad-clip") && i + 1 < argc) a.grad_clip = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--weight-decay") && i + 1 < argc) a.weight_decay = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) a.seed = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--target-loss") && i + 1 < argc) a.target_loss = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--order") && i + 1 < argc) a.order = argv[++i];
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) a.batch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ckpt") && i + 1 < argc) a.ckpt = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--crop") && i + 1 < argc) a.crop = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--crop-min") && i + 1 < argc) a.crop_min = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--crop-max") && i + 1 < argc) { a.crop_max = atoi(argv[++i]); a.crop_max_user = true; }
        else if (!strcmp(argv[i], "--crop-anchor") && i + 1 < argc) a.crop_anchor = argv[++i];
        else if (!strcmp(argv[i], "--crop-mode") && i + 1 < argc) a.crop_mode = argv[++i];
        else if (!strcmp(argv[i], "--crop-start-frac") && i + 1 < argc) a.crop_start_frac = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--crop-end-frac") && i + 1 < argc) a.crop_end_frac = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--crop-start-window") && i + 1 < argc) a.crop_start_window = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--crop-endpoint-k") && i + 1 < argc) a.crop_endpoint_k = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--crop-jitter")) a.crop_jitter = true;
        else if (!strcmp(argv[i], "--vram-reserve-mb") && i + 1 < argc) a.vram_reserve_mb = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--vram-safety") && i + 1 < argc) { a.vram_safety = (float) atof(argv[++i]); safety_user = true; }
        else if (!strcmp(argv[i], "--mirror") && i + 1 < argc) a.mirror = argv[++i];
        else if (!strcmp(argv[i], "--bwd") && i + 1 < argc) a.bwd = argv[++i];
        else if (!strcmp(argv[i], "--attn") && i + 1 < argc) a.attn = argv[++i];
        else if (!strcmp(argv[i], "--profile-step") && i + 1 < argc) a.profile_step = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--profile-ops")) a.profile_ops = true;
        else if (!strcmp(argv[i], "--optimizer") && i + 1 < argc) a.optimizer = argv[++i];
        else if (!strcmp(argv[i], "--prodigy-d0") && i + 1 < argc) { a.prodigy_d0 = atof(argv[++i]); saw.prodigy_d0 = true; }
        else if (!strcmp(argv[i], "--muon-lr-scale") && i + 1 < argc) a.muon_lr_scale = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--muon-momentum") && i + 1 < argc) a.muon_momentum = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--muon-ns-steps") && i + 1 < argc) a.muon_ns_steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--muon-min-dim") && i + 1 < argc) a.muon_min_dim = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--muon-bucket") && i + 1 < argc) a.muon_bucket = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--no-muon-nesterov")) a.muon_nesterov = false;
        else if (!strcmp(argv[i], "--trigger") && i + 1 < argc) a.trigger = argv[++i];
        else if (!strcmp(argv[i], "--trigger-position") && i + 1 < argc) a.trigger_position = argv[++i];
        else if (!strcmp(argv[i], "--milestone-step") && i + 1 < argc) a.milestone_step = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--milestone-keep") && i + 1 < argc) a.milestone_keep = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--no-milestones")) a.milestone_step = 0.0f;
        else if (!strcmp(argv[i], "--limit") && i + 1 < argc) a.limit = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--overwrite")) a.overwrite = true;
        else if (!strcmp(argv[i], "--self-test")) a.self_test = true;
        else if (!strcmp(argv[i], "--jsonl")) g_jsonl = true;
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { print_usage(); return 0; }
        else {
            fprintf(stderr, "ace-train train-dit: unknown option '%s'\n", argv[i]);
            print_usage();
            return 2;
        }
    }

    // ── stages ──────────────────────────────────────────────────────────
    if (!stages_csv.empty()) {
        const bool want_tr = stages_csv.find("train") != std::string::npos;
        const bool want_xp = stages_csv.find("export") != std::string::npos;
        a.stages.clear();
        if (want_tr) a.stages.push_back("train");
        if (want_xp) a.stages.push_back("export");
        if (a.stages.empty()) {
            fprintf(stderr, "ace-train train-dit: --stages must name at least one of train,export\n");
            return 2;
        }
    }

    // ── resume (--init-adapter): adopt the source run's identity ─────────
    // BEFORE the sanity checks so they validate the ADOPTED values. Explicit
    // CLI contradictions exit 2 inside prepare. Same shape as train-lm's.
    DitResumeSource resume_src;
    if (!a.init_adapter.empty()) {
        std::string err;
        if (!dit_resume_prepare(&a, saw, &resume_src, &err)) {
            fprintf(stderr, "ace-train train-dit: %s\n", err.c_str());
            return 2;
        }
        a.init_from_ma5 = resume_src.saved_ma5;
        fprintf(stderr, "[train-dit] resuming %s (%s, saved ma5 %.4f @ epoch %d) — identity adopted from its log\n",
                a.init_adapter.c_str(), resume_src.adapter_type.c_str(), resume_src.saved_ma5,
                resume_src.saved_epoch);
        fprintf(stderr, "[train-dit] --epochs %d is ADDITIONAL: this run's epoch 1 is cumulative epoch %d, cap = cumulative %d\n",
                a.epochs, resume_src.saved_epoch + 1, resume_src.saved_epoch + a.epochs);
    }

    // ── resume a paused run: adopt its resolved fit (dit-pause.h) ────────
    // The auto-fit reads free VRAM, which is not what it was when the run
    // paused (a render just ran), so the crop, depth, batch and segment plan
    // come from the state and are checked again after the fit.
    if (!a.resume_state.empty()) {
        DitPauseState hdr;
        std::string   err;
        if (!dit_pause_read_header(a.resume_state, &hdr, &err)) {
            fprintf(stderr, "ace-train train-dit: %s\n", err.c_str());
            return 2;
        }
        a.crop             = hdr.crop;
        a.layers           = hdr.layers;
        a.batch            = hdr.batch;
        a.ckpt             = hdr.ckpt <= 1 ? 0 : hdr.ckpt;
        a.resume_pinned    = true;
        a.resume_crop      = hdr.crop;
        a.resume_layers    = hdr.layers;
        a.resume_batch     = hdr.batch;
        a.resume_plan_segs = hdr.ckpt;
        // This exact configuration already trained on this card. The reserve
        // and the safety margin exist to protect a first GUESS; keeping them
        // here refused resumes over a few hundred MB of drift while the
        // preview rendered (another app growing, driver caches), which ended
        // the run. Without them the fit still refuses a card that truly
        // cannot hold the pinned configuration.
        a.vram_reserve_mb = 0;
        a.vram_safety     = 0.0f;
        safety_user       = true;
        if (a.overwrite) {
            fprintf(stderr, "ace-train train-dit: --overwrite would delete the adapter the paused run already saved\n");
            return 2;
        }
    }
    if (a.pause_at < 0 || a.checkpoint_every < 0) {
        fprintf(stderr, "ace-train train-dit: --pause-at and --checkpoint-every must be >= 0\n");
        return 2;
    }

    // ── numeric sanity (the server clamps these too; be defensive) ───────
    if (a.rank < 1 || a.rank > 256 || a.alpha < 1 || a.alpha > 1024 || a.epochs < 1 || a.epochs > 2000 ||
        a.grad_accum < 1 || a.grad_accum > 64 || a.lr <= 0.0f || a.lr > 1.0f || a.grad_clip < 0.0f ||
        a.grad_clip > 100.0f || a.warmup_ratio < 0.0f || a.warmup_ratio > 0.5f || a.weight_decay < 0.0f ||
        a.weight_decay > 1.0f || a.target_loss < 0.0f || a.target_loss > 20.0f || a.milestone_keep < 0 ||
        a.batch < 1 || a.batch > 16 || a.ckpt < 0 || a.ckpt > 32 ||
        a.milestone_keep > 64 || a.milestone_step < 0.0f || a.milestone_step > 5.0f || a.vram_reserve_mb < 0 ||
        // Reserve cap raised 16384 -> 131072 (2026-09-02). 16 GB was a plausible
        // ceiling for "desktop/OS headroom" and nothing else, and it made the
        // sub-16 GB floor untestable on the hardware we have: emulating a 12/8/6
        // GB card means reserving 20-27 GB of a 32 GB one, which the old bound
        // rejected outright. It is also wrong on its own terms for anyone sharing
        // a 48/96 GB card with something else. A reserve larger than free VRAM is
        // already handled — the fit's budget goes negative and the floor gate
        // refuses with the usual message — so there is nothing to protect here.
        a.vram_reserve_mb > 131072 || a.vram_safety < 0.0f || a.vram_safety >= 1.0f || a.layers < 0 || a.layers > 64 ||
        (a.crop != 0 && (a.crop < 128 || a.crop > 8192)) || a.crop_min < 128 || a.crop_min > 8192 ||
        a.crop_max < a.crop_min || a.crop_max > 8192 || a.snr_gamma < 1.0f || a.snr_gamma > 100.0f ||
        a.t_bias < 0.0f || a.t_bias > 4.0f || a.timestep_mu < -4.0f || a.timestep_mu > 4.0f ||
        a.timestep_sigma <= 0.0f || a.timestep_sigma > 4.0f || a.t_min < 0.0f || a.t_max > 1.0f ||
        a.t_min >= a.t_max || a.cfg_ratio < 0.0f || a.cfg_ratio > 1.0f || a.genre_ratio < 0 || a.genre_ratio > 100) {
        fprintf(stderr, "ace-train train-dit: numeric option out of range\n");
        return 2;
    }
    if (a.order != "shuffle" && a.order != "fixed") {
        fprintf(stderr, "ace-train train-dit: --order must be shuffle|fixed\n");
        return 2;
    }
    if (a.optimizer != "adamw" && a.optimizer != "muon" && a.optimizer != "prodigy") {
        fprintf(stderr, "ace-train train-dit: --optimizer must be adamw, muon or prodigy (got %s)\n", a.optimizer.c_str());
        return 2;
    }
    if (a.prodigy_d0 <= 0.0) {
        fprintf(stderr, "ace-train train-dit: --prodigy-d0 must be > 0\n");
        return 2;
    }
    if (a.crop_anchor != "song" && a.crop_anchor != "zero") {
        fprintf(stderr, "ace-train train-dit: --crop-anchor must be song or zero\n");
        return 2;
    }
    if (a.crop_mode != "structured" && a.crop_mode != "random") {
        fprintf(stderr, "ace-train train-dit: --crop-mode must be structured or random\n");
        return 2;
    }
    if (a.crop_start_window < 1 || a.crop_start_window > 64) {
        fprintf(stderr, "ace-train train-dit: --crop-start-window must be 1..64\n");
        return 1;
    }
    if (a.crop_endpoint_k < 0.0f) {
        fprintf(stderr, "ace-train train-dit: --crop-endpoint-k must be >= 0\n");
        return 1;
    }
    if (a.crop_start_frac < 0.0f || a.crop_end_frac < 0.0f || a.crop_start_frac + a.crop_end_frac > 1.0f) {
        fprintf(stderr, "ace-train train-dit: --crop-start-frac/--crop-end-frac must be >= 0 and sum to <= 1\n");
        return 2;
    }
    // "replace" never applies the tag during preprocessing (preprocess-run.h:203),
    // so an adapter trained from it carried no trigger and must not claim one.
    if (!a.trigger_position.empty() && a.trigger_position != "prepend" && a.trigger_position != "append") {
        fprintf(stderr, "ace-train train-dit: --trigger-position must be prepend|append\n");
        return 2;
    }
    if (a.trigger.size() > 128) {
        fprintf(stderr, "ace-train train-dit: --trigger must be 128 characters or fewer\n");
        return 2;
    }
    if (a.loss_weighting != "none" && a.loss_weighting != "flow_snr") {
        fprintf(stderr, "ace-train train-dit: --loss-weighting must be none|flow_snr\n");
        return 2;
    }
    // Validated HERE (§2.1): dit_train_main keeps a belt-and-braces check, but a
    // typo must not cost a model load first.
    if (a.adapter_type != "lora" && a.adapter_type != "lokr") {
        fprintf(stderr, "ace-train train-dit: --adapter-type must be lora|lokr\n");
        return 2;
    }
    if (a.lokr_dim < 4 || a.lokr_dim > 4096 || a.lokr_alpha < 0.0f || a.lokr_alpha > 8192.0f ||
        (a.lokr_factor != -1 && (a.lokr_factor < 2 || a.lokr_factor > 64))) {
        fprintf(stderr, "ace-train train-dit: --lokr-dim 4-4096, --lokr-alpha 0-8192, --lokr-factor -1 or 2-64\n");
        return 2;
    }
    if (a.mirror != "f32" && a.mirror != "bf16" && a.mirror != "bf16-f32") {
        fprintf(stderr, "ace-train train-dit: --mirror must be f32|bf16|bf16-f32\n");
        return 2;
    }
    if (!bwd_valid(a.bwd)) {
        fprintf(stderr, "ace-train train-dit: --bwd must be outprod|mm\n");
        return 2;
    }
    if (a.attn != "exact" && a.attn != "flash" && a.attn != "flash-f32") {
        fprintf(stderr, "ace-train train-dit: --attn must be exact|flash|flash-f32\n");
        return 2;
    }
    // LoKR once needed 12 % here: the fitted arena polynomial never saw the
    // kron-matvec intermediates, so the estimate ran LOW and a run at the
    // "fitted" crop spilled into Windows' shared GPU memory. That gap is now an
    // EXPLICIT term — dit_lokr_apply_arena_bytes(), see dit-vram.h's K10 note -
    // and the 12 % was never retired, so the two margins stacked.
    //
    // Measured 2026-08-30 on a 32 GB 5090, LoKR dim 512 / factor 6 / 32 layers:
    //   est 22818 MB vs 20866 MB actually held  (+9.4 %)
    //   est 24903 MB vs 22104 MB actually held  (+12.7 %)
    // The estimate is comfortably conservative on its own, and the doubled
    // margin was costing crop length — the axis the auto-fit gives up FIRST.
    // Dropping to the LoRA path's 5 % took the auto crop from 418 to 662 frames
    // (16.7 s → 26.5 s) on that box, with 4.7 GB still free device-wide.
    // An explicit --vram-safety always wins.
    if (!safety_user && a.adapter_type == "lokr") {
        a.vram_safety = 0.05f;
    }

    // ── required arguments ──────────────────────────────────────────────
    if (a.tensors_dir.empty()) {
        fprintf(stderr, "ace-train train-dit: --tensors is required\n");
        return 2;
    }
    if (!a.self_test && a.out_dir.empty()) {
        fprintf(stderr, "ace-train train-dit: --out is required\n");
        return 2;
    }

    // ── model resolution (same rule as preprocess/train-lm) ─────────────
    // The DiT used for training MUST be the one the latents were preprocessed
    // against — the encoder states and context latents are that model's outputs.
    if (dit_arg.empty()) {
        dit_arg = dit_meta_dit_path(a.tensors_dir.c_str());
        if (dit_arg.empty()) {
            fprintf(stderr, "ace-train train-dit: no --dit and no dit_path in %s/preprocess_meta.json\n",
                    a.tensors_dir.c_str());
            return 2;
        }
    }
    {
        ModelRegistry reg;
        if (!a.models_dir.empty()) {
            registry_scan(&reg, a.models_dir.c_str());
        }
        std::string name;
        if (!resolve_model(dit_arg, reg.dit, false, a.dit_path, name)) {
            fprintf(stderr, "ace-train train-dit: cannot resolve --dit '%s' in %s\n", dit_arg.c_str(),
                    a.models_dir.c_str());
            return 2;
        }
        a.dit_name = name;
        // Resume base check: a DiT adapter is per-base (cross-base transfer is
        // its own basin-sensitive minefield — docs/plans lokr-cross-base) so a
        // different base file is a hard refuse, not a warn.
        if (!a.init_adapter.empty() && !resume_src.dit_name.empty() && resume_src.dit_name != a.dit_name) {
            fprintf(stderr,
                    "ace-train train-dit: --init-adapter %s was trained on %s but --dit resolved to %s — "
                    "a resumed adapter must stay on its own base\n",
                    a.init_adapter.c_str(), resume_src.dit_name.c_str(), a.dit_name.c_str());
            return 2;
        }
    }

    // MUST precede every model load and graph build — the ggml patch latches
    // GGML_BACKWARD_MM on the first backward it emits.
    bwd_apply(a.bwd, /*metal_mm=*/true);

    // MANDATORY: ggml_time_ms() divides by an uninitialised frequency otherwise.
    ggml_time_init();
    return dit_train_main(a);
}

// ─── main ───────────────────────────────────────────────────────────────────

// ─── mm3-launder ────────────────────────────────────────────────────────────
//
// Cover-launder a dataset for MM3 LM training: real audio -> rec7 states ->
// the released depth chain -> the flow DiT's OWN latents -> champion RVQ
// codes. The ear-validated route-1 pipeline (deftones A/B, 2026-08-31), fully
// native, with the two audio round-trips removed: no vocode->re-encode between
// the DiT and the champion (phase-0 measured the stitched flow latents at
// cosine 0.9936 to the DAV re-encode of their own audio — the difference is
// inside the champion's redundancy noise), and no FLAC covers on disk.
//
// The DiT windows ARE vocoded (mm3_generate is used untouched and the wav is
// discarded) — a few wasted seconds per track, paid deliberately so this
// subcommand changes NOTHING in the pipeline: with the gate off, training is
// byte-identical to today because not one shared code path moved.
//
// The LM's weights load (mm3_load_parts wants token_embd for the depth chain)
// but its forward never runs — stage 1 is skipped via cached_hiddens, which is
// the entire compute saving of the states route.
//
// Output: the standard mm3-codes cache layout (<out>/codes/<id>.codes, warm-up
// row 0), so the trainer consumes a laundered cache with zero changes.
// --guide-k N adds <id>.guide beside it (mm3_guide_topk); --keep-wav <dir>
// keeps the launder render that is otherwise discarded.
static int cmd_mm3_launder(int argc, char ** argv) {
    std::string ds_path, rvq_path, enc_path, rec7_path, models_dir, out_dir, ffmpeg = "ffmpeg";
    std::string lm_quant = "q8_0", keep_wav, keep_hiddens;
    int         max_duration = 359, steps = 30, guide_k = 0;
    uint64_t    seed = 42;

    for (int i = 1; i < argc; i++) {
        auto next = [&](const char * what) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "ace-train: %s needs a value\n", what); exit(2); }
            return argv[++i];
        };
        if      (!strcmp(argv[i], "--dataset"))      ds_path      = next("--dataset");
        else if (!strcmp(argv[i], "--rvq"))          rvq_path     = next("--rvq");
        else if (!strcmp(argv[i], "--enc"))          enc_path     = next("--enc");
        else if (!strcmp(argv[i], "--rec7"))         rec7_path    = next("--rec7");
        else if (!strcmp(argv[i], "--models"))       models_dir   = next("--models");
        else if (!strcmp(argv[i], "--out"))          out_dir      = next("--out");
        else if (!strcmp(argv[i], "--ffmpeg"))       ffmpeg       = next("--ffmpeg");
        else if (!strcmp(argv[i], "--lm-quant"))     lm_quant     = next("--lm-quant");
        else if (!strcmp(argv[i], "--max-duration")) max_duration = atoi(next("--max-duration"));
        else if (!strcmp(argv[i], "--steps"))        steps        = atoi(next("--steps"));
        else if (!strcmp(argv[i], "--seed"))         seed         = (uint64_t) atoll(next("--seed"));
        else if (!strcmp(argv[i], "--guide-k"))      guide_k      = atoi(next("--guide-k"));
        else if (!strcmp(argv[i], "--keep-wav"))     keep_wav     = next("--keep-wav");
        else if (!strcmp(argv[i], "--keep-hiddens")) keep_hiddens = next("--keep-hiddens");
        else if (!strcmp(argv[i], "--jsonl"))        g_jsonl      = true;
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { print_usage(); return 0; }
        else { fprintf(stderr, "ace-train: unknown option %s\n", argv[i]); return 2; }
    }
    if (ds_path.empty() || rvq_path.empty() || enc_path.empty() || rec7_path.empty() ||
        models_dir.empty() || out_dir.empty()) {
        fprintf(stderr, "ace-train mm3-launder: --dataset, --rvq, --enc, --rec7, --models and --out "
                        "are all required\n");
        return 2;
    }
#ifdef _WIN32
    _putenv_s("NVIDIA_TF32_OVERRIDE", "0");
#else
    setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
#endif

    std::string err;
    MM3Rec7     r7 = {};
    if (!mm3_rec7_load(&r7, rec7_path.c_str(), &err)) {
        fprintf(stderr, "[mm3-launder] rec7 load failed: %s\n", err.c_str());
        return 1;
    }
    MM3Rvq rvq = {};
    if (!mm3_rvq_load(&rvq, rvq_path.c_str(), &err)) {
        fprintf(stderr, "[mm3-launder] RVQ encoder load failed: %s\n", err.c_str());
        return 1;
    }
    MM3Enc enc = {};
    if (!mm3_enc_load(&enc, enc_path.c_str(), &err)) {
        fprintf(stderr, "[mm3-launder] DAV encoder load failed: %s\n", err.c_str());
        return 1;
    }
    static MM3Model model;
    {
        std::string roles[MM3_R_COUNT];
        mm3_discover(&model, models_dir.c_str(), lm_quant, roles);
        if (!mm3_load_parts(&model, /*lm*/ true, /*depth*/ true, /*rest*/ true, &err)) {
            fprintf(stderr, "[mm3-launder] MM3 load failed: %s\n", err.c_str());
            return 1;
        }
    }
    const int64_t H   = (int64_t) model.lm_cfg.embedding_length;    // 4096
    const int64_t LAY = (int64_t) model.lm_cfg.num_codebooks;       // 8
    const int64_t NC  = LAY - 1;                                    // 7 depth streams
    const int64_t SR  = (int64_t) enc.cfg.sampling_rate;
    // Stage 1 is skipped, but the pipeline still assembles/tokenizes the
    // prompt before it decides that — a null tokenizer fails the whole call
    // with an empty error (found the hard way).
    MM3Tokenizer tok;
    if (!mm3_tokenizer_load(model, &tok, &err)) {
        fprintf(stderr, "[mm3-launder] tokenizer: %s\n", err.c_str());
        return 1;
    }
    if ((int64_t) r7.state_dim != H) {
        fprintf(stderr, "[mm3-launder] rec7 state dim %u != LM hidden %lld\n", r7.state_dim, (long long) H);
        return 1;
    }
    // 359 s at 25 fps — one under the pipeline's 9000-frame ceiling.
    const int64_t T_CAP = (int64_t) max_duration * 25;

    // dataset.json
    FILE * df = hs_fopen(ds_path, "rb");
    if (!df) { fprintf(stderr, "cannot open %s\n", ds_path.c_str()); return 1; }
    fseek(df, 0, SEEK_END);
    const long dsz = ftell(df);
    fseek(df, 0, SEEK_SET);
    std::string dbuf((size_t) dsz, '\0');
    const bool  dread = fread(&dbuf[0], 1, (size_t) dsz, df) == (size_t) dsz;
    fclose(df);
    if (!dread) { fprintf(stderr, "short read on %s\n", ds_path.c_str()); return 1; }
    yyjson_doc * doc = yyjson_read(dbuf.c_str(), dbuf.size(), 0);
    yyjson_val * samples = doc ? yyjson_obj_get(yyjson_doc_get_root(doc), "samples") : nullptr;
    if (!samples || !yyjson_is_arr(samples)) {
        fprintf(stderr, "%s has no `samples` array\n", ds_path.c_str());
        if (doc) yyjson_doc_free(doc);
        return 1;
    }
    if (!pm_mkdir_p(out_dir) || !pm_mkdir_p(out_dir + "/codes") || (!keep_wav.empty() && !pm_mkdir_p(keep_wav)) ||
        (!keep_hiddens.empty() && !pm_mkdir_p(keep_hiddens))) {
        yyjson_doc_free(doc);
        fprintf(stderr, "cannot create %s\n", out_dir.c_str());
        return 1;
    }
    auto jstr = [](yyjson_val * o, const char * k) -> std::string {
        yyjson_val * v = yyjson_obj_get(o, k);
        return (v && yyjson_is_str(v)) ? std::string(yyjson_get_str(v)) : std::string();
    };

    const MM3RvqConfig & rc  = rvq.cfg;
    const int64_t        F   = (int64_t) rc.frames, D = (int64_t) rc.d_model;
    const int64_t        CH  = (int64_t) rc.latent_channels, LMX = (int64_t) rc.latent_window_max;
    const int64_t        NAC = (int64_t) rc.n_ac, SV = (int64_t) rc.sem_vocab;
    std::vector<float>   wlat((size_t) (LMX * CH)), wpool((size_t) (F * LMX));
    std::vector<float>   wfeats((size_t) (F * D)), wlogits((size_t) (F * SV));

    const std::string tmp_wav = out_dir + "/_mm3_launder_tmp.wav";
    size_t            idx = 0, ok_n = 0, fail_n = 0;
    const size_t      n_samples = yyjson_arr_size(samples);

    yyjson_val *    s2;
    yyjson_arr_iter it = yyjson_arr_iter_with(samples);
    while ((s2 = yyjson_arr_iter_next(&it))) {
        idx++;
        const std::string id      = jstr(s2, "id");
        const std::string fname   = jstr(s2, "filename");
        const std::string audio   = pm_resolve_audio(jstr(s2, "audio_path"), ds_path);
        const std::string caption = jstr(s2, "caption");
        const std::string stem    = id.empty() ? std::to_string(idx) : id;
        const std::string cp      = out_dir + "/codes/" + stem + ".codes";
        if (pm_file_exists(cp)) {
            fprintf(stderr, "[mm3-launder] %zu/%zu %s exists, skip\n", idx, n_samples, stem.c_str());
            ok_n++;
            continue;
        }
        if (audio.empty()) {
            fprintf(stderr, "[mm3-launder] %zu/%zu SKIP %s: no audio_path\n", idx, n_samples, fname.c_str());
            fail_n++;
            continue;
        }
        const int64_t t_song = ggml_time_ms();

        // ── 1. audio (same transcode + planar reader as mm3-codes) ──
        char cmd[4096];
        snprintf(cmd, sizeof(cmd),
                 "\"%s\" -y -v error -i \"%s\" -ac 2 -ar %lld -t %d -c:a pcm_f32le -f wav \"%s\"",
                 ffmpeg.c_str(), audio.c_str(), (long long) SR, max_duration, tmp_wav.c_str());
#ifdef _WIN32
        const std::string wrapped = "\"" + std::string(cmd) + "\"";
        const int         rcode   = hs_system(wrapped);
#else
        const int rcode = hs_system(cmd);
#endif
        if (rcode != 0 || !pm_file_exists(tmp_wav)) {
            fprintf(stderr, "[mm3-launder] %zu/%zu FAIL %s: ffmpeg exit %d\n", idx, n_samples,
                    fname.c_str(), rcode);
            fail_n++;
            continue;
        }
        FILE * wf = hs_fopen(tmp_wav, "rb");
        if (!wf) { fail_n++; continue; }
        fseek(wf, 0, SEEK_END);
        const long wsz = ftell(wf);
        fseek(wf, 0, SEEK_SET);
        std::vector<uint8_t> wbuf((size_t) wsz);
        const bool           wread = fread(wbuf.data(), 1, (size_t) wsz, wf) == (size_t) wsz;
        fclose(wf);
        int     Tsamp = 0, got_sr = 0;
        float * planar = wread ? audio_io_read_wav_buf(wbuf.data(), wbuf.size(), &Tsamp, &got_sr) : nullptr;
        if (!planar || Tsamp <= 0 || got_sr != (int) SR) {
            fprintf(stderr, "[mm3-launder] %zu/%zu FAIL %s: cannot decode transcode\n", idx, n_samples,
                    fname.c_str());
            free(planar);
            fail_n++;
            continue;
        }

        // ── 2. DAV latents ──
        const float *      chans[2] = { planar, planar + Tsamp };
        std::vector<float> zlat;
        int64_t            L = 0;
        const bool         encoded = mm3_enc_encode(&enc, chans, (int64_t) Tsamp, &zlat, &L, &err);
        free(planar);
        if (!encoded) {
            fprintf(stderr, "[mm3-launder] %zu/%zu FAIL %s: DAV %s\n", idx, n_samples, fname.c_str(),
                    err.c_str());
            fail_n++;
            continue;
        }

        // ── 3. rec7 states + semantic argmax ──
        int64_t T = mm3_rec7_n_frames(L);
        if (T < (int64_t) r7.rvq.cfg.frames + 2) {
            fprintf(stderr, "[mm3-launder] %zu/%zu SKIP %s: too short for rec7\n", idx, n_samples,
                    fname.c_str());
            fail_n++;
            continue;
        }
        std::vector<float>   h((size_t) (T * H));
        std::vector<int32_t> c0((size_t) T);
        if (!mm3_rec7_read_states(&r7, zlat.data(), L, h.data(), c0.data(), &T, &err)) {
            fprintf(stderr, "[mm3-launder] %zu/%zu FAIL %s: rec7 %s\n", idx, n_samples, fname.c_str(),
                    err.c_str());
            fail_n++;
            continue;
        }
        if (T > T_CAP) T = T_CAP;

        // ── 4. renderer condition: [T, 8, 4096], stream 0 = the state, streams
        //       1..7 = the released depth chain, greedy (rngs = nullptr) ──
        std::vector<float> cond((size_t) (T * LAY * H));
        bool               song_ok = true;
        for (int64_t t = 0; t < T && song_ok; t++) {
            float * dst = cond.data() + (size_t) (t * LAY * H);
            memcpy(dst, h.data() + (size_t) (t * H), (size_t) H * sizeof(float));
            MM3DepthFrame fr;
            // cond == uncond: rec7 has no unconditional state, and a zero CFG
            // delta reduces the guided argmax to the plain conditional argmax —
            // exactly the reference's no-CFG depth chain (states_to_streams).
            // decode_takes reads cfg_rows hidden rows, so a single row would be
            // an out-of-bounds read on a CFG checkpoint (found the hard way).
            const float * hrow = h.data() + (size_t) (t * H);
            if (!mm3_depth_decode_frame(model, hrow, hrow, c0[(size_t) t], nullptr, &fr, &err)) {
                fprintf(stderr, "[mm3-launder] %zu/%zu FAIL %s: depth frame %lld: %s\n", idx, n_samples,
                        fname.c_str(), (long long) t, err.c_str());
                song_ok = false;
                break;
            }
            if ((int64_t) fr.hiddens.size() < NC * H) {
                fprintf(stderr, "[mm3-launder] %s: depth returned %zu hiddens, want %lld\n", fname.c_str(),
                        fr.hiddens.size(), (long long) (NC * H));
                song_ok = false;
                break;
            }
            memcpy(dst + H, fr.hiddens.data(), (size_t) (NC * H) * sizeof(float));
        }
        if (!song_ok) { fail_n++; continue; }
        if (!keep_hiddens.empty()) {
            // The renderer condition itself, for state-swap probes. "external":
            // rec7 read it from audio, no LM made it (mm3-job.h accepts that key).
            MM3HiddensFile hf;
            hf.frames        = T;
            hf.num_codebooks = LAY;
            hf.embedding_len = H;
            hf.model_key     = "external";
            const std::string hp = keep_hiddens + "/" + stem + ".mm3hiddens";
            if (!mm3_hiddens_write(hp, hf, cond.data(), &err)) {
                fprintf(stderr, "[mm3-launder] %s: %s\n", hp.c_str(), err.c_str());
            }
        }

        // ── 5. the flow DiT, stage 1 skipped, window latents kept ──
        MM3GenRequest greq;
        greq.prompt              = caption.empty() ? std::string("instrumental") : caption;
        greq.max_frames          = T;
        greq.seed                = seed;
        greq.steps               = steps;
        greq.cached_hiddens      = cond.data();
        greq.cached_frames       = T;
        greq.keep_window_latents = true;
        greq.reference_stitch    = true;  // step 6's crops and the RVQ timeline assume it
        MM3GenResult gres;
        // A real no-op, not an empty std::function: two stage-1 progress calls
        // are unguarded, and "stage 1 is always skipped here" is one refactor
        // away from a bad_function_call.
        const MM3ProgressCb prog = [](const MM3GenProgress &) {};
        if (!mm3_generate(model, greq, &tok, prog, &gres, &err)) {
            fprintf(stderr, "[mm3-launder] %zu/%zu FAIL %s: flow %s\n", idx, n_samples, fname.c_str(),
                    err.c_str());
            fail_n++;
            continue;
        }
        if (!keep_wav.empty()) {
            // The launder render itself: the ceiling for anything built on its codes.
            const std::string wp = keep_wav + "/" + stem + ".wav";
            if (!audio_write_wav(wp.c_str(), gres.audio.data(), (int) gres.n_samples, gres.sample_rate)) {
                fprintf(stderr, "[mm3-launder] cannot write %s\n", wp.c_str());
            }
        }
        const int64_t NW = (int64_t) gres.window_latents.size();
        if (NW == 0 || gres.window_L.size() != gres.window_latents.size()) {
            fprintf(stderr, "[mm3-launder] %zu/%zu FAIL %s: no window latents kept\n", idx, n_samples,
                    fname.c_str());
            fail_n++;
            continue;
        }

        // ── 6. stitch: each window keeps exactly the span the vocode stitch
        //       keeps (mm3_window_crop at UP=1 = latent granularity). Feeding
        //       raw window tails would hand the champion pre-crossfade garbage
        //       — phase 0 measured that tail at cosine 0.57. ──
        int64_t L2 = 0;
        for (int64_t k = 0; k < NW; k++) {
            int64_t left = 0, len = 0;
            mm3_window_crop(k, NW, gres.window_L[(size_t) k], 1, &left, &len);
            L2 += len;
        }
        std::vector<float> z2((size_t) (CH * L2));
        {
            int64_t at = 0;
            for (int64_t k = 0; k < NW; k++) {
                const int64_t Lk = gres.window_L[(size_t) k];
                int64_t       left = 0, len = 0;
                mm3_window_crop(k, NW, Lk, 1, &left, &len);
                const float * src = gres.window_latents[(size_t) k].data();   // [CH][Lk]
                for (int64_t c = 0; c < CH; c++) {
                    memcpy(z2.data() + (size_t) (c * L2 + at), src + (size_t) (c * Lk + left),
                           (size_t) len * sizeof(float));
                }
                at += len;
            }
        }

        // ── 7. champion codes on the stitched latents (the mm3-codes core,
        //       with n_frames derived from the rendered frame count) ──
        int64_t              n_frames = T;
        std::vector<int64_t> starts = mm3_rvq_frame_starts(rc, n_frames);
        while (n_frames > 0 && starts[(size_t) n_frames] > L2) {
            n_frames--;
        }
        if (n_frames < F) {
            fprintf(stderr, "[mm3-launder] %zu/%zu SKIP %s: %lld frames after stitch\n", idx, n_samples,
                    fname.c_str(), (long long) n_frames);
            fail_n++;
            continue;
        }
        starts.resize((size_t) n_frames + 1);
        std::vector<int64_t> win;
        for (int64_t t0 = 0; t0 <= n_frames - F; t0 += F) {
            win.push_back(t0);
        }
        if (win.back() != n_frames - F) {
            win.push_back(n_frames - F);
        }
        std::vector<float>   feats((size_t) (n_frames * D));
        std::vector<int32_t> sem((size_t) n_frames, 0);
        std::vector<char>    done((size_t) n_frames, 0);
        const int64_t        GK = std::min<int64_t>(guide_k, SV);
        Yue2Guide            guide;
        if (GK > 0) {
            guide.T = n_frames;
            guide.K = GK;
            guide.ids.resize((size_t) (n_frames * GK));
            guide.lp.resize((size_t) (n_frames * GK));
        }
        for (size_t wi = 0; wi < win.size() && song_ok; wi++) {
            const int64_t        t0   = win[wi];
            const int64_t        base = starts[(size_t) t0];
            std::vector<int64_t> bounds((size_t) F + 1);
            for (int64_t j = 0; j <= F; j++) {
                bounds[(size_t) j] = starts[(size_t) (t0 + j)] - base;
            }
            const int64_t n_lat = bounds[(size_t) F];
            if (n_lat > LMX || base + n_lat > L2) {
                song_ok = false;
                break;
            }
            std::fill(wlat.begin(), wlat.end(), 0.0f);
            for (int64_t c = 0; c < CH; c++) {
                memcpy(&wlat[(size_t) (c * LMX)], &z2[(size_t) (c * L2 + base)],
                       (size_t) n_lat * sizeof(float));
            }
            mm3_rvq_pool_matrix(rc, bounds.data(), wpool.data());
            if (!mm3_rvq_encode_window(&rvq, wlat.data(), wpool.data(), wfeats.data(), wlogits.data(),
                                       &err)) {
                fprintf(stderr, "[mm3-launder] %s: %s\n", fname.c_str(), err.c_str());
                song_ok = false;
                break;
            }
            for (int64_t j = 0; j < F; j++) {
                const int64_t t = t0 + j;
                if (done[(size_t) t]) continue;
                memcpy(&feats[(size_t) (t * D)], &wfeats[(size_t) (j * D)], (size_t) D * sizeof(float));
                const float * row = wlogits.data() + (size_t) (j * SV);
                int64_t       best = 0;
                float         bv   = row[0];
                for (int64_t v = 1; v < SV; v++) {
                    if (row[v] > bv) { bv = row[v]; best = v; }
                }
                sem[(size_t) t]  = (int32_t) best;
                done[(size_t) t] = 1;
                if (GK > 0) {
                    mm3_guide_topk(row, SV, GK, &guide.ids[(size_t) (t * GK)], &guide.lp[(size_t) (t * GK)]);
                }
            }
        }
        if (!song_ok) { fail_n++; continue; }
        std::vector<int32_t> ac((size_t) (n_frames * NAC), 0);
        for (int64_t b0 = 0; b0 < n_frames && song_ok; b0 += 1024) {
            const int64_t nb = std::min<int64_t>(1024, n_frames - b0);
            if (!mm3_rvq_depth_greedy(&rvq, &feats[(size_t) (b0 * D)], &sem[(size_t) b0], nb,
                                      &ac[(size_t) (b0 * NAC)], &err)) {
                fprintf(stderr, "[mm3-launder] %s: rvq depth %s\n", fname.c_str(), err.c_str());
                song_ok = false;
            }
        }
        if (!song_ok) { fail_n++; continue; }

        std::vector<int32_t> rows((size_t) ((n_frames + 1) * 8));
        for (int64_t t = 0; t < n_frames; t++) {
            int32_t * dst = &rows[(size_t) ((t + 1) * 8)];
            dst[0] = sem[(size_t) t];
            for (int64_t k = 0; k < NAC; k++) {
                dst[1 + k] = ac[(size_t) (t * NAC + k)];
            }
        }
        memcpy(&rows[0], &rows[8], 8 * sizeof(int32_t));
        FILE * cf = hs_fopen(cp, "wb");
        if (!cf) { fprintf(stderr, "[mm3-launder] cannot write %s\n", cp.c_str()); fail_n++; continue; }
        fwrite(rows.data(), sizeof(int32_t), rows.size(), cf);
        fclose(cf);
        if (GK > 0 && !yue2_guide_write(out_dir + "/codes/" + stem + ".guide", guide, &err)) {
            fprintf(stderr, "[mm3-launder] %s\n", err.c_str());
            fail_n++;
            continue;
        }
        ok_n++;
        fprintf(stderr, "[mm3-launder] %zu/%zu %s  %lld frames in %.0f s -> %s\n", idx, n_samples,
                stem.c_str(), (long long) n_frames, (double) (ggml_time_ms() - t_song) / 1000.0,
                cp.c_str());
        jl("{\"type\":\"progress\",\"completed\":%zu,\"total\":%zu,\"failed\":%zu,\"phase\":\"launder\"}",
           idx, n_samples, fail_n);
    }
    yyjson_doc_free(doc);
    remove(tmp_wav.c_str());

    {
        yyjson_mut_doc * cdoc  = yyjson_mut_doc_new(NULL);
        yyjson_mut_val * croot = yyjson_mut_obj(cdoc);
        yyjson_mut_doc_set_root(cdoc, croot);
        yyjson_mut_obj_add_str(cdoc, croot, "kind", "mm3_forced_codes");
        yyjson_mut_obj_add_strcpy(cdoc, croot, "encoder", rvq_path.c_str());
        yyjson_mut_obj_add_strcpy(cdoc, croot, "dav", enc_path.c_str());
        yyjson_mut_obj_add_str(cdoc, croot, "producer", "ace-train mm3-launder");
        yyjson_mut_obj_add_bool(cdoc, croot, "laundered", true);
        yyjson_mut_obj_add_strcpy(cdoc, croot, "rec7", rec7_path.c_str());
        yyjson_mut_obj_add_uint(cdoc, croot, "flow_steps", (uint64_t) steps);
        yyjson_mut_obj_add_uint(cdoc, croot, "flow_seed", (uint64_t) seed);
        yyjson_mut_obj_add_uint(cdoc, croot, "tracks", (uint64_t) ok_n);
        yyjson_mut_obj_add_bool(cdoc, croot, "warmup_row", true);
        yyjson_mut_obj_add_str(cdoc, croot, "columns", "semantic,acoustic1..7");
        yyjson_mut_obj_add_str(cdoc, croot, "windowing", "their stitched frame_latent_starts");
        const std::string cjp = out_dir + "/codes/codes.json";
        yyjson_mut_write_file(cjp.c_str(), cdoc, YYJSON_WRITE_PRETTY, NULL, NULL);
        yyjson_mut_doc_free(cdoc);
    }
    fprintf(stderr, "[mm3-launder] done: %zu ok, %zu failed -> %s\n", ok_n, fail_n, out_dir.c_str());
    mm3_rec7_free(&r7);
    mm3_rvq_free(&rvq);
    mm3_enc_free(&enc);
    return fail_n == 0 ? 0 : 1;
}

// ─── rec7-selftest ──────────────────────────────────────────────────────────
//
// Parity gate for the rec7 state-encoder port: run read_states over a fixture
// clip's DAV latents and score per-frame cosine against the python reference's
// states. The reference trunk ran under bf16 autocast, so the bar is cosine
// (mean >= 0.999, min >= 0.99), not byte equality.
static int cmd_rec7_selftest(int argc, char ** argv) {
    std::string gguf_path, fix_dir;
    for (int i = 1; i < argc; i++) {
        auto next = [&](const char * f) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", f); exit(2); }
            return argv[++i];
        };
        if (!strcmp(argv[i], "--gguf")) gguf_path = next("--gguf");
        else if (!strcmp(argv[i], "--fixture")) fix_dir = next("--fixture");
    }
    if (gguf_path.empty() || fix_dir.empty()) {
        fprintf(stderr, "usage: ace-train rec7-selftest --gguf <mm3-rec7-*.gguf> --fixture <dir>\n");
        return 2;
    }
    auto read_all = [](const std::string & path, std::vector<float> * out) -> bool {
        FILE * f = hs_fopen(path, "rb");
        if (!f) return false;
        fseek(f, 0, SEEK_END);
        const long n = ftell(f);
        fseek(f, 0, SEEK_SET);
        out->resize((size_t) n / sizeof(float));
        const bool ok = fread(out->data(), 1, (size_t) n, f) == (size_t) n;
        fclose(f);
        return ok;
    };
    std::vector<float> z, href;
    if (!read_all(fix_dir + "/rec7_z.bin", &z) || !read_all(fix_dir + "/rec7_h.bin", &href)) {
        fprintf(stderr, "[rec7-selftest] cannot read fixture bins in %s\n", fix_dir.c_str());
        return 1;
    }
    const int64_t CH = 128, HD = 4096;
    const int64_t L    = (int64_t) z.size() / CH;
    const int64_t Tref = (int64_t) href.size() / HD;

    MM3Rec7     r7 = {};
    std::string err;
    if (!mm3_rec7_load(&r7, gguf_path.c_str(), &err)) {
        fprintf(stderr, "[rec7-selftest] load: %s\n", err.c_str());
        return 1;
    }
    const int64_t T = mm3_rec7_n_frames(L);
    if (T != Tref) {
        fprintf(stderr, "[rec7-selftest] frame count %lld != reference %lld - windowing bug\n",
                (long long) T, (long long) Tref);
        return 1;
    }
    std::vector<float> h((size_t) (T * HD));
    const int64_t      t0 = ggml_time_ms();
    if (!mm3_rec7_read_states(&r7, z.data(), L, h.data(), nullptr, nullptr, &err)) {
        fprintf(stderr, "[rec7-selftest] read_states: %s\n", err.c_str());
        return 1;
    }
    const double ms = (double) (ggml_time_ms() - t0);

    double  mean = 0.0, worst = 2.0;
    int64_t worst_t = -1;
    for (int64_t t = 0; t < T; t++) {
        const float * a = h.data() + (size_t) (t * HD);
        const float * b = href.data() + (size_t) (t * HD);
        double        dot = 0.0, na = 0.0, nb = 0.0;
        for (int64_t k = 0; k < HD; k++) {
            dot += (double) a[k] * b[k];
            na  += (double) a[k] * a[k];
            nb  += (double) b[k] * b[k];
        }
        const double c = dot / (sqrt(na) * sqrt(nb) + 1e-12);
        mean += c;
        if (c < worst) { worst = c; worst_t = t; }
    }
    mean /= (double) T;
    fprintf(stderr, "[rec7-selftest] %lld frames in %.1f s: cosine mean %.6f  worst %.6f (frame %lld)\n",
            (long long) T, ms / 1000.0, mean, worst, (long long) worst_t);
    mm3_rec7_free(&r7);
    const bool pass = mean >= 0.999 && worst >= 0.99;
    fprintf(stderr, "[rec7-selftest] %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}


// ─── yue2-joint-train ────────────────────────────────────────────────────────
// The runtime owns provenance checks, CUDA selection, the SIGINT boundary and
// the actual AR/NAR loop. This front-end only parses the bounded public seam.
static int cmd_yue2_prepare_aitk(int argc, char ** argv) {
    const auto usage = []() { fprintf(stderr,
        "ace-train yue2-prepare-aitk --legacy-manifest FILE --checkpoint FILE "
        "--tokenizer GGUF_OR_DIR --output NEW_DIR --model vae=FILE "
        "--model semantic=FILE --model sheetsage=FILE [--trigger WORD] [--caption-dropout-trigger TEXT]\n"); };
    yue2_aitk_native_import::Request request;
    std::unordered_set<std::string> seen;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--help" || arg == "-h") { usage(); return 0; }
        if (i + 1 >= argc || (arg != "--model" && !seen.insert(arg).second)) { usage(); return 2; }
        const std::string raw(argv[++i]);
        if (raw.empty()) { usage(); return 2; }
        const auto value = std::filesystem::u8path(raw);
        if (arg == "--legacy-manifest") request.legacy_manifest = value;
        else if (arg == "--checkpoint") request.raw_convrot_checkpoint = value;
        else if (arg == "--tokenizer") request.tokenizer_gguf_or_dir = value;
        else if (arg == "--output") request.output_dir = value;
        else if (arg == "--trigger") request.trigger = raw;
        else if (arg == "--caption-dropout-trigger") request.caption_dropout_trigger = raw;
        else if (arg == "--lyric-timing") {
            if (raw != "0" && raw != "1") { usage(); return 2; }
            request.lyric_timing = raw == "1";
        }
        else if (arg == "--model") {
            const auto split = raw.find('=');
            if (split == std::string::npos || split == 0 || split + 1 == raw.size()) { usage(); return 2; }
            request.models.push_back({raw.substr(0, split), std::filesystem::u8path(raw.substr(split + 1))});
        } else { usage(); return 2; }
    }
    printf("{\"stage\":\"preparing\",\"done\":0,\"total\":1}\n"); fflush(stdout);
    std::string error;
    try {
        if (!yue2_aitk_native_import::prepare_from_legacy(request, &error)) {
            fprintf(stderr, "YuE2 native preparation: %s\n", error.c_str()); return 1;
        }
    } catch (const std::exception & e) {
        fprintf(stderr, "YuE2 native preparation: %s\n", e.what()); return 1;
    }
    printf("{\"stage\":\"done\",\"done\":1,\"total\":1}\n");
    return 0;
}

static int cmd_yue2_import_aitk_cache(int argc, char ** argv) {
    const auto usage = []() { fprintf(stderr,
        "ace-train yue2-import-aitk-cache --toolkit-dataset DIR --source-manifest FILE "
        "--checkpoint FILE --tokenizer-dir DIR --output NEW_DIR\n"); };
    yue2_aitk_import::ImportRequest request;
    std::unordered_set<std::string> seen;
    for (int i=1; i<argc; ++i) {
        const std::string arg(argv[i]);
        if (arg=="--help" || arg=="-h") { usage(); return 0; }
        if (i+1>=argc || !seen.insert(arg).second) { usage(); return 2; }
        const auto value=std::filesystem::u8path(argv[++i]);
        if (arg=="--toolkit-dataset") request.toolkit_dataset_dir=value;
        else if (arg=="--source-manifest") request.source_manifest=value;
        else if (arg=="--checkpoint") request.base_checkpoint=value;
        else if (arg=="--tokenizer-dir") request.tokenizer_dir=value;
        else if (arg=="--output") request.output_dir=value;
        else { usage(); return 2; }
    }
    std::string error;
    printf("{\"stage\":\"import\"}\n"); fflush(stdout);
    try {
        if (!yue2_aitk_import::import_toolkit_cache(request,&error)) {
            fprintf(stderr,"YuE2 cache import: %s\n",error.c_str()); return 1;
        }
    } catch (const std::exception & e) {
        fprintf(stderr,"YuE2 cache import: %s\n",e.what()); return 1;
    }
    printf("{\"stage\":\"done\",\"imported_toolkit_cache\":true}\n");
    return 0;
}

static int cmd_yue2_joint_train(int argc, char ** argv) {
    yue2_aitk_runtime::Config config;
    std::string error;
    const yue2_aitk_runtime::ParseResult parsed =
        yue2_aitk_runtime::parse(argc, argv, &config, &error);
    if (parsed == yue2_aitk_runtime::ParseResult::help) {
        yue2_aitk_runtime::usage(stderr);
        return 0;
    }
    if (parsed != yue2_aitk_runtime::ParseResult::ok) {
        fprintf(stderr, "ace-train yue2-joint-train: %s\n", error.c_str());
        yue2_aitk_runtime::usage(stderr);
        return 2;
    }
    const int rc = yue2_aitk_runtime::yue2_aitk_run(config, &error);
    if (rc != 0 && !error.empty()) fprintf(stderr, "ace-train yue2-joint-train: %s\n", error.c_str());
    return rc;
}
// ─── roundtrip ──────────────────────────────────────────────────────────────
//
// Source track -> a backend's training representation -> audio
// (train/roundtrip-run.h). Included here, not at the top, because the ace path
// resolves its VAE with resolve_model() above.
#include "train/roundtrip-run.h"

static int cmd_roundtrip(int argc, char ** argv) {
    RoundtripArgs a;
    for (int i = 1; i < argc; i++) {
        auto next = [&](const char * w) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "ace-train: %s needs a value\n", w); exit(2); }
            return argv[++i];
        };
        if      (!strcmp(argv[i], "--backend"))       a.backend       = next("--backend");
        else if (!strcmp(argv[i], "--audio"))         a.audio         = next("--audio");
        else if (!strcmp(argv[i], "--models"))        a.models_dir    = next("--models");
        else if (!strcmp(argv[i], "--out"))           a.out           = next("--out");
        else if (!strcmp(argv[i], "--ffmpeg"))        a.ffmpeg        = next("--ffmpeg");
        else if (!strcmp(argv[i], "--vae"))           a.vae           = next("--vae");
        else if (!strcmp(argv[i], "--enc"))           a.enc           = next("--enc");
        else if (!strcmp(argv[i], "--max-duration"))  a.max_duration  = atoi(next("--max-duration"));
        else if (!strcmp(argv[i], "--normalize"))     a.normalize     = next("--normalize");
        else if (!strcmp(argv[i], "--target-db"))     a.target_db     = (float) atof(next("--target-db"));
        else if (!strcmp(argv[i], "--dtype"))         a.dtype         = next("--dtype");
        else if (!strcmp(argv[i], "--vae-chunk"))     a.vae_chunk     = atoi(next("--vae-chunk"));
        else if (!strcmp(argv[i], "--vae-overlap"))   a.vae_overlap   = atoi(next("--vae-overlap"));
        else if (!strcmp(argv[i], "--loudness-lufs")) a.loudness_lufs = atof(next("--loudness-lufs"));
        else if (!strcmp(argv[i], "--seed"))          a.seed          = strtoull(next("--seed"), nullptr, 10);
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { print_usage(); return 0; }
        else { fprintf(stderr, "ace-train: unknown option %s\n", argv[i]); return 2; }
    }
    if (a.backend.empty() || a.audio.empty() || a.models_dir.empty() || a.out.empty() ||
        (a.backend == "ace" && a.vae.empty())) {
        fprintf(stderr, "ace-train roundtrip: --backend, --audio, --models and --out are required "
                        "(and --vae for ace)\n");
        return 2;
    }
    if (!pm_file_exists(a.audio)) {
        fprintf(stderr, "ace-train roundtrip: audio not found: %s\n", a.audio.c_str());
        return 2;
    }
    return roundtrip_run(a);
}

static int ace_train_main(int argc, char ** argv) {
    if (argc < 2) {
        print_usage();
        return 2;
    }
    if (!strcmp(argv[1], "-h") || !strcmp(argv[1], "--help")) {
        print_usage();
        return 0;
    }
    if (!strcmp(argv[1], "preprocess")) {
        return cmd_preprocess(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "train-lm")) {
        return cmd_train_lm(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "train-dit")) {
        return cmd_train_dit(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "mm3-encode")) {
        return cmd_mm3_encode(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "roundtrip")) {
        return cmd_roundtrip(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "detok-table")) {
        return cmd_detok_table(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "mm3-lm-train")) {
        return cmd_mm3_lm_train(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "mm3-lm-loss")) {
        return cmd_mm3_lm_loss(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "mm3-lm-probe")) {
        return cmd_mm3_lm_probe(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "mm3-codes")) {
        return cmd_mm3_codes(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "mm3-retarget")) {
        return cmd_mm3_retarget(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "mm3-preprocess")) {
        return cmd_mm3_preprocess(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "mm3-condition")) {
        return cmd_mm3_condition(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "mm3-train-dit")) {
        return cmd_mm3_train_dit(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "sa3-train") || !strcmp(argv[1], "sa3-train-check")) {
        return cmd_sa3_train(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "heartmula-prepare")) {
        return cmd_heartmula_prepare(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "flash-prepare")) {
        return cmd_flash_prepare(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "flash-rerank")) {
        return cmd_flash_rerank(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "flash-plan-sample")) {
        return cmd_flash_plan_sample(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "flash-lm-train")) {
        return cmd_flash_lm_train(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "flash-dit-train")) {
        return cmd_flash_dit_train(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "heartmula-train")) {
        return cmd_heartmula_train(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "yue2-preprocess")) {
        return cmd_yue2_preprocess(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "yue2-tokenize")) {
        return cmd_yue2_tokenize(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "yue2-guide")) {
        return cmd_yue2_guide(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "yue2-align")) {
        return cmd_yue2_align(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "yue2-sheet")) {
        return cmd_yue2_sheet(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "yue2-optim-check")) {
        if (argc < 3) { fprintf(stderr, "usage: ace-train yue2-optim-check <output-dir> [CPU|CUDA0]\n"); return 2; }
        return yue2_optim_check_main(argv[2], argc > 3 ? argv[3] : "CPU");
    }
    if (!strcmp(argv[1], "yue2-batch-check")) {
        return yue2_aitk_batch_check_main();
    }
    if (!strcmp(argv[1], "yue2-nar-train")) {
        return cmd_yue2_nar_train(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "yue2-ar-train")) {
        return cmd_yue2_ar_train(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "yue2-prepare-aitk")) {
        return cmd_yue2_prepare_aitk(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "yue2-import-aitk-cache")) {
        return cmd_yue2_import_aitk_cache(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "yue2-joint-train")) {
        return cmd_yue2_joint_train(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "spike")) {
        return cmd_spike(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "rec7-selftest")) {
        return cmd_rec7_selftest(argc - 1, argv + 1);
    }
    if (!strcmp(argv[1], "mm3-launder")) {
        return cmd_mm3_launder(argc - 1, argv + 1);
    }
    fprintf(stderr, "ace-train: unknown subcommand '%s'\n", argv[1]);
    print_usage();
    return 2;
}

#ifdef __APPLE__
#    include <unistd.h>
#endif

int main(int argc, char ** argv) {
    const int rc = ace_train_main(argc, argv);
#ifdef __APPLE__
    // The trainers keep their models in function statics that are never freed,
    // so ggml-metal's device destructor runs during exit() with residency sets
    // still alive and aborts on GGML_ASSERT([rsets->data count] == 0). The run
    // has already exported by then, but the abort turns exit 0 into SIGABRT and
    // Node reports a finished run as failed (#198, same class as #102). Skip the
    // static destructors: flush what was written and leave.
    fflush(nullptr);
    _exit(rc);
#endif
    return rc;
}
