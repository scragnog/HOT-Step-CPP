#pragma once
// yue2/yue2-model.h — YuE2 GGUF loader, config parse and VRAM residency.
//
// HOT-Step file (does not exist upstream, no acestep.cpp analog). Nothing
// outside engine/src/yue2/ may include this in this milestone — hot-step-server.cpp
// is NOT touched (see docs/plans/yue2/06-engine-port-plan.md milestone M0).
//
// SCOPE OF THIS FILE (milestone M0): open the LM GGUF (arch "yue2") and a VAE
// GGUF (arch "yue2-vae", "standard" or "legacy" variant), parse every yue2.*/
// yue2vae.* KV into typed config structs, validate every tensor's name AND
// config-derived shape, put the weights in a backend buffer, and account the
// VRAM. There are NO compute graphs and NO inference here.
//
// Contract consumed: docs/plans/yue2/05-gguf-layout.md (tensor names/shapes),
// docs/plans/yue2/06-engine-port-plan.md §1 (module map), produced by
// engine/tools/convert-yue2.py. All tensor names/shapes/KV keys below were
// additionally cross-checked directly against the real converted files
// (models/yue2/yue2-lm-bf16.gguf, yue2-vae-{standard,legacy}-f32.gguf) with
// the `gguf` python package, since 05-gguf-layout.md's own prose tensor-count
// claims (658 LM / 435 VAE) do not match what the converter actually wrote
// (628 LM / 347 VAE per file — the real files are ground truth here).
//
// Two arches, per 05-gguf-layout.md §2:
//   yue2-lm-<type>.gguf                  arch "yue2"       628 tensors
//   yue2-vae-{standard,legacy}-<type>.gguf arch "yue2-vae" 347 tensors
//     (347 = 217 decoder + 130 encoder after weight-norm folding; both trees
//      are present in the file, but the loader only reads dec.* by default —
//      decoder_only, mirroring the reference pipeline and MM3's own vocoder)
//
// Residency: TWO parts, not three — per docs/plans/yue2/06-engine-port-plan.md
// §0, the AR and NAR halves must be resident together for the whole synthesis
// stage (no MM3-shaped "stage 1 frees this, stage 2 frees that" split), so
// `lm_resident` covers AR+NAR+flow heads all-or-nothing. `vae_resident` covers
// whichever variant (standard/legacy) is currently loaded — the two variants
// are alternatives, never both resident at once.

// <string> MUST precede backend.h: backend.h's Windows CUDA-DLL diagnostic
// path uses std::wstring but does not include <string> itself (it normally
// arrives transitively from whatever this TU's other headers pulled in
// first — not guaranteed here, since yue2-probe.cpp's first include is this
// file).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "backend.h"
#include "gguf-weights.h"
#include "yyjson.h"
#include "weight-ctx.h"
#include "yue2-adapter.h"  // NAR LoRA merge-at-load (Yue2AdapterSpec lives there)
#include "yue2-convrot-adapter.h"
#include "../train/yue2-aitk-model.h"
#include "../train/yue2-aitk-embedding-dequant.h"

#ifdef _WIN32
#    include <windows.h>
#else
#    include <dirent.h>
#endif

// ── Config structs ──────────────────────────────────────────────────────────

// yue2-lm-<type>.gguf: AR+NAR backbone + flow-matching heads.
struct Yue2LmConfig {
    uint32_t context_length      = 0;  // yue2.context_length (24576)
    uint32_t embedding_length    = 0;  // yue2.embedding_length (2048)
    uint32_t block_count         = 0;  // yue2.block_count (28)
    uint32_t feed_forward_length = 0;  // yue2.feed_forward_length (6144)
    uint32_t head_count          = 0;  // yue2.attention.head_count (16)
    uint32_t head_count_kv       = 0;  // yue2.attention.head_count_kv (8)
    uint32_t key_length          = 0;  // yue2.attention.key_length (128)
    uint32_t value_length        = 0;  // yue2.attention.value_length (128)
    float    rms_eps             = 0.0f;  // yue2.attention.layer_norm_rms_epsilon (1e-6)
    float    rope_freq_base      = 0.0f;  // yue2.rope.freq_base (1e6)
    uint32_t vocab_size          = 0;  // yue2.vocab_size (184704)
    uint32_t latent_dim          = 0;  // yue2.latent_dim (64)
    uint32_t max_latent_frames   = 0;  // yue2.max_latent_frames (24576)
    float    timestep_shift      = 0.0f;  // yue2.timestep_shift (general formula, don't hardcode sigmoid)
    float    softmax_scale       = 0.0f;  // yue2.attention.softmax_scale (128^-0.5)

    // yue2.token.* — special/structural ids, spliced as raw ints, never
    // round-tripped through the BPE encoder/decoder for music_start/music_end.
    uint32_t tok_eod          = 0;  // 151643 — also BOS and PAD
    uint32_t tok_abc_start    = 0;  // 151847
    uint32_t tok_abc_end      = 0;  // 151848 — ABC stage EOS
    uint32_t tok_music_start  = 0;  // 151851
    uint32_t tok_music_end    = 0;  // 151852 — semantic stage EOS
    uint32_t tok_codec_offset = 0;  // 151853
    uint32_t tok_codec_size   = 0;  // 32768
    uint32_t tok_latent_start = 0;  // 184621 — training-time only, never in live stream
    uint32_t tok_latent_end   = 0;  // 184622
    uint32_t tok_latent_pad   = 0;  // 184623

    // yue2.sampling.{abc,semantic}.* — checkpoint-fixed per-stage defaults.
    struct Stage {
        float    temperature        = 0.0f;
        float    top_p              = 0.0f;
        uint32_t top_k               = 0;
        float    repetition_penalty = 0.0f;
        uint32_t penalty_window      = 0;
        uint32_t min_tokens          = 0;
        uint32_t max_tokens          = 0;
    };
    Stage abc;
    Stage semantic;

    uint32_t    ode_steps = 0;  // yue2.ode.steps (32)
    std::string ode_method;     // yue2.ode.method ("midpoint")
};

// yue2-vae-<variant>-<type>.gguf: Oobleck decoder (+ optional encoder).
struct Yue2VaeConfig {
    std::string variant;  // yue2vae.variant: "standard" | "legacy"
    uint32_t    sample_rate         = 0;  // 48000
    uint32_t    downsampling_ratio  = 0;  // 1920 (= product of strides)
    uint32_t    audio_channels      = 0;  // 2
    uint32_t    latent_dim          = 0;  // 64 (decoder input width)
    uint32_t    encoder_latent_dim  = 0;  // 128 (encoder output width, pre mean||scale split)
    uint32_t    channels            = 0;  // 64 (base channel count both sides)
    std::vector<int32_t> strides;         // [2,2,4,4,5,6], encoder forward order
    std::vector<int32_t> res_dilations;   // [1,3,9]
    // Decoder's own per-block dilations (yue2vae.dec_res_dilations). Absent in
    // the shipped files, where it equals res_dilations; a grown fine-tuned
    // decoder carries more units ([1,3,9] repeated) while its encoder stays at 3.
    std::vector<int32_t> dec_res_dilations;
    // Residual units at the latent rate between dec.conv_in and the first
    // block (yue2vae.dec_pre_dilations, dec.pre.<i>.*). Empty for all but rs-x3.
    std::vector<int32_t> dec_pre_dilations;
    // yue2vae.strict_f32: every decoder GEMM runs in true F32 (no TF32), as the
    // rs-x3 release requires to stay within its 1e-4 verify tolerance.
    bool        strict_f32          = false;
    bool        use_snake           = false;
    std::string snake_type;               // "vanilla" (SnakeBeta)
    float       snake_eps            = 0.0f;  // 1e-9
    std::string snake_formula;
    bool        final_tanh           = false;  // false — decoder's last module is Identity
    float       output_clamp_min     = 0.0f;   // -1.0, pipeline-level, informational
    float       output_clamp_max     = 0.0f;   // 1.0
    bool        weight_norm_folded   = false;  // true — GGUF carries no weight_g/weight_v
    bool        has_encoder          = false;  // true for both shipped VAE checkpoints
    uint32_t    decode_core_frames    = 0;  // 1024
    uint32_t    decode_halo_frames    = 0;  // 16
    uint32_t    required_halo         = 0;  // 12 (16 has 4 frames of margin)
};

// ── Weight structs — one ggml_tensor* per GGUF tensor ───────────────────────

// AR half of a decoder layer (blk.N.*).
struct Yue2LmLayer {
    ggml_tensor * attn_norm   = nullptr;
    ggml_tensor * attn_q      = nullptr;
    ggml_tensor * attn_k      = nullptr;
    ggml_tensor * attn_v      = nullptr;
    ggml_tensor * attn_output = nullptr;
    ggml_tensor * attn_q_norm = nullptr;
    ggml_tensor * attn_k_norm = nullptr;
    ggml_tensor * ffn_norm    = nullptr;
    ggml_tensor * ffn_gate    = nullptr;
    ggml_tensor * ffn_up      = nullptr;
    ggml_tensor * ffn_down    = nullptr;
};

// NAR half of the SAME decoder layer (blk.N.nar_*) — full-rank, independently
// trained, zero weight sharing with the AR half (Mixture-of-Transformers).
struct Yue2NarLayer {
    ggml_tensor * attn_norm   = nullptr;
    ggml_tensor * attn_q      = nullptr;
    ggml_tensor * attn_k      = nullptr;
    ggml_tensor * attn_v      = nullptr;
    ggml_tensor * attn_output = nullptr;
    ggml_tensor * attn_q_norm = nullptr;
    ggml_tensor * attn_k_norm = nullptr;
    ggml_tensor * ffn_norm    = nullptr;
    ggml_tensor * ffn_gate    = nullptr;
    ggml_tensor * ffn_up      = nullptr;
    ggml_tensor * ffn_down    = nullptr;
};

struct Yue2LmWeights {
    ggml_tensor * token_embd  = nullptr;  // [H,V]
    ggml_tensor * output_norm = nullptr;  // [H] — shared AR/NAR final norm ("model.norm"), AR half's copy
    ggml_tensor * output      = nullptr;  // [H,V] — tie_word_embeddings=false, distinct from token_embd
    // The NAR half's own copy of output_norm (same GGUF tensor, staged into
    // wctx_nar) so the NAR graph never reads an evicted AR buffer.
    ggml_tensor * nar_output_norm = nullptr;

    std::vector<Yue2LmLayer>  blk;      // AR path, block_count entries
    std::vector<Yue2NarLayer> nar_blk;  // NAR path, block_count entries

    // Flow-matching heads (flat names, no blk. prefix, one instance each).
    ggml_tensor * vae2llm_w = nullptr;  // [latent_dim,H]
    ggml_tensor * vae2llm_b = nullptr;  // [H]
    ggml_tensor * llm2vae_w = nullptr;  // [H,latent_dim]
    ggml_tensor * llm2vae_b = nullptr;  // [latent_dim]

    ggml_tensor * time_embd_w[2] = { nullptr, nullptr };  // mlp.0: [256,H], mlp.2: [H,H]
    ggml_tensor * time_embd_b[2] = { nullptr, nullptr };  // [H], [H]

    // AudioPositionEmbedding.pe, [H, max_latent_frames] in GGUF ne order.
    // TRAP (05-gguf-layout.md §3.3): loaded VERBATIM, never recomputed from
    // the textbook sinusoid formula — recompute-then-round mismatches the
    // checkpoint's actual stored values in 62,153/50,331,648 entries. Must
    // stay whatever native (non-F32-promoted) type the file stores it as;
    // yue2_load_lm_tensors asserts this against token_embd's own type.
    ggml_tensor * latent_pos_embed = nullptr;
};

// One SnakeBeta + Conv1d residual unit (dilations 1/3/9 across R=0..2).
struct Yue2VaeResUnit {
    ggml_tensor * snake1_alpha = nullptr;
    ggml_tensor * snake1_beta  = nullptr;
    ggml_tensor * conv1_w      = nullptr;
    ggml_tensor * conv1_b      = nullptr;
    ggml_tensor * snake2_alpha = nullptr;
    ggml_tensor * snake2_beta  = nullptr;
    ggml_tensor * conv2_w      = nullptr;
    ggml_tensor * conv2_b      = nullptr;
};

// Decoder upsample block: SnakeBeta -> ConvTranspose1d -> 3 residual units.
struct Yue2VaeDecBlock {
    ggml_tensor * snake_pre_alpha = nullptr;
    ggml_tensor * snake_pre_beta  = nullptr;
    ggml_tensor * upsample_w      = nullptr;  // [k=2*stride, Cout, Cin]
    ggml_tensor * upsample_b      = nullptr;  // [Cout]
    std::vector<Yue2VaeResUnit> res;          // 3 entries, dilations 1/3/9
};

// Encoder downsample block: 3 residual units -> SnakeBeta -> Conv1d (strided).
struct Yue2VaeEncBlock {
    std::vector<Yue2VaeResUnit> res;  // 3 entries, dilations 1/3/9
    ggml_tensor * snake_post_alpha = nullptr;
    ggml_tensor * snake_post_beta  = nullptr;
    ggml_tensor * downsample_w     = nullptr;  // [k=2*stride, Cin, Cout]
    ggml_tensor * downsample_b     = nullptr;  // [Cout]
};

struct Yue2VaeWeights {
    // Decoder — always loaded, this is what generation actually runs.
    ggml_tensor * dec_conv_in_w = nullptr;  // [7, latent_dim, C0]
    ggml_tensor * dec_conv_in_b = nullptr;  // [C0]
    std::vector<Yue2VaeResUnit> dec_pre;    // latent-rate units at C0, dec_pre_dilations.size()
    std::vector<Yue2VaeDecBlock> dec_blk;   // 6 entries, strides.size()
    ggml_tensor * dec_snake_out_alpha = nullptr;
    ggml_tensor * dec_snake_out_beta  = nullptr;
    ggml_tensor * dec_conv_out_w      = nullptr;  // [7, C_last, audio_channels] — NO BIAS

    // Encoder — present in every shipped checkpoint (has_encoder=true) but
    // decoder_only by default, per the reference pipeline and MM3's own
    // vocoder-has-no-encoder posture. Only populated if yue2_load_parts is
    // called with want_encoder=true.
    bool          enc_loaded         = false;
    ggml_tensor * enc_conv_in_w      = nullptr;
    ggml_tensor * enc_conv_in_b      = nullptr;
    std::vector<Yue2VaeEncBlock> enc_blk;
    ggml_tensor * enc_snake_out_alpha = nullptr;
    ggml_tensor * enc_snake_out_beta  = nullptr;
    ggml_tensor * enc_conv_out_w      = nullptr;
    ggml_tensor * enc_conv_out_b      = nullptr;
};

// ── File-level metadata, filled by a header-only probe (no weights loaded) ──

struct Yue2FileInfo {
    bool        found = false;
    std::string path;
    std::string name;    // basename
    std::string arch;    // general.architecture ("yue2" | "yue2-vae")
    std::string license;
    uint32_t    file_type    = 0;  // general.file_type
    uint64_t    file_bytes   = 0;
    uint64_t    tensor_bytes = 0;  // sum of ggml_nbytes over the header
    int         n_tensors    = 0;
    bool        probe_ok     = false;
    std::string probe_error;
};

// One yue2-lm-<type>.gguf found on disk, for the props quant catalogue.
// Mirrors MM3Variant (engine/src/minimax/mm3-model.h) exactly — the type
// token is taken from the filename verbatim, same as MM3's `quant`.
struct Yue2Variant {
    std::string type;   // "bf16" | "Q8_0" | "Q4_K_M-imat" | ...
    std::string path;
    std::string name;   // basename
    uint64_t    bytes = 0;
};

// dec2x: a locally fine-tuned standard VAE whose decoder has 9 residual units per
// block (tools/yue2-vae-train). Same encoder and latent space as standard.
// rs-x3: Ruach Studio's YuE2-VAE-RS x3 decoder (3 latent-rate units after
// conv_in, 6 units per block, 60-frame halo, strict F32), Standard's encoder.
// rs-x3-v2: the same release's second checkpoint (x3-hf1), same architecture.
enum Yue2VaeVariant {
    YUE2_VAE_STANDARD = 0,
    YUE2_VAE_LEGACY   = 1,
    YUE2_VAE_DEC2X    = 2,
    YUE2_VAE_RS_X3    = 3,
    YUE2_VAE_RS_X3_V2 = 4,
    YUE2_VAE_VARIANT_COUNT
};

static const char * const YUE2_VAE_VARIANT_NAME[YUE2_VAE_VARIANT_COUNT] = { "standard", "legacy", "dec2x", "rs-x3",
                                                                              "rs-x3-v2" };

// Name ("standard", "rs-x3", ...) -> variant. False for an unknown name.
static bool yue2_vae_variant_from_name(const std::string & s, Yue2VaeVariant * out) {
    for (int v = 0; v < YUE2_VAE_VARIANT_COUNT; v++) {
        if (s == YUE2_VAE_VARIANT_NAME[v]) {
            *out = (Yue2VaeVariant) v;
            return true;
        }
    }
    return false;
}

static const char * const YUE2_VAE_VARIANT_ERROR = "vae_variant must be \"standard\"|\"legacy\"|\"dec2x\"|\"rs-x3\"|\"rs-x3-v2\"";

// ── The model ────────────────────────────────────────────────────────────────

struct Yue2VaeGraph;

struct Yue2Model {
    // The decoder supplies the deleter, keeping its graph definition out of
    // the loader header. Destroy compute buffers before weights/backends.
    std::shared_ptr<Yue2VaeGraph> vae_decode_cache;
    // discovery + probe (cheap, header-only)
    std::string               models_dir;
    std::vector<std::string>  search_dirs;
    Yue2FileInfo               lm_file;
    std::string                convrot_path;
    bool                       convrot_probe_ok = false;
    std::string                convrot_probe_error;
    Yue2FileInfo               vae_file[YUE2_VAE_VARIANT_COUNT];
    Yue2LmConfig               lm_cfg;
    Yue2VaeConfig              vae_cfg;  // config of whichever variant is currently loaded/probed
    std::vector<std::string>  meta_errors;
    // Every yue2-lm-*.gguf found across search_dirs (filename-only scan, no
    // header probe) — reported at GET /yue2/props under variants.lm.available
    // so the UI's quant picker can list installed LM types. Filled by
    // yue2_discover(), same lifecycle as lm_file.
    std::vector<Yue2Variant>  lm_variants;

    // residency. lm_resident = the AR half (token_embd/output/output_norm/
    // blk.*) is in VRAM; nar_resident = the NAR half (nar_blk.*, flow heads,
    // latent_pos_embed) is. yue2_load_parts(want_lm=true) loads both; the
    // pipeline swaps them under EVICT_STRICT (doc 30 #5).
    bool           lm_resident  = false;
    bool           nar_resident = false;
    bool           vae_resident = false;
    Yue2VaeVariant vae_loaded_variant = YUE2_VAE_STANDARD;
    // "" = auto/best-first (yue2_quant_rank order); otherwise pins discovery
    // to yue2-lm-<lm_type_want>.gguf. Set by POST /yue2/select-model; a
    // change forces yue2_unload() + re-discover so the next warm/synth picks
    // it up (mirrors mm3-server.h's want_lm_quant contract).
    std::string    lm_type_want;

    // NAR LoRA adapters to merge into the LM's weights at load time
    // (yue2-adapter.h). Empty = pristine base, which is what every caller that
    // never touches this field gets — and there are several: yue2-probe.cpp
    // and train/yue2-nar-train-run.h call yue2_load_parts on their OWN local
    // Yue2Model, not on g_yue2, so the selection has to live on the model
    // rather than in a global or an env var (MM3 reads getenv("MM3_ADAPTER")
    // and gets away with it only because its model is effectively the one
    // global). Set by POST /yue2/select-model.
    //
    // COMPOUNDING: a merge bakes the delta into the resident weights, so
    // merging twice would double it. The only thing that prevents that is that
    // the merge runs exclusively inside yue2_load_parts's `need_lm` branch,
    // and `need_lm` is false whenever the LM is already resident — so a
    // changed adapter set MUST go through yue2_unload() first. That is the
    // same full-teardown contract lm_type_want already relies on, and
    // yue2_handle_select_model enforces it for both.
    std::vector<Yue2AdapterSpec> lm_adapter_want;
    // What is actually merged into the RESIDENT weights, "path@scale; ..." as
    // rendered by yue2_adapter_key(), plus how many tensors it patched. Echoed
    // by /yue2/props: without it there is no way to tell from outside whether
    // the loaded model is adapted, which is precisely the state a debug
    // surface must not hide (MM3 keeps rest_adapter_desc for the same reason).
    std::string    lm_adapter_desc;
    int            lm_adapter_tensors = 0;
    // Which half the merged adapters landed on: "ar", "nar", or "ar+nar" when a
    // stack covers both (AR and NAR are a Mixture of Transformers with zero
    // weight sharing, so that stack is legal and disjoint). A bare tensor count
    // reads identically whichever half it patched, and which half it patched is
    // precisely what loading the wrong file gets wrong — so /yue2/props reports
    // this next to the count (contract 14 §7.3).
    std::string    lm_adapter_family;
    // Per-adapter breakdown of the same merge, in request order. The aggregate
    // above answers "is this model adapted"; this answers "is the AR pick in
    // force, is the NAR pick in force", which is a different question as soon
    // as the picker has two slots. Filled by yue2_apply_adapters, cleared by
    // yue2_unload with everything else.
    struct MergedAdapter {
        std::string path;
        std::string family;   // "ar" or "nar"
        int         tensors = 0;
        // Basin re-base: the variant it was trained on ("base" for the base
        // model) when that differs from the loaded LM's, and the installed file
        // it was re-based onto ("" = that variant is not installed, so none).
        std::string rebase_variant;
        std::string rebase_file;
    };
    std::vector<MergedAdapter> lm_adapter_merged;

    // The tokenizer's companion decoder adapter (Mothersuperior's
    // nar_lora_joint_v9, the pair of the v9 head our training codes come
    // from): merged under every NAR load when enabled and installed. Its
    // decoder-block LoRA goes through the ordinary merge; vae2llm/llm2vae are
    // full replacement weights (biases included). Round trip 2026-09-25: the
    // base decoder collapses real-audio stereo (L/R corr 0.78-0.92 vs the
    // originals' ~0.65); with the companion it matches. Off by default so
    // probes and parity tools on their own Yue2Model stay on the pristine
    // base; ace-server turns it on (YUE2_NO_COMPANION=1 opts out).
    bool           companion_enabled = false;
    bool           companion_applied = false;
    std::string    companion_path;

    bool           backend_ref = false;
    ggml_backend_t backend     = nullptr;
    ggml_backend_t cpu_backend = nullptr;
    // Second backend on the same device for the NAR half and the VAE, so a
    // song's render can overlap the next song's composing on another thread
    // (yue2-job.h's NAR lane). nullptr = everything runs on `backend`.
    ggml_backend_t backend_nar = nullptr;

    WeightCtx wctx_lm  = {};  // AR half
    WeightCtx wctx_nar = {};  // NAR half
    WeightCtx wctx_vae = {};

    size_t vram_lm  = 0;  // AR half (ConvRot: the whole blob)
    size_t vram_nar = 0;  // NAR half
    size_t vram_vae = 0;
    double load_ms  = 0.0;

    Yue2LmWeights  lm;
    std::unique_ptr<Yue2AitkModel> convrot;
    std::vector<std::unique_ptr<Yue2ConvRotAdapter>> convrot_adapters;
    Yue2VaeWeights vae;

    // name -> tensor, per file. Introspection only.
    std::map<std::string, ggml_tensor *> tmap_lm;
    std::map<std::string, ggml_tensor *> tmap_vae;
};

// ── Small helpers ────────────────────────────────────────────────────────────

#ifdef _WIN32
#    define YUE2_SEP "\\"
#else
#    define YUE2_SEP "/"
#endif

static bool yue2_file_exists(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        return false;
    }
    fclose(f);
    return true;
}

static std::string yue2_basename(const std::string & path) {
    size_t p = path.find_last_of("/\\");
    return p == std::string::npos ? path : path.substr(p + 1);
}

static uint64_t yue2_file_size(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        return 0;
    }
#ifdef _WIN32
    _fseeki64(f, 0, SEEK_END);
    const uint64_t n = (uint64_t) _ftelli64(f);
#else
    fseeko(f, 0, SEEK_END);
    const uint64_t n = (uint64_t) ftello(f);
#endif
    fclose(f);
    return n;
}

// List plain files in a directory. Deliberately local, mirrors mm3_list_dir.
static void yue2_list_dir(const std::string & dir, std::vector<std::string> * names) {
#ifdef _WIN32
    WIN32_FIND_DATAA fd;
    HANDLE           h = FindFirstFileA((dir + "\\*").c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) {
        return;
    }
    do {
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
            names->push_back(fd.cFileName);
        }
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    DIR * d = opendir(dir.c_str());
    if (!d) {
        return;
    }
    while (struct dirent * e = readdir(d)) {
        if (e->d_type != DT_DIR) {
            names->push_back(e->d_name);
        }
    }
    closedir(d);
#endif
}

static std::vector<int32_t> yue2_get_i32_arr(const GGUFModel & gf, const char * key) {
    std::vector<int32_t> out;
    int64_t              idx = gguf_find_key(gf.gguf, key);
    if (idx < 0 || gguf_get_kv_type(gf.gguf, idx) != GGUF_TYPE_ARRAY) {
        return out;
    }
    enum gguf_type et = gguf_get_arr_type(gf.gguf, idx);
    if (et != GGUF_TYPE_INT32 && et != GGUF_TYPE_UINT32) {
        return out;
    }
    size_t          n = gguf_get_arr_n(gf.gguf, idx);
    const int32_t * d = (const int32_t *) gguf_get_arr_data(gf.gguf, idx);
    out.assign(d, d + n);
    return out;
}

static std::string yue2_fmt(const char * fmt, int a) {
    char buf[256];
    snprintf(buf, sizeof(buf), fmt, a);
    return buf;
}

static std::string yue2_fmt2(const char * fmt, int a, int b) {
    char buf[256];
    snprintf(buf, sizeof(buf), fmt, a, b);
    return buf;
}

// Loader with config-derived shape validation — same contract as MM3Loader
// (engine/src/minimax/mm3-model.h): every tensor fetched by exact name,
// checked against the shape the KV metadata implies. Never exits the
// process — errors accumulate and the caller aborts the load cleanly.
struct Yue2Loader {
    WeightCtx *                            wctx   = nullptr;
    const GGUFModel *                      gf     = nullptr;
    std::map<std::string, ggml_tensor *> * tmap   = nullptr;
    std::vector<std::string> *             errors = nullptr;
    // Promote every loaded tensor to F32 at load time (gf_load_tensor_f32)
    // instead of keeping the file's stored type. Off for the LM and the VAE,
    // which want the quantized/F16 weights they were converted to. ON for
    // yue2-tok's head (yue2-tok-head.h): 42.8 M parameters is 171 MB at F32,
    // and an F32 src0 is the one ggml_mul_mat path that lands on a plain
    // cublasSgemm with no F16 round trip — which is what the FP32 stage
    // fixtures were captured against. It does NOT undo the F16 STORAGE
    // rounding already baked into a --outtype f16 file; it only stops a
    // second narrowing happening inside the matmul.
    bool                                   force_f32 = false;

    void fail(const std::string & msg) const {
        if (errors && errors->size() < 24) {
            errors->push_back(msg);
        }
    }

    ggml_tensor * req(const std::string & name, int64_t e0, int64_t e1 = 1, int64_t e2 = 1, int64_t e3 = 1) {
        if (gguf_find_tensor(gf->gguf, name.c_str()) < 0) {
            fail("missing tensor '" + name + "'");
            return nullptr;
        }
        ggml_tensor * src = ggml_get_tensor(gf->meta, name.c_str());
        if (!src) {
            fail("tensor '" + name + "' not in meta context");
            return nullptr;
        }
        const int64_t want[4] = { e0, e1, e2, e3 };
        for (int i = 0; i < 4; i++) {
            if (src->ne[i] != want[i]) {
                char buf[320];
                snprintf(buf, sizeof(buf),
                         "tensor '%s' shape mismatch: file [%lld,%lld,%lld,%lld] expected [%lld,%lld,%lld,%lld]",
                         name.c_str(), (long long) src->ne[0], (long long) src->ne[1], (long long) src->ne[2],
                         (long long) src->ne[3], (long long) want[0], (long long) want[1], (long long) want[2],
                         (long long) want[3]);
                fail(buf);
                return nullptr;
            }
        }
        // safe: presence verified above
        ggml_tensor * t = force_f32 ? gf_load_tensor_f32(wctx, *gf, name) : gf_load_tensor(wctx, *gf, name);
        if (t && tmap) {
            (*tmap)[name] = t;
        }
        return t;
    }
};

// ── Config parsing ───────────────────────────────────────────────────────────

static void yue2_parse_lm_config(const GGUFModel & gf, Yue2LmConfig * c) {
    c->context_length      = gf_get_u32(gf, "yue2.context_length");
    c->embedding_length    = gf_get_u32(gf, "yue2.embedding_length");
    c->block_count         = gf_get_u32(gf, "yue2.block_count");
    c->feed_forward_length = gf_get_u32(gf, "yue2.feed_forward_length");
    c->head_count          = gf_get_u32(gf, "yue2.attention.head_count");
    c->head_count_kv       = gf_get_u32(gf, "yue2.attention.head_count_kv");
    c->key_length          = gf_get_u32(gf, "yue2.attention.key_length");
    c->value_length        = gf_get_u32(gf, "yue2.attention.value_length");
    c->rms_eps             = gf_get_f32(gf, "yue2.attention.layer_norm_rms_epsilon");
    c->rope_freq_base      = gf_get_f32(gf, "yue2.rope.freq_base");
    c->vocab_size          = gf_get_u32(gf, "yue2.vocab_size");
    c->latent_dim          = gf_get_u32(gf, "yue2.latent_dim");
    c->max_latent_frames   = gf_get_u32(gf, "yue2.max_latent_frames");
    c->timestep_shift      = gf_get_f32(gf, "yue2.timestep_shift");
    c->softmax_scale       = gf_get_f32(gf, "yue2.attention.softmax_scale");

    c->tok_eod          = gf_get_u32(gf, "yue2.token.eod");
    c->tok_abc_start    = gf_get_u32(gf, "yue2.token.abc_start");
    c->tok_abc_end      = gf_get_u32(gf, "yue2.token.abc_end");
    c->tok_music_start  = gf_get_u32(gf, "yue2.token.music_start");
    c->tok_music_end    = gf_get_u32(gf, "yue2.token.music_end");
    c->tok_codec_offset = gf_get_u32(gf, "yue2.token.codec_offset");
    c->tok_codec_size   = gf_get_u32(gf, "yue2.token.codec_size");
    c->tok_latent_start = gf_get_u32(gf, "yue2.token.latent_start");
    c->tok_latent_end   = gf_get_u32(gf, "yue2.token.latent_end");
    c->tok_latent_pad   = gf_get_u32(gf, "yue2.token.latent_pad");

    c->abc.temperature        = gf_get_f32(gf, "yue2.sampling.abc.temperature");
    c->abc.top_p              = gf_get_f32(gf, "yue2.sampling.abc.top_p");
    c->abc.top_k              = gf_get_u32(gf, "yue2.sampling.abc.top_k");
    c->abc.repetition_penalty = gf_get_f32(gf, "yue2.sampling.abc.repetition_penalty");
    c->abc.penalty_window     = gf_get_u32(gf, "yue2.sampling.abc.penalty_window");
    c->abc.min_tokens         = gf_get_u32(gf, "yue2.sampling.abc.min_tokens");
    c->abc.max_tokens         = gf_get_u32(gf, "yue2.sampling.abc.max_tokens");

    c->semantic.temperature        = gf_get_f32(gf, "yue2.sampling.semantic.temperature");
    c->semantic.top_p              = gf_get_f32(gf, "yue2.sampling.semantic.top_p");
    c->semantic.top_k              = gf_get_u32(gf, "yue2.sampling.semantic.top_k");
    c->semantic.repetition_penalty = gf_get_f32(gf, "yue2.sampling.semantic.repetition_penalty");
    c->semantic.penalty_window     = gf_get_u32(gf, "yue2.sampling.semantic.penalty_window");
    c->semantic.min_tokens         = gf_get_u32(gf, "yue2.sampling.semantic.min_tokens");
    c->semantic.max_tokens         = gf_get_u32(gf, "yue2.sampling.semantic.max_tokens");

    c->ode_steps  = gf_get_u32(gf, "yue2.ode.steps");
    c->ode_method = gf_get_str(gf, "yue2.ode.method");
}

static void yue2_parse_vae_config(const GGUFModel & gf, Yue2VaeConfig * c) {
    c->variant             = gf_get_str(gf, "yue2vae.variant");
    c->sample_rate          = gf_get_u32(gf, "yue2vae.sample_rate");
    c->downsampling_ratio   = gf_get_u32(gf, "yue2vae.downsampling_ratio");
    c->audio_channels       = gf_get_u32(gf, "yue2vae.audio_channels");
    c->latent_dim           = gf_get_u32(gf, "yue2vae.latent_dim");
    c->encoder_latent_dim   = gf_get_u32(gf, "yue2vae.encoder_latent_dim");
    c->channels             = gf_get_u32(gf, "yue2vae.channels");
    c->strides              = yue2_get_i32_arr(gf, "yue2vae.strides");
    c->res_dilations        = yue2_get_i32_arr(gf, "yue2vae.res_dilations");
    c->dec_res_dilations    = yue2_get_i32_arr(gf, "yue2vae.dec_res_dilations");
    if (c->dec_res_dilations.empty()) {
        c->dec_res_dilations = c->res_dilations;
    }
    c->dec_pre_dilations    = yue2_get_i32_arr(gf, "yue2vae.dec_pre_dilations");
    c->strict_f32           = gf_get_bool(gf, "yue2vae.strict_f32");
    c->use_snake          = gf_get_bool(gf, "yue2vae.use_snake");
    c->snake_type           = gf_get_str(gf, "yue2vae.snake_type");
    c->snake_eps            = gf_get_f32(gf, "yue2vae.snake_eps");
    c->snake_formula        = gf_get_str(gf, "yue2vae.snake_formula");
    c->final_tanh           = gf_get_bool(gf, "yue2vae.final_tanh");
    c->output_clamp_min     = gf_get_f32(gf, "yue2vae.output_clamp_min");
    c->output_clamp_max     = gf_get_f32(gf, "yue2vae.output_clamp_max");
    c->weight_norm_folded   = gf_get_bool(gf, "yue2vae.weight_norm_folded");
    c->has_encoder          = gf_get_bool(gf, "yue2vae.has_encoder");
    c->decode_core_frames   = gf_get_u32(gf, "yue2vae.decode_core_frames");
    c->decode_halo_frames   = gf_get_u32(gf, "yue2vae.decode_halo_frames");
    c->required_halo        = gf_get_u32(gf, "yue2vae.required_halo");
}

// Sanity checks that catch a structurally wrong file before any VRAM is touched.
static void yue2_validate_lm_config(const Yue2LmConfig & c, std::vector<std::string> * errs) {
    auto need = [&](bool ok, const char * what) {
        if (!ok && errs->size() < 24) {
            errs->push_back(std::string("LM config: ") + what);
        }
    };
    need(c.block_count > 0, "yue2.block_count is 0 or missing");
    need(c.embedding_length > 0, "yue2.embedding_length is 0 or missing");
    need(c.vocab_size > 0, "yue2.vocab_size is 0 or missing");
    need(c.head_count > 0 && c.head_count_kv > 0, "head counts are 0 or missing");
    need(c.key_length > 0 && c.value_length > 0, "key/value length is 0 or missing");
    need(c.head_count * c.key_length == c.embedding_length, "head_count * key_length != embedding_length");
    need(c.latent_dim > 0, "yue2.latent_dim is 0 or missing");
    need(c.tok_eod > 0, "yue2.token.eod is 0 or missing");
    need(c.tok_music_end > c.tok_music_start, "yue2.token.music_end <= music_start");
    need(c.tok_codec_offset >= c.tok_music_end, "yue2.token.codec_offset < music_end");
}

static void yue2_validate_vae_config(const Yue2VaeConfig & c, std::vector<std::string> * errs) {
    auto need = [&](bool ok, const char * what) {
        if (!ok && errs->size() < 24) {
            errs->push_back(std::string("VAE config: ") + what);
        }
    };
    need(!c.strides.empty(), "yue2vae.strides is empty or missing");
    need(c.res_dilations.size() == 3, "yue2vae.res_dilations is not 3 entries");
    need(!c.dec_res_dilations.empty() && c.dec_res_dilations.size() <= 32,
         "yue2vae.dec_res_dilations is empty or longer than 32 entries");
    need(c.dec_pre_dilations.size() <= 32, "yue2vae.dec_pre_dilations is longer than 32 entries");
    need(c.channels > 0, "yue2vae.channels is 0 or missing");
    need(c.latent_dim > 0, "yue2vae.latent_dim is 0 or missing");
    need(c.audio_channels > 0, "yue2vae.audio_channels is 0 or missing");
    if (!c.strides.empty()) {
        uint32_t prod = 1;
        for (int32_t s : c.strides) {
            prod *= (uint32_t) s;
        }
        need(prod == c.downsampling_ratio, "product(strides) != downsampling_ratio");
    }
}

// ── Native yue2.cpp GGUFs ─────────────────────────────────────────────────
//
// yue2.cpp's own GGUFs (the YuE2-RS-FTW-4.6B release, for one) carry the HF
// config as one JSON string, keep the HF tensor names and leave out
// latent_pos_embed (yue2.cpp rebuilds it at load). The architecture is the
// same, so after gf_load this maps such a file onto our layout in memory:
// the yue2.* keys from the JSON, our tensor names. Nothing on disk changes.
// yue2_load_lm_tensors rebuilds the missing table.

static bool yue2_gguf_is_native(const GGUFModel & gf) {
    return gguf_find_key(gf.gguf, "yue2.config_json") >= 0 && gguf_find_key(gf.gguf, "yue2.embedding_length") < 0;
}

// HF tensor name -> ours, "" for a name this loader does not read.
static std::string yue2_native_tensor_name(const std::string & n) {
    static const std::map<std::string, std::string> flat = {
        { "model.embed_tokens.weight", "token_embd.weight" },
        { "lm_head.weight", "output.weight" },
        { "model.norm.weight", "output_norm.weight" },
        { "time_embedder.mlp.0.weight", "time_embd.0.weight" },
        { "time_embedder.mlp.0.bias", "time_embd.0.bias" },
        { "time_embedder.mlp.2.weight", "time_embd.1.weight" },
        { "time_embedder.mlp.2.bias", "time_embd.1.bias" },
        { "vae2llm.weight", "vae2llm.weight" },
        { "vae2llm.bias", "vae2llm.bias" },
        { "llm2vae.weight", "llm2vae.weight" },
        { "llm2vae.bias", "llm2vae.bias" },
    };
    static const std::map<std::string, std::string> layer = {
        { "input_layernorm.weight", "attn_norm.weight" },
        { "self_attn.q_proj.weight", "attn_q.weight" },
        { "self_attn.k_proj.weight", "attn_k.weight" },
        { "self_attn.v_proj.weight", "attn_v.weight" },
        { "self_attn.o_proj.weight", "attn_output.weight" },
        { "self_attn.q_norm.weight", "attn_q_norm.weight" },
        { "self_attn.k_norm.weight", "attn_k_norm.weight" },
        { "post_attention_layernorm.weight", "ffn_norm.weight" },
        { "mlp.gate_proj.weight", "ffn_gate.weight" },
        { "mlp.up_proj.weight", "ffn_up.weight" },
        { "mlp.down_proj.weight", "ffn_down.weight" },
        { "nar_input_layernorm.weight", "nar_attn_norm.weight" },
        { "nar_self_attn.q_proj.weight", "nar_attn_q.weight" },
        { "nar_self_attn.k_proj.weight", "nar_attn_k.weight" },
        { "nar_self_attn.v_proj.weight", "nar_attn_v.weight" },
        { "nar_self_attn.o_proj.weight", "nar_attn_output.weight" },
        { "nar_self_attn.q_norm.weight", "nar_attn_q_norm.weight" },
        { "nar_self_attn.k_norm.weight", "nar_attn_k_norm.weight" },
        { "nar_pre_mlp_layernorm.weight", "nar_ffn_norm.weight" },
        { "nar_mlp.gate_proj.weight", "nar_ffn_gate.weight" },
        { "nar_mlp.up_proj.weight", "nar_ffn_up.weight" },
        { "nar_mlp.down_proj.weight", "nar_ffn_down.weight" },
    };
    const auto f = flat.find(n);
    if (f != flat.end()) return f->second;
    const std::string pre = "model.layers.";
    if (n.compare(0, pre.size(), pre) != 0) return "";
    const size_t dot = n.find('.', pre.size());
    if (dot == std::string::npos) return "";
    const auto l = layer.find(n.substr(dot + 1));
    return l == layer.end() ? "" : "blk." + n.substr(pre.size(), dot - pre.size()) + "." + l->second;
}

// Map a native file onto our layout in place. A non-native file is left
// alone and returns true. False (and `err`) when the config JSON is unusable.
static bool yue2_gguf_adopt_native(GGUFModel * gf, std::string * err) {
    if (!yue2_gguf_is_native(*gf)) return true;
    const std::string js = gf_get_str(*gf, "yue2.config_json");
    yyjson_doc *      doc = yyjson_read(js.c_str(), js.size(), 0);
    yyjson_val *      root = doc ? yyjson_doc_get_root(doc) : nullptr;
    if (!root || !yyjson_is_obj(root)) {
        if (doc) yyjson_doc_free(doc);
        if (err) *err = "native yue2.cpp GGUF: yue2.config_json is not a JSON object";
        return false;
    }
    auto num = [&](const char * k, double def) {
        yyjson_val * v = yyjson_obj_get(root, k);
        return v && yyjson_is_num(v) ? yyjson_get_num(v) : def;
    };
    // num_hidden_layers and hidden_size have no default: guessing the depth
    // is how a 28-layer loop reads half a 38-layer file.
    const double layers = num("num_hidden_layers", 0), hidden = num("hidden_size", 0);
    const double head_dim = num("head_dim", 128);
    gguf_context * g = gf->gguf;
    gguf_set_val_u32(g, "yue2.context_length", (uint32_t) num("max_position_embeddings", 24576));
    gguf_set_val_u32(g, "yue2.embedding_length", (uint32_t) hidden);
    gguf_set_val_u32(g, "yue2.block_count", (uint32_t) layers);
    gguf_set_val_u32(g, "yue2.feed_forward_length", (uint32_t) num("intermediate_size", 6144));
    gguf_set_val_u32(g, "yue2.attention.head_count", (uint32_t) num("num_attention_heads", 16));
    gguf_set_val_u32(g, "yue2.attention.head_count_kv", (uint32_t) num("num_key_value_heads", 8));
    gguf_set_val_u32(g, "yue2.attention.key_length", (uint32_t) head_dim);
    gguf_set_val_u32(g, "yue2.attention.value_length", (uint32_t) head_dim);
    gguf_set_val_f32(g, "yue2.attention.layer_norm_rms_epsilon", (float) num("rms_norm_eps", 1e-6));
    gguf_set_val_f32(g, "yue2.attention.softmax_scale", (float) (1.0 / std::sqrt(head_dim)));
    gguf_set_val_f32(g, "yue2.rope.freq_base", (float) num("rope_theta", 1000000.0));
    gguf_set_val_u32(g, "yue2.vocab_size", (uint32_t) num("vocab_size", 184704));
    gguf_set_val_u32(g, "yue2.latent_dim", (uint32_t) num("latent_dim", 64));
    gguf_set_val_u32(g, "yue2.max_latent_frames", (uint32_t) num("max_latent_frames", 24576));
    gguf_set_val_f32(g, "yue2.timestep_shift", (float) num("timestep_shift", 1.0));
    yyjson_doc_free(doc);
    // Not in the native file: the protocol ids and m-a-p's sampling defaults
    // (yue2_generation_config.json), the same values convert-yue2.py writes.
    const struct { const char * k; uint32_t v; } ids[] = {
        { "yue2.token.eod", 151643 },        { "yue2.token.abc_start", 151847 },
        { "yue2.token.abc_end", 151848 },    { "yue2.token.music_start", 151851 },
        { "yue2.token.music_end", 151852 },  { "yue2.token.codec_offset", 151853 },
        { "yue2.token.codec_size", 32768 },  { "yue2.token.latent_start", 184621 },
        { "yue2.token.latent_end", 184622 }, { "yue2.token.latent_pad", 184623 },
        { "yue2.sampling.abc.top_k", 30 },   { "yue2.sampling.abc.penalty_window", 100 },
        { "yue2.sampling.abc.min_tokens", 32 }, { "yue2.sampling.abc.max_tokens", 4096 },
        { "yue2.sampling.semantic.top_k", 100 }, { "yue2.sampling.semantic.penalty_window", 50 },
        { "yue2.sampling.semantic.min_tokens", 200 }, { "yue2.sampling.semantic.max_tokens", 9000 },
        { "yue2.ode.steps", 32 },
    };
    for (const auto & e : ids) gguf_set_val_u32(g, e.k, e.v);
    const struct { const char * k; float v; } fs[] = {
        { "yue2.sampling.abc.temperature", 0.7f },       { "yue2.sampling.abc.top_p", 0.9f },
        { "yue2.sampling.abc.repetition_penalty", 1.005f }, { "yue2.sampling.semantic.temperature", 1.0f },
        { "yue2.sampling.semantic.top_p", 0.95f },       { "yue2.sampling.semantic.repetition_penalty", 1.2f },
    };
    for (const auto & e : fs) gguf_set_val_f32(g, e.k, e.v);
    gguf_set_val_str(g, "yue2.ode.method", "midpoint");

    // Rename in both places a lookup reads: the meta context (ggml_get_tensor)
    // and the gguf tensor info (gguf_find_tensor). gguf has no rename call;
    // the info name is the GGML_MAX_NAME char array behind gguf_get_tensor_name.
    for (int64_t i = 0; i < gguf_get_n_tensors(g); i++) {
        const std::string from = gguf_get_tensor_name(g, i);
        const std::string to   = yue2_native_tensor_name(from);
        if (to.empty()) continue;
        if (ggml_tensor * t = ggml_get_tensor(gf->meta, from.c_str())) ggml_set_name(t, to.c_str());
        snprintf(const_cast<char *>(gguf_get_tensor_name(g, i)), GGML_MAX_NAME, "%s", to.c_str());
    }
    if (!layers || !hidden) {
        if (err) *err = "native yue2.cpp GGUF: yue2.config_json has no num_hidden_layers or hidden_size";
        return false;
    }
    return true;
}

// The AudioPositionEmbedding table a native file leaves out, rebuilt the way
// modeling_yue2.py builds it (fp32 sin/cos, interleaved) and rounded to BF16
// like the checkpoint buffer. ponytail: about 1.7% of entries land one BF16
// ulp off the shipped buffer (libm vs torch sin at large arguments), which is
// what yue2.cpp itself runs with; load the verbatim table from a HOT-Step
// file if that ever proves audible.
static ggml_tensor * yue2_build_latent_pos_embed(WeightCtx * w, int64_t H, int64_t MF) {
    ggml_tensor * t = ggml_new_tensor_2d(w->ctx, GGML_TYPE_BF16, H, MF);
    ggml_set_name(t, "latent_pos_embed.weight");
    const size_t n = (size_t) H * (size_t) MF;
    w->staging.emplace_back(new float[(n + 1) / 2]);
    ggml_bf16_t * d   = reinterpret_cast<ggml_bf16_t *>(w->staging.back().get());
    const float   k   = (float) (-std::log(10000.0) / (double) H);
    for (int64_t i = 0; i < H / 2; i++) {
        const float div = std::exp((float) (2 * i) * k);
        for (int64_t p = 0; p < MF; p++) {
            const float a        = (float) p * div;
            d[p * H + 2 * i]     = ggml_fp32_to_bf16(std::sin(a));
            d[p * H + 2 * i + 1] = ggml_fp32_to_bf16(std::cos(a));
        }
    }
    w->pending.push_back({ t, d, n * sizeof(ggml_bf16_t), 0 });
    return t;
}

// ── Probe: read a file's header only, no weights ─────────────────────────────

static void yue2_probe_file(const std::string & path, Yue2FileInfo * fi, bool is_lm, Yue2LmConfig * lm_cfg,
                            Yue2VaeConfig * vae_cfg, std::vector<std::string> * errs) {
    fi->found = true;
    fi->path  = path;
    fi->name  = yue2_basename(path);

    GGUFModel gf = {};
    if (!gf_load(&gf, path.c_str())) {
        fi->probe_error = "gguf header parse failed";
        if (errs && errs->size() < 24) {
            errs->push_back(fi->name + ": " + fi->probe_error);
        }
        return;
    }

    fi->file_bytes = (uint64_t) gf.file_size;
    fi->arch       = gf_get_str(gf, "general.architecture");
    // A native yue2.cpp GGUF reads as ours from here on (quant label is a
    // string there, so general.file_type below stays 0).
    if (is_lm && !yue2_gguf_adopt_native(&gf, &fi->probe_error)) {
        if (errs && errs->size() < 24) {
            errs->push_back(fi->name + ": " + fi->probe_error);
        }
        gf_close(&gf);
        return;
    }
    fi->license    = gf_get_str(gf, "general.license");
    const int64_t type_idx = gguf_find_key(gf.gguf, "general.file_type");
    if (type_idx >= 0 && gguf_get_kv_type(gf.gguf, type_idx) == GGUF_TYPE_UINT32) {
        fi->file_type = gguf_get_val_u32(gf.gguf, type_idx);
    }
    fi->n_tensors  = (int) gguf_get_n_tensors(gf.gguf);

    uint64_t bytes = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(gf.gguf); i++) {
        ggml_tensor * t = ggml_get_tensor(gf.meta, gguf_get_tensor_name(gf.gguf, i));
        if (t) {
            bytes += (uint64_t) ggml_nbytes(t);
        }
    }
    fi->tensor_bytes = bytes;

    const std::string want_arch = is_lm ? "yue2" : "yue2-vae";
    if (fi->arch != want_arch) {
        fi->probe_error = "general.architecture is '" + fi->arch + "', expected '" + want_arch + "'";
        if (errs && errs->size() < 24) {
            errs->push_back(fi->name + ": " + fi->probe_error);
        }
        gf_close(&gf);
        return;
    }

    if (is_lm && lm_cfg) {
        yue2_parse_lm_config(gf, lm_cfg);
        yue2_validate_lm_config(*lm_cfg, errs);
    }
    if (!is_lm && vae_cfg) {
        yue2_parse_vae_config(gf, vae_cfg);
        yue2_validate_vae_config(*vae_cfg, errs);
    }

    fi->probe_ok = true;
    gf_close(&gf);
}

// ── Discovery ─────────────────────────────────────────────────────────────

// Plain ASCII case-insensitive compare -- avoids pulling in <cstring>'s
// strcasecmp/_stricmp split (quantize.cpp's #ifdef _WIN32 macro trick isn't
// worth repeating in a header included from six different .h files here).
static bool yue2_ieq(const std::string & a, const char * b) {
    size_t i = 0;
    for (; a[i] && b[i]; i++) {
        char ca = a[i], cb = b[i];
        if (ca >= 'A' && ca <= 'Z') {
            ca = (char) (ca - 'A' + 'a');
        }
        if (cb >= 'A' && cb <= 'Z') {
            cb = (char) (cb - 'A' + 'a');
        }
        if (ca != cb) {
            return false;
        }
    }
    return a[i] == '\0' && b[i] == '\0';
}

// Rank a quant token best-first. Mirrors mm3_quant_rank (engine/src/minimax/
// mm3-model.h) exactly: same ladder order, same "-imat suffix ranks one notch
// better than its plain twin" rule, same unknown-token fallback. Quantized
// files come from engine/tools/quantize.cpp's arch "yue2" rules (§2 of the
// quant-ladder doc); f32 has no quantize.cpp path (it is only ever the
// converter's own --type f32 output) but stays in the ladder as a rank
// between the converter's native types and the quantized ones.
static int yue2_quant_rank(const std::string & q) {
    static const char * order[] = { "bf16",  "f16",    "f32",    "q8_0",   "Q6_K",   "Q5_K_M",
                                    "Q5_K_S", "Q4_K_M", "Q4_K_S", "NVFP4",  "MXFP4",  "IQ4_XS",
                                    "Q3_K_L", "Q3_K_M", "Q3_K_S", "IQ3_XXS", "Q2_K",  "IQ2_XS",
                                    "IQ2_XXS" };
    // Case-insensitive on the base token: quantize.cpp writes filenames from
    // its uppercase VARIANTS[].name (Q6_K, IQ4_XS, ...), the converter writes
    // lowercase (bf16, f16, f32) -- accept whichever casing shows up on disk
    // rather than keeping two literal entries per token like mm3_quant_rank
    // does for its handful of dual-case tokens.
    std::string       base   = q;
    int               bonus  = 1;
    const std::string suffix = "-imat";
    if (base.size() > suffix.size() && base.compare(base.size() - suffix.size(), suffix.size(), suffix) == 0) {
        base  = base.substr(0, base.size() - suffix.size());
        bonus = 0;
    }
    for (int i = 0; i < (int) (sizeof(order) / sizeof(order[0])); i++) {
        if (yue2_ieq(base, order[i])) {
            return i * 2 + bonus;
        }
    }
    return 1000;  // unknown quant: offered, but never auto-selected over a known one
}

// Every yue2-lm-<type>.gguf across the search dirs (filename-only, no header
// probe), de-duplicated by type (earlier search dir wins, same "yue2/ before
// root" precedence as yue2_find_variant) and sorted best-first by
// yue2_quant_rank. Mirrors mm3_enumerate (engine/src/minimax/mm3-model.h).
static void yue2_enumerate_lm(const Yue2Model & m, std::vector<Yue2Variant> * out) {
    out->clear();
    const std::string prefix = "yue2-lm-";
    for (const auto & dir : m.search_dirs) {
        std::vector<std::string> names;
        yue2_list_dir(dir, &names);
        for (const auto & n : names) {
            if (n.size() <= prefix.size() + 5 || n.compare(0, prefix.size(), prefix) != 0) {
                continue;
            }
            if (n.compare(n.size() - 5, 5, ".gguf") != 0) {
                continue;
            }
            Yue2Variant v;
            v.type = n.substr(prefix.size(), n.size() - prefix.size() - 5);
            bool dup = false;
            for (const auto & e : *out) {
                if (e.type == v.type) {
                    dup = true;  // earlier search dir already supplied this type
                    break;
                }
            }
            if (dup) {
                continue;
            }
            v.path  = dir + YUE2_SEP + n;
            v.name  = n;
            v.bytes = yue2_file_size(v.path);
            out->push_back(v);
        }
    }
    std::sort(out->begin(), out->end(), [](const Yue2Variant & a, const Yue2Variant & b) {
        const int ra = yue2_quant_rank(a.type), rb = yue2_quant_rank(b.type);
        return ra != rb ? ra < rb : a.type < b.type;
    });
}

// Find the best-first yue2-<stem>-<quant>.gguf across the search dirs.
// known_quant: skip names whose tail is not a known quant, so the VAE stem
// "vae-rs-x3" never picks up yue2-vae-rs-x3-v2-f32.gguf.
static bool yue2_find_variant(const std::vector<std::string> & search_dirs, const std::string & stem,
                              std::string * out_path, bool known_quant = false) {
    const std::string prefix = std::string("yue2-") + stem + "-";
    std::string       best_path;
    int                best_rank = 1 << 30;
    for (const auto & dir : search_dirs) {
        std::vector<std::string> names;
        yue2_list_dir(dir, &names);
        for (const auto & n : names) {
            if (n.size() <= prefix.size() + 5 || n.compare(0, prefix.size(), prefix) != 0) {
                continue;
            }
            if (n.compare(n.size() - 5, 5, ".gguf") != 0) {
                continue;
            }
            const std::string quant = n.substr(prefix.size(), n.size() - prefix.size() - 5);
            const int         rank  = yue2_quant_rank(quant);
            if (known_quant && rank >= 1000) {
                continue;
            }
            if (rank < best_rank) {
                best_rank = rank;
                best_path = dir + YUE2_SEP + n;
            }
        }
        if (!best_path.empty()) {
            break;  // this dir supplied a match; mirrors mm3's "subdir wins" ordering
        }
    }
    if (best_path.empty()) {
        return false;
    }
    *out_path = best_path;
    return true;
}

// Cheap filename-only probe: does <models_dir>/yue2/ (or its root) hold ANY
// yue2-lm-*.gguf? No header read. Mirrors mm3_weights_present() — this is
// the function hot-step-families.h's commented-out row already names.
static bool yue2_weights_present(const char * models_dir) {
    if (!models_dir || !models_dir[0]) {
        return false;
    }
    const std::string root    = models_dir;
    const std::string dirs[2] = { root + YUE2_SEP "yue2", root };
    for (const auto & dir : dirs) {
        std::vector<std::string> names;
        yue2_list_dir(dir, &names);
        for (const auto & n : names) {
            if (n.size() > 12 && n.compare(0, 8, "yue2-lm-") == 0 && n.compare(n.size() - 5, 5, ".gguf") == 0) {
                return true;
            }
        }
    }
    return false;
}

// Locate the LM GGUF and both VAE variant GGUFs, and probe their headers.
// Cheap (mmap + header parse, no weight reads). Safe to call when nothing is
// there — YuE2 is simply reported unavailable via Yue2FileInfo::found.
//
// `lm_type_override`, when non-null/non-empty, pins the LM file to the exact
// yue2-lm-<lm_type_override>.gguf (first search dir that has it) instead of
// yue2_find_variant's best-first pick — quant-ladder measurement needs every
// type probed in turn (bf16 as reference, then each quantize.cpp output),
// not always the best one on disk. nullptr/empty preserves the normal
// best-first behavior for every other caller.
// Probe every VAE variant slot that has no file yet. Header reads only, and a
// slot already found is left alone, so it is safe while a VAE is resident:
// GET /yue2/props calls it so a VAE downloaded after startup shows up without
// an engine restart.
static void yue2_discover_missing_vae(Yue2Model * m) {
    for (int v = 0; v < YUE2_VAE_VARIANT_COUNT; v++) {
        std::string path;
        const std::string stem = std::string("vae-") + YUE2_VAE_VARIANT_NAME[v];
        if (!m->vae_file[v].found && yue2_find_variant(m->search_dirs, stem, &path, /*known_quant=*/true)) {
            Yue2VaeConfig cfg;  // scratch — the model's own vae_cfg is filled at load time
            yue2_probe_file(path, &m->vae_file[v], /*is_lm=*/false, nullptr, &cfg, &m->meta_errors);
        }
    }
}

// A ConvRot LM type: "convrot" (the 3B) or "<variant>-convrot".
static bool yue2_is_convrot_type(const std::string & t) {
    return t == "convrot" || (t.size() > 8 && t.compare(t.size() - 8, 8, "-convrot") == 0);
}

// Every yue2_<name>_int8_convrot.safetensors across the search dirs, typed by
// yue2_lm_type_of ("convrot" for the 3B, "<name>-convrot" otherwise), so
// yue2_rs_ftw_4.6b_... pairs with yue2-lm-rs-ftw-4.6b-*.gguf.
static void yue2_enumerate_convrot(const std::vector<std::string> & search_dirs, std::vector<Yue2Variant> * out) {
    for (const auto & dir : search_dirs) {
        std::vector<std::string> names;
        yue2_list_dir(dir, &names);
        for (const auto & n : names) {
            const std::string type = yue2_lm_type_of(n);
            if (!yue2_is_convrot_type(type) || n.compare(n.size() - 12, 12, ".safetensors") != 0) continue;
            bool dup = false;
            for (const auto & e : *out) dup |= e.type == type;
            if (!dup) out->push_back({ type, dir + YUE2_SEP + n, n, yue2_file_size(dir + YUE2_SEP + n) });
        }
    }
}

static void yue2_discover(Yue2Model * m, const char * models_dir, const char * lm_type_override = nullptr) {
    m->lm_type_want = lm_type_override ? lm_type_override : "";
    m->models_dir = models_dir ? models_dir : "";
    m->search_dirs.clear();
    m->meta_errors.clear();
    m->lm_file = Yue2FileInfo{};
    m->convrot_path.clear();
    m->convrot_probe_ok = false;
    m->convrot_probe_error.clear();
    for (int v = 0; v < YUE2_VAE_VARIANT_COUNT; v++) {
        m->vae_file[v] = Yue2FileInfo{};
    }

    if (m->models_dir.empty()) {
        return;
    }

    m->search_dirs.push_back(m->models_dir + YUE2_SEP "yue2");
    m->search_dirs.push_back(m->models_dir);

    std::string lm_path;
    bool        have_lm_path = false;
    std::vector<Yue2Variant> convrots;
    yue2_enumerate_convrot(m->search_dirs, &convrots);
    if (lm_type_override && yue2_is_convrot_type(lm_type_override)) {
        // The GGUF only supplies configuration and tokenizer; take the same
        // variant's when installed, so props and adapter homes name the right model.
        const std::string variant = yue2_lm_variant(lm_type_override);
        have_lm_path = (!variant.empty() && yue2_find_variant(m->search_dirs, "lm-" + variant, &lm_path, true)) ||
                       yue2_find_variant(m->search_dirs, "lm", &lm_path);
        for (const auto & v : convrots) {
            if (v.type == lm_type_override) { m->convrot_path = v.path; break; }
        }
        if (m->convrot_path.empty()) {
            m->meta_errors.push_back("ConvRot checkpoint for '" + std::string(lm_type_override) + "' not installed");
        }
        if (!have_lm_path) {
            m->meta_errors.push_back("ConvRot generation currently needs a YuE2 LM GGUF for config and tokenizer");
        }
    } else if (lm_type_override && lm_type_override[0]) {
        const std::string want = std::string("yue2-lm-") + lm_type_override + ".gguf";
        for (const auto & dir : m->search_dirs) {
            const std::string candidate = dir + YUE2_SEP + want;
            if (yue2_file_exists(candidate)) {
                lm_path      = candidate;
                have_lm_path = true;
                break;
            }
        }
        if (!have_lm_path && m->meta_errors.size() < 24) {
            m->meta_errors.push_back("--lm-type '" + std::string(lm_type_override) + "': no " + want +
                                      " under " + m->search_dirs[0] + " or " + m->search_dirs[1]);
        }
    } else {
        have_lm_path = yue2_find_variant(m->search_dirs, "lm", &lm_path);
    }
    if (have_lm_path) {
        yue2_probe_file(lm_path, &m->lm_file, /*is_lm=*/true, &m->lm_cfg, nullptr, &m->meta_errors);
    }
    yue2_enumerate_lm(*m, &m->lm_variants);
    if (m->convrot_path.empty()) {
        for (const auto & v : convrots) {
            if (v.type == "convrot") { m->convrot_path = v.path; break; }
        }
    }
    if (!m->convrot_path.empty()) {
        Yue2AitkCheckpoint checkpoint;
        m->convrot_probe_ok = checkpoint.open(m->convrot_path.c_str(), &m->convrot_probe_error);
        if (!m->convrot_probe_ok && lm_type_override && yue2_is_convrot_type(lm_type_override))
            m->meta_errors.push_back(m->convrot_probe_error);
    }
    m->lm_variants.insert(m->lm_variants.end(), convrots.begin(), convrots.end());
    yue2_discover_missing_vae(m);
}

static bool yue2_available(const Yue2Model & m) {
    return m.lm_file.found && m.lm_file.probe_ok &&
           (!yue2_is_convrot_type(m.lm_type_want) || m.convrot_probe_ok);
}

// ── Weight loading ────────────────────────────────────────────────────────

static bool yue2_load_lm_tensors(Yue2Model * m, const GGUFModel & gf, std::vector<std::string> * errs,
                                 bool ar = true, bool nar = true) {
    const Yue2LmConfig & c = m->lm_cfg;
    const int64_t        H = c.embedding_length;
    const int64_t        V = c.vocab_size;
    const int64_t        D = c.key_length;
    const int64_t        Q = (int64_t) c.head_count * D;
    const int64_t        K = (int64_t) c.head_count_kv * D;
    const int64_t        F = c.feed_forward_length;
    const int64_t         LD = c.latent_dim;
    const int64_t         MF = c.max_latent_frames;
    const int             L  = (int) c.block_count;

    // Two weight contexts, one per half, so either can leave VRAM on its own
    // (doc 30 #5). AR budget: 3 (embed/norm/output) + L * 11. NAR budget:
    // 1 (its own output_norm) + 4 (vae2llm+llm2vae) + 4 (time_embd) + 1
    // (latent_pos_embed) + L * 11.
    if (ar) wctx_init(&m->wctx_lm, 3 + L * 11);
    if (nar) wctx_init(&m->wctx_nar, 10 + L * 11);
    Yue2Loader ld{ &m->wctx_lm, &gf, &m->tmap_lm, errs };
    Yue2Loader ldn{ &m->wctx_nar, &gf, &m->tmap_lm, errs };

    if (ar) {
        m->lm.token_embd  = ld.req("token_embd.weight", H, V);
        m->lm.output_norm = ld.req("output_norm.weight", H);
        m->lm.output      = ld.req("output.weight", H, V);  // distinct tensor: not tied to token_embd
    }
    if (nar) {
        m->lm.nar_output_norm = ldn.req("output_norm.weight", H);
        m->lm.vae2llm_w      = ldn.req("vae2llm.weight", LD, H);
        m->lm.vae2llm_b      = ldn.req("vae2llm.bias", H);
        m->lm.llm2vae_w      = ldn.req("llm2vae.weight", H, LD);
        m->lm.llm2vae_b      = ldn.req("llm2vae.bias", LD);
        m->lm.time_embd_w[0] = ldn.req("time_embd.0.weight", 256, H);
        m->lm.time_embd_b[0] = ldn.req("time_embd.0.bias", H);
        m->lm.time_embd_w[1] = ldn.req("time_embd.1.weight", H, H);
        m->lm.time_embd_b[1] = ldn.req("time_embd.1.bias", H);
        if (gguf_find_tensor(gf.gguf, "latent_pos_embed.weight") < 0 && gguf_find_key(gf.gguf, "yue2.config_json") >= 0) {
            m->lm.latent_pos_embed = yue2_build_latent_pos_embed(&m->wctx_nar, H, MF);  // native yue2.cpp file
            m->tmap_lm["latent_pos_embed.weight"] = m->lm.latent_pos_embed;
        } else {
            m->lm.latent_pos_embed = ldn.req("latent_pos_embed.weight", H, MF);
        }
    }

    // TRAP (05-gguf-layout.md §3.3): latent_pos_embed must never be
    // block-quantized -- it is read by a plain ggml_get_rows index gather
    // (yue2-nar-graph.h), not a matmul, and recompute-then-round-trip from
    // the textbook sinusoid formula already mismatches the checkpoint's own
    // stored values in 62,153/50,331,648 entries, so a lossy quant on top
    // would only compound that. quantize.cpp's should_quantize() excludes
    // this tensor by name for exactly this reason (see its YUE2 POLICY
    // comment) -- this assert is the loader's own backstop in case a future
    // quantizer or hand-edited GGUF skips that exclusion.
    //
    // On an UNQUANTIZED file (plain converter output, every big matmul weight
    // sharing one NATIVE dtype) it must additionally match token_embd's own
    // type exactly -- that is the stronger invariant the comment above used
    // to assert unconditionally, before quantize.cpp made token_embd's type
    // independently choosable per variant (Q8_0/Q6_K/... via VARIANTS[].embed)
    // while latent_pos_embed stays untouched. Once token_embd itself is a
    // quantized type, exact equality is no longer the right test; "still a
    // genuine float type" is.
    if (m->lm.latent_pos_embed) {
        if (ggml_is_quantized(m->lm.latent_pos_embed->type)) {
            char buf[192];
            snprintf(buf, sizeof(buf), "latent_pos_embed.weight was block-quantized (type %d) -- must stay F32/F16/BF16",
                     (int) m->lm.latent_pos_embed->type);
            ld.fail(buf);
        } else if (m->lm.token_embd && !ggml_is_quantized(m->lm.token_embd->type) &&
                   m->lm.latent_pos_embed->type != m->lm.token_embd->type) {
            char buf[192];
            snprintf(buf, sizeof(buf),
                     "latent_pos_embed.weight type (%d) != token_embd.weight type (%d) — NATIVE policy violated",
                     (int) m->lm.latent_pos_embed->type, (int) m->lm.token_embd->type);
            ld.fail(buf);
        }
    }

    if (ar) m->lm.blk.assign((size_t) L, Yue2LmLayer{});
    if (nar) m->lm.nar_blk.assign((size_t) L, Yue2NarLayer{});
    for (int i = 0; i < L; i++) {
        if (ar) {
        Yue2LmLayer & b = m->lm.blk[(size_t) i];
        b.attn_norm    = ld.req(yue2_fmt("blk.%d.attn_norm.weight", i), H);
        b.attn_q       = ld.req(yue2_fmt("blk.%d.attn_q.weight", i), H, Q);
        b.attn_k       = ld.req(yue2_fmt("blk.%d.attn_k.weight", i), H, K);
        b.attn_v       = ld.req(yue2_fmt("blk.%d.attn_v.weight", i), H, K);
        b.attn_output  = ld.req(yue2_fmt("blk.%d.attn_output.weight", i), Q, H);
        b.attn_q_norm  = ld.req(yue2_fmt("blk.%d.attn_q_norm.weight", i), D);
        b.attn_k_norm  = ld.req(yue2_fmt("blk.%d.attn_k_norm.weight", i), D);
        b.ffn_norm     = ld.req(yue2_fmt("blk.%d.ffn_norm.weight", i), H);
        b.ffn_gate     = ld.req(yue2_fmt("blk.%d.ffn_gate.weight", i), H, F);
        b.ffn_up       = ld.req(yue2_fmt("blk.%d.ffn_up.weight", i), H, F);
        b.ffn_down     = ld.req(yue2_fmt("blk.%d.ffn_down.weight", i), F, H);
        }

        if (nar) {
        Yue2NarLayer & nb = m->lm.nar_blk[(size_t) i];
        nb.attn_norm    = ldn.req(yue2_fmt("blk.%d.nar_attn_norm.weight", i), H);
        nb.attn_q       = ldn.req(yue2_fmt("blk.%d.nar_attn_q.weight", i), H, Q);
        nb.attn_k       = ldn.req(yue2_fmt("blk.%d.nar_attn_k.weight", i), H, K);
        nb.attn_v       = ldn.req(yue2_fmt("blk.%d.nar_attn_v.weight", i), H, K);
        nb.attn_output  = ldn.req(yue2_fmt("blk.%d.nar_attn_output.weight", i), Q, H);
        nb.attn_q_norm  = ldn.req(yue2_fmt("blk.%d.nar_attn_q_norm.weight", i), D);
        nb.attn_k_norm  = ldn.req(yue2_fmt("blk.%d.nar_attn_k_norm.weight", i), D);
        nb.ffn_norm     = ldn.req(yue2_fmt("blk.%d.nar_ffn_norm.weight", i), H);
        nb.ffn_gate     = ldn.req(yue2_fmt("blk.%d.nar_ffn_gate.weight", i), H, F);
        nb.ffn_up       = ldn.req(yue2_fmt("blk.%d.nar_ffn_up.weight", i), H, F);
        nb.ffn_down     = ldn.req(yue2_fmt("blk.%d.nar_ffn_down.weight", i), F, H);
        }

        if (!errs->empty()) {
            break;  // one bad layer means the file is wrong; don't spam 28 copies
        }
    }
    return errs->empty();
}

// Decoder channel widths per block, index 0..NB (NB=strides.size(), 6 for
// both shipped checkpoints): encoder forward order is
// [channels, channels, 2*channels, 4*channels, 8*channels, 16*channels, 32*channels]
// (c_mults=[1,2,4,8,16,32] with a leading 1 duplicated, per
// 04-weights-inventory.md §3.2); the decoder runs the exact reverse. Neither
// c_mults nor these per-block widths are their own GGUF KV — only `channels`
// and `strides` are — so this formula is the loader's one hardcoded piece of
// architecture knowledge, same status as MM3's own fixed vocoder ladder.
static std::vector<int64_t> yue2_vae_encoder_widths(const Yue2VaeConfig & c) {
    const int64_t        ch = c.channels;
    const size_t          nb = c.strides.size();
    std::vector<int64_t> w(nb + 1, ch);
    for (size_t i = 1; i <= nb; i++) {
        w[i] = ch * (int64_t) (1ull << (i - 1));
    }
    return w;
}

static bool yue2_load_vae_tensors(Yue2Model * m, const GGUFModel & gf, bool want_encoder,
                                  std::vector<std::string> * errs) {
    const Yue2VaeConfig & c  = m->vae_cfg;
    const size_t           NB = c.strides.size();
    const size_t           NR = c.res_dilations.size();      // encoder: always 3
    const size_t           NRD = c.dec_res_dilations.size();  // decoder: 3, or more when grown

    const std::vector<int64_t> ew = yue2_vae_encoder_widths(c);  // size NB+1, index 0..NB
    // Decoder widths are the exact reverse: dw[i] = ew[NB-i].
    auto dw = [&](size_t i) { return ew[NB - i]; };

    // Budget: dec (2 conv_in + NB*(2 snake_pre + 2 upsample + NRD*8) + 2 snake_out + 1 conv_out)
    // + optionally enc (mirror shape, minus the dec asymmetries).
    const size_t NPRE = c.dec_pre_dilations.size();  // decoder latent-rate units: 0, or 3 for rs-x3
    const int n_dec = 2 + (int) NPRE * 8 + (int) NB * (2 + 2 + (int) NRD * 8) + 2 + 1;
    const int n_enc = want_encoder ? 2 + (int) NB * ((int) NR * 8 + 2 + 2) + 2 + 2 : 0;
    wctx_init(&m->wctx_vae, n_dec + n_enc);
    Yue2Loader ld{ &m->wctx_vae, &gf, &m->tmap_vae, errs };

    // ── decoder ──
    m->vae.dec_conv_in_w = ld.req("dec.conv_in.weight", 7, c.latent_dim, dw(0));
    m->vae.dec_conv_in_b = ld.req("dec.conv_in.bias", dw(0));

    m->vae.dec_pre.assign(NPRE, Yue2VaeResUnit{});
    for (size_t r = 0; r < NPRE && errs->empty(); r++) {
        Yue2VaeResUnit & ru = m->vae.dec_pre[r];
        const int        ri = (int) r;
        const int64_t    ch = dw(0);
        ru.snake1_alpha = ld.req(yue2_fmt("dec.pre.%d.snake1.alpha", ri), ch);
        ru.snake1_beta  = ld.req(yue2_fmt("dec.pre.%d.snake1.beta", ri), ch);
        ru.conv1_w      = ld.req(yue2_fmt("dec.pre.%d.conv1.weight", ri), 7, ch, ch);
        ru.conv1_b      = ld.req(yue2_fmt("dec.pre.%d.conv1.bias", ri), ch);
        ru.snake2_alpha = ld.req(yue2_fmt("dec.pre.%d.snake2.alpha", ri), ch);
        ru.snake2_beta  = ld.req(yue2_fmt("dec.pre.%d.snake2.beta", ri), ch);
        ru.conv2_w      = ld.req(yue2_fmt("dec.pre.%d.conv2.weight", ri), 1, ch, ch);
        ru.conv2_b      = ld.req(yue2_fmt("dec.pre.%d.conv2.bias", ri), ch);
    }

    m->vae.dec_blk.assign(NB, Yue2VaeDecBlock{});
    for (size_t bi = 0; bi < NB && errs->empty(); bi++) {
        const int           b    = (int) bi + 1;  // blocks are 1-indexed in the GGUF
        const int64_t        cin  = dw(bi);
        const int64_t        cout = dw(bi + 1);
        const int64_t        stride = c.strides[NB - 1 - bi];  // decoder runs strides reversed
        Yue2VaeDecBlock &    db   = m->vae.dec_blk[bi];

        db.snake_pre_alpha = ld.req(yue2_fmt("dec.blk.%d.snake_pre.alpha", b), cin);
        db.snake_pre_beta  = ld.req(yue2_fmt("dec.blk.%d.snake_pre.beta", b), cin);
        db.upsample_w      = ld.req(yue2_fmt("dec.blk.%d.upsample.weight", b), stride * 2, cout, cin);
        db.upsample_b      = ld.req(yue2_fmt("dec.blk.%d.upsample.bias", b), cout);

        // Dilation (1/3/9 across r=0..2) affects conv1's receptive field at
        // graph-build time, not its stored tensor shape — nothing to check here.
        db.res.assign(NRD, Yue2VaeResUnit{});
        for (size_t r = 0; r < NRD && errs->empty(); r++) {
            Yue2VaeResUnit & ru = db.res[r];
            ru.snake1_alpha = ld.req(yue2_fmt2("dec.blk.%d.res.%d.snake1.alpha", b, (int) r), cout);
            ru.snake1_beta  = ld.req(yue2_fmt2("dec.blk.%d.res.%d.snake1.beta", b, (int) r), cout);
            ru.conv1_w      = ld.req(yue2_fmt2("dec.blk.%d.res.%d.conv1.weight", b, (int) r), 7, cout, cout);
            ru.conv1_b      = ld.req(yue2_fmt2("dec.blk.%d.res.%d.conv1.bias", b, (int) r), cout);
            ru.snake2_alpha = ld.req(yue2_fmt2("dec.blk.%d.res.%d.snake2.alpha", b, (int) r), cout);
            ru.snake2_beta  = ld.req(yue2_fmt2("dec.blk.%d.res.%d.snake2.beta", b, (int) r), cout);
            ru.conv2_w      = ld.req(yue2_fmt2("dec.blk.%d.res.%d.conv2.weight", b, (int) r), 1, cout, cout);
            ru.conv2_b      = ld.req(yue2_fmt2("dec.blk.%d.res.%d.conv2.bias", b, (int) r), cout);
        }
    }

    m->vae.dec_snake_out_alpha = ld.req("dec.snake_out.alpha", dw(NB));
    m->vae.dec_snake_out_beta  = ld.req("dec.snake_out.beta", dw(NB));
    // dec.conv_out has NO bias — decoder.layers.8 is the one bias=False WNConv1d
    // in the whole stack (04-weights-inventory.md §3.1). Don't look for one.
    m->vae.dec_conv_out_w = ld.req("dec.conv_out.weight", 7, dw(NB), c.audio_channels);

    // ── encoder (optional, decoder_only by default) ──
    if (want_encoder && errs->empty()) {
        m->vae.enc_conv_in_w = ld.req("enc.conv_in.weight", 7, c.audio_channels, ew[0]);
        m->vae.enc_conv_in_b = ld.req("enc.conv_in.bias", ew[0]);

        m->vae.enc_blk.assign(NB, Yue2VaeEncBlock{});
        for (size_t bi = 0; bi < NB && errs->empty(); bi++) {
            const int      b    = (int) bi + 1;
            const int64_t  cin  = ew[bi];
            const int64_t  cout = ew[bi + 1];
            const int64_t  stride = c.strides[bi];  // encoder runs strides forward
            Yue2VaeEncBlock & eb = m->vae.enc_blk[bi];

            eb.res.assign(NR, Yue2VaeResUnit{});
            for (size_t r = 0; r < NR && errs->empty(); r++) {
                Yue2VaeResUnit & ru = eb.res[r];
                ru.snake1_alpha = ld.req(yue2_fmt2("enc.blk.%d.res.%d.snake1.alpha", b, (int) r), cin);
                ru.snake1_beta  = ld.req(yue2_fmt2("enc.blk.%d.res.%d.snake1.beta", b, (int) r), cin);
                ru.conv1_w      = ld.req(yue2_fmt2("enc.blk.%d.res.%d.conv1.weight", b, (int) r), 7, cin, cin);
                ru.conv1_b      = ld.req(yue2_fmt2("enc.blk.%d.res.%d.conv1.bias", b, (int) r), cin);
                ru.snake2_alpha = ld.req(yue2_fmt2("enc.blk.%d.res.%d.snake2.alpha", b, (int) r), cin);
                ru.snake2_beta  = ld.req(yue2_fmt2("enc.blk.%d.res.%d.snake2.beta", b, (int) r), cin);
                ru.conv2_w      = ld.req(yue2_fmt2("enc.blk.%d.res.%d.conv2.weight", b, (int) r), 1, cin, cin);
                ru.conv2_b      = ld.req(yue2_fmt2("enc.blk.%d.res.%d.conv2.bias", b, (int) r), cin);
            }
            eb.snake_post_alpha = ld.req(yue2_fmt("enc.blk.%d.snake_post.alpha", b), cin);
            eb.snake_post_beta  = ld.req(yue2_fmt("enc.blk.%d.snake_post.beta", b), cin);
            eb.downsample_w     = ld.req(yue2_fmt("enc.blk.%d.downsample.weight", b), stride * 2, cin, cout);
            eb.downsample_b     = ld.req(yue2_fmt("enc.blk.%d.downsample.bias", b), cout);
        }

        m->vae.enc_snake_out_alpha = ld.req("enc.snake_out.alpha", ew[NB]);
        m->vae.enc_snake_out_beta  = ld.req("enc.snake_out.beta", ew[NB]);
        m->vae.enc_conv_out_w      = ld.req("enc.conv_out.weight", 3, ew[NB], c.encoder_latent_dim);
        m->vae.enc_conv_out_b      = ld.req("enc.conv_out.bias", c.encoder_latent_dim);
        m->vae.enc_loaded          = errs->empty();
    }

    return errs->empty();
}

// ── Load / unload ────────────────────────────────────────────────────────

static size_t yue2_vram_bytes(const Yue2Model & m) {
    return m.vram_lm + m.vram_nar + m.vram_vae;
}

// Which merged-adapter entries belong to a half: "ar" rows to the AR half,
// "nar" rows to the NAR half. Used by the half-eviction below and by
// yue2_apply_adapters so a re-merge of one half never double-counts.
static void yue2_forget_merged(Yue2Model * m, bool ar, bool nar) {
    auto & v = m->lm_adapter_merged;
    v.erase(std::remove_if(v.begin(), v.end(),
                           [&](const Yue2Model::MergedAdapter & e) {
                               return (ar && e.family == "ar") || (nar && e.family == "nar");
                           }),
            v.end());
    bool has_ar = false, has_nar = false;
    int  total  = 0;
    for (const auto & e : v) {
        total += e.tensors;
        has_ar |= e.family == "ar";
        has_nar |= e.family == "nar";
    }
    m->lm_adapter_tensors = total;
    m->lm_adapter_family  = (has_ar && has_nar) ? "ar+nar" : has_ar ? "ar" : has_nar ? "nar" : "";
    if (v.empty()) m->lm_adapter_desc.clear();
}

// Drop one or both halves of the LM from VRAM, leaving the backend, the VAE
// and the other half alone (doc 30 #5: AR runs plan+semantic, then makes room
// for NAR, which makes room for the VAE). ConvRot models load as one blob and
// cannot be split; they are left resident. The merged-adapter bookkeeping for
// the evicted half goes with it — the next load of that half re-merges.
static void yue2_evict_half(Yue2Model * m, bool ar, bool nar) {
    if (m->convrot) return;
    const int L = (int) m->lm_cfg.block_count;
    if (ar && m->lm_resident) {
        wctx_free(&m->wctx_lm);
        m->wctx_lm = {};
        m->lm.token_embd = m->lm.output_norm = m->lm.output = nullptr;
        m->lm.blk.clear();
        for (int i = 0; i < L; i++) {
            const char * sites[] = { "attn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm",
                                     "attn_k_norm", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down" };
            for (const char * s : sites) m->tmap_lm.erase("blk." + std::to_string(i) + "." + s + ".weight");
        }
        m->tmap_lm.erase("token_embd.weight");
        m->tmap_lm.erase("output.weight");
        if (!m->nar_resident) m->tmap_lm.erase("output_norm.weight");
        m->vram_lm     = 0;
        m->lm_resident = false;
        fprintf(stderr, "[YuE2] Evicted the AR half\n");
    }
    if (nar && m->nar_resident) {
        wctx_free(&m->wctx_nar);
        m->wctx_nar = {};
        m->lm.nar_output_norm = nullptr;
        m->lm.vae2llm_w = m->lm.vae2llm_b = m->lm.llm2vae_w = m->lm.llm2vae_b = nullptr;
        m->lm.time_embd_w[0] = m->lm.time_embd_w[1] = m->lm.time_embd_b[0] = m->lm.time_embd_b[1] = nullptr;
        m->lm.latent_pos_embed = nullptr;
        m->lm.nar_blk.clear();
        for (int i = 0; i < L; i++) {
            const char * sites[] = { "nar_attn_norm", "nar_attn_q", "nar_attn_k", "nar_attn_v", "nar_attn_output",
                                     "nar_attn_q_norm", "nar_attn_k_norm", "nar_ffn_norm", "nar_ffn_gate",
                                     "nar_ffn_up", "nar_ffn_down" };
            for (const char * s : sites) m->tmap_lm.erase("blk." + std::to_string(i) + "." + s + ".weight");
        }
        for (const char * n : { "vae2llm.weight", "vae2llm.bias", "llm2vae.weight", "llm2vae.bias",
                                "time_embd.0.weight", "time_embd.0.bias", "time_embd.1.weight", "time_embd.1.bias",
                                "latent_pos_embed.weight" }) {
            m->tmap_lm.erase(n);
        }
        if (!m->lm_resident) m->tmap_lm.erase("output_norm.weight");
        m->vram_nar     = 0;
        m->nar_resident = false;
        fprintf(stderr, "[YuE2] Evicted the NAR half\n");
    }
    yue2_forget_merged(m, ar, nar);
}

static void yue2_unload(Yue2Model * m) {
    m->vae_decode_cache.reset();
    if (!m->backend_ref && !m->lm_resident && !m->nar_resident && !m->vae_resident && !m->wctx_lm.ctx &&
        !m->wctx_nar.ctx && !m->wctx_vae.ctx) {
        return;
    }
    m->convrot_adapters.clear();
    m->convrot.reset();
    wctx_free(&m->wctx_lm);
    wctx_free(&m->wctx_nar);
    wctx_free(&m->wctx_vae);
    m->wctx_lm  = {};
    m->wctx_nar = {};
    m->wctx_vae = {};
    m->lm    = Yue2LmWeights{};
    m->vae   = Yue2VaeWeights{};
    m->tmap_lm.clear();
    m->tmap_vae.clear();
    m->vram_lm     = 0;
    m->vram_nar    = 0;
    m->vram_vae    = 0;
    m->load_ms     = 0.0;
    m->lm_resident  = false;
    m->nar_resident = false;
    m->vae_resident = false;
    // The merged-adapter description belongs to the RESIDENT weights, which
    // have just gone away. lm_adapter_want (the request) deliberately
    // survives, so the next warm/synth re-merges the same set.
    m->lm_adapter_desc.clear();
    m->lm_adapter_tensors = 0;
    m->companion_applied  = false;
    m->companion_path.clear();
    m->lm_adapter_family.clear();
    m->lm_adapter_merged.clear();
    if (m->backend_nar) {
        ggml_backend_free(m->backend_nar);
        m->backend_nar = nullptr;
    }
    if (m->backend_ref) {
        backend_release(m->backend, m->cpu_backend);
        m->backend     = nullptr;
        m->cpu_backend = nullptr;
        m->backend_ref = false;
    }
    fprintf(stderr, "[YuE2] Unloaded\n");
}

// The backend the NAR half and the VAE compute on: the second instance when
// the overlap lane made one, the shared one otherwise.
static inline ggml_backend_t yue2_nar_backend(const Yue2Model & m) {
    return m.backend_nar ? m.backend_nar : m.backend;
}

// Bind the already-uploaded ConvRot checkpoint to the inference weight view.
// The fused projection sites stay in Yue2AitkModel; the graph selects those
// explicitly. Only ordinary tensors are mapped to the legacy named slots.
static bool yue2_bind_convrot_lm(Yue2Model * m, std::vector<std::string> * errs) {
    const auto & a = *m->convrot;
    if (a.ar().layers.size() != m->lm_cfg.block_count || a.nar().layers.size() != m->lm_cfg.block_count) {
        errs->push_back("ConvRot checkpoint depth does not match GGUF configuration");
        return false;
    }
    auto ordinary = [&](const std::string & name) -> ggml_tensor * {
        ggml_tensor * t = a.ordinary(name.c_str());
        if (!t) errs->push_back("ConvRot tensor missing: " + name);
        return t;
    };
    m->lm = Yue2LmWeights{};
    m->lm.token_embd = a.embedding();
    m->lm.output_norm = a.ar().final_norm;
    m->lm.nar_output_norm = a.nar().final_norm;
    m->lm.vae2llm_w = ordinary("model.diffusion_model.vae2llm.weight");
    m->lm.vae2llm_b = ordinary("model.diffusion_model.vae2llm.bias");
    m->lm.llm2vae_b = ordinary("model.diffusion_model.llm2vae.bias");
    m->lm.time_embd_b[0] = ordinary("model.diffusion_model.time_embedder.mlp.0.bias");
    m->lm.time_embd_b[1] = ordinary("model.diffusion_model.time_embedder.mlp.2.bias");
    m->lm.latent_pos_embed = ordinary("model.diffusion_model.latent_pos_embed.pe");
    const int n = (int) m->lm_cfg.block_count;
    m->lm.blk.resize(n);
    m->lm.nar_blk.resize(n);
    for (int i = 0; i < n; ++i) {
        const std::string ar = "text_encoders.model.layers." + std::to_string(i) + ".";
        auto & b = m->lm.blk[(size_t) i];
        b.attn_norm = ordinary(ar + "input_layernorm.weight");
        b.ffn_norm = ordinary(ar + "post_attention_layernorm.weight");
        b.attn_q_norm = ordinary(ar + "self_attn.q_norm.weight");
        b.attn_k_norm = ordinary(ar + "self_attn.k_norm.weight");
        const std::string nar = "model.diffusion_model.model.layers." + std::to_string(i) + ".";
        auto & nb = m->lm.nar_blk[(size_t) i];
        nb.attn_norm = ordinary(nar + "input_layernorm.weight");
        nb.ffn_norm = ordinary(nar + "post_attention_layernorm.weight");
        nb.attn_q_norm = ordinary(nar + "self_attn.q_norm.weight");
        nb.attn_k_norm = ordinary(nar + "self_attn.k_norm.weight");
    }
    return errs->empty() && m->lm.token_embd && m->lm.output_norm;
}

static bool yue2_convrot_backend_supported(ggml_backend_t backend) {
    if (!backend) return false;
    ggml_init_params ip = { ggml_tensor_overhead() * 8 + 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return false;
    ggml_tensor * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, 2048, 2048);
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 1);
    ggml_tensor * scales = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2048);
    ggml_tensor * op = ggml_convrot8(ctx, weight, input, scales, nullptr, 256, true);
    const bool supported = op && ggml_backend_supports_op(backend, op);
    ggml_free(ctx);
    return supported;
}

// Merge every requested NAR LoRA into the LM's staged weights. Call site is
// the seam inside yue2_load_parts: after yue2_load_lm_tensors() has staged
// every PendingCopy with `src` pointing straight into the GGUF mmap
// (gf_load_tensor, gguf-weights.h:159-200) and BEFORE wctx_alloc() walks
// `pending` and uploads (weight-ctx.h:53-71). Patching pc->src in that window
// costs no extra VRAM and needs no second pass — and it has to happen while
// `gf` is still open, since those pointers live in its mmap.
//
// Returns false (and fills `errs`) on a refusal or a failed merge. That is
// deliberately FATAL to the whole load: a user who asked for an adapter and
// silently got the base model has no way to tell, and the whole point of the
// quantized-base guard in yue2-adapter.h is not to ship a wrong-but-quiet
// model. yue2_load_parts's own all-or-nothing contract then unloads.

// The companion (see companion_enabled): find nar_lora_joint_v9.safetensors in
// the search dirs, merge its decoder-block LoRA (renamed to our NAR sites,
// scale 1) and overwrite the four flow-head tensors with its full weights.
// Absent file = nothing to do (logged once). A present file that fails to
// apply is fatal, like any requested adapter.
static const char * YUE2_COMPANION_FILE = "nar_lora_joint_v9.safetensors";

static bool yue2_apply_companion(Yue2Model * m, const GGUFModel & gf, std::vector<std::string> * errs) {
    m->companion_applied = false;
    m->companion_path.clear();
    if (!m->companion_enabled) {
        return true;
    }
    // The companion was trained on the base model's decoder. A fine-tune that
    // retrained the NAR (the YuE2-RS merges) renders garbled vocals under it:
    // on RS-TW 2.0x0.9 it cut Whisper's lyric recall from ~0.98 to under 0.15
    // on half the seeds, with the same codes. So only the base variant gets it.
    const std::string variant = yue2_lm_variant(yue2_lm_type_of(m->lm_file.path));
    if (!variant.empty()) {
        fprintf(stderr, "[YuE2-Companion] skipped: %s is a fine-tune (variant %s), not the decoder it was trained on\n",
                m->lm_file.name.c_str(), variant.c_str());
        return true;
    }
    // An adapter trained on another tokenizer's codes (WannabeTokenizer) was
    // trained without the companion, so the decoder it renders with goes
    // without it too. Any one such adapter in the pick decides.
    for (const Yue2AdapterSpec & spec : m->lm_adapter_want) {
        if (!yue2_adapter_wants_companion(spec.path)) {
            fprintf(stderr, "[YuE2-Companion] skipped: %s was trained on codes that render without it\n",
                    spec.path.c_str());
            return true;
        }
    }
    std::string path;
    for (const auto & dir : m->search_dirs) {
        const std::string cand = dir + YUE2_SEP + YUE2_COMPANION_FILE;
        HS_STAT_T sb;
        if (hs_stat(cand, &sb) == 0) {
            path = cand;
            break;
        }
    }
    if (path.empty()) {
        static bool warned = false;
        if (!warned) {
            fprintf(stderr, "[YuE2-Companion] %s not installed: the decoder runs WITHOUT the tokenizer's companion "
                            "adapter (install it from the Model Manager)\n", YUE2_COMPANION_FILE);
            warned = true;
        }
        return true;
    }
    STFile st = {};
    if (!st_open(&st, path.c_str())) {
        errs->push_back("companion " + path + ": cannot open");
        return false;
    }
    // layers.N.nar_self_attn.{q,k,v,o}_proj / nar_mlp.{gate,up,down}_proj
    //   .lora_{A,B} -> yue2.blk.N.nar_attn_{q,k,v,output} / nar_ffn_*.lora_{A,B}.weight
    int64_t rank = 0;
    for (auto & e : st.entries) {
        if (e.name.compare(0, 7, "layers.") != 0) continue;
        const size_t d1 = e.name.find('.', 7);
        if (d1 == std::string::npos) continue;
        const std::string layer = e.name.substr(7, d1 - 7);
        std::string rest = e.name.substr(d1 + 1);  // e.g. nar_self_attn.q_proj.lora_A
        const size_t dl = rest.rfind('.');
        if (dl == std::string::npos) continue;
        const std::string which = rest.substr(dl + 1);  // lora_A / lora_B
        const std::string site  = rest.substr(0, dl);
        static const std::pair<const char *, const char *> map[] = {
            { "nar_self_attn.q_proj", "nar_attn_q" }, { "nar_self_attn.k_proj", "nar_attn_k" },
            { "nar_self_attn.v_proj", "nar_attn_v" }, { "nar_self_attn.o_proj", "nar_attn_output" },
            { "nar_mlp.gate_proj", "nar_ffn_gate" },  { "nar_mlp.up_proj", "nar_ffn_up" },
            { "nar_mlp.down_proj", "nar_ffn_down" },
        };
        for (const auto & kv : map) {
            if (site == kv.first && (which == "lora_A" || which == "lora_B")) {
                if (which == "lora_A" && rank == 0) rank = e.shape[0];
                e.name = "yue2.blk." + layer + "." + kv.second + "." + which + ".weight";
                break;
            }
        }
    }
    Yue2AdapterMeta md;
    md.format = "yue2-nar-lora-v1";
    md.alpha  = (float) rank;  // the file's rule: W += B @ A at scale 1
    md.rank   = rank;
    std::string err, fam;
    const int n = yue2_adapter_merge_st(&m->wctx_nar, gf, st, "", Yue2LmAdapterScales{}, m->backend, &err, &fam, &md);
    if (n <= 0) {
        // Not fatal: nobody asked for the companion by name, so a merge the LM
        // cannot take (an IQ2/IQ1 quant needs an importance matrix to
        // re-quantize) renders with the plain decoder, loudly. The preflight
        // refuses before touching any staged weight, so nothing is half-merged.
        st_close(&st);
        fprintf(stderr, "[YuE2-Companion] WARNING: not applied (%s); this LM renders WITHOUT the companion "
                        "decoder adapter — use the bf16, Q8_0 or a K-quant LM\n",
                err.empty() ? "matched no decoder tensors" : err.c_str());
        return true;
    }
    // Flow heads: full replacement of the staged tensor data.
    int heads = 0;
    for (const char * name : { "vae2llm.weight", "vae2llm.bias", "llm2vae.weight", "llm2vae.bias" }) {
        const STEntry * src = nullptr;
        for (const auto & e : st.entries) {
            if (e.name == name) { src = &e; break; }
        }
        WeightCtx::PendingCopy * pc = nullptr;
        for (auto & p : m->wctx_nar.pending) {
            if (p.tensor && std::string(ggml_get_name(p.tensor)) == name) { pc = &p; break; }
        }
        if (!src || !pc || src->dtype != "F32") {
            st_close(&st);
            errs->push_back(std::string("companion ") + path + ": flow head " + name + (src ? (pc ? " is not F32" : " not staged") : " missing"));
            return false;
        }
        const int64_t count = ggml_nelements(pc->tensor);
        if ((int64_t) ((src->data_end - src->data_start) / 4) != count) {
            st_close(&st);
            errs->push_back(std::string("companion ") + path + ": flow head " + name + " has the wrong size");
            return false;
        }
        const float * f = (const float *) st_data(st, *src);
        const ggml_type t = pc->tensor->type;
        const size_t nbytes = (size_t) count * ggml_type_size(t);
        m->wctx_nar.staging.emplace_back(new float[(nbytes + 3) / 4]);
        void * dst = m->wctx_nar.staging.back().get();
        if (t == GGML_TYPE_F32) {
            memcpy(dst, f, nbytes);
        } else if (t == GGML_TYPE_BF16) {
            for (int64_t i = 0; i < count; i++) ((ggml_bf16_t *) dst)[i] = ggml_fp32_to_bf16(f[i]);
        } else if (t == GGML_TYPE_F16) {
            for (int64_t i = 0; i < count; i++) ((ggml_fp16_t *) dst)[i] = ggml_fp32_to_fp16(f[i]);
        } else {
            st_close(&st);
            errs->push_back(std::string("companion ") + path + ": flow head " + name + " is stored as " + ggml_type_name(t));
            return false;
        }
        pc->src    = dst;
        pc->nbytes = nbytes;
        heads++;
    }
    st_close(&st);
    m->companion_applied = true;
    m->companion_path    = path;
    fprintf(stderr, "[YuE2-Companion] %s: %d decoder tensor(s) merged + %d flow head(s) replaced\n", path.c_str(), n, heads);
    return true;
}

// Basin re-base (yue2-adapter.h, yue2_rebase_nudge) for every adapter in this
// load trained on another variant, before the companion or any adapter merges.
// The home file is the loaded quant in the adapter's variant when installed,
// else that variant's best-first file. A variant that is not installed is not
// an error: the adapter merges onto the loaded LM as it did before re-base
// existed, and the log and /yue2/props say so. A tensor two adapters target is
// nudged once, by the first.
static bool yue2_apply_rebase(Yue2Model * m, const GGUFModel & gf, std::vector<std::string> * errs, bool ar, bool nar,
                              std::map<std::string, std::pair<std::string, std::string>> * homes) {
    const std::string     loaded   = yue2_lm_type_of(m->lm_file.path);
    const std::string     variant  = yue2_lm_variant(loaded);
    const std::string     quant    = variant.empty() ? loaded : loaded.substr(variant.size() + 1);
    const int             n_blocks = (int) gf_get_u32(gf, "yue2.block_count");
    std::set<std::string> nudged;
    for (const Yue2AdapterSpec & spec : m->lm_adapter_want) {
        const std::string probe = yue2_adapter_probe_family(spec.path);
        WeightCtx * wctx = probe == "ar" && ar ? &m->wctx_lm : probe == "nar" && nar ? &m->wctx_nar : nullptr;
        std::string              home_type;
        std::vector<std::string> names;
        if (!wctx || spec.scales.rebase <= 0.0f ||
            !yue2_adapter_rebase_targets(spec.path, spec.scales, n_blocks, &home_type, &names)) {
            continue;
        }
        const std::string want = yue2_lm_variant(home_type);
        if (want == variant) {
            continue;
        }
        const std::string label = want.empty() ? "base" : want;
        std::string       file, path;
        for (const Yue2Variant & v : m->lm_variants) {
            // The home is read as a GGUF: a ConvRot checkpoint of the variant is not one.
            if (yue2_lm_variant(v.type) != want || yue2_is_convrot_type(v.type)) continue;
            if (v.type == (want.empty() ? quant : want + "-" + quant)) { file = v.name; path = v.path; break; }
            if (file.empty()) { file = v.name; path = v.path; }  // lm_variants is best-first
        }
        (*homes)[spec.path] = { label, file };
        if (path.empty()) {
            fprintf(stderr, "[YuE2-Adapter] %s was trained on the %s model, which is not installed: merging it onto %s "
                            "without re-base\n", spec.path.c_str(), label.c_str(), m->lm_file.name.c_str());
            continue;
        }
        GGUFModel   hg = {};
        std::string err;
        if (!gf_load(&hg, path.c_str())) {
            errs->push_back("adapter " + spec.path + ": cannot open the re-base home " + file);
            return false;
        }
        if (!yue2_gguf_adopt_native(&hg, &err)) {
            gf_close(&hg);
            errs->push_back("adapter " + spec.path + ": re-base home " + file + ": " + err);
            return false;
        }
        // A home of another depth (the 3B for a 4.6B LM) has no counterpart for
        // the extra layers, and its layer N is not this model's layer N.
        if ((int) gf_get_u32(hg, "yue2.block_count") != n_blocks) {
            fprintf(stderr, "[YuE2-Adapter] %s was trained on the %s model, which has %u layers against %d here: merging "
                            "it onto %s without re-base\n", spec.path.c_str(), label.c_str(),
                    gf_get_u32(hg, "yue2.block_count"), n_blocks, m->lm_file.name.c_str());
            gf_close(&hg);
            (*homes)[spec.path] = { label, "" };
            continue;
        }
        std::vector<std::string> todo;
        for (const auto & n : names) {
            if (nudged.insert(n).second) todo.push_back(n);
        }
        Timer     t;
        const int n = yue2_rebase_nudge(wctx, gf, hg, file, todo, spec.scales.rebase, m->backend, &err);
        gf_close(&hg);
        if (n < 0) {
            errs->push_back("adapter " + spec.path + ": basin re-base onto " + file + ": " + err);
            return false;
        }
        fprintf(stderr, "[YuE2-Adapter] %s: trained on %s, %d tensor(s) re-based toward %s at beta %.2f in %.1f ms\n",
                spec.path.c_str(), label.c_str(), n, file.c_str(), (double) spec.scales.rebase, t.ms());
    }
    return true;
}

static bool yue2_apply_adapters(Yue2Model * m, const GGUFModel & gf, std::vector<std::string> * errs,
                                bool ar = true, bool nar = true) {
    yue2_forget_merged(m, ar, nar);
    std::map<std::string, std::pair<std::string, std::string>> homes;  // path -> (variant, file)
    if (!yue2_apply_rebase(m, gf, errs, ar, nar, &homes)) {
        return false;
    }
    // Under every NAR load, before any user adapter: the companion is part of
    // the decoder, and user NAR adapters are trained on top of it.
    if (nar && !yue2_apply_companion(m, gf, errs)) {
        return false;
    }
    if (m->lm_adapter_want.empty()) {
        return true;
    }

    for (const Yue2AdapterSpec & spec : m->lm_adapter_want) {
        std::string err;
        std::string fam;
        // A half-load merges only the adapters of that half: the merge patches
        // staged PendingCopies by name and treats a target it cannot find as
        // fatal, so an AR-only load must never see a NAR file (doc 30 #5).
        const std::string probe = yue2_adapter_probe_family(spec.path);
        WeightCtx * wctx = nullptr;
        if (probe == "ar" && ar) wctx = &m->wctx_lm;
        else if (probe == "nar" && nar) wctx = &m->wctx_nar;
        else if (probe.empty() && ar && nar) wctx = &m->wctx_lm;  // unlabelled: legacy whole-LM path decides
        else if (probe.empty()) {
            errs->push_back("adapter " + spec.path + " carries no family (__metadata__.format) and this load "
                            "brings up one half of the LM only — export it with a format, or keep models loaded");
            return false;
        } else {
            continue;  // the other half's adapter; merged when that half loads
        }
        const int n = yue2_adapter_merge(wctx, gf, spec.path.c_str(), spec.scales, m->backend, &err, &fam);
        if (n < 0) {
            errs->push_back("adapter " + spec.path + ": " + (err.empty() ? "merge failed" : err));
            return false;
        }
        if (n == 0) {
            // Zero matched tensors is not a partial merge, it is a no-op — and
            // an adapter that changes nothing is far more likely to be the
            // wrong file than a deliberate choice. Refuse rather than load a
            // model the caller will believe is adapted.
            errs->push_back("adapter " + spec.path +
                            " matched no YuE2 tensors — wrong file, or exported with keys this loader does "
                            "not recognise (expected yue2.blk.N.nar_*.lora_A.weight for a NAR adapter, or "
                            "yue2.blk.N.attn_q/ffn_*.lora_A.weight for an AR one)");
            return false;
        }
        const auto home = homes.find(spec.path);
        m->lm_adapter_merged.push_back({ spec.path, fam, n, home == homes.end() ? "" : home->second.first,
                                         home == homes.end() ? "" : home->second.second });
    }
    // Recompute the aggregate from the merged list (both halves' entries): a
    // stack covering both halves is legal and disjoint — the AR and NAR blocks
    // share no weights (this file's own Mixture-of-Transformers note).
    yue2_forget_merged(m, false, false);
    m->lm_adapter_desc = yue2_adapter_key(m->lm_adapter_want);
    fprintf(stderr, "[YuE2-Adapter] %d tensor(s) patched across %zu adapter(s) [%s]\n", m->lm_adapter_tensors,
            m->lm_adapter_merged.size(),
            m->lm_adapter_family.empty() ? "?" : m->lm_adapter_family.c_str());
    return true;
}

// Load a chosen subset of the two parts into backend buffers. Parts already
// resident are left alone (idempotent). On any failure NOTHING stays
// resident — mirrors mm3_load_parts's all-or-nothing contract.
//
// `variant` selects which VAE file to load when want_vae is set; loading a
// different variant while one is already resident frees the old one first
// (only one VAE variant is ever resident at a time, per the file header note).
static bool yue2_load_parts(Yue2Model * m, bool want_ar, bool want_nar, bool want_vae, Yue2VaeVariant variant,
                            bool want_encoder, std::string * err_out);

// Legacy shape: want_lm brings up BOTH halves (the trainers, the probe and
// every warm path want the whole LM).
static bool yue2_load_parts(Yue2Model * m, bool want_lm, bool want_vae, Yue2VaeVariant variant, bool want_encoder,
                            std::string * err_out) {
    return yue2_load_parts(m, want_lm, want_lm, want_vae, variant, want_encoder, err_out);
}

static bool yue2_load_parts(Yue2Model * m, bool want_ar, bool want_nar, bool want_vae, Yue2VaeVariant variant,
                            bool want_encoder, std::string * err_out) {
    if (want_vae && m->vae_resident && m->vae_loaded_variant != variant) {
        m->vae_decode_cache.reset();
        wctx_free(&m->wctx_vae);
        m->vae             = Yue2VaeWeights{};
        m->tmap_vae.clear();
        m->vram_vae        = 0;
        m->vae_resident    = false;
    }

    const bool need_ar  = want_ar && !m->lm_resident;
    const bool need_nar = want_nar && !m->nar_resident;
    const bool need_lm  = need_ar || need_nar;
    const bool need_vae = want_vae && !m->vae_resident;
    if (!need_lm && !need_vae) {
        return true;
    }

    if (need_lm && !yue2_available(*m)) {
        if (err_out) {
            *err_out = m->meta_errors.empty() ? "YuE2 LM checkpoint or GGUF metadata unavailable"
                                              : m->meta_errors[0];
        }
        return false;
    }
    if (need_vae && (!m->vae_file[variant].found || !m->vae_file[variant].probe_ok)) {
        if (err_out) {
            *err_out = std::string("YuE2 VAE (") + YUE2_VAE_VARIANT_NAME[variant] + ") GGUF not found or metadata probe failed";
        }
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();

    if (!m->backend_ref) {
        BackendPair bp = backend_init("YuE2");
        m->backend     = bp.backend;
        m->cpu_backend = bp.cpu_backend;
        m->backend_ref = true;
    }

    std::vector<std::string> errs;
    bool                     ok = true;

    if (need_lm) {
        if (yue2_is_convrot_type(m->lm_type_want)) {
            if (!yue2_convrot_backend_supported(m->backend)) {
                ok = false;
                errs.push_back("YuE2 ConvRot inference requires compiled CUDA INT8 ConvRot with BF16 support (Ampere or newer)");
            } else {
                m->convrot = std::make_unique<Yue2AitkModel>();
                std::string why;
                ok = m->convrot->load(m->convrot_path.c_str(), m->backend,
                                      yue2_aitk_load_embedding_bf16, &why);
                if (!ok) errs.push_back(why);
                // The GGUF supplies tokenizer and architecture defaults; the
                // ConvRot checkpoint supplies its own validated tower depth.
                if (ok) m->lm_cfg.block_count = (uint32_t)m->convrot->ar().layers.size();
                if (ok) ok = yue2_bind_convrot_lm(m, &errs);
                if (ok && m->companion_enabled) {
                    // ConvRot generation has its own graph; the companion is
                    // wired into the GGUF merge and the trainer, not here yet.
                    static bool warned = false;
                    if (!warned) {
                        fprintf(stderr, "[YuE2-Companion] WARNING: ConvRot generation does not apply the companion "
                                        "decoder adapter yet; use a GGUF LM (bf16/Q8_0/K-quant) to render with it\n");
                        warned = true;
                    }
                }
                if (ok) {
                    bool has_ar = false, has_nar = false;
                    for (const auto & spec : m->lm_adapter_want) {
                        auto adapter = std::make_unique<Yue2ConvRotAdapter>();
                        if (!adapter->load(spec, m->backend, (int)m->convrot->ar().layers.size(), &why)) {
                            ok = false;
                            errs.push_back(why);
                            break;
                        }
                        const bool nar = adapter->nar();
                        has_nar |= nar;
                        has_ar |= !nar;
                        const int adapter_sites = (int)m->convrot->ar().layers.size() * 7;
                        m->lm_adapter_merged.push_back({spec.path, nar ? "nar" : "ar", adapter_sites});
                        m->lm_adapter_tensors += adapter_sites;
                        m->vram_lm += adapter->bytes();
                        m->convrot_adapters.push_back(std::move(adapter));
                    }
                    if (ok) {
                        m->lm_adapter_desc = yue2_adapter_key(m->lm_adapter_want);
                        m->lm_adapter_family = has_ar && has_nar ? "ar+nar" :
                                               has_ar ? "ar" : has_nar ? "nar" : "";
                    }
                }
            }
        } else {
            GGUFModel gf = {};
            ok           = gf_load(&gf, m->lm_file.path.c_str());
            std::string native_err;
            if (!ok) {
                errs.push_back("cannot open " + m->lm_file.path);
            } else if (!yue2_gguf_adopt_native(&gf, &native_err)) {
                ok = false;
                errs.push_back(native_err);
                gf_close(&gf);
            } else {
                ok = yue2_load_lm_tensors(m, gf, &errs, need_ar, need_nar);
                if (ok) {
                    // Merge GGUF adapters while staged pointers still refer to gf's mmap.
                    // VAE-only loads do not touch the resident LM or its adapters.
                    ok = yue2_apply_adapters(m, gf, &errs, need_ar, need_nar);
                }
                if (ok && need_ar) {
                    ok = wctx_alloc(&m->wctx_lm, m->backend);
                    if (!ok) {
                        errs.push_back("backend buffer allocation failed for the AR half (out of VRAM?)");
                    }
                }
                if (ok && need_nar) {
                    ok = wctx_alloc(&m->wctx_nar, m->backend);
                    if (!ok) {
                        errs.push_back("backend buffer allocation failed for the NAR half (out of VRAM?)");
                    }
                }
                gf_close(&gf);
            }
        }
    }

    if (ok && need_vae) {
        // Re-parse this variant's own config into m->vae_cfg (probe used a
        // scratch struct so switching variants at discovery time never
        // clobbered a different variant's already-loaded config).
        GGUFModel gf = {};
        ok           = gf_load(&gf, m->vae_file[variant].path.c_str());
        if (!ok) {
            errs.push_back("cannot open " + m->vae_file[variant].path);
        } else {
            yue2_parse_vae_config(gf, &m->vae_cfg);
            yue2_validate_vae_config(m->vae_cfg, &errs);
            if (errs.empty()) {
                ok = yue2_load_vae_tensors(m, gf, want_encoder, &errs);
            } else {
                ok = false;
            }
            if (ok) {
                ok = wctx_alloc(&m->wctx_vae, m->backend);
                if (!ok) {
                    errs.push_back("backend buffer allocation failed for the VAE (out of VRAM?)");
                }
            }
            gf_close(&gf);
        }
    }

    if (!ok) {
        std::string msg = errs.empty() ? "YuE2 load failed" : errs[0];
        for (size_t i = 1; i < errs.size() && i < 6; i++) {
            msg += "; " + errs[i];
        }
        fprintf(stderr, "[YuE2] LOAD FAILED: %s\n", msg.c_str());
        if (err_out) {
            *err_out = msg;
        }
        yue2_unload(m);
        return false;
    }

    if (m->convrot) {
        if (need_lm) {
            m->vram_lm     += ggml_backend_buffer_get_size(m->convrot->buffer());
            m->lm_resident  = true;
            m->nar_resident = true;
        }
    } else {
        if (need_ar) {
            m->vram_lm     = m->wctx_lm.buffer ? ggml_backend_buffer_get_size(m->wctx_lm.buffer) : 0;
            m->lm_resident = true;
        }
        if (need_nar) {
            m->vram_nar     = m->wctx_nar.buffer ? ggml_backend_buffer_get_size(m->wctx_nar.buffer) : 0;
            m->nar_resident = true;
        }
    }
    if (need_vae) {
        m->vram_vae         = m->wctx_vae.buffer ? ggml_backend_buffer_get_size(m->wctx_vae.buffer) : 0;
        m->vae_resident      = true;
        m->vae_loaded_variant = variant;
    }
    m->load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    fprintf(stderr, "[YuE2] Loaded%s%s%s: AR %.2f + NAR %.2f + VAE(%s) %.2f = %.2f GB in %.0f ms\n",
            need_ar ? " ar" : "", need_nar ? " nar" : "", need_vae ? " vae" : "",
            (double) m->vram_lm / (1024.0 * 1024.0 * 1024.0), (double) m->vram_nar / (1024.0 * 1024.0 * 1024.0),
            m->vae_resident ? YUE2_VAE_VARIANT_NAME[m->vae_loaded_variant] : "none", (double) m->vram_vae / (1024.0 * 1024.0 * 1024.0),
            (double) yue2_vram_bytes(*m) / (1024.0 * 1024.0 * 1024.0), m->load_ms);
    return true;
}
