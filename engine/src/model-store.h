#pragma once
// model-store.h: centralised ownership of GGML modules
//
// VRAM policy doctrine. READ THIS BEFORE CHANGING ANYTHING IN THIS FILE.
//
//   --keep-loaded (EVICT_NEVER)
//       Everything stays in VRAM. No reload, ever. The user is telling us
//       they have the budget for the full working set. Do not second-guess
//       them by adding smart eviction rules.
//
//   default (EVICT_STRICT)
//       Maximum VRAM optimisation. At most one GPU module resident at a
//       time. VAE tiles never coexist with DiT weights or LM weights by
//       construction, because only one module is ever loaded. No special
//       case needed.
//
//   invariant held under BOTH policies
//       Exactly ONE LM instance for the whole process. ace_lm (generate)
//       and ace_understand must share the same LM: duplicating it would
//       waste gigabytes for no gain. This is enforced by making the
//       ModelKey identical across both pipelines (same path, same
//       max_seq, same n_kv_sets).
//
// A ModelStore holds the GGML module instances that the pipelines need
// (Qwen3 LM, DiT, VAE encoder, VAE decoder, FSQ tokenizer, etc). Pipelines
// ask the store for a module by key and return it when done. The store
// decides what stays in VRAM and what gets evicted, following the policy
// above set at creation time.
//
// Keys
//   A module is uniquely identified by (kind, path, extras). Two requires
//   with the same key return the same instance. Two requires with different
//   extras (for instance two DiTs with different adapters) are two distinct
//   modules. The LM key deliberately fixes n_kv_sets at 2 * max_batch for
//   both ace_lm and ace_understand so they share one instance.
//
// Refcounting
//   Each module has a refcount. require increments it, release decrements.
//   In EVICT_STRICT, a module with refcount > 0 cannot be evicted: a
//   conflicting require is a programming error (asserts). This catches
//   accidental overlap between modules that must not coexist.
//
// Thread safety
//   All public entry points take a single mutex. Load / unload / hit
//   decisions are serialised. Compute itself runs outside the lock.

#include "bpe.h"
#include "cond-enc.h"
#include "dit.h"
#include "fsq-detok.h"
#include "fsq-tok.h"
#include "hot-step-params.h"  // AdapterGroupScales
#include "metadata-fsm.h"
#include "qwen3-enc.h"
#include "qwen3-lm.h"
#include "sa3-refine.h"
#include "vae-enc.h"
#include "vae.h"

#include <cstddef>
#include <string>

struct ModelStore;
struct FlashTokenizer;

// CPU-resident Flash vocabulary, owned by the store until store_free.
FlashTokenizer * store_flash_tokenizer(ModelStore * s, const char * lm_path);

// MiniMax-Music3 latent refiner modules (engine/src/minimax/mm3-refiner*.h). Opaque
// here: only model-store.cpp and the refiner include their definitions, so this
// header stays light for every other translation unit.
struct MM3Enc;
struct Mm3Mert;
struct Mm3RefinerDit;
struct Mm3RefVoc;
struct Mm3Clap;

enum ModelKind {
    MODEL_LM,         // Qwen3LM        from acestep-5Hz-lm-*.gguf
    MODEL_TEXT_ENC,   // Qwen3GGML      from Qwen3-Embedding-*.gguf
    MODEL_COND_ENC,   // CondGGML       from acestep-v15-*.gguf (cond_enc.*)
    MODEL_DIT,        // DiTGGML        from acestep-v15-*.gguf
    MODEL_VAE_ENC,    // VAEEncoder     from vae.gguf (encoder.*)
    MODEL_VAE_DEC,    // VAEGGML        from vae.gguf (decoder.*)
    MODEL_FSQ_TOK,    // TokGGML        from acestep-v15-*.gguf (tokenizer.*)
    MODEL_FSQ_DETOK,  // DetokGGML      from acestep-v15-*.gguf (detokenizer.*)
    MODEL_SA3_GGML,    // Sa3GgmlRefine: generation DiT + 3 sa3-*.gguf beside it (GGML backend)
    MODEL_MM3_ENC,           // MM3Enc        from mm3-enc-*.gguf (DAV encoder, audio -> latents)
    MODEL_MM3_REFINER_MERT,  // Mm3Mert       from mm3-refiner-mert-*.gguf (+ layer statistics from the refiner GGUF)
    MODEL_MM3_REFINER_DIT,   // Mm3RefinerDit from mm3-refiner-refiner-*.gguf
    MODEL_MM3_REFINER_VOC,   // Mm3RefVoc     from mm3-voc-*.gguf (DAV decoder, latents -> audio)
    MODEL_MM3_REFINER_CLAP,  // Mm3Clap       from mm3-refiner-clap-*.gguf (CLAP audio tower, window style vector)
};

struct ModelKey {
    ModelKind   kind;
    std::string path;  // GGUF path the module is loaded from
    // LM-only extras (ignored for other kinds):
    int         max_seq;    // KV cache length
    int         n_kv_sets;  // number of KV sets (1 or 2*max_batch with CFG)
    // DiT-only extras (ignored for other kinds):
    std::string adapter_path;   // "" when no adapter
    float       adapter_scale;  // 1.0f default, significant when adapter_path is set
    AdapterGroupScales adapter_group_scales;  // per-group scale multipliers baked into merged weights
    // Basin re-base: nudge adapted weights toward the base the adapter was trained
    // on (S) before merging, by beta*(S - T). Lets a heavy adapter trained on one
    // DiT base work on a sibling base. "" / 0.0f = off. Baked into merged weights.
    std::string rebase_source;  // path to S (safetensors model dir or model.safetensors)
    float       rebase_beta;    // 0.0f default = no nudge
    // Multi-adapter stack signature (see hotstep_adapter_stack_sig). "" when no
    // stack (single-adapter legacy keying via adapter_path/adapter_scale). When
    // set, it encodes every stacked adapter path + scale so distinct stacks cache
    // as distinct merged/runtime DiTs.
    std::string adapter_stack;
};

enum EvictPolicy {
    EVICT_STRICT,  // default: at most one GPU module resident at a time
    EVICT_NEVER,   // --keep-loaded: never evict, accumulate
};

// DiT metadata cached on the CPU: needed by text encoding and T resolution
// before the DiT itself is loaded on the GPU.
struct DiTMeta {
    DiTGGMLConfig      cfg;
    std::vector<float> silence_full;   // [15000, 64] f32, from silence_latent tensor
    std::vector<float> null_cond_cpu;  // [hidden_size] f32, empty when the model has none
    bool               is_turbo;
    bool               is_merge;  // base/turbo blend — skip turbo restrictions
};

ModelStore * store_create(EvictPolicy policy);
void         store_free(ModelStore * s);
void         store_set_policy(ModelStore * s, EvictPolicy policy);
EvictPolicy  store_get_policy(ModelStore * s);

// Typed GPU module accessors. Each returns a pointer owned by the store;
// never free it yourself. Returns NULL on load failure.
//
// After require, the module stays resident with a refcount > 0 until the
// matching release. In EVICT_STRICT, require evicts every other GPU module
// whose refcount is zero; if any conflicting module has refcount > 0 the
// store aborts (a programming error in the caller).
Qwen3LM *    store_require_lm(ModelStore * s, const ModelKey & k);
Qwen3GGML *  store_require_text_enc(ModelStore * s, const ModelKey & k);
CondGGML *   store_require_cond_enc(ModelStore * s, const ModelKey & k);
DiTGGML *    store_require_dit(ModelStore * s, const ModelKey & k);
VAEEncoder * store_require_vae_enc(ModelStore * s, const ModelKey & k);
VAEGGML *    store_require_vae_dec(ModelStore * s, const ModelKey & k);
Sa3GgmlRefine * store_require_sa3_ggml(ModelStore * s, const ModelKey & k);  // k.path = DiT GGUF path; the other 3 sa3-*.gguf sit in its directory
// MM3 latent refiner modules. They share no VRAM with each other under EVICT_STRICT, so the
// refiner requires, uses and releases them one phase at a time. Null on failure; the reason
// is store_mm3_last_error() on the same thread.
//   MM3Enc:        k.path = mm3-enc GGUF
//   Mm3Mert:       k.path = MERT GGUF, k.adapter_path = refiner GGUF (normalization.layer_{mean,std})
//   Mm3RefinerDit: k.path = refiner GGUF
//   Mm3RefVoc:     k.path = mm3-voc GGUF (or a legacy bundle holding voc.*)
//   Mm3Clap:       k.path = mm3-refiner-clap GGUF
MM3Enc *        store_require_mm3_enc(ModelStore * s, const ModelKey & k);
Mm3Mert *       store_require_mm3_refiner_mert(ModelStore * s, const ModelKey & k);
Mm3RefinerDit * store_require_mm3_refiner_dit(ModelStore * s, const ModelKey & k);
Mm3RefVoc *     store_require_mm3_refiner_voc(ModelStore * s, const ModelKey & k);
Mm3Clap *       store_require_mm3_refiner_clap(ModelStore * s, const ModelKey & k);
std::string     store_mm3_last_error();

TokGGML *    store_require_fsq_tok(ModelStore * s, const ModelKey & k);
DetokGGML *  store_require_fsq_detok(ModelStore * s, const ModelKey & k);

// Release decrements the refcount for the module behind this handle.
// Pass exactly the pointer returned by require. After release, the pointer
// must not be used: in EVICT_STRICT it may be unloaded immediately.
void store_release(ModelStore * s, void * handle);

// Force-evict the LM GPU module if it is resident and unreferenced, regardless
// of policy. Used by Song Builder: after its text2music first section every
// later (repaint) section skips the LM, so under EVICT_NEVER (keep-loaded) it
// would otherwise sit in VRAM for the whole session. No-op if the LM is not
// loaded or is currently in use. Does NOT affect any other module.
void store_evict_lm(ModelStore * s);

// Enumerate currently-resident GPU modules (for the manual-unload UI). cb is
// invoked once per loaded module with its label, resident weight bytes, and
// refcount (>0 means in use right now).
typedef void (*StoreLoadedCb)(const char * label, size_t bytes, int refcount, void * ud);
void store_list_loaded(ModelStore * s, StoreLoadedCb cb, void * ud);

// Force-evict a resident GPU module by label ("LM", "DiT", "VAE-Dec", ...) if it
// is unreferenced, regardless of policy. Returns true if something was freed.
// In-use modules (refcount > 0) are skipped. Frees nothing else. Under keep-
// loaded the module simply reloads on next use.
bool store_evict_label(ModelStore * s, const char * label);

// Force-evict EVERY unreferenced GPU module, regardless of policy. Returns the
// number of modules freed; *still_resident (may be NULL) reports how many
// remain because they are in use (refcount > 0). The full-eviction pass that
// makes restoring EVICT_STRICT after a keep-loaded episode safe: only when
// *still_resident is 0 is nothing mid-flight.
int store_evict_all(ModelStore * s, int * still_resident);

// CPU-resident accessors. Loaded on first call, kept forever, never evicted.
// All small (a few MB total). Return NULL on load failure.
BPETokenizer *  store_bpe(ModelStore * s, const char * lm_path);
const float *   store_silence(ModelStore * s, const char * dit_path);
MetadataFSM *   store_fsm(ModelStore * s, const char * lm_path, int vocab_size);
const DiTMeta * store_dit_meta(ModelStore * s, const char * dit_path);

// null_condition_emb as f32 from a safetensors DiT folder (BF16 or F32).
// Needs no other sidecar. False and `out` empty when the tensor is absent.
bool st_read_null_cond(const char * st_dir, std::vector<float> & out);

// Observability: sum of currently resident GPU module weight buffers, and
// the count of loaded GPU modules. Used by test-model-store to assert
// eviction policy invariants.
size_t store_vram_bytes(const ModelStore * s);
int    store_gpu_module_count(const ModelStore * s);

// RAII helper. Builds on top of store_release, nothing else.
struct ModelHandle {
    ModelStore * store;
    void *       ptr;

    ModelHandle(ModelStore * s, void * p) : store(s), ptr(p) {}

    ~ModelHandle() {
        if (store && ptr) {
            store_release(store, ptr);
        }
    }

    // non-copyable, movable
    ModelHandle(const ModelHandle &)             = delete;
    ModelHandle & operator=(const ModelHandle &) = delete;

    ModelHandle(ModelHandle && o) noexcept : store(o.store), ptr(o.ptr) {
        o.store = nullptr;
        o.ptr   = nullptr;
    }
};
