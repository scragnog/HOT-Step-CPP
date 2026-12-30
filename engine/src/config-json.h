#pragma once
// config-json.h: read HuggingFace config.json sidecar for model configuration
//
// Replaces GGUF KV metadata when loading from safetensors.
// Uses yyjson (already linked in the project).

#include "yyjson.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// ─── DiT config from config.json ─────────────────────────────────────

// DiT config struct (also used by dit.h)
struct DiTGGMLConfig {
    int   hidden_size       = 0;
    int   intermediate_size = 0;
    int   n_heads           = 0;
    int   n_kv_heads        = 0;
    int   head_dim          = 0;
    int   n_layers          = 0;
    int   in_channels       = 0;
    int   out_channels      = 0;
    int   patch_size        = 0;
    int   sliding_window    = 0;
    float rope_theta        = 0.0f;
    float rms_norm_eps      = 0.0f;
};

// Read DiT config values from config.json.
// Maps HuggingFace config keys to DiTGGMLConfig fields.
// Template to defer type checking until instantiation (avoids incomplete type errors).
// Returns true on success.
template<typename T>
static bool config_json_load_dit(T * cfg, const char * json_path) {
    yyjson_doc * doc = yyjson_read_file(json_path, 0, NULL, NULL);
    if (!doc) {
        fprintf(stderr, "[Config] Cannot read %s\n", json_path);
        return false;
    }
    yyjson_val * root = yyjson_doc_get_root(doc);
    if (!root || !yyjson_is_obj(root)) {
        yyjson_doc_free(doc);
        return false;
    }

    yyjson_val * v;

    // Direct mappings from HuggingFace AceStep config.json
    if ((v = yyjson_obj_get(root, "num_hidden_layers")) && yyjson_is_int(v))
        cfg->n_layers = (int) yyjson_get_int(v);
    // Also accept num_audio_decoder_hidden_layers (same field in some configs)
    if (!cfg->n_layers) {
        if ((v = yyjson_obj_get(root, "num_audio_decoder_hidden_layers")) && yyjson_is_int(v))
            cfg->n_layers = (int) yyjson_get_int(v);
    }
    if ((v = yyjson_obj_get(root, "hidden_size")) && yyjson_is_int(v))
        cfg->hidden_size = (int) yyjson_get_int(v);
    if ((v = yyjson_obj_get(root, "intermediate_size")) && yyjson_is_int(v))
        cfg->intermediate_size = (int) yyjson_get_int(v);
    if ((v = yyjson_obj_get(root, "num_attention_heads")) && yyjson_is_int(v))
        cfg->n_heads = (int) yyjson_get_int(v);
    if ((v = yyjson_obj_get(root, "num_key_value_heads")) && yyjson_is_int(v))
        cfg->n_kv_heads = (int) yyjson_get_int(v);
    if ((v = yyjson_obj_get(root, "head_dim")) && yyjson_is_int(v))
        cfg->head_dim = (int) yyjson_get_int(v);
    if ((v = yyjson_obj_get(root, "in_channels")) && yyjson_is_int(v))
        cfg->in_channels = (int) yyjson_get_int(v);
    if ((v = yyjson_obj_get(root, "audio_acoustic_hidden_dim")) && yyjson_is_int(v))
        cfg->out_channels = (int) yyjson_get_int(v);
    if ((v = yyjson_obj_get(root, "patch_size")) && yyjson_is_int(v))
        cfg->patch_size = (int) yyjson_get_int(v);
    if ((v = yyjson_obj_get(root, "sliding_window")) && yyjson_is_int(v))
        cfg->sliding_window = (int) yyjson_get_int(v);

    // Float fields
    if ((v = yyjson_obj_get(root, "rope_theta")) && yyjson_is_num(v))
        cfg->rope_theta = (float) yyjson_get_num(v);
    if ((v = yyjson_obj_get(root, "rms_norm_eps")) && yyjson_is_num(v))
        cfg->rms_norm_eps = (float) yyjson_get_num(v);

    yyjson_doc_free(doc);
    return true;
}

// ─── Qwen3 config from config.json ───────────────────────────────────

// Template to defer type checking until instantiation.
template<typename T>
static bool config_json_load_qwen3(T * cfg, const char * json_path) {
    yyjson_doc * doc = yyjson_read_file(json_path, 0, NULL, NULL);
    if (!doc) {
        fprintf(stderr, "[Config] Cannot read %s\n", json_path);
        return false;
    }
    yyjson_val * root = yyjson_doc_get_root(doc);
    if (!root || !yyjson_is_obj(root)) {
        yyjson_doc_free(doc);
        return false;
    }

    yyjson_val * v;

    if ((v = yyjson_obj_get(root, "hidden_size")) && yyjson_is_int(v))
        cfg->hidden_size = (int) yyjson_get_int(v);
    if ((v = yyjson_obj_get(root, "intermediate_size")) && yyjson_is_int(v))
        cfg->intermediate_size = (int) yyjson_get_int(v);
    if ((v = yyjson_obj_get(root, "num_attention_heads")) && yyjson_is_int(v))
        cfg->n_heads = (int) yyjson_get_int(v);
    if ((v = yyjson_obj_get(root, "num_key_value_heads")) && yyjson_is_int(v))
        cfg->n_kv_heads = (int) yyjson_get_int(v);
    if ((v = yyjson_obj_get(root, "head_dim")) && yyjson_is_int(v))
        cfg->head_dim = (int) yyjson_get_int(v);
    if ((v = yyjson_obj_get(root, "num_hidden_layers")) && yyjson_is_int(v))
        cfg->n_layers = (int) yyjson_get_int(v);
    if ((v = yyjson_obj_get(root, "rope_theta")) && yyjson_is_num(v))
        cfg->rope_theta = (float) yyjson_get_num(v);
    if ((v = yyjson_obj_get(root, "rms_norm_eps")) && yyjson_is_num(v))
        cfg->rms_norm_eps = (float) yyjson_get_num(v);

    yyjson_doc_free(doc);
    return true;
}

// ─── Qwen3 LM config from config.json ────────────────────────────────

// LM config struct (also used by qwen3-lm.h)
struct Qwen3LMConfig {
    int   vocab_size        = 0;
    int   hidden_size       = 0;
    int   intermediate_size = 0;
    int   n_heads           = 0;
    int   n_kv_heads        = 0;
    int   head_dim          = 0;
    int   n_layers          = 0;
    float rope_theta        = 0.0f;
    float rms_norm_eps      = 0.0f;
    bool  tie_embeddings    = true;
    int   max_seq_len       = 8192;
    int   audio_code_hz     = 5;  // audio codes per second of song
};

// Largest KV length a config above 5 Hz may ask for (KV memory guard).
static constexpr int LM_MAX_SEQ_CEILING = 32768;

// Codes a song may take: duration * rate + 100, the formula the 5 Hz LMs always
// used. audio_code_hz <= 0 means 5. With max_seq_len, held to the KV columns
// that prompt_len leaves free: each code after the first takes one. 0 = the
// prompt already fills the cache, and the caller must fail the request.
static inline int lm_duration_token_budget(float duration_s, int audio_code_hz, int max_seq_len = 0,
                                           int prompt_len = 0) {
    const int hz = audio_code_hz > 0 ? audio_code_hz : 5;
    const int mt = (int) (duration_s * hz) + 100;
    return max_seq_len > 0 ? std::max(0, std::min(mt, max_seq_len - prompt_len)) : mt;
}

// The budget of every row in a batch. Each is held to the room its own prompt
// leaves, so a row with a long prompt cannot run past the cache on the budget
// of a row with a short one.
static inline std::vector<int> lm_row_budgets(const std::vector<float> & durations_s,
                                              const std::vector<int> &   prompt_lens,
                                              int                        audio_code_hz,
                                              int                        max_seq_len) {
    std::vector<int> budgets(durations_s.size());
    for (size_t i = 0; i < budgets.size(); i++) {
        budgets[i] = lm_duration_token_budget(durations_s[i], audio_code_hz, max_seq_len, prompt_lens[i]);
    }
    return budgets;
}

// KV length the loader should allocate: --max-seq when given, else the model's.
static inline int lm_effective_max_seq(int requested, int cfg_max_seq) {
    return requested > 0 ? requested : cfg_max_seq;
}

// The longest sequence a prebuilt TRT-LLM engine takes, prompt and song together,
// from the config.json the build left beside it. 0 = unreadable. The decode sends
// the whole sequence as input for every code, so the input limit counts too, and
// which one holds depends on the build, as in TRT-LLM's own trtGptModel.h.
static inline int lm_trtllm_engine_max_seq(const char * config_path) {
    yyjson_doc * doc    = yyjson_read_file(config_path, 0, NULL, NULL);
    yyjson_val * build  = yyjson_obj_get(yyjson_doc_get_root(doc), "build_config");
    yyjson_val * plugin = yyjson_obj_get(build, "plugin_config");
    const auto   num    = [build](const char * key) { return (int) yyjson_get_num(yyjson_obj_get(build, key)); };
    const auto   on     = [plugin](const char * key) { return yyjson_get_bool(yyjson_obj_get(plugin, key)); };

    const int max_seq   = num("max_seq_len");
    int       max_input = max_seq - 1;
    if (!on("use_paged_context_fmha")) {  // else the prompt is read in chunks
        max_input = on("context_fmha") && on("remove_input_padding") ? num("max_num_tokens") : num("max_input_len");
    }
    yyjson_doc_free(doc);
    return std::max(0, std::min(max_seq, max_input + 1));
}

// Apply audio_code_hz / max_seq_len from parsed config values (shared by the
// config.json and the GGUF acestep.config_json readers). hz/ms/mpe <= 0 = absent.
// max_position_embeddings only raises max_seq_len for a > 5 Hz LM, capped at
// LM_MAX_SEQ_CEILING, so 5 Hz configs keep 8192 whatever their mpe says.
template<typename T> static inline void lm_apply_code_rate(T * cfg, int hz, int ms, int mpe) {
    if (hz > 0) {
        cfg->audio_code_hz = hz;
    }
    if (ms > 0) {
        cfg->max_seq_len = std::min(ms, LM_MAX_SEQ_CEILING);
    } else if (cfg->audio_code_hz > 5 && mpe > cfg->max_seq_len) {
        cfg->max_seq_len = std::min(mpe, LM_MAX_SEQ_CEILING);
    }
}

// Read Qwen3 LM config from config.json sidecar.
// Maps HuggingFace Qwen3ForCausalLM config keys to Qwen3LMConfig fields.
// Template to defer type checking until instantiation.
// Returns true on success.
template<typename T>
static bool config_json_load_lm(T * cfg, const char * json_path) {
    yyjson_doc * doc = yyjson_read_file(json_path, 0, NULL, NULL);
    if (!doc) {
        fprintf(stderr, "[Config] Cannot read %s\n", json_path);
        return false;
    }
    yyjson_val * root = yyjson_doc_get_root(doc);
    if (!root || !yyjson_is_obj(root)) {
        yyjson_doc_free(doc);
        return false;
    }

    yyjson_val * v;

    if ((v = yyjson_obj_get(root, "vocab_size")) && yyjson_is_int(v))
        cfg->vocab_size = (int) yyjson_get_int(v);
    if ((v = yyjson_obj_get(root, "hidden_size")) && yyjson_is_int(v))
        cfg->hidden_size = (int) yyjson_get_int(v);
    if ((v = yyjson_obj_get(root, "intermediate_size")) && yyjson_is_int(v))
        cfg->intermediate_size = (int) yyjson_get_int(v);
    if ((v = yyjson_obj_get(root, "num_attention_heads")) && yyjson_is_int(v))
        cfg->n_heads = (int) yyjson_get_int(v);
    if ((v = yyjson_obj_get(root, "num_key_value_heads")) && yyjson_is_int(v))
        cfg->n_kv_heads = (int) yyjson_get_int(v);
    if ((v = yyjson_obj_get(root, "head_dim")) && yyjson_is_int(v))
        cfg->head_dim = (int) yyjson_get_int(v);
    if ((v = yyjson_obj_get(root, "num_hidden_layers")) && yyjson_is_int(v))
        cfg->n_layers = (int) yyjson_get_int(v);
    if ((v = yyjson_obj_get(root, "rope_theta")) && yyjson_is_num(v))
        cfg->rope_theta = (float) yyjson_get_num(v);
    if ((v = yyjson_obj_get(root, "rms_norm_eps")) && yyjson_is_num(v))
        cfg->rms_norm_eps = (float) yyjson_get_num(v);
    if ((v = yyjson_obj_get(root, "tie_word_embeddings")) && yyjson_is_bool(v))
        cfg->tie_embeddings = yyjson_get_bool(v);

    // Any JSON number: a rate written as 25.0 must not read as absent.
    const auto num = [root](const char * key) {
        yyjson_val * n = yyjson_obj_get(root, key);
        return n && yyjson_is_num(n) ? (int) yyjson_get_num(n) : 0;
    };
    const int hz = num("audio_code_hz");
    lm_apply_code_rate(cfg, hz > 0 ? hz : num("lm_code_hz"), num("max_seq_len"), num("max_position_embeddings"));

    yyjson_doc_free(doc);
    return true;
}

// ─── Model classification from config.json ───────────────────────────

// Classify a model directory by reading its config.json.
// Returns: "DiT", "Text-Enc", "LM", or "" if unrecognized.
static std::string config_json_classify(const char * json_path) {
    yyjson_doc * doc = yyjson_read_file(json_path, 0, NULL, NULL);
    if (!doc) return "";
    yyjson_val * root = yyjson_doc_get_root(doc);
    if (!root || !yyjson_is_obj(root)) {
        yyjson_doc_free(doc);
        return "";
    }

    std::string result;

    // Check model_type
    yyjson_val * mt = yyjson_obj_get(root, "model_type");
    std::string model_type;
    if (mt && yyjson_is_str(mt)) {
        model_type = yyjson_get_str(mt);
    }

    // Check architectures array
    std::string arch;
    yyjson_val * archs = yyjson_obj_get(root, "architectures");
    if (archs && yyjson_is_arr(archs)) {
        yyjson_val * first = yyjson_arr_get_first(archs);
        if (first && yyjson_is_str(first)) {
            arch = yyjson_get_str(first);
        }
    }

    if (model_type == "acestep") {
        result = "DiT";
    } else if (model_type == "qwen3") {
        if (arch == "Qwen3ForCausalLM") {
            result = "LM";
        } else if (arch == "Qwen3Model") {
            // Qwen3Model is used by both Text Encoder AND some LM variants
            // (e.g. 1.7B LM). Discriminate by vocab_size:
            //   Text Encoder: 151669 (standard Qwen3 vocab)
            //   LM:           217204 (extended with music tokens)
            int vocab_size = 0;
            yyjson_val * vs = yyjson_obj_get(root, "vocab_size");
            if (vs && yyjson_is_int(vs)) {
                vocab_size = (int) yyjson_get_int(vs);
            }
            result = (vocab_size > 200000) ? "LM" : "Text-Enc";
        }
    }

    yyjson_doc_free(doc);
    return result;
}

// ─── Extra DiT config fields for ModelStore ──────────────────────────

// Read is_turbo flag from config.json (DiT models)
static bool config_json_get_is_turbo(const char * json_path) {
    yyjson_doc * doc = yyjson_read_file(json_path, 0, NULL, NULL);
    if (!doc) return false;
    yyjson_val * root = yyjson_doc_get_root(doc);
    bool result = false;
    if (root && yyjson_is_obj(root)) {
        yyjson_val * v = yyjson_obj_get(root, "is_turbo");
        if (v && yyjson_is_bool(v)) {
            result = yyjson_get_bool(v);
        }
    }
    yyjson_doc_free(doc);
    return result;
}

// Check if model_version contains "merge" (base/turbo blend)
static bool config_json_get_is_merge(const char * json_path) {
    yyjson_doc * doc = yyjson_read_file(json_path, 0, NULL, NULL);
    if (!doc) return false;
    yyjson_val * root = yyjson_doc_get_root(doc);
    bool result = false;
    if (root && yyjson_is_obj(root)) {
        yyjson_val * v = yyjson_obj_get(root, "model_version");
        if (v && yyjson_is_str(v)) {
            const char * ver = yyjson_get_str(v);
            result = (strstr(ver, "merge") != nullptr);
        }
    }
    yyjson_doc_free(doc);
    return result;
}

// ─── Derive directory path from a file path or dir path ──────────────

// If path ends with .safetensors or .gguf, return its parent directory.
// If path is already a directory, return it as-is.
// Used to locate sidecar files (config.json, silence_latent.pt, etc.)
static std::string ws_dir_from_path(const std::string & path) {
    // Check if it looks like a file path (has a known extension)
    size_t dot = path.rfind('.');
    if (dot != std::string::npos) {
        std::string ext = path.substr(dot);
        // Lowercase compare
        for (auto & c : ext) c = (char) tolower(c);
        if (ext == ".safetensors" || ext == ".gguf" || ext == ".json" || ext == ".pt" || ext == ".onnx") {
            size_t sep = path.find_last_of("/\\");
            if (sep != std::string::npos) {
                return path.substr(0, sep);
            }
        }
    }
    // Already a directory path or no recognizable extension
    return path;
}
