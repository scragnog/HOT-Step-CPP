#pragma once

// Native yue2.cpp GGUF adoption, shared by generation (yue2-model.h) and the
// GGUF-base joint trainer (train/yue2-aitk-model.h). The yyjson include is
// relative so the small tool targets that pull the trainer header compile
// without its include directory; only a caller of the adoption links it.

#include "../gguf-weights.h"
#include "../weight-ctx.h"
#include "../../vendor/yyjson/yyjson.h"

#include <cmath>
#include <cstdio>
#include <map>
#include <string>

// ── Native yue2.cpp GGUFs ─────────────────────────────────────────────────
//
// yue2.cpp's own GGUFs (the YuE2-RS-FTW-4.6B release, for one) carry the HF
// config as one JSON string, keep the HF tensor names and leave out
// latent_pos_embed (yue2.cpp rebuilds it at load). The architecture is the
// same, so after gf_load this maps such a file onto our layout in memory:
// the yue2.* keys from the JSON, our tensor names. Nothing on disk changes.
// yue2_load_lm_tensors and the joint trainer (Yue2AitkModel::load_gguf)
// rebuild the missing table.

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
