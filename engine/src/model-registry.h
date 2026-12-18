#pragma once
// model-registry.h: scan directories for GGUF, SafeTensors, and ONNX models.
//
// Reads GGUF headers, SafeTensors config.json, and ONNX filenames to classify
// each model into lm/dit/text-enc/vae buckets.
// Adapter entries are .safetensors files or PEFT directories.
//
// Usage:
//   ModelRegistry reg;
//   registry_scan(&reg, "./models");
//   registry_scan_adapters(&reg, "./adapters");
//   const ModelEntry * dit = registry_find(reg.dit, "acestep-v15-turbo-Q8_0.gguf");

#include "config-json.h"
#include "gguf.h"
#include "flash/gguf.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    include <windows.h>
#else
#    include <dirent.h>
#    include <sys/stat.h>
#endif

struct ModelEntry {
    std::string name;  // filename (e.g. "acestep-v15-turbo-Q8_0.gguf")
    std::string path;  // full path
};

struct AdapterEntry {
    std::string name;  // filename or directory name (e.g. "singer.safetensors" or "my-adapter")
    std::string path;  // full path (file or PEFT directory)
};

struct ModelRegistry {
    std::vector<ModelEntry>   lm;
    std::vector<ModelEntry>   dit;
    std::vector<ModelEntry>   text_enc;
    std::vector<ModelEntry>   vae;
    std::vector<ModelEntry>   pp_vae;  // PP-VAE (post-processing VAE, auto-detected)
    std::vector<ModelEntry>   flash;   // Flash files are not ACE-Step models
    std::vector<AdapterEntry> adapters;
    std::vector<AdapterEntry> lm_adapters;  // planner-LM LoRAs from <adapters>/lm/ (local HOT-Step feature)
};

// find an entry by name in a bucket. returns NULL if not found.
static const ModelEntry * registry_find(const std::vector<ModelEntry> & bucket, const char * name) {
    for (const auto & e : bucket) {
        if (e.name == name) {
            return &e;
        }
    }
    return nullptr;
}

// Find the first non-ONNX entry in a bucket, or a specific named entry if it's non-ONNX.
// Use this when an ONNX model cannot serve the purpose (e.g., VAE encode — ONNX VAE files
// are decoder-only and don't contain encoder weights).
static const ModelEntry * registry_find_non_onnx(const std::vector<ModelEntry> & bucket, const char * name = nullptr) {
    auto is_onnx = [](const std::string & n) {
        return n.size() >= 5 && n.substr(n.size() - 5) == ".onnx";
    };
    if (name && name[0]) {
        // Specific name requested — return it only if it's not ONNX
        for (const auto & e : bucket) {
            if (e.name == name && !is_onnx(e.name)) {
                return &e;
            }
        }
        return nullptr;
    }
    // No specific name — return first non-ONNX entry
    for (const auto & e : bucket) {
        if (!is_onnx(e.name)) {
            return &e;
        }
    }
    return nullptr;
}

// find an adapter entry by name. returns NULL if not found.
static const AdapterEntry * registry_find_adapter(const ModelRegistry & reg, const char * name) {
    for (const auto & e : reg.adapters) {
        if (e.name == name) {
            return &e;
        }
    }
    return nullptr;
}

// classify a GGUF file by reading its header.
// returns: "lm", "dit", "text-enc", "vae", or "" if unrecognized.
static std::string registry_classify_gguf(const char * path) {
    struct gguf_init_params params = { true, nullptr };
    struct gguf_context *   ctx    = gguf_init_from_file(path, params);
    if (!ctx) {
        return "";
    }

    std::string arch;
    int64_t     idx = gguf_find_key(ctx, "general.architecture");
    if (idx >= 0) {
        arch = gguf_get_val_str(ctx, idx);
    }
    const char * flash = flash_gguf_family(ctx);
    std::string flash_type = flash ? flash : "";
    gguf_free(ctx);

    if (!flash_type.empty()) return flash_type;

    // map GGUF architecture string to bucket name
    if (arch == "acestep-lm") {
        return "LM";
    }
    if (arch == "acestep-dit") {
        return "DiT";
    }
    if (arch == "acestep-text-enc") {
        return "Text-Enc";
    }
    if (arch == "acestep-vae") {
        return "VAE";
    }
    if (arch == "pp-vae") {
        return "PP-VAE";
    }
    return "";
}

// check if a string ends with a suffix
static bool str_ends_with(const std::string & s, const char * suffix) {
    size_t slen = strlen(suffix);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suffix) == 0;
}

#ifdef _WIN32

// scan a directory for files matching a pattern (Windows)
static void registry_list_dir(const char * dir, std::vector<std::string> * names) {
    std::string      pattern = std::string(dir) + "\\*";
    WIN32_FIND_DATAA fd;
    HANDLE           h = FindFirstFileA(pattern.c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) {
        return;
    }
    do {
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
            names->push_back(fd.cFileName);
        }
    } while (FindNextFileA(h, &fd));
    FindClose(h);
}

// list subdirectories (Windows)
static void registry_list_subdirs(const char * dir, std::vector<std::string> * names) {
    std::string      pattern = std::string(dir) + "\\*";
    WIN32_FIND_DATAA fd;
    HANDLE           h = FindFirstFileA(pattern.c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) {
        return;
    }
    do {
        if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) && strcmp(fd.cFileName, ".") != 0 &&
            strcmp(fd.cFileName, "..") != 0) {
            names->push_back(fd.cFileName);
        }
    } while (FindNextFileA(h, &fd));
    FindClose(h);
}

static bool registry_is_file(const char * path) {
    DWORD attr = GetFileAttributesA(path);
    return attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY);
}

#else

// scan a directory for files (POSIX)
static void registry_list_dir(const char * dir, std::vector<std::string> * names) {
    DIR * d = opendir(dir);
    if (!d) {
        return;
    }
    struct dirent * entry;
    while ((entry = readdir(d)) != nullptr) {
        // skip directories
        std::string full = std::string(dir) + "/" + entry->d_name;
        struct stat sb;
        if (stat(full.c_str(), &sb) == 0 && S_ISREG(sb.st_mode)) {
            names->push_back(entry->d_name);
        }
    }
    closedir(d);
}

// list subdirectories (POSIX)
static void registry_list_subdirs(const char * dir, std::vector<std::string> * names) {
    DIR * d = opendir(dir);
    if (!d) {
        return;
    }
    struct dirent * entry;
    while ((entry = readdir(d)) != nullptr) {
        if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0) {
            continue;
        }
        std::string full = std::string(dir) + "/" + entry->d_name;
        struct stat sb;
        if (stat(full.c_str(), &sb) == 0 && S_ISDIR(sb.st_mode)) {
            names->push_back(entry->d_name);
        }
    }
    closedir(d);
}

static bool registry_is_file(const char * path) {
    struct stat sb;
    return stat(path, &sb) == 0 && S_ISREG(sb.st_mode);
}

#endif

// path separator
#ifdef _WIN32
#    define REGISTRY_SEP "\\"
#else
#    define REGISTRY_SEP "/"
#endif

// Stock VAE file: lowercased "vae-<precision>.gguf|.safetensors", i.e. "vae-"
// plus a stem with no further '-'. Variants (vae-DreamVAE-F32, vae-Regrind-*,
// scragvae-*) have more dashes or another prefix.
static bool registry_is_stock_vae(const std::string & name) {
    std::string l = name;
    std::transform(l.begin(), l.end(), l.begin(), ::tolower);
    size_t dot = l.rfind('.');
    if (dot == std::string::npos || l.compare(0, 4, "vae-") != 0) {
        return false;
    }
    std::string ext = l.substr(dot);
    return (ext == ".gguf" || ext == ".safetensors") && l.find('-', 4) == std::string::npos;
}

// scan a directory for .gguf files, classify each by architecture.
// returns true if at least one model was found.
static bool registry_scan(ModelRegistry * reg, const char * models_dir) {
    std::vector<std::string> files;
    registry_list_dir(models_dir, &files);
    std::sort(files.begin(), files.end());

    int count = 0;
    for (const auto & fname : files) {
        if (!str_ends_with(fname, ".gguf")) {
            continue;
        }

        std::string full = std::string(models_dir) + REGISTRY_SEP + fname;
        std::string type = registry_classify_gguf(full.c_str());
        if (type.empty()) {
            // Sibling backends keep their weights next to the ACE-Step ones but
            // load them through their own code paths (StableStep refiner,
            // MiniMax-Music3, YuE2). Not errors: say so instead of making a
            // healthy install look broken (#151).
            std::string lower = fname;
            std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
            const char * owner = nullptr;
            if (lower.find("sa3-") == 0)       owner = "StableStep";
            else if (lower.find("mm3-") == 0)  owner = "MiniMax-Music3";
            else if (lower.find("yue2-") == 0) owner = "YuE2";
            else if (lower.find("flash-hissyfilter") == 0) owner = "the Hissyfilter post-process stage";
            if (owner) {
                fprintf(stderr, "[Registry] %s -> %s (loaded by its own backend, not an ACE-Step model)\n",
                        fname.c_str(), owner);
            } else {
                fprintf(stderr, "[Registry] WARNING: skipping %s (unknown architecture)\n", fname.c_str());
            }
            continue;
        }

        ModelEntry entry = { fname, full };
        if (type.compare(0, 6, "Flash ") == 0) {
            reg->flash.push_back(entry);
        } else if (type == "LM") {
            reg->lm.push_back(entry);
        } else if (type == "DiT") {
            reg->dit.push_back(entry);
        } else if (type == "Text-Enc") {
            reg->text_enc.push_back(entry);
        } else if (type == "VAE") {
            reg->vae.push_back(entry);
        } else if (type == "PP-VAE") {
            reg->pp_vae.push_back(entry);
        }

        fprintf(stderr, "[Registry] %s -> %s\n", fname.c_str(), type.c_str());
        count++;
    }

    // Scan for safetensors VAE files (classified by filename prefix)
    for (const auto & fname : files) {
        if (!str_ends_with(fname, ".safetensors")) {
            continue;
        }

        // Classify by lowercase filename prefix
        std::string lower = fname;
        std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);

        std::string full = std::string(models_dir) + REGISTRY_SEP + fname;
        ModelEntry  entry = { fname, full };

        if (lower.find("pp-vae") == 0 || lower.find("pp_vae") == 0) {
            reg->pp_vae.push_back(entry);
            fprintf(stderr, "[Registry] %s -> PP-VAE (safetensors)\n", fname.c_str());
            count++;
        } else if (lower.find("vae") == 0 || lower.find("scragvae") == 0) {
            reg->vae.push_back(entry);
            fprintf(stderr, "[Registry] %s -> VAE (safetensors)\n", fname.c_str());
            count++;
        }
    }

    // Scan for ONNX files (pre-exported models for TRT acceleration)
    // Classified by filename prefix: dit_* -> DiT, vae_* -> VAE, etc.
    for (const auto & fname : files) {
        if (!str_ends_with(fname, ".onnx")) {
            continue;
        }

        std::string lower = fname;
        std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);

        std::string full = std::string(models_dir) + REGISTRY_SEP + fname;
        ModelEntry  entry = { fname, full };

        if (lower.find("dit_") == 0 || lower.find("dit-") == 0) {
            reg->dit.push_back(entry);
            fprintf(stderr, "[Registry] %s -> DiT (ONNX)\n", fname.c_str());
            count++;
        } else if (lower.find("vae_") == 0 || lower.find("vae-") == 0 ||
                   lower.find("scragvae_") == 0 || lower.find("scragvae-") == 0) {
            // ONNX VAEs and text encoders only ever ran on ONNX Runtime (removed).
            fprintf(stderr, "[Registry] skipping %s (ONNX VAE: no runtime for it)\n", fname.c_str());
        } else if (lower.find("lm_") == 0 || lower.find("lm-") == 0) {
            reg->lm.push_back(entry);
            fprintf(stderr, "[Registry] %s -> LM (ONNX)\n", fname.c_str());
            count++;
        } else if (lower.find("text_enc") == 0 || lower.find("text-enc") == 0) {
            fprintf(stderr, "[Registry] skipping %s (ONNX text encoder: no runtime for it)\n", fname.c_str());
        } else {
            fprintf(stderr, "[Registry] WARNING: skipping %s (unrecognized ONNX prefix)\n", fname.c_str());
        }
    }

    // Scan subdirectories for safetensors model checkpoints (HuggingFace format).
    // Each subdirectory should contain model.safetensors (or sharded index) + config.json.
    // Classification uses config.json content, not directory name.
    std::vector<std::string> subdirs;
    registry_list_subdirs(models_dir, &subdirs);
    std::sort(subdirs.begin(), subdirs.end());

    for (const auto & dname : subdirs) {
        std::string dir_path = std::string(models_dir) + REGISTRY_SEP + dname;

        // Must have config.json
        std::string cfg_path = dir_path + REGISTRY_SEP + "config.json";
        if (!registry_is_file(cfg_path.c_str())) {
            continue;
        }

        // Must have model.safetensors or model.safetensors.index.json (sharded)
        std::string st_path = dir_path + REGISTRY_SEP + "model.safetensors";
        std::string st_index = dir_path + REGISTRY_SEP + "model.safetensors.index.json";
        if (!registry_is_file(st_path.c_str()) && !registry_is_file(st_index.c_str())) {
            continue;
        }

        // Classify by config.json content
        std::string type = config_json_classify(cfg_path.c_str());
        if (type.empty()) {
            fprintf(stderr, "[Registry] WARNING: skipping %s/ (unrecognized config.json)\n", dname.c_str());
            continue;
        }

        // ModelEntry.path is the directory path for safetensors models.
        // The loader will find model.safetensors + sidecar files inside.
        ModelEntry entry = { dname, dir_path };
        if (type == "LM") {
            reg->lm.push_back(entry);
        } else if (type == "DiT") {
            reg->dit.push_back(entry);
        } else if (type == "Text-Enc") {
            reg->text_enc.push_back(entry);
        } else if (type == "VAE") {
            reg->vae.push_back(entry);
        }

        bool is_sharded = registry_is_file(st_index.c_str());
        fprintf(stderr, "[Registry] %s/ -> %s (safetensors%s)\n", dname.c_str(), type.c_str(),
                is_sharded ? ", sharded" : "");
        count++;
    }

    // Scan subdirectories for ONNX model directories (TRT acceleration).
    // Each subdirectory should contain at least one .onnx file.
    // Classification by .onnx filename prefix (lm_* -> LM, dit_* -> DiT, etc.)
    // or by directory name prefix if ONNX filename is ambiguous.
    for (const auto & dname : subdirs) {
        std::string dir_path = std::string(models_dir) + REGISTRY_SEP + dname;

        // Skip directories already registered (safetensors path above)
        // by checking for model.safetensors — if it has that, it was already handled
        std::string st_check = dir_path + REGISTRY_SEP + "model.safetensors";
        std::string st_idx   = dir_path + REGISTRY_SEP + "model.safetensors.index.json";
        if (registry_is_file(st_check.c_str()) || registry_is_file(st_idx.c_str())) {
            continue;
        }

        // Look for .onnx files in this subdirectory
        std::vector<std::string> sub_files;
        registry_list_dir(dir_path.c_str(), &sub_files);
        std::string onnx_name;
        for (const auto & f : sub_files) {
            if (str_ends_with(f, ".onnx")) {
                onnx_name = f;
                break;
            }
        }
        if (onnx_name.empty()) {
            continue;
        }

        // Classify: try ONNX filename first, then directory name
        std::string lower_onnx = onnx_name;
        std::transform(lower_onnx.begin(), lower_onnx.end(), lower_onnx.begin(), ::tolower);
        std::string lower_dir = dname;
        std::transform(lower_dir.begin(), lower_dir.end(), lower_dir.begin(), ::tolower);

        std::string type;
        // Check ONNX filename prefix
        if (lower_onnx.find("lm_") == 0 || lower_onnx.find("lm-") == 0) {
            type = "LM";
        } else if (lower_onnx.find("dit_") == 0 || lower_onnx.find("dit-") == 0) {
            type = "DiT";
        } else if (lower_onnx.find("vae_") == 0 || lower_onnx.find("vae-") == 0) {
            type = "VAE";
        } else if (lower_onnx.find("text_enc") == 0 || lower_onnx.find("text-enc") == 0) {
            type = "Text-Enc";
        }
        // Fallback: check directory name prefix
        if (type.empty()) {
            if (lower_dir.find("lm") == 0) {
                type = "LM";
            } else if (lower_dir.find("dit") == 0) {
                type = "DiT";
            } else if (lower_dir.find("vae") == 0) {
                type = "VAE";
            } else if (lower_dir.find("text") == 0 || lower_dir.find("enc") == 0) {
                type = "Text-Enc";
            }
        }

        if (type.empty()) {
            // Directories owned by other backends: onnx/ (TRT exports, read by
            // the TRT loaders), sa3/ (StableStep bundle), mm3/ and yue2/ (their
            // own registries). Valid installs, not unrecognized ones (#151).
            const char * owner = nullptr;
            if (lower_dir == "onnx")      owner = "TensorRT/ONNX exports";
            else if (lower_dir == "sa3")  owner = "StableStep bundle";
            else if (lower_dir == "mm3")  owner = "MiniMax-Music3";
            else if (lower_dir == "yue2") owner = "YuE2";
            if (owner) {
                fprintf(stderr, "[Registry] %s/ -> %s (loaded by its own backend)\n", dname.c_str(), owner);
            } else {
                fprintf(stderr, "[Registry] WARNING: skipping %s/ (unrecognized ONNX directory)\n", dname.c_str());
            }
            continue;
        }

        // Only the DiT and LM have a TensorRT runtime; ONNX VAEs and text
        // encoders only ever ran on ONNX Runtime, which was removed.
        if (type == "VAE" || type == "Text-Enc") {
            fprintf(stderr, "[Registry] skipping %s/ (ONNX %s: no runtime for it)\n", dname.c_str(), type.c_str());
            continue;
        }

        // ModelEntry.path is the directory path. The TRT runtime finds the .onnx inside.
        ModelEntry entry = { dname, dir_path };
        if (type == "LM") {
            reg->lm.push_back(entry);
        } else if (type == "DiT") {
            reg->dit.push_back(entry);
        }

        fprintf(stderr, "[Registry] %s/ -> %s (ONNX: %s)\n", dname.c_str(), type.c_str(), onnx_name.c_str());
        count++;
    }

    // Every "first VAE" fallback (server, resolve_name, UI picker) takes
    // vae[0]. Directory order would make DreamVAE/ScragVAE/Regrind the implicit
    // default whenever the stock file is a safetensors (GGUFs scan first), so
    // put the stock VAE first. Behaviour change: an implicit default is now
    // always stock when present.
    // Rank: stock, then other variants, then DreamVAE (optional, never an
    // implicit default unless it is the only VAE installed).
    auto vae_rank = [](const ModelEntry & e) {
        if (registry_is_stock_vae(e.name)) return 0;
        std::string l = e.name;
        std::transform(l.begin(), l.end(), l.begin(), ::tolower);
        return l.find("dreamvae") != std::string::npos ? 2 : 1;
    };
    std::stable_sort(reg->vae.begin(), reg->vae.end(),
                     [&](const ModelEntry & a, const ModelEntry & b) { return vae_rank(a) < vae_rank(b); });
    if (!reg->vae.empty()) {
        fprintf(stderr, "[Registry] Default VAE: %s\n", reg->vae[0].name.c_str());
    }

    return count > 0;
}

// scan a directory for adapters.
// - .safetensors files: ComfyUI single-file format (alpha baked in)
// - subdirectories containing adapter_model.safetensors: PEFT format
// returns true if at least one adapter was found.
static bool registry_scan_adapters(ModelRegistry * reg, const char * adapters_dir) {
    int count = 0;

    // single .safetensors files
    std::vector<std::string> files;
    registry_list_dir(adapters_dir, &files);
    std::sort(files.begin(), files.end());
    for (const auto & fname : files) {
        if (!str_ends_with(fname, ".safetensors")) {
            continue;
        }
        std::string full = std::string(adapters_dir) + REGISTRY_SEP + fname;
        reg->adapters.push_back({ fname, full });
        fprintf(stderr, "[Registry] Adapter: %s (ComfyUI)\n", fname.c_str());
        count++;
    }

    // Adapter directories: PEFT (adapter_model.safetensors), else the LyCORIS
    // LoKR layout ace-train --adapter-type lokr writes (lokr_weights.safetensors)
    std::vector<std::string> subdirs;
    registry_list_subdirs(adapters_dir, &subdirs);
    std::sort(subdirs.begin(), subdirs.end());
    for (const auto & dname : subdirs) {
        const char * leaves[2] = { "adapter_model.safetensors", "lokr_weights.safetensors" };
        for (int li = 0; li < 2; li++) {
            std::string adapter = std::string(adapters_dir) + REGISTRY_SEP + dname + REGISTRY_SEP + leaves[li];
            if (registry_is_file(adapter.c_str())) {
                std::string full = std::string(adapters_dir) + REGISTRY_SEP + dname;
                reg->adapters.push_back({ dname, full });
                fprintf(stderr, "[Registry] Adapter: %s (%s)\n", dname.c_str(), li == 0 ? "PEFT" : "LoKR");
                count++;
                break;
            }
        }
    }

    return count > 0;
}

// Planner-LM adapters (local HOT-Step feature): <adapters_dir>/lm/ subtree,
// same formats as DiT adapters (PEFT dir or bare .safetensors). Kept in a
// separate bucket so LM adapters never appear in DiT dropdowns or vice versa.
static bool registry_scan_lm_adapters(ModelRegistry * reg, const char * adapters_dir) {
    std::string lm_dir = std::string(adapters_dir) + REGISTRY_SEP + "lm";
    int         count  = 0;

    std::vector<std::string> files;
    registry_list_dir(lm_dir.c_str(), &files);
    std::sort(files.begin(), files.end());
    for (const auto & fname : files) {
        if (!str_ends_with(fname, ".safetensors")) {
            continue;
        }
        std::string full = lm_dir + REGISTRY_SEP + fname;
        reg->lm_adapters.push_back({ fname, full });
        fprintf(stderr, "[Registry] LM adapter: %s\n", fname.c_str());
        count++;
    }

    std::vector<std::string> subdirs;
    registry_list_subdirs(lm_dir.c_str(), &subdirs);
    std::sort(subdirs.begin(), subdirs.end());
    for (const auto & dname : subdirs) {
        // Same two layouts the DiT scan above accepts: PEFT, else LyCORIS LoKR.
        const char * leaves[2] = { "adapter_model.safetensors", "lokr_weights.safetensors" };
        for (int li = 0; li < 2; li++) {
            std::string adapter = lm_dir + REGISTRY_SEP + dname + REGISTRY_SEP + leaves[li];
            if (registry_is_file(adapter.c_str())) {
                std::string full = lm_dir + REGISTRY_SEP + dname;
                reg->lm_adapters.push_back({ dname, full });
                fprintf(stderr, "[Registry] LM adapter: %s (%s)\n", dname.c_str(), li == 0 ? "PEFT" : "LoKR");
                count++;
                break;
            }
        }
    }

    return count > 0;
}
