#pragma once
// backend.h: shared GGML backend initialization
//
// All modules use the same pattern: load all backends, pick best GPU,
// keep CPU as fallback. This avoids duplicating init logic across
// qwen3.h, qwen3-lm.h, cond.h, dit.h, vae.h.

#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#elif defined(__linux__)
#  include <dlfcn.h>
#  include <unistd.h>
#elif defined(__APPLE__)
#  include <sys/sysctl.h>
#endif

struct BackendPair {
    ggml_backend_t backend;
    ggml_backend_t cpu_backend;
    bool           has_gpu;
};

// Cached backend state (shared across all modules in the same binary).
// Must be `inline` (not `static`) so every TU that includes this header
// shares a single instance. `static` would give each TU its own copy,
// breaking the refcount guard and causing duplicate ggml_backend_load_all
// calls (see GitHub #49).
inline BackendPair g_backend_cache = {};
inline int         g_backend_refs  = 0;

// Test-only fault injection (#242). ACE_FAULT_BACKEND_ERROR=<site> marks the
// shared backend as poisoned right after the named compute (sites: "align"),
// mimicking a Metal command buffer failure that only surfaces at synchronize.
// While poisoned, backend_healthy() and backend_compute_ok() report failure,
// until a fresh backend_init (refs back from 0) clears it. A no-op when unset.
inline bool g_backend_poisoned = false;

// Compiled in only when ACE_ENABLE_FAULT_INJECTION is defined (the
// backend-health-test target); release builds get an empty fault point.
static void backend_fault_point(const char * site) {
#ifdef ACE_ENABLE_FAULT_INJECTION
    const char * want = std::getenv("ACE_FAULT_BACKEND_ERROR");
    if (want && site && strcmp(want, site) == 0 && g_backend_refs > 0) {
        g_backend_poisoned = true;
        fprintf(stderr, "[Fault] ACE_FAULT_BACKEND_ERROR=%s: backend marked poisoned%s", site, "\n");
    }
#else
    (void) site;
#endif
}

// A compute result, folded with the injected poison flag.
static bool backend_compute_ok(enum ggml_status st) {
    return st == GGML_STATUS_SUCCESS && !g_backend_poisoned;
}

// Physical core count heuristic (logical / 2 for HT/SMT).
// Used for GGML CPU thread count: GEMM shares SIMD units across hyperthreads,
// so one thread per physical core is optimal.
//
// Apple Silicon has no hyperthreading -- every logical core IS a physical
// core -- so the /2 below is not a P/E-core split, just an accident that
// happens to undershoot 8 on the specific 8P+2E layout of M1/M2/M3/M4 Max
// (hardware_concurrency()=10 -> 5 threads). On a bigger die (e.g. M2 Ultra,
// 16P+8E, hardware_concurrency()=24) the same heuristic gives 12 and DOES
// spill onto the slower efficiency cores, which stall a barrier-synchronized
// ggml thread pool at the slowest thread. Ask macOS for the real performance-
// core count instead (hw.perflevel0 = performance, hw.perflevel1 =
// efficiency); Intel Macs have no perflevel split and sysctlbyname simply
// fails there, so this falls through to the /2 heuristic unchanged.
static int backend_cpu_n_threads(void) {
    const char * env = std::getenv("GGML_N_THREADS");
    if (env) {
        int n = atoi(env);
        if (n > 0) return n;
    }
#ifdef __APPLE__
    {
        int    perf_cores = 0;
        size_t sz         = sizeof(perf_cores);
        if (sysctlbyname("hw.perflevel0.physicalcpu", &perf_cores, &sz, NULL, 0) == 0 && perf_cores > 0) {
            return perf_cores;
        }
    }
#endif
    int n = (int) std::thread::hardware_concurrency() / 2;
    return n > 0 ? n : 1;
}

// Standalone CPU backend via Registry API (DL-safe, no ggml-cpu.h needed).
// Sets thread count via proc address since ggml_backend_cpu_device_init_backend
// ignores its params string and always defaults to GGML_DEFAULT_N_THREADS (4).
// Returns NULL on failure.
static ggml_backend_t cpu_backend_new(int n_threads) {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t     cpu     = NULL;
    if (cpu_dev) {
        cpu = ggml_backend_dev_init(cpu_dev, NULL);
    }
    if (!cpu) {
        cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    }
    if (!cpu) {
        return NULL;
    }

    ggml_backend_dev_t dev = ggml_backend_get_device(cpu);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : NULL;
    if (reg) {
        auto set_fn =
            (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (set_fn) {
            set_fn(cpu, n_threads);
        }
    }
    return cpu;
}

// Filter + dedup for ggml log lines.
// 1) DEBUG-level messages are dropped entirely. The CUDA graph capture path
//    logs "CUDA Graph id N reused" / warmup lines on virtually every compute —
//    78% of a real session log. Set HOTSTEP_GGML_DEBUG=1 to pass them through
//    when debugging the CUDA graph layer itself.
// 2) Remaining consecutive lines that differ only in digits are collapsed into
//    one line + a single "[Dedup]" summary. Digit-insensitive comparison
//    matters: alternating graph ids ("id 3 reused" / "id 4 reused") defeated
//    the old exact-match dedup AND re-emitted its summary on every alternation
//    — the dedup itself became log spam.
static void acestep_ggml_log(enum ggml_log_level level, const char * text, void * user_data) {
    (void) user_data;
    static const bool debug_pass = std::getenv("HOTSTEP_GGML_DEBUG") != nullptr;
    if (level == GGML_LOG_LEVEL_DEBUG && !debug_pass) {
        return;
    }

    // Backends log from every thread that computes on one.
    static std::mutex                 lock;
    const std::lock_guard<std::mutex> guard(lock);
    static char last_norm[256] = { 0 };
    static int  count          = 0;

    // Normalize digit runs to '#' so lines differing only in numbers compare
    // equal ("id 3 reused" == "id 47 reused").
    char   norm[256];
    size_t j      = 0;
    bool   in_num = false;
    for (size_t i = 0; text[i] && j < sizeof(norm) - 1; i++) {
        char c = text[i];
        if (c >= '0' && c <= '9') {
            if (!in_num) {
                norm[j++] = '#';
                in_num    = true;
            }
        } else {
            norm[j++] = c;
            in_num    = false;
        }
    }
    norm[j] = 0;

    if (count > 0 && strcmp(norm, last_norm) == 0) {
        count++;
        return;
    }

    if (count > 1) {
        fprintf(stderr, "[Dedup] previous message repeated %d times\n", count);
    }

    fputs(text, stderr);
    strncpy(last_norm, norm, sizeof(last_norm) - 1);
    last_norm[sizeof(last_norm) - 1] = 0;
    count                            = 1;
    fflush(stderr);
}

// Initialize backends: load all available (CUDA, Metal, Vulkan...),
// pick the best one, keep CPU as fallback.
// label: log prefix, e.g. "DiT", "VAE", "LM"
// Subsequent calls reuse the same backend (single VMM pool).
static BackendPair backend_init(const char * label) {
    static bool log_installed = false;
    if (!log_installed) {
        ggml_log_set(acestep_ggml_log, nullptr);
        log_installed = true;
    }

    if (g_backend_refs > 0) {
        g_backend_refs++;
        fprintf(stderr, "[Load] %s backend: %s (shared)\n", label, ggml_backend_name(g_backend_cache.backend));
        return g_backend_cache;
    }

    ggml_backend_load_all();
    BackendPair bp = {};

    // GGML_BACKEND env var: force a specific device instead of auto-best.
    // Device names: CUDA0, Vulkan0, CPU, BLAS (see ggml_backend_dev_name).
    const char * force_backend = std::getenv("GGML_BACKEND");
    if (force_backend) {
        bp.backend = ggml_backend_init_by_name(force_backend, nullptr);
        if (!bp.backend) {
            fprintf(stderr, "[Load] FATAL: GGML_BACKEND=%s not found. Available:", force_backend);
            for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                fprintf(stderr, " %s", ggml_backend_dev_name(ggml_backend_dev_get(i)));
            }
            fprintf(stderr, "\n");
            exit(1);
        }
    } else {
        bp.backend = ggml_backend_init_best();
    }
    if (!bp.backend) {
        fprintf(stderr, "[Load] FATAL: no backend available\n");
        exit(1);
    }
    bool best_is_cpu = (strcmp(ggml_backend_name(bp.backend), "CPU") == 0);
    int  n_threads   = backend_cpu_n_threads();
    if (best_is_cpu) {
        ggml_backend_free(bp.backend);
        bp.backend     = cpu_backend_new(n_threads);
        bp.cpu_backend = bp.backend;
    } else {
        bp.cpu_backend = cpu_backend_new(n_threads);
    }
    if (!bp.cpu_backend) {
        fprintf(stderr, "[Load] FATAL: failed to init CPU backend\n");
        exit(1);
    }
    bp.has_gpu = !best_is_cpu;

#ifdef _WIN32
    // Diagnose why CUDA backend didn't load (when ggml-cuda.dll is present).
    // Try loading each dependency DLL individually and report the exact Windows
    // error for each failure. This makes missing-DLL issues self-diagnosing
    // instead of requiring back-and-forth with the user.
    if (best_is_cpu) {
        wchar_t exe_path[MAX_PATH];
        GetModuleFileNameW(NULL, exe_path, MAX_PATH);
        std::wstring dir(exe_path);
        auto pos = dir.find_last_of(L'\\');
        if (pos != std::wstring::npos) dir = dir.substr(0, pos);

        bool cuda_dll = GetFileAttributesW((dir + L"\\ggml-cuda.dll").c_str()) != INVALID_FILE_ATTRIBUTES;
        bool vulkan_dll = GetFileAttributesW((dir + L"\\ggml-vulkan.dll").c_str()) != INVALID_FILE_ATTRIBUTES;

        if (cuda_dll) {
            fprintf(stderr, "[Load] WARNING: ggml-cuda.dll found but CUDA backend did not load.\n");
            fprintf(stderr, "[Load]   Diagnosing dependency chain...\n");

            // DLLs that ggml-cuda.dll imports (load order matters: base first).
            // Names use narrow strings for logging, wide strings for LoadLibrary.
            struct DllCheck { const wchar_t * wname; const char * name; bool required; };
            DllCheck deps[] = {
                { L"ggml-base.dll",        "ggml-base.dll",        true  },
                { L"cublas64_13.dll",       "cublas64_13.dll",      true  },
                { L"cublasLt64_13.dll",     "cublasLt64_13.dll",    true  },
                { L"VCRUNTIME140.dll",      "VCRUNTIME140.dll",     true  },
                { L"VCRUNTIME140_1.dll",    "VCRUNTIME140_1.dll",   true  },
                { L"MSVCP140.dll",          "MSVCP140.dll",         true  },
            };

            bool any_failed = false;
            for (auto & dep : deps) {
                // Check if file exists in engine dir
                std::wstring full = dir + L"\\" + dep.wname;
                bool on_disk = GetFileAttributesW(full.c_str()) != INVALID_FILE_ATTRIBUTES;

                // Try loading (searches exe dir + system PATH)
                HMODULE h = LoadLibraryW(dep.wname);
                if (h) {
                    FreeLibrary(h);
                } else {
                    DWORD err = GetLastError();
                    wchar_t msg_buf[512] = {};
                    FormatMessageW(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                   NULL, err, 0, msg_buf, 512, NULL);
                    // Trim trailing \r\n
                    size_t len = wcslen(msg_buf);
                    while (len > 0 && (msg_buf[len-1] == L'\n' || msg_buf[len-1] == L'\r'))
                        msg_buf[--len] = 0;
                    fprintf(stderr, "[Load]   FAIL: %s — %s (error %lu: %ls)\n",
                            dep.name,
                            on_disk ? "file exists but won't load" : "NOT FOUND in engine dir",
                            (unsigned long) err, msg_buf);
                    any_failed = true;
                }
            }

            // Now try ggml-cuda.dll itself to get its specific error
            HMODULE hcuda = LoadLibraryW(L"ggml-cuda.dll");
            if (hcuda) {
                fprintf(stderr, "[Load]   NOTE: ggml-cuda.dll loads OK now but GGML didn't pick it up.\n");
                fprintf(stderr, "[Load]   This may be a GGML backend registration issue.\n");
                FreeLibrary(hcuda);
            } else {
                DWORD err = GetLastError();
                wchar_t msg_buf[512] = {};
                FormatMessageW(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                               NULL, err, 0, msg_buf, 512, NULL);
                size_t len = wcslen(msg_buf);
                while (len > 0 && (msg_buf[len-1] == L'\n' || msg_buf[len-1] == L'\r'))
                    msg_buf[--len] = 0;
                fprintf(stderr, "[Load]   ggml-cuda.dll load error %lu: %ls\n",
                        (unsigned long) err, msg_buf);
            }

            if (any_failed) {
                fprintf(stderr, "[Load]   Fix: Settings -> Model Manager -> CUDA Runtime -> Download\n");
                fprintf(stderr, "[Load]   Or re-download the CUDA release ZIP and extract all DLLs.\n");
            } else {
                fprintf(stderr, "[Load]   All dependency DLLs loaded OK individually.\n");
                fprintf(stderr, "[Load]   This may be a driver issue. Check: nvidia-smi\n");
                fprintf(stderr, "[Load]   Minimum driver: 570.xx for CUDA 12.8, 580.xx for CUDA 13.x\n");
            }
        } else if (vulkan_dll) {
            // Vulkan build but Vulkan didn't load — different diagnosis
            fprintf(stderr, "[Load] WARNING: ggml-vulkan.dll found but Vulkan backend did not load.\n");
            fprintf(stderr, "[Load]   Check that your GPU drivers include Vulkan support.\n");
        }
    }
#elif defined(__linux__)
    // Same idea as the Windows diagnosis above, for the ROCm build.
    //
    // The ROCm archive deliberately does NOT bundle the ROCm runtime: rocBLAS
    // alone unpacks to ~3.9 GB and hipBLASLt to ~2.7 GB, nearly all of it
    // per-architecture Tensile kernels. So "user has not installed ROCm" is the
    // EXPECTED first-run failure here, not an exotic one, and silently running
    // on CPU is the worst possible way to report it.
    if (best_is_cpu) {
        std::string dir;
        char        exe_path[4096];
        ssize_t     n = readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
        if (n > 0) {
            exe_path[n] = '\0';
            dir         = exe_path;
            auto pos    = dir.find_last_of('/');
            dir         = (pos == std::string::npos) ? std::string(".") : dir.substr(0, pos);
        }

        const std::string hip_so = dir + "/libggml-hip.so";
        if (!dir.empty() && access(hip_so.c_str(), F_OK) == 0) {
            fprintf(stderr, "[Load] WARNING: libggml-hip.so found but the HIP backend did not load.\n");
            fprintf(stderr, "[Load]   Diagnosing the ROCm runtime...\n");

            // Each entry is one library with the sonames worth trying, newest
            // first. Sonames move between ROCm releases, so a miss on the
            // versioned name is not conclusive on its own — hence the fallback
            // to the unversioned name a -dev package would provide.
            struct SoCheck { const char * name; const char * candidates[3]; };
            const SoCheck deps[] = {
                { "HIP runtime",   { "libamdhip64.so.6",      "libamdhip64.so",      nullptr } },
                { "rocBLAS",       { "librocblas.so.4",       "librocblas.so",       nullptr } },
                { "hipBLAS",       { "libhipblas.so.2",       "libhipblas.so",       nullptr } },
                { "hipBLASLt",     { "libhipblaslt.so.0",     "libhipblaslt.so",     nullptr } },
                { "ROCr runtime",  { "libhsa-runtime64.so.1", "libhsa-runtime64.so", nullptr } },
                { "code object mgr", { "libamd_comgr.so.3",   "libamd_comgr.so",     nullptr } },
            };

            bool any_missing = false;
            for (const auto & dep : deps) {
                void *       h    = nullptr;
                const char * used = nullptr;
                for (int i = 0; i < 3 && dep.candidates[i]; i++) {
                    h = dlopen(dep.candidates[i], RTLD_LAZY | RTLD_LOCAL);
                    if (h) {
                        used = dep.candidates[i];
                        break;
                    }
                }
                if (h) {
                    fprintf(stderr, "[Load]   ok:   %s (%s)\n", dep.name, used);
                    dlclose(h);
                } else {
                    // dlerror() CLEARS the error, so it gets read exactly once.
                    const char * err = dlerror();
                    fprintf(stderr, "[Load]   FAIL: %s — %s not found (%s)\n",
                            dep.name, dep.candidates[0], err ? err : "no error reported");
                    any_missing = true;
                }
            }

            if (any_missing) {
                fprintf(stderr, "[Load]   The ROCm runtime is not installed, or not on the loader path.\n");
                fprintf(stderr, "[Load]   HOT-Step does not ship it: rocBLAS's kernel libraries alone are\n");
                fprintf(stderr, "[Load]   several GB, and AMD's packages track your kernel driver.\n");
                fprintf(stderr, "[Load]   Install it from AMD: https://rocm.docs.amd.com/projects/install-on-linux/en/latest/\n");
                fprintf(stderr, "[Load]   Ubuntu/Debian:  sudo apt install rocm-hip-runtime\n");
                fprintf(stderr, "[Load]   Fedora/RHEL:    sudo dnf install rocm-hip\n");
                fprintf(stderr, "[Load]   Arch:           sudo pacman -S rocm-hip-runtime\n");
                fprintf(stderr, "[Load]   Already installed elsewhere? Point the loader at it:\n");
                fprintf(stderr, "[Load]     export LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH\n");
            } else {
                void * h = dlopen(hip_so.c_str(), RTLD_LAZY | RTLD_LOCAL);
                if (h) {
                    fprintf(stderr, "[Load]   Every ROCm library loads, and so does libggml-hip.so.\n");
                    fprintf(stderr, "[Load]   GGML still found no HIP device — check that your GPU is\n");
                    fprintf(stderr, "[Load]   supported and visible: rocminfo | grep gfx\n");
                    fprintf(stderr, "[Load]   A GPU whose gfx arch this build does not target falls back to CPU.\n");
                    dlclose(h);
                } else {
                    const char * err = dlerror();
                    fprintf(stderr, "[Load]   libggml-hip.so itself will not load: %s\n",
                            err ? err : "no error reported");
                }
            }
        }
    }
#endif

    fprintf(stderr, "[Load] %s backend: %s (CPU threads: %d)\n", label, ggml_backend_name(bp.backend), n_threads);

    g_backend_cache    = bp;
    g_backend_refs     = 1;
    g_backend_poisoned = false;  // a fresh backend carries no error state
    return bp;
}

// Release a backend reference. Frees GPU + CPU backends when refcount hits 0.
static void backend_release(ggml_backend_t backend, ggml_backend_t cpu_backend) {
    if (g_backend_refs <= 0) {
        return;
    }
    g_backend_refs--;
    if (g_backend_refs == 0) {
        if (backend && backend != cpu_backend) {
            ggml_backend_free(backend);
        }
        if (cpu_backend) {
            ggml_backend_free(cpu_backend);
        }
        g_backend_cache = {};
    }
}

// Health probe for the shared backend (#242). ggml has no public "is in error"
// query and ggml_backend_synchronize returns void, so synchronize, then run a
// 1-element graph and check its status: a Metal backend left in error state by
// an earlier command buffer failure refuses every new compute. No backend
// cached means nothing to be unhealthy, so that reports healthy.
static bool backend_healthy() {
    if (g_backend_refs <= 0 || !g_backend_cache.backend) {
        return true;
    }
    ggml_backend_t be = g_backend_cache.backend;
    ggml_backend_synchronize(be);
    if (g_backend_poisoned) {
        return false;
    }
    ggml_init_params ip = { ggml_tensor_overhead() * 4 + ggml_graph_overhead_custom(8, false), nullptr, true };
    ggml_context *   ctx = ggml_init(ip);
    if (!ctx) {
        return false;
    }
    ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_tensor * y = ggml_scale(ctx, a, 2.0f);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 8, false);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    bool                  ok  = false;
    if (buf) {
        const float one = 1.0f;
        ggml_backend_tensor_set(a, &one, 0, sizeof(one));
        ok = ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS;
        if (ok) {
            float out = 0.0f;
            ggml_backend_tensor_get(y, &out, 0, sizeof(out));
            ok = out == 2.0f;
        }
        ggml_backend_buffer_free(buf);
    }
    ggml_free(ctx);
    return ok;
}

// Teardown recovery for a poisoned backend (#242). Every resident buffer lives
// on the old backend, so an in-place swap is not possible: unload() must drop
// all of the caller's backend refs, then, if no one else holds one (refs at 0,
// which frees the backend and clears the poison), reload() builds it fresh.
// Shared by the YuE2 job path and engine/tools/backend-health-test.cpp.
enum class BackendRecover { OK, OTHER_HOLDER, RELOAD_FAILED };

template <class Unload, class Reload>
static BackendRecover backend_teardown_recover(Unload && unload, Reload && reload) {
    unload();
    if (g_backend_refs != 0) {
        return BackendRecover::OTHER_HOLDER;
    }
    if (!reload() || !backend_healthy()) {
        return BackendRecover::RELOAD_FAILED;
    }
    return BackendRecover::OK;
}

// A second backend instance on the same device as the shared one: its own
// stream, pool and handles, so a graph computed on it from another thread
// overlaps the shared backend's work instead of queueing behind it. Buffers
// allocated for the shared backend are usable from it (same device). Not part
// of the refcount; free with ggml_backend_free. nullptr on CPU or before the
// shared backend exists.
static ggml_backend_t backend_init_extra(const char * label) {
    if (g_backend_refs <= 0 || !g_backend_cache.has_gpu) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(g_backend_cache.backend);
    ggml_backend_t     b   = dev ? ggml_backend_dev_init(dev, nullptr) : nullptr;
    if (b) {
        fprintf(stderr, "[Load] %s backend: %s (second instance)\n", label, ggml_backend_name(b));
    }
    return b;
}

// Free and total VRAM on the GPU the shared backend runs on, or would pick
// (GGML_BACKEND, else the first GPU, as backend_init does). Asked through ggml,
// so a ROCm build measures as a CUDA one does without the CUDA runtime headers.
// CUDA, ROCm and MUSA only: the VRAM gates were tuned on cudaMemGetInfo, and
// Vulkan and Metal stay unmeasured as before. False on CPU.
static bool backend_gpu_memory(size_t * free_b, size_t * total_b) {
    static const bool loaded = (ggml_backend_load_all(), true);  // before any backend_init
    (void) loaded;
    ggml_backend_dev_t dev = nullptr;
    if (g_backend_refs > 0 && g_backend_cache.has_gpu) {
        dev = ggml_backend_get_device(g_backend_cache.backend);
    } else if (const char * force = std::getenv("GGML_BACKEND")) {
        dev = ggml_backend_dev_by_name(force);
    } else {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    }
    if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
        return false;
    }
    const char * reg = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
    if (strcmp(reg, "CUDA") != 0 && strcmp(reg, "ROCm") != 0 && strcmp(reg, "MUSA") != 0) {
        return false;
    }
    size_t f = 0, t = 0;
    ggml_backend_dev_memory(dev, &f, &t);
    if (t == 0) {
        return false;  // the query failed (ggml logs why)
    }
    *free_b  = f;
    *total_b = t;
    return true;
}

// Create a scheduler from a backend pair.
// max_nodes: graph size hint (4096 for small models, 8192 for large)
// When a GPU is present, use its host buffer type for the CPU backend.
// Pinned memory lets the scheduler keep more ops on GPU instead of
// falling back to CPU with plain malloc.
// Returns NULL on failure, for callers that must fail a request, not the process.
//
// ggml_backend_sched_new writes through its own callocs without checking them, so
// it cannot fail. It is asked for only once the memory is known to be there: one
// block as large as everything it takes, about 64 tensor headers per graph node
// (60 for split inputs, the rest covers its index arrays and the graph).
static void * (*volatile backend_host_alloc)(size_t) = malloc;  // tests replace it; volatile keeps the check

static ggml_backend_sched_t backend_sched_try_new(BackendPair bp, int max_nodes) {
    const size_t need = (size_t) max_nodes * 64 * ggml_tensor_overhead();
    void *       room = backend_host_alloc(need);
    if (!room) {
        fprintf(stderr, "[Load] ERROR: no host memory for a scheduler (%.0f MB)\n", (double) need / 1048576.0);
        return NULL;
    }
    free(room);

    ggml_backend_t             backends[2] = { bp.backend, bp.cpu_backend };
    ggml_backend_buffer_type_t bufts[2]    = { NULL, NULL };
    int                        n           = (bp.backend == bp.cpu_backend) ? 1 : 2;

    bufts[0] = ggml_backend_get_default_buffer_type(bp.backend);
    if (n == 2) {
        ggml_backend_dev_t         gpu_dev   = ggml_backend_get_device(bp.backend);
        ggml_backend_buffer_type_t host_buft = gpu_dev ? ggml_backend_dev_host_buffer_type(gpu_dev) : NULL;
        bufts[1] = host_buft ? host_buft : ggml_backend_get_default_buffer_type(bp.cpu_backend);
    }

    return ggml_backend_sched_new(backends, bufts, n, max_nodes, false, true);
}

// Same, for model loading: a failure ends the process.
static ggml_backend_sched_t backend_sched_new(BackendPair bp, int max_nodes) {
    ggml_backend_sched_t sched = backend_sched_try_new(bp, max_nodes);
    if (!sched) {
        fprintf(stderr, "[Load] FATAL: failed to create scheduler\n");
        exit(1);
    }
    return sched;
}
