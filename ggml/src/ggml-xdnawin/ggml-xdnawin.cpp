#include "ggml-xdnawin.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-xdnawin-shim.h"
#include "ggml-xdnawin-exec.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cctype>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <string>
#include <system_error>
#include <thread>
#include <type_traits>
#include <vector>

#ifdef __AVX512F__
#include <immintrin.h>
#endif

// clang-cl takes its intrinsics from immintrin.h above: pulling MSVC's intrin.h
// in there shadows them and fails to compile, so ask for it only of cl
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

// The extents of every kernel in an artifact are compile-time template arguments
// (super_gml<4096, 0> style), so the geometry set is fixed by the build that made
// the xclbin / xmlc and cannot be widened at submit time.
#define XDNA_ALIGN         4096
#define XDNA_TILE          32     // tile granularity of the measured 512^3 int16 probe
#define XDNA_RING_SLOTS    1      // the artifact declares one kernel instance per hw_context
#define XDNA_MAX_GEOMS     16
#define XDNA_MIN_TOKENS    128    // per-submission driver tax floor
#define XDNA_MAX_SUBMISSIONS 4096 // a node the ring must service in one graph
                                  // step: tiles * chunks past this is slower
                                  // than the host lanes that already run it
#define XDNA_MAX_PAD_WASTE 4.0    // padded_rows / real_rows ceiling for a plan

// operand encoding and argument order are artifact-coupled
#define XDNA_ARG_W 0
#define XDNA_ARG_X 1
#define XDNA_ARG_Y 2
#define XDNA_W_BYTES 1

// the XDNA1 slots take the PS kernel signature instead (XDNA_ARG_OPCODE ..
// XDNA_ARG_OUT from ggml-xdna-exec.h): the feed is one packed memref and the
// scalars are bound once per slot, so the paths below branch on the engine
#define XDNA_PAGE_SPIN_MS  3000   // ms polling the mapped output page before handing it over; the deepest fold_m=1024 launch lands ~925 ms, so 3 s keeps margin
#define XDNA_READ_ROUNDS      3   // page polls before giving up on a submission
#define XDNA_SPIN_US          500  // us of tight spin before the polls fall back to a sleep

// the unified ingestion artifact (ingest_multi): unlike the gemm slots, which
// read repacked MMUL operands, this core reads one packed feed carrying a packet
// head, the weight container as it stands, the batch's activation grid, one
// scale per token and one byte-sum run per token. the family travels in the
// head, so the host writes a container the artifact has a lane for and applies
// no decode of its own. the extents are the offline builder's and the layout is
// the core's: [ head ][ W rows ][ u8 grid ][ f32 scale ][ i32 sums ]
#define XDNA_ING_HEAD_WORDS  16
#define XDNA_ING_MAGIC    0x584E5055u   // "XNPU": a packet the core cannot read is refused
#define XDNA_ING_SUB        32          // every lane's container block divides this
#define XDNA_ING_GRID       127         // the u8 activation grid's bias

// the universal artifact (fixed75_16chain_universal_kp2_fp32, geom K = KSLICE
// x K_PACK): a launch moves four packets, one per column, and each packet
// carries K_PACK KSLICE-wide k slices. each column's four compute rows share
// the packet but own one quarter of a slice's K, and the chain sums the four
// partials, so no factor folds out of the deferred scales. the packet is
// [16 B head][KPACK x 256 B scales][KPACK x (2048 B W + 4096 B X)]: the head
// names the W format the core unpacks on-core (0 int8, 1 nibbles offset-8,
// 2 E2M1 LUT, 3 2-bit offset-1), the scales are the deferred operand scales
// per slice, one per accumulator tile of 32 words in the engine's tile order
// (4 tokens x 8 outputs), and the output is f32 the core already scaled.
// the fixed74 fallback (geom K = 64, one slice, the 4x folded as 0.25) keeps
// the same packet head and scale layout, so both artifacts share this code
#define XDNA_UNI_VARIANT      4
#define XDNA_UNI_PKT_WORDS    1604
#define XDNA_UNI_PKT_BYTES    6416
#define XDNA_UNI_HEAD_BYTES   16
#define XDNA_UNI_SCALE_WORDS  64
#define XDNA_UNI_W_BYTES      2048
#define XDNA_UNI_X_BYTES      4096
#define XDNA_UNI_OUT_WORDS    2048
#define XDNA_UNI_KSLICE       64     // one packet slice covers this many k: the geom K word is KSLICE * K_PACK
#define XDNA_UNI_KSPLIT       4      // chain rows per column, each owning one quarter of a slice's K
#define XDNA_UNI_COLS         4      // packet columns one launch moves
#define XDNA_UNI_CHAIN        4      // compute rows summed per column
#define XDNA_UNI_RING         4      // feed/output BO sets the inline ring keeps live
#define XDNA_UNI_MAX_KTILES   32     // K packets one launch streams; a wider node splits into k_groups launches
// the fold multiplier cap: M = chunks folded * column groups folded into one
// launch. the shim DMAs read 32-bit BD word-counts, so M runs deeper than this,
// but wall time plateaus at M = 1024 (349 submissions, ~204 s for a 161-token
// prompt): deeper folds trade launches for nothing and only grow the ring BOs
// (COLS * M * pkt_b feed + M * 2048 words out per slot, ~344 MB at M = 1024)
#define XDNA_UNI_MAX_FOLD     1024

// one packet's bytes for a geom slot: K / KSLICE slices, each with its own
// scale block and W/X slab
static size_t xdna_uni_pkt_bytes(int K) {
    const size_t slices = (size_t) (K / XDNA_UNI_KSLICE);
    return XDNA_UNI_HEAD_BYTES + slices * (XDNA_UNI_SCALE_WORDS * 4 + XDNA_UNI_W_BYTES + XDNA_UNI_X_BYTES);
}

using xdna_operand_t = std::conditional<XDNA_W_BYTES == 2, int16_t, int8_t>::type;

// the microsecond breakdown is opt-in: reading the environment once at load
// keeps the hot path free of getenv
static const bool xdna_perf_on = [] {
    const char * v = std::getenv("GGML_XDNA_PERF");
    return v && v[0] == '1';
}();

// step markers are opt-in the same way; stderr is unbuffered, so the last
// marker survives a kill even when the process hangs inside a driver call
static const bool xdna_trace_on = [] {
    const char * v = std::getenv("GGML_XDNA_TRACE");
    return v && v[0] == '1';
}();

static void xdna_trace(const char * fmt, ...) {
    if (!xdna_trace_on) {
        return;
    }
    static const auto t0 = std::chrono::steady_clock::now();
    const long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - t0).count();
    va_list ap;
    va_start(ap, fmt);
    std::fprintf(stderr, "[xdna %lld ms] ", ms);
    std::vfprintf(stderr, fmt, ap);
    std::fputc('\n', stderr);
    va_end(ap);
    std::fflush(stderr);
}

static ggml_guid_t ggml_backend_xdnawin_guid() {
    static ggml_guid guid = { 0x6a, 0x11, 0x9d, 0x53, 0x40, 0x7c, 0x0e, 0x29, 0xb5, 0x48, 0x61, 0x8f, 0xc3, 0x27, 0x9a, 0xe4 };
    return &guid;
}

// process-wide micro-batch policy, set before the first graph is built
static struct ggml_xdna_policy {
    std::vector<int> micro;              // cache-safe row counts from the sweep
    bool   exact_only    = false;        // reject plans that pad rows
    double max_pad_waste = XDNA_MAX_PAD_WASTE;
    int    min_tokens    = XDNA_MIN_TOKENS;
    ggml_xdnawin_mode mode  = GGML_XDNAWIN_MODE_DEVICE;
    int    min_m         = 64;           // soft floors: a node under any of these stays on the CPU
    int    min_n         = 128;
    int    min_k         = 256;
    bool   min_explicit  = false;        // the floors were set on the command line
} xdna_policy;

// the floors the plan gate applies. in device mode the NPU hosts its own buffers
// and serves whatever node it is handed, so an unset floor must not decline a
// node: the default 64/128/256 exists to keep the inline co-processor from
// paying its per-command tax on small nodes, which is not what a standalone
// device is deciding
static inline int xdna_eff_floor(int floor) {
    return xdna_policy.mode == GGML_XDNAWIN_MODE_DEVICE && !xdna_policy.min_explicit
        ? 1 : floor;
}

// one kernel slot of the artifact plus one submission per ring slot
struct ggml_backend_xdnawin_rt_geom {
    struct ggml_xdnawin_geom g;
    void * run[XDNA_RING_SLOTS];
};

// the repacked weight sidecar the universal path stages from: per (k tile,
// output tile) block the tile-packed int8 codes and the per-(8-output x K) band
// scales. the entry hangs off the device rather than off a buffer, because the
// weights are the host's: llama.cpp keeps the layers it does not offload in CPU
// memory and staging must read that memory without moving or re-laying it out
struct ggml_backend_xdnawin_uni_w {
    const ggml_tensor * tensor;
    int64_t expert;                   // stacked MUL_MAT_ID slice packed, 0 for a MUL_MAT tensor
    int ntiles;                       // output tiles of the slot's N
    int ktiles;                       // k tiles of the slot's K
    int blk;                          // codes bytes per block
    int nb;                           // scale slots per block
    std::vector<int8_t> codes;        // ktiles*ntiles blocks, k tile outer
    std::vector<float>  scales;       // ktiles*ntiles*nb band scales
};

struct ggml_backend_xdnawin_device_context {
    std::string name;
    std::string description;
    std::string artifact;
    void * rt;                                        // facade context
    std::vector<ggml_backend_xdnawin_rt_geom> geoms;
    ggml_backend_buffer_type_t buft;
    ggml_backend_t cpu_backend;                         // the host runner a device-mode graph leans on
    void * bo_in[XDNA_RING_SLOTS];
    void * bo_out[XDNA_RING_SLOTS];
    void * bo_in_u[XDNA_UNI_RING];                    // the universal ring's feed BOs
    void * bo_out_u[XDNA_UNI_RING][XDNA_UNI_COLS];    // and its per-slot f32 output BOs
    size_t ring_in_bytes;
    size_t ring_out_bytes;
    std::vector<uint8_t> zeros;                       // staging pad
    uint64_t submits;
    uint64_t rows;
    uint64_t padded_rows;
    uint64_t uni_launches;                          // one-shot launches since the last run-handle refresh
    uint64_t perf_pack_us;                            // activation packing (pack_acts loop)
    uint64_t perf_stage_us;                           // per-launch packet assembly + h2d
    uint64_t perf_exec_us;                            // run_start driver call
    uint64_t perf_read_us;                            // page_ready stamp wait + d2h (total)
    uint64_t perf_page_us;                            // wait phase: stamp spin + command retire
    uint64_t perf_d2h_us;                             // d2h phase: bo_sync FROM_DEVICE (+ stamp retry)
    uint64_t perf_drain_us;                           // output unpack and accumulate walk
    uint64_t perf_sidecar_us;                         // repacked weight sidecar encode
    std::deque<ggml_backend_xdnawin_uni_w> uni;          // repacked weight sidecars
    std::mutex uni_mtx;                               // a lane can reach staging while another builds
};

// tile-packed copy of a weight tensor, kept next to the raw bytes the buffer holds
struct ggml_backend_xdnawin_packed {
    const ggml_tensor * tensor;
    void * bo[XDNA_RING_SLOTS];   // engine 1 writes the acts into the feed, so
                                  // every ring slot owns a copy of it; engine 2's
                                  // feed is read only and keeps one (bo[1] NULL)
};

struct ggml_backend_xdnawin_buffer_context {
    void * rt;
    void * bo;
    void * base;                                      // host view of bo
    std::vector<ggml_backend_xdnawin_packed> packed;
    ggml_backend_xdnawin_device_context * dev;           // the kernel slots that read packed
};

struct ggml_backend_xdnawin_buffer_type_context {
    std::string name;
};

struct ggml_backend_xdnawin_context {
    std::string name;
    ggml_backend_xdnawin_device_context * dev;
};

// the split of one node into submissions, shared by the gate and the compute path
struct xdna_plan {
    int      geom;
    int64_t  chunk;    // rows per submission (the slot's M)
    int64_t  chunks;   // row chunks the node needs
    int64_t  k_tiles;  // reduction tiles: K / slot K, > 1 when the node is wider
    int64_t  n_tiles;  // output tiles: n_out / slot N
};

// live rows of one chunk: the plan's chunks cover the token axis and the
// last one may be partial. staging, submit and read paths all ask this
// same question, so the answer lives in one place
static inline int64_t xdna_chunk_rows(const struct xdna_plan & plan, int64_t n_tok, int64_t c) {
    return std::min(plan.chunk, n_tok - c * plan.chunk);
}

static bool ggml_backend_buffer_is_xdna(ggml_backend_buffer_t buffer);
static bool xdna_make_plan(ggml_backend_xdnawin_device_context * dev, const ggml_tensor * node, struct xdna_plan * plan);
static void xdna_build_uni_w(ggml_backend_xdnawin_uni_w & e, const ggml_tensor * tensor,
                             const void * data, const struct ggml_xdnawin_geom & g);

// ---------------------------------------------------------------------------
// runtime facade: two engines, both resolved by name out of the shared library
// the driver ships, so nothing vendor specific is linked in
// ---------------------------------------------------------------------------

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <setupapi.h>
#ifdef _MSC_VER
// the SEH filter constants and the __try / __except intrinsics
#include <excpt.h>
#endif

// windows.h defines min / max macros that would break std::min further down
#undef min
#undef max
#endif

// the readiness polls sleep 1 ms at a time only once their spin window is over,
// and a 1 ms sleep is only 1 ms wide if the priority clock is asked for that
// granularity: Windows' default is the 15.6 ms scheduler tick, so an unasked
// sleep_for(1ms) rounds up to a whole tick. the pair is refcounted by the OS and
// process wide, so it is issued once per device added and released once per
// device torn down. the SDK only carries these names in its apiset contract
// header, which windows.h does not pull in, so they are declared here
#ifdef _WIN32
// the SDK build path pulls timeapi.h in through the vendor headers, so these
// are only hand declared on the dlopen path, where windows.h is present but
// timeapi.h is not
#ifndef GGML_XDNA_USE_SDK
extern "C" DWORD timeBeginPeriod(DWORD uPeriod);
extern "C" DWORD timeEndPeriod(DWORD uPeriod);
#endif

static std::atomic<bool> xdna_timer_1ms{false};

static void xdna_timer_granularity_begin(void) {
    if (!xdna_timer_1ms.exchange(true)) {
        timeBeginPeriod(1);
    }
}

static void xdna_timer_granularity_end(void) {
    if (xdna_timer_1ms.exchange(false)) {
        timeEndPeriod(1);
    }
}
#else
static void xdna_timer_granularity_begin(void) {}
static void xdna_timer_granularity_end(void) {}
#endif

// dynamic loader: the vendor entry points are looked up at launch. this is what
// lets this tree build with the standard toolchain and no SDK on the link line.
#if defined(GGML_XDNA_HAVE_SDK_XRT) || defined(GGML_XDNA_HAVE_SDK_XAI)
#ifdef _WIN32

static void * xdna_dl_open(const char * lib) {
    return (void *) LoadLibrary(lib);
}

static void * xdna_dl_sym(void * lib, const char * fn) {
    return (void *) GetProcAddress((HMODULE) lib, fn);
}

#else

extern "C" void * dlopen(const char *, int);
extern "C" void * dlsym(void *, const char *);

static void * xdna_dl_open(const char * lib) {
    return dlopen(lib, 2);  // RTLD_NOW
}

static void * xdna_dl_sym(void * lib, const char * fn) {
    return dlsym(lib, fn);
}

#endif

// each engine ships as a shared library beside its driver; the loader tries these
// names in turn, so the link line stays vendor free
// reports which name actually opened, so a caller's trace names the file the
// process loaded and not the first candidate
static void * xdna_dl_load(const char * const * names, size_t n, const char ** out_name) {
    for (size_t i = 0; i < n; ++i) {
        void * lib = xdna_dl_open(names[i]);
        if (lib) {
            if (out_name) {
                *out_name = names[i];
            }
            return lib;
        }
    }
    return NULL;
}

#ifdef GGML_XDNA_HAVE_SDK_XRT
static const char * xdna_rt_xrt[] = { "libxrt_coreutil.so", "xrt_coreutil.dll" };
#endif
#ifdef GGML_XDNA_HAVE_SDK_XAI
static const char * xdna_rt_xai[] = { "libxaie.so", "libxaie.dll", "aie-rt.dll" };
#endif

#endif // at least one engine is compiled in

// ask the operating system which driver layer is up. the answer is cached: the
// driver does not change within a process and the probes touch the device bus and
// sysfs.
#ifdef _WIN32

// the AMD NPUs on the device bus: VEN_1022 is AMD, the DEV part names the
// generation (the same pairs the Linux driver's amdxdna_pci_drv.c matches)
static const char * xdna_hwid_gen1 = "VEN_1022&DEV_1502";  // Phoenix, Hawk Point
static const char * xdna_hwid_gen2 = "VEN_1022&DEV_17F0";  // Strix, Krackan

static int xdna_gen_of_hwid(const std::string & id) {
    if (id.find(xdna_hwid_gen2) != std::string::npos) {
        return 2;
    }
    if (id.find(xdna_hwid_gen1) != std::string::npos) {
        return 1;
    }
    return 0;
}

// SPDRP_HARDWAREID is a wide REG_MULTI_SZ: the first call with a NULL buffer
// reports the size in WCHARs, the second reads it into a buffer that fits
static bool xdna_hwid_of(HDEVINFO devs, SP_DEVINFO_DATA & dev, std::string & id) {
    DWORD type = 0;
    DWORD size = 0;

    SetLastError(0);
    if (!SetupDiGetDeviceRegistryPropertyW(devs, &dev, SPDRP_HARDWAREID, &type, NULL, 0, &size)
        && GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
        return false;
    }
    if (size == 0) {
        return false;
    }

    std::vector<WCHAR> buf(2 * (size + 4));
    SetLastError(0);
    if (!SetupDiGetDeviceRegistryPropertyW(devs, &dev, SPDRP_HARDWAREID, &type,
                                           (PBYTE) buf.data(), (DWORD) (buf.size() * sizeof(WCHAR)), &size)) {
        return false;
    }

    id.clear();
    for (size_t n = 0; n < buf.size() && buf[n]; ++n) {
        id.push_back((char) (unsigned char) (buf[n] & 0xFF));
    }
    return !id.empty();
}

// walk the present device bus and report the newest NPU generation found
static int xdna_scan_device_set(HDEVINFO devs, std::string * model) {
    int gen = 0;

    for (DWORD i = 0;; ++i) {
        SP_DEVINFO_DATA dev;
        dev.cbSize = sizeof(SP_DEVINFO_DATA);

        SetLastError(0);
        if (!SetupDiEnumDeviceInfo(devs, i, &dev)) {
            break;  // the set is exhausted
        }

        std::string id;
        if (!xdna_hwid_of(devs, dev, id)) {
            continue;
        }
        const int hit = xdna_gen_of_hwid(id);
        if (hit > gen) {
            gen = hit;
            if (model) {
                *model = id;
            }
        }
    }
    return gen;
}

int xdna_probe_os_driver(const char ** model) {
    static int cached = 0;
    static std::string cached_model;

    if (cached == 0) {
        const HDEVINFO devs = SetupDiGetClassDevsW(NULL, NULL, NULL, DIGCF_PRESENT | DIGCF_ALLCLASSES);
        if (devs == INVALID_HANDLE_VALUE) {
            cached = -1;
        } else {
            std::string name;
            const int gen = xdna_scan_device_set(devs, &name);
            SetupDiDestroyDeviceInfoList(devs);
            cached = gen ? gen : -1;
            cached_model = name;
        }
    }
    if (model) {
        *model = cached_model.empty() ? NULL : cached_model.c_str();
    }
    return cached < 0 ? 0 : cached;
}

#else

// the generations the OS reports map onto, from the device name the driver
// exposes. the table matches mlir-aie's NPU_MODELS: Phoenix (npu1) is XDNA1, the
// AIE2P parts (Strix, Krackan, ...) are XDNA2. unknown names answer 0 and the
// caller falls back to whichever runtime library loaded.
static int xdna_gen_of_name(const char * name) {
    static const char * xdna1[] = { "npu1", "phoenix" };
    static const char * xdna2[] = { "npu2", "npu4", "npu5", "npu6", "strix", "krackan", "gorgon" };
    char low[64];
    size_t n = 0;
    for (; name && name[n] && n + 1 < sizeof(low); ++n) {
        low[n] = (char) std::tolower((unsigned char) name[n]);
    }
    low[n] = 0;
    for (const char * key : xdna1) {
        if (std::strstr(low, key)) return 1;
    }
    for (const char * key : xdna2) {
        if (std::strstr(low, key)) return 2;
    }
    return 0;
}

// Linux exposes a bound NPU as a DRM accel node plus sysfs attributes (probe.py)
static const char * xdna_sysfs_attr(const char * attr) {
    static std::string cached;
    static bool done = false;
    if (!done) {
        done = true;
        for (int i = 0; i < 8 && cached.empty(); ++i) {
            char path[128];
            std::snprintf(path, sizeof(path), "/sys/class/accel/accel%d/device/%s", i, attr);
            std::ifstream f(path);
            std::string v;
            if (f && std::getline(f, v)) {
                while (!v.empty() && (v.back() == '\r' || v.back() == '\n')) {
                    v.pop_back();
                }
                cached = v;
            }
        }
    }
    return cached.c_str();
}

int xdna_probe_os_driver(const char ** model) {
    static int cached = 0;
    static const char * name = NULL;

    if (cached == 0) {
        const char * vbnv = xdna_sysfs_attr("vbnv");
        const int gen = xdna_gen_of_name(vbnv);
        if (gen) {
            cached = gen;
        } else if (std::ifstream("/sys/module/amdxdna/version").good()) {
            // the amdxdna driver is loaded and bound but the model is not one of
            // the known names: the AIE2P silicon is what ships today
            cached = 2;
        } else {
            cached = -1;
        }
        name = vbnv && *vbnv ? vbnv : NULL;
    }
    if (model) {
        *model = name;
    }
    return cached < 0 ? 0 : cached;
}

#endif

// the wrappers the facade hands out are the handle structs in ggml-xdna-shim.h:
// engine and kind are the first two words so xdna_engine_of and xdna_free can
// read them through the void * the backend holds

// every handle the facade hands out starts with the engine tag
int xdna_engine_of(void * ctx) {
    return ctx ? *(const int *) ctx : 0;
}

// ---------------------------------------------------------------------------
// XDNA1 engine: the XRT user space runtime
// ---------------------------------------------------------------------------

#ifdef GGML_XDNA_HAVE_SDK_XRT

// the dlopen entry points resolved out of xrt_coreutil.dll. the flat C API is
// not usable on the Windows XDNA1 runtime: xrtDeviceLoadXclbinFile and its
// siblings all return -1 and the UUID reads as zero (XDNA1_NOTES section 1).
// The same DLL exports the C++ members those wrappers call, so the engine
// drives those directly. xrt_coreutil.dll is the only library loaded: it
// imports the C runtime and itself, and System32 ships no xrt_core.dll at all.
// The SDK build path links xrt_coreutil.lib and calls the C++ members directly,
// so none of this is compiled in when GGML_XDNA_USE_SDK is set.
#ifndef GGML_XDNA_USE_SDK
struct xdna_xrt_api {
    void * (* device_new)(void *, unsigned int);
    void * (* xclbin_new)(void *, const std::string &);
    void * (* xclbin_get_uuid)(void *, void *);
    void * (* device_register)(void *, void *, const void *);
    void * (* hw_context_new)(void *, void *, void *, unsigned int);
    void * (* kernel_new)(void *, void *, const std::string &);
    int    (* kernel_group_id)(void *, unsigned int);
    void * (* bo_new_dev)(void *, void *, unsigned long long, unsigned int, int);
    void * (* bo_new_ctx)(void *, void *, unsigned long long, unsigned int, int);
    void * (* bo_map)(void *);
    void   (* bo_sync)(void *, int, unsigned long long, unsigned long long);
    void   (* run_set_arg)(void *, unsigned int, const void *);
    void   (* run_set_scalar)(void *, int, const void *, unsigned long long);
    void * (* run_new)(void *, void *);
    void   (* run_start)(void *);
    void   (* run_start_auto)(void *, const unsigned int &);
    void   (* run_update_arg)(void *, unsigned int, const void *);
    int    (* run_wait_for)(void *, const std::chrono::milliseconds &);
    void   (* del_run)(void *);
    void   (* del_kernel)(void *);
    void   (* del_bo)(void *);
    void   (* del_hw_context)(void *);
    void   (* del_device)(void *);
};
#endif // !GGML_XDNA_USE_SDK

// XRT throws out of its ctors (bad_alloc on an overload it cannot serve) and
// faults inside the driver on a wrong guess; neither may cross into ggml
#ifdef _MSC_VER
// the SEH handler also catches what a C++ catch does not: the access violation
// the driver faults once its system wide partition table is spent. the frame
// owns nothing but the callable reference, as MSVC refuses a __try block in a
// frame holding objects that need unwind destructors. the caller keeps its
// handles and releases them itself (see xdna_xrt_abort)
static int xdna_seh_call(const char * label, const std::function<void (void)> & fn) {
    __try {
        fn();
        return 0;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        // 0xC0000005 is the driver's access violation, 0xE06D7363 a C++ throw
        GGML_LOG_WARN("%s: the runtime faulted (%08X)\n", label, (unsigned) GetExceptionCode());
        return 1;
    }
}
#endif

static bool xdna_guarded(const char * label, std::function<void (void)> fn) {
#ifdef _MSC_VER
    // the runtime throws std::exception subclasses out of its ctors and its
    // launch calls: the catch names the reason it gave, while the SEH handler in
    // xdna_seh_call still covers the access violation the driver faults once its
    // system wide partition table is spent
    bool thrown = false;
    const std::function<void (void)> named = [&]() {
        try {
            fn();
        } catch (const std::exception & e) {
            thrown = true;
            GGML_LOG_WARN("%s: the runtime threw: %s\n", label, e.what());
        }
    };
    if (xdna_seh_call(label, named) != 0) {
        return false;
    }
    return !thrown;
#else
    try {
        fn();
        return true;
    } catch (const std::exception & e) {
        GGML_LOG_WARN("%s: %s\n", label, e.what());
    } catch (...) {
        GGML_LOG_WARN("%s: the runtime faulted\n", label);
    }
    return false;
#endif
}

// the exported ctors are MSVC complete object constructors: the object buffer
// is their first argument and the finished object comes back in RAX. the
// buffers stay in the context until it is released; they are never deleted
// separately, as the ctor is free to return an address of its own. the block
// is zeroed: the probes show a dirty buffer leaves the hw_context's uuid
// lookup a different, throwing path in the kernel ctor
#ifndef GGML_XDNA_USE_SDK
static void * xdna_xrt_obj(void) {
    unsigned char * p = (unsigned char *) operator new(4096);
    std::memset(p, 0, 4096);
    return p;
}
#endif // !GGML_XDNA_USE_SDK

#ifndef GGML_XDNA_USE_SDK
static bool xdna_bind_xrt(xdna_xrt_api & f, void * lib) {
    void * sym = NULL;
    bool ok = true;

    // resolve each name and fill the matching member. the members are laid out
    // once here so the call sites below read like the SDK does
#define XDNA_XRT_BIND(name, member, sig) \
    sym = xdna_dl_sym(lib, name); \
    member = sig sym; \
    ok = ok && member

    XDNA_XRT_BIND("??0device@xrt@@QEAA@I@Z", f.device_new, (void * (*)(void *, unsigned int)));
    XDNA_XRT_BIND("??0xclbin@xrt@@QEAA@AEBV?$basic_string@DU?$char_traits@D@std@@V?$allocator@D@2@@std@@@Z", f.xclbin_new, (void * (*)(void *, const std::string &)));
    XDNA_XRT_BIND("?get_uuid@xclbin@xrt@@QEBA?AVuuid@2@XZ", f.xclbin_get_uuid, (void * (*)(void *, void *)));
    XDNA_XRT_BIND("?register_xclbin@device@xrt@@QEAA?AVuuid@2@AEBVxclbin@2@@Z", f.device_register, (void * (*)(void *, void *, const void *)));
    XDNA_XRT_BIND("??0hw_context@xrt@@QEAA@AEBVdevice@1@AEBVuuid@1@W4access_mode@01@@Z", f.hw_context_new, (void * (*)(void *, void *, void *, unsigned int)));
    XDNA_XRT_BIND("??0kernel@xrt@@QEAA@AEBVhw_context@1@AEBV?$basic_string@DU?$char_traits@D@std@@V?$allocator@D@2@@std@@@Z", f.kernel_new, (void * (*)(void *, void *, const std::string &)));
    XDNA_XRT_BIND("?group_id@kernel@xrt@@QEBAHH@Z", f.kernel_group_id, (int (*)(void *, unsigned int)));
    XDNA_XRT_BIND("??0bo@xrt@@QEAA@AEBVdevice@1@_KW4flags@01@I@Z", f.bo_new_dev, (void * (*)(void *, void *, unsigned long long, unsigned int, int)));
    XDNA_XRT_BIND("??0bo@xrt@@QEAA@AEBVhw_context@1@_KW4flags@01@I@Z", f.bo_new_ctx, (void * (*)(void *, void *, unsigned long long, unsigned int, int)));
    XDNA_XRT_BIND("?map@bo@xrt@@QEAAPEAXXZ", f.bo_map, (void * (*)(void *)));
    XDNA_XRT_BIND("?sync@bo@xrt@@QEAAXW4xclBOSyncDirection@@_K1@Z", f.bo_sync, (void (*)(void *, int, unsigned long long, unsigned long long)));
    XDNA_XRT_BIND("?set_arg_at_index@run@xrt@@AEAAXHAEBVbo@2@@Z", f.run_set_arg, (void (*)(void *, unsigned int, const void *)));
    XDNA_XRT_BIND("?set_arg_at_index@run@xrt@@AEAAXHPEBX_K@Z", f.run_set_scalar, (void (*)(void *, int, const void *, unsigned long long)));
    XDNA_XRT_BIND("??0run@xrt@@QEAA@AEBVkernel@1@@Z", f.run_new, (void * (*)(void *, void *)));
    XDNA_XRT_BIND("?start@run@xrt@@QEAAXXZ", f.run_start, (void (*)(void *)));
    // the autostart overload takes xrt::autostart by const reference, a struct
    // holding only "unsigned int iterations": an unsigned int lvalue is
    // layout-compatible, and passing it by value would break the ABI
    XDNA_XRT_BIND("?start@run@xrt@@QEAAXAEBUautostart@2@@Z", f.run_start_auto, (void (*)(void *, const unsigned int &)));
    XDNA_XRT_BIND("?update_arg_at_index@run@xrt@@AEAAXHAEBVbo@2@@Z", f.run_update_arg, (void (*)(void *, unsigned int, const void *)));
    XDNA_XRT_BIND("?wait@run@xrt@@QEBA?AW4ert_cmd_state@@AEBV?$duration@_JU?$ratio@$00$0DOI@@std@@@chrono@std@@@Z", f.run_wait_for, (int (*)(void *, const std::chrono::milliseconds &)));
    XDNA_XRT_BIND("??1run@xrt@@QEAA@XZ", f.del_run, (void (*)(void *)));
    XDNA_XRT_BIND("??1kernel@xrt@@QEAA@XZ", f.del_kernel, (void (*)(void *)));
    XDNA_XRT_BIND("??1bo@xrt@@QEAA@XZ", f.del_bo, (void (*)(void *)));
    XDNA_XRT_BIND("??1hw_context@xrt@@QEAA@XZ", f.del_hw_context, (void (*)(void *)));
    XDNA_XRT_BIND("??1device@xrt@@QEAA@XZ", f.del_device, (void (*)(void *)));

#undef XDNA_XRT_BIND
    return ok;
}
#endif // !GGML_XDNA_USE_SDK


// one device, one xclbin and one hw_context per process: the runtime keeps a
// system wide partition table and a fresh context for every artifact spends
// another partition of it (XDNA1_NOTES section 6). the object buffers the ctors
// were handed stay alive here until the process releases the context
struct xdna_xrt_ctx {
    int engine;
    int kind;                   // 2: device context, so xdna_free can close it
    void * device;
    void * xclbin;
    void * uuid;
    void * hw_context;
    std::string artifact;
    std::vector<uint8_t> insts;               // the PS kernel instruction stream
    std::deque<xdna_bo_rt> instr;             // one instruction BO per run slot
};

// the one context rule for the whole backend: every kernel slot of every path
// here - the gemm slots and the ingestion slots alike - is planned against the
// handle below, so the process spends one partition of the runtime's system wide
// table no matter how many submissions and formats a graph moves through
static xdna_xrt_ctx g_xrt_ctx;
static bool g_xrt_ctx_done = false;

// the registry's destructor releases the backend handles but never destroys the
// devices (ggml-backend-reg.cpp:182), so a process that exits without going
// through ggml_backend_xdnawin_free leaves the hw_context and the device pinned in
// the runtime's system wide partition table (XDNA1_NOTES 6). the hook below runs
// the same teardown that free does, and does nothing once that has emptied the
// device list
static void ggml_xdna_cleanup(void);

// register the hook once: the C runtime caps the atexit list and the hook must
// not run twice. registering it at run time, after this file's statics are
// built, is what puts the hook before their destructors: the device list is
// still alive when the hook runs
static void xdna_atexit_guard(void) {
    static const bool registered = []() {
        std::atexit(ggml_xdna_cleanup);
        return true;
    }();

    GGML_UNUSED(registered);
}

// resolve the XDNA1 runtime once per process
#ifndef GGML_XDNA_USE_SDK
static xdna_xrt_api f_xrt = {};
#endif // !GGML_XDNA_USE_SDK

static bool xdna_xrt_ready(void) {
#ifdef GGML_XDNA_USE_SDK
    // the SDK build path links xrt_coreutil.lib, so the entry points resolve at
    // load time; there is nothing to load or bind at run time
    xdna_atexit_guard();
    return true;
#else
    static bool tried = false;
    static bool ready = false;

    if (!tried) {
        tried = true;
        const char * loaded = NULL;
        void * lib = xdna_dl_load(xdna_rt_xrt, sizeof(xdna_rt_xrt) / sizeof(xdna_rt_xrt[0]), &loaded);
        if (lib) {
            ready = xdna_bind_xrt(f_xrt, lib);
            if (ready) {
                xdna_atexit_guard();
                GGML_LOG_INFO("%s: XDNA1 runtime resolved (%s)\n", __func__, loaded);
            }
        }
    }
    return ready;
#endif
}

// the PS kernel is a fixed interpreter: its program is data next to the
// artifact, unless GGML_XDNA_INSTS names it
static std::string xdna_insts_path(const std::string & artifact) {
    const char * env = std::getenv("GGML_XDNA_INSTS");
    if (env && *env) {
        return env;
    }
    return artifact + ".insts.bin";
}

static std::vector<uint8_t> xdna_read_bytes(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return {};
    }
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// a failed attempt hands back every handle it took: the runtime keeps a system
// wide partition table, so a pinned device or hw_context costs one of its
// partitions for the rest of the process (XDNA1_NOTES section 6). the xclbin
// has no exported destructor (dumpbin shows ??1xclbin is not among the DLL's
// exports), so its handle is all the runtime can be asked to give back
static void xdna_xrt_abort(void * & device, void * & hw_context) {
#ifdef GGML_XDNA_USE_SDK
    if (hw_context) {
        delete (xrt::hw_context *) hw_context;
        hw_context = NULL;
    }
    if (device) {
        delete (xrt::device *) device;
        device = NULL;
    }
#else
    if (hw_context) {
        f_xrt.del_hw_context(hw_context);
        hw_context = NULL;
    }
    if (device) {
        f_xrt.del_device(device);
        device = NULL;
    }
#endif
}

static bool xdna_xrt_context(const char * artifact, void ** out) {
    if (!xdna_xrt_ready()) {
        return false;
    }
    if (g_xrt_ctx_done) {
        if (g_xrt_ctx.artifact == artifact) {
            *out = &g_xrt_ctx;
            return true;
        }
        GGML_LOG_WARN("%s: the XDNA1 context is bound to %s, a second artifact would spend another partition of the runtime table\n",
                      __func__, g_xrt_ctx.artifact.c_str());
        return false;
    }
    // a failed attempt is never retried: the device and the xclbin are settled
    // for the life of the process
    g_xrt_ctx_done = true;

    void * dev = NULL;
    void * xcl = NULL;
    void * uuid = NULL;
    void * ctx = NULL;
    xdna_guarded("device ctor", [&]() {
#ifdef GGML_XDNA_USE_SDK
        dev = new xrt::device(0u);
#else
        dev = f_xrt.device_new(xdna_xrt_obj(), 0u);
#endif
    });
    if (!dev) {
        GGML_LOG_WARN("%s: no XDNA1 device for %s\n", __func__, artifact);
        return false;
    }

    xdna_guarded("xclbin ctor", [&]() {
#ifdef GGML_XDNA_USE_SDK
        xcl = new xrt::xclbin(std::string(artifact));
#else
        xcl = f_xrt.xclbin_new(xdna_xrt_obj(), std::string(artifact));
#endif
    });
    if (!xcl) {
        GGML_LOG_WARN("%s: the xclbin %s did not load\n", __func__, artifact);
        xdna_xrt_abort(dev, ctx);
        return false;
    }

    xdna_guarded("xclbin get_uuid", [&]() {
#ifdef GGML_XDNA_USE_SDK
        uuid = new xrt::uuid(((xrt::xclbin *) xcl)->get_uuid());
#else
        uuid = f_xrt.xclbin_get_uuid(xcl, xdna_xrt_obj());
#endif
    });
    if (!uuid) {
        GGML_LOG_WARN("%s: the xclbin %s has no uuid to bind\n", __func__, artifact);
        xdna_xrt_abort(dev, ctx);
        return false;
    }
    xdna_guarded("device register_xclbin", [&]() {
#ifdef GGML_XDNA_USE_SDK
        ((xrt::device *) dev)->register_xclbin(*((xrt::xclbin *) xcl));
#else
        f_xrt.device_register(dev, uuid, xcl);
#endif
    });

    // access mode 17: 18 and 19 fault inside the driver (XDNA1_NOTES section 1).
    // the SDK access_mode enum documents only 0 and 1, so the runtime-required
    // value is cast through the enum's uint8_t underlying type
    xdna_guarded("hw_context ctor", [&]() {
#ifdef GGML_XDNA_USE_SDK
        ctx = new xrt::hw_context(*((xrt::device *) dev), *((xrt::uuid *) uuid),
                                  static_cast<xrt::hw_context::access_mode>(XDNA_XRT_ACCESS_MODE));
#else
        ctx = f_xrt.hw_context_new(xdna_xrt_obj(), dev, uuid, XDNA_XRT_ACCESS_MODE);
#endif
    });
    if (!ctx) {
        GGML_LOG_WARN("%s: no hw_context for %s\n", __func__, artifact);
        xdna_xrt_abort(dev, ctx);
        return false;
    }

    const std::string insts_path = xdna_insts_path(artifact);
    std::vector<uint8_t> insts = xdna_read_bytes(insts_path);
    if (insts.empty()) {
        GGML_LOG_WARN("%s: no instruction stream for %s (%s, or set GGML_XDNA_INSTS): the PS kernel has no program to run\n",
                      __func__, artifact, insts_path.c_str());
        xdna_xrt_abort(dev, ctx);
        return false;
    }

    g_xrt_ctx.engine     = 1;
    g_xrt_ctx.kind       = 2;
    g_xrt_ctx.device     = dev;
    g_xrt_ctx.xclbin     = xcl;
    g_xrt_ctx.uuid       = uuid;
    g_xrt_ctx.hw_context = ctx;
    g_xrt_ctx.artifact   = artifact;
    g_xrt_ctx.insts      = std::move(insts);
    *out = &g_xrt_ctx;
    return true;
}

// data BOs are HOST_ONLY in group 0 (XDNA1_NOTES section 2)
static bool xdna_xrt_new_bo(void * ctx, size_t size, xdna_bo_rt * out) {
    xdna_xrt_ctx * r = (xdna_xrt_ctx *) ctx;
    if (!r || !r->device) {
        return false;
    }
    void * bo = NULL;
    xdna_guarded("bo ctor", [&]() {
#ifdef GGML_XDNA_USE_SDK
        bo = new xrt::bo(*((xrt::device *) r->device), size, xrt::bo::flags::host_only,
                         (xrt::memory_group) 0);
#else
        bo = f_xrt.bo_new_dev(xdna_xrt_obj(), r->device,
                              (unsigned long long) size, XRT_BO_FLAGS_HOST_ONLY, 0);
#endif
    });
    if (!bo) {
        return false;
    }
    out->engine   = 1;
    out->kind     = 0;
    out->handle   = bo;
    out->host     = NULL;
    out->dev_addr = 0;
    out->size     = size;
    out->stamp    = 0;

    // a faulted map leaves the partition behind unless the handle is released
    xdna_guarded("bo map", [&]() {
#ifdef GGML_XDNA_USE_SDK
        out->host = ((xrt::bo *) bo)->map();
#else
        out->host = f_xrt.bo_map(bo);
#endif
    });
    if (!out->host) {
        GGML_LOG_WARN("%s: XDNA1 bo_map faulted, releasing the BO\n", __func__);
#ifdef GGML_XDNA_USE_SDK
        delete (xrt::bo *) bo;
#else
        f_xrt.del_bo(bo);
#endif
        return false;
    }
    return true;
}

// the Windows amdxdna XRT DLL has not implemented auto-restart counters: its
// string table carries "Support for auto restart counters have not been
// implemented" (XDNA1_NOTES 82), so a counted launch answers "function not
// supported" and leaves the command allocation behind that kernel instance
// answering "bad command state, can't launch" for every later start. the queue
// stays off by default; GGML_XDNA_AUTOSTART=1 opts a debug build back in
static bool xdna_xrt_autostart_ok(void) {
    static const bool on = []() {
        const char * env = std::getenv("GGML_XDNA_AUTOSTART");
        return env && env[0] == '1';
    }();
    return on;
}

// the slot owns the kernel, the run, the instruction BO and the scalars: all of
// that is bound once, so a submission costs one bind plus one start
static bool xdna_xrt_new_run(void * ctx, const char * fn, xdna_run_rt * out) {
    xdna_xrt_ctx * r = (xdna_xrt_ctx *) ctx;
    if (!r || !r->hw_context || r->insts.empty()) {
        return false;
    }
#ifdef GGML_XDNA_USE_SDK
    xrt::kernel * k = NULL;
    xdna_guarded("kernel ctor", [&]() {
        k = new xrt::kernel(*((xrt::hw_context *) r->hw_context), std::string(fn));
    });
    if (!k) {
        return false;
    }

    // the instruction BO lives in the kernel's own memory group (group 1, SRAM)
    // and needs the hw_context ctor: the device overload throws bad_alloc there
    const int gid = k->group_id(XDNA_ARG_INSTR) & 0xffff;
    if (gid == 0 || gid == 0xffff) {
        GGML_LOG_WARN("%s: kernel %s has no memory group for its instruction BO\n", __func__, fn);
        delete k;
        return false;
    }
    xrt::bo * bi = NULL;
    xdna_guarded("instr bo ctor", [&]() {
        bi = new xrt::bo(*((xrt::hw_context *) r->hw_context), r->insts.size(),
                         xrt::bo::flags::cacheable, (xrt::memory_group) gid);
    });
    if (!bi) {
        delete k;
        return false;
    }

    r->instr.emplace_back();
    xdna_bo_rt & bi_rt = r->instr.back();
    bi_rt.engine = 1;
    bi_rt.kind   = 0;
    bi_rt.handle = bi;
    xdna_guarded("instr bo map", [&]() { bi_rt.host = bi->map(); });
    bi_rt.size   = r->insts.size();
    bi_rt.stamp  = 0;
    if (!bi_rt.host) {
        delete bi;
        delete k;
        r->instr.pop_back();
        return false;
    }
    std::memcpy(bi_rt.host, r->insts.data(), r->insts.size());
    bi->sync(XCL_BO_SYNC_BO_TO_DEVICE, r->insts.size(), 0);

    xrt::run * run = NULL;
    xdna_guarded("run ctor", [&]() { run = new xrt::run(*k); });
    if (!run) {
        delete bi;
        delete k;
        r->instr.pop_back();
        return false;
    }

    // the scalars the PS kernel takes have no BO of their own: the SDK binds
    // their bytes once per slot (XDNA1_NOTES section 3)
    const uint64_t opcode = 3;
    const uint32_t ninstr = (uint32_t) r->insts.size();
    xdna_guarded("bind opcode", [&]() { run->set_arg(XDNA_ARG_OPCODE, opcode); });
    xdna_guarded("bind ninstr", [&]() { run->set_arg(XDNA_ARG_NINSTR, ninstr); });

    out->engine = 1;
    out->kind   = 1;
    out->handle = run;
    out->aux    = k;
    out->budget = 0;
    out->used   = 0;
    out->queued = xdna_xrt_autostart_ok() ? 0 : -1;
    std::memset(out->fn, 0, sizeof(out->fn));
    std::snprintf(out->fn, sizeof(out->fn), "%s", fn);
    out->args.assign(XDNA_ARG_OUT + 1, NULL);
    out->args[XDNA_ARG_INSTR] = &bi_rt;
    return true;
#else
    xrtKernelHandle k = NULL;
    xdna_guarded("kernel ctor", [&]() {
        k = (xrtKernelHandle) f_xrt.kernel_new(xdna_xrt_obj(), r->hw_context, std::string(fn));
    });
    if (!k) {
        return false;
    }

    // the instruction BO lives in the kernel's own memory group (group 1, SRAM)
    // and needs the hw_context ctor: the device overload throws bad_alloc there
    const int gid = f_xrt.kernel_group_id(k, XDNA_ARG_INSTR) & 0xffff;
    if (gid == 0 || gid == 0xffff) {
        GGML_LOG_WARN("%s: kernel %s has no memory group for its instruction BO\n", __func__, fn);
        f_xrt.del_kernel(k);
        return false;
    }
    xrtBufferHandle bi = NULL;
    xdna_guarded("instr bo ctor", [&]() {
        bi = (xrtBufferHandle) f_xrt.bo_new_ctx(xdna_xrt_obj(), r->hw_context,
                                                (unsigned long long) r->insts.size(), XRT_BO_FLAGS_CACHEABLE, gid);
    });
    if (!bi) {
        f_xrt.del_kernel(k);
        return false;
    }

    r->instr.emplace_back();
    xdna_bo_rt & bi_rt = r->instr.back();
    bi_rt.engine = 1;
    bi_rt.kind   = 0;
    bi_rt.handle = bi;
    xdna_guarded("instr bo map", [&]() { bi_rt.host = f_xrt.bo_map(bi); });
    bi_rt.size   = r->insts.size();
    bi_rt.stamp  = 0;
    if (!bi_rt.host) {
        f_xrt.del_bo(bi);
        f_xrt.del_kernel(k);
        r->instr.pop_back();
        return false;
    }
    std::memcpy(bi_rt.host, r->insts.data(), r->insts.size());
    f_xrt.bo_sync(bi, 0, (unsigned long long) r->insts.size(), 0ull);

    xrtRunHandle run = NULL;
    xdna_guarded("run ctor", [&]() { run = (xrtRunHandle) f_xrt.run_new(xdna_xrt_obj(), k); });
    if (!run) {
        f_xrt.del_bo(bi);
        f_xrt.del_kernel(k);
        r->instr.pop_back();
        return false;
    }

    // the scalars the PS kernel takes have no BO of their own: the exported
    // scalar overload binds their bytes once per slot (XDNA1_NOTES section 3)
    const uint64_t opcode = 3;
    const uint32_t ninstr = (uint32_t) r->insts.size();
    xdna_guarded("bind opcode", [&]() { f_xrt.run_set_scalar(run, XDNA_ARG_OPCODE, &opcode, sizeof(opcode)); });
    xdna_guarded("bind ninstr", [&]() { f_xrt.run_set_scalar(run, XDNA_ARG_NINSTR, &ninstr, sizeof(ninstr)); });

    out->engine = 1;
    out->kind   = 1;
    out->handle = run;
    out->aux    = k;
    out->budget = 0;
    out->used   = 0;
    out->queued = xdna_xrt_autostart_ok() ? 0 : -1;
    std::memset(out->fn, 0, sizeof(out->fn));
    std::snprintf(out->fn, sizeof(out->fn), "%s", fn);
    out->args.assign(XDNA_ARG_OUT + 1, NULL);
    out->args[XDNA_ARG_INSTR] = &bi_rt;
    return true;
#endif
}

// the universal artifact streams one packet per column in a launch. a node
// wider than the slot's K needs k_tiles K packets per column, so the host
// rewrites the BD word-counts and the feed address patches in the instruction
// stream: the byte length never changes, only the counts the shim DMAs read.
// the offsets are the txn2mlir decode of the fixed76 sidecar (XDNA1_NOTES):
// four feed blockwrites at 0x20 + c*0x94, each carrying its address_patch
// arg_plus at +0x48, and four out blockwrites at 0x270 + c*0x94
#define XDNA_INSTS_FEED_BD   0x20
#define XDNA_INSTS_BD_STEP   0x94
#define XDNA_INSTS_FEED_AP   0x48
#define XDNA_INSTS_OUT_BD    0x270

static void xdna_patch_word(std::vector<uint8_t> & insts, size_t off, uint32_t mul) {
    if (off + sizeof(uint32_t) > insts.size()) {
        return;
    }
    uint32_t v;
    std::memcpy(&v, insts.data() + off, sizeof(v));
    v *= mul;
    std::memcpy(insts.data() + off, &v, sizeof(v));
}

// the patched stream for a folded launch of M packets per column: every feed
// and out BD word-count and every feed address patch scales by M, so one launch
// moves M contiguous packets per column. M = k_tiles reproduces the base
// per-column-group stream; M = chunks * k_tiles folds the whole chunk walk into
// one launch. M 1 is the base stream untouched. the byte length never changes:
// only the counts the shim DMAs read, so the 1264 B instr BO stays valid
static std::vector<uint8_t> xdna_patch_insts_fold(const std::vector<uint8_t> & base, int M) {
    std::vector<uint8_t> out = base;
    if (M <= 1) {
        return out;
    }
    const uint32_t m = (uint32_t) M;
    for (int c = 0; c < XDNA_UNI_COLS; ++c) {
        const size_t bd = XDNA_INSTS_FEED_BD + (size_t) c * XDNA_INSTS_BD_STEP;
        xdna_patch_word(out, bd, m);                           // feed BD word-count
        if (c > 0) {
            xdna_patch_word(out, bd + XDNA_INSTS_FEED_AP, m);  // feed arg_plus
        }
        xdna_patch_word(out, XDNA_INSTS_OUT_BD + (size_t) c * XDNA_INSTS_BD_STEP, m); // out BD word-count
    }
    return out;
}

// the patched stream for each fold multiplier seen, cached: a node's fold
// multiplier is fixed for a launch shape, so each distinct value is patched
// once per process
static std::unordered_map<int, std::vector<uint8_t>> g_insts_cache;

// point the run's instruction BO at the stream for a fold multiplier M. the BO
// is bound at run ctor and its contents are what the shim DMAs read at launch,
// so a launch with a different M rewrites the page and re-syncs it. re-syncing
// while a command is in flight blocks on the driver's sync object (XDNA1_NOTES),
// so a live auto-restart queue is refused: the caller only reaches this between
// launches, where the previous launch's submissions have all retired
static int xdna_xrt_set_fold(xdna_run_rt * run, int M) {
    if (!run || !run->handle) {
        return -1;
    }
    xdna_bo_rt * bi = (xdna_bo_rt *) run->args[XDNA_ARG_INSTR];
    if (!bi || !bi->handle || !bi->host) {
        return -1;
    }
    auto it = g_insts_cache.find(M);
    if (it == g_insts_cache.end()) {
        it = g_insts_cache.emplace(M, xdna_patch_insts_fold(g_xrt_ctx.insts, M)).first;
    }
    const std::vector<uint8_t> & insts = it->second;
    if (insts.size() != bi->size) {
        return -1;
    }
    if (std::memcmp(bi->host, insts.data(), insts.size()) == 0) {
        return 0;
    }
    // a re-sync blocks on the driver's sync object while a command is in
    // flight, so a live auto-restart queue is refused: the caller only reaches
    // a changed M between launches, where the previous submissions retired
    if (run->queued == 1 && run->used > 0 && run->used < run->budget) {
        return -1;
    }
    xdna_trace("set_fold %p: repoint instr BO to fold M %d", (void *) run->handle, M);
    std::memcpy(bi->host, insts.data(), insts.size());
#ifdef GGML_XDNA_USE_SDK
    xdna_guarded("instr bo resync", [&]() { ((xrt::bo *) bi->handle)->sync(XCL_BO_SYNC_BO_TO_DEVICE, insts.size(), 0); });
    const uint32_t ninstr = (uint32_t) insts.size();
    xdna_guarded("bind ninstr", [&]() { ((xrt::run *) run->handle)->set_arg(XDNA_ARG_NINSTR, ninstr); });
#else
    xdna_guarded("instr bo resync", [&]() { f_xrt.bo_sync(bi->handle, 0, (unsigned long long) insts.size(), 0ull); });
    const uint32_t ninstr = (uint32_t) insts.size();
    xdna_guarded("bind ninstr", [&]() { f_xrt.run_set_scalar(run->handle, XDNA_ARG_NINSTR, &ninstr, sizeof(ninstr)); });
#endif
    return 0;
}

// the host view bo_map hands out is the staging page: fill it, then push it
static void xdna_xrt_h2d(const xdna_bo_rt * bo, const void * src, size_t off, size_t size) {
    if (!bo->handle || !bo->host) {
        return;
    }
    std::memcpy((char *) bo->host + off, src, size);
#ifdef GGML_XDNA_USE_SDK
    xdna_guarded("bo h2d", [&]() { ((xrt::bo *) bo->handle)->sync(XCL_BO_SYNC_BO_TO_DEVICE, size, off); });
#else
    xdna_guarded("bo h2d", [&]() { f_xrt.bo_sync(bo->handle, 0, (unsigned long long) size, (unsigned long long) off); });
#endif
}

// the window the stamp rule watches: the bounded prefix the host set for this
// submission, or the whole BO when nothing was bounded
static inline size_t xdna_bo_span(const xdna_bo_rt * bo) {
    return bo->observed && bo->observed < bo->size ? bo->observed : bo->size;
}

// the shim's DMAs retire after the run reports COMPLETED (XDNA1_NOTES section
// 3), so a stamped output is only final once no word carries the stamp again
static bool xdna_stamp_left(const void * p, size_t size) {
    const uint32_t * w = (const uint32_t *) p;
    for (size_t j = 0; j < size / 4; ++j) {
        if (w[j] == XDNA_OUT_STAMP) {
            return true;
        }
    }
    return false;
}

// both readiness polls below miss on their first look rather than on their first
// sleep: the output DMA lands some time after the enqueue and the command retires
// a hair after the DMA, so what the polls wait for is microseconds to low
// milliseconds - never a whole scheduler tick. sleeping is what turns that wait
// into a stall: sleep_for(1ms) rounds up to the 15.6 ms Windows tick, which was
// the bulk of the measured submit/wait. the polls spin on pause inside the first
// XDNA_SPIN_US of their own clock (pause is one cycle of the decode pipe, so the
// page scan stays cheap) and only past that window, the slow path of a stalled
// device, do they hand the thread back to the OS
static void xdna_pause(void) {
#if defined(__AVX512F__) || (defined(_MSC_VER) && !defined(__clang__))
    _mm_pause();
#endif
}

static void xdna_spin_or_sleep(const std::chrono::steady_clock::time_point & t0) {
    if (std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t0).count() < XDNA_SPIN_US) {
        xdna_pause();
        return;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

// poll the mapped page an output BO backs until the kernel's output DMA has
// replaced the stamp. the page is the sysmem the runtime DMAs into, so the stamp
// going away is the hardware's own readiness signal and no handle is touched:
// retiring a run is what closes its queue, and a closed queue never starts again
static bool xdna_page_ready(const xdna_bo_rt * bo, size_t off, size_t size, int ms) {
    if (!bo->stamp || !bo->host) {
        return true;
    }
    const volatile uint32_t * w = (const volatile uint32_t *) ((uint8_t *) bo->host + off);
    const size_t words = size / 4;
    const auto t0 = std::chrono::steady_clock::now();

    for (;;) {
        bool left = false;
        for (size_t j = 0; j < words; ++j) {
            if (w[j] == XDNA_OUT_STAMP) {
                left = true;
                break;
            }
        }
        if (!left) {
            return true;
        }
        if (std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count() >= ms) {
            return false;
        }
        xdna_spin_or_sleep(t0);
    }
}

// hand one BO's bytes home. the sync moves the page over, then the mapped page
// is polled until the shim's output DMA has replaced the stamp: COMPLETED alone
// does not mean the result is home (XDNA1_NOTES section 3)
static void xdna_xrt_d2h(const xdna_bo_rt * bo, void * dst, size_t off, size_t size) {
    if (!bo->handle || !bo->host) {
        return;
    }
    for (int round = 0;;) {
        const auto t_bs = std::chrono::steady_clock::now();
#ifdef GGML_XDNA_USE_SDK
        xdna_guarded("bo d2h", [&]() { ((xrt::bo *) bo->handle)->sync(XCL_BO_SYNC_BO_FROM_DEVICE, size, off); });
#else
        xdna_guarded("bo d2h", [&]() { f_xrt.bo_sync(bo->handle, 1, (unsigned long long) size, (unsigned long long) off); });
#endif
        xdna_trace("d2h %p: bo_sync %lld ms round %d size %zu", (void *) bo,
                   (long long) std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::steady_clock::now() - t_bs).count(), round, size);
        std::memcpy(dst, (char *) bo->host + off, size);
        if (!bo->stamp || !xdna_stamp_left(dst, size)) {
            return;
        }
        if (!xdna_page_ready(bo, off, size, XDNA_PAGE_SPIN_MS)) {
            if (++round >= XDNA_READ_ROUNDS) {
                GGML_LOG_WARN("%s: the output still carries the stamp after %d polls\n", __func__, round);
                return;
            }
        }
    }
}

// a launch the runtime rejects (a kernel that carries no auto-restart counters)
// leaves the command allocation that handle sits on unable to relaunch: "bad
// command state, can't launch" is what every later start answers, and a run
// rebuilt on the same kernel answers it too. the slot rebuilds the kernel with
// the run, which is the sequence the probe ran end to end (XDNA1_NOTES 3)
static int xdna_xrt_rearm(xdna_run_rt * run) {
    if (!run->aux || !g_xrt_ctx.hw_context || run->fn[0] == '\0') {
        return -1;
    }
#ifdef GGML_XDNA_USE_SDK
    if (run->handle) {
        delete (xrt::run *) run->handle;
        run->handle = NULL;
    }
    delete (xrt::kernel *) run->aux;
    run->aux = NULL;

    xrt::kernel * k = NULL;
    xdna_guarded("kernel rector", [&]() {
        k = new xrt::kernel(*((xrt::hw_context *) g_xrt_ctx.hw_context), std::string(run->fn));
    });
    if (!k) {
        return -1;
    }
    run->aux = k;

    xrt::run * h = NULL;
    xdna_guarded("run rector", [&]() { h = new xrt::run(*k); });
    if (!h) {
        delete k;
        run->aux = NULL;
        return -1;
    }
    run->handle = h;

    // a fresh handle carries no bindings: the slot's BOs and its two scalars
    // have to be re-applied before the handle can take a launch
    const xdna_bo_rt * bi = (const xdna_bo_rt *) run->args[XDNA_ARG_INSTR];
    const uint64_t opcode = 3;
    const uint32_t ninstr = (uint32_t) (bi ? bi->size : 0);
    xdna_guarded("bind opcode", [&]() { h->set_arg(XDNA_ARG_OPCODE, opcode); });
    xdna_guarded("bind ninstr", [&]() { h->set_arg(XDNA_ARG_NINSTR, ninstr); });
    for (size_t i = 0; i < run->args.size(); ++i) {
        xdna_bo_rt * bo = (xdna_bo_rt *) run->args[i];
        if (bo && bo->handle) {
            h->set_arg((unsigned) i, *((xrt::bo *) bo->handle));
        }
    }
    return 0;
#else
    if (run->handle) {
        f_xrt.del_run(run->handle);
        run->handle = NULL;
    }
    f_xrt.del_kernel(run->aux);
    run->aux = NULL;

    xrtKernelHandle k = NULL;
    xdna_guarded("kernel rector", [&]() {
        k = (xrtKernelHandle) f_xrt.kernel_new(xdna_xrt_obj(), g_xrt_ctx.hw_context, std::string(run->fn));
    });
    if (!k) {
        return -1;
    }
    run->aux = k;

    xrtRunHandle h = NULL;
    xdna_guarded("run rector", [&]() { h = (xrtRunHandle) f_xrt.run_new(xdna_xrt_obj(), k); });
    if (!h) {
        f_xrt.del_kernel(run->aux);
        run->aux = NULL;
        return -1;
    }
    run->handle = h;

    // a fresh handle carries no bindings: the slot's BOs and its two scalars
    // have to be re-applied before the handle can take a launch
    const xdna_bo_rt * bi = (const xdna_bo_rt *) run->args[XDNA_ARG_INSTR];
    const uint64_t opcode = 3;
    const uint32_t ninstr = (uint32_t) (bi ? bi->size : 0);
    xdna_guarded("bind opcode", [&]() { f_xrt.run_set_scalar(run->handle, XDNA_ARG_OPCODE, &opcode, sizeof(opcode)); });
    xdna_guarded("bind ninstr", [&]() { f_xrt.run_set_scalar(run->handle, XDNA_ARG_NINSTR, &ninstr, sizeof(ninstr)); });
    for (size_t i = 0; i < run->args.size(); ++i) {
        xdna_bo_rt * bo = (xdna_bo_rt *) run->args[i];
        if (bo && bo->handle) {
            f_xrt.run_set_arg(run->handle, (unsigned) i, bo->handle);
        }
    }
    return 0;
#endif
}

// stamp the output, re-point the slot's BOs and enqueue. the slot's handles are
// immutable: a submission creates and frees nothing, it only moves the base
// addresses the shim DMAs read. set_arg is the non-blocking bind, so it is what
// the one-shot path uses for every launch; update_arg is only legal on a live
// auto-restart queue, where the runtime services it. calling update_arg while
// a command is still in flight blocks on the queue (it waits on the driver's
// synchronization object), so it must never appear on the one-shot hot path
static int xdna_xrt_exec(xdna_run_rt * run) {
    if (!run->handle) {
        return -1;
    }
    const bool live = run->queued == 1 && run->used > 0 && run->used < run->budget;
    xdna_trace("exec %p: queued %d used %d budget %d -> %s", (void *) run, run->queued, run->used, run->budget,
               live ? "update_arg" : ((run->queued == 0 && run->budget > 1) ? "autostart" : "one-shot"));

    for (size_t i = 0; i < run->args.size(); ++i) {
        xdna_bo_rt * bo = (xdna_bo_rt *) run->args[i];
        if (!bo || !bo->handle) {
            continue;
        }
        if (bo->stamp && bo->host) {
            // stamp only the window this submission will fill: an output BO
            // reserved for more k_tiles than this launch writes keeps its tail
            // unstamped, so a later whole-BO poll still sees no stamp
            const size_t span = xdna_bo_span(bo);
            uint32_t * w = (uint32_t *) bo->host;
            for (size_t j = 0; j < span / 4; ++j) {
                w[j] = XDNA_OUT_STAMP;
            }
#ifdef GGML_XDNA_USE_SDK
            ((xrt::bo *) bo->handle)->sync(XCL_BO_SYNC_BO_TO_DEVICE, span, 0);
#else
            f_xrt.bo_sync(bo->handle, 0, (unsigned long long) span, 0ull);
#endif
        }
        if (live) {
#ifdef GGML_XDNA_USE_SDK
            ((xrt::run *) run->handle)->update_arg((unsigned) i, *((xrt::bo *) bo->handle));
#else
            f_xrt.run_update_arg(run->handle, (unsigned) i, bo->handle);
#endif
        } else {
#ifdef GGML_XDNA_USE_SDK
            ((xrt::run *) run->handle)->set_arg((unsigned) i, *((xrt::bo *) bo->handle));
#else
            f_xrt.run_set_arg(run->handle, (unsigned) i, bo->handle);
#endif
        }
    }

    if (live) {
        ++run->used;
        return 0;
    }

    // the counted auto-restart queue is tried once per slot: it is the only
    // launch that keeps the looping core alive between submissions
    if (run->queued == 0 && run->budget > 1) {
        unsigned int iters = (unsigned int) (run->budget - run->used);
#ifdef GGML_XDNA_USE_SDK
        if (xdna_guarded("run autostart", [&]() { ((xrt::run *) run->handle)->start(xrt::autostart{ iters }); })) {
#else
        if (xdna_guarded("run autostart", [&]() { f_xrt.run_start_auto(run->handle, iters); })) {
#endif
            run->queued = 1;
            ++run->used;
            return 0;
        }
        run->queued = -1;
        const void * stale = run->handle;
        if (xdna_xrt_rearm(run) != 0) {
            GGML_LOG_WARN("%s: the slot could not rebuild its handle\n", __func__);
            return -1;
        }
        GGML_LOG_WARN("%s: the slot rebuilt its handle %p -> %p\n", __func__, stale, run->handle);
    }

    // one-shot enqueue on the same handle, the parameters already moved
    int started = -1;
    const auto t_rs = std::chrono::steady_clock::now();
#ifdef GGML_XDNA_USE_SDK
    xdna_guarded("run start", [&]() { ((xrt::run *) run->handle)->start(); started = 0; });
#else
    xdna_guarded("run start", [&]() { f_xrt.run_start(run->handle); started = 0; });
#endif
    xdna_trace("exec %p: run_start %lld ms -> %d", (void *) run,
               (long long) std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now() - t_rs).count(), started);
    if (started == 0) {
        ++run->used;
    }
    return started;
}

// a live auto-restart queue has nothing to retire yet: the iteration is still
// running and the stamp rule in the read is what says the result landed. for
// every other submission the host waits on the mapped output page itself: the
// shim's output DMA overwrites the stamp the moment the result is home, so the
// volatile spin on that page is the hardware's own readiness signal and costs
// no driver call. the zero-timeout poll that follows only asks the runtime to
// retire the command so the same immutable handle can take the next one
static int xdna_xrt_wait(xdna_run_rt * run, int timeout_ms) {
    if (!run->handle) {
        return -1;
    }
    if (run->queued == 1 && run->used > 0 && run->used < run->budget) {
        return 0;
    }

    for (size_t i = 0; i < run->args.size(); ++i) {
        xdna_bo_rt * bo = (xdna_bo_rt *) run->args[i];
        if (bo && bo->stamp && bo->host) {
            // a submission that stored fewer rows than the slot's whole rect
            // leaves the tail of the output BO stamped on purpose (xdna_xrt_exec
            // re-stamps it before every enqueue), so the wait only watches the
            // window the host bounded for this submission
            const size_t span = xdna_bo_span(bo);
            const int spin_ms = timeout_ms < 0 ? XDNA_PAGE_SPIN_MS : timeout_ms;
            const auto t_pw = std::chrono::steady_clock::now();
            const bool ready = xdna_page_ready(bo, 0, span, spin_ms);
            xdna_trace("wait %p: page_ready %lld ms -> %d", (void *) run,
                       (long long) std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - t_pw).count(), (int) ready);
            bo->observed = 0;   // the window belongs to exactly one wait
            if (!ready) {
                GGML_LOG_WARN("%s: slot %p output page kept the stamp, launch did not land a result\n", __func__, (void *) run);
                return -1;
            }
            break;
        }
    }

    // the command retires a hair after its output DMA lands: poll it with the
    // zero-timeout wait the probe verified, never blocking the host
    int state = -1;
    const std::chrono::milliseconds dur(0);
    const auto t_retire = std::chrono::steady_clock::now();
    for (int round = 0; round < XDNA_READ_ROUNDS; ++round) {
#ifdef GGML_XDNA_USE_SDK
        xdna_guarded("run retire", [&]() { state = ((xrt::run *) run->handle)->wait(dur); });
#else
        xdna_guarded("run retire", [&]() { state = f_xrt.run_wait_for(run->handle, dur); });
#endif
        if (state == ERT_CMD_STATE_COMPLETED) {
            break;
        }
        xdna_spin_or_sleep(t_retire);
    }
    if (state == ERT_CMD_STATE_COMPLETED && run->budget > 0 && run->used >= run->budget) {
        run->used = 0;
    }
    return state == ERT_CMD_STATE_COMPLETED ? 0 : -1;
}

// the instruction BO is bound at index XDNA_ARG_INSTR and is owned by the slot,
// so releasing the slot releases it too
static void xdna_xrt_free_bo(xdna_bo_rt * bo);

static void xdna_xrt_free_run(xdna_run_rt * run) {
    if (run->handle) {
#ifdef GGML_XDNA_USE_SDK
        delete (xrt::run *) run->handle;
#else
        f_xrt.del_run(run->handle);
#endif
        run->handle = NULL;
    }
    if (run->aux) {
#ifdef GGML_XDNA_USE_SDK
        delete (xrt::kernel *) run->aux;
#else
        f_xrt.del_kernel(run->aux);
#endif
        run->aux = NULL;
    }
    if (XDNA_ARG_INSTR < (int) run->args.size() && run->args[XDNA_ARG_INSTR]) {
        xdna_xrt_free_bo((xdna_bo_rt *) run->args[XDNA_ARG_INSTR]);
    }
}

static void xdna_xrt_free_bo(xdna_bo_rt * bo) {
    if (bo->handle) {
#ifdef GGML_XDNA_USE_SDK
        delete (xrt::bo *) bo->handle;
#else
        f_xrt.del_bo(bo->handle);
#endif
        bo->handle = NULL;
    }
}

// releasing the handles is what the probe does before exiting. it does not
// clear the partition table (XDNA1_NOTES section 6), but it is what a correct
// process owes the runtime
static void xdna_xrt_release(void) {
    if (!g_xrt_ctx_done) {
        return;
    }
    // the xclbin and uuid handles are deliberately not released here: the xclbin
    // has no exported destructor (XDNA1_NOTES section 6), and the runtime keeps
    // the registered xclbin for the life of the process in both build paths
    if (g_xrt_ctx.hw_context) {
#ifdef GGML_XDNA_USE_SDK
        delete (xrt::hw_context *) g_xrt_ctx.hw_context;
#else
        f_xrt.del_hw_context(g_xrt_ctx.hw_context);
#endif
        g_xrt_ctx.hw_context = NULL;
    }
    if (g_xrt_ctx.device) {
#ifdef GGML_XDNA_USE_SDK
        delete (xrt::device *) g_xrt_ctx.device;
#else
        f_xrt.del_device(g_xrt_ctx.device);
#endif
        g_xrt_ctx.device = NULL;
    }
}

#endif // GGML_XDNA_HAVE_SDK_XRT


// ---------------------------------------------------------------------------
// XDNA2 engine: the libxaie / aie-rt C runtime
// ---------------------------------------------------------------------------

#ifdef GGML_XDNA_HAVE_SDK_XAI

// the entry points resolved out of libxaie. the two value-returning helpers the
// SDK spells as macros are built locally instead, so no library struct layout
// assumption is baked into this tree
struct xdna_xai_api {
    AieRC (* cfg_init)(XAie_DevInst_t *, XAie_Config_t *);
    AieRC (* part_cfg)(XAie_DevInst_t *, uint64_t, uint8_t, uint8_t);
    AieRC (* req_tiles)(XAie_DevInst_t *, const XAie_TileLoc_t *, uint8_t);
    AieRC (* ecc_off)(XAie_DevInst_t *);
    AieRC (* load_elf)(XAie_DevInst_t *, XAie_TileLoc_t, const char *, int);
    AieRC (* desc_init)(XAie_DevInst_t *, XAie_DmaDesc_t *, XAie_TileLoc_t);
    AieRC (* set_addr_len)(XAie_DmaDesc_t *, uint64_t, uint32_t);
    AieRC (* set_axi)(XAie_DmaDesc_t *, uint8_t, uint8_t, uint8_t, uint8_t, uint8_t);
    AieRC (* enable_bd)(XAie_DmaDesc_t *);
    AieRC (* write_bd)(XAie_DevInst_t *, XAie_DmaDesc_t *, XAie_TileLoc_t, uint8_t);
    AieRC (* start_queue)(XAie_DevInst_t *, XAie_TileLoc_t, uint8_t, enum xdna_xaie_dma_dir, uint8_t, uint8_t, uint8_t);
    AieRC (* ch_enable)(XAie_DevInst_t *, XAie_TileLoc_t, uint8_t, enum xdna_xaie_dma_dir);
    AieRC (* update_bd_addr)(XAie_DevInst_t *, XAie_TileLoc_t, uint64_t, uint8_t);
    AieRC (* txn_start)(XAie_DevInst_t *, uint64_t);
    AieRC (* txn_submit)(XAie_DevInst_t *, void *);
    AieRC (* lock_acquire)(XAie_DevInst_t *, XAie_TileLoc_t, XAie_Lock_t, uint32_t);
    AieRC (* lock_release)(XAie_DevInst_t *, XAie_TileLoc_t, XAie_Lock_t, uint32_t);
};

static bool xdna_bind_xai(xdna_xai_api & f, void * lib) {
    void * sym = NULL;
    bool ok = true;

#define XDNA_XAI_BIND(name, member, sig) \
    sym = xdna_dl_sym(lib, name); \
    member = (sig) sym; \
    ok = ok && member

    XDNA_XAI_BIND("XAie_CfgInitialize",              f.cfg_init,        AieRC (*)(XAie_DevInst_t *, XAie_Config_t *));
    XDNA_XAI_BIND("XAie_SetupPartitionConfig",       f.part_cfg,        AieRC (*)(XAie_DevInst_t *, uint64_t, uint8_t, uint8_t));
    XDNA_XAI_BIND("XAie_PmRequestTiles",             f.req_tiles,       AieRC (*)(XAie_DevInst_t *, const XAie_TileLoc_t *, uint8_t));
    XDNA_XAI_BIND("XAie_TurnEccOff",                 f.ecc_off,         AieRC (*)(XAie_DevInst_t *));
    XDNA_XAI_BIND("XAie_LoadElf",                    f.load_elf,        AieRC (*)(XAie_DevInst_t *, XAie_TileLoc_t, const char *, int));
    XDNA_XAI_BIND("XAie_DmaDescInit",                f.desc_init,       AieRC (*)(XAie_DevInst_t *, XAie_DmaDesc_t *, XAie_TileLoc_t));
    XDNA_XAI_BIND("XAie_DmaSetAddrLen",              f.set_addr_len,    AieRC (*)(XAie_DmaDesc_t *, uint64_t, uint32_t));
    XDNA_XAI_BIND("XAie_DmaSetAxi",                  f.set_axi,         AieRC (*)(XAie_DmaDesc_t *, uint8_t, uint8_t, uint8_t, uint8_t, uint8_t));
    XDNA_XAI_BIND("XAie_DmaEnableBd",                f.enable_bd,       AieRC (*)(XAie_DmaDesc_t *));
    XDNA_XAI_BIND("XAie_DmaWriteBd",                 f.write_bd,        AieRC (*)(XAie_DevInst_t *, XAie_DmaDesc_t *, XAie_TileLoc_t, uint8_t));
    XDNA_XAI_BIND("XAie_DmaChannelSetStartQueue",    f.start_queue,     AieRC (*)(XAie_DevInst_t *, XAie_TileLoc_t, uint8_t, enum xdna_xaie_dma_dir, uint8_t, uint8_t, uint8_t));
    XDNA_XAI_BIND("XAie_DmaChannelEnable",           f.ch_enable,       AieRC (*)(XAie_DevInst_t *, XAie_TileLoc_t, uint8_t, enum xdna_xaie_dma_dir));
    XDNA_XAI_BIND("XAie_DmaUpdateBdAddr",            f.update_bd_addr,  AieRC (*)(XAie_DevInst_t *, XAie_TileLoc_t, uint64_t, uint8_t));
    XDNA_XAI_BIND("XAie_StartTransaction",           f.txn_start,       AieRC (*)(XAie_DevInst_t *, uint64_t));
    XDNA_XAI_BIND("XAie_SubmitTransaction",          f.txn_submit,      AieRC (*)(XAie_DevInst_t *, void *));
    XDNA_XAI_BIND("XAie_LockAcquire",                f.lock_acquire,    AieRC (*)(XAie_DevInst_t *, XAie_TileLoc_t, XAie_Lock_t, uint32_t));
    XDNA_XAI_BIND("XAie_LockRelease",                f.lock_release,    AieRC (*)(XAie_DevInst_t *, XAie_TileLoc_t, XAie_Lock_t, uint32_t));

#undef XDNA_XAI_BIND
    return ok;
}


// one kernel slot of the plan file: where the shim DMAs and the BDs live
struct xdna_xai_slot {
    char             fn[GGML_MAX_NAME];
    uint8_t          col, row;          // shim tile that carries the stream ports
    uint8_t          bd[3];             // BD ids, in the W/X/Y argument order
    uint8_t          ch[2];             // channel numbers for X and Y
    uint8_t          lock;              // released by the array when a run retires
    uint32_t         len[3];            // per BD transfer length, in bytes
    XAie_DmaDesc_t   desc[3];           // filled by desc_init, kept until freed
};

struct xdna_xai_ctx {
    int engine;
    int kind;                   // 2: device context, so xdna_free can close it
    XAie_DevInst_t             dev;
    XAie_Config_t              cfg;
    std::deque<xdna_xai_slot>  slots;
    std::vector<uint8_t *>     arena;    // aperture backing, one chunk per slice
    size_t                     arena_used;
};

// deque: the context pointer stays valid as more artifacts are loaded
static std::deque<xdna_xai_ctx> g_xai;


// resolve the XDNA2 runtime once per process
static xdna_xai_api f_xai = {};

static bool xdna_xai_ready(void) {
    static bool tried = false;
    static bool ready = false;

    if (!tried) {
        tried = true;
        const char * loaded = NULL;
        void * lib = xdna_dl_load(xdna_rt_xai, sizeof(xdna_rt_xai) / sizeof(xdna_rt_xai[0]), &loaded);
        if (lib) {
            ready = xdna_bind_xai(f_xai, lib);
            if (ready) {
                xdna_atexit_guard();
                GGML_LOG_INFO("%s: XDNA2 runtime resolved (%s)\n", __func__, loaded);
            }
        }
    }
    return ready;
}

// the plan file sits next the xmlc and carries what the compiler decided: the
// array shape, the per tile ELFs and the placement of every kernel slot.
// aie-rt's enum values (device generation, IO backend) belong to the aie-rt
// build that produced the xmlc, so the file gives them as numbers:
//   gen <n>  cols <n>  rows <n>  colshift <n>  rowshift <n>  memtile <n>
//   base <hex>  backend <n>
//   elf <col> <row> <path>
//   slot <name> <col> <row> <bd0> <bd1> <bd2> <ch0> <ch1> <lock> <len0> <len1> <len2>
static bool xdna_xai_read_plan(const char * plan, xdna_xai_ctx * r) {
    std::ifstream f(plan);
    if (!f) {
        GGML_LOG_WARN("%s: no plan file for the XDNA2 artifact\n", __func__);
        return false;
    }
    int gen = -1;
    int backend = -1;
    uint64_t base = 0;
    std::vector<std::pair<int, std::string>> elfs;
    std::string line;

    while (std::getline(f, line)) {
        std::istringstream ss(line);
        std::string key;
        if (!(ss >> key) || key.empty() || key[0] == '#') {
            continue;
        }
        int v = 0;
        int a = 0;
        int b = 0;
        int c = 0;
        int d = 0;
        int e = 0;
        int g = 0;
        int h = 0;
        int lk = 0;
        int l0 = 0;
        int l1 = 0;
        int l2 = 0;
        std::string name;

        if (key == "gen") {
            if (ss >> v) gen = v;
        } else if (key == "backend") {
            if (ss >> v) backend = v;
        } else if (key == "base") {
            if (ss >> std::hex >> base) {
                r->cfg.BaseAddr = base;
            }
        } else if (key == "cols") {
            if (ss >> v) r->cfg.NumCols = (uint8_t) v;
        } else if (key == "rows") {
            if (ss >> v) r->cfg.NumRows = (uint8_t) v;
        } else if (key == "colshift") {
            if (ss >> v) r->cfg.ColShift = (uint8_t) v;
        } else if (key == "rowshift") {
            if (ss >> v) r->cfg.RowShift = (uint8_t) v;
        } else if (key == "memtile") {
            if (ss >> v) r->cfg.MemTileNumRows = (uint8_t) v;
        } else if (key == "elf") {
            if (ss >> a >> b >> name) {
                elfs.push_back({ a * 256 + b, name });
            }
        } else if (key == "slot" &&
                   (ss >> name >> a >> b >> c >> d >> e >> g >> h >> lk >> l0 >> l1 >> l2)) {
            r->slots.emplace_back();
            xdna_xai_slot & s = r->slots.back();
            std::memset(s.fn, 0, sizeof(s.fn));
            std::copy_n(name.begin(), std::min(name.size(), sizeof(s.fn) - 1), s.fn);
            s.col    = (uint8_t) a;
            s.row    = (uint8_t) b;
            s.bd[0]  = (uint8_t) c;
            s.bd[1]  = (uint8_t) d;
            s.bd[2]  = (uint8_t) e;
            s.ch[0]  = (uint8_t) g;
            s.ch[1]  = (uint8_t) h;
            s.lock   = (uint8_t) lk;
            s.len[0] = (uint32_t) l0;
            s.len[1] = (uint32_t) l1;
            s.len[2] = (uint32_t) l2;
        }
    }

    if (gen < 0 || backend < 0) {
        GGML_LOG_WARN("%s: the plan file gives no gen / backend, the array cannot be configured\n", __func__);
        return false;
    }
    r->cfg.AieGen  = (uint8_t) gen;
    r->cfg.Backend = (uint8_t) backend;

    for (const auto & e : elfs) {
        const XAie_TileLoc_t tile = xdna_tile_loc((uint8_t) (e.first / 256), (uint8_t) (e.first % 256), 0);
        if (f_xai.load_elf(&r->dev, tile, e.second.c_str(), 0) != XAIE_OK) {
            GGML_LOG_WARN("%s: could not load the ELF for the XDNA2 array\n", __func__);
            return false;
        }
    }
    return !r->slots.empty();
}


static bool xdna_xai_context(const char * artifact, void ** out) {
    if (!xdna_xai_ready()) {
        return false;
    }
    g_xai.emplace_back();
    xdna_xai_ctx * r = &g_xai.back();
    r->engine = 2;
    r->kind   = 2;
    std::memset(&r->dev, 0, sizeof(XAie_DevInst_t));
    std::memset(&r->cfg, 0, sizeof(XAie_Config_t));

    std::string plan = std::string(artifact) + ".plan";
    const char * env = std::getenv("GGML_XDNA_PLAN");
    if (env && *env) {
        plan = env;
    }
    if (!xdna_xai_read_plan(plan.c_str(), r)) {
        g_xai.pop_back();
        return false;
    }

    // the reference order (mlir-aie lib/Targets/AIERT.cpp): partition, then config
    if (f_xai.part_cfg(&r->dev, r->cfg.BaseAddr, 0, r->cfg.NumCols) != XAIE_OK) {
        g_xai.pop_back();
        return false;
    }
    if (f_xai.cfg_init(&r->dev, &r->cfg) != XAIE_OK) {
        g_xai.pop_back();
        return false;
    }
    std::vector<XAie_TileLoc_t> tiles;
    for (const xdna_xai_slot & s : r->slots) {
        tiles.push_back(xdna_tile_loc(s.col, s.row, 0));
    }
    if (!tiles.empty() && f_xai.req_tiles(&r->dev, tiles.data(), (uint8_t) tiles.size()) != XAIE_OK) {
        g_xai.pop_back();
        return false;
    }
    if (f_xai.ecc_off(&r->dev) != XAIE_OK) {
        g_xai.pop_back();
        return false;
    }
    *out = r;
    return true;
}

// the artifact reads a window of the DDR aperture; carve the BO out of one
// contiguous arena so the aperture address and the host view stay one apart.
// whether the driver maps that window onto these pages is the one item this
// facade cannot answer without the hardware: see xdna_xai_new_bo below
static bool xdna_xai_new_bo(void * ctx, size_t size, xdna_bo_rt * out) {
    xdna_xai_ctx * r = (xdna_xai_ctx *) ctx;
    const size_t chunk = 4u << 20;   // the arena grows in 4 MiB pieces
    const size_t need  = (size + XDNA_ALIGN - 1) & ~(size_t) (XDNA_ALIGN - 1);

    if (!r || need > chunk) {
        return false;
    }
    if (r->arena_used % chunk + need > chunk) {
        r->arena_used += chunk - r->arena_used % chunk;
    }
    if (r->arena_used + need > r->arena.size() * chunk) {
        uint8_t * part = (uint8_t *) std::malloc(chunk + XDNA_ALIGN);
        if (!part) {
            return false;
        }
        r->arena.push_back((uint8_t *) (((uintptr_t) part + XDNA_ALIGN - 1) & ~(uintptr_t) (XDNA_ALIGN - 1)));
    }
    const size_t idx = r->arena_used / chunk;
    const size_t off = r->arena_used % chunk;

    out->engine   = 2;
    out->kind     = 0;
    out->handle   = NULL;              // the arena backs it, nothing to free
    out->host     = (char *) r->arena[idx] + off;
    out->dev_addr = r->cfg.BaseAddr + idx * chunk + off;
    r->arena_used += need;
    return true;
}

static void xdna_xai_h2d(const xdna_bo_rt * bo, const void * src, size_t off, size_t size) {
    std::memcpy((char *) bo->host + off, src, size);
}

static void xdna_xai_d2h(const xdna_bo_rt * bo, void * dst, size_t off, size_t size) {
    std::memcpy(dst, (char *) bo->host + off, size);
}

// program the three shim BDs of a slot once; the addresses they point at change
// per submission and are patched with update_bd_addr
static bool xdna_xai_new_run(void * ctx, const char * fn, xdna_run_rt * out) {
    xdna_xai_ctx * r = (xdna_xai_ctx *) ctx;
    if (!r || !xdna_xai_ready()) {
        return false;
    }
    for (xdna_xai_slot & s : r->slots) {
        if (std::strcmp(s.fn, fn) != 0) {
            continue;
        }
        const XAie_TileLoc_t tile = xdna_tile_loc(s.col, s.row, 0);
        for (int i = 0; i < 3; ++i) {
            if (f_xai.desc_init(&r->dev, &s.desc[i], tile) != XAIE_OK) {
                return false;
            }
            if (f_xai.set_addr_len(&s.desc[i], r->cfg.BaseAddr, s.len[i]) != XAIE_OK) {
                return false;
            }
            if (f_xai.set_axi(&s.desc[i], 0, 4, 0, 0, XAIE_ENABLE) != XAIE_OK) {
                return false;
            }
            if (f_xai.enable_bd(&s.desc[i]) != XAIE_OK) {
                return false;
            }
            if (f_xai.write_bd(&r->dev, &s.desc[i], tile, s.bd[i]) != XAIE_OK) {
                return false;
            }
        }
        // a stream channel per port: X receives, Y emits. libxaie counts a
        // single transfer as repeat 1, and row 0 S2MM issues tokens
        const uint8_t en_token = (uint8_t) (tile.row == 0);
        if (f_xai.start_queue(&r->dev, tile, s.ch[0], DMA_MM2S, s.bd[1], 1, 0) != XAIE_OK) {
            return false;
        }
        if (f_xai.start_queue(&r->dev, tile, s.ch[1], DMA_S2MM, s.bd[2], 1, en_token) != XAIE_OK) {
            return false;
        }
        if (f_xai.ch_enable(&r->dev, tile, s.ch[0], DMA_MM2S) != XAIE_OK) {
            return false;
        }
        if (f_xai.ch_enable(&r->dev, tile, s.ch[1], DMA_S2MM) != XAIE_OK) {
            return false;
        }
        out->engine = 2;
        out->kind   = 1;
        out->handle = &s;
        out->aux    = r;
        out->budget = 0;
        out->used   = 0;
        out->queued = 0;
        return true;
    }
    return false;
}

static int xdna_xai_exec(xdna_run_rt * run) {
    xdna_xai_slot * s = (xdna_xai_slot *) run->handle;
    xdna_xai_ctx * r = (xdna_xai_ctx *) run->aux;
    if (!s || !r) {
        return -1;
    }
    const XAie_TileLoc_t tile = xdna_tile_loc(s->col, s->row, 0);
    for (size_t i = 0; i < run->args.size() && i < 3; ++i) {
        xdna_bo_rt * bo = (xdna_bo_rt *) run->args[i];
        if (!bo) {
            return -1;
        }
        if (f_xai.update_bd_addr(&r->dev, tile, bo->dev_addr, s->bd[i]) != XAIE_OK) {
            return -1;
        }
    }
    if (f_xai.txn_start(&r->dev, 0) != XAIE_OK) {
        return -1;
    }
    return f_xai.txn_submit(&r->dev, NULL) == XAIE_OK ? 0 : -1;
}

// the array releases the slot lock when the streams it drives have retired
static int xdna_xai_wait(xdna_run_rt * run, int timeout_ms) {
    xdna_xai_slot * s = (xdna_xai_slot *) run->handle;
    xdna_xai_ctx * r = (xdna_xai_ctx *) run->aux;
    if (!s || !r) {
        return -1;
    }
    const XAie_TileLoc_t tile = xdna_tile_loc(s->col, s->row, 0);
    const uint32_t us = timeout_ms < 0 ? 0 : (uint32_t) timeout_ms * 1000u;
    const XAie_Lock_t lock = xdna_lock_init(s->lock, 1);
    return f_xai.lock_acquire(&r->dev, tile, lock, us) == XAIE_OK ? 0 : -1;
}

static void xdna_xai_free_bo(xdna_bo_rt * bo) {
    // the arena backs the BO and is owned by the context for the life of the
    // process; only the handle is dropped
    bo->handle = NULL;
    bo->host   = NULL;
}

static void xdna_xai_free_run(xdna_run_rt * run) {
    // the BDs live in the plan slots, which the context owns for the life of the
    // process; the transaction itself has already retired
    run->handle = NULL;
    run->aux    = NULL;
}

#endif // GGML_XDNA_HAVE_SDK_XAI


// ---------------------------------------------------------------------------
// the facade the backend body calls
// ---------------------------------------------------------------------------

// which engine can actually run today: the runtime library resolved and the OS
// answered for it
static int xdna_have_engine(int gen) {
    GGML_UNUSED(gen);
#ifdef GGML_XDNA_HAVE_SDK_XRT
    if (gen == 1) {
        return xdna_xrt_ready() ? 1 : 0;
    }
#endif
#ifdef GGML_XDNA_HAVE_SDK_XAI
    if (gen == 2) {
        return xdna_xai_ready() ? 2 : 0;
    }
#endif
    return 0;
}

void * xdna_context(const char * artifact) {
    const char * model = NULL;
    int gen = xdna_probe_os_driver(&model);

    if (gen == 0) {
        // the OS had no answer: take whichever runtime library the process has
        gen = xdna_have_engine(1) ? 1 : xdna_have_engine(2);
        if (gen) {
            GGML_LOG_WARN("%s: the OS did not name the NPU, using the %s runtime\n", __func__,
                          gen == 1 ? "XDNA1" : "XDNA2");
        }
    }
    if (gen == 1) {
#ifdef GGML_XDNA_HAVE_SDK_XRT
        void * ctx = NULL;
        return xdna_xrt_context(artifact, &ctx) ? ctx : NULL;
#endif
        return NULL;
    }
    if (gen == 2) {
#ifdef GGML_XDNA_HAVE_SDK_XAI
        void * ctx = NULL;
        return xdna_xai_context(artifact, &ctx) ? ctx : NULL;
#endif
        return NULL;
    }
    GGML_LOG_WARN("%s: no XDNA runtime for %s\n", __func__, artifact);
    return NULL;
}

// one entry per live BO; the deque keeps the addresses the backend holds
static std::deque<xdna_bo_rt> g_bo;

void * xdna_bo(void * ctx, size_t size) {
    const int gen = xdna_engine_of(ctx);

    g_bo.emplace_back();
    xdna_bo_rt & e = g_bo.back();
    e.engine = gen;
    e.kind   = 0;
    e.size   = 0;
    e.stamp  = 0;   // the output ring is stamped by the engine that runs it

    bool ok = false;
    if (gen == 1) {
#ifdef GGML_XDNA_HAVE_SDK_XRT
        ok = xdna_xrt_new_bo(ctx, size, &e);
#endif
    } else if (gen == 2) {
#ifdef GGML_XDNA_HAVE_SDK_XAI
        ok = xdna_xai_new_bo(ctx, size, &e);
#endif
    }
    if (!ok) {
        g_bo.pop_back();
        GGML_UNUSED(size);   // no engine took it
        return NULL;
    }
    return &e;
}

static void xdna_free_bo(void * bo) {
    xdna_bo_rt * e = (xdna_bo_rt *) bo;

    if (!e) {
        return;
    }
    if (e->engine == 1) {
#ifdef GGML_XDNA_HAVE_SDK_XRT
        xdna_xrt_free_bo(e);
#endif
    } else if (e->engine == 2) {
#ifdef GGML_XDNA_HAVE_SDK_XAI
        xdna_xai_free_bo(e);
#endif
    }
}

// one entry per live run slot; the backend holds the address across submissions
static std::deque<xdna_run_rt> g_run;

void * xdna_run(void * ctx, const char * fn) {
    const int gen = xdna_engine_of(ctx);

    g_run.emplace_back();
    xdna_run_rt & e = g_run.back();
    e.engine = gen;
    e.kind   = 1;

    bool ok = false;
    if (gen == 1) {
#ifdef GGML_XDNA_HAVE_SDK_XRT
        ok = xdna_xrt_new_run(ctx, fn, &e);
#endif
    } else if (gen == 2) {
#ifdef GGML_XDNA_HAVE_SDK_XAI
        ok = xdna_xai_new_run(ctx, fn, &e);
#endif
    }
    if (!ok) {
        g_run.pop_back();
        GGML_UNUSED(fn);     // no engine took it
        return NULL;
    }
    return &e;
}

void xdna_set_arg(void * run, int i, void * bo) {
    xdna_run_rt * e = (xdna_run_rt *) run;

    if (!e || i < 0) {
        return;
    }
    // the C API binds by index, so the slot keeps the arguments in order
    if ((size_t) i >= e->args.size()) {
        e->args.resize((size_t) i + 1, NULL);
    }
    e->args[(size_t) i] = bo;
}

// the artifact declares its HOST globals in order; each engine puts that ordinal
// where its own runtime wants it: XDNA1 at the PS kernel signature slots, XDNA2
// at the BD order it programs
void xdna_bind(void * run, int ordinal, void * bo) {
    xdna_run_rt * e = (xdna_run_rt *) run;

    if (!e || ordinal < 0) {
        return;
    }
    xdna_set_arg(run, (e->engine == 1 ? XDNA_ARG_FEED : 0) + ordinal, bo);
}

// point a slot's instruction stream at a folded launch of M packets per column:
// the universal path streams M contiguous packets per column in one launch, so
// the slot's BD word-counts must match M before its first submission. M =
// k_tiles is the base per-column-group stream; M = chunks * k_tiles folds the
// chunk walk. engine 2 programs its own BDs and needs no patch
static int xdna_set_fold(void * run, int M) {
    xdna_run_rt * e = (xdna_run_rt *) run;
    if (!e) {
        return -1;
    }
    if (e->engine == 1) {
#ifdef GGML_XDNA_HAVE_SDK_XRT
        return xdna_xrt_set_fold(e, M);
#endif
    }
    return 0;
}

// arm a slot's auto-restart queue for the next iterations submissions. engine 2
// drives a native queue and keeps its own budget
void xdna_arm(void * run, int iterations) {
    xdna_run_rt * e = (xdna_run_rt *) run;

    if (e && e->engine == 1) {
        e->budget = iterations > 0 ? iterations : 0;
        e->used   = 0;
    }
}

// refresh a run handle between one-shot launches: a long stream of starts can
// leave ERT command slots behind on the handle, and the Windows amdxdna driver
// saturates its command ring after a few thousand unretired starts. XRT rebuilds
// kernel + run; the other engines keep their own queue and need no refresh
static int xdna_refresh_run(void * run) {
    xdna_run_rt * e = (xdna_run_rt *) run;
    if (!e) {
        return -1;
    }
    if (e->engine == 1) {
#ifdef GGML_XDNA_HAVE_SDK_XRT
        return xdna_xrt_rearm(e);
#endif
    }
    return 0;
}

int xdna_exec(void * run) {
    xdna_run_rt * e = (xdna_run_rt *) run;

    if (!e) {
        return -1;
    }
    if (e->engine == 1) {
#ifdef GGML_XDNA_HAVE_SDK_XRT
        return xdna_xrt_exec(e);
#endif
    } else if (e->engine == 2) {
#ifdef GGML_XDNA_HAVE_SDK_XAI
        return xdna_xai_exec(e);
#endif
    }
    return -1;
}

int xdna_wait(void * run, int timeout_ms) {
    xdna_run_rt * e = (xdna_run_rt *) run;

    if (!e) {
        return -1;
    }
    if (e->engine == 1) {
#ifdef GGML_XDNA_HAVE_SDK_XRT
        return xdna_xrt_wait(e, timeout_ms);
#endif
    } else if (e->engine == 2) {
#ifdef GGML_XDNA_HAVE_SDK_XAI
        return xdna_xai_wait(e, timeout_ms);
#endif
    }
    GGML_UNUSED(timeout_ms);   // only the engine that runs it reads it
    return -1;
}

static void xdna_free_run(void * run) {
    xdna_run_rt * e = (xdna_run_rt *) run;

    if (!e) {
        return;
    }
    if (e->engine == 1) {
#ifdef GGML_XDNA_HAVE_SDK_XRT
        xdna_xrt_free_run(e);
#endif
    } else if (e->engine == 2) {
#ifdef GGML_XDNA_HAVE_SDK_XAI
        xdna_xai_free_run(e);
#endif
    }
}

// release what xdna_context opened: the engine's hw_context and device. the
// runtime keeps a system wide partition table, so skipping this leaves slots
// behind (XDNA1_NOTES 6)
static void xdna_release_ctx(void * ctx) {
    if (xdna_engine_of(ctx) == 1) {
#ifdef GGML_XDNA_HAVE_SDK_XRT
        xdna_xrt_release();
#endif
    }
    // engine 2's arena is owned by its context for the life of the process
}

// one free for every kind of handle: kind is the second word of the wrapper
void xdna_free(void * h) {
    if (!h) {
        return;
    }
    const int * tag = (const int *) h;

    if (tag[1] == 2) {
        xdna_release_ctx(h);
    } else if (tag[1] == 0) {
        xdna_free_bo(h);
    } else {
        xdna_free_run(h);
    }
}

// the host view the buffer path keeps next to the BO
void * xdna_map(void * bo) {
    const xdna_bo_rt * e = (const xdna_bo_rt *) bo;

    return e ? e->host : NULL;
}

// mark a BO as a submission output. engine 1 stamps it before each enqueue and
// re-reads it until the stamp is gone: run.wait_for reports COMPLETED before
// the shim DMAs have retired (XDNA1_NOTES section 3). engine 2 waits on its own
// completion events, so the stamp is not used
void xdna_bo_stamp(void * bo) {
    xdna_bo_rt * e = (xdna_bo_rt *) bo;

    if (e && e->engine == 1) {
#ifdef GGML_XDNA_HAVE_SDK_XRT
        e->stamp = XDNA_OUT_STAMP;
#endif
    }
}

// bound the stamp rule's observation window for the next wait
void xdna_bo_observed(void * bo, size_t bytes) {
    xdna_bo_rt * e = (xdna_bo_rt *) bo;

    if (e) {
        e->observed = bytes;
    }
}

#ifdef GGML_XDNA_HAVE_SDK_XRT
// the transport alone, for staging that wrote the mapped page in place
static void xdna_xrt_h2d_sync(const xdna_bo_rt * bo, size_t off, size_t size) {
    if (!bo->handle) {
        return;
    }
#ifdef GGML_XDNA_USE_SDK
    xdna_guarded("bo h2d", [&]() { ((xrt::bo *) bo->handle)->sync(XCL_BO_SYNC_BO_TO_DEVICE, size, off); });
#else
    xdna_guarded("bo h2d", [&]() { f_xrt.bo_sync(bo->handle, 0, (unsigned long long) size, (unsigned long long) off); });
#endif
}
#endif

void xdna_h2d(const void * bo, const void * src, size_t off, size_t size) {
    const xdna_bo_rt * e = (const xdna_bo_rt *) bo;

    if (!e || !src) {
        return;
    }
    if (e->engine == 1) {
#ifdef GGML_XDNA_HAVE_SDK_XRT
        if (e->host && src == (const char *) e->host + off) {
            xdna_xrt_h2d_sync(e, off, size);
        } else {
            xdna_xrt_h2d(e, src, off, size);
        }
#endif
    } else if (e->engine == 2) {
#ifdef GGML_XDNA_HAVE_SDK_XAI
        xdna_xai_h2d(e, src, off, size);
#endif
    }
    GGML_UNUSED(off);       // consumed by whichever engine took the BO
    GGML_UNUSED(size);
}

void xdna_d2h(const void * bo, void * dst, size_t off, size_t size) {
    const xdna_bo_rt * e = (const xdna_bo_rt *) bo;

    if (!e || !dst) {
        return;
    }
    if (e->engine == 1) {
#ifdef GGML_XDNA_HAVE_SDK_XRT
        xdna_xrt_d2h(e, dst, off, size);
#endif
    } else if (e->engine == 2) {
#ifdef GGML_XDNA_HAVE_SDK_XAI
        xdna_xai_d2h(e, dst, off, size);
#endif
    }
    GGML_UNUSED(off);
    GGML_UNUSED(size);
}



// ggml hands buffer ops an offset relative to the tensor; one BO holds every
// tensor of a buffer, so add the tensor's position in it
static size_t xdna_bo_off(ggml_backend_xdnawin_buffer_context * ctx, const ggml_tensor * tensor) {
    if (!ctx->base || !tensor->data) {
        return 0;
    }
    return (size_t) ((const uint8_t *) tensor->data - (const uint8_t *) ctx->base);
}

// ---------------------------------------------------------------------------
// manifest and planning
// ---------------------------------------------------------------------------

static void ggml_backend_xdnawin_buffer_free_buffer(ggml_backend_buffer_t buffer);

static bool ggml_backend_buffer_is_xdna(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_xdnawin_buffer_free_buffer;
}

static bool xdna_is_preferred(int m) {
    return std::find(xdna_policy.micro.begin(), xdna_policy.micro.end(), m) != xdna_policy.micro.end();
}

// whether a kernel slot belongs to the unified ingestion artifact: that core
// takes a packet head plus the container as it stands through one feed, while
// the gemm slots read repacked MMUL operands. the manifest names the kernel, so
// the artifact decides the path and no host side branch is guessed
static bool xdna_is_ingest(const struct ggml_xdnawin_geom & g) {
    return std::strcmp(g.fn, "ingest_multi") == 0;
}

// the manifest variant names the operand ABI a gemm slot reads: 1 is the
// repacked MMUL feed with int32 accumulators, 4 is the universal packet feed
// with f32 deferred-scaled outputs. the kernel name alone cannot tell them
// apart, since both artifacts call their core gemm_packed
static bool xdna_is_universal(const struct ggml_xdnawin_geom & g) {
    return g.variant == XDNA_UNI_VARIANT && !xdna_is_ingest(g);
}

// the universal path requantizes both operands to int8 bands at staging time,
// so it takes only the containers whose values survive that re-encode: the
// uniform 4-bit and wider families. the ultra-low-bit containers (Q2_K, Q3_K,
// the IQ1_* / IQ2_* / IQ3_* families) hold non-uniform grids that a band
// requantization distorts, and their nodes stay on the AVX / CPU track instead
static bool xdna_uni_type_ok(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
            // a band must start on a block boundary for to_float; K-quant blocks
            // (QK_K = 256) do not divide the k slice, so they keep the host track
            return XDNA_UNI_KSLICE % ggml_get_type_traits(t)->blck_size == 0;
        default:
            return false;
    }
}

// the device's universal kernel slot, if it has one: its extents size every
// cached weight block, so the cache and the staging share it
static const struct ggml_xdnawin_geom * xdna_uni_geom(ggml_backend_xdnawin_device_context * dev) {
    if (!dev) {
        return NULL;
    }
    for (const ggml_backend_xdnawin_rt_geom & rg : dev->geoms) {
        if (xdna_is_universal(rg.g)) {
            return &rg.g;
        }
    }
    return NULL;
}

// an ingestion slot the host can feed: the container is whole blocks of 32
// values at a time and both pack paths read the weights as whole ggml blocks
// (xdna_ing_repack shuffles blocks, the requantizer dequantizes them), so the
// slot's K has to divide both. nvfp4's ggml block is 64 values wide, so a 32
// wide slot would have no block to read and would ship a zeroed container
static bool xdna_ing_fit(const struct ggml_xdnawin_geom & g, enum ggml_type type) {
    return g.M > 0 && g.N > 0 && g.K > 0
        && g.K % XDNA_ING_SUB == 0 && g.K % ggml_blck_size(type) == 0;
}

// the container families the ingestion core has a lane for (ingest_multi.cc):
// the head names the family and the core routes the payload into the matching
// unpack lane. three lanes have a ggml type standing behind them, so their
// weight container is a byte repack of the ggml block; the other three lanes
// (flat int8, flat int4 and the routed mxfp4) have no ggml counterpart and
// the host never selects them
static const struct xdna_ing_lane {
    enum ggml_type type;
    uint32_t       fmt;   // the family tag the head carries
    uint32_t       sub;   // values in one container block
    uint32_t       blk;   // container bytes per block
} xdna_ing_lanes[] = {
    { GGML_TYPE_Q8_0,  3u, 32, 34 },  // { f16 scale, 32 int8 codes }: the ggml block as it stands
    { GGML_TYPE_MXFP4, 4u, 32, 17 },  // { e8m0 scale, 16 nibble bytes }
    { GGML_TYPE_NVFP4, 6u, 16,  9 },  // { e4m3 scale, 8 nibble bytes }
};

// the lane a weight type travels in: NULL when the type has none and the row
// takes the q8_0 requantization instead
static const struct xdna_ing_lane * xdna_ing_lane_for(enum ggml_type type) {
    for (const struct xdna_ing_lane & l : xdna_ing_lanes) {
        if (l.type == type) {
            return &l;
        }
    }
    return NULL;
}

// one weight row's container bytes for a native lane: ggml packs the 4 bit
// families half-split (byte j holds values j and j + half) while the core's
// lanes read adjacent pairs, so the nibbles are shuffled here. scales and
// codes are never re-encoded, so the row keeps exactly the ggml values
static void xdna_ing_repack(const struct xdna_ing_lane * lane, const uint8_t * block, int K, uint8_t * row) {
    if (lane->blk == 34) {
        std::memcpy(row, block, (size_t) (K / 32) * 34);
        return;
    }
    if (lane->blk == 17) {
        for (int b = 0; b < K / 32; ++b) {
            const uint8_t * src = block + (size_t) b * 17;
            uint8_t * dst = row + (size_t) b * 17;
            dst[0] = src[0];
            for (int p = 0; p < 16; ++p) {
                const int e0 = 2 * p;
                const int e1 = e0 + 1;
                const uint8_t n0 = (uint8_t) (e0 < 16 ? (src[1 + e0] & 0x0F) : (src[e0 - 16 + 1] >> 4));
                const uint8_t n1 = (uint8_t) (e1 < 16 ? (src[1 + e1] & 0x0F) : (src[e1 - 16 + 1] >> 4));
                dst[1 + p] = (uint8_t) (n0 | (n1 << 4));
            }
        }
        return;
    }
    // nvfp4: ggml's 64 value block { d[4], qs[32] } becomes four kernel
    // blocks of { d, 8 nibble bytes }
    for (int b = 0; b < K / 64; ++b) {
        const uint8_t * src = block + (size_t) b * 36;
        for (int s = 0; s < 4; ++s) {
            uint8_t * dst = row + (size_t) (b * 4 + s) * 9;
            dst[0] = src[s];
            for (int p = 0; p < 8; ++p) {
                const int e0 = 2 * p;
                const int e1 = e0 + 1;
                const uint8_t n0 = (uint8_t) (e0 < 8 ? (src[4 + s * 8 + e0] & 0x0F) : (src[4 + s * 8 + e0 - 8] >> 4));
                const uint8_t n1 = (uint8_t) (e1 < 8 ? (src[4 + s * 8 + e1] & 0x0F) : (src[4 + s * 8 + e1 - 8] >> 4));
                dst[1 + p] = (uint8_t) (n0 | (n1 << 4));
            }
        }
    }
}

// the container row and the whole feed follow the selected lane: the rows
// carry one family's blocks, not the widest of the six
static inline size_t xdna_ing_w_pitch(int K, uint32_t sub, uint32_t blk) {
    return (size_t) (K / (int) sub) * blk;
}

static inline size_t xdna_ing_feed_bytes(int M, int N, int K, uint32_t sub, uint32_t blk) {
    return (size_t) XDNA_ING_HEAD_WORDS * 4
         + (size_t) N * xdna_ing_w_pitch(K, sub, blk)
         + (size_t) M * K
         + (size_t) M * 4
         + (size_t) M * (K / (int) sub) * 4;
}

// the packet a weight type needs: its own lane's container, or the flat int8
// container the requantization writes when the type has no lane
size_t xdna_ing_packet_bytes(int M, int N, int K, int weight_type) {
    const struct xdna_ing_lane * lane = xdna_ing_lane_for((enum ggml_type) weight_type);
    if (lane) {
        return xdna_ing_feed_bytes(M, N, K, lane->sub, lane->blk);
    }
    return xdna_ing_feed_bytes(M, N, K, XDNA_ING_SUB, XDNA_ING_SUB);
}

// format and stage one packet into the slot's feed BO and bound the output BO's
// stamp window to the live rect: the driver's chunk ring and the orchestration
// layer's NPU bridge both call this, so a rect submitted from either side is the
// same head, container, grid, scales and sums the core reads. wbytes is the
// container's first row and x the rect's first token of a contiguous batch
int xdna_ing_stage(void * bo_in, void * bo_out, uint8_t * pack, int N, int K,
                   int weight_type, const uint8_t * wbytes, size_t row_bytes,
                   const float * x, int64_t x_stride, uint32_t seq, int row0, int nrows, int ntoks) {
    const enum ggml_type type         = (enum ggml_type) weight_type;
    const struct xdna_ing_lane * lane = xdna_ing_lane_for(type);
    const bool               requant  = lane == NULL;
    const uint32_t           sub      = requant ? XDNA_ING_SUB : lane->sub;
    const uint32_t           blk      = requant ? XDNA_ING_SUB : lane->blk;
    const uint32_t           fmt      = requant ? 1u : lane->fmt;

    const struct ggml_type_traits * qfns = ggml_get_type_traits(type);
    const struct ggml_type_traits * q8   = ggml_get_type_traits(GGML_TYPE_Q8_0);
    if (requant && (!qfns->to_float || !q8->from_float_ref)) {
        return -1;
    }

    const size_t   pitch = xdna_ing_w_pitch(K, sub, blk);
    const size_t   w_off = (size_t) XDNA_ING_HEAD_WORDS * 4;
    const size_t   a_off = w_off + (size_t) N * pitch;
    const uint32_t nkb   = (uint32_t) (K / (int) sub);
    const size_t   s_off = a_off + (size_t) ntoks * K;
    const size_t   packet = s_off + (size_t) ntoks * 4 + (size_t) ntoks * nkb * 4;
    const size_t   live_out = (size_t) ntoks * N * sizeof(float);

    std::vector<float> row;
    if (requant) {
        row.assign((size_t) K, 0.0f);
    }

    std::memset(pack, 0, packet);

    const uint32_t head[XDNA_ING_HEAD_WORDS] = {
        /*  0  */ XDNA_ING_MAGIC,
        /*  1  */ fmt,
        /*  2  */ seq,
        /*  3  */ (uint32_t) row0,
        /*  4  */ (uint32_t) nrows,
        /*  5  */ 0u,                            // tok0: the rect starts at 0 in the packet
        /*  6  */ (uint32_t) ntoks,              // ntoks: the live rows, no padded tail
        /*  7  */ (uint32_t) K,
        /*  8  */ nkb,
        /*  9  */ (uint32_t) pitch,
        /* 10  */ (uint32_t) K,                  // a_stride
        /* 11  */ (uint32_t) N,                  // y_pitch
        /* 12  */ 0u,                            // expert_rows
        /* 13  */ 0u,                            // expert_id
        /* 14  */ blk == 9 ? 0x3F800000u : 0u,   // nvfp4: ggml's ue4m3 scales are absolute, gscale 1.0
        /* 15  */ 0u,                            // flags
    };
    std::memcpy((void *) pack, head, sizeof(head));

    for (int n = 0; n < nrows; ++n) {
        const uint8_t * wsrc = wbytes + (size_t) n * row_bytes;
        uint8_t *       wdst = pack + w_off + (size_t) n * pitch;
        if (requant) {
            qfns->to_float(wsrc, row.data(), K);
            q8->from_float_ref(row.data(), wdst, K);
        } else {
            xdna_ing_repack(lane, wsrc, K, wdst);
        }
    }

    // the grid is biased by 127, so the core's int8 operand is the exact value
    // and the 127 * weight-sum correction the CPU lanes carry stays folded out
    for (int m = 0; m < ntoks; ++m) {
        uint8_t *   grow = pack + a_off + (size_t) m * K;
        const float * xr = x + (size_t) m * x_stride;
        for (int k = 0; k < K; ++k) {
            const float q = xr[k] * (float) XDNA_ING_GRID;
            grow[k] = (uint8_t) (XDNA_ING_GRID + (q < -127.0f ? -127.0f : (q > 127.0f ? 127.0f : q)));
        }
    }
    const float ascale = 1.0f / (float) XDNA_ING_GRID;
    for (int m = 0; m < ntoks; ++m) {
        std::memcpy(pack + s_off + (size_t) m * 4, &ascale, sizeof(ascale));
    }
    // the sums run stays zero: the core takes the 127 bias out of the grid itself

    xdna_bo_observed(bo_out, live_out);
    xdna_h2d(bo_in, pack, 0, packet);
    return 0;
}



// the kernel slot that will read a packed copy of a K x N weight: the largest M
// among the matching slots, so one packed copy serves every plan that picks a
// smaller chunk
static bool xdna_geom_for(ggml_backend_xdnawin_device_context * dev, int64_t K, int64_t N, struct ggml_xdnawin_geom * out) {
    if (!dev || xdna_engine_of(dev->rt) != 1) {
        return false;
    }
    int best = 0;
    for (const ggml_backend_xdnawin_rt_geom & rg : dev->geoms) {
        // an ingestion slot reads the container per submission and a universal
        // slot requantizes per band at staging time, so neither stands in for a
        // gemm slot's packed weight copy here
        if (xdna_is_ingest(rg.g) || xdna_is_universal(rg.g)) {
            continue;
        }
        if ((int64_t) rg.g.K == K && (int64_t) rg.g.N == N && rg.g.M > best && xdna_geom_fit(rg.g.M, rg.g.N, rg.g.K)) {
            best = rg.g.M;
            *out = rg.g;
        }
    }
    return best > 0;
}

// whether any slot on the device reads a packed weight copy: an ingestion-only
// device keeps its weights where llama.cpp put them and streams one tile's
// container per submission, so building a packed copy for it would spend a BO
// nothing ever reads
static bool xdna_has_packed_slot(ggml_backend_xdnawin_device_context * dev) {
    if (!dev || xdna_engine_of(dev->rt) != 1) {
        return false;
    }
    for (const ggml_backend_xdnawin_rt_geom & rg : dev->geoms) {
        if (!xdna_is_ingest(rg.g) && !xdna_is_universal(rg.g)) {
            return true;
        }
    }
    return false;
}

// L2: the packed operand feed and the tiled output order, shared by both
// deployment targets. the layouts are the ones the verified kernel loads
// (XDNA1_NOTES sections 8, 9) and the ones probe/sim_core.py models.
static int8_t xdna_quant8(float v) {
    const float q = v * 127.0f;
    return (int8_t) (q < -127.0f ? -127.0f : (q > 127.0f ? 127.0f : q));
}

// the staging row walks: a band's max-abs scan, the clamped scaled float -> int8
// conversion, and one tile's 8-float add into the accumulator. ggml rows are
// contiguous f32 (nb[0] is always 4 bytes), so the vectors cover the values and
// only the row addressing stays stride-generic
#ifdef __AVX512F__
static float xdna_maxabs_row(const float * row, int n) {
    const __m512 sign = _mm512_set1_ps(-0.0f);
    __m512 acc = _mm512_setzero_ps();
    int k = 0;
    for (; k + 16 <= n; k += 16) {
        const __m512 v = _mm512_loadu_ps(row + k);
        acc = _mm512_max_ps(acc, _mm512_andnot_ps(sign, v));
    }
    float mx = _mm512_reduce_max_ps(acc);
    for (; k < n; ++k) {
        const float a = row[k] < 0.0f ? -row[k] : row[k];
        if (a > mx) {
            mx = a;
        }
    }
    return mx;
}

static void xdna_quant_row(int8_t * out, const float * row, int n, float s) {
    const __m512 vs = _mm512_set1_ps(s);
    const __m512 lo = _mm512_set1_ps(-127.0f);
    const __m512 hi = _mm512_set1_ps(127.0f);
    int k = 0;
    for (; k + 16 <= n; k += 16) {
        __m512 v = _mm512_mul_ps(_mm512_loadu_ps(row + k), vs);
        v = _mm512_min_ps(_mm512_max_ps(v, lo), hi);
        const __m512i vi = _mm512_cvttps_epi32(v);
        int32_t tmp[16];
        _mm512_storeu_si512((void *) tmp, vi);
        for (int j = 0; j < 16; ++j) {
            out[k + j] = (int8_t) tmp[j];
        }
    }
    for (; k < n; ++k) {
        const float q = row[k] * s;
        out[k] = (int8_t) (q < -127.0f ? -127.0f : (q > 127.0f ? 127.0f : q));
    }
}

static inline void xdna_tile_add(float * dst, const float * src) {
    const __m256 a = _mm256_loadu_ps(dst);
    const __m256 b = _mm256_loadu_ps(src);
    _mm256_storeu_ps(dst, _mm256_add_ps(a, b));
}
#else
static float xdna_maxabs_row(const float * row, int n) {
    float mx = 0.0f;
    for (int k = 0; k < n; ++k) {
        const float a = row[k] < 0.0f ? -row[k] : row[k];
        if (a > mx) {
            mx = a;
        }
    }
    return mx;
}

static void xdna_quant_row(int8_t * out, const float * row, int n, float s) {
    for (int k = 0; k < n; ++k) {
        const float q = row[k] * s;
        out[k] = (int8_t) (q < -127.0f ? -127.0f : (q > 127.0f ? 127.0f : q));
    }
}

static inline void xdna_tile_add(float * dst, const float * src) {
    for (int t = 0; t < XDNA_MMUL_T; ++t) {
        dst[t] += src[t];
    }
}
#endif

void xdna_pack_weight(int8_t * feed, const int8_t * w, int M, int N, int K) {
    const int kt = K / XDNA_MMUL_S;
    const int nt = N / XDNA_MMUL_T;

    for (int kb = 0; kb < kt; ++kb) {
        for (int ni = 0; ni < nt; ++ni) {
            int8_t * tile = feed + (size_t) (kb * nt + ni) * (XDNA_MMUL_S * XDNA_MMUL_T);
            for (int t = 0; t < XDNA_MMUL_T; ++t) {
                const int n = ni * XDNA_MMUL_T + t;
                for (int s = 0; s < XDNA_MMUL_S; ++s) {
                    tile[s * XDNA_MMUL_T + t] = w[(size_t) n * K + kb * XDNA_MMUL_S + s];
                }
            }
        }
    }
}

void xdna_pack_acts(int8_t * feed, const int8_t * x, int M, int N, int K) {
    const int kt = K / XDNA_MMUL_S;
    const int mt = M / XDNA_MMUL_R;
    const size_t x_off = xdna_x_off(M, N, K);

    for (int mi = 0; mi < mt; ++mi) {
        for (int kb = 0; kb < kt; ++kb) {
            int8_t * tile = feed + x_off + (size_t) (mi * kt + kb) * (XDNA_MMUL_R * XDNA_MMUL_S);
            for (int r = 0; r < XDNA_MMUL_R; ++r) {
                const int m = mi * XDNA_MMUL_R + r;
                for (int s = 0; s < XDNA_MMUL_S; ++s) {
                    tile[r * XDNA_MMUL_S + s] = x[(size_t) m * K + kb * XDNA_MMUL_S + s];
                }
            }
        }
    }
}

void xdna_unpack_out(float * y, const int32_t * out, int M, int N, int K) {
    const int nt = N / XDNA_MMUL_T;
    const int mt = M / XDNA_MMUL_R;

    for (int mi = 0; mi < mt; ++mi) {
        for (int ni = 0; ni < nt; ++ni) {
            for (int r = 0; r < XDNA_MMUL_R; ++r) {
                for (int t = 0; t < XDNA_MMUL_T; ++t) {
                    const size_t j = ((size_t) (mi * nt + ni) * XDNA_MMUL_R + r) * XDNA_MMUL_T + t;
                    y[(size_t) (mi * XDNA_MMUL_R + r) * N + ni * XDNA_MMUL_T + t] = (float) out[j] * XDNA_QSCALE;
                }
            }
        }
    }
}

// pre-pack one submission's activation tile from a float row grid: the live
// rows of a (chunk, k band) rect quantized per 4-token band and tile-packed
// into the packet's X run once, so every output column group that walks this
// tile copies the same bytes instead of requantizing it. rows past the live
// rect stay zero in the tile grid and contribute nothing to the dot, and only
// the live rows are visited. bands count KSLICE slabs, and X lands per chain
// row quarter so each core's slice copy is one contiguous run
static void xdna_uni_pack_core(const float * xs, int64_t row_elems, int64_t c0, int64_t rows, int64_t kb,
                               const struct ggml_xdnawin_geom & g, int8_t * xtiles, float * sa,
                               int8_t * scratch) {
    const int M = g.M;
    const int K = XDNA_UNI_KSLICE;   // kb counts KSLICE bands, not the geom slot's K
    const int mt = M / XDNA_MMUL_R;
    const int kt = K / XDNA_MMUL_S;                    // 8 k blocks per band
    const int kbq = kt / XDNA_UNI_KSPLIT;              // 2 k blocks per row quarter
    const int xq = XDNA_UNI_X_BYTES / XDNA_UNI_KSPLIT; // 1024 B per row quarter

    // a partial chunk clears its tile once so the padded rows stay zero; a full
    // chunk writes every run and needs no zeroing at all
    if (rows < M) {
        std::memset(xtiles, 0, (size_t) K * M);
    }
    for (int mi = 0; mi < mt; ++mi) {
        float mx = 0.0f;
        for (int r = 0; r < XDNA_MMUL_R; ++r) {
            const int m = mi * XDNA_MMUL_R + r;
            if (m >= rows) {
                continue;
            }
            const float * xr = xs + (size_t) (c0 + m) * row_elems + (size_t) kb * K;
            const float a = xdna_maxabs_row(xr, K);
            if (a > mx) {
                mx = a;
            }
        }
        sa[mi] = mx > 0.0f ? 127.0f / mx : 0.0f;
        if (sa[mi] <= 0.0f) {
            continue;
        }
        for (int r = 0; r < XDNA_MMUL_R; ++r) {
            const int m = mi * XDNA_MMUL_R + r;
            if (m >= rows) {
                continue;
            }
            const float * xr = xs + (size_t) (c0 + m) * row_elems + (size_t) kb * K;
            xdna_quant_row(scratch, xr, K, sa[mi]);
            // the row's runs land in its MMUL tile: (quarter, mi, k block)
            // tiles of R x S codes, this row's r-th code row inside each
            for (int s8 = 0; s8 < kt; ++s8) {
                std::memcpy(xtiles + (size_t) (s8 / kbq) * xq
                          + ((size_t) mi * kbq + s8 % kbq) * (XDNA_MMUL_R * XDNA_MMUL_S)
                          + (size_t) r * XDNA_MMUL_S,
                            scratch + (size_t) s8 * XDNA_MMUL_S, XDNA_MMUL_S);
            }
        }
    }
}

static void xdna_uni_pack_acts(const ggml_tensor * src1, int64_t c0, int64_t rows, int64_t kb,
                               const struct ggml_xdnawin_geom & g, int8_t * xtiles, float * sa,
                               int8_t * scratch) {
    xdna_uni_pack_core((const float *) src1->data, src1->nb[1] / (int64_t) sizeof(float),
                       c0, rows, kb, g, xtiles, sa, scratch);
}

// format and stage one universal launch: four packets, one per column, written
// straight into the feed BO's host view. the activation tile arrives pre-packed
// (see xdna_uni_pack_acts), so a launch assembles each packet by memcpys of the
// shared X block plus the column's cached W block; only a weight that never
// went through the load-time cache pays a live requantization here. the head
// names int8 fmt and the deferred scale count per slice, the scales carry the
// per-band operand products (the chain rows split K, so nothing folds out), and
// the payload is the same tile-packed W and X the gemm feed uses. xstride is
// the tile gap between consecutive slices for a fixed chunk in the pre-packed
// grid
// col_stride is the packets one column owns in the feed (M for a folded launch,
// ktiles for the unfolded base); chunk_pkt_off is where this chunk's ktiles
// packets sit inside that column, so a fold packs chunk c0's packets at 0,
// c0+1's at ktiles, and so on. the payload copy below is unchanged: xtiles/sa
// already point at this chunk's pre-packed activations
static void xdna_uni_stage(const ggml_tensor * src0, int64_t kb_base, int ktiles, int64_t ng, int cols,
                           const struct ggml_xdnawin_geom & g, uint8_t * pack,
                           const ggml_backend_xdnawin_uni_w * uni, const int8_t * xtiles,
                           const float * sa, int64_t xstride, const void * wdata,
                           int col_stride, int chunk_pkt_off) {
    const int M = g.M;
    const int N = g.N;
    const int nk = XDNA_UNI_KSLICE;
    const int kpack = g.K / nk;

    const int mt = M / XDNA_MMUL_R;   // activation bands (4 tokens)
    const int nt = N / XDNA_MMUL_T;   // weight bands (8 outputs)

    const size_t row_bytes = ggml_row_size(src0->type, src0->ne[0]);
    const struct ggml_type_traits * qfns = ggml_get_type_traits(src0->type);
    const size_t band_bytes = (size_t) (nk / qfns->blck_size) * qfns->type_size;

    const int nb = mt * nt;           // deferred scale slots per slice
    const size_t head = XDNA_UNI_HEAD_BYTES;
    const size_t scales_b = (size_t) kpack * XDNA_UNI_SCALE_WORDS * 4;
    const size_t pkt = head + scales_b + (size_t) kpack * (XDNA_UNI_W_BYTES + XDNA_UNI_X_BYTES);

    // one packet per (column, k tile), laid out column major: column c's ktiles
    // packets are contiguous so the patched feed BD reads the whole group in one
    // transfer, and packet ki carries k band kb_base + ki
    for (int c = 0; c < XDNA_UNI_COLS; ++c) {
        const int64_t ni = ng + c;

        for (int ki = 0; ki < ktiles; ++ki) {
            uint8_t * p = pack + ((size_t) c * col_stride + chunk_pkt_off + ki) * pkt;
            const int64_t kb = kb_base + ki;

            if (c >= cols) {
                std::memset(p, 0, pkt);
                continue;
            }

            // head: fmt, deferred scale slots per slice, k base, global scale, then padding
            std::memset(p, 0, head);
            p[0] = 0;                       // fmt0 int8
            p[1] = (uint8_t) nb;            // deferred scale slots per slice
            const uint16_t k_base = 0;      // the slices carry k, the slot covers the launch's k
            std::memcpy(p + 2, &k_base, sizeof(k_base));
            const float gscale = 1.0f;
            std::memcpy(p + 8, &gscale, sizeof(gscale));   // the core reads the f32 at byte 8

            for (int ks = 0; ks < kpack; ++ks) {
                const int64_t band = kb * kpack + ks;   // the 64-k band this slice covers
                // activation scales for this slice's k band
                const float * sa_ks = sa + ((size_t) ki * kpack + ks) * xstride * mt;
                uint8_t * wdst = p + head + scales_b + (size_t) ks * (XDNA_UNI_W_BYTES + XDNA_UNI_X_BYTES);

                // the slice's band scales and W block: from the load-time cache when the
                // tensor has one, otherwise encoded here for a weight that never went
                // through the buffer's set path
                const float * sw_src = NULL;
                const bool cached = uni && (int) uni->ntiles > ni && (int) uni->ktiles > band;
                if (cached) {
                    const size_t boff = ((size_t) band * uni->ntiles + (size_t) ni) * uni->blk;
                    std::memcpy(wdst, uni->codes.data() + boff, uni->blk);
                    sw_src = uni->scales.data() + ((size_t) band * uni->ntiles + (size_t) ni) * uni->nb;
                } else if (qfns->to_float) {
                    // quantize this slice's N outputs per 8-output band
                    std::vector<int8_t> wq((size_t) nk * N);
                    std::vector<float>  row(nk);
                    std::vector<float>  sw(nt);
                    for (int ni_l = 0; ni_l < nt; ++ni_l) {
                        float mx = 0.0f;
                        for (int t = 0; t < XDNA_MMUL_T; ++t) {
                            const int64_t nn = ni * N + ni_l * XDNA_MMUL_T + t;
                            qfns->to_float((const uint8_t *) wdata + (size_t) nn * row_bytes + (size_t) band * band_bytes,
                                           row.data(), nk);
                            const float a = xdna_maxabs_row(row.data(), nk);
                            if (a > mx) {
                                mx = a;
                            }
                        }
                        const float s = mx > 0.0f ? 127.0f / mx : 0.0f;
                        sw[ni_l] = s;
                        for (int t = 0; t < XDNA_MMUL_T; ++t) {
                            const int n = ni_l * XDNA_MMUL_T + t;
                            const int64_t nn = ni * N + n;
                            qfns->to_float((const uint8_t *) wdata + (size_t) nn * row_bytes + (size_t) band * band_bytes,
                                           row.data(), nk);
                            if (s > 0.0f) {
                                xdna_quant_row(wq.data() + (size_t) n * nk, row.data(), nk, s);
                            } else {
                                std::memset(wq.data() + (size_t) n * nk, 0, nk);
                            }
                        }
                    }
                    xdna_pack_weight((int8_t *) (wdst), wq.data(), M, N, nk);
                    sw_src = sw.data();
                }
                if (!sw_src) {
                    std::memset(p + head + (size_t) ks * XDNA_UNI_SCALE_WORDS * 4, 0, (size_t) XDNA_UNI_SCALE_WORDS * 4);
                    std::memset(wdst, 0, XDNA_UNI_W_BYTES + XDNA_UNI_X_BYTES);
                    continue;
                }

                // deferred scales: one per accumulator tile. a code is value*scale, so
                // the true operand value is code/scale and the dot carries the
                // reciprocal of both band scales; the chain rows split K, so the
                // partials sum straight with no multicast factor to fold out
                for (int mi = 0; mi < mt; ++mi) {
                    for (int ni_l = 0; ni_l < nt; ++ni_l) {
                        const float s = (sa_ks[mi] > 0.0f && sw_src[ni_l] > 0.0f)
                                            ? 1.0f / (sa_ks[mi] * sw_src[ni_l])
                                            : 0.0f;
                        std::memcpy(p + head + (size_t) ks * XDNA_UNI_SCALE_WORDS * 4 + (size_t) (mi * nt + ni_l) * 4, &s, sizeof(s));
                    }
                }

                // payload: the pre-packed activation slab for this slice, tile-packed
                // per chain row quarter (quarter ks is a contiguous 1024 B block)
                std::memcpy(wdst + XDNA_UNI_W_BYTES,
                            xtiles + ((size_t) ki * kpack + ks) * xstride * XDNA_UNI_X_BYTES,
                            XDNA_UNI_X_BYTES);
            }
        }
    }
}

// the universal path: one packet ABI, the activations pre-packed once per
// (chunk, k band) and the weights streamed from the load-time cache per band.
// a launch moves four packets, one per column, each carrying K / KSLICE k
// slices, and each column's four compute rows multicast-consume its packet
// while owning one quarter of a slice's K, so the chain sums the partials
// straight and the host folds nothing out. the four columns are consecutive
// output tiles; the k slots are separate submissions summed on the host
// because the deferred scales carry no k axis
static int xdna_run_universal(ggml_backend_xdnawin_device_context * dev, ggml_tensor * node,
                              const struct xdna_plan & plan) {
    const ggml_backend_xdnawin_rt_geom & rt = dev->geoms[plan.geom];
    const struct ggml_xdnawin_geom & g = rt.g;
    const int M = g.M;
    const int N = g.N;
    const int K = g.K;

    const ggml_tensor * src0 = node->src[0];
    const ggml_tensor * src1 = node->src[1];

    // the weight tensor's repacked sidecar. the weights live in the CPU buffer
    // llama.cpp gave their layer, so the entry is looked up on the device and
    // built on first use: the first token pays the encode, every later token
    // copies the cached block. a tensor that cannot be cached (an ultra-low-bit
    // container, extents that do not factor the slot) stays NULL and staging
    // requantizes it live
    ggml_backend_xdnawin_uni_w * uni = NULL;
    {
        std::lock_guard<std::mutex> lock(dev->uni_mtx);
        for (ggml_backend_xdnawin_uni_w & c : dev->uni) {
            if (c.tensor == src0 && c.expert == 0) {
                uni = &c;
                break;
            }
        }
        if (!uni && xdna_uni_type_ok(src0->type) && src0->ne[0] % g.K == 0 && src0->ne[1] % g.N == 0) {
            dev->uni.push_back({ src0, 0 });
            xdna_trace("sidecar build tensor %p", (const void *) src0);
            const auto t_side = std::chrono::steady_clock::now();
            xdna_build_uni_w(dev->uni.back(), src0, src0->data, g);
            if (xdna_perf_on) {
                dev->perf_sidecar_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t_side).count();
            }
            uni = &dev->uni.back();
        }
    }

    const int64_t n_out = node->ne[0];
    const int64_t n_tok = node->ne[1];

    void * run = rt.run[0];
    if (!run) {
        return -1;
    }
    for (int s = 0; s < XDNA_UNI_RING; ++s) {
        if (!dev->bo_in_u[s]) {
            return -1;
        }
        for (int c = 0; c < XDNA_UNI_COLS; ++c) {
            if (!dev->bo_out_u[s][c]) {
                return -1;
            }
        }
    }

    const size_t pkt_b = xdna_uni_pkt_bytes(g.K);
    const int kt_max = XDNA_UNI_MAX_KTILES;
    const int k_groups = (int) ((plan.k_tiles + kt_max - 1) / kt_max);
    xdna_trace("run_universal: node [%lld x %lld] k_tiles %d chunks %d k_groups %d n_tiles %lld",
               (long long) node->ne[0], (long long) node->ne[1], (int) plan.k_tiles, (int) plan.chunks,
               k_groups, (long long) plan.n_tiles);

    // pre-pack every (chunk, k band) activation tile once for the node: the
    // column-group walk below visits the same tile for every ng, so the quantize
    // and tile-pack cost is paid once per node instead of once per group
    const int mt = M / XDNA_MMUL_R;
    const int nt = N / XDNA_MMUL_T;
    const int kpack = g.K / XDNA_UNI_KSLICE;
    const int64_t subs = (int64_t) plan.k_tiles * kpack * plan.chunks;

    std::vector<int8_t> xact((size_t) subs * XDNA_UNI_KSLICE * M);
    std::vector<float>  xsc((size_t) subs * mt);
    std::vector<int8_t> act_scratch(XDNA_UNI_KSLICE);

    const auto t_mark = std::chrono::steady_clock::now();
    for (int64_t t = 0; t < subs; ++t) {
        const int64_t kb64 = t / plan.chunks;
        const int64_t ck = t % plan.chunks;
        xdna_uni_pack_acts(src1, ck * plan.chunk, xdna_chunk_rows(plan, n_tok, ck), kb64, g,
                           xact.data() + (size_t) t * XDNA_UNI_KSLICE * M, xsc.data() + (size_t) t * mt,
                           act_scratch.data());
    }
    if (xdna_perf_on) {
        dev->perf_pack_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t_mark).count();
    }

    // staging assembles each launch straight in the ring BO's mapped host page;
    // a BO without a host view keeps one staging page and pushes it per submit
    const size_t feed_cap = (size_t) XDNA_UNI_COLS * XDNA_UNI_MAX_FOLD * pkt_b;
    std::vector<uint8_t> staging(feed_cap, 0);
    uint8_t * stage[XDNA_UNI_RING];
    for (int s = 0; s < XDNA_UNI_RING; ++s) {
        stage[s] = (uint8_t *) xdna_map(dev->bo_in_u[s]);
        if (!stage[s]) {
            stage[s] = staging.data();
        }
    }

    // raw holds one fold's output rects: fold_m = fc * fng * kt_this, capped at
    // MAX_FOLD
    std::vector<float> raw((size_t) XDNA_UNI_MAX_FOLD * XDNA_UNI_OUT_WORDS);
    std::vector<float> acc((size_t) n_tok * n_out, 0.0f);

    // the per-column XDNA_UNI_MAX_FOLD budget is shared between the chunk walk
    // (fc) and the column-group walk (fng): one launch moves fold_m = fc * fng *
    // kt_this packets per column. when the chunks already fill a full chunk-fold
    // there is no room to fold ng and the chunk walk splits as before; when they
    // do not, the leftover budget folds contiguous column groups into the same
    // launch and the ng loop steps by XDNA_UNI_COLS * fng
    const int kt_eff = (int) std::min<int64_t>(kt_max, plan.k_tiles);
    int fng = 1;
    const int64_t chunk_budget = (int64_t) plan.chunks * kt_eff;
    if (chunk_budget <= XDNA_UNI_MAX_FOLD) {
        fng = (int) (XDNA_UNI_MAX_FOLD / chunk_budget);
        if (fng < 1) {
            fng = 1;
        }
    }

    for (int64_t ng = 0; ng < plan.n_tiles; ng += (int64_t) XDNA_UNI_COLS * fng) {
        std::fill(acc.begin(), acc.end(), 0.0f);
        const int64_t tiles_left = plan.n_tiles - ng;
        const int cols_all = (int) std::min<int64_t>((int64_t) XDNA_UNI_COLS * fng, tiles_left);

        for (int kg = 0; kg < k_groups; ++kg) {
            const int64_t kb_base = (int64_t) kg * kt_max;
            const int kt_this = (int) std::min<int64_t>(kt_max, plan.k_tiles - kb_base);
            // chunks per folded launch: the most that keeps the budget available
            const int fold_chunks = std::max(1, XDNA_UNI_MAX_FOLD / kt_this);
            const int64_t n_fold = (plan.chunks + fold_chunks - 1) / fold_chunks;
            xdna_trace("ng %lld kg %d kt %d fng %d folds %lld", (long long) ng, kg, kt_this, fng, (long long) n_fold);

            for (int64_t f = 0; f < n_fold; ++f) {
                const int64_t c0 = f * fold_chunks;               // first chunk in this fold
                const int64_t fc = std::min((int64_t) fold_chunks, plan.chunks - c0);
                // column groups this launch covers: capped by the tiles left and by
                // the packet budget fc * fng_launch * kt_this <= MAX_FOLD
                int fng_launch = (int) std::min<int64_t>((int64_t) fng, (tiles_left + XDNA_UNI_COLS - 1) / XDNA_UNI_COLS);
                while (fng_launch > 1 && (int64_t) fc * fng_launch * kt_this > XDNA_UNI_MAX_FOLD) {
                    --fng_launch;
                }
                const int fold_m = (int) ((int64_t) fc * fng_launch * kt_this);  // packets per column
                if (xdna_set_fold(run, fold_m) != 0) {
                    return -1;
                }
                // one submission per fold: the queue retires after this launch
                xdna_exec_arm(run, 1);

                const int s = (int) (f % XDNA_UNI_RING);
                const size_t feed_b = (size_t) XDNA_UNI_COLS * fold_m * pkt_b;
                const size_t out_b = (size_t) fold_m * XDNA_UNI_OUT_WORDS * sizeof(float);

                const auto t_stage = std::chrono::steady_clock::now();
                for (int cg = 0; cg < fng_launch; ++cg) {
                    const int64_t ng_g = ng + (int64_t) cg * XDNA_UNI_COLS;
                    const int cols_g = (int) std::min<int64_t>(XDNA_UNI_COLS, plan.n_tiles - ng_g);
                    for (int64_t ci = 0; ci < fc; ++ci) {
                        const int64_t ck = c0 + ci;
                        // this column group's fc * kt_this packets sit at
                        // cg * fc * kt_this inside each column; within that block
                        // chunk ci's kt_this packets start at ci * kt_this
                        xdna_uni_stage(src0, kb_base, kt_this, ng_g, cols_g, g, stage[s], uni,
                                       xact.data() + ((size_t) kb_base * kpack * plan.chunks + ck) * XDNA_UNI_KSLICE * M,
                                       xsc.data() + ((size_t) kb_base * kpack * plan.chunks + ck) * mt,
                                       plan.chunks, src0->data, fold_m,
                                       (int) ((int64_t) cg * fc * kt_this + ci * kt_this));
                    }
                }
                xdna_h2d(dev->bo_in_u[s], stage[s], 0, feed_b);
                if (xdna_perf_on) {
                    dev->perf_stage_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t_stage).count();
                }
                // bound each output BO's stamp window to the rects this fold
                // fills: the BO is reserved for MAX_FOLD, so the never-written
                // tail stays unstamped and a later whole-BO poll sees no stamp
                for (int c = 0; c < XDNA_UNI_COLS; ++c) {
                    xdna_bo_observed(dev->bo_out_u[s][c], out_b);
                }
                // facade xdna_bind adds XDNA_ARG_FEED(3): ordinal 0 -> arg 3 (feed),
                // ordinal 1..4 -> args 4..7 (out BOs). scalars+instr bound at run ctor.
                xdna_bind(run, 0, dev->bo_in_u[s]);
                for (int c = 0; c < XDNA_UNI_COLS; ++c) {
                    xdna_bind(run, c + 1, dev->bo_out_u[s][c]);
                }

                // a long stream of starts can still leave ERT command slots on
                // the handle; refreshing it every 512 launches caps that
                // accumulation
                if (dev->uni_launches >= 512) {
                    xdna_trace("refresh: %d one-shot launches on the handle", dev->uni_launches);
                    if (xdna_refresh_run(run) != 0) {
                        return -1;
                    }
                    dev->uni_launches = 0;
                }

                const auto t_exec = std::chrono::steady_clock::now();
                if (xdna_exec(run) != 0) {
                    return -1;
                }
                if (xdna_perf_on) {
                    dev->perf_exec_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t_exec).count();
                }
                dev->submits++;
                dev->uni_launches++;
                int64_t rows_fold = 0;
                for (int64_t ci = 0; ci < fc; ++ci) {
                    rows_fold += xdna_chunk_rows(plan, n_tok, c0 + ci);
                }
                dev->rows += (int64_t) cols_all * rows_fold;
                dev->padded_rows += (int64_t) cols_all * rows_fold;

                // drain: one wait + d2h per column, then scatter the fold's
                // fold_m rects. rect m_fold is packet m_fold, which is column
                // group cg = m_fold / (fc * kt_this), chunk ci = (m_fold % (fc *
                // kt_this)) / kt_this and k tile ki = m_fold % kt_this; the node's
                // output tile is ng + cg * XDNA_UNI_COLS + c. only the chunk's
                // live rows unpack and the k tiles sum straight
                for (int c = 0; c < XDNA_UNI_COLS; ++c) {
                    const auto t_w = std::chrono::steady_clock::now();
                    if (xdna_wait(run, -1) != 0) {
                        return -1;
                    }
                    const auto t_d = std::chrono::steady_clock::now();
                    xdna_d2h(dev->bo_out_u[s][c], raw.data(), 0, out_b);
                    const auto t_e = std::chrono::steady_clock::now();
                    if (xdna_perf_on) {
                        dev->perf_page_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t_d - t_w).count();
                        dev->perf_d2h_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t_e - t_d).count();
                        dev->perf_read_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t_e - t_w).count();
                    }
                    const auto t_unpack = std::chrono::steady_clock::now();
                    const int64_t per_cg = (int64_t) fc * kt_this;
                    for (int m_fold = 0; m_fold < fold_m; ++m_fold) {
                        const int64_t cg = m_fold / per_cg;
                        const int64_t rem = m_fold % per_cg;
                        const int64_t ck = c0 + rem / kt_this;
                        const int64_t ni = ng + cg * XDNA_UNI_COLS + c;
                        if (ni >= plan.n_tiles) {
                            continue;
                        }
                        const int64_t rows = xdna_chunk_rows(plan, n_tok, ck);
                        const int64_t c0_tok = ck * plan.chunk;
                        const float * rect = raw.data() + (size_t) m_fold * XDNA_UNI_OUT_WORDS;
                        for (int64_t m = 0; m < rows; ++m) {
                            const int mi = (int) m / XDNA_MMUL_R;
                            const int r = (int) m % XDNA_MMUL_R;
                            float * dst = acc.data() + (size_t) (c0_tok + m) * n_out + (size_t) ni * N;
                            for (int ni_l = 0; ni_l < nt; ++ni_l) {
                                const float * src = rect + ((size_t) (mi * nt + ni_l) * XDNA_MMUL_R + r) * XDNA_MMUL_T;
                                xdna_tile_add(dst + (size_t) ni_l * XDNA_MMUL_T, src);
                            }
                        }
                    }
                    if (xdna_perf_on) {
                        dev->perf_drain_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - t_unpack).count();
                    }
                }
            }
        }

        for (int64_t m = 0; m < n_tok; ++m) {
            for (int c = 0; c < cols_all; ++c) {
                const int64_t ni = ng + c;
                std::memcpy((char *) node->data + (size_t) m * node->nb[1] + (size_t) ni * N * sizeof(float),
                            acc.data() + (size_t) m * n_out + (size_t) ni * N,
                            (size_t) N * sizeof(float));
            }
        }
    }

    return 0;
}

// MUL_MAT_ID on the universal slot: ids [n_expert_used, n_tokens] routes each
// (slot, token) pair to one slice of the stacked [K, N, n_experts] weights.
// bucket the pairs by expert, run one node per expert that received rows
// through the same ring against that expert's lazily packed sidecar, and
// scatter the rows back at their (slot, token) byte offsets in the node
static int xdna_run_universal_id(ggml_backend_xdnawin_device_context * dev, ggml_tensor * node,
                                 const struct xdna_plan & plan) {
    const ggml_backend_xdnawin_rt_geom & rt = dev->geoms[plan.geom];
    const struct ggml_xdnawin_geom & g = rt.g;
    const int M = g.M;
    const int N = g.N;
    const int K = g.K;

    const ggml_tensor * src0 = node->src[0];
    const ggml_tensor * src1 = node->src[1];
    const ggml_tensor * ids  = node->src[2];

    const int64_t n_out   = node->ne[0];
    const int64_t n_slots = node->ne[1];
    const int64_t n_tok   = node->ne[2];
    const int64_t n_exp   = src0->ne[2];

    void * run = rt.run[0];
    if (!run) {
        return -1;
    }
    for (int s = 0; s < XDNA_UNI_RING; ++s) {
        if (!dev->bo_in_u[s]) {
            return -1;
        }
        for (int c = 0; c < XDNA_UNI_COLS; ++c) {
            if (!dev->bo_out_u[s][c]) {
                return -1;
            }
        }
    }

    // routed pairs grouped by expert: rows_of[e] .. rows_of[e + 1] is expert
    // e's row range and the parallel arrays name the pair behind each gathered
    // row; the scan order (token outer, slot inner) is the order the gather,
    // the band quantization and the scatter all walk
    const int64_t pairs = n_slots * n_tok;
    std::vector<int64_t> rows_of((size_t) n_exp + 1, 0);
    std::vector<int32_t> slot_of((size_t) pairs);
    std::vector<int32_t> tok_of((size_t) pairs);
    {
        const int32_t * id_el = (const int32_t *) ids->data;
        const int64_t ids_rs = ids->nb[1] / (int64_t) ggml_type_size(GGML_TYPE_I32);
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t s = 0; s < n_slots; ++s) {
                const int32_t e = id_el[s + t * ids_rs];
                if (e < 0 || e >= n_exp) {
                    GGML_ABORT("%s: %s routes pair (%lld, %lld) to expert %d of %lld\n",
                               __func__, node->name, (long long) s, (long long) t,
                               (int) e, (long long) n_exp);
                }
                ++rows_of[e + 1];
            }
        }
        for (int64_t e = 0; e < n_exp; ++e) {
            rows_of[e + 1] += rows_of[e];
        }
        std::vector<int64_t> cur(rows_of.begin(), rows_of.end());
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t s = 0; s < n_slots; ++s) {
                const int32_t e = id_el[s + t * ids_rs];
                const int64_t at = cur[e]++;
                slot_of[at] = (int32_t) s;
                tok_of[at]  = (int32_t) t;
            }
        }
    }

    // the submission budget is charged on the real chunks, so count them first
    int64_t live_chunks = 0;
    for (int64_t e = 0; e < n_exp; ++e) {
        live_chunks += (rows_of[e + 1] - rows_of[e] + M - 1) / M;
    }
    const int64_t col_groups = (plan.n_tiles + XDNA_UNI_COLS - 1) / XDNA_UNI_COLS;
    const int k_groups_gate = (int) ((plan.k_tiles + XDNA_UNI_MAX_KTILES - 1) / XDNA_UNI_MAX_KTILES);
    if (live_chunks * k_groups_gate * col_groups > XDNA_MAX_SUBMISSIONS) {
        return -1;
    }

    const size_t pkt_b = xdna_uni_pkt_bytes(g.K);
    const int kt_max = XDNA_UNI_MAX_KTILES;
    const int k_groups = (int) ((plan.k_tiles + kt_max - 1) / kt_max);

    const int mt = M / XDNA_MMUL_R;
    const int nt = N / XDNA_MMUL_T;
    const int kpack = g.K / XDNA_UNI_KSLICE;

    // staging assembles each launch straight in the ring BO's mapped host page;
    // a BO without a host view keeps one staging page and pushes it per submit
    const size_t feed_cap = (size_t) XDNA_UNI_COLS * XDNA_UNI_MAX_FOLD * pkt_b;
    std::vector<uint8_t> staging(feed_cap, 0);
    uint8_t * stage[XDNA_UNI_RING];
    for (int s = 0; s < XDNA_UNI_RING; ++s) {
        stage[s] = (uint8_t *) xdna_map(dev->bo_in_u[s]);
        if (!stage[s]) {
            stage[s] = staging.data();
        }
    }

    // raw holds one fold's output rects: fold_m = fc * kt_this, capped at MAX_FOLD
    std::vector<float> raw((size_t) XDNA_UNI_MAX_FOLD * XDNA_UNI_OUT_WORDS);
    std::vector<float> xg;       // one expert's gathered rows, tensor K floats each
    std::vector<int8_t> xact;    // gathered rows pre-packed per (chunk, k band)
    std::vector<float> xsc;
    std::vector<int8_t> act_scratch(XDNA_UNI_KSLICE);
    std::vector<float> acc;

    const struct ggml_type_traits * tfns = ggml_get_type_traits(src1->type);
    const int64_t b_slots = src1->ne[1];
    const int64_t b_toks  = src1->ne[2];
    const int64_t Kt = src1->ne[0];   // tensor K: the gathered grid holds full rows

    for (int64_t e = 0; e < n_exp; ++e) {
        const int64_t base = rows_of[e];
        const int64_t rows_e = rows_of[e + 1] - base;
        if (!rows_e) {
            continue;
        }
        const int64_t chunks_e = (rows_e + M - 1) / M;

        // gather this expert's activation rows into one contiguous grid: the
        // pair's src1 row follows ggml's broadcast rules, slot modulo ne[1] and
        // token modulo ne[2]; an F16 / BF16 batch converts on the copy
        xg.resize((size_t) rows_e * Kt);
        for (int64_t m = 0; m < rows_e; ++m) {
            const int64_t s = slot_of[base + m];
            const int64_t t = tok_of[base + m];
            const uint8_t * xr = (const uint8_t *) src1->data
                + (s % b_slots) * src1->nb[1] + (t % b_toks) * src1->nb[2];
            float * dst = xg.data() + (size_t) m * Kt;
            if (src1->type == GGML_TYPE_F32) {
                std::memcpy(dst, xr, (size_t) Kt * sizeof(float));
            } else {
                tfns->to_float(xr, dst, Kt);
            }
        }

        // the expert's repacked sidecar, built on first route
        ggml_backend_xdnawin_uni_w * uni = NULL;
        const void * wbase = (const uint8_t *) src0->data + (size_t) e * src0->nb[2];
        {
            std::lock_guard<std::mutex> lock(dev->uni_mtx);
            for (ggml_backend_xdnawin_uni_w & c : dev->uni) {
                if (c.tensor == src0 && c.expert == e) {
                    uni = &c;
                    break;
                }
            }
            if (!uni) {
                dev->uni.push_back({ src0, e });
                ggml_backend_xdnawin_uni_w & c = dev->uni.back();
                const auto t_side = std::chrono::steady_clock::now();
                xdna_build_uni_w(c, src0, wbase, g);
                if (xdna_perf_on) {
                    dev->perf_sidecar_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t_side).count();
                }
                uni = &c;
            }
        }

        // pre-pack every (chunk, k band) activation tile once for this expert
        const int64_t subs = (int64_t) plan.k_tiles * kpack * chunks_e;
        xact.resize((size_t) subs * XDNA_UNI_KSLICE * M);
        xsc.resize((size_t) subs * mt);
        const auto t_mark = std::chrono::steady_clock::now();
        for (int64_t t = 0; t < subs; ++t) {
            const int64_t kb64 = t / chunks_e;
            const int64_t ck = t % chunks_e;
            xdna_uni_pack_core(xg.data(), Kt, ck * M, std::min((int64_t) M, rows_e - ck * M), kb64, g,
                               xact.data() + (size_t) t * XDNA_UNI_KSLICE * M, xsc.data() + (size_t) t * mt,
                               act_scratch.data());
        }
        if (xdna_perf_on) {
            dev->perf_pack_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t_mark).count();
        }

        // the same fold as the MUL_MAT node, over this expert's gathered rows
        acc.assign((size_t) rows_e * n_out, 0.0f);
        const int kt_eff = (int) std::min<int64_t>(kt_max, plan.k_tiles);
        int fng = 1;
        const int64_t chunk_budget = chunks_e * kt_eff;
        if (chunk_budget <= XDNA_UNI_MAX_FOLD) {
            fng = (int) (XDNA_UNI_MAX_FOLD / chunk_budget);
            if (fng < 1) {
                fng = 1;
            }
        }
        for (int64_t ng = 0; ng < plan.n_tiles; ng += (int64_t) XDNA_UNI_COLS * fng) {
            std::fill(acc.begin(), acc.end(), 0.0f);
            const int64_t tiles_left = plan.n_tiles - ng;
            const int cols_all = (int) std::min<int64_t>((int64_t) XDNA_UNI_COLS * fng, tiles_left);

            for (int kg = 0; kg < k_groups; ++kg) {
                const int64_t kb_base = (int64_t) kg * kt_max;
                const int kt_this = (int) std::min<int64_t>(kt_max, plan.k_tiles - kb_base);
                // chunks per folded launch: the most that keeps the budget available
                const int fold_chunks = std::max(1, XDNA_UNI_MAX_FOLD / kt_this);
                const int64_t n_fold = (chunks_e + fold_chunks - 1) / fold_chunks;
                xdna_trace("id ng %lld kg %d kt %d fng %d folds %lld", (long long) ng, kg, kt_this, fng, (long long) n_fold);

                for (int64_t f = 0; f < n_fold; ++f) {
                    const int64_t c0 = f * fold_chunks;           // first chunk in this fold
                    const int64_t fc = std::min((int64_t) fold_chunks, chunks_e - c0);
                    // column groups this launch covers: capped by the tiles left and by
                    // the packet budget fc * fng_launch * kt_this <= MAX_FOLD
                    int fng_launch = (int) std::min<int64_t>((int64_t) fng, (tiles_left + XDNA_UNI_COLS - 1) / XDNA_UNI_COLS);
                    while (fng_launch > 1 && (int64_t) fc * fng_launch * kt_this > XDNA_UNI_MAX_FOLD) {
                        --fng_launch;
                    }
                    const int fold_m = (int) ((int64_t) fc * fng_launch * kt_this);  // packets per column
                    if (xdna_set_fold(run, fold_m) != 0) {
                        return -1;
                    }
                    // one submission per fold: the queue retires after this launch
                    xdna_exec_arm(run, 1);

                    const int s = (int) (f % XDNA_UNI_RING);
                    const size_t feed_b = (size_t) XDNA_UNI_COLS * fold_m * pkt_b;
                    const size_t out_b = (size_t) fold_m * XDNA_UNI_OUT_WORDS * sizeof(float);

                    const auto t_stage = std::chrono::steady_clock::now();
                    for (int cg = 0; cg < fng_launch; ++cg) {
                        const int64_t ng_g = ng + (int64_t) cg * XDNA_UNI_COLS;
                        const int cols_g = (int) std::min<int64_t>(XDNA_UNI_COLS, plan.n_tiles - ng_g);
                        for (int64_t ci = 0; ci < fc; ++ci) {
                            const int64_t ck = c0 + ci;
                            // this column group's fc * kt_this packets sit at
                            // cg * fc * kt_this inside each column; within that block
                            // chunk ci's kt_this packets start at ci * kt_this
                            xdna_uni_stage(src0, kb_base, kt_this, ng_g, cols_g, g, stage[s], uni,
                                           xact.data() + ((size_t) kb_base * kpack * chunks_e + ck) * XDNA_UNI_KSLICE * M,
                                           xsc.data() + ((size_t) kb_base * kpack * chunks_e + ck) * mt,
                                           chunks_e, wbase, fold_m,
                                           (int) ((int64_t) cg * fc * kt_this + ci * kt_this));
                        }
                    }
                    xdna_h2d(dev->bo_in_u[s], stage[s], 0, feed_b);
                    if (xdna_perf_on) {
                        dev->perf_stage_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - t_stage).count();
                    }
                    // bound each output BO's stamp window to the rects this fold
                    // fills: the BO is reserved for MAX_FOLD, so the never-written
                    // tail stays unstamped and a later whole-BO poll sees no stamp
                    for (int c = 0; c < XDNA_UNI_COLS; ++c) {
                        xdna_bo_observed(dev->bo_out_u[s][c], out_b);
                    }
                    xdna_bind(run, 0, dev->bo_in_u[s]);
                    for (int c = 0; c < XDNA_UNI_COLS; ++c) {
                        xdna_bind(run, c + 1, dev->bo_out_u[s][c]);
                    }

                    const auto t_exec = std::chrono::steady_clock::now();
                    if (xdna_exec(run) != 0) {
                        return -1;
                    }
                    if (xdna_perf_on) {
                        dev->perf_exec_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - t_exec).count();
                    }
                    dev->submits++;
                    int64_t rows_fold = 0;
                    for (int64_t ci = 0; ci < fc; ++ci) {
                        rows_fold += std::min((int64_t) M, rows_e - (c0 + ci) * M);
                    }
                    dev->rows += (int64_t) cols_all * rows_fold;
                    dev->padded_rows += (int64_t) cols_all * rows_fold;

                    // drain: one wait + d2h per column, then scatter the fold's
                    // fold_m rects. rect m_fold is packet m_fold, which is column
                    // group cg = m_fold / (fc * kt_this), chunk ci = (m_fold % (fc *
                    // kt_this)) / kt_this and k tile ki = m_fold % kt_this; the node's
                    // output tile is ng + cg * XDNA_UNI_COLS + c. only the chunk's
                    // live rows unpack
                    for (int c = 0; c < XDNA_UNI_COLS; ++c) {
                        const auto t_w = std::chrono::steady_clock::now();
                        if (xdna_wait(run, -1) != 0) {
                            return -1;
                        }
                        const auto t_d = std::chrono::steady_clock::now();
                        xdna_d2h(dev->bo_out_u[s][c], raw.data(), 0, out_b);
                        const auto t_e = std::chrono::steady_clock::now();
                        if (xdna_perf_on) {
                            dev->perf_page_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t_d - t_w).count();
                            dev->perf_d2h_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t_e - t_d).count();
                            dev->perf_read_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t_e - t_w).count();
                        }
                        const auto t_unpack = std::chrono::steady_clock::now();
                        const int64_t per_cg = (int64_t) fc * kt_this;
                        for (int m_fold = 0; m_fold < fold_m; ++m_fold) {
                            const int64_t cg = m_fold / per_cg;
                            const int64_t rem = m_fold % per_cg;
                            const int64_t ck = c0 + rem / kt_this;
                            const int64_t ni = ng + cg * XDNA_UNI_COLS + c;
                            if (ni >= plan.n_tiles) {
                                continue;
                            }
                            const int64_t rows = std::min((int64_t) M, rows_e - ck * M);
                            const int64_t c0_tok = ck * M;
                            const float * rect = raw.data() + (size_t) m_fold * XDNA_UNI_OUT_WORDS;
                            for (int64_t m = 0; m < rows; ++m) {
                                const int mi = (int) m / XDNA_MMUL_R;
                                const int r = (int) m % XDNA_MMUL_R;
                                float * dst = acc.data() + (size_t) (c0_tok + m) * n_out + (size_t) ni * N;
                                for (int ni_l = 0; ni_l < nt; ++ni_l) {
                                    const float * src = rect + ((size_t) (mi * nt + ni_l) * XDNA_MMUL_R + r) * XDNA_MMUL_T;
                                    xdna_tile_add(dst + (size_t) ni_l * XDNA_MMUL_T, src);
                                }
                            }
                        }
                        if (xdna_perf_on) {
                            dev->perf_drain_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - t_unpack).count();
                        }
                    }
                }
            }
        }

        // scatter: each gathered row lands at its pair's (slot, token) offsets
        for (int64_t m = 0; m < rows_e; ++m) {
            const int64_t s = slot_of[base + m];
            const int64_t t = tok_of[base + m];
            float * dst = (float *) node->data
                + (size_t) s * (node->nb[1] / sizeof(float)) + (size_t) t * (node->nb[2] / sizeof(float));
            std::memcpy(dst, acc.data() + (size_t) m * n_out, (size_t) n_out * sizeof(float));
        }
    }

    return 0;
}

static size_t xdna_tile_bytes(int64_t K, int64_t N) {
    const int64_t kt = (K + XDNA_TILE - 1) / XDNA_TILE;
    const int64_t nb = (N + XDNA_TILE - 1) / XDNA_TILE;
    return (size_t) kt * nb * XDNA_TILE * XDNA_TILE * XDNA_W_BYTES;
}

// one kernel slot per line: "<M> <N> <K> <variant> <kernel name>"
static int xdna_read_manifest(const char * path, struct ggml_xdnawin_geom * out, int max) {
    std::ifstream f(path);
    if (!f) {
        return 0;
    }
    int             n = 0;
    std::string     line;
    while (n < max && std::getline(f, line)) {
        struct ggml_xdnawin_geom g;
        std::string name;
        std::istringstream ss(line);
        if (!(ss >> g.M >> g.N >> g.K >> g.variant >> name)) {
            continue;
        }
        if (name.empty() || name.size() >= GGML_MAX_NAME) {
            continue;
        }
        if (g.M > 0 && g.N > 0 && g.K > 0) {
            std::memset(g.fn, 0, sizeof(g.fn));
            std::copy_n(name.begin(), name.size(), g.fn);
            out[n++] = g;
        }
    }
    return n;
}

// the MUL_MAT_ID split: ids [n_expert_used, n_tokens] routes each (slot, token)
// pair to one slice of the stacked [K, N, n_experts] weights. the gate cannot
// see the ids' contents, so it charges the budget for the worst-case chunking:
// each expert can waste up to M - 1 pad rows
static bool xdna_make_plan_id(ggml_backend_xdnawin_device_context * dev, const ggml_tensor * node,
                              struct xdna_plan * plan) {
    const ggml_tensor * src0 = node->src[0];
    const ggml_tensor * src1 = node->src[1];
    const ggml_tensor * ids  = node->src[2];

    if (!ids || !ids->data || ids->type != GGML_TYPE_I32) {
        return false;
    }
    if (ids->buffer && !ggml_backend_buffer_is_host(ids->buffer)) {
        return false;
    }
    if (!xdna_uni_type_ok(src0->type)) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16 && src1->type != GGML_TYPE_BF16) {
        return false;
    }

    int geom = -1;
    for (size_t i = 0; i < dev->geoms.size(); ++i) {
        if (xdna_is_universal(dev->geoms[i].g)) {
            geom = (int) i;
            break;
        }
    }
    if (geom < 0) {
        return false;
    }
    const struct ggml_xdnawin_geom & g = dev->geoms[geom].g;

    const int64_t K     = src0->ne[0];
    const int64_t n_out = node->ne[0];
    const int64_t slots = node->ne[1];
    const int64_t n_tok = node->ne[2];

    if (slots < 1 || n_tok < 1 || src0->ne[2] < 1) {
        return false;
    }
    if (node->ne[3] != 1 || src0->ne[3] != 1 || src1->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }
    if (ids->ne[0] != slots || ids->ne[1] != n_tok) {
        return false;
    }
    if (ids->nb[0] != ggml_type_size(GGML_TYPE_I32) || ids->nb[1] % ggml_type_size(GGML_TYPE_I32)) {
        return false;
    }
    if (src1->ne[0] != K) {
        return false;
    }
    // the batch is either broadcast across slots (gate / up experts) or carries
    // one row per slot (down experts), and may additionally be per-token
    if (src1->ne[1] != 1 && src1->ne[1] != slots) {
        return false;
    }
    if (src1->ne[2] != 1 && src1->ne[2] != n_tok) {
        return false;
    }
    if (K % g.K || n_out % g.N || !xdna_geom_fit(g.M, g.N, g.K)) {
        return false;
    }
    // the cache builder walks the slice with the quant row stride, so the
    // stacked slices must be laid out row-major inside each expert
    if (src0->nb[1] != ggml_row_size(src0->type, K) || src0->nb[2] < (size_t) src0->ne[1] * src0->nb[1]) {
        return false;
    }
    if (node->nb[0] != sizeof(float) || src1->nb[0] != ggml_type_size(src1->type)) {
        return false;
    }

    // the floors gate the total routed work, not the per-expert share: a 256-
    // expert MoE splits a 320-token batch into a handful of rows per expert,
    // while a single-token decode stays gated by min_m
    const int64_t pairs = slots * n_tok;
    if (pairs < xdna_eff_floor(xdna_policy.min_m) || n_out < xdna_eff_floor(xdna_policy.min_n) || K < xdna_eff_floor(xdna_policy.min_k)) {
        return false;
    }

    plan->geom    = geom;
    plan->chunk   = g.M;
    plan->chunks  = (pairs + g.M - 1) / g.M + (int64_t) src0->ne[2]; // upper bound on the live chunks across experts
    plan->k_tiles = K / g.K;
    plan->n_tiles = n_out / g.N;
    const int64_t launches = plan->chunks * plan->k_tiles * ((plan->n_tiles + XDNA_UNI_COLS - 1) / XDNA_UNI_COLS);
    return launches <= XDNA_MAX_SUBMISSIONS;
}

// the gate and the compute path share this split, so a node the gate accepts can
// never be rejected at compute time
static bool xdna_make_plan(ggml_backend_xdnawin_device_context * dev, const ggml_tensor * node, struct xdna_plan * plan) {
    const bool id_op = node->op == GGML_OP_MUL_MAT_ID;
    if ((node->op != GGML_OP_MUL_MAT && !id_op) || !node->src[0] || !node->src[1] || (id_op && !node->src[2])) {
        return false;
    }
    if (id_op) {
        return xdna_make_plan_id(dev, node, plan);
    }
    const ggml_tensor * src0 = node->src[0];
    const ggml_tensor * src1 = node->src[1];

    if (!ggml_is_quantized(src0->type) || src1->type != GGML_TYPE_F32) {
        return false;
    }
    // the exact path reads the tile-packed copy the buffer keeps next to the
    // weights, so those weights must already be ours. the tiled path below
    // streams straight out of host memory, which is where llama.cpp leaves the
    // layers it keeps off the GPU (ggml-backend.cpp:1820 marks those host)
    const bool own_weights  = src0->buffer && ggml_backend_buffer_is_xdna(src0->buffer);
    if (!own_weights && (!src0->buffer || !ggml_backend_buffer_is_host(src0->buffer))) {
        return false;
    }
    if (src1->buffer && !ggml_backend_buffer_is_xdna(src1->buffer)
        && !ggml_backend_buffer_is_host(src1->buffer)) {
        return false;
    }
    if (node->buffer && !ggml_backend_buffer_is_xdna(node->buffer)
        && !ggml_backend_buffer_is_host(node->buffer)) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(node)) {
        return false;
    }
    if (node->ne[2] != 1 || node->ne[3] != 1) {
        return false;
    }

    const int64_t K     = src0->ne[0];
    const int64_t n_out = node->ne[0];
    const int64_t n_tok = node->ne[1];   // the token axis of a MUL_MAT node is ne[1]

    if (xdna_engine_of(dev->rt) != 1 && K % XDNA_TILE) {
        return false;
    }

    // the universal artifact reads one packet ABI and is always streamed and
    // requantized per band at staging time, so it never takes the exact packed-
    // copy path: the node only has to factor the slot, and a launch covers four
    // consecutive output tiles
    if (!dev->geoms.empty() && xdna_is_universal(dev->geoms[0].g)) {
        if (!xdna_uni_type_ok(src0->type)) {
            return false;   // an ultra-low-bit container would pay a lossy requantization: keep the host track
        }
        const struct ggml_xdnawin_geom & g = dev->geoms[0].g;
        if (K % g.K || n_out % g.N || !xdna_geom_fit(g.M, g.N, g.K)) {
            return false;
        }
        // the soft floors: the inline co-processor still pays a per-command tax,
        // so a node under any floor stays on the CPU track
        if (n_tok < xdna_eff_floor(xdna_policy.min_m) || n_out < xdna_eff_floor(xdna_policy.min_n) || K < xdna_eff_floor(xdna_policy.min_k)) {
            return false;
        }
        plan->geom    = 0;
        plan->chunk   = g.M;
        plan->chunks  = (n_tok + g.M - 1) / g.M;
        plan->k_tiles = K / g.K;
        plan->n_tiles = n_out / g.N;
        const int64_t launches = (K / g.K) * ((n_out / g.N + XDNA_UNI_COLS - 1) / XDNA_UNI_COLS) * plan->chunks;
        return launches <= XDNA_MAX_SUBMISSIONS;
    }

    if (n_tok < xdna_policy.min_tokens) {
        return false;
    }

    int      best       = -1;
    int64_t  best_chunk = 0;
    double   best_waste = 1e30;
    bool     best_pref  = false;

    for (size_t i = 0; own_weights && i < dev->geoms.size(); ++i) {
        const struct ggml_xdnawin_geom & g = dev->geoms[i].g;
        if ((int64_t) g.K != K || (int64_t) g.N != n_out) {
            continue;
        }
        // engine 1 only runs the MMUL tiling: a partial tile makes the core read
        // past the operand it was sized for
        if (xdna_engine_of(dev->rt) == 1 && !xdna_geom_fit(g.M, g.N, g.K)) {
            continue;
        }
        if (xdna_is_ingest(g) && !xdna_ing_fit(g, src0->type)) {
            continue;
        }
        const bool pref = xdna_is_preferred(g.M);
        if (best_pref && !pref) {
            continue;
        }
        if (!best_pref && pref) {
            best_pref  = true;
            best_waste = 1e30;
        }
        const int64_t chunk  = g.M;
        const int64_t chunks = (n_tok + chunk - 1) / chunk;
        if (xdna_policy.exact_only && chunks * chunk != n_tok) {
            continue;
        }
        const double waste = (double) (chunks * chunk) / (double) n_tok;
        if (waste < best_waste) {
            best_waste = waste;
            best_chunk = chunk;
            best       = (int) i;
        }
    }

    if (best >= 0 && best_waste <= xdna_policy.max_pad_waste) {
        plan->geom    = best;
        plan->chunk   = best_chunk;
        plan->chunks  = (n_tok + best_chunk - 1) / best_chunk;
        plan->k_tiles = 1;
        plan->n_tiles = 1;
        return true;
    }

    // no slot has the node's extents: walk the slot as a grid instead. the node
    // only has to factor, so every element is covered once per k tile and the
    // host sums the int32 partials the kernel leaves per submission. the weights
    // stay in host memory: a whole layer is far past what one BO can hold, so
    // each tile is quantized and packed on demand for the submission that needs
    // it. the submission budget is the density filter: a node that needs more
    // submissions than that pays the driver tax far past what the host lanes
    // already spend on it
    if (xdna_engine_of(dev->rt) != 1 || xdna_policy.exact_only) {
        return false;
    }

    int      best_t  = -1;
    int64_t  best_kn = 0;
    for (size_t i = 0; i < dev->geoms.size(); ++i) {
        const struct ggml_xdnawin_geom & g = dev->geoms[i].g;
        if (!xdna_geom_fit(g.M, g.N, g.K) || (int64_t) g.K > K || (int64_t) g.N > n_out) {
            continue;
        }
        if (xdna_is_ingest(g) && !xdna_ing_fit(g, src0->type)) {
            continue;
        }
        if (K % g.K || n_out % g.N || g.K % ggml_blck_size(src0->type)) {
            continue;
        }
        const int64_t chunks = (n_tok + g.M - 1) / g.M;
        const int64_t subs   = (K / g.K) * (n_out / g.N) * chunks;
        if (subs > XDNA_MAX_SUBMISSIONS) {
            continue;
        }
        const int64_t kn = (int64_t) g.K * (int64_t) g.N;
        if (kn <= best_kn) {
            continue;
        }
        best_kn = kn;
        best_t  = (int) i;
    }
    if (best_t < 0) {
        return false;
    }

    const struct ggml_xdnawin_geom & g = dev->geoms[best_t].g;
    plan->geom    = best_t;
    plan->chunk   = g.M;
    plan->chunks  = (n_tok + g.M - 1) / g.M;
    plan->k_tiles = K / g.K;
    plan->n_tiles = n_out / g.N;
    return true;
}

// the only artifact-coupled numerics: operand byte order, tiling and the scaling
// convention must match the xclbin / xmlc handed to this backend
// engine 1: the packed feed the kernel slot reads. only the W block is written
// here; the acts block goes into the same BO per submission, see xdna_stage_feed
static void xdna_repack_feed(const ggml_tensor * t, const void * data, void * bo, const struct ggml_xdnawin_geom & g) {
    const struct ggml_type_traits * qfns = ggml_get_type_traits(t->type);
    if (!qfns->to_float) {
        return;
    }
    const int K = g.K;
    const int N = g.N;
    const size_t row_bytes = ggml_row_size(t->type, K);

    std::vector<int8_t> w((size_t) K * N);
    std::vector<float>  row(K);
    for (int n = 0; n < N; ++n) {
        qfns->to_float((const uint8_t *) data + (size_t) n * row_bytes, row.data(), K);
        for (int k = 0; k < K; ++k) {
            w[(size_t) n * K + k] = xdna_quant8(row[k]);
        }
    }

    std::vector<int8_t> pack(xdna_feed_bytes(g.M, N, K));
    xdna_pack_weight(pack.data(), w.data(), g.M, N, K);
    xdna_h2d(bo, pack.data(), 0, (size_t) K * N);
}

// engine 2: the 32x32 tile grid of the measured int16 probe, streamed tile by
// tile so a wide weight never needs a host side copy of the whole grid
static void xdna_repack_weight(const ggml_tensor * t, const void * data, void * bo) {
    const struct ggml_type_traits * qfns = ggml_get_type_traits(t->type);
    if (!qfns->to_float) {
        return;
    }
    const int64_t K  = t->ne[0];
    const int64_t N  = t->ne[1];
    const int64_t kt = (K + XDNA_TILE - 1) / XDNA_TILE;
    const int64_t nb = (N + XDNA_TILE - 1) / XDNA_TILE;
    const size_t  row_bytes = ggml_row_size(t->type, K);

    std::vector<float>          row(K);
    std::vector<xdna_operand_t> tile((size_t) XDNA_TILE * XDNA_TILE);
    const size_t                tile_bytes = tile.size();

    for (int64_t kb = 0; kb < kt; ++kb) {
        for (int64_t nb_i = 0; nb_i < nb; ++nb_i) {
            std::fill(tile.begin(), tile.end(), (xdna_operand_t) 0);
            const int64_t n0 = nb_i * XDNA_TILE;
            const int64_t n1 = std::min(N, n0 + XDNA_TILE);
            for (int64_t n = n0; n < n1; ++n) {
                qfns->to_float((const uint8_t *) data + n * row_bytes, row.data(), K);
                const int64_t k0 = kb * XDNA_TILE;
                const int64_t k1 = std::min(K, k0 + XDNA_TILE);
                for (int64_t k = k0; k < k1; ++k) {
                    const float v = row[k] * 127.0f;
                    tile[(n - n0) * XDNA_TILE + (k - k0)] =
                        (xdna_operand_t) (v < -127.0f ? -127.0f : (v > 127.0f ? 127.0f : v));
                }
            }
            xdna_h2d(bo, tile.data(), ((size_t) kb * nb + nb_i) * tile_bytes, tile_bytes);
        }
    }
}

// build one tensor's universal weight cache: the dequantize / band-requantize /
// tile-pack walk the staging used to do per token, run once here at load time
// against the raw ggml bytes. blocks are indexed (k tile, output tile), k tile
// outer, matching the packet a launch carries
static void xdna_build_uni_w(ggml_backend_xdnawin_uni_w & e, const ggml_tensor * tensor,
                             const void * data, const struct ggml_xdnawin_geom & g) {
    const int64_t K = tensor->ne[0];
    const int64_t N = tensor->ne[1];
    const int nk = XDNA_UNI_KSLICE;   // bands count KSLICE slabs, not the geom slot's K
    const int nn = g.N;

    e.ntiles = (int) (N / nn);
    e.ktiles = (int) (K / nk);
    e.blk = nk * nn;
    e.nb = nn / XDNA_MMUL_T;

    e.codes.assign((size_t) e.ktiles * e.ntiles * e.blk, 0);
    e.scales.assign((size_t) e.ktiles * e.ntiles * e.nb, 0.0f);

    const struct ggml_type_traits * qfns = ggml_get_type_traits(tensor->type);
    const size_t row_bytes = ggml_row_size(tensor->type, K);
    const size_t band_bytes = (size_t) (nk / qfns->blck_size) * qfns->type_size;

    // each (kb, t) tile writes a disjoint codes/scales region, so the k-band
    // loop splits across worker threads with no locks; every worker keeps its
    // own scratch row/wq buffers
    auto quant_bands = [&](int kb0, int kb1) {
        std::vector<float>  row(nk);
        std::vector<int8_t> wq((size_t) nk * nn);
        for (int kb = kb0; kb < kb1; ++kb) {
            for (int t = 0; t < e.ntiles; ++t) {
                for (int b = 0; b < e.nb; ++b) {
                    float mx = 0.0f;
                    for (int i = 0; i < XDNA_MMUL_T; ++i) {
                        const int64_t n = (int64_t) t * nn + (int64_t) b * XDNA_MMUL_T + i;
                        qfns->to_float((const uint8_t *) data + (size_t) n * row_bytes + (size_t) kb * band_bytes,
                                       row.data(), nk);
                        for (int k = 0; k < nk; ++k) {
                            const float a = row[k] < 0.0f ? -row[k] : row[k];
                            if (a > mx) {
                                mx = a;
                            }
                        }
                    }
                    const float s = mx > 0.0f ? 127.0f / mx : 0.0f;
                    e.scales[((size_t) kb * e.ntiles + t) * e.nb + b] = s;
                    for (int i = 0; i < XDNA_MMUL_T; ++i) {
                        const int n = b * XDNA_MMUL_T + i;
                        const int64_t nrow = (int64_t) t * nn + (int64_t) b * XDNA_MMUL_T + i;
                        qfns->to_float((const uint8_t *) data + (size_t) nrow * row_bytes + (size_t) kb * band_bytes,
                                       row.data(), nk);
                        for (int k = 0; k < nk; ++k) {
                            const float q = row[k] * s;
                            wq[(size_t) n * nk + k] = s > 0.0f
                                ? (int8_t) (q < -127.0f ? -127.0f : (q > 127.0f ? 127.0f : q))
                                : (int8_t) 0;
                        }
                    }
                }
                const size_t bi = ((size_t) kb * e.ntiles + t) * e.blk;
                xdna_pack_weight((int8_t *) e.codes.data() + bi, wq.data(), g.M, nn, nk);
            }
        }
    };

    unsigned nthr = 1;
    if (e.ktiles > 1) {
        nthr = std::thread::hardware_concurrency();
        if (nthr == 0) {
            nthr = 1;
        }
        if (nthr > (unsigned) e.ktiles) {
            nthr = (unsigned) e.ktiles;
        }
    }
    if (nthr <= 1) {
        quant_bands(0, e.ktiles);
        return;
    }
    const int per = (e.ktiles + (int) nthr - 1) / (int) nthr;
    std::vector<std::thread> workers;
    workers.reserve(nthr - 1);
    for (unsigned th = 1; th < nthr; ++th) {
        const int kb0 = (int) th * per;
        if (kb0 >= e.ktiles) {
            break;
        }
        const int kb1 = std::min<int>(e.ktiles, kb0 + per);
        workers.emplace_back([&, kb0, kb1]() { quant_bands(kb0, kb1); });
    }
    quant_bands(0, std::min<int>(e.ktiles, per));
    for (std::thread & w : workers) {
        w.join();
    }
}

// upload raw bytes, and keep the packed copy the kernels read next to them
static void xdna_store(ggml_backend_xdnawin_buffer_context * ctx, const ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    xdna_h2d(ctx->bo, data, xdna_bo_off(ctx, tensor) + offset, size);

    if (!ctx->bo || !ggml_is_quantized(tensor->type) || tensor->view_src || offset != 0 || size != ggml_nbytes(tensor)) {
        return;
    }

    ggml_backend_xdnawin_packed * e = NULL;
    for (ggml_backend_xdnawin_packed & p : ctx->packed) {
        if (p.tensor == tensor) {
            e = &p;
            break;
        }
    }

    struct ggml_xdnawin_geom g;
    const bool fitted = xdna_geom_for(ctx->dev, tensor->ne[0], tensor->ne[1], &g);
    if (!e) {
        // engine 1 writes the acts into the feed, so each ring slot needs its own
        // copy of it; engine 2's feed is read only and one copy serves both slots
        const int copies = xdna_engine_of(ctx->rt) == 1 ? XDNA_RING_SLOTS : 1;

        ctx->packed.push_back({ tensor, { NULL } });
        e = &ctx->packed.back();
        for (int s = 0; s < copies; ++s) {
            void * bo = NULL;
            if (fitted) {
                bo = xdna_bo(ctx->rt, xdna_feed_bytes(g.M, g.N, g.K));
            } else if (xdna_engine_of(ctx->rt) == 1) {
                if (xdna_has_packed_slot(ctx->dev)) {
                    GGML_LOG_WARN("%s: no kernel slot fits %s (%lld x %lld), the geometry table has nothing to pack it for\n",
                                  __func__, tensor->name, (long long) tensor->ne[0], (long long) tensor->ne[1]);
                }
                return;
            } else {
                bo = xdna_bo(ctx->rt, xdna_tile_bytes(tensor->ne[0], tensor->ne[1]));
            }
            if (!bo) {
                GGML_LOG_WARN("%s: no tile-packed copy for %s\n", __func__, tensor->name);
                return;
            }
            e->bo[s] = bo;
        }
    }
    if (fitted) {
        for (int s = 0; s < XDNA_RING_SLOTS; ++s) {
            if (e->bo[s]) {
                xdna_repack_feed(tensor, data, e->bo[s], g);
            }
        }
    } else {
        for (int s = 0; s < XDNA_RING_SLOTS; ++s) {
            if (e->bo[s]) {
                xdna_repack_weight(tensor, data, e->bo[s]);
            }
        }
    }
}

// the rings are sized once at device creation from the geometry table: the
// runtime keeps a system wide partition table, so BOs are never reallocated
// while a graph runs. engine 1 carries the acts inside the packed weight BO for
// the exact path, and needs its own feed BO for the tiled path
static void xdna_ring_reserve(ggml_backend_xdnawin_device_context * dev, size_t in, size_t out) {
    if (in > dev->ring_in_bytes) {
        for (int s = 0; s < XDNA_RING_SLOTS; ++s) {
            xdna_free(dev->bo_in[s]);
            dev->bo_in[s] = xdna_bo(dev->rt, in);
            if (!dev->bo_in[s]) {
                GGML_ABORT("%s: could not reserve %zu bytes of NPU staging\n", __func__, in);
            }
        }
        dev->ring_in_bytes = in;
        dev->zeros.assign(in, 0);
    }
    if (out > dev->ring_out_bytes) {
        for (int s = 0; s < XDNA_RING_SLOTS; ++s) {
            xdna_free(dev->bo_out[s]);
            dev->bo_out[s] = xdna_bo(dev->rt, out);
            if (!dev->bo_out[s]) {
                GGML_ABORT("%s: could not reserve %zu bytes of NPU output\n", __func__, out);
            }
            if (xdna_engine_of(dev->rt) == 1) {
                xdna_bo_stamp(dev->bo_out[s]);
            }
        }
        dev->ring_out_bytes = out;
    }
}

// the widest staging and output either kernel slot can ask for: plans pick a
// slot from the same table, so reserving these two sizes once at device
// creation covers every graph the device will run and no BO is ever
// reallocated while one is running
static void xdna_ring_reserve_all(ggml_backend_xdnawin_device_context * dev) {
    size_t in  = 0;
    size_t out = 0;

    for (const ggml_backend_xdnawin_rt_geom & rg : dev->geoms) {
        const struct ggml_xdnawin_geom & g = rg.g;
        // engine 1's own feed: the tiled path pushes one tile's W block and the
        // acts block into it per submission, so it needs the same size the
        // kernel loads
        if (xdna_engine_of(dev->rt) != 1) {
            in = std::max(in, (size_t) g.M * (size_t) g.K * sizeof(float));
        } else if (xdna_is_ingest(g)) {
            // the packet carries the head, the container, the grid and the two
            // per-token runs, so it is wider than the repacked operands a gemm
            // slot of the same extents takes; the lanes differ in container
            // width, so the reservation walks them
            for (const struct xdna_ing_lane & l : xdna_ing_lanes) {
                in = std::max(in, xdna_ing_feed_bytes(g.M, g.N, g.K, l.sub, l.blk));
            }
        } else {
            in = std::max(in, xdna_feed_bytes(g.M, g.N, g.K));
        }
        // engine 1 writes int32 accumulators, engine 2 float: both 4 bytes
        out = std::max(out, xdna_out_bytes(g.M, g.N, g.K));
    }
    // the universal artifact owns one feed and four output BOs per ring slot:
    // a folded launch streams up to XDNA_UNI_MAX_FOLD packets per column (the
    // fold multiplier M = chunks folded * k_tiles, capped), so the feed ring
    // holds that many packets per column and each output BO holds that many
    // 2048-word rects. MAX_FOLD >= MAX_KTILES, so this also covers the
    // unfolded k_tiles launch
    if (!dev->geoms.empty() && xdna_is_universal(dev->geoms[0].g)) {
        const size_t uni_in = (size_t) XDNA_UNI_COLS * XDNA_UNI_MAX_FOLD * xdna_uni_pkt_bytes(dev->geoms[0].g.K);
        in = std::max(in, uni_in);
        for (int s = 0; s < XDNA_UNI_RING; ++s) {
            dev->bo_in_u[s] = xdna_bo(dev->rt, uni_in);
            if (!dev->bo_in_u[s]) {
                GGML_ABORT("%s: could not reserve a universal feed BO\n", __func__);
            }
            for (int c = 0; c < XDNA_UNI_COLS; ++c) {
                dev->bo_out_u[s][c] = xdna_bo(dev->rt, (size_t) XDNA_UNI_MAX_FOLD * XDNA_UNI_OUT_WORDS * sizeof(float));
                if (!dev->bo_out_u[s][c]) {
                    GGML_ABORT("%s: could not reserve a universal output BO\n", __func__);
                }
                xdna_bo_stamp(dev->bo_out_u[s][c]);
            }
        }
    }
    xdna_ring_reserve(dev, in, out);
}

// engine 1: quantize the rows, tile them, and push the acts block into the
// weight BO at x_off. rows beyond the chunk stay zero so the padded rows
// contribute nothing to the dot product
static void xdna_stage_feed(ggml_backend_xdnawin_device_context * dev, const ggml_tensor * src1,
                            int64_t c0, int64_t rows, const struct ggml_xdnawin_geom & g, void * feed_bo) {
    const int M = g.M;
    const int N = g.N;
    const int K = g.K;
    const int64_t stride = src1->nb[1] / sizeof(float);

    std::vector<int8_t> a((size_t) K * M);
    for (int m = 0; m < M; ++m) {
        const float * row = (const float *) src1->data + (size_t) (c0 + m) * stride;
        for (int k = 0; k < K; ++k) {
            a[(size_t) m * K + k] = m < rows ? xdna_quant8(row[k]) : (int8_t) 0;
        }
    }

    std::vector<int8_t> pack(xdna_feed_bytes(M, N, K));
    xdna_pack_acts(pack.data(), a.data(), M, N, K);
    const size_t x_off = xdna_x_off(M, N, K);
    xdna_h2d(feed_bo, pack.data() + x_off, x_off, (size_t) K * M);
}

// engine 2 stages the float rows into its own input ring
static void xdna_stage_acts(ggml_backend_xdnawin_device_context * dev, const ggml_tensor * src1,
                            int64_t c0, int64_t rows, int64_t chunk, int slot) {
    const size_t row = src1->nb[1];
    xdna_h2d(dev->bo_in[slot], (const uint8_t *) src1->data + (size_t) c0 * row, 0, (size_t) rows * row);
    if (rows < chunk) {
        xdna_h2d(dev->bo_in[slot], dev->zeros.data(), (size_t) rows * row, (size_t) (chunk - rows) * row);
    }
}

// move one submission's result home and write the rows into the node: engine 1
// gets tiled int32 accumulators that need unpacking, engine 2 float rows
static int xdna_drain(ggml_backend_xdnawin_device_context * dev, void * run, void * out_bo, ggml_tensor * node,
                      int64_t c0, int64_t rows, const struct ggml_xdnawin_geom & g) {
    if (xdna_engine_of(dev->rt) != 1) {
        return xdna_exec_read(run, out_bo, (uint8_t *) node->data + (size_t) c0 * node->nb[1],
                              (size_t) rows * node->nb[1]);
    }
    std::vector<int32_t> acc((size_t) g.M * g.N);
    if (xdna_exec_read(run, out_bo, acc.data(), acc.size() * sizeof(int32_t)) != 0) {
        return -1;
    }
    std::vector<float> y(acc.size());
    xdna_unpack_out(y.data(), acc.data(), g.M, g.N, g.K);
    for (int64_t m = 0; m < rows; ++m) {
        std::memcpy((char *) node->data + (size_t) (c0 + m) * node->nb[1],
                    y.data() + (size_t) m * g.N, (size_t) g.N * sizeof(float));
    }
    return 0;
}

// the tiled path: the node is wider than any kernel slot, so the slot walks it
// as a grid. the weights stay where llama.cpp put them - a whole layer is far
// past what one BO can hold - so one tile's W block is quantized, packed and
// pushed per (n, k) tile, and every row chunk reuses that W block. the kernel
// leaves one int32 accumulator block per submission, so the k partials are
// summed on the host before the row goes back into the node
static int xdna_run_tiled(ggml_backend_xdnawin_device_context * dev, const ggml_tensor * node,
                          const struct xdna_plan & plan) {
    const ggml_backend_xdnawin_rt_geom & rt = dev->geoms[plan.geom];
    const struct ggml_xdnawin_geom & g = rt.g;
    const int M = g.M;
    const int N = g.N;
    const int K = g.K;

    const ggml_tensor * src0 = node->src[0];
    const ggml_tensor * src1 = node->src[1];

    const int64_t K_full    = src0->ne[0];
    const int64_t n_out     = node->ne[0];
    const int64_t n_tok     = node->ne[1];
    const size_t  row_bytes = ggml_row_size(src0->type, K_full);

    const struct ggml_type_traits * qfns = ggml_get_type_traits(src0->type);
    if (!qfns->to_float) {
        return -1;
    }

    const size_t feed_b = xdna_feed_bytes(M, N, K);
    const size_t x_off  = xdna_x_off(M, N, K);

    std::vector<int8_t>  w((size_t) K * N);
    std::vector<int8_t>  a((size_t) K * M);
    std::vector<int8_t>  pack(feed_b);
    std::vector<float>   row(K);
    std::vector<int32_t> acc_i32((size_t) M * N);
    std::vector<float>   acc_y((size_t) M * N);
    std::vector<float>   acc((size_t) n_tok * n_out);   // the whole node: k partials sum here

    for (int64_t ni = 0; ni < plan.n_tiles; ++ni) {
        std::fill(acc.begin(), acc.end(), 0.0f);

        for (int64_t kb = 0; kb < plan.k_tiles; ++kb) {
            const size_t k_off = ggml_row_size(src0->type, (size_t) kb * K);

            for (int n = 0; n < N; ++n) {
                const int64_t nn = ni * N + n;
                qfns->to_float((const uint8_t *) src0->data + (size_t) nn * row_bytes + k_off,
                               row.data(), K);
                for (int k = 0; k < K; ++k) {
                    w[(size_t) n * K + k] = xdna_quant8(row[k]);
                }
            }

            for (int s = 0; s < XDNA_RING_SLOTS; ++s) {
                if (!dev->bo_in[s] || !rt.run[s]) {
                    return -1;
                }
                std::memset(pack.data(), 0, feed_b);
                xdna_pack_weight(pack.data(), w.data(), M, N, K);
                xdna_h2d(dev->bo_in[s], pack.data(), 0, (size_t) K * N);

                const int served = plan.chunks > s ? (int) ((plan.chunks - s + XDNA_RING_SLOTS - 1) / XDNA_RING_SLOTS) : 0;
                xdna_exec_arm(rt.run[s], served);
            }

            const int64_t stride = src1->nb[1] / sizeof(float);
            for (int64_t c = 0; c < plan.chunks; ++c) {
                const int            slot = (int) (c % XDNA_RING_SLOTS);
                const int64_t        c0   = c * plan.chunk;
                const int64_t        rows = std::min(plan.chunk, n_tok - c0);

                for (int m = 0; m < M; ++m) {
                    const float * xr = (const float *) src1->data + (size_t) (c0 + m) * stride
                                       + (size_t) kb * K;
                    for (int k = 0; k < K; ++k) {
                        a[(size_t) m * K + k] = m < rows ? xdna_quant8(xr[k]) : (int8_t) 0;
                    }
                }
                xdna_pack_acts(pack.data(), a.data(), M, N, K);
                xdna_h2d(dev->bo_in[slot], pack.data() + x_off, x_off, (size_t) K * M);

                if (xdna_exec_submit(rt.run[slot], dev->bo_in[slot], dev->bo_out[slot], NULL) != 0) {
                    return -1;
                }
                dev->submits++;
                dev->rows       += rows;
                dev->padded_rows += plan.chunk;

                if (xdna_exec_read(rt.run[slot], dev->bo_out[slot], acc_i32.data(),
                                   acc_i32.size() * sizeof(int32_t)) != 0) {
                    return -1;
                }
                xdna_unpack_out(acc_y.data(), acc_i32.data(), M, N, K);

                for (int64_t m = 0; m < rows; ++m) {
                    float * dst = acc.data() + (size_t) (c0 + m) * n_out + (size_t) ni * N;
                    for (int n = 0; n < N; ++n) {
                        dst[n] += acc_y[(size_t) m * N + n];
                    }
                }
            }
        }

        for (int64_t m = 0; m < n_tok; ++m) {
            std::memcpy((char *) node->data + (size_t) m * node->nb[1] + (size_t) ni * N * sizeof(float),
                        acc.data() + (size_t) m * n_out + (size_t) ni * N,
                        (size_t) N * sizeof(float));
        }
    }

    return 0;
}

// the unified ingestion artifact: the host formats the packet the core reads and
// pushes it through the same slot, feed BO and output BO the gemm path uses. the
// weights are streamed per tile because a whole layer is far past one BO, which
// is how the tiled gemm path already reads them
static int xdna_run_ingest(ggml_backend_xdnawin_device_context * dev, ggml_tensor * node,
                           const struct xdna_plan & plan) {
    const ggml_backend_xdnawin_rt_geom & rt = dev->geoms[plan.geom];
    const struct ggml_xdnawin_geom & g = rt.g;
    const int M = g.M;
    const int N = g.N;
    const int K = g.K;

    const ggml_tensor * src0 = node->src[0];
    const ggml_tensor * src1 = node->src[1];

    const int64_t K_full    = src0->ne[0];
    const int64_t n_out     = node->ne[0];
    const int64_t n_tok     = node->ne[1];
    const size_t  row_bytes = ggml_row_size(src0->type, K_full);

    // a weight type with a lane travels as its own block bytes, repacked into
    // the container's nibble order: no re-encode, no loss. a type without one
    // keeps the q8_0 requantization the host already does
    const bool requant = xdna_ing_lane_for(src0->type) == NULL;

    const struct ggml_type_traits * qfns = ggml_get_type_traits(src0->type);
    const struct ggml_type_traits * q8   = ggml_get_type_traits(GGML_TYPE_Q8_0);
    if ((requant && (!qfns->to_float || !q8->from_float_ref)) || !xdna_ing_fit(g, src0->type)) {
        return -1;
    }

    const size_t feed_b = xdna_ing_packet_bytes(M, N, K, src0->type);

    std::vector<uint8_t> pack(feed_b, 0);
    std::vector<float>   rect((size_t) M * N);
    std::vector<float>   acc((size_t) n_tok * n_out, 0.0f);

    const int64_t stride  = src1->nb[1] / sizeof(float);
    uint32_t      seq     = 1;

    for (int64_t ni = 0; ni < plan.n_tiles; ++ni) {
        std::fill(acc.begin(), acc.end(), 0.0f);

        for (int64_t kb = 0; kb < plan.k_tiles; ++kb) {
            const size_t k_off = ggml_row_size(src0->type, (size_t) kb * K);
            const uint8_t * wbytes = (const uint8_t *) src0->data + (size_t) ni * N * row_bytes + k_off;

            // the queues are armed for the chunks this tile pushes, so one
            // counted auto-restart launch covers them (see the gemm path)
            if (xdna_engine_of(dev->rt) == 1) {
                for (int s = 0; s < XDNA_RING_SLOTS; ++s) {
                    const int served = plan.chunks > s ? (int) ((plan.chunks - s + XDNA_RING_SLOTS - 1) / XDNA_RING_SLOTS) : 0;
                    xdna_exec_arm(rt.run[s], served);
                }
            }

            for (int64_t c = 0; c < plan.chunks; ++c) {
                const int64_t c0   = c * plan.chunk;
                const int64_t rows = xdna_chunk_rows(plan, n_tok, c);
                const int     slot = (int) (c % XDNA_RING_SLOTS);

                // the packet carries the live rect only: the core reads and
                // stores exactly ntoks rows, so a partial chunk ships a
                // smaller packet instead of a padded one and the stamp rule
                // watches just the live output prefix through the BO's
                // observed window. the tail of the output BO stays stamped
                // on purpose: xdna_xrt_exec re-stamps it before every
                // enqueue, so it can never fake a completion
                if (xdna_ing_stage(dev->bo_in[slot], dev->bo_out[slot], pack.data(), N, K,
                                   src0->type, wbytes, row_bytes,
                                   (const float *) src1->data + (size_t) c0 * stride, stride,
                                   seq++, (int) (ni * N), N, (int) rows) != 0) {
                    return -1;
                }
                // staging alone leaves the packet unread: the slot has to be
                // enqueued before the read watches the stamp rule
                if (xdna_exec_submit(rt.run[slot], dev->bo_in[slot], dev->bo_out[slot], NULL) != 0) {
                    return -1;
                }
                const size_t live_out = (size_t) rows * N * sizeof(float);

                dev->submits++;
                dev->rows       += rows;
                dev->padded_rows += rows;

                if (xdna_exec_read(rt.run[slot], dev->bo_out[slot], rect.data(), live_out) != 0) {
                    return -1;
                }

                // the core stores token major over its own rect: rect[t * N + n]
                for (int64_t m = 0; m < rows; ++m) {
                    float * dst = acc.data() + (size_t) (c0 + m) * n_out + (size_t) ni * N;
                    const float * src = rect.data() + (size_t) m * N;
                    for (int n = 0; n < N; ++n) {
                        dst[n] += src[n];
                    }
                }
            }

        }

        for (int64_t m = 0; m < n_tok; ++m) {
            std::memcpy((char *) node->data + (size_t) m * node->nb[1] + (size_t) ni * N * sizeof(float),
                        acc.data() + (size_t) m * n_out + (size_t) ni * N,
                        (size_t) N * sizeof(float));
        }
    }

    return 0;
}

// ---------------------------------------------------------------------------
// buffer: one BO per ggml buffer, host-visible through xdna_map
// ---------------------------------------------------------------------------

static void ggml_backend_xdnawin_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_xdnawin_buffer_context * ctx = (ggml_backend_xdnawin_buffer_context *) buffer->context;
    for (ggml_backend_xdnawin_packed & e : ctx->packed) {
        for (int s = 0; s < XDNA_RING_SLOTS; ++s) {
            xdna_free(e.bo[s]);
        }
    }
    xdna_free(ctx->bo);
    delete ctx;
}

static void * ggml_backend_xdnawin_buffer_get_base(ggml_backend_buffer_t buffer) {
    return ((ggml_backend_xdnawin_buffer_context *) buffer->context)->base;
}

static enum ggml_status ggml_backend_xdnawin_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    GGML_UNUSED(buffer);
    if (ggml_is_quantized(tensor->type) && !ggml_is_contiguous(tensor)) {
        GGML_LOG_WARN("%s: quantized view %s has no tile-packed copy on the NPU\n", __func__, tensor->name);
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_xdnawin_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_UNUSED(tensor);
    ggml_backend_xdnawin_buffer_context * ctx = (ggml_backend_xdnawin_buffer_context *) buffer->context;
    if (!ctx->bo || size == 0) {
        return;
    }
    std::vector<uint8_t> bytes(std::min<size_t>(size, 4096), value);
    for (size_t done = 0; done < size;) {
        const size_t n = std::min(bytes.size(), size - done);
        xdna_h2d(ctx->bo, bytes.data(), xdna_bo_off(ctx, tensor) + offset + done, n);
        done += n;
    }
}

static void ggml_backend_xdnawin_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    xdna_store((ggml_backend_xdnawin_buffer_context *) buffer->context, tensor, data, offset, size);
}

// weights round-trip as the raw ggml bytes; the tile-packed copy is one sided
static void ggml_backend_xdnawin_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_xdnawin_buffer_context * ctx = (ggml_backend_xdnawin_buffer_context *) buffer->context;
    if (ctx->bo) {
        xdna_d2h(ctx->bo, data, xdna_bo_off(ctx, tensor) + offset, size);
    }
}

static void ggml_backend_xdnawin_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_xdnawin_buffer_context * ctx = (ggml_backend_xdnawin_buffer_context *) buffer->context;
    const size_t off = xdna_bo_off(ctx, tensor) + offset;
    for (size_t i = 0; i < n_copies; ++i) {
        xdna_h2d(ctx->bo, (const uint8_t *) data + i * stride_data, off + i * stride_tensor, size);
    }
}

static void ggml_backend_xdnawin_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_xdnawin_buffer_context * ctx = (ggml_backend_xdnawin_buffer_context *) buffer->context;
    const size_t off = xdna_bo_off(ctx, tensor) + offset;
    for (size_t i = 0; i < n_copies; ++i) {
        xdna_d2h(ctx->bo, (uint8_t *) data + i * stride_data, off + i * stride_tensor, size);
    }
}

// the generic get + set fallback is exact here: get returns the raw bytes and set repacks them
static bool ggml_backend_xdnawin_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    GGML_UNUSED(buffer);
    GGML_UNUSED(src);
    GGML_UNUSED(dst);
    return false;
}

static void ggml_backend_xdnawin_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_xdnawin_buffer_context * ctx = (ggml_backend_xdnawin_buffer_context *) buffer->context;
    if (!ctx->bo) {
        return;
    }
    std::vector<uint8_t> bytes(4096, value);
    for (size_t done = 0; done < buffer->size;) {
        const size_t n = std::min(bytes.size(), buffer->size - done);
        xdna_h2d(ctx->bo, bytes.data(), done, n);
        done += n;
    }
}

static void ggml_backend_xdnawin_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_UNUSED(buffer);
}

static ggml_backend_buffer_i ggml_backend_xdnawin_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_xdnawin_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_xdnawin_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_xdnawin_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_xdnawin_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_xdnawin_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_xdnawin_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_xdnawin_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_xdnawin_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_xdnawin_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_xdnawin_buffer_clear,
    /* .reset           = */ ggml_backend_xdnawin_buffer_reset,
};

// ---------------------------------------------------------------------------
// buffer type
// ---------------------------------------------------------------------------

static const char * ggml_backend_xdnawin_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return ((ggml_backend_xdnawin_buffer_type_context *) buft->context)->name.c_str();
}

static ggml_backend_buffer_t ggml_backend_xdnawin_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_xdnawin_device_context * dev = (ggml_backend_xdnawin_device_context *) buft->device->context;

    void * bo = xdna_bo(dev->rt, size);
    if (!bo) {
        return NULL;
    }
    ggml_backend_xdnawin_buffer_context * ctx = new ggml_backend_xdnawin_buffer_context{ dev->rt, bo, xdna_map(bo), {}, dev };

    return ggml_backend_buffer_init(buft, ggml_backend_xdnawin_buffer_interface, ctx, size);
}

static size_t ggml_backend_xdnawin_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return XDNA_ALIGN;
}

static size_t ggml_backend_xdnawin_buffer_type_get_alignment_n(ggml_backend_buffer_type_t buft, size_t n) {
    GGML_UNUSED(buft);
    GGML_UNUSED(n);
    return XDNA_ALIGN;
}

static size_t ggml_backend_xdnawin_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return SIZE_MAX;
}

// the tile-packed copy lives in its own BO, the buffer keeps the raw ggml bytes
static size_t ggml_backend_xdnawin_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    GGML_UNUSED(buft);
    return ggml_nbytes(tensor);
}

// the device-mode buffer is a host-mapped BO: the CPU backend reads/writes it in
// place, so the sched treats it as host and runs non-NPU ops there without copies
static bool ggml_backend_xdnawin_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return xdna_policy.mode == GGML_XDNAWIN_MODE_DEVICE;
}

static ggml_backend_buffer_type_i ggml_backend_xdnawin_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_xdnawin_buffer_type_name,
    /* .alloc_buffer     = */ ggml_backend_xdnawin_buffer_type_alloc_buffer,
    /* .alloc_buffer_n   = */ NULL,
    /* .get_alignment    = */ ggml_backend_xdnawin_buffer_type_get_alignment,
    /* .get_max_size     = */ ggml_backend_xdnawin_buffer_type_get_max_size,
    /* .get_alloc_size   = */ ggml_backend_xdnawin_buffer_type_get_alloc_size,
    /* .get_alloc_size_n = */ NULL,
    /* .is_host          = */ ggml_backend_xdnawin_buffer_type_is_host,
};

// ---------------------------------------------------------------------------
// backend
// ---------------------------------------------------------------------------

static const char * ggml_backend_xdnawin_name(ggml_backend_t backend) {
    return ((ggml_backend_xdnawin_context *) backend->context)->name.c_str();
}

static void ggml_backend_xdnawin_backend_free(ggml_backend_t backend) {
    // the exit hook runs after the host has torn its log callback down, so the
    // counters are dumped here while the device and the logger are still alive
    if (xdna_perf_on) {
        ggml_backend_xdnawin_perf_report();
    }
    delete (ggml_backend_xdnawin_context *) backend->context;
    delete backend;
}

static void ggml_backend_xdnawin_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_UNUSED(backend);
    if (tensor->buffer) {
        xdna_store((ggml_backend_xdnawin_buffer_context *) tensor->buffer->context, tensor, data, offset, size);
    }
}

static void ggml_backend_xdnawin_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_UNUSED(backend);
    if (tensor->buffer) {
        ggml_backend_xdnawin_buffer_context * ctx = (ggml_backend_xdnawin_buffer_context *) tensor->buffer->context;
        xdna_d2h(ctx->bo, data, xdna_bo_off(ctx, tensor) + offset, size);
    }
}

static void ggml_backend_xdnawin_set_tensor_2d_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_UNUSED(backend);
    if (!tensor->buffer) {
        return;
    }
    ggml_backend_xdnawin_buffer_context * ctx = (ggml_backend_xdnawin_buffer_context *) tensor->buffer->context;
    const size_t off = xdna_bo_off(ctx, tensor) + offset;
    for (size_t i = 0; i < n_copies; ++i) {
        xdna_h2d(ctx->bo, (const uint8_t *) data + i * stride_data, off + i * stride_tensor, size);
    }
}

static void ggml_backend_xdnawin_get_tensor_2d_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_UNUSED(backend);
    if (!tensor->buffer) {
        return;
    }
    ggml_backend_xdnawin_buffer_context * ctx = (ggml_backend_xdnawin_buffer_context *) tensor->buffer->context;
    const size_t off = xdna_bo_off(ctx, tensor) + offset;
    for (size_t i = 0; i < n_copies; ++i) {
        xdna_d2h(ctx->bo, (uint8_t *) data + i * stride_data, off + i * stride_tensor, size);
    }
}

// graph_compute drains every submission before returning, so there is nothing
// outstanding here
static void ggml_backend_xdnawin_synchronize(ggml_backend_t backend) {
    GGML_UNUSED(backend);
}

// the host runner a device-mode graph runs its glue on. it is made on first use,
// once the registry is up, and kept for the life of the device
static ggml_backend_t xdna_host_runner(ggml_backend_xdnawin_device_context * dev) {
    if (!dev->cpu_backend) {
        dev->cpu_backend = ggml_backend_cpu_init();
        if (!dev->cpu_backend) {
            GGML_ABORT("%s: no CPU backend to run the glue of a device-mode graph\n", __func__);
        }
    }
    return dev->cpu_backend;
}

// one planned node through the ring: the plan decides the split, the ring services it
static enum ggml_status xdna_compute_node(ggml_backend_xdnawin_device_context * dev, ggml_tensor * node, const struct xdna_plan * plan) {
    const ggml_backend_xdnawin_rt_geom & rt = dev->geoms[plan->geom];
    const struct ggml_xdnawin_geom & g = rt.g;
    const int engine  = xdna_engine_of(dev->rt);
    const int64_t n_tok = node->ne[1];

    // the manifest names the kernel, so the artifact picks the path: an
    // ingestion slot takes the packet the host formats rather than the
    // repacked operands and the int32 partials the gemm slots leave behind
    if (xdna_is_ingest(g)) {
        if (xdna_run_ingest(dev, node, *plan) != 0) {
            GGML_ABORT("%s: the ingestion run failed for %s\n", __func__, node->name);
        }
        return GGML_STATUS_SUCCESS;
    }

    // the universal artifact streams its packet ABI and leaves f32 the core
    // already scaled, so it runs on the driver's chunk ring rather than the
    // orchestration layer's ingest bridge
    if (xdna_is_universal(g)) {
        const int rc = node->op == GGML_OP_MUL_MAT_ID
            ? xdna_run_universal_id(dev, node, *plan)
            : xdna_run_universal(dev, node, *plan);
        if (rc != 0) {
            GGML_ABORT("%s: the universal run failed for %s\n", __func__, node->name);
        }
        return GGML_STATUS_SUCCESS;
    }

    if (plan->k_tiles > 1 || plan->n_tiles > 1) {
        if (xdna_run_tiled(dev, node, *plan) != 0) {
            GGML_ABORT("%s: tiled run failed for %s\n", __func__, node->name);
        }
        return GGML_STATUS_SUCCESS;
    }

    void * w_bo[XDNA_RING_SLOTS] = { NULL };
    ggml_backend_xdnawin_buffer_context * w_ctx = (ggml_backend_xdnawin_buffer_context *) node->src[0]->buffer->context;
    for (const ggml_backend_xdnawin_packed & e : w_ctx->packed) {
        if (e.tensor == node->src[0]) {
            for (int s = 0; s < XDNA_RING_SLOTS; ++s) {
                w_bo[s] = e.bo[s] ? e.bo[s] : e.bo[0];
            }
            break;
        }
    }
    if (!w_bo[0]) {
        GGML_ABORT("%s: weights %s have no tile-packed copy\n", __func__, node->src[0]->name);
    }

    // the ring: retire c-1, then stage chunk c into the slot's own feed and
    // output and push it. every slot owns a feed and an output, so nothing
    // stages over a submission in flight and one transport serves both
    // engines
    // slot s serves the chunks c with c % XDNA_RING_SLOTS == s: arm each
    // queue with exactly the submissions it will make, which is what lets
    // one auto-restart launch cover the whole node when the runtime
    // services it
    if (engine == 1) {
        for (int s = 0; s < XDNA_RING_SLOTS; ++s) {
            const int64_t served = plan->chunks > s ? (plan->chunks - s + XDNA_RING_SLOTS - 1) / XDNA_RING_SLOTS : 0;
            xdna_exec_arm(rt.run[s], (int) served);
        }
    }

    int slot = 0;
    for (int64_t c = 0; c < plan->chunks; ++c) {
        const int64_t c0   = c * plan->chunk;
        const int64_t rows = xdna_chunk_rows(*plan, n_tok, c);
        void * run = rt.run[slot];

        // with one slot the next chunk stages into the feed and output the
        // previous submission still reads, so retire it first
        if (c > 0) {
            const int      prev = (slot + XDNA_RING_SLOTS - 1) % XDNA_RING_SLOTS;
            const int64_t  p0   = (c - 1) * plan->chunk;
            if (xdna_drain(dev, rt.run[prev], dev->bo_out[prev], node, p0,
                           std::min(plan->chunk, n_tok - p0), g) != 0) {
                GGML_ABORT("%s: submission failed for %s\n", __func__, node->name);
            }
        }

        if (engine == 1) {
            xdna_stage_feed(dev, node->src[1], c0, rows, g, w_bo[slot]);
            if (xdna_exec_submit(run, w_bo[slot], dev->bo_out[slot], NULL) != 0) {
                GGML_ABORT("%s: submission failed for %s\n", __func__, node->name);
            }
        } else {
            xdna_stage_acts(dev, node->src[1], c0, rows, plan->chunk, slot);
            if (xdna_exec_submit(run, w_bo[slot], dev->bo_in[slot], dev->bo_out[slot]) != 0) {
                GGML_ABORT("%s: submission failed for %s\n", __func__, node->name);
            }
        }
        dev->submits++;
        dev->rows += rows;
        dev->padded_rows += plan->chunk;

        slot = (slot + 1) % XDNA_RING_SLOTS;
    }

    const int      last = (int) ((plan->chunks - 1) % XDNA_RING_SLOTS);
    const int64_t  tail = (plan->chunks - 1) * plan->chunk;
    if (xdna_drain(dev, rt.run[last], dev->bo_out[last], node, tail,
                   xdna_chunk_rows(*plan, n_tok, plan->chunks - 1), g) != 0) {
        GGML_ABORT("%s: submission failed for %s\n", __func__, node->name);
    }

    return GGML_STATUS_SUCCESS;
}

// whether the geometry table has a slot for this node, without the caller
// keeping a plan of its own
static inline bool xdna_has_plan(ggml_backend_xdnawin_device_context * dev, const ggml_tensor * node) {
    if (ggml_is_view(node) || node->op == GGML_OP_NONE) {
        return false;
    }
    struct xdna_plan plan;
    return xdna_make_plan(dev, node, &plan);
}

// the same slice ggml_graph_view makes. that one lives in ggml.c and is not
// exported, so the plugin carries its own
static struct ggml_cgraph xdna_graph_view(ggml_cgraph * cgraph0, int i0, int i1) {
    struct ggml_cgraph view = *cgraph0;
    view.n_nodes   = i1 - i0;
    view.n_leafs   = 0;
    view.nodes     = cgraph0->nodes + i0;
    view.leafs     = NULL;
    view.grads     = NULL;
    view.grad_accs = NULL;
    view.uid       = 0;
    return view;
}

static enum ggml_status ggml_backend_xdnawin_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_xdnawin_device_context * dev = (ggml_backend_xdnawin_device_context *) backend->device->context;

    for (int i = 0; i < cgraph->n_nodes;) {
        ggml_tensor * node = cgraph->nodes[i];

        struct xdna_plan plan;
        const bool planned = xdna_make_plan(dev, node, &plan);
        if (!planned && xdna_policy.mode != GGML_XDNAWIN_MODE_DEVICE) {
            // the co-processor mode: the sched puts only planned nodes in this
            // graph, so anything else here is a gate that changed its mind
            if (!ggml_is_view(node) && node->op != GGML_OP_NONE) {
                GGML_ABORT("%s: no NPU plan for %s (%s)\n", __func__, node->name, ggml_op_desc(node));
            }
            ++i;
            continue;
        }

        if (planned) {
            const enum ggml_status st = xdna_compute_node(dev, node, &plan);
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            ++i;
            continue;
        }

        // the plan gate declined this node: it and the run of nodes behind it
        // that the gate declines go to the host runner this device carries, so
        // the graph stays on one device across the glue between two NPU nodes
        int j = i + 1;   // node i is already known to have no plan
        while (j < cgraph->n_nodes && !xdna_has_plan(dev, cgraph->nodes[j])) {
            ++j;
        }

        ggml_cgraph view = xdna_graph_view(cgraph, i, j);

        ggml_backend_t cpu = xdna_host_runner(dev);
        const enum ggml_status ec = cpu->iface.graph_compute(cpu, &view);
        if (ec != GGML_STATUS_SUCCESS) {
            return ec;
        }

        i = j;
    }

    return GGML_STATUS_SUCCESS;
}

// the ring drains every submission before graph_compute returns, so a recorded
// event is already in the past and a wait has nothing to hold on
static void ggml_backend_xdnawin_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_UNUSED(backend);
    GGML_UNUSED(event);
}

static void ggml_backend_xdnawin_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_UNUSED(backend);
    GGML_UNUSED(event);
}

static ggml_backend_i ggml_backend_xdnawin_interface = {
    /* .get_name                = */ ggml_backend_xdnawin_name,
    /* .free                    = */ ggml_backend_xdnawin_backend_free,
    /* .set_tensor_async        = */ ggml_backend_xdnawin_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_xdnawin_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_xdnawin_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_xdnawin_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ ggml_backend_xdnawin_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_xdnawin_graph_compute,
    /* .event_record            = */ ggml_backend_xdnawin_event_record,
    /* .event_wait              = */ ggml_backend_xdnawin_event_wait,
    /* .graph_optimize          = */ NULL,
};

// ---------------------------------------------------------------------------
// device
// ---------------------------------------------------------------------------

static const char * ggml_backend_xdnawin_device_name(ggml_backend_dev_t dev) {
    return ((ggml_backend_xdnawin_device_context *) dev->context)->name.c_str();
}

static const char * ggml_backend_xdnawin_device_description(ggml_backend_dev_t dev) {
    return ((ggml_backend_xdnawin_device_context *) dev->context)->description.c_str();
}

// the device owns only the staging it reserved at creation; it has no pool to
// hand out. reporting 0/0 here would make llama-model.cpp substitute host memory
// into the default layer split (llama-model.cpp:1632-1634) and give the device a
// share of the model, which it cannot serve: it runs only the MUL_MAT nodes that
// have a kernel slot, and llama.cpp aborts when a pre-allocated tensor lands in a
// buffer whose ops the device cannot run (ggml-backend.cpp:1089)
static void ggml_backend_xdnawin_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    const ggml_backend_xdnawin_device_context * dctx = (const ggml_backend_xdnawin_device_context *) dev->context;

    // the co-processor mode owns no share of the model: reporting room here would
    // make llama-model.cpp hand the device a share it cannot serve
    if (xdna_policy.mode != GGML_XDNAWIN_MODE_DEVICE) {
        *total = dctx->ring_in_bytes + dctx->ring_out_bytes;
        *free  = 0;   // already reserved; nothing here to split the model across
        return;
    }

    // a device-mode XDNA buffer is host backed, so the room the layer splitter and
    // --fit may fill is the room the OS has
#ifdef _WIN32
    MEMORYSTATUSEX ms{ sizeof(ms) };
    if (GlobalMemoryStatusEx(&ms)) {
        *total = (size_t) ms.ullTotalPhys;
        *free  = (size_t) ms.ullAvailPhys;
        return;
    }
#endif
    *total = dctx->ring_in_bytes + dctx->ring_out_bytes;
    *free  = 0;
}

static enum ggml_backend_dev_type ggml_backend_xdnawin_device_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    if (xdna_policy.mode == GGML_XDNAWIN_MODE_DEVICE) {
        // an integrated GPU class device: it hosts its own tensors out of host
        // memory, which is what the layer splitter and --fit split across
        return GGML_BACKEND_DEVICE_TYPE_IGPU;
    }
    // an ACCEL device, like BLAS: the NPU partitions work inside the host's own
    // memory, it does not host a share of the model. claiming GPU type would put
    // it in the layer splitter, whose share it cannot serve
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

static void ggml_backend_xdnawin_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_xdnawin_device_name(dev);
    props->description = ggml_backend_xdnawin_device_description(dev);
    props->type        = ggml_backend_xdnawin_device_get_type(dev);
    ggml_backend_xdnawin_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ xdna_policy.mode == GGML_XDNAWIN_MODE_DEVICE,
        /* .mmap_support          = */ false,
    };
}

static ggml_backend_t ggml_backend_xdnawin_device_init(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_xdnawin_device_context * dctx = (ggml_backend_xdnawin_device_context *) dev->context;

    ggml_backend_xdnawin_context * ctx = new ggml_backend_xdnawin_context{ dctx->name, dctx };

    return new ggml_backend{
        /* .guid    = */ ggml_backend_xdnawin_guid(),
        /* .iface   = */ ggml_backend_xdnawin_interface,
        /* .device  = */ dev,
        /* .context = */ ctx,
    };
}

// the device's own buffer type, laid out exactly as the host does inside a host-mapped
// BO, so the staging paths below read the same bytes they read out of a CPU
// buffer and a tensor that lands here needs no re-laying. apps that load the
// backends before parsing --xdna-mode create the device under the default mode,
// so the type is made on demand the first time a device-mode query needs it
static void xdna_ensure_buft(ggml_backend_xdnawin_device_context * ctx, ggml_backend_dev_t dev) {
    if (!ctx->buft) {
        ctx->buft = new ggml_backend_buffer_type{
            /* .iface   = */ ggml_backend_xdnawin_buffer_type_interface,
            /* .device  = */ dev,
            /* .context = */ new ggml_backend_xdnawin_buffer_type_context{ "XDNAWIN" },
        };
    }
}

// the co-processor mode owns no buffer of its own: it reads and writes the host's
// memory, the same bytes the CPU track reads. handing out a private buffer type
// there would make the model loader re-lay the tensors that land in it. in device
// mode the device is standalone and does host its own tensors, in the BO backed
// buffer type attached to it
static ggml_backend_buffer_type_t ggml_backend_xdnawin_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_xdnawin_device_context * dctx = (ggml_backend_xdnawin_device_context *) dev->context;
    if (xdna_policy.mode == GGML_XDNAWIN_MODE_DEVICE) {
        xdna_ensure_buft(dctx, dev);
        return dctx->buft;
    }
    return ggml_backend_cpu_buffer_type();
}

// the ops a device-mode graph runs on the host runner this device carries: the
// glue that sits between two NPU matmuls. taking these here keeps the chain on
// one device, so the scheduler does not split the graph at every norm and copy
// and move the tensors across the device boundary. the heavy ops that read the
// model's own memory (attention, convolutions) stay on the CPU device
static bool xdna_glue_ok(const ggml_tensor * op) {
    switch (op->op) {
        // a device that hands out its own buffer type must claim the weights it
        // offloaded: they are OP_NONE leaves and OP_VIEW views, pinned in place,
        // so ggml-backend.cpp:1407 aborts if any backend serving that buffer
        // declines them. the host runner runs them as no-ops
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_DUP:
        case GGML_OP_CONT:
        case GGML_OP_CPY:
        case GGML_OP_SET:
        case GGML_OP_SET_ROWS:
        case GGML_OP_GET_ROWS:
        case GGML_OP_GET_ROWS_BACK:
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_ACC:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_SCALE:
        case GGML_OP_REPEAT:
        case GGML_OP_REPEAT_BACK:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SUM:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
        case GGML_OP_ARGMAX:
        case GGML_OP_CLAMP:
        case GGML_OP_TRI:
        case GGML_OP_FILL:
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_GROUP_NORM:
        case GGML_OP_L2_NORM:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_ROPE:
        case GGML_OP_UNARY:
        case GGML_OP_GLU:
            return true;
        default:
            return false;
    }
}

static bool ggml_backend_xdnawin_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_xdnawin_device_context * dctx = (ggml_backend_xdnawin_device_context *) dev->context;
    if (xdna_policy.mode == GGML_XDNAWIN_MODE_OFF) {
        // the device stays alive for the registry (it snapshotted the pointer at
        // load time), but off mode claims nothing: no node runs on it
        return false;
    }
    struct xdna_plan plan;
    if (xdna_make_plan(dctx, op, &plan)) {
        return true;
    }
    if (xdna_policy.mode != GGML_XDNAWIN_MODE_DEVICE) {
        return false;
    }
    // device mode claims only the empty ops (the weights and views pinned in its
    // own buffer); the CPU backend reads that host-mapped buffer in place, so it
    // runs every other op (norms, rope, attention, kv, small matmuls)
    return ggml_op_is_empty(op->op);
}

// the device reads host memory in place in the co-processor mode: any host buffer
// is in reach, so the sched never copies a tensor to serve a node there. in
// device mode it also serves its own buffer type, which is where its share of
// the model lives
static bool ggml_backend_xdnawin_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_xdnawin_device_context * dctx = (ggml_backend_xdnawin_device_context *) dev->context;
    if (xdna_policy.mode == GGML_XDNAWIN_MODE_DEVICE && buft == dctx->buft) {
        return true;
    }
    return ggml_backend_buft_is_host(buft);
}

static bool ggml_backend_xdnawin_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_xdnawin_device_context * dctx = (ggml_backend_xdnawin_device_context *) dev->context;
    if (xdna_policy.mode != GGML_XDNAWIN_MODE_DEVICE) {
        // the NPU partitions work, it must not steal nodes from the CPU path
        return false;
    }
    // only a node the geometry table has a kernel slot for is worth the NPU
    struct xdna_plan plan;
    return xdna_make_plan(dctx, op, &plan);
}

// the ring drains every submission before graph_compute returns, so an event on
// this device marks a point that is already in the past: recording and waiting
// cost nothing and never reorder work
static ggml_backend_event_t ggml_backend_xdnawin_device_event_new(ggml_backend_dev_t dev) {
    return new ggml_backend_event{
        /* .device  = */ dev,
        /* .context = */ NULL,
    };
}

static void ggml_backend_xdnawin_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    delete event;
}

static void ggml_backend_xdnawin_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    GGML_UNUSED(event);
}

static const struct ggml_backend_device_i ggml_backend_xdnawin_device_i = {
    /* .get_name             = */ ggml_backend_xdnawin_device_name,
    /* .get_description      = */ ggml_backend_xdnawin_device_description,
    /* .get_memory           = */ ggml_backend_xdnawin_device_get_memory,
    /* .get_type             = */ ggml_backend_xdnawin_device_get_type,
    /* .get_props            = */ ggml_backend_xdnawin_device_get_props,
    /* .init_backend         = */ ggml_backend_xdnawin_device_init,
    /* .get_buffer_type      = */ ggml_backend_xdnawin_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ NULL,
    /* .supports_op          = */ ggml_backend_xdnawin_device_supports_op,
    /* .supports_buft        = */ ggml_backend_xdnawin_device_supports_buft,
    /* .offload_op           = */ ggml_backend_xdnawin_device_offload_op,
    /* .event_new            = */ ggml_backend_xdnawin_device_event_new,
    /* .event_free           = */ ggml_backend_xdnawin_device_event_free,
    /* .event_synchronize    = */ ggml_backend_xdnawin_device_event_synchronize,
};

// ---------------------------------------------------------------------------
// devices and registration
// ---------------------------------------------------------------------------

static std::vector<ggml_backend_dev_t> xdna_devs;

static const char * ggml_backend_xdnawin_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return "XDNAWIN";
}

static size_t ggml_backend_xdnawin_reg_get_device_count(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return xdna_devs.size();
}

static ggml_backend_dev_t ggml_backend_xdnawin_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_UNUSED(reg);
    GGML_ASSERT(index < xdna_devs.size());
    return xdna_devs[index];
}

static void * ggml_backend_xdnawin_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    if (std::strcmp(name, "ggml_backend_xdnawin_init") == 0) {
        return (void *) ggml_backend_xdnawin_init;
    }
    if (std::strcmp(name, "ggml_backend_xdnawin_set_micro_batch") == 0) {
        return (void *) ggml_backend_xdnawin_set_micro_batch;
    }
    if (std::strcmp(name, "ggml_backend_xdnawin_set_geom_mode") == 0) {
        return (void *) ggml_backend_xdnawin_set_geom_mode;
    }
    if (std::strcmp(name, "ggml_backend_xdnawin_set_mode") == 0) {
        return (void *) ggml_backend_xdnawin_set_mode;
    }
    if (std::strcmp(name, "ggml_backend_xdnawin_set_min_shape") == 0) {
        return (void *) ggml_backend_xdnawin_set_min_shape;
    }
    return NULL;

    GGML_UNUSED(reg);
}

static const struct ggml_backend_reg_i ggml_backend_xdnawin_reg_i = {
    /* .get_name         = */ ggml_backend_xdnawin_reg_get_name,
    /* .get_device_count = */ ggml_backend_xdnawin_reg_get_device_count,
    /* .get_device       = */ ggml_backend_xdnawin_reg_get_device,
    /* .get_proc_address = */ ggml_backend_xdnawin_get_proc_address,
};

static struct ggml_backend_reg ggml_backend_xdnawin_reg_s = {
    /* .api_version = */ GGML_BACKEND_API_VERSION,
    /* .iface       = */ ggml_backend_xdnawin_reg_i,
    /* .context     = */ NULL,
};

// the manifest sits next to the artifact unless GGML_XDNA_MANIFEST names it
static std::string xdna_manifest_path(const std::string & artifact) {
    const char * env = std::getenv("GGML_XDNA_MANIFEST");
    if (env && *env) {
        return env;
    }
    return artifact + ".geom";
}

// the artifact trio the build embedded (xdna-artifact-blob.cpp, generated by
// embed-artifact.cmake from CMakeLists.txt): the backend needs no artifact
// path from the caller. the XRT xclbin loader is file based, so on first use
// the bytes are materialized into a per-user cache directory and the path
// based loaders read them from there. GGML_XDNA_ARTIFACT still overrides this
// for callers that bring their own artifact
extern "C" const unsigned char xdna_blob_xclbin[];
extern "C" const unsigned char xdna_blob_geom[];
extern "C" const unsigned char xdna_blob_insts[];
extern "C" const unsigned long long xdna_blob_xclbin_size;
extern "C" const unsigned long long xdna_blob_geom_size;
extern "C" const unsigned long long xdna_blob_insts_size;
extern "C" const char xdna_blob_name[];

// write a blob only when the cache lacks it: a second process racing on the
// same cache renames its own complete copy over, never a partial read
static bool xdna_write_blob(const std::string & path, const unsigned char * bytes, unsigned long long size) {
    std::error_code ec;
    const auto have = std::filesystem::file_size(path, ec);
    if (!ec && have == size) {
        return true;
    }
    const std::string tmp = path + ".part." + std::to_string(
        (unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count());
    {
        std::ofstream f(tmp, std::ios::binary);
        if (!f) {
            return false;
        }
        f.write((const char *) bytes, (std::streamsize) size);
        if (!f.good()) {
            std::filesystem::remove(tmp, ec);
            return false;
        }
    }
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        std::error_code probe_ec;
        return std::filesystem::file_size(path, probe_ec) == size;  // a racer won the rename
    }
    return true;
}

// the cache directory the embedded trio materializes into: %LOCALAPPDATA%
// when the OS provides it, the system temp directory otherwise
static const std::string & xdna_embedded_path() {
    static const std::string base = []() -> std::string {
        const char * local = std::getenv("LOCALAPPDATA");
        std::error_code ec;
        std::filesystem::path root = (local && *local)
            ? std::filesystem::path(local)
            : std::filesystem::temp_directory_path(ec);
        if (ec) {
            return {};
        }
        root = root / "ggml-xdnawin" / xdna_blob_name;
        std::filesystem::create_directories(root, ec);
        if (ec) {
            return {};
        }
        const std::string dir = root.string();
        if (xdna_write_blob(dir + ".xclbin", xdna_blob_xclbin, xdna_blob_xclbin_size)
            && xdna_write_blob(dir + ".xclbin.geom", xdna_blob_geom, xdna_blob_geom_size)
            && xdna_write_blob(dir + ".xclbin.insts.bin", xdna_blob_insts, xdna_blob_insts_size)) {
            // the readers append their own suffix to this path, so hand back the
            // xclbin itself and not the stem of the trio
            return dir + ".xclbin";
        }
        return {};
    }();
    return base;
}

// what a device-mode device carries that a co-processor one does not: its own
// buffer type, laying tensors out exactly as the host does inside a host-mapped
// BO, so the staging paths below read the same bytes they read out of a CPU
// buffer and a tensor that lands here needs no re-laying
static void xdna_attach_device_ctx(ggml_backend_xdnawin_device_context * ctx, ggml_backend_dev_t dev) {
    if (xdna_policy.mode != GGML_XDNAWIN_MODE_DEVICE) {
        return;
    }
    ctx->buft = new ggml_backend_buffer_type{
        /* .iface   = */ ggml_backend_xdnawin_buffer_type_interface,
        /* .device  = */ dev,
        /* .context = */ new ggml_backend_xdnawin_buffer_type_context{ "XDNAWIN" },
    };
}

static ggml_backend_dev_t xdna_add_device(const char * artifact) {
    void * rt = xdna_exec_open(artifact);
    if (!rt) {
        GGML_LOG_WARN("%s: no NPU runtime for %s\n", __func__, artifact);
        return NULL;
    }

    const std::string  manifest = xdna_manifest_path(artifact);
    struct ggml_xdnawin_geom geoms[XDNA_MAX_GEOMS];
    const int n = xdna_read_manifest(manifest.c_str(), geoms, XDNA_MAX_GEOMS);
    if (n == 0) {
        GGML_LOG_WARN("%s: no kernel slots in %s, the artifact has nothing to schedule\n", __func__, manifest.c_str());
        return NULL;
    }

    ggml_backend_xdnawin_device_context * ctx = new ggml_backend_xdnawin_device_context();
    ctx->name           = "XDNAWIN";
    ctx->description    = "AMD AI-attached NPU";
    ctx->artifact       = artifact;
    ctx->rt             = rt;
    ctx->uni_launches   = 0;

    for (int i = 0; i < n; ++i) {
        ggml_backend_xdnawin_rt_geom r;
        r.g     = geoms[i];
        r.run[0] = xdna_exec_plan(rt, geoms[i].fn);
        if (!r.run[0]) {
            GGML_LOG_WARN("%s: kernel %s not found in the artifact\n", __func__, geoms[i].fn);
            continue;
        }
        ctx->geoms.push_back(r);
    }
    if (ctx->geoms.empty()) {
        GGML_LOG_WARN("%s: no kernel slot usable for %s\n", __func__, artifact);
        xdna_exec_close(rt);   // the hw_context and the device are still pinned here
        delete ctx;
        return NULL;
    }

    // the rings take their final size here: the runtime keeps a system wide
    // partition table, so growing them mid-graph is what exhausts it
    xdna_ring_reserve_all(ctx);

    ggml_backend_dev_t dev = new ggml_backend_device{
        /* .iface   = */ ggml_backend_xdnawin_device_i,
        /* .reg     = */ &ggml_backend_xdnawin_reg_s,
        /* .context = */ ctx,
    };

    // the device keeps no buffer type in the co-processor mode: it shares the
    // host's memory, so the model loader keeps the layers it offloads nowhere in
    // the CPU buffer llama.cpp picked and the NPU reads those same bytes. in
    // device mode the device is standalone and gets its own type, attached here
    // once the device object the type points at exists
    xdna_attach_device_ctx(ctx, dev);

    xdna_timer_granularity_begin();
    xdna_devs.push_back(dev);
    return dev;
}

static void xdna_free_device(ggml_backend_dev_t dev) {
    ggml_backend_xdnawin_device_context * ctx = (ggml_backend_xdnawin_device_context *) dev->context;
    for (ggml_backend_xdnawin_rt_geom & r : ctx->geoms) {
        for (int s = 0; s < XDNA_RING_SLOTS; ++s) {
            xdna_exec_close(r.run[s]);
        }
    }
    for (int s = 0; s < XDNA_RING_SLOTS; ++s) {
        xdna_exec_close(ctx->bo_in[s]);
        xdna_exec_close(ctx->bo_out[s]);
    }
    for (int s = 0; s < XDNA_UNI_RING; ++s) {
        xdna_exec_close(ctx->bo_in_u[s]);
        for (int c = 0; c < XDNA_UNI_COLS; ++c) {
            xdna_exec_close(ctx->bo_out_u[s][c]);
        }
    }
    if (ctx->buft) {
        delete (ggml_backend_xdnawin_buffer_type_context *) ctx->buft->context;
        delete ctx->buft;
    }
    if (ctx->cpu_backend) {
        // the CPU backend frees and deletes itself
        ggml_backend_free(ctx->cpu_backend);
        ctx->cpu_backend = NULL;
    }
    // the context is what owes the runtime its hw_context and device back
    xdna_exec_close(ctx->rt);
    xdna_timer_granularity_end();
    delete ctx;
    delete dev;
}

// the exit hook behind xdna_atexit_guard: anything still on the device list
// never went through ggml_backend_xdnawin_free, so it still owes the runtime its
// hw_context and its device. the loop is empty for apps that did free it
// the exit hook behind xdna_atexit_guard: apps that never went through
// ggml_backend_xdnawin_free (llama-cli --list-devices, llama-server on exit) still
// hold the device here. do NOT release it: the xrt frees fault once the process
// is at exit (the driver's tables are already gone), and no guard can catch that
// across the runtime's frames. the partitions are the process's own: the OS
// reclaims them as it dies, and the next process gets a fresh table, as the
// back-to-back runs show
static void ggml_xdna_cleanup(void) {
    if (xdna_perf_on) {
        ggml_backend_xdnawin_perf_report();
    }
    for (ggml_backend_dev_t dev : xdna_devs) {
        GGML_LOG_WARN("%s: the app exited without freeing %s, its partitions stay pinned\n", __func__,
                      ggml_backend_dev_name(dev));
    }
}

// ---------------------------------------------------------------------------
// public API
// ---------------------------------------------------------------------------

ggml_backend_xdnawin_buffer_t ggml_backend_xdnawin_buffer_alloc(ggml_backend_xdnawin_buffer_type_t buft, size_t size) {
    return ggml_backend_xdnawin_buffer_type_alloc_buffer(buft, size);
}

ggml_backend_xdnawin_buffer_t ggml_backend_xdnawin_buffer_alloc_n(ggml_backend_xdnawin_buffer_type_t buft, size_t n, size_t size) {
    return ggml_backend_xdnawin_buffer_type_alloc_buffer(buft, n*size);
}

size_t ggml_backend_xdnawin_buffer_get_alignment(ggml_backend_xdnawin_buffer_type_t buft) {
    return ggml_backend_xdnawin_buffer_type_get_alignment(buft);
}

size_t ggml_backend_xdnawin_buffer_get_alignment_n(ggml_backend_xdnawin_buffer_type_t buft, size_t n) {
    return ggml_backend_xdnawin_buffer_type_get_alignment_n(buft, n);
}

size_t ggml_backend_xdnawin_buffer_get_max_size(ggml_backend_xdnawin_buffer_type_t buft) {
    return ggml_backend_xdnawin_buffer_type_get_max_size(buft);
}

size_t ggml_backend_xdnawin_buffer_get_alloc_size(ggml_backend_xdnawin_buffer_type_t buft, const struct ggml_tensor * tensor) {
    return ggml_backend_xdnawin_buffer_type_get_alloc_size(buft, tensor);
}

size_t ggml_backend_xdnawin_buffer_get_alloc_size_n(ggml_backend_xdnawin_buffer_type_t buft, size_t n, const struct ggml_tensor * tensor) {
    GGML_UNUSED(buft);
    return n * ggml_nbytes(tensor);
}

uint32_t ggml_backend_xdnawin_get_device_count() {
    return (uint32_t) xdna_devs.size();
}

ggml_backend_xdnawin_device_t ggml_backend_xdnawin_get_device(uint32_t i) {
    GGML_ASSERT(i < xdna_devs.size());
    return xdna_devs[i];
}

// one NPU per process: the index is part of the ABI, but a second device is not
// enumerated
ggml_backend_xdnawin_device_t ggml_backend_xdnawin_init(const char * artifact, uint32_t device) {
    GGML_UNUSED(device);
    if (xdna_policy.mode == GGML_XDNAWIN_MODE_OFF) {
        return NULL;    // the mode is off: no device, no hw_context
    }
    if (!artifact || !*artifact) {
        artifact = std::getenv("GGML_XDNA_ARTIFACT");
    }
    if (!artifact || !*artifact) {
        const std::string & embedded = xdna_embedded_path();
        if (!embedded.empty()) {
            artifact = embedded.c_str();
        }
    }
    if (!artifact || !*artifact) {
        return NULL;
    }
    for (ggml_backend_dev_t dev : xdna_devs) {
        if (((ggml_backend_xdnawin_device_context *) dev->context)->artifact == artifact) {
            return dev;
        }
    }
    return xdna_add_device(artifact);
}

void ggml_backend_xdnawin_free(ggml_backend_xdnawin_device_t device) {
    if (!device) {
        return;
    }
    for (auto it = xdna_devs.begin(); it != xdna_devs.end(); ++it) {
        if (*it == device) {
            xdna_devs.erase(it);
            break;
        }
    }
    xdna_free_device(device);
}

ggml_backend_xdnawin_buffer_type_t ggml_backend_xdnawin_get_buffer_type(ggml_backend_xdnawin_device_t device) {
    if (!device) {
        return NULL;
    }
    return ggml_backend_xdnawin_device_get_buffer_type(device);
}

void ggml_backend_xdnawin_set_micro_batch(const int * sizes, int n) {
    if (n < 0) {
        n = 0;
    }
    xdna_policy.micro.assign(sizes, sizes + n);
}

void ggml_backend_xdnawin_set_geom_mode(bool exact_only, float max_pad_waste, int min_tokens) {
    xdna_policy.exact_only = exact_only;
    if (max_pad_waste >= 1.0f) {
        xdna_policy.max_pad_waste = max_pad_waste;
    }
    if (min_tokens >= 1) {
        xdna_policy.min_tokens = min_tokens;
    }
}

void ggml_backend_xdnawin_set_mode(enum ggml_xdnawin_mode mode) {
    xdna_policy.mode = mode;
    // do NOT free the devices here. the registry registers this backend by calling
    // ggml_backend_xdnawin_reg() and snapshots the device pointer into its own device
    // list at that moment, before --xdna-mode is parsed. freeing the device would
    // leave a dangling pointer there, and the next props / --list-devices / --fit /
    // scheduler query would fault. the mode is a policy switch the device callbacks
    // read: in off mode the device stays alive but inert (it claims no op, does no
    // offload, serves only host buffers), and the exit hook releases its partitions
}

// the soft floors are clamped at 1: a zero floor would claim every node
void ggml_backend_xdnawin_set_min_shape(int min_m, int min_n, int min_k) {
    xdna_policy.min_m = std::max(1, min_m);
    xdna_policy.min_n = std::max(1, min_n);
    xdna_policy.min_k = std::max(1, min_k);
    xdna_policy.min_explicit = true;    // the caller asked for these floors
}

// padded rows make the cost of the static geometry visible: the NPU only wins when
// the submissions are wide enough to amortize the per-command driver tax
void ggml_backend_xdnawin_perf_report() {
    for (ggml_backend_dev_t dev : xdna_devs) {
        ggml_backend_xdnawin_device_context * ctx = (ggml_backend_xdnawin_device_context *) dev->context;
        if (ctx->rows == 0) {
            continue;
        }
        GGML_LOG_INFO("%s: %llu submissions, %llu token rows, %llu padded rows (%.2fx padding)\n",
            __func__,
            (unsigned long long) ctx->submits,
            (unsigned long long) ctx->rows,
            (unsigned long long) ctx->padded_rows,
            (double) ctx->padded_rows / (double) ctx->rows);
        if (xdna_perf_on) {
            GGML_LOG_INFO("%s: %llu us pack, %llu us stage/h2d, %llu us run_start, %llu us wait, %llu us d2h, %llu us unpack, %llu us sidecar\n",
                __func__,
                (unsigned long long) ctx->perf_pack_us,
                (unsigned long long) ctx->perf_stage_us,
                (unsigned long long) ctx->perf_exec_us,
                (unsigned long long) ctx->perf_page_us,
                (unsigned long long) ctx->perf_d2h_us,
                (unsigned long long) ctx->perf_drain_us,
                (unsigned long long) ctx->perf_sidecar_us);
        }
    }
}

// devices are enumerated from the embedded trio unless GGML_XDNA_ARTIFACT
// names another artifact; without either, and when the cache could not be
// written, the registry is empty and the backend claims nothing, which is
// the intended host-stub behaviour
ggml_backend_reg_t ggml_backend_xdnawin_reg() {
    if (xdna_devs.empty() && xdna_policy.mode == GGML_XDNAWIN_MODE_OFF) {
        return NULL;    // the mode is off: the registry stays empty
    }
    if (xdna_devs.empty()) {
        const char * artifact = std::getenv("GGML_XDNA_ARTIFACT");
        if (!artifact || !*artifact) {
            const std::string & embedded = xdna_embedded_path();
            if (!embedded.empty()) {
                artifact = embedded.c_str();
            }
        }
        if (artifact && *artifact) {
            // one guard for the whole init: a runtime that throws while binding
            // the device, the xclbin or the run slots leaves the registry empty
            // and the graph runs on the CPU track
            try {
                xdna_add_device(artifact);
            } catch (const std::exception & e) {
                GGML_LOG_WARN("%s: the NPU init failed (%s), the graph runs on the CPU\n", __func__, e.what());
            } catch (...) {
                GGML_LOG_WARN("%s: the NPU init faulted, the graph runs on the CPU\n", __func__);
            }
        }
    }
    if (xdna_devs.empty()) {
        return NULL;
    }
    return &ggml_backend_xdnawin_reg_s;
}

GGML_BACKEND_DL_IMPL(ggml_backend_xdnawin_reg)


