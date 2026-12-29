// Probe the looping ingest_multi artifact on the device over several queue
// iterations, using only the C++ member symbols the XDNA1 runtime exports
// (XDNA1_NOTES section 1: the flat C entry points stub xclbin loading).
//
// The probe drives the same contract the workspace backend uses:
//   opcode=3 at arg 0, instr BO at 1, ninstr at 2, feed BO at 3, out BO at 4,
//   the instr BO in the kernel's own group (group 1 / SRAM, hw_context ctor),
//   data BOs HOST_ONLY in group 0, and the stamp rule for readiness instead
//   of COMPLETED.
//
// rev 2 fixes the three ways the old probe starved:
//   run_wait_for(dur=0) waits FOREVER (it blocks on the driver sync object of
//   a command that never retires, which is what made the process sit until the
//   150s timeout kill). every retire poll is now bounded (500ms), and it only
//   runs after the stamp page already says the result landed.
//   start_auto is attempted only when the xclbin's own bytes carry countedAutoRestart:
//   a rejected autostart poisons the command allocation ("bad command state,
//   can't launch"), so an artifact without counters takes the one-shot path.
//   the output BO is synced FROM_DEVICE before its words are read, the same
//   order the backend's read uses.
//
// The feed carries a hand-built INT8 packet (fmt=1, nrows=4, ntoks=8, k=32):
// weights all 1, activations biased by 127 with bias V, per-token scale 1.0,
// so the core must write 32*V into the first ntoks*nrows = 32 output words.
// Between polls the probe rewrites the activation grid on the host page with a
// new V and re-syncs: a new value coming back is the hardware's own proof that
// another queue iteration consumed the new feed bytes.
//
// build: clang-cl /nologo /std:c++17 /MD /EHsc ingest_probe.cpp /Fe:ingest_probe.exe
// run:   ingest_probe.exe <artifact.xclbin> <insts.bin> [iters] [tag]

#define _CRT_SECURE_NO_WARNINGS 1

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <new>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

static FILE * g_log = NULL;
#define PF(...) do { if (g_log) { std::fprintf(g_log, __VA_ARGS__); std::fflush(g_log); } } while (0)

static std::vector<unsigned char> read_file(const char * path) {
    std::vector<unsigned char> bytes;
    FILE * fp = fopen(path, "rb");
    if (!fp) {
        PF("  missing file: %s\n", path);
        return bytes;
    }
    fseek(fp, 0, SEEK_END);
    const long n = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    bytes.resize((size_t) (n < 0 ? 0 : n));
    if (!bytes.empty() && fread(bytes.data(), 1, bytes.size(), fp) != bytes.size()) {
        bytes.clear();
    }
    fclose(fp);
    return bytes;
}

// scan the raw xclbin for the auto-restart counters the loader looks for
static bool has_token(const std::vector<unsigned char> & bytes, const char * token) {
    const size_t n = std::strlen(token);
    if (bytes.size() < n) {
        return false;
    }
    for (size_t i = 0; i + n <= bytes.size(); ++i) {
        if (bytes[i] == (unsigned char) token[0] && std::memcmp(bytes.data() + i, token, n) == 0) {
            return true;
        }
    }
    return false;
}

// the artifact's geometry (64x32x64 build): feed 1776 words, out 2048 words
static const size_t FEED_WORDS = 1776;
static const size_t OUT_WORDS = 2048;
static const uint32_t XDNA_ZEN_MAGIC = 0x584E5055u;
static const uint32_t OUT_STAMP = 0x7FFFFFFFu;

struct xdna_xrt_cpp {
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
    void * (* run_new)(void *, void *);
    void   (* run_set_arg)(void *, unsigned int, const void *);
    void   (* run_set_scalar)(void *, int, const void *, unsigned long long);
    void   (* run_start_auto)(void *, const unsigned int &);
    void   (* run_update_arg)(void *, unsigned int, const void *);
    void   (* run_start)(void *);
    int    (* run_wait_for)(void *, const std::chrono::milliseconds &);
    void   (* del_run)(void *);
    void   (* del_kernel)(void *);
    void   (* del_bo)(void *);
    void   (* del_hw_context)(void *);
    void   (* del_device)(void *);
} f = {};

static void * g_lib = NULL;

static void * xdlsym(const char * name) {
#ifdef _WIN32
    return (void *) GetProcAddress((HMODULE) g_lib, name);
#else
    return NULL;
#endif
}

static bool bind_one(const char * name, void ** slot) {
    void * s = xdlsym(name);
    *slot = s;
    PF("  %-72s %s\n", name, s ? "exported" : "MISSING");
    return s != NULL;
}

static bool bind_all() {
    bool all = true;
    all = bind_one("??0device@xrt@@QEAA@I@Z", (void * *) &f.device_new) && all;
    all = bind_one("??0xclbin@xrt@@QEAA@AEBV?$basic_string@DU?$char_traits@D@std@@V?$allocator@D@2@@std@@@Z", (void * *) &f.xclbin_new) && all;
    all = bind_one("?get_uuid@xclbin@xrt@@QEBA?AVuuid@2@XZ", (void * *) &f.xclbin_get_uuid) && all;
    all = bind_one("?register_xclbin@device@xrt@@QEAA?AVuuid@2@AEBVxclbin@2@@Z", (void * *) &f.device_register) && all;
    all = bind_one("??0hw_context@xrt@@QEAA@AEBVdevice@1@AEBVuuid@1@W4access_mode@01@@Z", (void * *) &f.hw_context_new) && all;
    all = bind_one("??0kernel@xrt@@QEAA@AEBVhw_context@1@AEBV?$basic_string@DU?$char_traits@D@std@@V?$allocator@D@2@@std@@@Z", (void * *) &f.kernel_new) && all;
    all = bind_one("?group_id@kernel@xrt@@QEBAHH@Z", (void * *) &f.kernel_group_id) && all;
    all = bind_one("??0bo@xrt@@QEAA@AEBVhw_context@1@_KW4flags@01@I@Z", (void * *) &f.bo_new_ctx) && all;
    all = bind_one("??0bo@xrt@@QEAA@AEBVdevice@1@_KW4flags@01@I@Z", (void * *) &f.bo_new_dev) && all;
    all = bind_one("?map@bo@xrt@@QEAAPEAXXZ", (void * *) &f.bo_map) && all;
    all = bind_one("?sync@bo@xrt@@QEAAXW4xclBOSyncDirection@@_K1@Z", (void * *) &f.bo_sync) && all;
    all = bind_one("??0run@xrt@@QEAA@AEBVkernel@1@@Z", (void * *) &f.run_new) && all;
    all = bind_one("?set_arg_at_index@run@xrt@@AEAAXHAEBVbo@2@@Z", (void * *) &f.run_set_arg) && all;
    all = bind_one("?set_arg_at_index@run@xrt@@AEAAXHPEBX_K@Z", (void * *) &f.run_set_scalar) && all;
    all = bind_one("?start@run@xrt@@QEAAXAEBUautostart@2@@Z", (void * *) &f.run_start_auto) && all;
    all = bind_one("?update_arg_at_index@run@xrt@@AEAAXHAEBVbo@2@@Z", (void * *) &f.run_update_arg) && all;
    all = bind_one("?start@run@xrt@@QEAAXXZ", (void * *) &f.run_start) && all;
    all = bind_one("?wait@run@xrt@@QEBA?AW4ert_cmd_state@@AEBV?$duration@_JU?$ratio@$00$0DOI@@std@@@chrono@std@@@Z", (void * *) &f.run_wait_for) && all;
    all = bind_one("??1run@xrt@@QEAA@XZ", (void * *) &f.del_run) && all;
    all = bind_one("??1kernel@xrt@@QEAA@XZ", (void * *) &f.del_kernel) && all;
    all = bind_one("??1bo@xrt@@QEAA@XZ", (void * *) &f.del_bo) && all;
    all = bind_one("??1hw_context@xrt@@QEAA@XZ", (void * *) &f.del_hw_context) && all;
    all = bind_one("??1device@xrt@@QEAA@XZ", (void * *) &f.del_device) && all;
    return all;
}

static void guarded(const char * label, std::function<void()> fn) {
    try {
        fn();
    } catch (const std::exception & e) {
        PF("  %s threw: %s\n", label, e.what());
    } catch (...) {
        PF("  %s faulted\n", label);
    }
}

// the head the core's router reads, for the INT8 family over k=32
struct xdna_pkt {
    uint32_t head[16];
    uint8_t w[4 * 32];    // nrows * w_pitch
    uint8_t a[8 * 32];    // ntoks * a_stride
    float asc[8];         // one scale per token
    int32_t sums[8];      // one per (token, sub block)
};

static void build_pkt(xdna_pkt * p, int v) {
    p->head[0] = XDNA_ZEN_MAGIC;
    p->head[1] = 1;              // F_INT8
    p->head[2] = 7;              // seq
    p->head[3] = 0;              // row0
    p->head[4] = 4;              // nrows
    p->head[5] = 0;              // tok0
    p->head[6] = 8;              // ntoks
    p->head[7] = 32;             // k
    p->head[8] = 1;              // nkb
    p->head[9] = 32;             // w_pitch
    p->head[10] = 32;            // a_stride
    p->head[11] = 4;             // y_pitch
    p->head[12] = 0;             // expert_rows (dense)
    p->head[13] = 0xFFFFFFFFu;   // expert_id (none)
    p->head[14] = 0x3F800000u;   // gscale 1.0f
    p->head[15] = 0;             // flags: live packet
    for (size_t i = 0; i < 4u * 32u; ++i) {
        p->w[i] = 1;
    }
    for (size_t i = 0; i < 8u * 32u; ++i) {
        p->a[i] = (uint8_t) (127 + v);
    }
    for (int t = 0; t < 8; ++t) {
        p->asc[t] = 1.0f;
        p->sums[t] = 0;
    }
}

// poll the mapped host page an output BO backs until no word of the live
// window carries the stamp any more: the shim's output DMA overwriting the
// stamp is the hardware's own readiness signal (XDNA1_NOTES section 3)
static int wait_page(uint32_t * page, size_t words, uint32_t stamp, int ms) {
    for (int t = 0; t < ms; ++t) {
        bool left = false;
        for (size_t i = 0; i < words; ++i) {
            if (page[i] == stamp) {
                left = true;
                break;
            }
        }
        if (!left) {
            return t;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return -1;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        return 2;
    }
    const char * xcl_path = argv[1];
    const char * insts_path = argv[2];
    const int iters = argc > 3 ? atoi(argv[3]) : 4;
    const char * tag = argc > 4 ? argv[4] : "run";

    char log_path[192];
    _snprintf_s(log_path, sizeof(log_path), sizeof(log_path),
        "C:\\Users\\user\\Desktop\\xdna-aie-build\\probe\\probe_last_ingest_%s.txt", tag);
    g_log = fopen(log_path, "w");
    if (!g_log) {
        return 3;
    }
    PF("ingest_probe rev 2, iters=%d\n", iters);

    PF("== 1. resolve the runtime ==\n");
#ifdef _WIN32
    const char * dll = "C:\\Windows\\System32\\xrt_coreutil.dll";
    const std::string s(dll);
    const size_t sep = s.find_last_of("\\/");
    if (sep != std::string::npos) {
        const std::string core = s.substr(0, sep + 1) + "xrt_core.dll";
        HMODULE core_h = LoadLibraryA(core.c_str());
        PF("  sibling xrt_core.dll: %s\n", core_h ? "loaded" : "missing");
    }
    g_lib = LoadLibraryA(dll);
    if (!g_lib) {
        g_lib = LoadLibraryA("xrt_coreutil.dll");
    }
#endif
    if (!g_lib) {
        PF("  xrt_coreutil.dll is not loadable here\n");
        return 1;
    }
    const bool all_ok = bind_all();
    PF("  cpp set complete: %s\n", all_ok ? "yes" : "no");
    if (!all_ok) {
        return 1;
    }

    PF("== 2. open the one persistent context ==\n");
    void * dev = NULL;
    guarded("device(0)", [&]() { dev = f.device_new(operator new(4096), 0u); });
    PF("  device -> %p\n", dev);
    if (!dev) {
        return 0;
    }

    const std::vector<unsigned char> xcl_bytes = read_file(xcl_path);
    const bool has_ar = has_token(xcl_bytes, "countedAutoRestart");
    PF("  xclbin %zu bytes, countedAutoRestart present: %d\n", xcl_bytes.size(), has_ar ? 1 : 0);
    const std::string xp(xcl_path);
    void * xcl = NULL;
    guarded("xclbin(path)", [&]() { xcl = f.xclbin_new(operator new(4096), xp); });
    PF("  xclbin -> %p\n", xcl);

    void * uuid = NULL;
    guarded("xclbin.get_uuid", [&]() { uuid = f.xclbin_get_uuid(xcl, operator new(4096)); });
    PF("  uuid -> %p\n", uuid);

    guarded("device.register_xclbin", [&]() {
        f.device_register(dev, operator new(4096), xcl);
    });

    void * ctx = NULL;
    guarded("hw_context(17)", [&]() { ctx = f.hw_context_new(operator new(4096), dev, uuid, 17u); });
    PF("  hw_context -> %p\n", ctx);
    if (!ctx) {
        return 0;
    }

    PF("== 3. open the kernel ==\n");
    const std::string kn(argc > 6 ? argv[6] : "ingest_multi");
    void * k = NULL;
    guarded("kernel(ingest_multi)", [&]() { k = f.kernel_new(operator new(4096), ctx, kn); });
    PF("  kernel -> %p\n", k);
    if (!k) {
        return 0;
    }
    int gid = -1;
    guarded("kernel.group_id(1)", [&]() { gid = f.kernel_group_id(k, 1u) & 0xffff; });
    PF("  instr group -> %d\n", gid);
    for (unsigned i = 0; i < 8; ++i) {
        int g = -999;
        guarded("kernel.group_id(i)", [&]() { g = f.kernel_group_id(k, i) & 0xffff; });
        PF("  arg %u group %d\n", i, g);
    }

    PF("== 4. allocate the BOs ==\n");
    std::vector<unsigned char> insts = read_file(insts_path);
    PF("  insts %zu bytes\n", insts.size());

    void * bo_i = NULL;
    guarded("bo(hwctx,instr,CACHEABLE,gid)", [&]() {
        bo_i = f.bo_new_ctx(operator new(4096), ctx, (unsigned long long) insts.size(),
                            (1u << 24), gid);
    });
    if (!bo_i) {
        guarded("bo(hwctx,instr,normal,gid)", [&]() {
            bo_i = f.bo_new_ctx(operator new(4096), ctx, (unsigned long long) insts.size(), 0u, gid);
        });
    }
    void * bo_feed = NULL;
    guarded("bo(dev,feed,HOST_ONLY,0)", [&]() {
        bo_feed = f.bo_new_dev(operator new(4096), dev, (unsigned long long) FEED_WORDS * 4,
                               (1u << 29), 0);
    });
    void * bo_y = NULL;
    guarded("bo(dev,out,HOST_ONLY,0)", [&]() {
        bo_y = f.bo_new_dev(operator new(4096), dev, (unsigned long long) OUT_WORDS * 4,
                            (1u << 29), 0);
    });
    PF("  bo instr=%p feed=%p y=%p\n", bo_i, bo_feed, bo_y);
    if (!bo_feed || !bo_y) {
        return 0;
    }

    unsigned * feed_page = (unsigned *) (bo_feed ? f.bo_map(bo_feed) : NULL);
    unsigned * y_page = (unsigned *) (bo_y ? f.bo_map(bo_y) : NULL);
    void * instr_page = bo_i ? f.bo_map(bo_i) : NULL;
    PF("  pages feed=%p y=%p instr=%p\n", (void *) feed_page, (void *) y_page, instr_page);
    if (!feed_page || !y_page) {
        return 0;
    }

    PF("== 5. stamp the output and stage the packet ==\n");
    for (size_t i = 0; i < OUT_WORDS; ++i) {
        y_page[i] = OUT_STAMP;
    }
    PF("  stamped %zu words\n", OUT_WORDS);

    xdna_pkt pkt;
    build_pkt(&pkt, 1);
    std::memcpy(feed_page, &pkt, sizeof pkt);
    PF("  packet %zu bytes into a %zu word feed\n", sizeof pkt, FEED_WORDS);
    if (instr_page) {
        std::memcpy(instr_page, insts.data(), insts.size());
    }
    f.bo_sync(bo_i, 0, (unsigned long long) insts.size(), 0);
    f.bo_sync(bo_feed, 0, (unsigned long long) FEED_WORDS * 4, 0);

    PF("== 6. bind the slot and launch the counted auto-restart queue ==\n");
    void * run = NULL;
    guarded("run(kernel)", [&]() { run = f.run_new(operator new(4096), k); });
    PF("  run -> %p\n", run);
    if (!run) {
        return 0;
    }
    const uint64_t opcode = 3;
    const uint32_t ninstr = (uint32_t) insts.size();
    PF("  binding opcode/ninstr/instr/feed/out\n");
    guarded("bind opcode", [&]() { f.run_set_scalar(run, 0, &opcode, sizeof(opcode)); });
    guarded("bind ninstr", [&]() { f.run_set_scalar(run, 2, &ninstr, sizeof(ninstr)); });
    guarded("bind instr", [&]() { f.run_set_arg(run, 1, bo_i); });
    guarded("bind feed", [&]() { f.run_set_arg(run, 3, bo_feed); });
    guarded("bind out", [&]() { f.run_set_arg(run, 4, bo_y); });

    // the driver rejects autostart for this artifact (no countedAutoRestart in
    // its kernel metadata), so the probe walks the queue the same way the
    // workspace backend does when autostart is refused: one plain launch per
    // one-shot path: submission on the same handle, re-bound with set_arg. the
    // rules the backend's comments force are honored here: update_arg only ever
    // runs on a live auto-restart queue (it blocks while a command is in flight)
    // and every retire poll is bounded, so nothing here waits on the driver's
    // sync object of a command that may never retire. readiness is the stamp
    // rule on the mapped output page, not COMPLETED.
    // a launch that never retires poisons the handle ("bad command state,
    // can't launch"), and a bo_sync taken while that command is still in
    // flight blocks on the driver's sync object: the handle is rebuilt before
    // the next submission, and instr/feed are committed exactly once
    auto rearm = [&]() -> bool {
        if (run) {
            guarded("del poisoned run", [&]() { f.del_run(run); });
            run = NULL;
        }
        if (k) {
            guarded("del poisoned kernel", [&]() { f.del_kernel(k); });
            k = NULL;
        }
        guarded("kernel rector", [&]() { k = f.kernel_new(operator new(4096), ctx, kn); });
        guarded("run rector", [&]() { if (k) { run = f.run_new(operator new(4096), k); } });
        if (!run) {
            return false;
        }
        guarded("rebind opcode", [&]() { f.run_set_scalar(run, 0, &opcode, sizeof(opcode)); });
        guarded("rebind ninstr", [&]() { f.run_set_scalar(run, 2, &ninstr, sizeof(ninstr)); });
        guarded("rebind args", [&]() {
            f.run_set_arg(run, 1, bo_i);
            f.run_set_arg(run, 3, bo_feed);
            f.run_set_arg(run, 4, bo_y);
        });
        return true;
    };

    // two launch modes:
    //  ar: the counted auto-restart queue, attempted only on an artifact that
    //      carries countedAutoRestart; the queue stays armed, so the host only
    //      moves feed bytes between iterations and watches the y page for the
    //      value that matches the newest packet.
    //  plain: one launch per submission with set_arg rebinds (what the backend
    //      falls back to when autostart is refused).
    const bool want_ar = argc > 5 && std::strcmp(argv[5], "ar") == 0;
    const bool ar_mode = want_ar && has_ar;
    if (want_ar && !ar_mode) {
        PF("  no countedAutoRestart in the xclbin: autostart not attempted, one-shot path\n");
    }
    const size_t live = 32;   // ntoks * nrows
    int landed = 0;
    int retired = 0;
    bool poison = false;

    xdna_pkt p0;
    build_pkt(&p0, 1);
    std::memcpy(feed_page, &p0, sizeof p0);
    f.bo_sync(bo_feed, 0, (unsigned long long) FEED_WORDS * 4, 0);

    if (ar_mode) {
        unsigned int n = (unsigned int) iters;
        bool armed = false;
        guarded("run.start_auto(iters)", [&]() {
            f.run_start_auto(run, n);
            armed = true;
        });
        PF("  start_auto(%u): armed=%d\n", n, armed ? 1 : 0);
        if (armed) {
            for (int it = 0; it < iters; ++it) {
                const int v = it + 1;
                if (v > 1) {
                    xdna_pkt p2;
                    build_pkt(&p2, v);
                    std::memcpy(feed_page, &p2, sizeof p2);
                    f.bo_sync(bo_feed, 0, (unsigned long long) FEED_WORDS * 4, 0);
                }
                const float want = (float) (32 * v);
                int seen = 0;
                for (int t = 0; t < 5000; ++t) {
                    int hits = 0;
                    for (size_t i = 0; i < live; ++i) {
                        if (((float *) y_page)[i] == want) {
                            ++hits;
                        }
                    }
                    if (hits == (int) live) {
                        seen = hits;
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                PF("  ar it=%d v=%d: page reached want=%g after %dms\n", it, v,
                    want, seen ? 1 : 5000);
                if (seen) {
                    // hand the page home before trusting its words
                    f.bo_sync(bo_y, 1, (unsigned long long) OUT_WORDS * 4, 0);
                    int back = 0;
                    for (size_t i = 0; i < live; ++i) {
                        if (((float *) y_page)[i] == want) {
                            ++back;
                        }
                    }
                    PF("  ar it=%d v=%d: want=%g home=%d/%zu\n", it, v, want, back, live);
                    ++landed;
                }
            }
            // the counted queue retires per iteration once its counters are in
            // the kernel metadata; ask for retirement with a BOUNDED wait. dur
            // (0) would wait forever and block on the driver's sync object
            const std::chrono::milliseconds dur(500);
            int st = -1;
            for (int round = 0; round < 6; ++round) {
                guarded("run retire", [&]() { st = f.run_wait_for(run, dur); });
                if (st == 4) {
                    break;
                }
            }
            retired = st == 4 ? iters : 0;
            PF("  queue retire state=%d\n", st);
            PF("  auto-restart iterations that consumed new feed: %d/%d\n", landed, iters);
            goto cleanup;
        }
        // a rejected autostart poisons the command allocation the handle sits
        // on: every later start answers "bad command state, can't launch", so
        // the slot rebuilds the kernel with the run and rebinds (backend rearm)
        if (!rearm()) {
            PF("  rearm failed: no handle for the one-shot path\n");
        }
    }

    for (int it = 0; it < iters; ++it) {
        if (poison) {
            PF("  it=%d: handle poisoned by the launch that never retired, rearming\n", it);
            if (!rearm()) {
                PF("  rearm failed, stopping the walk\n");
                break;
            }
        }
        const int v = it + 1;
        xdna_pkt p2;
        build_pkt(&p2, v);
        std::memcpy(feed_page, &p2, sizeof p2);
        // only the stamped output BO and the feed bytes move per enqueue: a
        // sync on the instr BO taken while a command is still in flight blocks
        // on the driver's sync object, which is what hung the rev-2 walk
        for (size_t i = 0; i < OUT_WORDS; ++i) {
            y_page[i] = OUT_STAMP;
        }
        f.bo_sync(bo_feed, 0, (unsigned long long) FEED_WORDS * 4, 0);
        f.bo_sync(bo_y, 0, (unsigned long long) OUT_WORDS * 4, 0);
        guarded("rebind args", [&]() {
            f.run_set_arg(run, 1, bo_i);
            f.run_set_arg(run, 3, bo_feed);
            f.run_set_arg(run, 4, bo_y);
        });
        PF("  it=%d: pre-start\n", it);
        guarded("run.start", [&]() { if (run) { f.run_start(run); } });
        PF("  it=%d: start ok\n", it);
        // readiness is the stamp rule on the mapped page: the shim's output
        // DMA overwrites the stamp the moment the result is home
        const int ms = wait_page(y_page, live, OUT_STAMP, 5000);
        const float want = (float) (32 * v);
        int hits = 0;
        int st = -1;
        if (ms >= 0) {
            // hand the page home before its words are trusted
            f.bo_sync(bo_y, 1, (unsigned long long) OUT_WORDS * 4, 0);
            for (size_t i = 0; i < live; ++i) {
                if (((float *) y_page)[i] == want) {
                    ++hits;
                }
            }
            // retirement is requested only once the result is home, and with a
            // BOUNDED wait: a zero duration means wait forever, which blocks on
            // the driver's sync object and is what made the old probe hang
            const std::chrono::milliseconds dur(500);
            for (int round = 0; round < 6 && run; ++round) {
                guarded("run retire", [&]() { st = f.run_wait_for(run, dur); });
                if (st == 4) {
                    break;
                }
            }
        }
        PF("  it=%d v=%d: stamp-gone=%dms hits=%d/%zu want=%g wait=%d\n", it, v,
            ms, hits, live, want, st);
        if (st == 4) {
            ++retired;
        }
        if (hits == (int) live) {
            ++landed;
        }
        // a command that never retired leaves its handle unable to relaunch
        poison = st != 4;
    }
    if (poison) {
        // free the in-flight command before teardown: a hw_context destructor
        // that runs with a live command blocks and leaks the device slot
        if (rearm()) {
            PF("  teardown rearm ok\n");
        } else {
            PF("  teardown rearm failed\n");
        }
    }
    PF("  launches that retired: %d/%d\n", retired, iters);
    PF("  launches that landed valid output: %d/%d\n", landed, iters);

cleanup:
    guarded("del run", [&]() { if (run) { f.del_run(run); } });
    guarded("del kernel", [&]() { if (k) { f.del_kernel(k); } });
    guarded("del instr bo", [&]() { f.del_bo(bo_i); });
    guarded("del feed bo", [&]() { f.del_bo(bo_feed); });
    guarded("del y bo", [&]() { f.del_bo(bo_y); });
    guarded("del hw_context", [&]() { f.del_hw_context(ctx); });
    guarded("del device", [&]() { f.del_device(dev); });
    PF("done\n");
    return 0;
}
