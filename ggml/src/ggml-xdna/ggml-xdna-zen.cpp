//
// ggml-xdna-zen.cpp: the SoC engine body. See ggml-xdna-zen.h for the block
// layout. Every SIMD body here is guarded by a probe, never by a brand test,
// so the same binary runs where the lane is missing.
//

#include "ggml-xdna-zen.h"
#include "ggml-xdna-exec.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

// the SIMD bodies are x86 only: the engine keeps its scalar reference paths
// everywhere else, so an ARM host still runs the same timeline
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define XDNA_ZEN_X86 1
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#ifdef XDNA_ZEN_X86
#include <intrin.h>
#include <immintrin.h>
#endif
// windows.h defines min / max macros that would break std::min below
#undef min
#undef max
#else
#ifdef XDNA_ZEN_X86
#include <cpuid.h>
#include <immintrin.h>
#endif
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif
#endif

// ---------------------------------------------------------------------------
// the global NPU absence invariant
//
// one flag, read by the triage. false makes the triage report the NPU queue as
// busy, so every tile falls to the CPU tracks. no other branch consults it
// ---------------------------------------------------------------------------
static std::atomic<bool> xdna_zen_npu_flag{true};

void xdna_zen_set_npu_available(bool available) {
    xdna_zen_npu_flag.store(available);
}

bool xdna_zen_npu_available() {
    return xdna_zen_npu_flag.load();
}

// ---------------------------------------------------------------------------
// the integrated APU invariant
//
// an XDNA SoC puts its NPU in the same L3 the CPU cores share, so a store that
// feeds the driver's operand is visible to two consumers. the writer flashes
// its own stores before raising the tile's progress counter; a discrete card
// needs none of that
// ---------------------------------------------------------------------------
static std::atomic<bool> xdna_zen_apu_flag{true};

void xdna_zen_set_integrated_apu(bool integrated) {
    xdna_zen_apu_flag.store(integrated);
}

bool xdna_zen_integrated_apu() {
    return xdna_zen_apu_flag.load();
}

// the facade hooks the NPU bridge uses: the engine drives the same execution
// core the backend's inline path drives. the runtime keeps a system wide
// partition table, so a process may hold one context only: the driver opens it
// and hands it over, and the bridge borrows it instead of opening its own
static void * xdna_zen_ctx = nullptr;

void xdna_zen_attach_context(void * ctx) {
    xdna_zen_ctx = ctx;
}

static void * xdna_zen_facade_open(const char * artifact) {
    (void) artifact;
    return xdna_zen_ctx;
}

static int xdna_zen_facade_submit(void * slot, void * feed, void * out) {
    return xdna_exec_submit(slot, feed, out, nullptr);
}

static void xdna_zen_facade_retarget(void * slot, int ordinal, void * bo) {
    xdna_bind(slot, ordinal, bo);
}

static void xdna_zen_facade_map(void * bo) {
    (void) xdna_map(bo);
}

static const XdnaZenFacadeHooks xdna_zen_facade_hooks = {
    xdna_zen_facade_open,
    xdna_exec_plan,
    xdna_exec_arm,
    xdna_zen_facade_submit,
    xdna_exec_read,
    xdna_zen_facade_map,
    xdna_zen_facade_retarget,
    xdna_exec_close,
};

// ---------------------------------------------------------------------------
// startup probe
// ---------------------------------------------------------------------------
static xdna_zen_hw xdna_zen_caps = {};

static inline bool xdna_zen_cpuid(int leaf, uint32_t out[4]) {
#ifdef _MSC_VER
    int regs[4];
    __cpuidex(regs, leaf, 0);
    out[0] = (uint32_t) regs[0];
    out[1] = (uint32_t) regs[1];
    out[2] = (uint32_t) regs[2];
    out[3] = (uint32_t) regs[3];
    return out[0] != 0 || out[1] != 0 || out[2] != 0 || out[3] != 0;
#elif defined(XDNA_ZEN_X86)
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid((unsigned) leaf, &a, &b, &c, &d)) {
        return false;
    }
    out[0] = a;
    out[1] = b;
    out[2] = c;
    out[3] = d;
    return true;
#else
    (void) leaf;
    out[0] = out[1] = out[2] = out[3] = 0;
    return false;
#endif
}

void xdna_zen_probe_hw(xdna_zen_hw * hw) {
    hw->logical = (int) std::thread::hardware_concurrency();
    if (hw->logical < 1) {
        hw->logical = 1;
    }

    uint32_t r[4] = {0, 0, 0, 0};
    hw->avx2 = hw->avx512 = hw->vnni512 = false;
    hw->brand[0] = '\0';

    // leaf 7 subleaf 0 carries the ISA feature bits on both vendors
    if (xdna_zen_cpuid(7, r)) {
        hw->avx2     = (r[1] & (1u << 5)) != 0;
        hw->avx512   = (r[1] & (1u << 16)) != 0;
        hw->vnni512  = hw->avx512 && (r[2] & (1u << 11)) != 0;
    }

    // SMT width: AMD puts the thread count of one core in leaf 0x8000001E EBX
    // [15:8], Intel in leaf 1 EBX [15:8], both as a count minus one. the value
    // is clamped to what the logical count can actually hold
    int smt = 1;
    if (xdna_zen_cpuid(0x8000001E, r)) {
        const int w = (int) ((r[1] >> 8) & 0xFFu) + 1;
        if (w >= 1 && w <= hw->logical) {
            smt = w;
        }
    }
    if (smt == 1 && xdna_zen_cpuid(1, r)) {
        const int w = (int) ((r[1] >> 8) & 0xFFu);
        if (w >= 1 && w <= hw->logical) {
            smt = w;
        }
    }
    hw->smt_width = smt;
    hw->smt       = smt > 1;
    hw->physical  = hw->logical / smt;
    if (hw->physical < 1) {
        hw->physical = 1;
    }
    for (int c = 0; c < XDNA_ZEN_MAX_CORES; ++c) {
        uint64_t mask = 0;
        for (int s = 0; s < smt && c * smt + s < hw->logical; ++s) {
            mask |= (uint64_t) 1 << (c * smt + s);
        }
        hw->core_mask[c] = mask;
    }
    xdna_zen_caps = *hw;
}

// ---------------------------------------------------------------------------
// thread affinity: pin a worker to the logical lanes of one physical core
//
// a single bit hands that core's second SMT slot to nothing, which is what
// keeps a math lane from sharing the core's vector ALUs with a sibling
// ---------------------------------------------------------------------------
static inline void xdna_zen_affinity(uint64_t mask) {
#ifdef _WIN32
    SetThreadAffinityMask(GetCurrentThread(), (UINT_PTR) mask);
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int b = 0; b < 64; ++b) {
        if (mask & ((uint64_t) 1 << b)) {
            CPU_S(b, &set);
        }
    }
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
    (void) mask;
#endif
}

// 64B over-allocation, then trim: every payload must land on a vector boundary
// or each load of a lane crosses a line or a page
static inline uintptr_t xdna_zen_aligned(const void * p) {
    const uintptr_t a = (uintptr_t) p;
    return (a % XDNA_ZEN_CL) ? a + (XDNA_ZEN_CL - a % XDNA_ZEN_CL) : a;
}
// ---------------------------------------------------------------------------
// the format table
//
// the split is the container's, not the model's. a codec of -1 means no decoder
// is baked for that family yet, so the triage declines the node and the host
// lanes run it: nothing here approximates a container it cannot decode
// ---------------------------------------------------------------------------

// the NPU can take a container whose values come off one linear scale: the
// kernel's own output is then exact rather than refit
bool xdna_zen_npu_ok(int fmt) {
    switch (fmt) {
        case XDNA_ZEN_F_DENSE:
        case XDNA_ZEN_F_INT8:
        case XDNA_ZEN_F_INT4:
        case XDNA_ZEN_F_Q8_0:
        case XDNA_ZEN_F_MXFP4:
        case XDNA_ZEN_F_MXFP4_MOE:
        case XDNA_ZEN_F_NVFP4:
        case XDNA_ZEN_F_Q4_0:
            return true;
        default:
            return false;
    }
}

// the CPU track the triage falls to when the NPU cannot take the node
int xdna_zen_track_of(int fmt) {
    switch (fmt) {
        case XDNA_ZEN_F_DENSE:
        case XDNA_ZEN_F_INT8:
        case XDNA_ZEN_F_INT4:
        case XDNA_ZEN_F_Q8_0:
        case XDNA_ZEN_F_MXFP4:
        case XDNA_ZEN_F_MXFP4_MOE:
        case XDNA_ZEN_F_NVFP4:
        case XDNA_ZEN_F_Q4_0:
            return XDNA_ZEN_TRACK_NATIVE;
        case XDNA_ZEN_F_Q4_K:
        case XDNA_ZEN_F_IQ1_S:
            return XDNA_ZEN_TRACK_UNPACK;
        default:
            return XDNA_ZEN_TRACK_NONE;
    }
}

int xdna_zen_codec_of(int fmt) {
    switch (fmt) {
        case XDNA_ZEN_F_DENSE:
        case XDNA_ZEN_F_Q8_0:
        case XDNA_ZEN_F_Q4_0:
        case XDNA_ZEN_F_Q4_K:
        case XDNA_ZEN_F_IQ1_S:
            return fmt;
        default:
            return -1;
    }
}

// bytes per row of k values, in the shapes the codecs below read
static size_t xdna_zen_block_bytes_of(int fmt, int64_t k) {
    if (k <= 0) {
        return 0;
    }
    switch (fmt) {
        case XDNA_ZEN_F_DENSE:
            return (size_t) k;
        case XDNA_ZEN_F_Q8_0:
            return (size_t) ((k + 31) / 32) * 34;
        case XDNA_ZEN_F_Q4_0:
            return (size_t) ((k + 31) / 32) * 18;
        case XDNA_ZEN_F_Q4_K:
            return (size_t) ((k + 255) / 256) * 144;
        case XDNA_ZEN_F_IQ1_S:
            return (size_t) ((k + 255) / 256) * 50;
        default:
            return 0;
    }
}

static size_t xdna_zen_block_bytes(int fmt, int64_t k) {
    return xdna_zen_block_bytes_of(fmt, k);
}

// ---------------------------------------------------------------------------
// the lock-free rings
//
// one producer per ring: the triage pushes, so a push needs no CAS. the pulls
// are many consumer, and the producer only advances the tail once the payload
// and its sequence are already visible, so a puller never sees a half written
// slot and never spins
// ---------------------------------------------------------------------------
template <typename T>
void XdnaZenRing<T>::reserve(int capacity) {
    int cap = 1;
    while (cap < capacity && cap < (1 << 20)) {
        cap <<= 1;
    }
    cap_ = cap;
    slots_.reset(new XdnaZenSlot<T>[cap]);
    for (int i = 0; i < cap; ++i) {
        slots_[i].seq.store(0);
    }
    head_.store(0);
    tail_.store(0);
}

template <typename T>
void XdnaZenRing<T>::reset() {
    for (int i = 0; i < cap_; ++i) {
        slots_[i].seq.store(0);
    }
    head_.store(0);
    tail_.store(0);
}

template <typename T>
bool XdnaZenRing<T>::push(const T & item) {
    if (cap_ == 0) {
        return false;
    }
    const uint64_t mask = (uint64_t) (cap_ - 1);
    const uint64_t t = tail_.load(std::memory_order_relaxed);
    if (t - head_.load(std::memory_order_acquire) >= (uint64_t) cap_) {
        return false;
    }
    XdnaZenSlot<T> & slot = slots_[t & mask];
    slot.item = item;
    slot.seq.store(t + 1, std::memory_order_release);
    tail_.store(t + 1, std::memory_order_release);
    return true;
}

template <typename T>
bool XdnaZenRing<T>::pull(T & item) {
    if (cap_ == 0) {
        return false;
    }
    const uint64_t mask = (uint64_t) (cap_ - 1);
    uint64_t h = head_.load(std::memory_order_relaxed);
    for (;;) {
        if (h >= tail_.load(std::memory_order_acquire)) {
            return false;
        }
        uint64_t next = h + 1;
        if (!head_.compare_exchange_strong(h, next, std::memory_order_relaxed)) {
            continue;   // another consumer claimed it first
        }
        item = slots_[h & mask].item;
        return true;
    }
}

template <typename T>
int64_t XdnaZenRing<T>::depth() const {
    const int64_t d = (int64_t) (tail_.load(std::memory_order_relaxed)
                                - head_.load(std::memory_order_relaxed));
    return d > 0 ? d : 0;
}

template <typename T>
bool XdnaZenRing<T>::peek(int64_t & idx, T & item) const {
    if (cap_ == 0) {
        return false;
    }
    const uint64_t mask = (uint64_t) (cap_ - 1);
    const uint64_t h = head_.load(std::memory_order_relaxed);
    if (h >= tail_.load(std::memory_order_relaxed)) {
        return false;
    }
    idx = (int64_t) h;
    item = slots_[h & mask].item;
    return true;
}

template <typename T>
bool XdnaZenRing<T>::claim(int64_t idx, T & item) {
    if (cap_ == 0) {
        return false;
    }
    const uint64_t mask = (uint64_t) (cap_ - 1);
    uint64_t h = (uint64_t) idx;
    const uint64_t next = h + 1;
    if (!head_.compare_exchange_strong(h, next, std::memory_order_relaxed)) {
        return false;
    }
    if (next > tail_.load(std::memory_order_acquire)) {
        return false;
    }
    item = slots_[h & mask].item;
    return true;
}

// ---------------------------------------------------------------------------
// progress trackers
//
// a group is one constructive interference unit of the destination row, so a
// tile's rect covers whole groups except at the node's tail
// ---------------------------------------------------------------------------
static inline int64_t xdna_zen_align_up(int64_t v, int64_t a) {
    return (v % a) ? v + (a - v % a) : v;
}

// the writer's fence: a tile's stores must be flashed before its progress
// counter is raised, so the consumer across the CPU / NPU boundary never sees
// the counter ahead of the bytes. only an integrated APU pays for this
static inline void xdna_zen_writer_fence(void) {
#ifdef XDNA_ZEN_X86
    if (xdna_zen_integrated_apu()) {
        _mm_sfence();
    }
#endif
}

void XdnaZenProgress::reserve(int64_t n_out, int64_t tokens) {
    const int64_t s = (int64_t) (XDNA_ZEN_PACK / sizeof(float));
    scale_ = s > 0 ? s : 1;
    const int64_t rg = (n_out + scale_ - 1) / scale_;
    const int64_t tg = (tokens + scale_ - 1) / scale_;
    row_groups_ = rg > 0 ? (int) rg : 1;
    tok_groups_ = tg > 0 ? (int) tg : 1;
    groups_ = row_groups_ * tok_groups_;
    back_.reset(new XdnaZenCounter[groups_]);
    for (int i = 0; i < groups_; ++i) {
        back_[i].v.store(0);
    }
}

void XdnaZenProgress::reset() {
    for (int i = 0; i < groups_; ++i) {
        back_[i].v.store(0);
    }
}

int XdnaZenProgress::row_groups() const {
    return row_groups_;
}

int64_t XdnaZenProgress::row_group(int64_t row) const {
    if (row < 0) {
        row = 0;
    }
    const int64_t r = row / scale_;
    return r < row_groups_ ? r : row_groups_ - 1;
}

int64_t XdnaZenProgress::tok_group(int64_t tok) const {
    if (tok < 0) {
        tok = 0;
    }
    const int64_t t = tok / scale_;
    return t < tok_groups_ ? t : tok_groups_ - 1;
}

// a group is a rect cell: rows run along one axis, tokens along the other, so
// a token band cannot satisfy the counter a later token band still owes
int XdnaZenProgress::group_of(int64_t row, int64_t tok) const {
    return (int) (row_group(row) * tok_groups_ + tok_group(tok));
}

void XdnaZenProgress::release(int64_t row_lo, int64_t row_hi, int64_t tok_lo, int64_t tok_hi, uint64_t seq) {
    // the writer fenced its stores before calling this, so one release store
    // per group is the whole handoff
    xdna_zen_writer_fence();
    const int64_t rl = row_group(row_lo);
    const int64_t rr = row_group(row_hi > 0 ? row_hi - 1 : 0);
    const int64_t tl = tok_group(tok_lo);
    const int64_t tr = tok_group(tok_hi > 0 ? tok_hi - 1 : 0);
    for (int64_t r = rl; r <= rr; ++r) {
        for (int64_t t = tl; t <= tr; ++t) {
            back_[r * tok_groups_ + t].v.store(seq, std::memory_order_release);
        }
    }
}

bool XdnaZenProgress::ready(int64_t row_lo, int64_t row_hi, int64_t tok_lo, int64_t tok_hi, uint64_t seq) const {
    const int64_t rl = row_group(row_lo);
    const int64_t rr = row_group(row_hi > 0 ? row_hi - 1 : 0);
    const int64_t tl = tok_group(tok_lo);
    const int64_t tr = tok_group(tok_hi > 0 ? tok_hi - 1 : 0);
    for (int64_t r = rl; r <= rr; ++r) {
        for (int64_t t = tl; t <= tr; ++t) {
            if (back_[r * tok_groups_ + t].v.load(std::memory_order_acquire) < seq) {
                return false;
            }
        }
    }
    return true;
}

uint64_t XdnaZenProgress::value(int64_t row, int64_t tok) const {
    return back_[group_of(row, tok)].v.load(std::memory_order_acquire);
}

// ---------------------------------------------------------------------------
// the staging ring
//
// a band slot holds its rows back to back: flat int8, then the three per sub
// block arrays. every slot and every row starts on a line, so a vector load of
// a row never crosses one
// ---------------------------------------------------------------------------
// the spin hint: a lane that is waiting must not pin a core, and the math lanes
// share their physical core's ALUs
static inline void xdna_zen_relax(void) {
#ifdef XDNA_ZEN_X86
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

// the direct fetch stance's operand: the container bytes were never part of the
// staging working set, so the lines are pulled in ahead of the decode and kept
// out of the caches on the way in
static inline void xdna_zen_prefetch_nta(const uint8_t * p, int64_t bytes) {
#ifdef XDNA_ZEN_X86
    for (int64_t o = 0; o < bytes; o += (int64_t) XDNA_ZEN_CL) {
        _mm_prefetch((const char *) (p + o), _MM_HINT_NTA);
    }
#else
    (void) p;
    (void) bytes;
#endif
}

// the window is a power of two so a band's slot is a mask, never a divide
static inline int64_t xdna_zen_pow2_clamp(int64_t v) {
    int64_t w = XDNA_ZEN_WINDOW_MIN;
    while (w < XDNA_ZEN_WINDOW_MAX && (w << 1) <= v) {
        w <<= 1;
    }
    return w;
}

// one row, whether it lives in a staging slot or in a lane's direct fetch
// scratch: flat int8, then one scale, one affine offset and one weight sum per
// sub block. one layout definition, so both are read the same way
static inline float * xdna_zen_row_scale_of(int8_t * flat, int64_t k) {
    return (float *) (flat + xdna_zen_align_up(k, (int64_t) XDNA_ZEN_CL));
}
static inline float * xdna_zen_row_offset_of(float * scales, int64_t nkb) {
    return scales + xdna_zen_align_up(nkb * (int64_t) sizeof(float), (int64_t) XDNA_ZEN_CL)
        / (int64_t) sizeof(float);
}
static inline int32_t * xdna_zen_row_wsum_of(float * offsets, int64_t nkb) {
    return (int32_t *) ((uint8_t *) offsets
        + xdna_zen_align_up(nkb * (int64_t) sizeof(float), (int64_t) XDNA_ZEN_CL));
}
// bytes a row needs, so a lane's scratch and a staging slot agree
static inline int64_t xdna_zen_row_bytes(int64_t k, int64_t nkb) {
    const int64_t cl = (int64_t) XDNA_ZEN_CL;
    const int64_t aux    = xdna_zen_align_up(nkb * (int64_t) sizeof(float), cl);
    return xdna_zen_align_up(k, cl) + 2 * aux
        + xdna_zen_align_up(nkb * (int64_t) sizeof(int32_t), cl);
}

int XdnaZenStaging::configure(int64_t k, int64_t rows_per_band) {
    if (k <= 0 || rows_per_band <= 0) {
        cap_ = window_ = 0;
        return -1;
    }
    k_  = k;
    nkb_ = (k + XDNA_ZEN_SUB_BLOCK - 1) / XDNA_ZEN_SUB_BLOCK;
    rows_per_band_ = rows_per_band;

    row_stride_ = xdna_zen_row_bytes(k_, nkb_);
    band_bytes_ = xdna_zen_align_up(row_stride_ * rows_per_band_, (int64_t) XDNA_ZEN_CL);

    // the arena holds the widest window the throttle can ask for, so retargeting
    // never moves the arena; the live window opens where the window's budget
    // says and never leaves [MIN, MAX]
    cap_ = XDNA_ZEN_WINDOW_MAX;
    window_ = xdna_zen_pow2_clamp((int64_t) (XDNA_ZEN_L3_BYTES / band_bytes_));
    mask_ = window_ - 1;
    if (throttle_ == 0) {
        throttle_ = window_;   // keep a target the caller already asked for
    }
    closed_bands_ = 0;

    back_.assign((size_t) (band_bytes_ * cap_ + (int64_t) XDNA_ZEN_CL), 0);
    base_ = (uint8_t *) xdna_zen_aligned(back_.data());
    gen_.reset(new XdnaZenCounter[(size_t) cap_]);
    expect_.reset(new XdnaZenCounter[(size_t) cap_]);
    done_.reset(new XdnaZenCounter[(size_t) cap_]);
    readers_.reset(new XdnaZenCounter[(size_t) cap_]);
    for (int64_t i = 0; i < cap_; ++i) {
        gen_[i].v.store(0);
        expect_[i].v.store(0);
        done_[i].v.store(0);
        readers_[i].v.store(0);
    }
    return 0;
}

void XdnaZenStaging::reset() {
    closed_bands_ = 0;
    for (int64_t i = 0; i < cap_; ++i) {
        gen_[i].v.store(0);
        expect_[i].v.store(0);
        done_[i].v.store(0);
        readers_[i].v.store(0);
    }
}

int64_t XdnaZenStaging::capacity() const {
    return window_;
}

int64_t XdnaZenStaging::cap_k() const {
    return k_;
}

int64_t XdnaZenStaging::row_bytes() const {
    return row_stride_;
}

// one AND: the window is a power of two, so a band's slot costs no divide
int64_t XdnaZenStaging::band_slot(int64_t band) const {
    return mask_ ? band & mask_ : 0;
}

// the slot may be refilled once its occupant is unpinned and has taken every
// retire it owed: this declines rather than waiting
bool XdnaZenStaging::band_open(int64_t band) {
    if (window_ == 0 || band < 0) {
        return false;
    }
    const int64_t slot = band_slot(band);
    if (gen_[slot].v.load(std::memory_order_acquire) == (uint64_t) (band + 1)) {
        return false;   // this band is staged already
    }
    if (readers_[slot].v.load(std::memory_order_acquire) != 0) {
        return false;   // a reader still holds the occupant
    }
    return done_[slot].v.load(std::memory_order_acquire)
        >= expect_[slot].v.load(std::memory_order_acquire);
}

void XdnaZenStaging::set_consumers(int per_band) {
    consumers_ = per_band > 0 ? per_band : 1;
}

void XdnaZenStaging::set_throttle(int slots) {
    throttle_ = xdna_zen_pow2_clamp((int64_t) slots);
}

// the mask transition gate: the live slot count only moves once the work loop
// has rolled back to the arena's outer boundary and every slot is cold, so the
// slots above the new window stop being addressed and their lines fall out of
// the shared L3 working set
bool XdnaZenStaging::retarget_window() {
    if (cap_ == 0 || throttle_ == window_) {
        return false;
    }
    if (closed_bands_ % cap_ != 0) {
        return false;   // not at the boundary: bands still cross the slots
    }
    for (int64_t s = 0; s < cap_; ++s) {
        const uint64_t owed = expect_[s].v.load(std::memory_order_acquire);
        if (readers_[s].v.load(std::memory_order_acquire) != 0
            || done_[s].v.load(std::memory_order_acquire) < owed) {
            return false;   // a slot is still live under the old mask
        }
    }
    window_ = throttle_;
    mask_ = window_ - 1;
    return true;
}

void XdnaZenStaging::band_close(int64_t band, uint64_t seq) {
    (void) seq;
    const int64_t slot = band_slot(band);
    // the retires owed are raised before the stamp is published, so a reader
    // that sees the band staged never races an uncounted tile
    expect_[slot].v.fetch_add((uint64_t) (consumers_ > 0 ? consumers_ : 1),
                              std::memory_order_relaxed);
    gen_[slot].v.store((uint64_t) (band + 1), std::memory_order_release);
    ++closed_bands_;
}

bool XdnaZenStaging::band_ready(int64_t band, uint64_t seq) const {
    (void) seq;
    return band >= 0
        && gen_[band_slot(band)].v.load(std::memory_order_acquire)
            == (uint64_t) (band + 1);
}

// pin the staged band: the producer cannot refill a pinned slot, so a reader
// never watches its rows being overwritten. a band that is not staged declines
// and the caller takes the direct fetch stance
bool XdnaZenStaging::band_read(int64_t band, uint64_t seq) {
    (void) seq;
    if (band < 0 || window_ == 0) {
        return false;
    }
    const int64_t slot = band_slot(band);
    if (gen_[slot].v.load(std::memory_order_acquire) != (uint64_t) (band + 1)) {
        return false;
    }
    readers_[slot].v.fetch_add(1, std::memory_order_acquire);
    if (gen_[slot].v.load(std::memory_order_acquire) != (uint64_t) (band + 1)) {
        readers_[slot].v.fetch_sub(1, std::memory_order_release);   // the producer moved on
        return false;
    }
    return true;
}

void XdnaZenStaging::band_release(int64_t band) {
    if (band < 0) {
        return;
    }
    readers_[band_slot(band)].v.fetch_sub(1, std::memory_order_release);
}

// the tile's promise is fulfilled, whether the band was staged or fetched
// direct: a direct fetch still counts, so a slot's retires always close out
void XdnaZenStaging::band_done(int64_t band) {
    if (band < 0) {
        return;
    }
    done_[band_slot(band)].v.fetch_add(1, std::memory_order_release);
}

int XdnaZenStaging::readers(int64_t band) const {
    return band < 0 ? 0 : (int) readers_[band_slot(band)].v.load(std::memory_order_acquire);
}

// how many slots still hold work: a slot is live while its occupant is pinned
// or still owes a retire. core_1 asks for none before it shifts its identity
int XdnaZenStaging::live_bands() const {
    int live = 0;
    for (int64_t s = 0; s < cap_; ++s) {
        if (readers_[s].v.load(std::memory_order_acquire) != 0
            || done_[s].v.load(std::memory_order_acquire)
                   < expect_[s].v.load(std::memory_order_acquire)) {
            ++live;
        }
    }
    return live;
}

static inline uint8_t * xdna_zen_band_base(const uint8_t * base, int64_t band_bytes,
                                           int64_t band) {
    return (uint8_t *) xdna_zen_aligned(base + band * band_bytes);
}

int8_t * XdnaZenStaging::row_flat(int64_t band, int64_t row) const {
    return (int8_t *) xdna_zen_band_base(base_, band_bytes_, band_slot(band))
        + row * row_stride_;
}

float * XdnaZenStaging::row_scale(int64_t band, int64_t row) const {
    return xdna_zen_row_scale_of(row_flat(band, row), k_);
}

float * XdnaZenStaging::row_offset(int64_t band, int64_t row) const {
    return xdna_zen_row_offset_of(row_scale(band, row), nkb_);
}

int32_t * XdnaZenStaging::row_wsum(int64_t band, int64_t row) const {
    return xdna_zen_row_wsum_of(row_offset(band, row), nkb_);
}


// ---------------------------------------------------------------------------
// the activation side the lanes share
//
// one pass per node: the u8 operand of the int8 dot carries a +127 bias so the
// byte stays unsigned, and each sub block's byte sum feeds the bias correction
// the dots need. the grid's pitch is padded so a ZMM load of a token never runs
// past the allocation
// ---------------------------------------------------------------------------
uint8_t * xdna_zen_quantize_acts(const float * x, int64_t tokens, int64_t k,
                                 float * grid, int8_t * scratch) {
    static std::vector<uint8_t> owns;
    const int64_t stride = xdna_zen_align_up(k, (int64_t) XDNA_ZEN_K_BLOCK);
    uint8_t * a;
    if (scratch) {
        a = (uint8_t *) xdna_zen_aligned(scratch);
    } else {
        owns.assign((size_t) (tokens * stride + XDNA_ZEN_CL), 0);
        a = (uint8_t *) xdna_zen_aligned(owns.data());
    }

    for (int64_t t = 0; t < tokens; ++t) {
        float amax = 0.0f;
        for (int64_t i = 0; i < k; ++i) {
            const float v = x[t * k + i];
            amax = v > amax ? v : (v < -amax ? -v : amax);
        }
        // a zero row keeps the scale at one so the bias term stays finite
        const float s = amax > 0.0f ? amax / XDNA_ZEN_GRID : 1.0f;
        grid[t] = s;
        const float inv = 1.0f / s;
        uint8_t * at = a + t * stride;
        for (int64_t i = 0; i < k; ++i) {
            float q = x[t * k + i] * inv + XDNA_ZEN_GRID;
            if (q < 0.0f) {
                q = 0.0f;
            } else if (q > 255.0f) {
                q = 255.0f;
            }
            at[i] = (uint8_t) (q + 0.5f);
        }
        for (int64_t i = k; i < stride; ++i) {
            at[i] = (uint8_t) XDNA_ZEN_GRID;   // the pad is the bias itself
        }
    }
    return a;
}

int32_t * xdna_zen_act_sums(const uint8_t * acts, int64_t tokens, int64_t k,
                            int64_t a_stride, int32_t * out) {
    static std::vector<int32_t> owns;
    const int64_t nkb = (k + XDNA_ZEN_SUB_BLOCK - 1) / XDNA_ZEN_SUB_BLOCK;
    int32_t * sums = out;
    if (!out) {
        owns.assign((size_t) (tokens * nkb + XDNA_ZEN_CL), 0);
        sums = owns.data();
    }
    for (int64_t t = 0; t < tokens; ++t) {
        const uint8_t * at = acts + t * a_stride;
        for (int64_t b = 0; b < nkb; ++b) {
            const int64_t o = b * XDNA_ZEN_SUB_BLOCK;
            const int64_t n = std::min((int64_t) XDNA_ZEN_SUB_BLOCK, k - o);
            int32_t s = 0;
            for (int64_t i = 0; i < n; ++i) {
                s += (int32_t) at[o + i];
            }
            sums[t * nkb + b] = s;
        }
    }
    return sums;
}
// ---------------------------------------------------------------------------
// the container codecs
//
// the scalar reference first: the vector bodies below are diffed against it in
// the harness, so a bad permute or a bad blend is a test failure and not a
// silent weight error
// ---------------------------------------------------------------------------
static inline float xdna_zen_f16(uint16_t h) {
    // the block's scale word is the only fp16 a codec reads: a scalar
    // conversion beats an F16C lane the host CPU may not decode
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t man  = h & 0x3FFu;
    float v;
    if (exp == 0) {
        v = (float) man * (1.0f / 16384.0f) * (1.0f / 1024.0f);
    } else if (exp == 31) {
        v = INFINITY;
    } else {
        // the exponent can be negative: a shift would be undefined there, so
        // the scale comes from ldexp
        v = (float) (man + 1024u) * (1.0f / 1024.0f) * std::ldexp(1.0f, (int) exp - 15);
    }
    return sign ? -v : v;
}

static inline int xdna_zen_bits(const uint8_t * p, int bit, int n) {
    const int byte = bit >> 3;
    const int off  = bit & 7;
    const uint32_t v = (uint32_t) p[byte] | ((uint32_t) p[byte + 1] << 8)
                                    | ((uint32_t) p[byte + 2] << 16);
    return (int) ((v >> off) & ((1u << n) - 1u));
}

static void xdna_zen_unpack_ref(int codec, const uint8_t * block, int64_t k,
                                const int8_t * cb, int8_t * flat,
                                float * scales, float * offsets, int32_t * wsums) {
    const int64_t nkb = (k + XDNA_ZEN_SUB_BLOCK - 1) / XDNA_ZEN_SUB_BLOCK;
    for (int64_t b = 0; b < nkb; ++b) {
        const int64_t o = b * XDNA_ZEN_SUB_BLOCK;
        const int64_t n = std::min((int64_t) XDNA_ZEN_SUB_BLOCK, k - o);
        int32_t code[XDNA_ZEN_SUB_BLOCK];
        float scale = 0.0f;
        float offset = 0.0f;

        if (codec == XDNA_ZEN_F_DENSE) {
            scale = 1.0f;
            for (int i = 0; i < n; ++i) {
                code[i] = (int32_t) (int8_t) block[o + i];
            }
        } else if (codec == XDNA_ZEN_F_Q8_0) {
            const uint8_t * bl = block + b * 34;
            scale = xdna_zen_f16((uint16_t) (bl[0] | (bl[1] << 8)));
            for (int i = 0; i < n; ++i) {
                code[i] = (int32_t) (int8_t) bl[2 + i];
            }
        } else if (codec == XDNA_ZEN_F_Q4_0) {
            const uint8_t * bl = block + b * 18;
            scale = xdna_zen_f16((uint16_t) (bl[0] | (bl[1] << 8)));
            for (int i = 0; i < n; ++i) {
                const uint8_t q = bl[2 + i / 2];
                code[i] = (i & 1) ? (int) (q >> 4) - 8 : (int) (q & 0x0F) - 8;
            }
        } else if (codec == XDNA_ZEN_F_Q4_K) {
            // the sub block owns one affine pair: the codes stay the nibbles,
            // the affine pair becomes the slot's scale and offset
            const int64_t s = b / 8;
            const int j = (int) (b % 8);
            const uint8_t * bl = block + s * 144;
            const float d = xdna_zen_f16((uint16_t) (bl[0] | (bl[1] << 8)));
            const float dm = xdna_zen_f16((uint16_t) (bl[2] | (bl[3] << 8)));
            const int sc = xdna_zen_bits(bl + 4, j * 6, 6);
            const int m  = xdna_zen_bits(bl + 10, j * 6, 6);
            scale = d * (float) sc / 63.0f;
            offset = -(dm * (float) m / 63.0f);
            for (int i = 0; i < n; ++i) {
                const uint8_t q = bl[16 + j * 16 + i / 2];
                code[i] = (i & 1) ? (int) (q >> 4) : (int) (q & 0x0F);
            }
        } else if (codec == XDNA_ZEN_F_IQ1_S) {
            // the bit plane is already a 0/1 code: the two dictionary entries
            // the aux byte selects turn into one scale and one offset
            const int64_t s = b / 8;
            const int j = (int) (b % 8);
            const uint8_t * bl = block + s * 50;
            const int g = (int8_t) bl[j];
            const int aux = bl[40 + j];
            const int a = cb ? (int) cb[aux & 0x0F] : (aux & 0x0F);
            const int e = cb ? (int) cb[16 + (aux >> 4)] : (16 + (aux >> 4));
            scale = (float) g * (float) (e - a);
            offset = -(float) g * (float) a;
            for (int i = 0; i < n; ++i) {
                const uint8_t pb = bl[8 + j * 4 + i / 8];
                code[i] = (pb >> (i & 7)) & 1;
            }
        } else {
            return;
        }

        int32_t sum = 0;
        for (int i = 0; i < n; ++i) {
            flat[o + i] = (int8_t) code[i];
            sum += code[i];
        }
        scales[b] = scale;
        offsets[b] = offset;
        wsums[b] = sum;
    }
}


// ---------------------------------------------------------------------------
// core_1's primary stance: the 256 bit unpack
//
// only 256 bit lanes here on purpose: the unpack engine runs on a core whose
// SMT sibling may be live, and 512 bit ops would double pump both ALUs for
// every consumer at once. the nibble dictionary is one vpshufb and the bit
// plane one vpshufb plus one and, so the bit parsing never branches
// ---------------------------------------------------------------------------
#ifdef XDNA_ZEN_X86

// the codes' sum, which the u8 activation bias correction needs: one vpsadbw
// over the 0x80 folded bytes gives four 64 bit lane sums to fold together
static inline int32_t xdna_zen_sum_i8(__m256i v) {
    const __m256i u = _mm256_xor_si256(v, _mm256_set1_epi8((char) 0x80));
    const __m256i s = _mm256_sad_epu8(u, _mm256_setzero_si256());
    const __m128i t = _mm_add_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    const int64_t a = _mm_cvtsi128_si64(t);
    const int64_t b = _mm_extract_epi64(t, 1);
    return (int32_t) (a + b - XDNA_ZEN_SUB_BLOCK * 128);
}

// dpbusd leaves eight partial sums per half of a ZMM, while the activation
// bias of 127 belongs to the sub block as a whole: paying it in every lane
// multiplies it by eight, so the fold below hands it to lane zero only
static inline __m256i xdna_zen_bias_once(int32_t bias) {
    const __m256i lane0 = _mm256_setr_epi32(-1, 0, 0, 0, 0, 0, 0, 0);
    return _mm256_and_si256(_mm256_set1_epi32(-bias), lane0);
}

static inline __m256i xdna_zen_nibbles_signed(__m128i qs) {
    const __m256i qq = _mm256_inserti128_si256(_mm256_castsi128_si256(qs), qs, 1);
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i lut = _mm256_setr_epi8(
        -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7,
        -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(qq, m4));
    const __m256i hi = _mm256_shuffle_epi8(lut,
        _mm256_and_si256(_mm256_srli_epi16(qq, 4), m4));
    const __m256i t0 = _mm256_unpacklo_epi8(lo, hi);
    const __m256i t1 = _mm256_unpackhi_epi8(lo, hi);
    // one block of 16 bytes -> 32 signed nibbles, natural order
    return _mm256_permute2x128_si256(t0, t1, 0x20);
}

static inline __m256i xdna_zen_nibbles_unsigned(__m128i qs) {
    const __m256i qq = _mm256_inserti128_si256(_mm256_castsi128_si256(qs), qs, 1);
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i lut = _mm256_setr_epi8(
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m256i lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(qq, m4));
    const __m256i hi = _mm256_shuffle_epi8(lut,
        _mm256_and_si256(_mm256_srli_epi16(qq, 4), m4));
    const __m256i t0 = _mm256_unpacklo_epi8(lo, hi);
    const __m256i t1 = _mm256_unpackhi_epi8(lo, hi);
    return _mm256_permute2x128_si256(t0, t1, 0x20);
}

// the bit plane of one 32 value block: four bytes -> 32 lanes of 0 or 1. the
// plane stays a code, the dictionary entries the aux byte selects become the
// slot's scale and offset, so no blend is needed here at all
static inline __m256i xdna_zen_plane_bits(const uint8_t * plane) {
    // vpshufb stays inside each 128 bit half, so the four plane bytes are
    // duplicated: the low half answers elements 0..15, the high half 16..31
    const __m128i q4 = _mm_loadl_epi64((const __m128i *) plane);
    const __m256i p = _mm256_inserti128_si256(_mm256_castsi128_si256(q4), q4, 1);
    const __m256i idx = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i mask = _mm256_setr_epi8(
        1,2,4,8,16,32,64,(int8_t) 0x80, 1,2,4,8,16,32,64,(int8_t) 0x80,
        1,2,4,8,16,32,64,(int8_t) 0x80, 1,2,4,8,16,32,64,(int8_t) 0x80);
    const __m256i t = _mm256_cmpeq_epi8(
        _mm256_and_si256(_mm256_shuffle_epi8(p, idx), mask), mask);
    // 0xFF where the bit is set: one and keeps the code 0 or 1
    return _mm256_and_si256(t, _mm256_set1_epi8(1));
}

static void xdna_zen_unpack_avx2(int codec, const uint8_t * block, int64_t k,
                                 const int8_t * cb, int8_t * flat,
                                 float * scales, float * offsets, int32_t * wsums) {
    const int64_t nkb = (k + XDNA_ZEN_SUB_BLOCK - 1) / XDNA_ZEN_SUB_BLOCK;
    for (int64_t b = 0; b < nkb; ++b) {
        const int64_t o = b * XDNA_ZEN_SUB_BLOCK;
        __m256i v;
        scales[b] = 0.0f;
        offsets[b] = 0.0f;

        if (codec == XDNA_ZEN_F_DENSE) {
            scales[b] = 1.0f;
            v = _mm256_loadu_si256((const __m256i *) (block + o));
        } else if (codec == XDNA_ZEN_F_Q8_0) {
            const uint8_t * bl = block + b * 34;
            scales[b] = xdna_zen_f16((uint16_t) (bl[0] | (bl[1] << 8)));
            v = _mm256_loadu_si256((const __m256i *) (bl + 2));
        } else if (codec == XDNA_ZEN_F_Q4_0) {
            const uint8_t * bl = block + b * 18;
            scales[b] = xdna_zen_f16((uint16_t) (bl[0] | (bl[1] << 8)));
            v = xdna_zen_nibbles_signed(_mm_loadu_si128((__m128i const *) (bl + 2)));
        } else if (codec == XDNA_ZEN_F_Q4_K) {
            const int64_t s = b / 8;
            const int j = (int) (b % 8);
            const uint8_t * bl = block + s * 144;
            const float d = xdna_zen_f16((uint16_t) (bl[0] | (bl[1] << 8)));
            const float dm = xdna_zen_f16((uint16_t) (bl[2] | (bl[3] << 8)));
            const int sc = xdna_zen_bits(bl + 4, j * 6, 6);
            const int m  = xdna_zen_bits(bl + 10, j * 6, 6);
            scales[b] = d * (float) sc / 63.0f;
            offsets[b] = -(dm * (float) m / 63.0f);
            v = xdna_zen_nibbles_unsigned(_mm_loadu_si128((__m128i const *) (bl + 16 + j * 16)));
        } else if (codec == XDNA_ZEN_F_IQ1_S) {
            const int64_t s = b / 8;
            const int j = (int) (b % 8);
            const uint8_t * bl = block + s * 50;
            const int g = (int8_t) bl[j];
            const int aux = bl[40 + j];
            const int a = cb ? (int) cb[aux & 0x0F] : (aux & 0x0F);
            const int e = cb ? (int) cb[16 + (aux >> 4)] : (16 + (aux >> 4));
            v = xdna_zen_plane_bits(bl + 8 + j * 4);
            scales[b] = (float) g * (float) (e - a);
            offsets[b] = -(float) g * (float) a;
        } else {
            return;
        }

        _mm256_storeu_si256((__m256i *) (flat + o), v);
        wsums[b] = xdna_zen_sum_i8(v);
    }
}

#endif // XDNA_ZEN_X86

int xdna_zen_unpack_row(int codec, const uint8_t * row, int64_t k,
                        const int8_t * codebook, int8_t * flat,
                        float * scales, float * offsets, int32_t * wsums) {
    const size_t need = xdna_zen_block_bytes_of(codec, k);
    if (need == 0 || k <= 0 || k % XDNA_ZEN_SUB_BLOCK != 0) {
        return -1;
    }
#ifdef XDNA_ZEN_X86
    if (xdna_zen_caps.avx2) {
        xdna_zen_unpack_avx2(codec, row, k, codebook, flat, scales, offsets, wsums);
        return 0;
    }
#endif
    xdna_zen_unpack_ref(codec, row, k, codebook, flat, scales, offsets, wsums);
    return 0;
}

// ---------------------------------------------------------------------------
// the pool's stances
//
// the staged stance reads flat int8 rows and one scale per sub block, so its
// loop carries no codec at all. the inline stance decodes inside the register
// file and retires the product there, with nothing written between the two.
// both use the same decomposition, which is what makes a node's result
// independent of which stance ran
// ---------------------------------------------------------------------------
#ifdef XDNA_ZEN_X86

// two sub blocks of a family -> 64 signed codes in one ZMM, plus the affine
// pair and the weight sum of each. the nibble dictionary is one vpshufb, so
// the decode costs no branch and no memory
static inline __m512i xdna_zen_decode_512(int codec, const uint8_t * block, int64_t b,
                                          float * sc0, float * of0, int32_t * ws0,
                                          float * sc1, float * of1, int32_t * ws1) {
    if (codec == XDNA_ZEN_F_Q8_0) {
        const uint8_t * p0 = block + b * 34;
        const uint8_t * p1 = p0 + 34;
        const __m512i v = _mm512_inserti64x4(_mm512_castsi256_si512(
                _mm256_loadu_si256((const __m256i *) (p0 + 2))),
            _mm256_loadu_si256((const __m256i *) (p1 + 2)), 1);
        *sc0 = xdna_zen_f16((uint16_t) (p0[0] | (p0[1] << 8)));
        *sc1 = xdna_zen_f16((uint16_t) (p1[0] | (p1[1] << 8)));
        *of0 = *of1 = 0.0f;
        *ws0 = xdna_zen_sum_i8(_mm512_castsi512_si256(v));
        *ws1 = xdna_zen_sum_i8(_mm512_extracti32x8_epi32(v, 1));
        return v;
    }
    if (codec == XDNA_ZEN_F_Q4_0) {
        const uint8_t * p0 = block + b * 18;
        const uint8_t * p1 = p0 + 18;
        const __m256i lo = xdna_zen_nibbles_signed(_mm_loadu_si128((__m128i const *) (p0 + 2)));
        const __m256i hi = xdna_zen_nibbles_signed(_mm_loadu_si128((__m128i const *) (p1 + 2)));
        const __m512i v = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
        *sc0 = xdna_zen_f16((uint16_t) (p0[0] | (p0[1] << 8)));
        *sc1 = xdna_zen_f16((uint16_t) (p1[0] | (p1[1] << 8)));
        *of0 = *of1 = 0.0f;
        *ws0 = xdna_zen_sum_i8(lo);
        *ws1 = xdna_zen_sum_i8(hi);
        return v;
    }
    return _mm512_setzero_si512();
}

#endif

// the staged stance's dot: 64 values at a time through one vpdpbusd. the
// activation operand is biased by 127 to stay unsigned, so each sub block's
// weight sum removes that bias before anything scales
static inline int32_t xdna_zen_dot_u8s8(const uint8_t * a, const int8_t * w, int64_t k) {
    int64_t i = 0;
    int32_t sum = 0;
#ifdef XDNA_ZEN_X86
    if (xdna_zen_caps.vnni512) {
        __m512i acc = _mm512_setzero_si512();
        for (; i + 64 <= k; i += 64) {
            acc = _mm512_dpbusd_epi32(acc,
                _mm512_loadu_si512((const void *) (a + i)),
                _mm512_loadu_si512((const void *) (w + i)));
        }
        sum += _mm512_reduce_add_epi32(acc);
    }
#endif
    for (; i < k; ++i) {
        sum += (int32_t) a[i] * (int32_t) (int8_t) w[i];
    }
    return sum;
}

// one row of a family, decoded inside the register file and multiplied against
// one token of the batch's u8 grid: the pool's inline stance
float xdna_zen_dot_row(int codec, const uint8_t * row, int64_t k,
                       const uint8_t * acts, float ascale,
                       const int32_t * asum, int64_t nkb) {
    const int64_t bsz = (int64_t) (xdna_zen_block_bytes_of(codec, k) / nkb);
    float s = 0.0f;
    int64_t kb = 0;
#ifdef XDNA_ZEN_X86
    if (xdna_zen_caps.vnni512
        && (codec == XDNA_ZEN_F_Q8_0 || codec == XDNA_ZEN_F_Q4_0)) {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        const __m256 as = _mm256_set1_ps(ascale);
        for (kb = 0; kb + 2 <= nkb; kb += 2) {
            float sc0, sc1, of0, of1;
            int32_t ws0, ws1;
            const __m512i w = xdna_zen_decode_512(codec, row, kb,
                                                  &sc0, &of0, &ws0, &sc1, &of1, &ws1);
            const __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                _mm512_loadu_si512((const void *) (acts + kb * XDNA_ZEN_SUB_BLOCK)), w);
            // the sub block's own weight sum carries the 127 bias out
            const __m256 f0 = _mm256_cvtepi32_ps(_mm256_add_epi32(
                _mm512_castsi512_si256(prod), xdna_zen_bias_once(127 * ws0)));
            const __m256 f1 = _mm256_cvtepi32_ps(_mm256_add_epi32(
                _mm512_extracti32x8_epi32(prod, 1), xdna_zen_bias_once(127 * ws1)));
            acc0 = _mm256_fmadd_ps(f0, _mm256_mul_ps(_mm256_set1_ps(sc0), as), acc0);
            acc1 = _mm256_fmadd_ps(f1, _mm256_mul_ps(_mm256_set1_ps(sc1), as), acc1);
        }
        float t0[8], t1[8];
        _mm256_storeu_ps(t0, acc0);
        _mm256_storeu_ps(t1, acc1);
        for (int e = 0; e < 8; ++e) {
            s += t0[e] + t1[e];
        }
    }
#endif
    for (; kb < nkb; ++kb) {
        const uint8_t * bl = row + kb * bsz;
        const int64_t b0 = kb * XDNA_ZEN_SUB_BLOCK;
        const int64_t n = std::min((int64_t) XDNA_ZEN_SUB_BLOCK, k - b0);
        float scale = 0.0f, offset = 0.0f;
        int32_t d = 0, sw = 0;
        if (codec == XDNA_ZEN_F_DENSE) {
            scale = 1.0f;
            for (int64_t i = 0; i < n; ++i) {
                const int32_t q = (int32_t) (int8_t) bl[i];
                d += (int32_t) acts[b0 + i] * q;
                sw += q;
            }
        } else if (codec == XDNA_ZEN_F_Q8_0) {
            scale = xdna_zen_f16((uint16_t) (bl[0] | (bl[1] << 8)));
            for (int64_t i = 0; i < n; ++i) {
                const int32_t q = (int32_t) (int8_t) bl[2 + i];
                d += (int32_t) acts[b0 + i] * q;
                sw += q;
            }
        } else if (codec == XDNA_ZEN_F_Q4_0) {
            scale = xdna_zen_f16((uint16_t) (bl[0] | (bl[1] << 8)));
            for (int64_t i = 0; i < n; ++i) {
                const uint8_t q = bl[2 + i / 2];
                const int nib = (i & 1) ? (int) (q >> 4) - 8 : (int) (q & 0x0F) - 8;
                d += (int32_t) acts[b0 + i] * nib;
                sw += nib;
            }
        } else {
            return 0.0f;
        }
        s += (float) (d - 127 * sw) * ascale * scale;
        if (offset != 0.0f) {
            s += offset * (float) (asum[kb] - (int32_t) (127 * n)) * ascale;
        }
    }
    return s;
}

// ---------------------------------------------------------------------------
// the split's order: the universal speed equation
//
// every band is scored by one equation that never asks what kind of structure
// it belongs to:
//
//     score = P / D
//
// P is the band's execution certainty in [0,1] - an always-on band is certain,
// a conditional one carries the runtime's own numbers - and D is its distance
// in tiles from the compute cursor. the math does the balancing: a likely band
// one tile away outscores a certain band four tiles down, which is what keeps
// the window's lines imminent rather than scattered
// ---------------------------------------------------------------------------
int xdna_zen_band_order(const xdna_zen_node & node, int64_t nbands, int32_t * order) {
    if (nbands <= 0 || order == nullptr) {
        return -1;
    }

    std::vector<double> score((size_t) nbands);
    std::vector<int64_t> dist((size_t) nbands);
    for (int64_t i = 0; i < nbands; ++i) {
        order[(size_t) i] = (int32_t) i;
        dist[(size_t) i] = i + 1;   // behind the cursor in the split's own order
        score[(size_t) i] = 1.0;    // an always-on structure is certain
    }

    if (node.band_prob) {
        for (int64_t i = 0; i < nbands; ++i) {
            const double p = (double) node.band_prob[i];
            score[(size_t) i] = p < 0.0 ? 0.0 : (p > 1.0 ? 1.0 : p);
        }
    }

    // the look-ahead is the runtime's distance and its own spread: the first
    // prediction naming a band is the tile it is expected at, and a band the
    // window names often is a band the window is likely to need
    if (node.moe_look && node.moe_look_n > 0) {
        std::vector<int32_t> hits((size_t) nbands, 0);
        for (int32_t j = 0; j < node.moe_look_n; ++j) {
            const int32_t e = node.moe_look[j];
            if (e < 0 || e >= nbands) {
                continue;   // the router named a band this node does not own
            }
            ++hits[(size_t) e];
            const int64_t d = (int64_t) j + 1;
            if (d < dist[(size_t) e]) {
                dist[(size_t) e] = d;
            }
        }
        if (!node.band_prob) {
            for (int64_t i = 0; i < nbands; ++i) {
                score[(size_t) i] = (double) hits[(size_t) i] / (double) node.moe_look_n;
            }
        }
    }

    for (int64_t i = 0; i < nbands; ++i) {
        score[(size_t) i] /= (double) dist[(size_t) i];
    }

    // a band nobody predicted still has to run, so it keeps its own order and
    // simply sorts last: the equation never drops work
    std::stable_sort(order, order + nbands,
                     [&](int32_t a, int32_t b) { return score[a] > score[b]; });
    return 0;
}

// ---------------------------------------------------------------------------
// the triage thread
//
// it reads the node's headers only, splits it into coordinate tiles, and pushes
// them. it never waits: a full task ring sends the rest to the overflow ring,
// and the tag marks the tiles the compute pool cannot be given the time for
// ---------------------------------------------------------------------------
int XdnaZenTriage::set_shape(int rows, int tokens) {
    if (rows <= 0 || tokens <= 0) {
        return -1;
    }
    // the bands are aligned up to the destination's cache geometry so one
    // tile's rect never straddles a line with a neighbour's
    const int64_t pack = (int64_t) (XDNA_ZEN_PACK / sizeof(float));
    rows_band_   = (int) xdna_zen_align_up(rows, pack);
    tokens_band_ = (int) xdna_zen_align_up(tokens, XDNA_ZEN_CL / (int64_t) sizeof(float));
    return 0;
}

void XdnaZenTriage::set_saturation(int depth) {
    saturation_ = depth > 0 ? depth : 1;
}

int XdnaZenTriage::ingest(const xdna_zen_node & node, uint64_t seq) {
    const int codec = xdna_zen_codec_of(node.fmt);
    if (codec < 0 || node.k <= 0 || node.n_out <= 0 || node.tokens <= 0) {
        return -1;
    }
    if (rows_band_ == 0) {
        set_shape((int) std::min((int64_t) XDNA_ZEN_K_BLOCK, node.n_out),
                  (int) std::min((int64_t) 8, node.tokens));
    }

    const bool npu_free = xdna_zen_npu_available() && npu_ && npu_->ready();
    const int64_t tok_band  = tokens_band_;
    // a MoE node splits expert by expert: one band is one expert's rows of the
    // destination. the order the bands are staged in comes from the speed
    // equation, whose distance term reads the router's look-ahead, so core_1
    // fills the window with the imminent experts before their tiles are pulled
    const bool moe = node.expert_rows > 0;
    const int64_t band_rows = moe ? node.expert_rows : (int64_t) rows_band_;
    const int64_t nbands_r  = (node.n_out + band_rows - 1) / band_rows;
    const int64_t nbands_t  = (node.tokens + tok_band - 1) / tok_band;
    int pushed = 0;

    if (stage_) {
        stage_->set_consumers((int) nbands_t);
    }

    std::vector<int32_t> order((size_t) nbands_r, 0);
    if (xdna_zen_band_order(node, nbands_r, order.data()) < 0) {
        for (int64_t i = 0; i < nbands_r; ++i) {
            order[(size_t) i] = (int32_t) i;
        }
    }

    const int track = xdna_zen_track_of(node.fmt);
    for (int64_t oi = 0; oi < nbands_r; ++oi) {
        const int64_t rb = order[(size_t) oi];
        const int64_t row0 = rb * band_rows;
        const int64_t nrows = std::min(band_rows, node.n_out - row0);
        const int64_t band = (track == XDNA_ZEN_TRACK_UNPACK || moe) ? rb : -1;

        if (npu_free && !moe && node.feed_bo && node.out_bo && xdna_zen_npu_ok(node.fmt)) {
            // track A: the rect goes to the NPU as one command, and the kernel
            // writes the destination tensor's own bytes. a MoE node does not
            // take this track: the kernel has no router view to skip by
            int64_t tb = 0;
            for (; tb < nbands_t; ++tb) {
                XdnaZenCmd cmd;
                cmd.seq    = seq;
                cmd.fmt    = node.fmt;
                cmd.flags  = 0;
                cmd.row0   = row0;
                cmd.nrows  = nrows;
                cmd.tok0   = tb * tok_band;
                cmd.ntoks  = std::min(tok_band, node.tokens - cmd.tok0);
                cmd.k      = node.k;
                cmd.feed   = node.feed_bo;
                cmd.out    = node.out_bo;
                if (!npu_->push_cmd(cmd)) {
                    break;   // the queue is full: the rest falls to the pool
                }
                ++tagged_;
            }
            if (tb >= nbands_t) {
                continue;
            }
        }

        for (int64_t tb = 0; tb < nbands_t; ++tb) {
            XdnaZenTile tile;
            tile.row0   = row0;
            tile.nrows  = nrows;
            tile.tok0   = tb * tok_band;
            tile.ntoks  = std::min(tok_band, node.tokens - tile.tok0);
            tile.k      = node.k;
            tile.fmt    = node.fmt;
            tile.band   = (int32_t) band;
            tile.seq    = seq;
            // past the hardware's saturation depth the tiles the pool cannot
            // be given the time for are tagged: core_1's shift is the answer
            tile.flags = tasks_->depth() >= saturation_ ? XDNA_ZEN_TAG_EMERGENCY : 0;

            if (!tasks_->push(tile)) {
                if (!over_ || !over_->push(tile)) {
                    return pushed > 0 ? pushed : -1;   // both rings full
                }
                ++diverted_;
            }
            ++pushed;
            if (tile.flags) {
                ++tagged_;
            }
        }

        if (band >= 0) {
            XdnaZenBand b;
            b.blocks = node.wbytes + row0 * node.w_pitch;
            b.fmt    = node.fmt;
            b.band   = (int32_t) band;
            b.row0   = row0;
            b.k      = node.k;
            b.nrows  = nrows;
            b.seq    = seq;
            if (!bands_->push(b)) {
                return pushed > 0 ? pushed : -1;   // core_1's queue is full
            }
        }
    }

    // the ring's depth is the pressure the triage thread saw while it was
    // splitting this node
    set_saturation((int) (tasks_->depth() + bands_->depth()));
    return pushed;
}

// ---------------------------------------------------------------------------
// the rect's product
//
// one body serves the three stances: the staged one reads core_1's rows, the
// direct one unpacks the container bytes into the lane's own scratch, and the
// inline one decodes inside the register file. the decomposition is identical,
// so a node's result does not depend on which stance answered a tile
// ---------------------------------------------------------------------------
static void xdna_zen_compute_rect(const xdna_zen_node & node, XdnaZenStaging & stage,
                                  const XdnaZenTile & t, uint8_t * scratch) {
    const int codec = xdna_zen_codec_of(t.fmt);
    for (int64_t i = 0; i < t.nrows; ++i) {
        int8_t * w = nullptr;
        float * ws = nullptr;
        float * wo = nullptr;
        int32_t * wsm = nullptr;
        const uint8_t * row = nullptr;
        if (t.flags & XDNA_ZEN_TAG_DIRECT) {
            // the band was not staged in time: the row is unpacked into the
            // lane's scratch, which is laid out exactly as a staging row is
            row = node.wbytes + (t.row0 + i) * node.w_pitch;
            w   = (int8_t *) scratch;
            ws  = xdna_zen_row_scale_of(w, t.k);
            wo  = xdna_zen_row_offset_of(ws, node.nkb);
            wsm = xdna_zen_row_wsum_of(wo, node.nkb);
            // the container lines never entered the staging working set: pull
            // them in ahead of the unpack and keep them out of the caches
            xdna_zen_prefetch_nta(row, (int64_t) node.w_pitch);
            xdna_zen_unpack_row(codec, row, t.k, nullptr,
                                (int8_t *) scratch, ws, wo, wsm);
        } else if (t.band >= 0) {
            w   = stage.row_flat(t.band, i);
            ws  = stage.row_scale(t.band, i);
            wo  = stage.row_offset(t.band, i);
            wsm = stage.row_wsum(t.band, i);
        } else {
            row = node.wbytes + (t.row0 + i) * node.w_pitch;
            // the inline stance reads bytes that never entered the staging
            // working set: pull this row's lines in ahead of the register
            // decode, and the following block's behind them, so the sub band
            // stream keeps the pipeline fed without touching L3
            xdna_zen_prefetch_nta(row, (int64_t) node.w_pitch);
            if (i + 1 < t.nrows) {
                xdna_zen_prefetch_nta(row + node.w_pitch, (int64_t) node.w_pitch);
            }
        }

        for (int64_t j = 0; j < t.ntoks; ++j) {
            const int64_t tok = t.tok0 + j;
            // a MoE rect covers one expert's rows: the router sent the other
            // tokens elsewhere
            if (t.band >= 0 && node.moe_pick && node.moe_pick[tok] != t.band) {
                continue;
            }
            const uint8_t * at = node.acts + tok * node.a_stride;
            const int32_t * atr = node.asum + tok * node.nkb;
            float s = 0.0f;
            int64_t kb = 0;

            if (t.band < 0 && !(t.flags & XDNA_ZEN_TAG_DIRECT)) {
                s += xdna_zen_dot_row(codec, row, t.k, at, node.ascale[tok], atr, node.nkb);
                node.y[tok * node.y_pitch + t.row0 + i] += s;
                continue;
            }

#ifdef XDNA_ZEN_X86
            if (xdna_zen_caps.vnni512) {
                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                const __m256 as = _mm256_set1_ps(node.ascale[tok]);
                for (kb = 0; kb + 2 <= node.nkb; kb += 2) {
                    const __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                        _mm512_loadu_si512((const void *) (at + kb * XDNA_ZEN_SUB_BLOCK)),
                        _mm512_loadu_si512((const void *) (w + kb * XDNA_ZEN_SUB_BLOCK)));
                    // the sub block's own weight sum carries the 127 bias out
                    const __m256 f0 = _mm256_cvtepi32_ps(_mm256_add_epi32(
                        _mm512_castsi512_si256(prod), xdna_zen_bias_once(127 * wsm[kb])));
                    const __m256 f1 = _mm256_cvtepi32_ps(_mm256_add_epi32(
                        _mm512_extracti32x8_epi32(prod, 1), xdna_zen_bias_once(127 * wsm[kb + 1])));
                    acc0 = _mm256_fmadd_ps(f0, _mm256_mul_ps(_mm256_set1_ps(ws[kb]), as), acc0);
                    acc1 = _mm256_fmadd_ps(f1, _mm256_mul_ps(_mm256_set1_ps(ws[kb + 1]), as), acc1);
                }
                float t0[8], t1[8];
                _mm256_storeu_ps(t0, acc0);
                _mm256_storeu_ps(t1, acc1);
                for (int e = 0; e < 8; ++e) {
                    s += t0[e] + t1[e];
                }
            }
#endif
            for (; kb < node.nkb; ++kb) {
                const int64_t b0 = kb * XDNA_ZEN_SUB_BLOCK;
                const int64_t n = std::min((int64_t) XDNA_ZEN_SUB_BLOCK, t.k - b0);
                const int32_t d = xdna_zen_dot_u8s8(at + b0, w + b0, n);
                s += (float) (d - 127 * wsm[kb]) * node.ascale[tok] * ws[kb];
                if (wo[kb] != 0.0f) {
                    s += wo[kb] * (float) (atr[kb] - (int32_t) (127 * n)) * node.ascale[tok];
                }
            }
            node.y[tok * node.y_pitch + t.row0 + i] += s;
        }
    }
}

// a lane's scratch row: grown on demand and trimmed to a line boundary, so a
// direct fetch reads whole lines like a staging slot does
static inline uint8_t * xdna_zen_scratch(std::vector<uint8_t> & back, int64_t k, int64_t nkb) {
    const int64_t need = xdna_zen_row_bytes(k, nkb);
    if ((int64_t) back.size() < need + (int64_t) XDNA_ZEN_CL) {
        back.assign((size_t) (need + (int64_t) XDNA_ZEN_CL), 0);
    }
    return (uint8_t *) xdna_zen_aligned(back.data());
}

// ---------------------------------------------------------------------------
// the dual identity core
//
// primary stance: AVX2 unpack over its own band queue, streaming rows to the
// staging ring, and the router's look-ahead ahead of that queue - the predicted
// experts are staged into the window before the tiles that need them are pulled.
// shift stance: compute over the task ring, taken only when its band queue is
// empty. the shift is a placement decision, never a different math
// ---------------------------------------------------------------------------
void XdnaZenCore1::attach_band_ring(XdnaZenBandRing * ring) { bands_ = ring; }
void XdnaZenCore1::attach_task_ring(XdnaZenTaskRing * ring) { tasks_ = ring; }
void XdnaZenCore1::attach_staging(XdnaZenStaging * ring)    { stage_ = ring; }
void XdnaZenCore1::attach_progress(XdnaZenProgress * p)     { prog_ = p; }

void XdnaZenCore1::set_lookahead(const int32_t * ids, int n, uint64_t seq) {
    look_ = ids;
    look_n_ = ids && n > 0 ? n : 0;
    look_at_ = 0;
    look_seq_ = seq;
}

int XdnaZenCore1::step(const xdna_zen_node & node) {
    // the window chases its throttle target at the loop's boundary, where no
    // band is live across the mask change
    stage_->retarget_window();

    // the pre-stage stance: the router's look-ahead
    if (look_at_ < look_n_ && node.expert_rows > 0) {
        const int64_t band = (int64_t) look_[look_at_];
        const int64_t row0 = band * (int64_t) node.expert_rows;
        if (row0 >= node.n_out) {
            ++look_at_;   // the router named an expert this node does not own
        } else if (stage_->band_ready(band, look_seq_)) {
            ++look_at_;   // the window holds it already
        } else if (stage_->band_open(band)) {
            const int64_t nrows = std::min((int64_t) node.expert_rows, node.n_out - row0);
            const int codec = xdna_zen_codec_of(node.fmt);
            const uint8_t * blocks = node.wbytes + row0 * node.w_pitch;
            for (int64_t i = 0; i < nrows; ++i) {
                xdna_zen_unpack_row(codec, blocks + i * node.w_pitch, node.k, nullptr,
                                    stage_->row_flat(band, i),
                                    stage_->row_scale(band, i),
                                    stage_->row_offset(band, i),
                                    stage_->row_wsum(band, i));
            }
            stage_->band_close(band, look_seq_);
            pre_staged_.fetch_add(1, std::memory_order_relaxed);
            unpacked_.fetch_add(1, std::memory_order_relaxed);
            ++look_at_;
            return 1;
        }
    }

    // the unpack stance: core_1's own band queue
    XdnaZenBand b;
    int64_t idx = -1;
    if (bands_->peek(idx, b)) {
        // the occupant of the band's slot may still be pinned by a reader: a
        // bounded relax is the whole wait, and past it the core declines
        for (int spins = 0; spins < XDNA_ZEN_SPIN && stage_->readers(b.band) > 0; ++spins) {
            xdna_zen_relax();
        }
        const bool staged = stage_->band_ready(b.band, b.seq);
        if (staged || stage_->band_open(b.band)) {
            if (bands_->claim(idx, b)) {
                if (staged) {
                    return 1;   // the pre-stage filled this band already
                }
                const int codec = xdna_zen_codec_of(b.fmt);
                for (int64_t i = 0; i < b.nrows; ++i) {
                    const uint8_t * row = b.blocks + i * node.w_pitch;
                    xdna_zen_unpack_row(codec, row, b.k, nullptr,
                                        stage_->row_flat(b.band, i),
                                        stage_->row_scale(b.band, i),
                                        stage_->row_offset(b.band, i),
                                        stage_->row_wsum(b.band, i));
                }
                stage_->band_close(b.band, b.seq);
                unpacked_.fetch_add(1, std::memory_order_relaxed);
                return 1;
            }
        }
    }

    // the shift: the core may not leave its unpack stance just because it has
    // nothing to do. it shifts only when its own queue and the staging ring are
    // both cold, and only for a tile the pool could not be given the time for
    XdnaZenTile t;
    if (bands_->depth() == 0 && stage_->live_bands() == 0 && tasks_->peek(idx, t)
        && (t.flags & XDNA_ZEN_TAG_EMERGENCY)) {
        if (tasks_->claim(idx, t)) {
            const bool staged = t.band < 0 || stage_->band_read(t.band, t.seq);
            XdnaZenTile s = t;
            uint8_t * scratch = nullptr;
            if (!staged) {
                s.flags |= XDNA_ZEN_TAG_DIRECT;
                scratch = xdna_zen_scratch(scratch_, t.k, node.nkb);
                direct_.fetch_add(1, std::memory_order_relaxed);
            }
            xdna_zen_compute_rect(node, *stage_, s, scratch);
            if (staged) {
                stage_->band_release(t.band);
            }
            if (t.band >= 0) {
                stage_->band_done(t.band);   // the shift consumed the band too
            }
            prog_->release(t.row0, t.row0 + t.nrows, t.tok0, t.tok0 + t.ntoks, t.seq);
            shifted_.fetch_add(1, std::memory_order_relaxed);
            return 2;
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// the matrix compute pool
//
// pulls coordinate tiles and writes the products straight into the destination
// tensor. no result buffer exists here
// ---------------------------------------------------------------------------
void XdnaZenPool::attach_task_ring(XdnaZenTaskRing * ring) { tasks_ = ring; }
void XdnaZenPool::attach_staging(XdnaZenStaging * ring)    { stage_ = ring; }
void XdnaZenPool::attach_progress(XdnaZenProgress * p)     { prog_ = p; }

int XdnaZenPool::step(const xdna_zen_node & node, int lane) {
    XdnaZenTile t;
    if (!tasks_->pull(t)) {
        return 0;
    }
    // the band's staging is a hint, never an unbounded wait: the lane relaxes
    // on the slot's stamp for a bounded window - the producer is usually a row
    // from closing it - and past that it flips to the direct fetch stance, so
    // no lane ever parks on a producer
    bool staged = t.band < 0;
    if (t.band >= 0) {
        for (int spins = 0; spins < XDNA_ZEN_SPIN && !stage_->band_ready(t.band, t.seq); ++spins) {
            xdna_zen_relax();
        }
        staged = stage_->band_read(t.band, t.seq);
    }
    XdnaZenTile s = t;
    uint8_t * scratch = nullptr;
    if (!staged) {
        s.flags |= XDNA_ZEN_TAG_DIRECT;
        scratch = xdna_zen_scratch(scratch_[lane], t.k, node.nkb);
        direct_.fetch_add(1, std::memory_order_relaxed);
    }
    xdna_zen_compute_rect(node, *stage_, s, scratch);
    if (staged) {
        stage_->band_release(t.band);
    }
    if (t.band >= 0) {
        stage_->band_done(t.band);
    }
    prog_->release(t.row0, t.row0 + t.nrows, t.tok0, t.tok0 + t.ntoks, t.seq);
    drained_.fetch_add(1, std::memory_order_relaxed);
    return staged ? 1 : 2;
}

// ---------------------------------------------------------------------------
// the NPU route
//
// one persistent context borrowed from the driver, one multi-format kernel and
// a lock-free command ring. the triage thread owns the ring and submits: the
// bridge formats each rect's packet with the driver's own writer, so a
// submission from here is the same head, container, grid, scales and sums the
// core reads as one from the chunk ring
// ---------------------------------------------------------------------------
void XdnaZenNpu::set_facade(const XdnaZenFacadeHooks * hooks) { hooks_ = hooks; }
void XdnaZenNpu::attach_progress(XdnaZenProgress * p)          { prog_ = p; }

int XdnaZenNpu::open(const char * artifact, const char * kernel) {
    ctx_ = hooks_->open(artifact);
    if (!ctx_) {
        return -1;   // no context in the process: the engine runs CPU-only
    }
    run_ = hooks_->plan(ctx_, kernel);
    if (!run_) {
        return -1;
    }
    cmds_.reserve(XDNA_ZEN_CMD_RING);
    hooks_->arm(run_, XDNA_ZEN_CMD_RING);
    ready_ = true;
    return 0;
}

bool XdnaZenNpu::push_cmd(const XdnaZenCmd & cmd) { return cmds_.push(cmd); }
bool XdnaZenNpu::pull_cmd(XdnaZenCmd & cmd)       { return cmds_.pull(cmd); }
int64_t XdnaZenNpu::depth() const                 { return cmds_.depth(); }

int XdnaZenNpu::rearm(int iterations) {
    hooks_->arm(run_, iterations);
    return 0;
}

int XdnaZenNpu::submit(const xdna_zen_node & node) {
    if (!ready_) {
        return 0;
    }
    int n = 0;
    XdnaZenCmd c;
    while (cmds_.pull(c)) {
        // the rect travels as the artifact's packet, not as raw container rows:
        // the core reads the format tag from the head and the batch's u8 grid
        // behind the container, so the bridge stages through the shared writer
        const size_t need = xdna_ing_packet_bytes(node.slot_m, (int) node.n_out, (int) node.k,
                                                 node.weight_type);
        if (pack_.size() < need) {
            pack_.resize(need);
        }
        if (xdna_ing_stage(c.feed, c.out, pack_.data(), (int) node.n_out, (int) node.k,
                           node.weight_type, node.wbytes + c.row0 * node.w_pitch,
                           (size_t) node.w_pitch, node.x, node.k, (uint32_t) c.seq,
                           (int) c.row0, (int) c.nrows, (int) c.ntoks) != 0) {
            return -1;
        }
        if (hooks_->submit(run_, c.feed, c.out) != 0) {
            return -1;
        }
        const size_t size = (size_t) c.ntoks * c.nrows * sizeof(float);
        float * dst = node.y + c.tok0 * node.y_pitch + c.row0;
        if (hooks_->read(run_, c.out, dst, size) != 0) {
            return -1;
        }
        // the driver's completion rule has retired the result, so the CPU
        // side may read it now
        if (prog_) {
            prog_->release(c.row0, c.row0 + c.nrows, c.tok0, c.tok0 + c.ntoks, c.seq);
        }
        ++submits_;
        ++n;
    }
    return n;
}

int XdnaZenNpu::idle(const xdna_zen_node & node) {
    (void) node;
    if (!ready_ || !hooks_->arm) {
        return 0;
    }
    hooks_->arm(run_, 1);
    ++idles_;
    return 1;
}

// ---------------------------------------------------------------------------
// the engine
//
// the lane plan is the whole scheduling decision: which logical lane is the
// triage, which is core_1, and which are the pool. a math lane keeps its SMT
// sibling free so it owns both of the core's vector ALUs
// ---------------------------------------------------------------------------
int XdnaZenEngine::configure(int profile, const char * artifact, const char * kernel) {
    profile_ = profile;
    xdna_zen_probe_hw(&hw_);

    // the bridge drives the backend's own execution core, on the context the
    // driver already opened: a ready bridge means the triage may take the NPU
    // track, an unavailable one means every profile runs as if the NPU were busy
    npu_.set_facade(&xdna_zen_facade_hooks);
    npu_.open(artifact, kernel);
    xdna_zen_set_npu_available(npu_.ready());

    tasks_.reserve(XDNA_ZEN_TASK_RING);
    overflow_.reserve(XDNA_ZEN_TASK_RING);
    bands_.reserve(XDNA_ZEN_BAND_RING);
    progress_.reserve(XDNA_ZEN_PACK, XDNA_ZEN_PACK);

    triage_.attach_task_ring(&tasks_);
    triage_.attach_overflow_ring(&overflow_);
    triage_.attach_band_ring(&bands_);
    triage_.attach_npu(&npu_);
    triage_.attach_staging(&staging_);
    core1_.attach_band_ring(&bands_);
    core1_.attach_task_ring(&tasks_);
    core1_.attach_staging(&staging_);
    core1_.attach_progress(&progress_);
    pool_.attach_task_ring(&tasks_);
    pool_.attach_staging(&staging_);
    pool_.attach_progress(&progress_);
    npu_.attach_progress(&progress_);

    // the lane budget is the plan when the host gave one: 1 = triage only, 2 =
    // triage + one pool lane, 3 = triage + core_1 + one pool lane, N >= 4 =
    // triage + core_1 + (N-2) pool lanes. without a budget the caller's profile
    // labels the legacy shapes
    int n_pool = 0;
    bool have_core1 = false;
    const int cores = hw_.physical < XDNA_ZEN_MAX_CORES ? hw_.physical : XDNA_ZEN_MAX_CORES;
    if (lanes_ > 0) {
        profile = lanes_ == 1 ? XDNA_ZEN_PROFILE_SOLE
                : (lanes_ == 2 ? XDNA_ZEN_PROFILE_HYBRID
                : (lanes_ == 3 ? XDNA_ZEN_PROFILE_TRIAD : XDNA_ZEN_PROFILE_FLEET));
        have_core1 = lanes_ >= 3;
        n_pool = lanes_ >= 2 ? lanes_ - 1 - (have_core1 ? 1 : 0) : 0;
    } else {
        switch (profile) {
            case XDNA_ZEN_PROFILE_FLEET:
                n_pool = cores > 2 ? cores - 2 : 1;
                have_core1 = true;
                break;
            case XDNA_ZEN_PROFILE_TRIAD:
                n_pool = 1;
                have_core1 = true;
                break;
            case XDNA_ZEN_PROFILE_HYBRID:
                n_pool = cores > 1 ? cores - 1 : 1;
                have_core1 = true;
                break;
            default:
                n_pool = 0;
                have_core1 = false;
                break;
        }
    }
    profile_ = profile;
    const int cap = XDNA_ZEN_MAX_THREADS - 1 - (have_core1 ? 1 : 0);
    if (n_pool > cap) {
        n_pool = cap;
    }

    n_workers_ = 0;
    lane_role_[n_workers_++] = XDNA_ZEN_ROLE_TRIAGE;
    if (have_core1) {
        lane_role_[n_workers_++] = XDNA_ZEN_ROLE_CORE1;
    }
    for (int i = 0; i < n_pool; ++i) {
        lane_role_[n_workers_++] = XDNA_ZEN_ROLE_POOL;
    }

    for (int i = 0; i < n_workers_; ++i) {
        turn_[i].v.store(0);
    }

    if (staging_.configure(XDNA_ZEN_SUB_BLOCK * 8, XDNA_ZEN_K_BLOCK) < 0) {
        return -1;
    }

    workers_.reserve((size_t) n_workers_);
    for (int i = 0; i < n_workers_; ++i) {
        workers_.emplace_back([this, i] {
            xdna_zen_affinity(hw_.core_mask[i < hw_.physical ? i : 0]);
            for (;;) {
                if (stop_.load(std::memory_order_relaxed)) {
                    break;
                }
                do_step(lane_role_[i], i);
            }
        });
    }
    return n_workers_;
}

// the lane budget entry point: the host says how many CPU lanes the engine may
// take. 0 asks for nothing: the engine stays offline, no lane runs and the NPU
// bridge never opens
int XdnaZenEngine::configure_lanes(int lanes, const char * artifact, const char * kernel) {
    lanes_ = lanes > 0 ? lanes : 0;
    if (lanes_ == 0) {
        return -1;
    }
    return configure(XDNA_ZEN_PROFILE_FLEET, artifact, kernel);
}

void XdnaZenEngine::shutdown() {
    stop_.store(true);
    for (auto & t : workers_) {
        if (t.joinable()) {
            t.join();
        }
    }
    workers_.clear();
    n_workers_ = 0;
}

int XdnaZenEngine::ingest(const xdna_zen_node & node, uint64_t * seq) {
    // the engine owns the node in flight, so it owns the node's quantization:
    // one pass serves every consumer that reads the node's activations
    const int64_t k_aligned = xdna_zen_align_up(node.k, (int64_t) XDNA_ZEN_K_BLOCK);
    const int64_t nkb = node.k / XDNA_ZEN_SUB_BLOCK;
    acts_buf_.assign((size_t) (node.tokens * k_aligned + XDNA_ZEN_CL), 0);
    ascale_buf_.assign((size_t) node.tokens, 0.0f);
    asum_buf_.assign((size_t) (node.tokens * nkb + XDNA_ZEN_CL), 0);

    node_ = node;
    node_.nkb = nkb;
    node_.a_stride = k_aligned;
    last_track_ = xdna_zen_track_of(node_.fmt);

    float * ascale = ascale_buf_.data();
    int32_t * asum = asum_buf_.data();
    uint8_t * grid = xdna_zen_quantize_acts(node.x, node.tokens, node.k,
                                            ascale, (int8_t *) xdna_zen_aligned(acts_buf_.data()));
    if (!grid) {
        return -1;
    }
    node_.ascale = ascale;
    node_.asum   = asum;
    node_.acts   = grid;
    xdna_zen_act_sums(node_.acts, node.tokens, node.k, k_aligned, asum);

    // the staging window must already cover the node's k before the first band
    // is opened; rings are empty at an ingest boundary, so resizing is safe
    if (staging_.cap_k() != node.k) {
        if (staging_.configure(node.k, XDNA_ZEN_K_BLOCK) < 0) {
            return -1;
        }
    }
    progress_.reserve(node.n_out, node.tokens);
    progress_rows_ = node.n_out;
    progress_tokens_ = node.tokens;

    const uint64_t s = ++seq_;
    // the router's look-ahead travels with the node: core_1 stages the
    // predicted experts before the tiles that need them are pulled
    core1_.set_lookahead(node_.moe_look, node_.moe_look_n, s);
    const int pushed = triage_.ingest(node_, s);
    if (pushed < 0) {
        return -1;
    }
    tiles_ += pushed;
    // raising the issue counter is the whole handoff to the workers
    issued_.store(s, std::memory_order_release);
    if (seq) {
        *seq = s;
    }
    return pushed;
}

int XdnaZenEngine::complete(uint64_t seq, int timeout_ms) {
    // the CPU / NPU boundary: wait on the release counters, never on a core.
    // the whole rect is waited on, so every token band of the node has to
    // report before the host may read the destination
    const int64_t step = progress_.scale();
    for (int64_t row = 0; row < progress_rows_; row += step) {
        const int64_t hi = row + step < progress_rows_ ? row + step : progress_rows_;
        const auto t0 = std::chrono::steady_clock::now();
        while (!progress_.ready(row, hi, 0, progress_tokens_, seq)) {
            xdna_zen_relax();
            if (std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count() >= timeout_ms) {
                return -1;
            }
        }
    }
    return 0;
}

void XdnaZenEngine::set_throttle(int slots) {
    // the target travels to the staging window: the producer moves the mask at
    // its next boundary, where every slot is cold
    staging_.set_throttle(slots);
}

XdnaZenTaskRing * XdnaZenEngine::task_ring() { return &tasks_; }
XdnaZenBandRing * XdnaZenEngine::band_ring() { return &bands_; }
XdnaZenStaging  * XdnaZenEngine::staging()   { return &staging_; }
XdnaZenProgress * XdnaZenEngine::progress()  { return &progress_; }
XdnaZenNpu      * XdnaZenEngine::npu()       { return &npu_; }
XdnaZenTriage   * XdnaZenEngine::triage()    { return &triage_; }
XdnaZenCore1    * XdnaZenEngine::core1()     { return &core1_; }
XdnaZenPool     * XdnaZenEngine::pool()      { return &pool_; }

void XdnaZenEngine::do_step(int role, int lane) {
    if (issued_.load(std::memory_order_acquire) == 0) {
        return;   // no node in flight yet
    }
    if (role == XDNA_ZEN_ROLE_TRIAGE) {
        triage_.drain_overflow();
        if (npu_.depth() > 0) {
            npu_.submit(node_);
        } else {
            npu_.idle(node_);
        }
        // the sole profile puts the whole timeline on this one lane
        if (profile_ == XDNA_ZEN_PROFILE_SOLE) {
            core1_.step(node_);
            pool_.step(node_, lane);
        }
        return;
    }
    if (role == XDNA_ZEN_ROLE_CORE1) {
        core1_.step(node_);
        if (profile_ == XDNA_ZEN_PROFILE_HYBRID) {
            triage_.drain_overflow();
        }
        return;
    }
    pool_.step(node_, lane);
}

int XdnaZenTriage::drain_overflow() {
    int moved = 0;
    XdnaZenTile tile;
    while (over_ && over_->pull(tile)) {
        if (!tasks_->push(tile)) {
            over_->push(tile);
            break;   // the task ring is still full: come back later
        }
        ++moved;
    }
    return moved;
}

void XdnaZenTriage::attach_task_ring(XdnaZenTaskRing * ring)  { tasks_ = ring; }
void XdnaZenTriage::attach_overflow_ring(XdnaZenTaskRing * r) { over_ = r; }
void XdnaZenTriage::attach_band_ring(XdnaZenBandRing * ring)  { bands_ = ring; }
void XdnaZenTriage::attach_npu(XdnaZenNpu * npu)              { npu_ = npu; }
void XdnaZenTriage::attach_staging(XdnaZenStaging * ring)     { stage_ = ring; }
