//
// ggml-xdna-zen: the AI-attached SoC engine
//
// One timeline, four blocks, no intermediate result buffers:
//
//   triage  -> coordinate tiles -> task ring      (reads headers only)
//   core_1  -> unpacked rows    -> staging ring  (AVX2 stance)
//   pool    -> products straight into the destination tensor
//   npu     -> one persistent context, one multi-format kernel
//
// A tile is a rectangle of the destination tensor, never a staging buffer.
// Rectangles of one node are disjoint and each owns the whole reduction, so
// two writers cannot collide and a k split never crosses a rectangle.
//
// Blocks exchange lock-free rings carrying sequence counters: a producer that
// finds the ring full declines and keeps working, it never parks a thread.
// Reading a result across the CPU / NPU boundary waits on a per group release
// counter, so no consumer ever asks the driver for completion.
//
// The engine is brand neutral: it probes the microarchitecture at startup and
// picks the lane set from what the CPU offers. Nothing here assumes an NPU, an
// Intel CPU, or a compiler.
//

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <thread>
#include <vector>

// Cache geometry comes from the standard constants, not a literal: destructive
// size keeps producers and consumers off one another's line, constructive size
// groups the payloads that must share one
#ifdef __cpp_lib_hardware_interference_size
constexpr size_t XDNA_ZEN_LINE = std::hardware_destructive_interference_size;
constexpr size_t XDNA_ZEN_PACK = std::hardware_constructive_interference_size;
#else
constexpr size_t XDNA_ZEN_LINE = 64;
constexpr size_t XDNA_ZEN_PACK = 64;
#endif

// a vector is never narrower than this, so payloads pad to at least one line
constexpr size_t XDNA_ZEN_CL = XDNA_ZEN_LINE > 64 ? XDNA_ZEN_LINE : 64;

#define XDNA_ZEN_MAX_THREADS   16
#define XDNA_ZEN_MAX_CORES     8
#define XDNA_ZEN_SUB_BLOCK     32    // quant block of the 4/8 bit families
#define XDNA_ZEN_K_BLOCK       64    // reduction step of one ZMM of int8
#define XDNA_ZEN_GRID          127.0f

// rings are power of two: the slot index is a mask, so a push costs no divide
#define XDNA_ZEN_TASK_RING     64    // coordinate tiles, shared by every consumer
#define XDNA_ZEN_BAND_RING     32    // unpack bands, core_1's own queue
#define XDNA_ZEN_CMD_RING      64    // NPU commands
#define XDNA_ZEN_TILES_PER_CORE 2    // ring depth per pool core before the tag

// the staging window's budget: bands past it recycle rather than spill to a
// second buffer, so the unpack stage stays resident
#define XDNA_ZEN_L3_BYTES    (256 * 1024)

// the window's elastic range: the arena is sized for the widest setting and a
// throttle target moves the live slot count inside it, so the slots above the
// window simply stop being addressed and fall out of the L3 working set
#define XDNA_ZEN_WINDOW_MIN  4
#define XDNA_ZEN_WINDOW_MAX  32

// the tag the triage raises once the ring passes the hardware's saturation
// depth: it marks the tiles the compute pool cannot be given the time for
#define XDNA_ZEN_TAG_EMERGENCY  0x1LL
#define XDNA_ZEN_TAG_NPU        0x2LL
#define XDNA_ZEN_TAG_IDLE       0x4LL  // keep the armed NPU queue alive, no work
#define XDNA_ZEN_TAG_DIRECT     0x8LL  // the tile fetched its weights direct

// how long a producer relaxes on a pinned slot before it declines: the wait is
// bounded, so a lane that cannot make progress keeps working elsewhere
#define XDNA_ZEN_SPIN           64
#define XDNA_ZEN_WAIT_MS     5000   // ms the host waits for a lifted node to report

enum xdna_zen_track {
    XDNA_ZEN_TRACK_NONE   = 0,   // no path here: the host runs the node
    XDNA_ZEN_TRACK_NPU    = 1,   // track A: the NPU takes the container directly
    XDNA_ZEN_TRACK_NATIVE = 2,   // track B: the pool decodes with AVX-512
    XDNA_ZEN_TRACK_UNPACK = 3,   // track C: core_1 unpacks, the pool multiplies
};
// the container families the gate knows. the backend's adapter maps ggml's own
// type enum onto these, so the engine never hard codes ggml's numbering
enum xdna_zen_fmt {
    XDNA_ZEN_F_NONE = -1,
    XDNA_ZEN_F_DENSE = 0,     // f32 / bf16 / f16 / i16 / i32: already flat
    XDNA_ZEN_F_INT8,          // flat int8
    XDNA_ZEN_F_INT4,          // flat 4 bit
    XDNA_ZEN_F_Q8_0,          // one scale, straight int8
    XDNA_ZEN_F_MXFP4,         // one shared exponent per 32 value block
    XDNA_ZEN_F_MXFP4_MOE,     // mxfp4 over a routed expert's slice
    XDNA_ZEN_F_NVFP4,         // 4 bit with a per block scale
    XDNA_ZEN_F_Q4_0,          // one scale, 4 bit nibble
    XDNA_ZEN_F_Q4_1,          // one scale plus one min
    XDNA_ZEN_F_Q4_2,          // two nested scales
    XDNA_ZEN_F_Q4_3,          // three nested scales
    XDNA_ZEN_F_Q5_0,          // 5 bit, one scale
    XDNA_ZEN_F_Q5_1,          // 5 bit, one scale plus one min
    XDNA_ZEN_F_Q2_K,          // nested scale, 2 bit codes
    XDNA_ZEN_F_Q3_K,          // nested scale, 3 bit codes
    XDNA_ZEN_F_Q4_K,          // nested scale, 4 bit codes
    XDNA_ZEN_F_Q6_K,          // nested scale, 6 bit codes
    XDNA_ZEN_F_IQ4_NL,        // non linear grid, 4 bit
    XDNA_ZEN_F_IQ1_0,         // bit plane, 1 bit
    XDNA_ZEN_F_IQ1_S,         // grid + bit plane + codebook
    XDNA_ZEN_F_Q1_0,          // scaled 1 bit
    XDNA_ZEN_F_Q2_0,          // scaled 2 bit
    XDNA_ZEN_F_TQ1_0,         // ternary 1 bit
    XDNA_ZEN_F_TQ2_0,         // ternary 2 bit
};

// what each family runs on once the NPU cannot take it: the CPU track the
// triage falls to. NONE means the engine has no path for the family at all
int xdna_zen_track_of(int fmt);

// whether the NPU can take the container as it stands: a format whose values
// come off one linear scale can, one that needs a dictionary cannot
bool xdna_zen_npu_ok(int fmt);

// the codec that turns one row of a family into flat int8 plus the affine pair,
// or -1 when no codec is baked for it yet: the triage then declines the node
// and the host lanes run it. only the codecs below are validated
int xdna_zen_codec_of(int fmt);

// bytes per row of k values for each family, 0 when the family has no shape
static size_t xdna_zen_block_bytes(int fmt, int64_t k);

struct xdna_zen_hw {
    int logical;
    int physical;
    int smt_width;                            // logical lanes per physical core
    uint64_t core_mask[XDNA_ZEN_MAX_CORES];   // affinity mask of one physical core
    bool avx2;
    bool avx512;
    bool vnni512;                             // the 512 bit int8 dot is in hardware
    bool smt;                                 // SMT is on: two lanes share one core
    char brand[16];
};

// ---------------------------------------------------------------------------
// the coordinate tile
//
// one cache line exactly: the ring's slots then need no separate header line,
// and a pull is one 64B load. the rect is the destination's own address space,
// so there is no tile buffer anywhere downstream
// ---------------------------------------------------------------------------
struct XdnaZenTile {
    int64_t row0;    // first output feature of the rect
    int64_t nrows;   // features the rect owns
    int64_t tok0;    // first token of the rect
    int64_t ntoks;   // tokens the rect owns
    int64_t k;       // the whole reduction this rect owns (never a partial)
    int32_t fmt;     // container family
    int32_t band;    // the unpack band feeding the rect, -1 when the rect decodes itself
    int64_t flags;   // XDNA_ZEN_TAG_* bits
    uint64_t seq;    // the node's sequence, for the progress trackers
};
static_assert(sizeof(XdnaZenTile) == 64, "a tile must own exactly one cache line");
// ---------------------------------------------------------------------------
// the lock-free rings
//
// one producer or many producers push, one or many consumers pull, and neither
// side ever parks: a full ring or an empty ring is a declined step, the caller
// keeps working and comes back. the slot's sequence counter is what lets a
// reader see a whole payload without a lock
// ---------------------------------------------------------------------------
template <typename T>
struct XdnaZenSlot {
    std::atomic<uint64_t> seq;
    T item;
    // pad so a slot owns whole lines: two producers never share one
    char pad[(XDNA_ZEN_PACK - (sizeof(std::atomic<uint64_t>) + sizeof(T)) % XDNA_ZEN_PACK) % XDNA_ZEN_PACK];
};
static_assert(sizeof(XdnaZenSlot<XdnaZenTile>) % XDNA_ZEN_PACK == 0, "slots own whole lines");

template <typename T>
class XdnaZenRing {
public:
    XdnaZenRing() = default;

    void reserve(int capacity);   // rounded up to a power of two
    void reset();

    bool push(const T & item);    // false means full: the caller diverts
    bool pull(T & item);          // false means empty: the caller moves on

    int64_t depth() const;
    // the head without claiming it: core_1 tests the tag before it shifts
    bool peek(int64_t & idx, T & item) const;
    // claim a payload the caller already found at idx
    bool claim(int64_t idx, T & item);

private:
    // the slots own their atomics, so the array is fixed at reserve time: no
    // reallocation, and no element ever has to move
    std::unique_ptr<XdnaZenSlot<T>[]> slots_;
    int cap_ = 0;
    std::atomic<uint64_t> head_{0};   // consumers
    std::atomic<uint64_t> tail_{0};   // producers
};

// ---------------------------------------------------------------------------
// the unpack band and the NPU command
//
// a band is the unit core_1 works on and the unit a tile waits for: the tile
// carries its band's index, so a pool core never reads a row core_1 has not
// written yet, and never waits on one it has
// ---------------------------------------------------------------------------
struct XdnaZenBand {
    const uint8_t * blocks;   // the band's container bytes
    int32_t fmt;
    int32_t band;             // the tile's band index, matches the tile's
    int64_t row0;
    int64_t nrows;
    int64_t k;
    uint64_t seq;
};

// one command of the NPU ring: the format tag travels inline with the tile, so
// the kernel is compiled once and switches at runtime. out is the destination
// tensor's own address, so the kernel writes where the graph will read
struct XdnaZenCmd {
    uint64_t seq;
    int32_t  fmt;
    int32_t  flags;           // XDNA_ZEN_TAG_IDLE marks a no work submission
    int64_t  row0, nrows, tok0, ntoks, k;
    void * feed;              // the submission's feed BO
    void * out;               // the submission's output BO
};

using XdnaZenTaskRing = XdnaZenRing<XdnaZenTile>;
using XdnaZenBandRing = XdnaZenRing<XdnaZenBand>;
using XdnaZenCmdRing  = XdnaZenRing<XdnaZenCmd>;

// one release counter, owning its own line: two writers must never share one
struct XdnaZenCounter {
    std::atomic<uint64_t> v;
    char pad[XDNA_ZEN_LINE - sizeof(std::atomic<uint64_t>)];
};

// ---------------------------------------------------------------------------
// progress trackers
//
// one counter per structural block row group of the destination tensor. a
// writer fences its stores and releases its group's counter; the consumer
// across the CPU / NPU boundary waits on the counter, never on the driver
// ---------------------------------------------------------------------------
class XdnaZenProgress {
public:
    XdnaZenProgress() = default;

    // the destination's feature count and the batch's token count: the groups
    // are the PACK sized bands of each, so a group is one constructive
    // interference unit of the output tile. both dimensions are needed: a
    // rect's rows are written by every token band that covers them
    void reserve(int64_t n_out, int64_t tokens);
    void reset();

    int  groups() const { return groups_; }
    int  row_groups() const;
    int  tok_groups() const { return tok_groups_; }
    int64_t row_group(int64_t row) const;
    int64_t tok_group(int64_t tok) const;
    int  group_of(int64_t row, int64_t tok) const;
    int64_t scale() const { return scale_; }        // features per group

    // release the rect's groups once the writer's own fence has run
    void release(int64_t row_lo, int64_t row_hi, int64_t tok_lo, int64_t tok_hi, uint64_t seq);

    // the boundary the CPU side waits on for a tile the NPU wrote
    bool ready(int64_t row_lo, int64_t row_hi, int64_t tok_lo, int64_t tok_hi, uint64_t seq) const;
    uint64_t value(int64_t row, int64_t tok) const;

private:
    std::unique_ptr<XdnaZenCounter[]> back_;    // one counter per group
    int groups_ = 0;
    int row_groups_ = 1;
    int tok_groups_ = 1;
    int64_t scale_ = 1;                       // features per group
};
// ---------------------------------------------------------------------------
// the staging ring
//
// core_1 writes rows here and the pool reads them: single producer, many
// consumers, no waits. the unit is a band, so a band is opened, filled, closed
// with one release store, and retired by the tiles that own it
//
// the slot contract is generation based, not index based: the producer stamps a
// slot with the band it staged, a consumer pins the slot while it reads, and a
// slot is refilled only once its occupant is unpinned and has taken every
// retire it owed. a band that is not staged is simply not read - the consumer
// takes the direct fetch stance instead - so no handoff can be lost and no
// lane can park
// ---------------------------------------------------------------------------
class XdnaZenStaging {
public:
    XdnaZenStaging() = default;

    // k values per row and rows per band: the arena holds the window's widest
    // setting, so retargeting the window never moves the arena
    int  configure(int64_t k, int64_t rows_per_band);
    void reset();

    int64_t row_bytes() const;
    int64_t capacity() const;         // live bands: the active window
    int64_t cap_k() const;            // the k the window currently covers
    int64_t band_slot(int64_t band) const;

    // the elastic window: an external throttle target asks for a live slot
    // count, and the mask only moves at a boundary where every slot is cold
    void   set_throttle(int slots);
    int    window() const { return (int) window_; }
    bool   retarget_window();         // true when the mask moved

    // core_1's side. band_open declines when the slot's occupant is still
    // pinned by a reader or still owes retires, which is back pressure and
    // never a spin
    bool   band_open(int64_t band);
    void   band_close(int64_t band, uint64_t seq);   // one release store per band

    // how many tiles read one band: the triage sets this once per node, and a
    // slot may recycle only after that many retires came in for its occupant
    void   set_consumers(int per_band);

    // the pool's side: band_read pins a staged band, and a band that is not
    // staged declines so the caller can fetch the container bytes direct
    bool   band_ready(int64_t band, uint64_t seq) const;
    bool   band_read(int64_t band, uint64_t seq);
    void   band_release(int64_t band);   // the reader unpins its band
    void   band_done(int64_t band);      // the tile's owner retires it
    int    readers(int64_t band) const;  // readers pinned on a band's slot
    int    live_bands() const;           // slots still owing a retire

    // one row of a band: flat int8, then one scale, one affine offset and one
    // weight sum per sub block. every band slot starts on a line
    int8_t * row_flat(int64_t band, int64_t row) const;
    float  * row_scale(int64_t band, int64_t row) const;
    float  * row_offset(int64_t band, int64_t row) const;
    int32_t* row_wsum(int64_t band, int64_t row) const;

private:
    std::vector<uint8_t> back_;
    uint8_t * base_ = nullptr;                    // trimmed to a line boundary
    int64_t cap_ = 0;                             // arena slots
    int64_t window_ = 0;                          // live slots, a power of two
    int64_t mask_ = 0;
    int64_t throttle_ = 0;                        // the target the window chases
    int64_t closed_bands_ = 0;                    // bands staged so far, monotonic
    int64_t rows_per_band_ = 0;
    int64_t k_ = 0;
    int64_t nkb_ = 0;
    int64_t row_stride_ = 0;
    int64_t band_bytes_ = 0;
    int consumers_ = 1;                            // tiles that read one band
    std::unique_ptr<XdnaZenCounter[]> gen_;      // the band a slot last staged
    std::unique_ptr<XdnaZenCounter[]> expect_;   // retires that band owed
    std::unique_ptr<XdnaZenCounter[]> done_;     // retires that came in
    std::unique_ptr<XdnaZenCounter[]> readers_;  // tiles pinned on that band
};

// ---------------------------------------------------------------------------
// the node in flight
//
// the triage is the only writer of a node, and it writes the node before
// raising the issue counter, so a worker never reads a half set node
// ---------------------------------------------------------------------------
struct xdna_zen_node {
    int      fmt;            // container family of the weight
    const uint8_t * wbytes;  // weight rows, container bytes
    const float * x;         // activations, tokens x k
    float * y;               // the destination tensor, tokens x n_out
    int64_t n_out;           // output features
    int64_t tokens;          // tokens of the node
    int64_t k;               // reduction depth
    int64_t w_pitch;         // bytes per weight row
    int64_t y_pitch;         // floats per destination row
    void * feed_bo;          // the BO the NPU route feeds
    void * out_bo;           // the BO the NPU route reads back
    int      slot_m;         // the artifact slot's M: it sizes the packet's grid region
    int      weight_type;    // the caller's ggml type, opaque here: it keys the artifact's lane

    // the batch's quantized activation side, filled before any tile is pushed
    const uint8_t * acts;    // the u8 grid, tokens x a_stride
    const float   * ascale;  // one scale per token
    const int32_t * asum;    // one byte sum per token per sub block
    int64_t a_stride;        // the grid's padded pitch
    int64_t nkb;             // sub blocks of k

    // the MoE router's view of the node. expert_rows of 0 means a dense node:
    // a band is then a row band of the destination and the split's own order
    // stages it. otherwise a band is one expert's rows, moe_pick carries the
    // expert each token takes, and moe_look is the router's look-ahead - the
    // experts it predicts for the tokens still to come, in the order it
    // expects them - which core_1 stages ahead of the tiles that ask for them
    int32_t         expert_rows; // destination rows one expert owns
    const int32_t * moe_pick;    // expert id per token, null when dense
    const int32_t * moe_look;    // predicted expert ids, predicted order
    int32_t         moe_look_n;  // entries of moe_look

    // the runtime's execution certainty per band, in [0,1]: the share of the
    // batch that actually runs each band. null means the band always runs, so
    // it is scored P = 1. this is the only channel through which a structure's
    // kind reaches the split, which keeps the split's order rule free of any
    // taxonomy branch
    const float   * band_prob;
};
// ---------------------------------------------------------------------------
// the blocks
// ---------------------------------------------------------------------------

class XdnaZenNpu;   // the triage pushes commands, the bridge owns the queue

class XdnaZenTriage {
public:
    // the triage thread: reads tensor headers, splits each node into
    // coordinate tiles, and pushes them. it never waits, and it never computes
    XdnaZenTriage() = default;

    // the tile shape the split uses: features per row band, tokens per column
    // band. both are aligned up to the cache geometry of the destination
    int set_shape(int rows, int tokens);
    int rows_band() const { return rows_band_; }
    int tokens_band() const { return tokens_band_; }

    // the saturation depth the tag test reads: pool cores x tiles per core
    void set_saturation(int depth);
    int saturation() const { return saturation_; }

    void attach_task_ring(XdnaZenTaskRing * ring);
    void attach_overflow_ring(XdnaZenTaskRing * ring);
    void attach_band_ring(XdnaZenBandRing * ring);
    void attach_npu(XdnaZenNpu * npu);
    void attach_staging(XdnaZenStaging * ring);   // reads the window's capacity

    // split the node and push every tile: returns the tile count, or -1 when
    // the node has no path here and the host must run it
    int ingest(const xdna_zen_node & node, uint64_t seq);
    // feed the overflow ring back as the task ring drains
    int drain_overflow();

    int tiles_pushed() const { return pushed_; }
    int diverted() const { return diverted_; }
    int tagged() const { return tagged_; }

private:
    XdnaZenTaskRing * tasks_ = nullptr;
    XdnaZenTaskRing * over_ = nullptr;
    XdnaZenBandRing * bands_ = nullptr;
    XdnaZenNpu      * npu_ = nullptr;
    XdnaZenStaging  * stage_ = nullptr;
    int rows_band_ = 0;
    int tokens_band_ = 0;
    int saturation_ = 0;
    int pushed_ = 0;
    int diverted_ = 0;
    int tagged_ = 0;
};

class XdnaZenCore1 {
public:
    // the dual identity core. Primary stance: AVX2 unpack over its own band
    // queue, streaming rows to the staging ring. Shift stance: AVX-512 compute
    // over the task ring, taken only when both of its queues are empty and the
    // ring's head carries the emergency tag. The shift is a placement decision,
    // never a different math
    XdnaZenCore1() = default;

    void attach_band_ring(XdnaZenBandRing * ring);
    void attach_task_ring(XdnaZenTaskRing * ring);
    void attach_staging(XdnaZenStaging * ring);
    void attach_progress(XdnaZenProgress * p);

    // the router's look-ahead: the experts it predicts for the tokens still to
    // come, in predicted order. the core stages these into the window before
    // the tiles that need them are pulled; a null table means a dense node
    void set_lookahead(const int32_t * ids, int n, uint64_t seq);

    // one step of the core's loop. returns which stance ran: 0 nothing,
    // 1 unpack, 2 compute
    int step(const xdna_zen_node & node);

    int unpacked() const { return (int) unpacked_.load(std::memory_order_relaxed); }
    int shifted() const { return (int) shifted_.load(std::memory_order_relaxed); }
    int pre_staged() const { return (int) pre_staged_.load(std::memory_order_relaxed); }
    int direct() const { return (int) direct_.load(std::memory_order_relaxed); }

private:
    XdnaZenBandRing * bands_ = nullptr;
    XdnaZenTaskRing * tasks_ = nullptr;
    XdnaZenStaging  * stage_ = nullptr;
    XdnaZenProgress * prog_  = nullptr;
    const int32_t * look_ = nullptr;   // the router's predicted experts
    int             look_n_ = 0;
    int             look_at_ = 0;      // the prediction the core is on
    uint64_t        look_seq_ = 0;     // the node those predictions belong to
    std::vector<uint8_t> scratch_;     // the shift's one row of direct fetch
    // the tallies are written by more than one lane, so they are atomic: a
    // relaxed add keeps the harness's numbers exact and costs nothing on the
    // hot path
    std::atomic<int32_t> unpacked_{0};
    std::atomic<int32_t> shifted_{0};
    std::atomic<int32_t> pre_staged_{0};
    std::atomic<int32_t> direct_{0};
};

class XdnaZenPool {
public:
    // the matrix compute pool: pulls coordinate tiles and writes the products
    // straight into the destination tensor. no result buffer exists here
    XdnaZenPool() = default;

    void attach_task_ring(XdnaZenTaskRing * ring);
    void attach_staging(XdnaZenStaging * ring);
    void attach_progress(XdnaZenProgress * p);

    // one worker's step: pull a tile, multiply its rect, release its groups.
    // returns 0 nothing pulled, 1 a staged rect, 2 a rect decoded inline
    int step(const xdna_zen_node & node, int lane);

    int drained() const { return (int) drained_.load(std::memory_order_relaxed); }
    int direct() const { return (int) direct_.load(std::memory_order_relaxed); }

private:
    XdnaZenTaskRing * tasks_ = nullptr;
    XdnaZenStaging  * stage_ = nullptr;
    XdnaZenProgress * prog_  = nullptr;
    // a lane's own row of direct fetch: the bytes a band was not staged for,
    // unpacked here rather than in core_1's window
    std::vector<uint8_t> scratch_[XDNA_ZEN_MAX_THREADS];
    std::atomic<int32_t> drained_{0};
    std::atomic<int32_t> direct_{0};
};
// the facade hooks are filled by ggml-xdna-zen.cpp; the NPU bridge uses the
// backend's execution core directly
struct XdnaZenFacadeHooks {
    void * (* open)(const char * artifact);
    void * (* plan)(void * ctx, const char * fn);
    void   (* arm)(void * slot, int iterations);
    int    (* submit)(void * slot, void * feed, void * out);
    int    (* read)(void * slot, void * bo, void * dst, size_t size);
    void   (* map)(void * bo);
    void   (* retarget)(void * slot, int ordinal, void * bo);  // live queue only
    void   (* release)(void * h);
};

class XdnaZenNpu {
public:
    // the NPU bridge: one persistent context, one multi-format kernel, and a
    // lock-free command ring. the triage thread owns the ring and submits
    XdnaZenNpu() = default;

    void set_facade(const XdnaZenFacadeHooks * hooks);
    // persistent for the life of the process: the runtime keeps a system wide
    // partition table, so the bridge never closes the context mid run
    int  open(const char * artifact, const char * kernel);
    bool ready() const { return ready_; }

    bool push_cmd(const XdnaZenCmd & cmd);
    bool pull_cmd(XdnaZenCmd & cmd);
    int64_t depth() const;

    // the bridge releases the tile's progress groups once the driver's own
    // completion rule has retired the result
    void attach_progress(XdnaZenProgress * p);

    // submit what the ring holds, then release the tile's progress groups once
    // the driver's own completion rule has retired the result
    int submit(const xdna_zen_node & node);
    // declare the submissions the next node will make: the XDNA1 engine spends
    // them on one counted auto-restart launch, so the ring walks without
    // re-arming mid-node
    int rearm(int iterations);
    // keep an armed queue alive without cycling hardware when there is no work
    int idle(const xdna_zen_node & node);

    int submits() const { return submits_; }
    int idles() const { return idles_; }

private:
    bool ready_ = false;
    const XdnaZenFacadeHooks * hooks_ = nullptr;
    void * ctx_ = nullptr;
    void * run_ = nullptr;
    XdnaZenCmdRing cmds_;
    XdnaZenProgress * prog_ = nullptr;
    int submits_ = 0;
    int idles_ = 0;
    // the packet the bridge stages before each submission, grown to the widest
    // slot it has served
    std::vector<uint8_t> pack_;
};
// ---------------------------------------------------------------------------
// the engine
// ---------------------------------------------------------------------------
class XdnaZenEngine {
public:
    XdnaZenEngine() = default;

    // the lane plan: which logical lane is the triage, which is core_1, and
    // which are the pool. math lanes keep their SMT sibling free so they own
    // both of the core's vector ALUs
    int configure(int profile, const char * artifact = nullptr, const char * kernel = nullptr);
    // the tier from a lane budget: the host asks for the CPU lanes this engine
    // may take (0 = every lane the SoC has) and the profile follows the budget,
    // so a smaller budget spends fewer lanes
    int configure_lanes(int lanes, const char * artifact = nullptr, const char * kernel = nullptr);
    void shutdown();

    // one node: the triage splits and pushes, nothing blocks. the sequence
    // returned is what complete() waits on
    int ingest(const xdna_zen_node & node, uint64_t * seq);
    // the CPU / NPU boundary: wait until every group the node touched is
    // released. bounded: a lane that never reached a group must not pin the
    // host forever, so the wait gives up after timeout_ms and says so
    int complete(uint64_t seq, int timeout_ms);

    // the staging window's throttle target: the live slot count the producer
    // chases at its next boundary, clamped to the window's range
    void set_throttle(int slots);

    int last_track() const { return last_track_; }
    int tiles() const { return tiles_; }
    int shifts() const { return shifts_; }

    XdnaZenTaskRing * task_ring();
    XdnaZenBandRing * band_ring();
    XdnaZenStaging  * staging();
    XdnaZenProgress * progress();
    XdnaZenNpu      * npu();
    XdnaZenTriage   * triage();
    XdnaZenCore1    * core1();
    XdnaZenPool     * pool();

private:
    int profile_ = 0;
    int lanes_ = 0;                      // the lane budget configure_lanes asked for
    int last_track_ = -1;
    int tiles_ = 0;
    int shifts_ = 0;

    std::vector<std::thread> workers_;
    int lane_role_[XDNA_ZEN_MAX_THREADS];   // 0 triage, 1 core_1, 2 pool
    int n_workers_ = 0;
    // one counter per lane, each owning its own line: a lane raising its turn
    // must not touch a sibling's line
    XdnaZenCounter turn_[XDNA_ZEN_MAX_THREADS];
    std::atomic<uint64_t> issued_{0};
    std::atomic<bool> stop_{false};
    uint64_t seq_ = 0;
    int64_t progress_rows_ = 0;
    int64_t progress_tokens_ = 0;

    xdna_zen_hw hw_;

    XdnaZenTaskRing   tasks_;
    XdnaZenTaskRing   overflow_;
    XdnaZenBandRing   bands_;
    XdnaZenStaging    staging_;
    XdnaZenProgress   progress_;
    XdnaZenNpu        npu_;
    XdnaZenTriage     triage_;
    XdnaZenCore1      core1_;
    XdnaZenPool       pool_;

    // the node in flight: the triage writes it before raising issued_, so a
    // worker never reads a half set node
    xdna_zen_node     node_;
    std::vector<uint8_t> acts_buf_;
    std::vector<float>   ascale_buf_;
    std::vector<int32_t> asum_buf_;
    uint8_t * acts_ = nullptr;
    float * ascale_ = nullptr;
    int32_t * asum_ = nullptr;
    int64_t nkb_ = 0;

    void do_step(int role, int lane);
};

// the profiles: what the SoC can actually run
enum xdna_zen_profile {
    XDNA_ZEN_PROFILE_FLEET  = 1,   // pool on every math core + core_1 + triage
    XDNA_ZEN_PROFILE_TRIAD  = 2,   // triage + core_1 + one math core
    XDNA_ZEN_PROFILE_HYBRID = 3,   // triage and core_1 share a lane, pool alone
    XDNA_ZEN_PROFILE_SOLE   = 4,   // one thread runs the whole timeline
};

enum xdna_zen_lane_role {
    XDNA_ZEN_ROLE_TRIAGE = 0,
    XDNA_ZEN_ROLE_CORE1  = 1,
    XDNA_ZEN_ROLE_POOL   = 2,
};

// ---------------------------------------------------------------------------
// the entry points the backend calls
// ---------------------------------------------------------------------------

// probe the SoC once per process: cores, SMT width, and which vector lanes the
// CPU actually decodes
void xdna_zen_probe_hw(xdna_zen_hw * hw);

// the availability flag the NPU side sets once its device is up. false means
// "no NPU" and every profile behaves as if the NPU were busy
void xdna_zen_set_npu_available(bool available);
bool xdna_zen_npu_available();

// hand the engine the backend's one device context: the runtime keeps a system
// wide partition table, so a process opens one context and the bridge borrows
// the one the driver already opened rather than opening its own
void xdna_zen_attach_context(void * ctx);

// whether the SoC's NPU shares the CPU's L3. on an integrated APU a compute
// lane must flash its stores before raising a tile's progress counter, or the
// driver can read a line the lane has still not written
void xdna_zen_set_integrated_apu(bool integrated);
bool xdna_zen_integrated_apu();

// the flat u8 activation grid for a batch: the lanes share it, so one
// quantization serves the staging path and the inline one
uint8_t * xdna_zen_quantize_acts(const float * x, int64_t tokens, int64_t k,
                                 float * grid, int8_t * scratch);

// per token, per sub block: the sum of the biased activation bytes
int32_t * xdna_zen_act_sums(const uint8_t * acts, int64_t tokens, int64_t k,
                            int64_t a_stride, int32_t * out);

// one row of a family -> flat int8 plus the affine pair and the weight sums.
// core_1's staging path and the pool's inline path both call this, which is
// what makes the two agree bit for bit
int xdna_zen_unpack_row(int codec, const uint8_t * row, int64_t k,
                        const int8_t * codebook, int8_t * flat,
                        float * scales, float * offsets, int32_t * wsums);

// one row decoded inside the register file and multiplied against one token of
// the batch's u8 grid: the pool's inline path
float xdna_zen_dot_row(int codec, const uint8_t * row, int64_t k,
                       const uint8_t * acts, float ascale,
                       const int32_t * asum, int64_t nkb);

// the order the triage splits a node's bands in: score every band by its
// execution certainty P over its distance D in tiles from the compute cursor
// and take the highest score first. the equation is the whole rule, so a
// likely band one tile away outranks a certain band four tiles down and the
// window stays packed with imminent lines
int xdna_zen_band_order(const xdna_zen_node & node, int64_t nbands, int32_t * order);






