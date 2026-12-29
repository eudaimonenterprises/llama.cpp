//
// ggml-xdnawin facade: the two NPU execution engines and the OS driver query.
//
//   GGML_XDNA_HAVE_SDK_XRT  XDNA1 engine: the XRT user space runtime (open-xdna,
//                           Phoenix / npu1). Entry points are the extern "C" xrt*
//                           API libxrt_coreutil exports.
//   GGML_XDNA_HAVE_SDK_XAI  XDNA2 engine: the libxaie / aie-rt C runtime
//                           (xaiengine.h, Strix / npu2 and later).
//
// Both contracts are embedded here, so this tree builds with no vendor include
// path and no SDK on the link line. ggml-xdnawin.cpp resolves the functions by name
// out of the shared library the driver ships, at launch. Define
// GGML_XDNA_VENDOR_HEADERS to take the types below from the vendor headers
// instead (that needs an include path and is off by default).
//
// Handles cross the facade as void *; the backend never inspects them.
//
// XDNA1 and XDNA2 never mix: XDNA1 submits whole-graph xclbins to the XRT
// scheduler, XDNA2 programs shim DMAs and buffer descriptors on the AIE2P array.
//
#pragma once

#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
#include <vector>
#endif

// ---------------------------------------------------------------------------
// XDNA1 - XRT user space runtime (xrt/xrt_device.h, xrt/xrt_bo.h, xrt/xrt_kernel.h)
// ---------------------------------------------------------------------------

#ifdef GGML_XDNA_HAVE_SDK_XRT

#ifdef GGML_XDNA_VENDOR_HEADERS

#include <xrt/xrt_device.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_kernel.h>
#include <xrt/xrt_uuid.h>
#include <xrt/detail/ert.h>

#else

// opaque handles, kept as the SDK typedefs them
typedef void * xrtDeviceHandle;
typedef void * xrtBufferHandle;
typedef void * xrtKernelHandle;
typedef void * xrtRunHandle;
typedef uint64_t xrtBufferFlags;
typedef uint32_t xrtMemoryGroup;
typedef unsigned char xuid_t[16];

// xrt/detail/xrt_mem.h: BO allocation flags
#ifndef XRT_BO_FLAGS_CACHEABLE
#define XRT_BO_FLAGS_CACHEABLE (1u << 24)
#define XRT_BO_FLAGS_KERNBUF   (1u << 25)
#define XRT_BO_FLAGS_DEV_ONLY  (1u << 28)
#define XRT_BO_FLAGS_HOST_ONLY (1u << 29)
#define XRT_BO_FLAGS_CARVEOUT  XRT_BO_FLAGS_KERNBUF
#endif

// xrt/detail/ert.h: command state a run reports back
enum xdna_ert_cmd_state {
    ERT_CMD_STATE_NEW        = 1,
    ERT_CMD_STATE_QUEUED     = 2,
    ERT_CMD_STATE_RUNNING    = 3,
    ERT_CMD_STATE_COMPLETED  = 4,
    ERT_CMD_STATE_ERROR      = 5,
    ERT_CMD_STATE_ABORT      = 6,
    ERT_CMD_STATE_SUBMITTED  = 7,
    ERT_CMD_STATE_TIMEOUT    = 8,
    ERT_CMD_STATE_NORESPONSE = 9,
};

// the C++ surface the SDK exposes. Declared for reference only: the launch path
// binds the extern "C" entry points below, which carry no C++ ABI dependency.
#ifdef __cplusplus
namespace xrt {
class device;
class xclbin;
class kernel;
class run;
class bo;
class uuid;
} // xrt
#endif

#ifdef __cplusplus
extern "C" {
#endif

xrtDeviceHandle
xrtDeviceOpen(unsigned int index);

int
xrtDeviceClose(xrtDeviceHandle dhdl);

int
xrtDeviceLoadXclbinFile(xrtDeviceHandle dhdl, const char * xclbin_fnm);

int
xrtDeviceGetXclbinUUID(xrtDeviceHandle dhdl, xuid_t out);

xrtBufferHandle
xrtBOAlloc(xrtDeviceHandle dhdl, size_t size, xrtBufferFlags flags, xrtMemoryGroup grp);

void *
xrtBOMap(xrtBufferHandle bhdl);

int
xrtBOWrite(xrtBufferHandle bhdl, const void * src, size_t size, size_t seek);

int
xrtBORead(xrtBufferHandle bhdl, void * dst, size_t size, size_t skip);

int
xrtBOFree(xrtBufferHandle bhdl);

xrtKernelHandle
xrtPLKernelOpen(xrtDeviceHandle dhdl, const xuid_t xclbinId, const char * name);

int
xrtKernelClose(xrtKernelHandle kernelHandle);

xrtRunHandle
xrtRunOpen(xrtKernelHandle kernelHandle);

// the SDK form is variadic; only BO arguments are passed here
int
xrtRunSetArg(xrtRunHandle rhdl, int index, xrtBufferHandle bhdl);

int
xrtRunStart(xrtRunHandle rhdl);

enum xdna_ert_cmd_state
xrtRunWaitFor(xrtRunHandle rhdl, unsigned int timeout_ms);

enum xdna_ert_cmd_state
xrtRunState(xrtRunHandle rhdl);

int
xrtRunClose(xrtRunHandle rhdl);

#ifdef __cplusplus
}
#endif

#endif // vendor headers

#endif // GGML_XDNA_HAVE_SDK_XRT

// ---------------------------------------------------------------------------
// XDNA2 - libxaie / aie-rt C runtime (xaiengine.h)
// ---------------------------------------------------------------------------

#ifdef GGML_XDNA_HAVE_SDK_XAI

#ifdef GGML_XDNA_VENDOR_HEADERS

#include <xaiengine.h>

#else

// the return code every XAie_* entry point answers with
typedef int AieRC;
#ifndef XAIE_OK
#define XAIE_OK 0
#endif
#ifndef XAIE_ENABLE
#define XAIE_ENABLE 1
#define XAIE_DISABLE 0
#endif

// channel numbers and DMA directions, as xaiengine.h numbers them. the sidecar
// next to the artifact may override the channel numbers.
enum xdna_xaie_dma_dir {
    DMA_MM2S = 0,   // host memory -> tile
    DMA_S2MM = 1,   // tile -> host memory
};

// struct names carry a _t suffix so the SDK's value-returning helpers (XAie_TileLoc,
// XAie_LockInit) keep their own names; the layout is what the library sees.
typedef struct XAie_TileLoc_t {
    uint8_t col;
    uint8_t row;
    uint8_t type;   // shim / mem / core / reserved tile
} XAie_TileLoc_t;

typedef struct XAie_Lock_t {
    uint8_t  lockNum;
    uint64_t lockVal;
} XAie_Lock_t;

// the array description XAie_CfgInitialize consumes, in the field order mlir-aie
// fills it in (lib/Targets/AIERT.cpp)
typedef struct XAie_Config_t {
    uint8_t  AieGen;
    uint64_t BaseAddr;
    uint8_t  ColShift;
    uint8_t  RowShift;
    uint8_t  NumRows;
    uint8_t  NumCols;
    uint8_t  ShimRowNum;
    uint8_t  MemTileRowStart;
    uint8_t  MemTileNumRows;
    uint8_t  AieTileRowStart;
    uint8_t  AieTileNumRows;
    uint8_t  PartProp[8];
    uint8_t  Backend;
    uint64_t reserved[16];
} XAie_Config_t;

// the device instance and the buffer descriptor are library owned: the caller
// only allocates them zeroed and every field is filled by the XAie_*Init calls
// below, so the engine never reads them back.
typedef struct XAie_DevInst_t {
    void * rsc_mgr;
    uint64_t storage[512];
} XAie_DevInst_t;

typedef struct XAie_DmaDesc_t {
    uint64_t storage[64];
} XAie_DmaDesc_t;

#ifdef __cplusplus
extern "C" {
#endif

AieRC
XAie_CfgInitialize(XAie_DevInst_t * devInst, XAie_Config_t * cfg);

AieRC
XAie_SetupPartitionConfig(XAie_DevInst_t * devInst, uint64_t baseAddr, uint8_t startCol, uint8_t numCols);

AieRC
XAie_PmRequestTiles(XAie_DevInst_t * devInst, const XAie_TileLoc_t * tiles, uint8_t numTiles);

AieRC
XAie_TurnEccOff(XAie_DevInst_t * devInst);

AieRC
XAie_Finish(XAie_DevInst_t * devInst);

AieRC
XAie_CoreDisable(XAie_DevInst_t * devInst, XAie_TileLoc_t loc);

AieRC
XAie_LoadElf(XAie_DevInst_t * devInst, XAie_TileLoc_t loc, const char * path, int loadSym);

AieRC
XAie_DmaDescInit(XAie_DevInst_t * devInst, XAie_DmaDesc_t * desc, XAie_TileLoc_t loc);

AieRC
XAie_DmaSetAddrLen(XAie_DmaDesc_t * desc, uint64_t addr, uint32_t len);

AieRC
XAie_DmaSetAxi(XAie_DmaDesc_t * desc, uint8_t smid, uint8_t burstLen, uint8_t qos, uint8_t cacheInfo, uint8_t secure);

AieRC
XAie_DmaSetBdIteration(XAie_DmaDesc_t * desc, int32_t stepInWords, int32_t size, int32_t curr);

AieRC
XAie_DmaEnableBd(XAie_DmaDesc_t * desc);

AieRC
XAie_DmaWriteBd(XAie_DevInst_t * devInst, XAie_DmaDesc_t * desc, XAie_TileLoc_t loc, uint8_t bdId);

AieRC
XAie_DmaChannelSetStartQueue(XAie_DevInst_t * devInst, XAie_TileLoc_t loc, uint8_t chNum,
                             enum xdna_xaie_dma_dir dir, uint8_t bdId, uint8_t repeat, uint8_t enToken);

AieRC
XAie_DmaChannelEnable(XAie_DevInst_t * devInst, XAie_TileLoc_t loc, uint8_t chNum,
                      enum xdna_xaie_dma_dir dir);

AieRC
XAie_DmaUpdateBdAddr(XAie_DevInst_t * devInst, XAie_TileLoc_t loc, uint64_t addr, uint8_t bdId);

AieRC
XAie_StartTransaction(XAie_DevInst_t * devInst, uint64_t flags);

AieRC
XAie_SubmitTransaction(XAie_DevInst_t * devInst, void * ctx);

AieRC
XAie_ExportSerializedTransaction(XAie_DevInst_t * devInst, uint8_t ** buf, size_t * size);

void
XAieFreeTransaction(XAie_DevInst_t * devInst);

AieRC
XAie_LockAcquire(XAie_DevInst_t * devInst, XAie_TileLoc_t loc, XAie_Lock_t lock, uint32_t timeout_us);

AieRC
XAie_LockRelease(XAie_DevInst_t * devInst, XAie_TileLoc_t loc, XAie_Lock_t lock, uint32_t timeout_us);

AieRC
XAie_LockSetValue(XAie_DevInst_t * devInst, XAie_TileLoc_t loc, XAie_Lock_t lock);

// value-returning helpers: resolved when the library exports them, otherwise
// built locally by the engine (they only pack col/row and lock id/value)
#ifdef __cplusplus
}
#endif

// the SDK spells these two as macros over the structs above; spelled as inline
// functions here so the engine can build them without touching library layout
static inline XAie_TileLoc_t xdna_tile_loc(uint8_t col, uint8_t row, uint8_t type) {
    XAie_TileLoc_t t;
    t.col  = col;
    t.row  = row;
    t.type = type;
    return t;
}

static inline XAie_Lock_t xdna_lock_init(uint8_t lock_num, uint64_t val) {
    XAie_Lock_t l;
    l.lockNum  = lock_num;
    l.lockVal  = val;
    return l;
}

#ifdef __cplusplus
extern "C" {
#endif

#ifdef __cplusplus
}
#endif

#endif // vendor headers

#endif // GGML_XDNA_HAVE_SDK_XAI

// ---------------------------------------------------------------------------
// engine selection: ask the OS which driver layer is up
// ---------------------------------------------------------------------------

// 0 no NPU, 1 XDNA1 (XRT), 2 XDNA2 (libxaie). model, when given, points at the
// device name the OS reported ("Phoenix", "Strix Halo", ...) or, on Windows, at
// the matched hardware ID
int xdna_probe_os_driver(const char ** model);

// the engine a context handle was built for, so one handle never mixes the two
int xdna_engine_of(void * ctx);

// ---------------------------------------------------------------------------
// the handles cross the facade as void *. engine and kind are the first two
// words so xdna_engine_of and xdna_free can read them through the void * the
// backend holds; one layout for both engines and both deployment targets.
// ---------------------------------------------------------------------------

#ifdef __cplusplus

struct xdna_bo_rt {
    int      engine;        // 1 XDNA1, 2 XDNA2
    int      kind;          // 0: buffer object
    void *   handle;        // engine owned, NULL when the arena backs it
    void *   host;          // host view of the backing
    uint64_t dev_addr;      // aperture address the engine programs into the BDs
    size_t   size;          // bytes of backing the BO owns
    int      stamp;         // output BO: the word stamped before each submission
    size_t   observed;      // output BO: live window of the last submission; the
                            // stamp wait watches only this prefix, 0 = whole BO
};

// the name length a slot records for its kernel, so a rebuilt slot can name it
#define XDNA_RT_NAME 64

struct xdna_run_rt {
    int                engine;
    int                kind;       // 1: submission slot
    void *             handle;
    void *             aux;        // engine companion: kernel handle or plan slot
    int                budget;     // submissions the armed queue will serve
    int                used;       // submissions the live queue has served
    int                queued;     // autostart: 0 untried, 1 accepted, -1 refused
    std::vector<void *> args;      // positional BO bindings, NULL = unbound
    char                fn[XDNA_RT_NAME];  // kernel name the slot was planned for
};

#endif // __cplusplus

// ---------------------------------------------------------------------------
// the facade the backend body calls
// ---------------------------------------------------------------------------

// these are defined by ggml-xdnawin.cpp, so they carry C++ linkage: the shim is a
// contract for that one translation unit, not an ABI another TU links against

// load an AOT artifact (xclbin for XDNA1, xmlc + sidecar for XDNA2); NULL when
// the runtime is absent or the artifact does not match the device
void * xdna_context(const char * artifact);

// buffer object of size bytes in the artifact's memory group; NULL on failure
void * xdna_bo(void * ctx, size_t size);

// host view of a BO's backing memory, for the D2H/H2D helpers below
void * xdna_map(void * bo);

// mark a BO as the output of a submission: the engine stamps it before each
// enqueue and its D2H re-reads until the stamp is gone, because the run
// reporting COMPLETED does not mean the shim DMAs retired
void xdna_bo_stamp(void * bo);

// bound the stamp rule's observation window for the next wait: pass the live
// output bytes of the submission about to be enqueued. a core that stores
// fewer rows than the slot's whole rect leaves the tail stamped on purpose,
// so the wait must not watch it; 0 restores the whole BO
void xdna_bo_observed(void * bo, size_t bytes);

// a submission slot bound to the named kernel of the artifact
void * xdna_run(void * ctx, const char * fn);

// bind one positional argument, in the order declared by the artifact
void xdna_set_arg(void * run, int index, void * bo);

// bind the n-th HOST global of the artifact. each engine puts that ordinal at
// its own argument position: XDNA1 at the PS kernel signature slots (XDNA_ARG_FEED
// and up), XDNA2 at the BD order it programs. the deployment targets only ever
// speak in ordinals, so no argument position crosses the seam
void xdna_bind(void * run, int ordinal, void * bo);

// declare how many submissions a slot will serve before its queue is retired.
// the XDNA1 engine spends them on one counted auto-restart launch instead of
// one launch per submission; 0 or 1 keeps the one-shot launch
void xdna_arm(void * run, int iterations);

// enqueue the kernel; does not block
int xdna_exec(void * run);

// block until the submission retired; negative timeout = wait forever
int xdna_wait(void * run, int timeout_ms);

// DMA through a BO. off/size are byte offsets into the BO
void xdna_h2d(const void * bo, const void * src, size_t off, size_t size);
void xdna_d2h(const void * bo, void * dst, size_t off, size_t size);

void xdna_free(void * h);
