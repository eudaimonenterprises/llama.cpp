//
// ggml-xdnawin-exec: the execution core. one implementation of the codec (L2) and
// the submission path (L3), used by the one deployment target this backend has:
//
//   inline:  ggml_backend_xdna_graph_compute calls these with pointers straight
//            into the caller's tensors. the artifact travels as byte arrays the
//            build embedded, so the caller supplies nothing
//
// Nothing here knows about windows, events or processes: there is no second
// transport, and the core is silent on the hot path.
//
// Everything the core asserts about the device is backed by a probe run in the
// companion workspace (probe/XDNA1_NOTES.md is the evidence file):
//
//   * the flat C entry points (xrtDeviceLoadXclbinFile and friends) stub xclbin
//     loading on the Windows XDNA1 runtime; the exported C++ member symbols work
//     (XDNA1_NOTES section 1). Only xrt_coreutil.dll is loaded: System32 has no
//     xrt_core.dll and the import table of xrt_coreutil.dll names only the C
//     runtime and itself.
//   * xrt::hw_context needs access mode 17 (section 1).
//   * the instruction BO lives in the kernel's own memory group (group 1, SRAM)
//     and needs the hw_context ctor; data BOs are HOST_ONLY in group 0
//     (sections 2, 3).
//   * at most two shim DMAs retire per kernel, so the feed is one packed
//     memref and the result one output (section 4).
//   * run.wait_for reports COMPLETED before the shim DMAs have retired
//     (section 3): the completion rule below is the one that is real.
//

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "ggml-xdnawin-shim.h"

// ---------------------------------------------------------------------------
// dynamic loader: the vendor entry points are looked up at launch, so the link
// line stays vendor free. one implementation for both engines.
// ---------------------------------------------------------------------------

// the handles the facade hands to the callers (xdna_bo_rt, xdna_run_rt) are
// declared in ggml-xdnawin-shim.h: it is the contract both engines and both
// deployment targets share, so the layouts are never written twice.

// ---------------------------------------------------------------------------
// L2: the packed operand feed. the artifact is compiled from a single inWX
// memref, so the feed carries both operands and the offsets are fixed:
//
//   [ W tiles ][ X tiles ]   W = B tiles (S x T row major) at kt*NT + ni
//                            X = A tiles (R x S row major) at mi*KT + kt
//
// which is what the verified kernel loads (XDNA1_NOTES sections 8, 9) and what
// probe/sim_core.py models. W holds N*K bytes, X holds M*K, so the feed is
// K*(N+M): 6144 for the 64x32x64 slot, W at 0 and X at 2048.
// ---------------------------------------------------------------------------

#define XDNA_MMUL_R 4   // MMUL accumulator rows per A tile
#define XDNA_MMUL_S 8   // reduction extent shared by the A and B tiles
#define XDNA_MMUL_T 8   // MMUL accumulator cols per B tile

static inline bool xdna_geom_fit(int M, int N, int K) {
    return M > 0 && N > 0 && K > 0 && M % XDNA_MMUL_R == 0 && K % XDNA_MMUL_S == 0 && N % XDNA_MMUL_T == 0;
}

static inline size_t xdna_feed_bytes(int M, int N, int K) {
    return (size_t) K * ((size_t) N + (size_t) M);
}

static inline size_t xdna_x_off(int M, int N, int K) {
    return (size_t) K * (size_t) N;
}

static inline size_t xdna_out_bytes(int M, int N, int K) {
    return 4 * (size_t) M * (size_t) N;   // one int32 per accumulator element
}

// w is row major W[k][n] with row stride N, x is row major X[m][k] with row
// stride K; both are int8 operands. feed must hold xdna_feed_bytes(M,N,K)
// bytes and is written whole, so the caller zeroes it first when it reuses one
void xdna_pack_weight(int8_t * feed, const int8_t * w, int M, int N, int K);
void xdna_pack_acts(int8_t * feed, const int8_t * x, int M, int N, int K);

// the S2MM output is a linear copy of the core's tiled SRAM order: word j is
// ((mi*NT + ni)*R + r)*T + t. y is row major Y[m][n] with row stride N.
void xdna_unpack_out(float * y, const int32_t * out, int M, int N, int K);

// both operands are fed as int8 scaled by 127, so the accumulator carries the
// product of that scale
#define XDNA_QSCALE (1.0f / (127.0f * 127.0f))

// ---------------------------------------------------------------------------
// L2b: the ingestion artifact's packet. the head names the live rect, the
// container rows travel as the weight lane's blocks, and the batch's u8 grid,
// one scale per token and one zeroed sums run follow. one writer serves both
// hosts of this kernel: the backend's chunk ring and the orchestration layer's
// NPU bridge, so a rect staged from either side is the bytes the core expects.
// wbytes is the container's first row (row_bytes apart), x the rect's first
// token of a contiguous batch; pack must hold xdna_ing_packet_bytes bytes
// ---------------------------------------------------------------------------

size_t xdna_ing_packet_bytes(int M, int N, int K, int weight_type);

int xdna_ing_stage(void * bo_in, void * bo_out, uint8_t * pack, int N, int K,
                   int weight_type, const uint8_t * wbytes, size_t row_bytes,
                   const float * x, int64_t x_stride, uint32_t seq, int row0, int nrows, int ntoks);

// ---------------------------------------------------------------------------
// L3: the submission path. the driver calls the facade in
// ggml-xdnawin-shim.h: xdna_context opens the one persistent device context,
// xdna_run plans one submission slot per kernel, xdna_exec enqueues it,
// xdna_wait blocks on it and xdna_d2h moves the result home under the stamp
// rule. The inline path reaches the engine through those same names, so
// nothing else is declared here.
// ---------------------------------------------------------------------------

#define XDNA_XRT_ACCESS_MODE 17

// the artifact-coupled argument positions of the PS kernel signature
// (XDNA1_NOTES section 2): scalar, SRAM instr, scalar, then the HOST globals
#define XDNA_ARG_OPCODE 0
#define XDNA_ARG_INSTR  1
#define XDNA_ARG_NINSTR 2
#define XDNA_ARG_FEED   3
#define XDNA_ARG_OUT    4

// the word the kernel can never leave behind: the output BO is stamped with it
// before each submission and the read spins until no word carries it, which is
// the completion rule the shim's early COMPLETED forces
#define XDNA_OUT_STAMP 0x7FFFFFFF

// the instruction stream patches only the HOST globals its shim DMAs use:
// txn2mlir on the artifact's sidecar decodes two blockwrite and two address_patch
// ops, arg_idx 0 and 1. the PS kernel's bo2..bo4 (args 5..7) are dead signature
// slots, not hardware scratchpads, and the verified run left them unbound
// (probe/probe_last_r1.txt: kernel gemm_packed, 284 instruction bytes,
// pos-mismatch count = 0)

// ---------------------------------------------------------------------------
// L4: the lifecycle. the driver drives the NPU through these five
// names. each is a thin forwarder over the facade in
// ggml-xdnawin-shim.h: no handle layout, no engine branch and no argument position
// appears on either side of the seam.
// ---------------------------------------------------------------------------

// open the one persistent device context an artifact needs: the runtime keeps a
// system wide partition table, so a process opens one context (XDNA1_NOTES 6)
inline void * xdna_exec_open(const char * artifact) {
    return xdna_context(artifact);
}

// plan one submission slot bound to a named kernel of the artifact
inline void * xdna_exec_plan(void * ctx, const char * fn) {
    return xdna_run(ctx, fn);
}

// declare the submissions each slot will serve before its queue retires. the
// XDNA1 engine spends them on one counted auto-restart launch instead of one
// launch per submission, so the ring walks without re-arming the command
inline void xdna_exec_arm(void * slot, int iterations) {
    xdna_arm(slot, iterations);
}

// bind the artifact's HOST globals in declaration order (NULL leaves a slot
// unbound) and enqueue: XDNA1 gets the packed feed and the output, XDNA2 gets
// W, X, Y. the shim maps each ordinal to the engine's own argument position
inline int xdna_exec_submit(void * slot, void * a0, void * a1, void * a2) {
    if (!slot) {
        return -1;
    }
    xdna_bind(slot, 0, a0);
    xdna_bind(slot, 1, a1);
    if (a2) {
        xdna_bind(slot, 2, a2);
    }
    return xdna_exec(slot);
}

// block until the slot retired and move size bytes of one of its BOs home. for
// XDNA1 the read is the stamp rule, not COMPLETED alone (XDNA1_NOTES 3)
inline int xdna_exec_read(void * slot, void * bo, void * dst, size_t size) {
    if (!slot || !bo) {
        return -1;
    }
    if (xdna_wait(slot, -1) != 0) {
        return -1;
    }
    xdna_d2h(bo, dst, 0, size);
    return 0;
}

// release a context, a slot or a BO. exiting without this leaves partitions in
// the runtime's system wide table (XDNA1_NOTES 6)
inline void xdna_exec_close(void * h) {
    xdna_free(h);
}

