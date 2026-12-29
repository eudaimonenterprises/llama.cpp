//===- gemm_int8.cc ----------------------------- AIE2 / XDNA1 (npu1) C++ ======//
//
// Single-AIE int8 GEMM for XDNA1 NPUs (Ryzen AI "npu1" = Phoenix / Hawk Point,
// which is the AIE2 instruction set, so Peano targets it).
//
// Computes Y[M,N] = X[M,K] @ W[N,K] with int8 inputs and int32 accumulators.
//
// Quantization is symmetric per tensor, scale = max|t| / 128, so the core only
// ever sees a pure int8 x int8 -> int32 dot product.  Scales stay in the host's
// plan metadata and are never folded into the bytes.
//
// Loop tiling follows the GAMA single-AIE layout: the MMUL micro-op is the
// AIE2 mm128 4x8x8 int8 block, and each pass over the tile grid does a 2x2
// expansion of MMULs (four accumulators) so the vector register file holds
// four partial Y blocks instead of one. Each A tile is reused across the two
// N tiles of its pair, so one X load feeds two MMULs per row block.
//
// The shim DMA delivers the pre-tiled form the MMUL blocks consume; the DDR
// side is plain row-major, so the host only has to quantize, never repack.
//
//===----------------------------------------------------------------------===//

#define NOCPP

#include <stdint.h>
#include <aie_api/aie.hpp>

// Build the scalar reference instead of the MMUL core: -DSCALAR_ON=1
#ifndef SCALAR_ON
#define SCALAR_ON 0
#endif

// Tile the core works on at a time; override with -DDIM_M / -DDIM_K / -DDIM_N.
#ifndef DIM_M
#define DIM_M 64
#endif
#ifndef DIM_K
#define DIM_K 64
#endif
#ifndef DIM_N
#define DIM_N 32
#endif

// MMUL geometry: AIE2 int8 mm128 block.
static constexpr unsigned R = 4;
static constexpr unsigned S = 8;
static constexpr unsigned T = 8;

using MMUL = aie::mmul<R, S, T, int8_t, int8_t, accauto>;

static_assert(DIM_M % (2 * R) == 0, "M must split into even numbers of R blocks");
static_assert(DIM_K % S == 0, "K must split into whole S blocks");
static_assert(DIM_N % (2 * T) == 0, "N must split into even numbers of T blocks");

// Tiles per row of the tile grid.
static constexpr unsigned NT = DIM_N / T; // W and Y tiles in a K-block row
static constexpr unsigned KT = DIM_K / S; // X and W tiles per M/N-block row
static constexpr unsigned MT = DIM_M / R; // X and Y tile rows

static inline void gemm_int8_blocked(const int8_t *__restrict pW,
                                     const int8_t *__restrict pX,
                                     int32_t *__restrict pY) {
#if SCALAR_ON
  // plain scalar reference over the same tiled SRAM layout, used to separate a
  // broken DMA/lock pipeline from a broken MMUL core
  for (unsigned i = 0; i < MT * NT * MMUL::size_C; i++) {
    pY[i] = 0;
  }
  for (unsigned mi = 0; mi < MT; mi++) {
    for (unsigned ni = 0; ni < NT; ni++) {
      for (unsigned kt = 0; kt < KT; kt++) {
        // X tile (mi,kt) and W tile (kt,ni) as delivered by the shim DMA
        const int8_t *pXt = pX + (mi * KT + kt) * MMUL::size_A;
        const int8_t *pWt = pW + (kt * NT + ni) * MMUL::size_B;
        for (unsigned r = 0; r < R; r++) {
          for (unsigned t = 0; t < T; t++) {
            int32_t acc = 0;
            for (unsigned s = 0; s < S; s++) {
              acc += (int32_t)pXt[r * S + s] * (int32_t)pWt[s * T + t];
            }
            pY[(mi * NT + ni) * MMUL::size_C + r * T + t] += acc;
          }
        }
      }
    }
  }
#else
  for (unsigned mi = 0; mi < MT; mi += 2) {
    for (unsigned ni = 0; ni < NT; ni += 2) {
      // X tiles are (mi*KT + kt): re-anchor per column pair, and step the
      // second row block by a whole tile row (KT*size_A), not one tile
      const int8_t *__restrict pX0 = pX + (mi * KT) * MMUL::size_A;
      const int8_t *__restrict pX1 = pX + ((mi + 1) * KT) * MMUL::size_A;
      const int8_t *__restrict pW0 = pW + ni * MMUL::size_B;
      const int8_t *__restrict pW1 = pW0 + MMUL::size_B;

      int32_t *__restrict pY00 = pY + (mi * NT + ni) * MMUL::size_C;
      int32_t *__restrict pY01 = pY00 + MMUL::size_C;
      int32_t *__restrict pY10 = pY + ((mi + 1) * NT + ni) * MMUL::size_C;
      int32_t *__restrict pY11 = pY10 + MMUL::size_C;

      // Owned accumulators: a default-constructed mmul qualifies as zero for
      // its first mac(), so no separate zeroing pass is needed here
      MMUL Y00;
      MMUL Y01;
      MMUL Y10;
      MMUL Y11;

      for (unsigned kt = 0; kt < KT; kt++) {
        aie::vector<int8_t, MMUL::size_A> A0 = aie::load_v<MMUL::size_A>(pX0);
        pX0 += MMUL::size_A;
        aie::vector<int8_t, MMUL::size_A> A1 = aie::load_v<MMUL::size_A>(pX1);
        pX1 += MMUL::size_A;
        aie::vector<int8_t, MMUL::size_B> B0 = aie::load_v<MMUL::size_B>(pW0);
        pW0 += NT * MMUL::size_B;
        aie::vector<int8_t, MMUL::size_B> B1 = aie::load_v<MMUL::size_B>(pW1);
        pW1 += NT * MMUL::size_B;

        Y00.mac(A0, B0);
        Y01.mac(A0, B1);
        Y10.mac(A1, B0);
        Y11.mac(A1, B1);
      }

      aie::store_v(pY00, Y00.template to_vector<int32_t>());
      aie::store_v(pY01, Y01.template to_vector<int32_t>());
      aie::store_v(pY10, Y10.template to_vector<int32_t>());
      aie::store_v(pY11, Y11.template to_vector<int32_t>());
    }
  }
#endif
}

extern "C" void gemm_int8(const int8_t *w, const int8_t *x, int32_t *y) {
  gemm_int8_blocked(w, x, y);
}

// One packed feed: [W tiles][X tiles].  An XDNA1 kernel may issue at most two
// shim DMA transfers, so the two inputs share a transfer and the core walks
// X at the W stride.
extern "C" void gemm_int8_packed(const int8_t *wx, int32_t *y) {
  gemm_int8_blocked(wx, wx + (DIM_N * DIM_K), y);
}

//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
