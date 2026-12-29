//===- gemm_universal.cc ---------------------- AIE2 / XDNA1 (npu1) C++ ======//
//
// Universal multi-quant -> FP32 core, K-split rows x compile-time K_PACK.
//
// Reads one fixed packet (geom K = KSLICE x KPACK):
//   [16 B header][KPACK x 256 B scales][KPACK x (W + X) payload]
//   header: u8 format_id, u8 n_block_scales, u16 k_base, f32 global_scale,
//           u8 reserved[8]
//   scales: 64 x f32 deferred block scales per slice (32 outputs per scale)
//   payload per slice: [W tile-packed 2048 B][X tile-packed per row quarter 4096 B]
//
// Compute row KS (0..3) owns the KS-th quarter of each slice's K (SUB_K=16).
// The chain ct0 -> ct1 -> ct2 -> ct3 sums the four partials, so every core
// does useful work and the host folds no 4x into the deferred scales.
//
// One staging buffer per row quarter, one MMA call per slice (the engine
// linked from gemm_int8.o compiled at DIM_K = SUB_K), so the core stays
// inside the 16 KB PM / 64 KB DM ceilings.
//
//===----------------------------------------------------------------------===//

#include <stdint.h>

// The untouched int8 engine (black box, linked from gemm_int8.o, compiled
// with DIM_K = SUB_K).
extern "C" void gemm_int8_packed(const int8_t *__restrict wx,
                                 int32_t *__restrict y);

#ifndef DIM_M
#define DIM_M 64
#endif
#ifndef DIM_N
#define DIM_N 32
#endif
#ifndef DIM_K
#define DIM_K 128
#endif
#ifndef KSLICE
#define KSLICE 64
#endif
#ifndef KPACK
#define KPACK 2
#endif
#ifndef KSPLIT
#define KSPLIT 4
#endif

#define SLICE_W_BYTES (DIM_N * KSLICE)          // 2048
#define SLICE_X_BYTES (DIM_M * KSLICE)          // 4096
#define SUB_K (KSLICE / KSPLIT)                 // 16
#define WQ_BYTES (DIM_N * SUB_K)                // 512
#define XQ_BYTES (DIM_M * SUB_K)                // 1024
#define OUT_WORDS (DIM_M * DIM_N)               // 2048
#define PKT_BYTES (16 + KPACK * (256 + SLICE_W_BYTES + SLICE_X_BYTES))

static int8_t staging_q[WQ_BYTES + XQ_BYTES] __attribute__((aligned(64)));
static int32_t acc_i32[OUT_WORDS] __attribute__((aligned(64)));

// E2M1 codes scaled x2 into int8: code 0..7 positive, 8..15 negative mirror.
static const int8_t e2m1_lut[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// Shared body for all four chain rows: row KS's quarter of every slice.
// ks is only an address offset, so the slice loop stays compile-time and the
// engine keeps its proven inner loops (the NOTES #35 pattern: one shared
// body, per-lane entry points).
static void do_row(const int8_t *__restrict packet, const float *__restrict yin,
                   float *__restrict y, const unsigned ks) {
  const uint8_t fmt = (uint8_t)packet[0];
  const float gscale = *(const float *)(packet + 8);
  const int8_t *pay0 = packet + 16 + KPACK * 256;

  // seed the output: row 0 starts cold, rows 1..3 seed from the hop
  for (unsigned i = 0; i < OUT_WORDS; ++i) {
    y[i] = yin ? yin[i] : 0.0f;
  }

  for (unsigned s = 0; s < KPACK; ++s) {
    const int8_t *pay = pay0 + s * (SLICE_W_BYTES + SLICE_X_BYTES);
    const int8_t *ws_in = pay + ks * WQ_BYTES;
    const int8_t *xs_in = pay + SLICE_W_BYTES + ks * XQ_BYTES;

    int8_t *ws = staging_q;
    if (fmt == 0) {
      // int8 / Q8_0 / W8A8 / Q6_K / load-time repacked: direct copy.
      for (unsigned i = 0; i < WQ_BYTES; ++i) {
        ws[i] = ws_in[i];
      }
    } else if (fmt == 1) {
      // 4-bit nibbles (Q4_0/Q4_K/AWQ/GPTQ): lo then hi, offset-8.
      for (unsigned i = 0; i < WQ_BYTES / 2; ++i) {
        const uint8_t b = (uint8_t)ws_in[i];
        ws[2 * i] = (int8_t)(b & 0xF) - 8;
        ws[2 * i + 1] = (int8_t)(b >> 4) - 8;
      }
    } else if (fmt == 2) {
      // E2M1 nibbles (MXFP4/NVFP4): 16-entry LUT, no BF16 reconstruction.
      for (unsigned i = 0; i < WQ_BYTES / 2; ++i) {
        const uint8_t b = (uint8_t)ws_in[i];
        ws[2 * i] = e2m1_lut[b & 0xF];
        ws[2 * i + 1] = e2m1_lut[b >> 4];
      }
    } else {
      // 2-bit weights (Q2_K/Q3_K low bits): 4 per byte, offset-1.
      for (unsigned i = 0; i < WQ_BYTES / 4; ++i) {
        const uint8_t b = (uint8_t)ws_in[i];
        ws[4 * i] = (int8_t)(b & 3) - 1;
        ws[4 * i + 1] = (int8_t)((b >> 2) & 3) - 1;
        ws[4 * i + 2] = (int8_t)((b >> 4) & 3) - 1;
        ws[4 * i + 3] = (int8_t)((b >> 6) & 3) - 1;
      }
    }

    // X is already tile-packed per row quarter: one contiguous copy.
    int8_t *xs = staging_q + WQ_BYTES;
    for (unsigned i = 0; i < XQ_BYTES; ++i) {
      xs[i] = xs_in[i];
    }

    // MMA writes int32 straight into the scratch, then the deferred scale
    // converts it into the running f32 output.
    gemm_int8_packed(staging_q, acc_i32);

    // Deferred FP32 block scaling: 64 scales per slice, indexed by
    // (token_band mi = 0..15, output_band ni_l = 0..3), each covering
    // 4 tokens x 8 outputs. The nested loop hoists the scale product
    // outside the 8-wide inner loop for vectorization.
    const float *scales = (const float *)(packet + 16 + s * 256);
    for (unsigned mi = 0; mi < 16; ++mi) {
      for (unsigned r = 0; r < 4; ++r) {
        for (unsigned ni_l = 0; ni_l < 4; ++ni_l) {
          const float s_tile = scales[mi * 4 + ni_l] * gscale;
          for (unsigned c = 0; c < 8; ++c) {
            const unsigned i = (mi * 4 + ni_l) * 32 + r * 8 + c;
            y[i] += (float)acc_i32[i] * s_tile;
          }
        }
      }
    }
  }
}

// Per-lane entry points: the MLIR cores pick their lane by name, ks is
// compile-time per entry.
extern "C" void gemm_universal_packed_k0(const int8_t *__restrict packet,
                                         float *__restrict y) {
  do_row(packet, 0, y, 0);
}

extern "C" void gemm_universal_packed_acc_k1(const int8_t *__restrict packet,
                                             const float *__restrict yin,
                                             float *__restrict y) {
  do_row(packet, yin, y, 1);
}

extern "C" void gemm_universal_packed_acc_k2(const int8_t *__restrict packet,
                                             const float *__restrict yin,
                                             float *__restrict y) {
  do_row(packet, yin, y, 2);
}

extern "C" void gemm_universal_packed_acc_k3(const int8_t *__restrict packet,
                                             const float *__restrict yin,
                                             float *__restrict y) {
  do_row(packet, yin, y, 3);
}

//===----------------------------------------------------------------------===//
