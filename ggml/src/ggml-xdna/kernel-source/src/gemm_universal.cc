//===- gemm_universal.cc ---------------------- AIE2 / XDNA1 (npu1) C++ ======//
//
// Universal multi-quant -> FP32 core on top of the untouched int8 engine.
//
// Reads one fixed 6416-byte packet:
//   [16 B header][256 B scales][6144 B payload]
//   header: u8 format_id, u8 n_block_scales, u16 k_base, f32 global_scale,
//           u8 reserved[8]
//   scales: 64 x f32 deferred block scales (32 outputs per scale)
//   payload: [W packed/raw bytes zero-padded to 2048 B][X int8 4096 B]
//
// Sub-byte W formats are unpacked on-core into a 2048 B int8 staging buffer,
// the untouched gemm_int8_packed (linked from gemm_int8.o) runs the native
// int8 x int8 -> int32 MMA over [W staging][X], then deferred FP32 block
// scaling maps y_i32[0..2047] to y_fp32[0..2047]:
//   y_fp32[i] = (float)y_i32[i] * block_scale[i / 32] * global_scale
//
// One staging buffer, one MMA loop (inside the untouched subroutine), so the
// core stays inside the 16 KB PM / 64 KB DM ceilings.
//
//===----------------------------------------------------------------------===//

#include <stdint.h>

// The untouched int8 engine (black box, linked from gemm_int8.o).
extern "C" void gemm_int8_packed(const int8_t *__restrict wx,
                                 int32_t *__restrict y);

#ifndef DIM_M
#define DIM_M 64
#endif
#ifndef DIM_N
#define DIM_N 32
#endif
#ifndef DIM_K
#define DIM_K 64
#endif

#define W_BYTES (DIM_N * DIM_K)              // 2048
#define X_BYTES (DIM_M * DIM_K)              // 4096
#define WX_BYTES (W_BYTES + X_BYTES)         // 6144
#define OUT_WORDS (DIM_M * DIM_N)            // 2048
#define PKT_BYTES (16 + 256 + WX_BYTES)      // 6416

static int8_t staging_wx[WX_BYTES] __attribute__((aligned(64)));

// E2M1 codes scaled x2 into int8: code 0..7 positive, 8..15 negative mirror.
static const int8_t e2m1_lut[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

static void do_packet(const int8_t *__restrict packet,
                      float *__restrict y) {
  const uint8_t fmt = (uint8_t)packet[0];
  const float gscale = *(const float *)(packet + 8);
  const int8_t *pay = packet + 272;  // header 16 + scales 256

  // X always lands in the staging payload tail.
  int8_t *xs = staging_wx + W_BYTES;
  for (unsigned i = 0; i < X_BYTES; ++i) {
    xs[i] = pay[W_BYTES + i];
  }

  int8_t *ws = staging_wx;
  if (fmt == 0) {
    // int8 / Q8_0 / W8A8 / Q6_K / load-time repacked: direct copy.
    for (unsigned i = 0; i < W_BYTES; ++i) {
      ws[i] = pay[i];
    }
  } else if (fmt == 1) {
    // 4-bit nibbles (Q4_0/Q4_K/AWQ/GPTQ): lo then hi, offset-8.
    for (unsigned i = 0; i < W_BYTES / 2; ++i) {
      const uint8_t b = (uint8_t)pay[i];
      ws[2 * i] = (int8_t)(b & 0xF) - 8;
      ws[2 * i + 1] = (int8_t)(b >> 4) - 8;
    }
  } else if (fmt == 2) {
    // E2M1 nibbles (MXFP4/NVFP4): 16-entry LUT, no BF16 reconstruction.
    for (unsigned i = 0; i < W_BYTES / 2; ++i) {
      const uint8_t b = (uint8_t)pay[i];
      ws[2 * i] = e2m1_lut[b & 0xF];
      ws[2 * i + 1] = e2m1_lut[b >> 4];
    }
  } else {
    // 2-bit weights (Q2_K/Q3_K low bits): 4 per byte, offset-1.
    for (unsigned i = 0; i < W_BYTES / 4; ++i) {
      const uint8_t b = (uint8_t)pay[i];
      ws[4 * i] = (int8_t)(b & 3) - 1;
      ws[4 * i + 1] = (int8_t)((b >> 2) & 3) - 1;
      ws[4 * i + 2] = (int8_t)((b >> 4) & 3) - 1;
      ws[4 * i + 3] = (int8_t)((b >> 6) & 3) - 1;
    }
  }

  // MMA writes int32 straight into the 2048-word output buffer (same 4-byte
  // element as f32), then the deferred scale converts it in place.
  gemm_int8_packed(staging_wx, (int32_t *)y);

  // Deferred FP32 block scaling: 64 scales x 32 outputs.
  const float *scales = (const float *)(packet + 16);
  for (unsigned i = 0; i < OUT_WORDS; ++i) {
    y[i] = (float)((int32_t *)y)[i] * scales[i / 32] * gscale;
  }
}

extern "C" void gemm_universal_packed(const int8_t *__restrict packet,
                                      float *__restrict y) {
  do_packet(packet, y);
}

extern "C" void gemm_universal_packed_acc(const int8_t *__restrict packet,
                                          const float *__restrict yin,
                                          float *__restrict y) {
  do_packet(packet, y);
  for (unsigned i = 0; i < OUT_WORDS; ++i) {
    y[i] += yin[i];
  }
}

//===----------------------------------------------------------------------===//
