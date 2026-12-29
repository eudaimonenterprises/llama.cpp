//===- test_fill.cc --------------------------- AIE2 / XDNA1 (npu1) C++ ======//
//
// No math at all: writes its own SRAM index into every output word.  If the
// host sees y[i] == i+1 everywhere, the shim DMA pair and the lock handshake
// are sound and any wrong GEMM value is core arithmetic or pointer walking.
//
//===----------------------------------------------------------------------===//

#define NOCPP

#include <stdint.h>

extern "C" void fill_idx(const int8_t *wx, int32_t *y) {
  for (int i = 0; i < 2048; ++i) {
    y[i] = i + 1;
  }
}
