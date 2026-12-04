//===- test_wy.cc ------------------------------ AIE2 / XDNA1 (npu1) C++ ======//
//
// Copy the int8 tile stream the shim DMA delivers into the int32 output the
// shim S2MM drains.  Used to test one MM2S + one S2MM with the same 4D configs
// the GEMM design uses, with a core that cannot fault.
//
//===----------------------------------------------------------------------===//

#define NOCPP

#include <stdint.h>

extern "C" void copyw(const int8_t *w, int32_t *y) {
  for (int i = 0; i < 2048; ++i) {
    y[i] = (int32_t) w[i];
  }
}
