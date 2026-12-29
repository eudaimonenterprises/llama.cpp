//===- test_wys.cc ----------------------------- AIE2 / XDNA1 (npu1) C++ ======//
//
// Copy the int8 tile stream the shim DMA delivers into the int32 output the
// shim S2MM drains, and read one byte of the second input so that fifo is
// really consumed.  Used to test the three-DMA topology with a core that
// cannot fault.
//
//===----------------------------------------------------------------------===//

#define NOCPP

#include <stdint.h>

extern "C" void copyw3(const int8_t *w, const int8_t *x, int32_t *y) {
  for (int i = 0; i < 2048; ++i) {
    y[i] = (int32_t) w[i] + (int32_t) x[i];
  }
}
