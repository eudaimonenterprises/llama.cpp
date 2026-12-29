"""Native host check of src/gemm_universal.cc math (offline, no hardware).

Links the real gemm_universal.cc against a scalar stub for the untouched
gemm_int8_packed (same [W 2048][X 4096] packed contract, dot per output word)
and checks the packet contract end to end for fmt 0..3:
  fmt 0: W=1 int8      -> dot 64v
  fmt 1: nibble 9      -> +1  -> dot 64v
  fmt 2: E2M1 nibble 2  -> +2  -> dot 128v
  fmt 3: 2-bit 2        -> +1  -> dot 64v
scales[j] = j+1, gscale = 1.0 -> y[i] = dot * (i/32 + 1).

usage: _uni_math.py [clang-cl]
"""
import subprocess
import os
import tempfile

TOOLS = os.path.dirname(os.path.abspath(__file__))
KERNEL = os.path.dirname(TOOLS)
CC = os.path.join(KERNEL, "src", "gemm_universal.cc")

TEST = r"""
#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

extern "C" void gemm_universal_packed(const int8_t *packet, float *y);
extern "C" void gemm_universal_packed_acc(const int8_t *packet, const float *yin, float *y);

// scalar stub honoring the packed contract: dot = sum_k W[k]*X[k] into every
// output word (the real MMUL engine is a black box here)
extern "C" void gemm_int8_packed(const int8_t *wx, int32_t *y) {
  int dot = 0;
  for (int k = 0; k < 64; ++k) dot += (int)wx[k] * (int)wx[2048 + k];
  for (int i = 0; i < 2048; ++i) y[i] = dot;
}

int main(void) {
  static int8_t pkt[6416];
  static float y[2048], yin[2048];
  int fails = 0;
  for (int fmt = 0; fmt < 4; ++fmt) {
    for (int v = 1; v <= 4; ++v) {
      memset(pkt, 0, sizeof(pkt));
      pkt[0] = (int8_t)fmt; pkt[1] = 64;
      pkt[4] = 0; pkt[5] = 0;
      float g = 1.0f;
      memcpy(pkt + 8, &g, 4);
      for (int j = 0; j < 64; ++j) {
        float s = (float)(j + 1);
        memcpy(pkt + 16 + 4 * j, &s, 4);
      }
      int8_t *pay = pkt + 272;
      int want_dot;
      if (fmt == 0) { memset(pay, 1, 2048); want_dot = 64 * v; }
      else if (fmt == 1) { memset(pay, 0x99, 1024); want_dot = 64 * v; }
      else if (fmt == 2) { memset(pay, 0x22, 1024); want_dot = 128 * v; }
      else { memset(pay, 0xAA, 512); want_dot = 64 * v; }
      memset(pay + 2048, (int8_t)v, 4096);
      gemm_universal_packed(pkt, y);
      for (int i = 0; i < 2048; ++i) {
        float want = (float)(want_dot * (i / 32 + 1));
        if (y[i] != want) { fails++; printf("FMT0 fmt=%d v=%d i=%d got=%g want=%g\n", fmt, v, i, y[i], want); break; }
      }
      for (int i = 0; i < 2048; ++i) yin[i] = 1.0f;
      gemm_universal_packed_acc(pkt, yin, y);
      for (int i = 0; i < 2048; ++i) {
        float want = (float)(want_dot * (i / 32 + 1)) + 1.0f;
        if (y[i] != want) { fails++; break; }
      }
    }
  }
  printf("native math fails: %d\n", fails);
  return fails ? 1 : 0;
}
"""

src = os.path.join(TOOLS, "_uni_math.cc")
open(src, "w", encoding="utf-8").write(TEST)
exe = os.path.join(TOOLS, "_uni_math.exe")
r = subprocess.run(["clang-cl", "/nologo", "/std:c++17", "/MD", "/EHsc",
                    src, CC, "/Fe:" + exe], capture_output=True, text=True)
if r.returncode != 0:
    print("COMPILE FAIL:", (r.stderr or r.stdout)[:600])
else:
    run = subprocess.run([exe], capture_output=True, text=True)
    print("native math:", run.stdout.strip() or run.stderr[:400])
