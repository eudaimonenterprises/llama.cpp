"""Build the packed int8 GEMM artifact for an arbitrary (M, N, K) slot.

Usage: build_gemm_geom.py M N K [out-stem]

Emits src-derived MLIR for one feed [W tiles][X tiles] of K*(N+M) bytes and one
int32 output of M*N words, compiles it with the same aiecc/Peano recipe as
build_design.py, and writes <out-stem>.xclbin plus <out-stem>.xclbin.geom next
to the shipped artifacts so the loader can pick it up without a sidecar edit.
"""

import logging
import os
import sys

import mlir_aie  # noqa: F401  installs the toolchain paths

from aie.utils import config
from aie.utils.compile.utils import compile_cxx_core_function
from aie.utils.compile.utils import compile_mlir_module

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL_BIN = os.path.join(HERE, "ironenv314", "Lib", "site-packages", "mlir_aie", "bin")
XCLBIN_UTIL = os.path.join(TOOL_BIN, "xclbinutil.exe")

M = int(sys.argv[1]) if len(sys.argv) > 1 else 64
N = int(sys.argv[2]) if len(sys.argv) > 2 else 32
K = int(sys.argv[3]) if len(sys.argv) > 3 else 64
STEM = sys.argv[4] if len(sys.argv) > 4 else "gemm-packed-npu1-%dx%dx%d" % (M, N, K)

BUILD = os.path.join(HERE, "b_" + STEM)
LOG = os.path.join(HERE, "b_" + STEM + "_log.txt")

KERNEL_CC = os.path.join(HERE, "src", "gemm_int8.cc")
KERNEL_OBJ = os.path.join(BUILD, "gemm_int8.o")
XCLBIN = os.path.join(HERE, "out", STEM + ".xclbin")
INSTS = os.path.join(BUILD, "insts.bin")

FEED_BYTES = K * (N + M)
FEED_WORDS = FEED_BYTES // 4
OUT_WORDS = M * N
KERNEL_NAME = "gemm_packed"

DESIGN = """
module @xdna_gemm_packed {{
  aie.device(npu1_1col) {{
    func.func private @gemm_int8_packed(
        %wx: memref<{feed}xi8>, %y: memref<{out}xi32>)
      attributes {{link_with = "gemm_int8.o"}}

    %shim_dma = aie.tile(0, 0)
    %core_tile = aie.tile(0, 2)

    aie.objectfifo @inWX(%shim_dma, {{%core_tile}}, 1 : i32)
      : !aie.objectfifo<memref<{feed}xi8>>
    aie.objectfifo @outY(%core_tile, {{%shim_dma}}, 1 : i32)
      : !aie.objectfifo<memref<{out}xi32>>

    %core = aie.core(%core_tile) {{
      %sw = aie.objectfifo.acquire @inWX(Consume, 1)
        : !aie.objectfifosubview<memref<{feed}xi8>>
      %wx = aie.objectfifo.subview.access %sw[0]
        : !aie.objectfifosubview<memref<{feed}xi8>> -> memref<{feed}xi8>
      %sy = aie.objectfifo.acquire @outY(Produce, 1)
        : !aie.objectfifosubview<memref<{out}xi32>>
      %y = aie.objectfifo.subview.access %sy[0]
        : !aie.objectfifosubview<memref<{out}xi32>> -> memref<{out}xi32>
      func.call @gemm_int8_packed(%wx, %y)
        : (memref<{feed}xi8>, memref<{out}xi32>) -> ()
      aie.objectfifo.release @inWX(Consume, 1)
      aie.objectfifo.release @outY(Produce, 1)
      aie.end
    }}

    aie.runtime_sequence(%wx_ddr : memref<{words}xi32>,
                         %y_ddr : memref<{out}xi32>) {{
      aiex.npu.dma_memcpy_nd(
        %wx_ddr[0, 0, 0, 0][1, 1, 1, {words}][0, 0, 0, 1])
        {{id = 0 : i64, metadata = @inWX}} : memref<{words}xi32>
      aiex.npu.dma_memcpy_nd(
        %y_ddr[0, 0, 0, 0][1, 1, 1, {out}][0, 0, 0, 1])
        {{id = 1 : i64, metadata = @outY}} : memref<{out}xi32>
    }}
  }}
}}
""".format(feed=FEED_BYTES, out=OUT_WORDS, words=FEED_WORDS)


def main():
    logging.basicConfig(level=logging.DEBUG, format="%(message)s", filename=LOG, filemode="w")
    os.makedirs(BUILD, exist_ok=True)
    os.makedirs(os.path.dirname(XCLBIN), exist_ok=True)
    os.environ["AIE_XCLBINUTIL"] = XCLBIN_UTIL

    compile_cxx_core_function(
        source_path=KERNEL_CC,
        target_arch="aie2",
        output_path=KERNEL_OBJ,
        include_dirs=[config.cxx_header_path()],
        compile_args=["-DDIM_M=%d" % M, "-DDIM_K=%d" % K, "-DDIM_N=%d" % N],
    )

    compile_mlir_module(
        DESIGN,
        insts_path=INSTS,
        xclbin_path=XCLBIN,
        work_dir=BUILD,
        verbose=True,
        options=["--xclbin-kernel-name=" + KERNEL_NAME, "--xclbin-instance-name=" + KERNEL_NAME],
    )

    import shutil
    shutil.copyfile(INSTS, XCLBIN + ".insts.bin")

    with open(XCLBIN + ".geom", "w", encoding="utf-8") as f:
        f.write("%d %d %d 1 %s\n" % (M, N, K, KERNEL_NAME))

    for path in (XCLBIN, INSTS, KERNEL_OBJ):
        with open(LOG, "a", encoding="utf-8") as f:
            f.write("%s  %d bytes\n" % (path, os.path.getsize(path)))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # surface aiecc/Peano diagnostics into LOG
        with open(LOG, "a", encoding="utf-8") as f:
            f.write("BUILD FAILED: %s\n" % exc)
        raise SystemExit(1)
