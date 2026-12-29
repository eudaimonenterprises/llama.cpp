"""Build the standalone XDNA1 (.xclbin) artifact for the int8 GEMM kernel.

Runs the open-source mlir-aie toolchain that was pip-installed into the
Python 3.14 venv: Peano (llvm-aie) compiles the C++ core, aiecc (mlir_aie)
lowers the AIE design and packages the xclbin plus the NPU instruction
stream.
"""

import logging
import os

import mlir_aie  # noqa: F401  installs the toolchain paths

from aie.utils import config
from aie.utils.compile.utils import compile_cxx_core_function
from aie.utils.compile.utils import compile_mlir_module

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build")
LOG = os.path.join(HERE, "build_log.txt")
KERNEL_CC = os.path.join(HERE, "src", "gemm_int8.cc")
DESIGN_MLIR = os.path.join(HERE, "src", "gemm_int8.mlir")
KERNEL_OBJ = os.path.join(BUILD, "gemm_int8.o")
XCLBIN = os.path.join(BUILD, "aie.xclbin")
INSTS = os.path.join(BUILD, "insts_npu1_1col_gemm_int8.bin")
# The mlir_aie wheel ships aiecc/bootgen but no xclbinutil; use the in-tree
# hrx-xclbinutil (Boost-free, NPU-minimal) built from mlir-aie's third_party.
# This wheel's aiecc predates --xclbinutil-path / AIE_XCLBINUTIL, so it finds
# the tool only by PATH and by its own bin dir: install the built exe as
# xclbinutil.exe next to aiecc.exe and put that dir on PATH.
TOOL_BIN = os.path.join(HERE, "ironenv314", "Lib", "site-packages", "mlir_aie", "bin")
XCLBIN_UTIL = os.path.join(TOOL_BIN, "xclbinutil.exe")

DIM_ARGS = ["-DDIM_M=64", "-DDIM_K=64", "-DDIM_N=32"]
if os.environ.get("GEMM_SCALAR") == "1":
    DIM_ARGS = DIM_ARGS + ["-DSCALAR_ON=1"]

# The kernel name carries its extents: the loader reads the geometry off it, so
# an artifact needs no sidecar to describe its shape.
KERNEL_NAME = "gemm_int8_64_32_64"


def main():
    logging.basicConfig(level=logging.DEBUG, format="%(message)s", filename=LOG, filemode="w")
    os.makedirs(BUILD, exist_ok=True)
    os.environ["AIE_XCLBINUTIL"] = XCLBIN_UTIL

    compile_cxx_core_function(
        source_path=KERNEL_CC,
        target_arch="aie2",
        output_path=KERNEL_OBJ,
        include_dirs=[config.cxx_header_path()],
        compile_args=DIM_ARGS,
    )

    with open(DESIGN_MLIR, "r", encoding="utf-8") as f:
        mlir_text = f.read()

    compile_mlir_module(
        mlir_text,
        insts_path=INSTS,
        xclbin_path=XCLBIN,
        work_dir=BUILD,
        verbose=True,
        options=["--xclbin-kernel-name=" + KERNEL_NAME, "--xclbin-instance-name=" + KERNEL_NAME],
    )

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
