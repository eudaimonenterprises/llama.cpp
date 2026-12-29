"""Build the reference passthrough artifact (tiny_ref) for XDNA1.

Same toolchain path as build_xclbin.py but with mlir-aie's own tiny design:
one core copying 9x128 bytes, two shim DMAs and an explicit npu.sync. Used to
separate a broken design from a broken host-runtime argument path.
"""

import logging
import os

import mlir_aie  # noqa: F401  installs the toolchain paths

from aie.utils import config
from aie.utils.compile.utils import compile_cxx_core_function
from aie.utils.compile.utils import compile_mlir_module

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build2")
LOG = os.path.join(HERE, "build2_log.txt")
KERNEL_CC = os.path.join(
    HERE, "ironenv314", "Lib", "site-packages", "mlir_aie", "include",
    "aie_kernels", "generic", "passThrough.cc"
)
DESIGN_MLIR = os.path.join(HERE, "src", "tiny_ref.mlir")
KERNEL_OBJ = os.path.join(BUILD, "passThrough.cc.o")
XCLBIN = os.path.join(BUILD, "tiny.xclbin")
INSTS = os.path.join(BUILD, "insts_tiny_ref.bin")
TOOL_BIN = os.path.join(HERE, "ironenv314", "Lib", "site-packages", "mlir_aie", "bin")
XCLBIN_UTIL = os.path.join(TOOL_BIN, "xclbinutil.exe")

KERNEL_NAME = "tiny_pass"


def main():
    logging.basicConfig(level=logging.DEBUG, format="%(message)s", filename=LOG, filemode="w")
    os.makedirs(BUILD, exist_ok=True)
    os.environ["AIE_XCLBINUTIL"] = XCLBIN_UTIL

    compile_cxx_core_function(
        source_path=KERNEL_CC,
        target_arch="aie2",
        output_path=KERNEL_OBJ,
        include_dirs=[config.cxx_header_path()],
        compile_args=["-DBIT_WIDTH=8"],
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
