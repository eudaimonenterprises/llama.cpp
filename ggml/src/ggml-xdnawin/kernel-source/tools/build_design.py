"""Build a standalone XDNA1 artifact from src/<design>.mlir.

Usage: build_design.py <design-stem> <build-dir> <kernel-name> [cc-stem] [obj-name]
Uses src/<design-stem>.mlir and src/<cc-stem or design-stem>.cc.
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

stem = sys.argv[1] if len(sys.argv) > 1 else "test_wyq"
bdir = sys.argv[2] if len(sys.argv) > 2 else stem
kname = sys.argv[3] if len(sys.argv) > 3 else stem
cc_stem = sys.argv[4] if len(sys.argv) > 4 else stem
obj_name = sys.argv[5] if len(sys.argv) > 5 else stem + ".o"

BUILD = os.path.join(HERE, bdir)
LOG = os.path.join(HERE, bdir + "_log.txt")

CARGS = []
if os.environ.get("GEMM_SCALAR") == "1":
    CARGS = ["-DSCALAR_ON=1"]
KERNEL_CC = os.path.join(HERE, "src", cc_stem + ".cc")
DESIGN_MLIR = os.path.join(HERE, "src", stem + ".mlir")
KERNEL_OBJ = os.path.join(BUILD, obj_name)
XCLBIN = os.path.join(BUILD, stem + ".xclbin")
INSTS = os.path.join(BUILD, "insts_" + stem + ".bin")


def main():
    logging.basicConfig(level=logging.DEBUG, format="%(message)s", filename=LOG, filemode="w")
    os.makedirs(BUILD, exist_ok=True)
    os.environ["AIE_XCLBINUTIL"] = XCLBIN_UTIL

    compile_cxx_core_function(
        source_path=KERNEL_CC,
        target_arch="aie2",
        output_path=KERNEL_OBJ,
        include_dirs=[config.cxx_header_path()],
        compile_args=CARGS,
    )

    with open(DESIGN_MLIR, "r", encoding="utf-8") as f:
        mlir_text = f.read()

    compile_mlir_module(
        mlir_text,
        insts_path=INSTS,
        xclbin_path=XCLBIN,
        work_dir=BUILD,
        verbose=True,
        options=["--xclbin-kernel-name=" + kname, "--xclbin-instance-name=" + kname],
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
