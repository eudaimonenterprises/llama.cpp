"""Compile the unified multi-format ingestion artifact.

Usage: build_unified.py [M] [N] [K] [out-stem]

M is the tokens one command owns, N the destination features it owns and K the
reduction depth it owns.  The defaults match ingest_multi.cc, and the feed the
MLIR declares is sized from them, so the host's packet and the core's lanes
come from one place.

The recipe is the one build_design.py and build_gemm_geom.py already proved on
this machine: aiecc with Peano for the core, then the MLIR module for the
shim/fifos, xclbinutil for the container.  Three files are emitted next to the
shipped artifacts and the host loads them once at startup:

  <stem>.xclbin          the device image, loaded exactly once per process
  <stem>.xclbin.geom     the geometry manifest the loader reads for slots
  <stem>.xclbin.insts.bin the PS kernel instruction stream the loader binds

A fourth file, <stem>.xclbin.build, records the invocation that produced them:
the tool paths, the flags, the outputs and their sizes.  It is what lets a
reviewer tell which artifact is in the tree without rebuilding it.
"""

import hashlib
import logging
import os
import sys
import time

import mlir_aie  # noqa: F401  installs the toolchain paths

from aie.utils import config
from aie.utils.compile.utils import compile_cxx_core_function
from aie.utils.compile.utils import compile_mlir_module

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL_BIN = os.path.join(HERE, "ironenv314", "Lib", "site-packages", "mlir_aie", "bin")
XCLBIN_UTIL = os.path.join(TOOL_BIN, "xclbinutil.exe")
PEANO = os.path.join(HERE, "ironenv314", "Lib", "site-packages", "llvm-aie")

M = int(sys.argv[1]) if len(sys.argv) > 1 else 8      # tokens per command
N = int(sys.argv[2]) if len(sys.argv) > 2 else 16     # features per command
K = int(sys.argv[3]) if len(sys.argv) > 3 else 256    # reduction per command
STEM = sys.argv[4] if len(sys.argv) > 4 else "unified-multi-npu1-%dx%dx%d" % (M, N, K)

BUILD = os.path.join(HERE, "b_" + STEM)
LOG = os.path.join(HERE, "b_" + STEM + "_log.txt")

KERNEL_CC = os.path.join(HERE, "src", sys.argv[5] if len(sys.argv) > 5 else "ingest_multi.cc")
OPT = sys.argv[6] if len(sys.argv) > 6 else "-Os"
assert OPT in ("-Os", "-O1", "-O2"), "-O0 overflows AIE2 program memory"
KERNEL_MLIR = os.path.join(HERE, "src", "ingest_multi.mlir")
KERNEL_OBJ = os.path.join(BUILD, "ingest_multi.o")
XCLBIN = os.path.join(HERE, "out", STEM + ".xclbin")
INSTS = os.path.join(BUILD, "insts.bin")
KERNEL_NAME = "ingest_multi"

HEAD_WORDS = 16
# the widest container of the six families is Q8_0: two scale bytes per 32
# value block, so the row pitch the packet carries is the same for every slot
W_PITCH = (K // 32) * 34
FEED_BYTES = (
    HEAD_WORDS * 4
    + N * W_PITCH          # the weight rows, container bytes as they stand
    + M * K                # the batch's u8 activation grid
    + M * 4                # one activation scale per token
    + M * (K // 32) * 4    # one byte sum per token per sub block
)
if FEED_BYTES % 4:
    FEED_BYTES += 4 - FEED_BYTES % 4   # the shim DMA moves whole words
FEED_WORDS = FEED_BYTES // 4
OUT_WORDS = M * N


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def note(path, label):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write("%s  %d bytes  %s\n" % (path, os.path.getsize(path), label))


def main():
    logging.basicConfig(level=logging.DEBUG, format="%(message)s", filename=LOG, filemode="w")
    os.makedirs(BUILD, exist_ok=True)
    os.makedirs(os.path.dirname(XCLBIN), exist_ok=True)
    os.environ["AIE_XCLBINUTIL"] = XCLBIN_UTIL

    design = (
        open(KERNEL_MLIR, encoding="utf-8").read()
        .replace("@FEED_BYTES@", str(FEED_BYTES))
        .replace("@FEED_WORDS@", str(FEED_WORDS))
        .replace("@OUT_WORDS@", str(OUT_WORDS))
    )

    compile_cxx_core_function(
        source_path=KERNEL_CC,
        target_arch="aie2",
        output_path=KERNEL_OBJ,
        include_dirs=[config.cxx_header_path()],
        compile_args=[
            OPT,
            "-DDIM_T=%d" % M,
            "-DDIM_N=%d" % N,
            "-DDIM_K=%d" % K,
            "-DDIM_FEED=%d" % FEED_BYTES,
        ] + sys.argv[7:],
    )

    compile_mlir_module(
        design,
        insts_path=INSTS,
        xclbin_path=XCLBIN,
        work_dir=BUILD,
        verbose=True,
        options=["--xclbin-kernel-name=" + KERNEL_NAME,
                 "--xclbin-instance-name=" + KERNEL_NAME],
    )

    import shutil

    shutil.copyfile(INSTS, XCLBIN + ".insts.bin")

    # one slot per geometry: the loader reads these lines and plans one kernel
    # slot for each, so the host never has to guess what the artifact can run
    with open(XCLBIN + ".geom", "w", encoding="utf-8") as f:
        f.write("%d %d %d 1 %s\n" % (M, N, K, KERNEL_NAME))

    for path in (XCLBIN, INSTS, KERNEL_OBJ):
        note(path, "artifact")

    with open(XCLBIN + ".build", "w", encoding="utf-8") as f:
        f.write("toolchain mlir_aie=%s llvm-aie=%s\n" % (
            mlir_aie.__version__ if hasattr(mlir_aie, "__version__") else "n/a",
            os.path.basename(PEANO),
        ))
        f.write("compiler %s\n" % os.path.join(TOOL_BIN, "aiecc.exe"))
        f.write("flags %s -DDIM_M=%d -DDIM_N=%d -DDIM_K=%d -DDIM_FEED=%d\n" % (
            OPT, M, N, K, FEED_BYTES))
        f.write("device npu1\n")
        f.write("kernel %s\n" % KERNEL_NAME)
        f.write("feed_bytes %d out_words %d\n" % (FEED_BYTES, OUT_WORDS))
        f.write("built %s\n" % time.strftime("%Y-%m-%dT%H:%M:%S"))
        for path in (XCLBIN, XCLBIN + ".geom", XCLBIN + ".insts.bin"):
            f.write("%s  %d  %s\n" % (os.path.basename(path), os.path.getsize(path), sha256_of(path)))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # surface aiecc/Peano diagnostics into LOG
        with open(LOG, "a", encoding="utf-8") as f:
            f.write("BUILD FAILED: %s\n" % exc)
        raise SystemExit(1)
