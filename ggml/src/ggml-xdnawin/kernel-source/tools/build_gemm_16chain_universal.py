"""Build the universal multi-quant -> FP32 16-core artifact: 4 cols x 4 compute
rows (0..3, 2..5) on aie.device(npu1), exact proven 16chain topology with a
fixed K_PACK-slice packet feed and FP32 hop/out FIFOs.

Usage: build_gemm_16chain_universal.py M N K KPACK KSPLIT [out-stem]
       (K is one packet slice; the geom K word is K * KPACK)

Per column c, exactly 1 feed + 1 out DMA channel on the shim (sec 98 budget):

  @inWX_c{c}  shim(c,0) -> {ct0..ct3} multicast, one 16 + KPACK*(256 + WX)
              byte packet, feed FIFO depth 1 (one in-flight packet per
              consumer: the 1-in -> 1-pass -> 1-out heartbeat)
  @hop1/2/3_c{c} ct0->ct1->ct2->ct3, 2048 f32, depth 2
  @outY_c{c}  ct3 -> shim(c,0), 2048 f32, depth 2

Row r consumes the r-th quarter of each slice's K (SUB_K = K / KSPLIT) and
the chain sums the KSPLIT partials, so every core does useful work and the
host folds no 4x into the deferred scales.

Cores call the universal entry points which unpack sub-byte W on-core into
the one row-quarter staging buffer, call the untouched gemm_int8_packed
(linked from gemm_int8.o compiled at DIM_K = SUB_K as a black box), apply
per-slice deferred FP32 block scaling, and (rows 1..3) add the incoming hop
FP32.

Packet (16 + KPACK*(256 + WX) B): [16 B header][KPACK x 256 B scales][KPACK
x (W + X) payload]. Payload W is tile-packed for the full slice (row
quarters are contiguous by construction); payload X is tile-packed per row
quarter so each core's copy is one contiguous run.
Feed DMA per column c reads slice c at word offset c * PKT_WORDS.

Host ABI: args 0..2 opcode/instr/ninstr, arg3 feed (COLS x PKT_WORDS words),
args 4..7 four 2048-word f32 out BOs, dma_wait ONLY on @outY_c0..3.
"""

import logging
import os
import sys

import mlir_aie  # noqa: F401  installs the toolchain paths

from aie.utils import config
from aie.utils.compile.utils import compile_cxx_core_function
from aie.utils.compile.utils import compile_mlir_module

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")
if not os.path.isdir(SRC):
    SRC = os.path.join(HERE, "..", "src")
TOOL_BIN = os.path.join(HERE, "ironenv314", "Lib", "site-packages", "mlir_aie", "bin")
XCLBIN_UTIL = os.path.join(TOOL_BIN, "xclbinutil.exe")

M = int(sys.argv[1]) if len(sys.argv) > 1 else 64
N = int(sys.argv[2]) if len(sys.argv) > 2 else 32
K = int(sys.argv[3]) if len(sys.argv) > 3 else 64          # slice K
KPACK = int(sys.argv[4]) if len(sys.argv) > 4 else 2
KSPLIT = int(sys.argv[5]) if len(sys.argv) > 5 else 4
STEM = sys.argv[6] if len(sys.argv) > 6 else "xdna1_16chain_universal_fp32"
# inWX FIFO depth: 2 is the proven fixed76 value; one-shot mode only keeps one
# launch in flight per column, so depth=1 frees the second packet buffer's SRAM
DEPTH = int(os.environ.get("GGML_XDNA_INWX_DEPTH", "2"))
# KTILES: consecutive K-slice packets one launch streams per column through the
# depth-2 inWX FIFO; 1 reproduces the proven fixed76 single-packet launch
KTILES = int(os.environ.get("GGML_XDNA_KTILES", "1"))

SUB_K = K // KSPLIT
DIM_K = K * KPACK

BUILD = os.path.join(HERE, "b_" + STEM)
LOG = os.path.join(HERE, "b_" + STEM + "_log.txt")

KERNEL_CC = os.path.join(SRC, "gemm_universal.cc")
ENGINE_CC = os.path.join(SRC, "gemm_int8.cc")   # read-only, recompiled here
KERNEL_OBJ = os.path.join(BUILD, "gemm_universal.o")
ALL_OBJ = os.path.join(BUILD, "gemm_all.o")
LD_LLD = os.path.join(HERE, "ironenv314", "Lib", "site-packages", "llvm-aie", "bin", "ld.lld.exe")
ENGINE_OBJ = os.path.join(BUILD, "gemm_int8.o")
XCLBIN = os.path.join(HERE, "out", STEM + ".xclbin")
INSTS = os.path.join(BUILD, "insts.bin")

W_BYTES = K * N
X_BYTES = M * K
WX_BYTES = W_BYTES + X_BYTES          # one slice's payload, 6144
OUT_WORDS = M * N                     # 2048
PKT_BYTES = 16 + KPACK * (256 + WX_BYTES)
PKT_WORDS = PKT_BYTES // 4
KERNEL_NAME = "gemm_packed"

COLS = 4
ROWS = 4

PF8 = "<%dxi8>" % PKT_BYTES
OF32 = "<%dxi32>" % OUT_WORDS         # DMA view of the f32 buffers
WF32 = "<%dxi32>" % (PKT_WORDS * COLS * KTILES)
MOW32 = "<%dxi32>" % (OUT_WORDS * KTILES)

TILES = "\n".join(
    ["    %%shim%d = aie.tile(%d, 0)" % (c, c) for c in range(COLS)] +
    ["    %%ct%d%d = aie.tile(%d, %d)" % (c, r, c, 2 + r) for c in range(COLS) for r in range(ROWS)]
)

FIFOS = "\n".join(
    ["    aie.objectfifo @inWX_c{c}(%shim{c}, {{%ct{c}0, %ct{c}1, %ct{c}2, %ct{c}3}}, {DEPTH} : i32) : !aie.objectfifo<memref<{PKT}xi8>>".format(c=c, PKT=PKT_BYTES, DEPTH=DEPTH)
     for c in range(COLS)] +
    ["    aie.objectfifo @hop{h}_c{c}(%ct{c}{p}, {{%ct{c}{q}}}, 1 : i32) : !aie.objectfifo<memref<{ow}xi32>>".format(h=h, c=c, p=h - 1, q=h, ow=OUT_WORDS)
     for c in range(COLS) for h in (1, 2, 3)] +
    ["    aie.objectfifo @outY_c{c}(%ct{c}3, {{%shim{c}}}, 1 : i32) : !aie.objectfifo<memref<{ow}xi32>>".format(c=c, ow=OUT_WORDS)
     for c in range(COLS)]
)

EXTERN = (
    "    func.func private @gemm_universal_packed_k0(\n"
    f"        %packet: memref<{PKT_BYTES}xi8>, %y: memref<{OUT_WORDS}xi32>)\n"
    "      attributes {link_with = \"gemm_all.o\"}\n"
    "    func.func private @gemm_universal_packed_acc_k1(\n"
    f"        %packet: memref<{PKT_BYTES}xi8>, %yin: memref<{OUT_WORDS}xi32>, %y: memref<{OUT_WORDS}xi32>)\n"
    "      attributes {link_with = \"gemm_all.o\"}\n"
    "    func.func private @gemm_universal_packed_acc_k2(\n"
    f"        %packet: memref<{PKT_BYTES}xi8>, %yin: memref<{OUT_WORDS}xi32>, %y: memref<{OUT_WORDS}xi32>)\n"
    "      attributes {link_with = \"gemm_all.o\"}\n"
    "    func.func private @gemm_universal_packed_acc_k3(\n"
    f"        %packet: memref<{PKT_BYTES}xi8>, %yin: memref<{OUT_WORDS}xi32>, %y: memref<{OUT_WORDS}xi32>)\n"
    "      attributes {link_with = \"gemm_all.o\"}\n"
)


def core_for(c, r):
    fb = "memref<%dxi8>" % PKT_BYTES
    ow = "memref<%dxi32>" % OUT_WORDS
    tile = f"%ct{c}{r}"
    name = f"%ccore{c}{r}"
    truev = f"%true_{c}_{r}"
    again = f"%again_{c}_{r}"
    sw = f"%sw_{c}_{r}"
    pkt = f"%pkt_{c}_{r}"
    sy = f"%sy_{c}_{r}"
    y = f"%y_{c}_{r}"
    in_fifo = f"@inWX_c{c}"
    out_fifo = f"@outY_c{c}" if r == 3 else f"@hop{r + 1}_c{c}"
    lines = [
        f"        {sw} = aie.objectfifo.acquire {in_fifo}(Consume, 1) : !aie.objectfifosubview<{fb}>",
        f"        {pkt} = aie.objectfifo.subview.access {sw}[0] : !aie.objectfifosubview<{fb}> -> {fb}",
    ]
    if r == 0:
        lines += [
            f"        {sy} = aie.objectfifo.acquire {out_fifo}(Produce, 1) : !aie.objectfifosubview<{ow}>",
            f"        {y} = aie.objectfifo.subview.access {sy}[0] : !aie.objectfifosubview<{ow}> -> {ow}",
            f"        func.call @gemm_universal_packed_k0({pkt}, {y}) : ({fb}, {ow}) -> ()",
            f"        aie.objectfifo.release {in_fifo}(Consume, 1)",
            f"        aie.objectfifo.release {out_fifo}(Produce, 1)",
        ]
    else:
        in_fifo_h = f"@hop{r}_c{c}"
        si = f"%si_{c}_{r}"
        yin = f"%yin_{c}_{r}"
        lines += [
            f"        {si} = aie.objectfifo.acquire {in_fifo_h}(Consume, 1) : !aie.objectfifosubview<{ow}>",
            f"        {yin} = aie.objectfifo.subview.access {si}[0] : !aie.objectfifosubview<{ow}> -> {ow}",
            f"        {sy} = aie.objectfifo.acquire {out_fifo}(Produce, 1) : !aie.objectfifosubview<{ow}>",
            f"        {y} = aie.objectfifo.subview.access {sy}[0] : !aie.objectfifosubview<{ow}> -> {ow}",
            f"        func.call @gemm_universal_packed_acc_k{r}({pkt}, {yin}, {y}) : ({fb}, {ow}, {ow}) -> ()",
            f"        aie.objectfifo.release {in_fifo}(Consume, 1)",
            f"        aie.objectfifo.release {in_fifo_h}(Consume, 1)",
            f"        aie.objectfifo.release {out_fifo}(Produce, 1)",
        ]
    body = "\n".join(lines)
    return (
        f"    {name} = aie.core({tile}) {{\n"
        f"      {truev} = arith.constant true\n"
        f"      scf.while({again} = {truev}) : (i1) -> (i1) {{\n"
        f"        scf.condition({again}) {again} : i1\n"
        f"      }} do {{\n"
        f"      ^bb0({again}: i1):\n"
        + body +
        f"        scf.yield {again} : i1\n"
        "      }\n"
        "      aie.end\n"
        "    }\n"
    )


CORES = "\n".join(core_for(c, r) for c in range(COLS) for r in range(ROWS))

FEED_DMAS = "\n".join(
    """      aiex.npu.dma_memcpy_nd(
        %%wx_ddr[0, 0, 0, %d][1, 1, %d, %d][0, 0, %d, 1])
        {id = %d : i64, issue_token = true, metadata = @inWX_c%d} : memref%s""" % (c * KTILES * PKT_WORDS, KTILES, PKT_WORDS, PKT_WORDS, c, c, WF32)
    for c in range(COLS)
)
OUT_DMAS = "\n".join(
    """      aiex.npu.dma_memcpy_nd(
        %%y%d_ddr[0, 0, 0, 0][1, 1, %d, %d][0, 0, %d, 1])
        {id = %d : i64, issue_token = true, metadata = @outY_c%d} : memref%s""" % (c, KTILES, OUT_WORDS, OUT_WORDS, COLS + c, c, MOW32)
    for c in range(COLS)
)
WAITS = "\n".join(
    ["      aiex.npu.dma_wait { symbol = @outY_c%d }" % c for c in range(COLS)]
)
RUNTIME_ARGS = "%%wx_ddr : memref%s,\n" % WF32 + ",\n".join(
    "                         %%y%d_ddr : memref%s" % (c, MOW32) for c in range(COLS)
)

DESIGN = (
    "\nmodule @xdna_gemm_universal16 {\n"
    "  aie.device(npu1) {\n"
    + EXTERN + "\n"
    + TILES + "\n" + FIFOS + "\n" + CORES + "\n"
    "    aie.runtime_sequence(" + RUNTIME_ARGS + ") {\n"
    + FEED_DMAS + "\n" + OUT_DMAS + "\n" + WAITS + "\n"
    "    }\n  }\n}\n"
)


def main():
    logging.basicConfig(level=logging.DEBUG, format="%(message)s", filename=LOG, filemode="w")
    os.makedirs(BUILD, exist_ok=True)
    os.makedirs(os.path.dirname(XCLBIN), exist_ok=True)
    os.environ["AIE_XCLBINUTIL"] = XCLBIN_UTIL

    compile_cxx_core_function(
        source_path=ENGINE_CC,
        target_arch="aie2",
        output_path=ENGINE_OBJ,
        include_dirs=[config.cxx_header_path()],
        compile_args=["-DDIM_M=%d" % M, "-DDIM_K=%d" % SUB_K, "-DDIM_N=%d" % N],
    )
    compile_cxx_core_function(
        source_path=KERNEL_CC,
        target_arch="aie2",
        output_path=KERNEL_OBJ,
        include_dirs=[config.cxx_header_path()],
        compile_args=["-DDIM_M=%d" % M, "-DDIM_K=%d" % DIM_K, "-DDIM_N=%d" % N,
                      "-DDIM_KSLICE=%d" % K, "-DDIM_KPACK=%d" % KPACK, "-DDIM_KSPLIT=%d" % KSPLIT],
    )

    import subprocess
    r = subprocess.run([LD_LLD, "-r", KERNEL_OBJ, ENGINE_OBJ, "-o", ALL_OBJ],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("object merge failed: " + (r.stderr or "")[:400])

    with open(os.path.join(BUILD, "design.mlir"), "w", encoding="utf-8") as f:
        f.write(DESIGN)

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
        f.write("%d %d %d 4 %s\n" % (M, N, DIM_K, KERNEL_NAME))

    for path in (XCLBIN, INSTS, KERNEL_OBJ, ENGINE_OBJ):
        with open(LOG, "a", encoding="utf-8") as f:
            f.write("%s  %d bytes\n" % (path, os.path.getsize(path)))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # surface aiecc/Peano diagnostics into LOG
        with open(LOG, "a", encoding="utf-8") as f:
            f.write("BUILD FAILED: %s\n" % exc)
        raise SystemExit(1)
