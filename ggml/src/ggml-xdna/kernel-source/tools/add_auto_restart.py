"""Re-package an XDNA1 xclbin so its PS kernel declares counted auto-restart.

aiecc emits the KERNEL_SIGNATURE without the auto-restart counters XRT looks
for, so xrt::run::start(autostart) answers "No auto-restart counters found
for kernel". The counters live in the signature's extended-data, so the fix
is a packaging step: rewrite that one JSON and re-run xclbinutil with the
identical section inputs.

Usage: add_auto_restart.py <build-dir> [xclbin-stem] [count]
"""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
bdir = sys.argv[1] if len(sys.argv) > 1 else "build16"
stem = sys.argv[2] if len(sys.argv) > 2 else "gemm_packed_cont"
count = sys.argv[3] if len(sys.argv) > 3 else "1"

BUILD = os.path.join(HERE, bdir)
TOOL_BIN = os.path.join(HERE, "ironenv314", "Lib", "site-packages", "mlir_aie", "bin")
XU = os.path.join(TOOL_BIN, "xclbinutil.exe")

KERNELS = os.path.join(BUILD, "main_kernels.json")
MEM_TOPO = os.path.join(BUILD, "main_mem_topology.json")
PARTITION = os.path.join(BUILD, "main_aie_partition.json")
PATCHED = os.path.join(BUILD, "main_kernels_ar.json")
XCLBIN = os.path.join(BUILD, stem + ".xclbin")
OUT = os.path.join(BUILD, stem + "_ar.xclbin")

sig = json.load(open(KERNELS, encoding="utf-8"))
for k in sig["ps-kernels"]["kernels"]:
    k.setdefault("extended-data", {})["countedAutoRestart"] = count
with open(PATCHED, "w", encoding="utf-8") as f:
    json.dump(sig, f, indent=2)

cmd = [XU,
       "--add-replace-section", "MEM_TOPOLOGY:JSON:" + MEM_TOPO,
       "--add-kernel", PATCHED,
       "--add-replace-section", "AIE_PARTITION:JSON:" + PARTITION,
       "--force", "--output", OUT]
r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
out = (r.stdout or "") + (r.stderr or "")
print("RC", r.returncode)
print(out[-1500:].encode("ascii", "replace").decode())

if r.returncode == 0:
    for p in (XCLBIN, OUT):
        print("%-46s %7d" % (os.path.basename(p), os.path.getsize(p)))
    blob = open(OUT, "rb").read()
    print("countedAutoRestart present:", b"countedAutoRestart" in blob)
