"""Decode the runtime instruction stream back into MLIR for inspection."""

import subprocess
import sys

py = r"C:\Users\user\Desktop\xdna-aie-build\ironenv314\Scripts\python.exe"
txn = r"C:\Users\user\Desktop\xdna-aie-build\ironenv314\Lib\site-packages\mlir_aie\bin\txn2mlir.py"

insts = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\user\Desktop\xdna-aie-build\build\insts_npu1_1col_gemm_int8.bin"

r = subprocess.run([py, txn, "-f", insts], capture_output=True, text=True)
sys.stdout.write("rc=%d\n" % r.returncode)
sys.stdout.write("OUT:\n" + r.stdout + "\n")
sys.stdout.write("ERR:\n" + r.stderr + "\n")
