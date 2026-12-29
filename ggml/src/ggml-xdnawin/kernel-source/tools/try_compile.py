"""Compile the GEMM core with Peano and report the compiler diagnostics."""

import os
import subprocess

import mlir_aie  # noqa: F401

from aie.utils import config
from aie.utils.compile.utils import compile_cxx_core_function

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src", "gemm_int8.cc")
OBJ = os.path.join(HERE, "build", "gemm_int8.o")

peano_cxx = os.path.join(config.peano_install_dir(), "bin", "clang++.exe")
cmd = [
    peano_cxx,
    SRC,
    "-c",
    "-o",
    OBJ,
    f"-I{config.cxx_header_path()}",
    "-std=c++20",
    "-O2",
    "-DNDEBUG",
    "-D__AIE_API_AIE_ADF_HPP__",
    "--target=aie2-none-unknown-elf",
    "-DDIM_M=64",
    "-DDIM_K=64",
    "-DDIM_N=32",
]
print("CMD:", " ".join(cmd))
r = subprocess.run(cmd, capture_output=True, text=True)
print("RC:", r.returncode)
print("STDOUT:", r.stdout[:4000])
print("STDERR:", r.stderr[:12000])
