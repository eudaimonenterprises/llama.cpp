# XDNA kernel sources (preserved, not built)

The AOT side of the XDNA backend: the kernels, the MLIR they lower through, and
the recipes that produced the artifact the backend embeds. This tree is for
preservation only - nothing here is wired into the CMake build. The library
consumes the prebuilt trio under `../artifacts/`, which `embed-artifact.cmake`
turns into byte arrays.

Layout:

- `src/`     - kernel sources and their MLIR (`ingest_multi.cc` / `ingest_multi.mlir`
                is the multi-format ingestion kernel the shipped artifact is built
                from; the `gemm_*` and `test_*` pairs are the earlier probes that
                established the shim and the argument positions)
- `tools/`   - the generation recipes: `build_unified.py` drives the multi-format
                kernel, `build_xclbin.py` / `build_design.py` / `build_gemm_geom.py`
                produce the xclbin, `build_gemm_16chain_universal.py` produces the
                shipped universal kernel, `probe_dev.py` and `try_compile.py` drive the
                toolchain, `decode_insts.py` / `xclbin_toc.py` read a built xclbin,
                `add_auto_restart.py` re-packages a built xclbin with the
                countedAutoRestart counters the looping core needs, and
                `aie2_emu.py` / `_lc6.py` / `_opcov.py` / `_uni_math.py` are the offline
                gates the ladder runs before any hardware probe (`_opcov.py` checks a
                lane's mnemonics against what the emulator handles, `_uni_math.py` links
                `src/gemm_universal.cc` against a scalar `gemm_int8_packed` stub and
                checks the packet contract for fmt 0..3 without hardware)

The shipped default is the universal multi-quant -> FP32 kernel: `CMakeLists.txt`
sets `XDNA_ARTIFACT_NAME` to `fixed74_16chain_universal_fp32`, and the trio under
`../artifacts/` (xclbin 200805 bytes, `.geom` `64 32 64 4 gemm_packed`, `insts.bin`
1264 bytes) is what the library embeds. Its kernel source is
`src/gemm_universal.cc`. Rebuilding it is one step:

```
python build_gemm_16chain_universal.py 64 32 64 fixed74_16chain_universal_fp32
```

The geom variant word (4 for universal, 1 for the legacy int8 feed) is the
discriminator the host branches on, since both artifacts name their core
`gemm_packed`.

The offline-verified trio of the earlier looping ladder build is packaged next to
the shipped one under its own stem: `unified-multi-npu1-64x32x64-f72ar` (xclbin
28921 bytes with `countedAutoRestart` present, `.geom` `64 32 64 1 ingest_multi`,
`insts.bin` 284 bytes at the retired parity hash). Rebuilding it is two steps:

```
python build_unified.py 64 32 64 fixed72_int ingest_multi.cc -Os
python add_auto_restart.py b_fixed72_int fixed72_int 1
```

Pointing `XDNA_ARTIFACT_NAME` at either stem deploys that trio on the next
configure.
- `XDNA1_NOTES.md` - the evidence file: every device claim in `ggml-xdna-exec.h`
                     cites a section of it

Rebuilding an artifact needs AMD's AIE toolchain; see `tools/vcenv.bat` for the
environment the recipes expect. If you regenerate the trio, drop it in
`../artifacts/` under the name `CMakeLists.txt` calls and the embed rule
re-embeds it on the next configure.
