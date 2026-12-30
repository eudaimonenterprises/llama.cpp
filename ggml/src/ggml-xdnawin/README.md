## What it does

`ggml-xdnawin` is a ggml backend that runs llama.cpp's matrix-multiply / feed-forward work on the **AMD AI-attached NPU** (XDNA1 "Phoenix"/npu1 and XDNA2 "Strix"/npu2+ in Ryzen AI CPUs). It is an **AOT (ahead-of-time) design**: the NPU kernels are compiled offline into an artifact trio — `xclbin` (device image) + `.geom` (geometry manifest) + `insts.bin` (shim instruction stream) — which `embed-artifact.cmake` turns into byte arrays baked into the library, so no artifact path comes from the caller.

- Shipped artifact: `fixed76_16chain_universal_kp2_fp32` — a "universal multi-quant → FP32" packed GEMM kernel (`gemm_packed`), geometry `64 32 128`, variant `4`.
- Offloads quantized GEMM: `src0` in Q4_0/Q4_1/Q4_K/Q5_0/Q5_1/Q5_K/Q6_K/Q8_0, `src1` in F32/F16/BF16. Verified on embeddings (bge-small) and reranking (bge-reranker) workloads.
- A node only runs on the NPU if it matches a kernel slot in the geometry table and clears the min-shape floors; otherwise it stays on CPU.

## How it does it

**Layered execution core** (`ggml-xdnawin-exec.h`): L2 packed operand feed (int8 operands scaled by 127, `[W tiles][X tiles]`), L2b ingestion packet, L3 submission path (`context` → `run` slot → `exec` → `wait` → `d2h`), L4 lifecycle (`open/plan/arm/submit/read/close`). Submissions run **inline on the calling thread** — no lane pool, no second transport.

**Two engines, auto-detected** at runtime:
- **XDNA1** via XRT (`xrt_coreutil.dll`) — npu1/phoenix.
- **XDNA2** via `libxaie`/`aie-rt` — npu2/4/5/6/strix/krackan/gorgon.
- Detection is an OS driver query: Linux reads sysfs `vbnv` + the `amdxdna` module; Windows enumerates `SetupDi` hardware IDs `VEN_1022&DEV_1502` (gen1) / `VEN_1022&DEV_17F0` (gen2).

**Runtime binding — two build paths** (the subject of this session):
- **Default (dlopen):** resolves the mangled C++ member symbols out of `xrt_coreutil.dll` at launch; the link line stays vendor-free, and an absent runtime means the backend registers no device (graceful).
- **Opt-in SDK (`GGML_XDNA_USE_SDK`):** compiles against the vendor headers and links `xrt_coreutil.lib` for build-time type checking (MSVC only). Same runtime DLL at run time; only the build-time checking differs. [XRT Windows SDK 2.21.75](https://github.com/Xilinx/XRT/releases/download/2.21.75/xrt_windows_sdk.zip)

**Hardware constraints encoded from probes** (`XDNA1_NOTES.md` is the evidence file): `hw_context` needs access mode **17**; **one persistent context per process** (the driver keeps a system-wide partition table, ~5 creations per device reset); **at most two shim DMAs per kernel** (one packed feed + one output); and `run.wait_for` reports COMPLETED *before* the DMAs retire, so completion uses a **stamp rule** — the output BO is stamped `0x7FFFFFFF` and polled until no word carries it.

**Three operating modes** (`ggml_xdnawin_mode`): `off` (claim nothing), `accel` (inline co-processor), `device` (the NPU is its own compute device with its own buffers, schedulable via `--device`/`-ngl`).

## How to use it

**Build** (from the repo root, gitignored `build/` dir):
```
cmake -B build -DGGML_XDNAWIN=ON ...
```
- `GGML_XDNAWIN_RUNTIME=auto|xrt|xai|host` picks the engine (default `auto`).
- `GGML_XDNAWIN_SDK_DIR=<extracted XRT SDK>` enables the compile-checked SDK path (MSVC only); discovery is explicit-root only (`GGML_XDNAWIN_SDK_DIR` → `XRT_DEV_DIR` → `XRT_ROOT` → dlopen), anchored on the vendor `xrt-config.cmake`.

**Run** (CLI flags, also settable via env `LLAMA_ARG_XDNA_MODE` etc.):
- `--xdna-mode off|accel|device` (default `device`).
- `--xdna-min-m / --xdna-min-n / --xdna-min-k` (defaults 64 / 128 / 256) — soft floors below which nodes stay on CPU.
- In `device` mode the NPU appears as `XDNAWIN` in `--list-devices` and works with `--device XDNAWIN`, `-ngl`, `--override-tensor`.

**Prerequisites:** AMD NPU driver (`amdxdna.sys`) and the XRT runtime (`xrt_coreutil.dll` in System32) must be installed.

**Test:** `tests/test-xdnawin-live.cpp` (target `test-xdnawin-live`) is the silicon gate — both build modes pass with worst abs err `0.000005`.

**Kernel sources:** `kernel-source/` is preserved-but-not-built; `tools/` holds the rebuild recipes (`build_gemm_16chain_universal.py`, etc.) that regenerate the artifact trio if you have AMD's AIE toolchain.

## Prerequisites

1. **MSVC toolchain** — the SDK path is MSVC-only (`xrt_coreutil.lib` carries MSVC-mangled C++ symbols). Verified with VS Build Tools 2022.
2. **Extracted XRT Windows SDK** — the official zip works as-is; the nested `xrt_sdk\xrt\` layout is fine (discovery globs recursively). Must contain `share\cmake\XRT\xrt-config.cmake` defining `XRT::xrt_coreutil`.
3. **AMD NPU driver + XRT runtime installed** — needed to *run*, not to build. The SDK-mode binary still binds the driver's `System32\xrt_coreutil.dll` at runtime.
4. **CMake + Ninja.**

## Step 1 — MSVC environment (PowerShell)

Set these to the paths for your machine:

```powershell
$mvc  = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207'
$wk   = 'C:\Program Files (x86)\Windows Kits\10'
$wkbin = "$wk\bin\10.0.26100.0\x64"
$env:PATH    = "$mvc\bin\Hostx64\x64;$wkbin;" + $env:PATH
$env:INCLUDE = "$mvc\include;$wk\Include\10.0.26100.0\ucrt;$wk\Include\10.0.26100.0\um;$wk\Include\10.0.26100.0\shared"
$env:LIB     = "$mvc\lib\x64;$wk\Lib\10.0.26100.0\ucrt\x64;$wk\Lib\10.0.26100.0\um\x64"
```

(Alternative: run from a *Developer Command Prompt for VS 2022* / `vcvars64.bat`, which sets `PATH`/`INCLUDE`/`LIB` for you.)

## Step 2 — Configure with the SDK

```powershell
cmake -B build_sdk -G Ninja `
  -DGGML_XDNAWIN=ON -DLLAMA_BUILD_UI=OFF -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl `
  -DGGML_XDNAWIN_SDK_DIR="C:\xrt_windows_sdk"
```

You may instead (or additionally) point at the SDK via env vars `XRT_DEV_DIR` or `XRT_ROOT` — discovery precedence is `GGML_XDNAWIN_SDK_DIR` → `XRT_DEV_DIR` → `XRT_ROOT` → dlopen. You can pass the outer folder; the nested `xrt_sdk\xrt\` is found by the recursive glob.

## Step 3 — Confirm detection

The configure output must show:
```
-- Found XRT: .../share/cmake/XRT (found version "2.21.0")
--   XDNAWIN runtime: SDK build path (XRT 2.21.0) at C:\xrt_windows_sdk
```
If it instead prints `no XRT SDK found, using the dlopen runtime binding`, the SDK wasn't located (wrong path, missing `xrt-config.cmake`, or non-MSVC — a warning is emitted in that case and it falls back to dlopen).

## Step 4 — Build

```powershell
ninja -C build_sdk ggml-xdnawin        # the backend DLL
ninja -C build_sdk test-xdnawin-live   # the silicon gate
```

The only expected warning is the harmless `cl : warning D9025 : overriding '/EHs' with '/EHa'`. `/Zc:__cplusplus` is added automatically in SDK mode (needed so the SDK's `any.h` uses `std::any` instead of demanding Boost).

## Step 5 — Run the gate

```powershell
build_sdk\bin\test-xdnawin-live.exe
```
Expect `EXIT=0` and `worst abs err 0.000005` (both build modes produce identical results).

## Notes

- The SDK build is **opt-in**; the default build needs none of this and uses the dlopen binding.
- SDK mode links `xrt_coreutil.lib`, so the binary has a **load-time dependency** on `xrt_coreutil.dll` — without the driver it fails to load rather than degrading gracefully (the dlopen path degrades gracefully).
- `GGML_XDNAWIN_SDK_DIR` is a cache string, so re-running configure without it keeps the previous value unless you pass `-DGGML_XDNAWIN_SDK_DIR=""` to clear it.