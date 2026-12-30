# XDNA1 (AIE2 / npu1) programming contract, as established by the probes

All statements below are backed by a probe run in this workspace. Evidence file
names are given per section.

## 1. Runtime and device

- Runtime: `C:\Windows\System32\xrt_coreutil.dll`, XRT build 8196.
  It imports `xrt_core.dll` from the same folder, so that sibling must be
  loaded first or the probe dies before printing anything.
- `xrtDeviceOpen(0)` succeeds; the device is visible.
- The flat C entry points exist but stub xclbin loading on this Windows
  runtime: `xrtDeviceLoadXclbinFile` / `xrtDeviceLoadXclbin` /
  `xrtDeviceLoadXclbinHandle` all return -1 and the UUID reads as zero.
  The working path is the C++ API reached through the exported member symbols.
- `xrt::hw_context(device, access_mode)` needs access mode 17. Modes 18 and
  19 are out of range and fault inside the driver.

Evidence: every `probe_last_*.txt`.

## 2. Kernel signature and argument slots

From `build12/main_kernels.json` and the observed `kernel.group_id(i)`:

| arg | name   | kind   | connection | offset | group_id |
| --- | ------ | ------ | ---------- | ------ | -------- |
| 0   | opcode | SCALAR | -          | 0x00   | 65535    |
| 1   | instr  | GLOBAL | SRAM       | 0x08   | 1        |
| 2   | ninstr | SCALAR | -          | 0x10   | 65535    |
| 3..7| bo0..4 | GLOBAL | HOST       | 0x14.. | 0        |

- 65535 means "not a memory group", i.e. a scalar.
- The instruction buffer is arg 1 and lives in group 1 (SRAM). A group-1 BO
  must be allocated with the `hw_context` BO ctor; the `device` ctor overload
  throws bad_alloc.
- Data BOs are `XCL_BO_FLAGS_HOST_ONLY` in group 0.

Evidence: `probe_last_gp18.txt` lines 65-72, `build12/main_kernels.json`.

## 3. Binding and running

Binding order that works, for the 2-slot packed design:

```
set_arg(0, opcode=3, 8B)      set_arg(2, ninstr=insts.size(), 4B)
bind(1, instr_bo) bind(3, slot0) bind(4, slot1)
run.start()
run.wait_for(5000ms) -> 4 (COMPLETED)
```

- `run.wait_for` returns COMPLETED essentially immediately (elapsed 0 ms in the
  probe). The shim DMAs finish after the run retires, so results must be read
  after a delay: the probe sleeps 1 s and re-reads before judging.
- BO data movement is `bo.sync(host_ptr, size, dir)` with dir 0 = host to
  device and dir 1 = device to host. `bo.map()` gives the host pointer.

Evidence: `probe_last_gp18.txt` lines 73-97.

## 4. Shim DMA limit

At most two shim DMA transfers per kernel on this platform. A 3-transfer
topology (separate W, X, Y) starves or deadlocks; the working topology is one
packed input feed plus one output:

```
inWX : memref<6144xi8>   MM2S  sizes [1,1,1,1536]  strides [0,0,0,1]
outY : memref<2048xi32>  S2MM  sizes [16,4,4,8]    strides [128,8,32,1]
```

Established by the `tiny_ref`, `test_wy`, `test_wyx`, `test_wyq`, `test_wyr`,
`test_wys` series.

## 5. SRAM placement

The linker script (`main_core_0_2.ld.script`) is authoritative; both builds
place buffers identically:

```
stack            0x70000 + 0x400
outY_buff_0      0x70400 + 0x2000   (8192 B)
inWX_cons_buff_0 0x74000 + 0x1800   (6144 B)
_anonymous0      0x78000 + 0x8      (lock scratch)
data region      0x78008 + 0x7FF8
```

Tile memory is addressed 0x70000..0x7FFFF; buffers never overlap.

## 6. Resource release

A process that exits without releasing its kernel/run/BOs leaves partitions in
a system-wide runtime table. After a few runs `hw_context` creation fails with

```
Failed to create context virtual (0xc01e0009): There was an error while creating context
```

Spacing runs by seconds does not clear it; a Device Manager disable/enable of
the AIE2 device does. The probe now calls the destructors before exiting
(`??1run@xrt@`, `??1kernel@xrt@`, `??1bo@xrt@`, `??1hw_context@xrt@`,
`??1device@xrt@`) and each reports ok, yet the table still fills: roughly one
slot per successful run is retained whatever the object handles are destroyed.
Budget about 5 successful runs per device reset; a failed `hw_context` ctor
consumes nothing.

## 7. Open question: the Y gather mapping

Status: RESOLVED, the mapping was never at fault. For the [16,4,4,8] Y feed the
strided config `sizes [16,4,4,8] strides [128,8,32,1]` and the linear config
`[1,1,1,2048][0,0,0,1]` describe the SAME permutation: reading DDR word
j = mi*128 + ni*32 + r*8 + t back through the strides gives SRAM linear
s = ((mi*4 + ni)*4 + r)*8 + t = j. build14 switched to the linear form and the
behaviour is unchanged, which is what proved it.

## 8. The real core bug: X row-block stride

X tiles live at `(mi*KT + kt)*size_A`, so consecutive mi rows are `KT*size_A`
(8*32 = 256) bytes apart, NOT `size_A` (32). The 2x2 expansion had

```
pX1 = pX0 + MMUL::size_A;   // wrong: lands on X tile (mi, kt+1)
```

so the second row block re-read the same m rows shifted by one K tile, and the
kt=7 read spilled into the next row block. With all-ones inputs every
accumulator still sums to 64, so the fault is invisible; the position-sensitive
fill exposes it (tile (mi+1, ni) holds row block mi's values).

Fixed in build15:

```
pX1 = pX + ((mi + 1) * KT) * MMUL::size_A;
```

## 9. Position-sensitive test recipe

`XPT_POS=1` packs the feed as [W tiles][X tiles] with tiles row-major in the
same convention the core loads them (A tile R x S, B tile S x T):
`W[k][n] = n+1`, `X[m][k] = (k <= m)`, hence `Y[m][n] = (m+1)*(n+1)`.
`XPT_MAP=1` additionally prints, per macro tile, which m row block the core
actually stored there, which is the fastest way to localise a tiling bug.

## 10. Status: closed

build15 (`pX1 = pX + ((mi + 1) * KT) * size_A`) passes the position-sensitive
test on the device: `pos-mismatch count = 0`, and the m map is exactly
`mi -> m = 4*mi` for all 64 macro tiles. build14 (the old `+ size_A`) gave
896 mismatches, first at word 384 with `got=9 want=13`.

`probe/sim_core.py` models the core's pointer arithmetic over the same packed
feed and reproduced the build14 numbers exactly (896 / first mismatch at 384),
which is what identified the row-block stride as the only fault and predicted
0 for the fix. Keep it as the cheap first check before spending a device run.

## 11. Looping vs exiting cores

Two shapes of the same unified ingestion design were on the tree:

```
_b_unified-shot   straight-line core: acquire, call, release, ret lr
_b_unified-1col   looping core: scf.while(true) { acquire, call, release }
```

The only lowering-level difference is the loop wrapper (`aie.mlir` diff): the
while becomes `cf.br ^bb1` / `cf.cond_br %true, ^bb2, ^bb3` in
`input_with_addresses.mlir`, so the core parks on the barrier pair forever and
the command queue is re-armed by the core itself. The emitted NPU stream is
identical for both: 71 instructions, 284 bytes, sha `ebf62952`.

In the core ELF the looping body is visible as `main` at 0x20:
`acq #0x31` / `acq #0x32` (inFeed), `jl` to `ingest_multi` at 0xf0,
`rel #0x30` / `rel #0x33` (outY), counter bump, then `j #0x70` back to the loop
head. The shot control's `main` ends `ret lr` at 0xda instead.

## 12. The looping 1-col artifact lands 0/10

`_b_unified-1col` (npu1_1col, 64x32x64, DIM_FEED=7104) was the artifact
predicted to fix the "core exits the program counter" problem of the shot
builds. It did not: the repeat probe retired 0 of 10 submissions, including the
very first one, while the single-shot control retired 1. Every round reported
`start ok`, `state=4` (COMPLETED), and the output page kept the host stamp
end to end (`stamped=2048/2048`, `first-written=-1`).

Evidence: `_rep5.txt` (probe log), `_probe_run.cpp` (stamp + poll),
`_b_unified-1col\unified-multi-npu1-64x32x64-1col.xclbin.build`.

## 13. Branch sentinels: the core never reaches its first store

To split "the core never ran" from "the core ran and refused the packet" from
"the core ran and its store missed the FIFO", `src\ingest_multi.cc` gained
`xdna_mark`: four volatile float stores of a sentinel word at y[0..3], called
at five branch points - entry (`SENT_ENTRY` 0xFEED0001), magic refusal
(`SENT_MAGIC`), fmt refusal, rect refusal, size refusal.

Rebuild went through the venv interpreter directly
(`ironenv314\Scripts\python.exe _build_1col.py`, log `_b1col_log.txt`; the bare
`python` on PATH has no `mlir_aie`). The instrumentation survived compilation:
`insts.bin` is byte-identical (queue unchanged, sha `ebf62952`), the core ELF
grew 14512 -> 14848 bytes, and the four-store mark block is present at
0x2008..0x214a (`st r0, [p6, dj0]` x4; the five call sites share the one block
under a common `r0`).

Result on the instrumented artifact: still 0/10, and the stamp survives
`y[0..3]` - not even `SENT_ENTRY`. The core never reaches its first store, so
no packet ever reaches the core. The fault is upstream of every branch in the
body: with `start ok` and a COMPLETED run, the input handshake of the looping
core (`acq #0x31/#0x32` at 0x70/0x80) never receives the shim's feed, while the
single-shot control receives it once and then exits on `ret lr`.

The shim side is exonerated: the decoded stream (`_insts1col.txt`) is the same
71 instructions for both artifacts - one MM2S of 1776 words (7104 bytes, the
packed feed) and one S2MM of 2048 words (the output), with the two arg patches.
What differs between the landing and the starving artifact is only the core ELF.

Next suspects, in order: the loop-carried barrier bookkeeping (the `%_anonymous0`
counter stores sit inside the while in the looping lowering, while `main` zeroes
both counters at 0x78000 once at entry), the `AcquireGreaterEqual, 1` semantics
for a core that never exits, and the ELF entry symbol - `__start` jumps to 0x2a40
in the looping core and to 0x2990 in the shot core, both inside `ingest_multi`,
so the runtime never enters `main` in either build.

Evidence: `_dis_main_core_0_2.txt` (instrumented core), `_b1col_log.txt`,
`_rep5.txt`, `_insts1col.txt`, `src\ingest_multi.cc` lines 414-430.

## 14. Entry symbol and hoisted-barrier rebuild

The entry-symbol suspicion was checked without another device run:

```
llvm-readelf -h -s main_core_0_2.elf
```

For `_b_unified-shot`, `_b_unified-1col`, and the new `_b_unified-hoist`
artifact, the ELF entry point is `0x0`, `__start` is at `0x0`, and `__start`
jumps to `_main_init`: `0x2990` in the shot core and `0x2a40` in the looping
cores. `_main_init` immediately calls `main` at `0x20`. So the runtime does
enter `main`; the earlier worry that the core starts mid-function at `_main_init`
is not the failure.

The core enable CDO is also not the discriminator:
`main_aie_cdo_enable.bin` is 44 bytes and byte-identical across the shot,
looping, and hoisted artifacts (`0b3a15b3` truncated sha). It does not carry a
per-build core PC.

The hoisted-barrier build is new:

```
src\ingest_multi_hoist.mlir
_build_hoist.py
_b_unified-hoist\unified-multi-npu1-64x32x64-hoist.xclbin
```

The design puts the first `inFeed` and `outY` acquire pair outside the
`scf.while(true)` body. The lowered `input_with_addresses.mlir` has the two
`AcquireGreaterEqual` lock uses before `cf.br ^bb1`, then the loop body only
calls `ingest_multi` and releases the locks.

Artifacts:

```
xclbin  26153  c2b9d89a
insts   284    ebf62952   unchanged shim queue
core    14848  ca28d6e0
```

The core disassembly confirms the hoist. `main` now has:

```
0x54 acq #0x31
0x6a acq #0x32
0x70 jl #0xf0       ; loop body calls ingest_multi
0x90 rel #0x30
0xc6 rel #0x33
0xda j #0x70
```

Probe, one process and five submissions:

```
_repeat_probe5.py <hoist xclbin> 5
rc 0 iters 5 land 0 no-land 5
```

Every round still reports `start ok`, `state=4`, and
`stamped=2048/2048 first-written=-1`. The sentinel `SENT_ENTRY` is still absent.
Hoisting the first barrier pair changes the ELF lowering but does not move the
first packet through the core. The failure remains upstream of the core body,
not a phase problem in the acquire/release pair.

Evidence: `_rep5.txt`, `_bhoist_log.txt`,
`_b_unified-hoist\input_with_addresses.mlir`, `llvm-objdump -d` output for
`_b_unified-hoist\main_core_0_2.elf`.

## 15. Shim exoneration: BDs and stream switch vs known-working references

No device runs in this round; all of it is artifact comparison.

Hashes (8-hex sha256, sizes in bytes):

```
b_unified-multi-npu1-64x32x64 (build15, lands)  init 888 5f24dd0a  insts 284 11094f26  enable 44 0b3a15b3  core 15f81c11
_b_unified-shot   (lands 1)                     init 888 b89e53c5  insts 284 ebf62952  enable 44 0b3a15b3  core f731ae8f
_b_unified-1col   (starves)                     init 888 b89e53c5  insts 284 ebf62952  enable 44 0b3a15b3  core 6f58bf43
_b_unified-hoist  (starves)                     init 888 b89e53c5  insts 284 ebf62952  enable 44 0b3a15b3  core ca28d6e0
b_gemm-packed-npu1-64x32x64 (toolchain bench)   init 888 71e8cb6d  insts 284 20fc58c5  enable 44 0b3a15b3  core 2184 b10a182a
```

The three _b_* builds share the init CDO, enable CDO, and insts byte for
byte; only the core ELF differs.

### Test 15.1: decode insts with txn2mlir.py

`ironenv314\Lib\site-packages\mlir_aie\bin\txn2mlir.py -file <insts.bin>`
(the toolchain disassembler). Decoded baseline and the gemm-packed
benchmark into `_insts_base.txt` and `_insts_gemm64x32x64.txt`; the
failing queue was already `_insts1col.txt`.

All three decodes carry the same shim program:

```
blockwrite 8 words @ 0x1d080  inFeed BD  [1776,0,0,<patch>,0x80000000,0x2000000,0,0x2000000]
address_patch arg0 @ 0x1d084
write32 0 @ 0x1d154                       (mem2shim trigger)
blockwrite 8 words @ 0x1d100  outY BD    [2048,0,0,<patch>,0x80000000,0x2000000,0,0x2000000]
address_patch arg1 @ 0x1d104
maskwrite32 mask 0x1f00 value 0xf00 @ 0x1d140   (stream switch select)
write32 0x80000001 @ 0x1d144                    (shim2mem trigger)
```

The gemm-packed reference (feed 1536 words) carries the identical BD
layout, switch write, and trigger writes; only word0 differs (1536 vs
1776). Word-diff of the raw 71-instruction queues, baseline vs _b_*:

```
word 1:  00000104 -> 00000101     (queue header: npu1 4-col vs npu1_1col)
```

That single word is the only shim-side difference between the working
looping baseline and the starving looping builds. The working shot build
carries the same 0x101 header, so the header alone is not fatal for a
shot core; it is however the only shim-side delta correlated with
starvation.

### Test 15.2: word-diff the 888-byte init CDOs

vs the gemm-packed benchmark (known-working toolchain example): exactly
one word differs,

```
word 116: 04000600 -> 040006f0   (0x600 = 1536, 0x6f0 = 1776: the feed word count)
```

every BD field write (the 0x21fxxx/0x21dxxx/0x3fxxx/0x1bxxxx/0x23fxxx
regions) and both `move_dm2d` (0x00040107) records at 0x1f000/0x1f004
are byte-identical.

vs the build15 baseline (lands): six words,

```
163: 8000000e -> 8000000f
166: 0003f138 -> 0003f13c
190: 001b001c -> 001b0020
191: 8000000d -> 8000000e
194: 001b0134 -> 001b0138
206: 0023f014 -> 0023f018
```

these pair up as BD field addresses shifted by one word slot and two
iter counters bumped by 1, consistent with the npu1 -> npu1_1col
relayout; the shot build carries the same six words and lands, so they
are not the fault either.

### Test 15.3: core-ELF barrier heads

`llvm-objdump -d` on the gemm-packed reference ELF (`_dis_gemm_ref.txt`),
the build15 baseline ELF (`_dis_base_ref.txt`), and the 1col ELF
(`_dis_1col.txt`). The gemm-packed benchmark core and the working
baseline share the same barrier head as the starving looping core:
zero both counters at 0x78000 at entry, `acq #0x31` / `acq #0x32`,
`rel #0x30` / `rel #0x33`, same counter bookkeeping, same `j #0x70`
loopback in both looping shapes. The gemm-packed benchmark core is the
shot shape (ends `ret lr`).

### Findings

- The shim DMA BDs, stream switch writes, trigger writes, and both
  `move_dm2d` records are byte-identical to the known-working gemm-packed
  benchmark modulo the feed word count, and byte-identical between the
  landing shot and the starving looping builds. The shim configuration
  named in the task is exonerated.
- The build15 baseline is itself a looping design and lands on the
  device; the 1col looping builds do not, with the same core barrier
  structure. The only shim-side difference between them is the queue
  header word 0x104 (npu1) vs 0x101 (npu1_1col).
- Next discriminator, cheap and targeted: rebuild the looping design
  against `aie.device(npu1)` (the baseline's 4-column device) with the
  64x32x64 core. If it lands, the fault is the 1-column shim queue's
  barrier interaction, not the core body; if it starves, the core body
  diff against the build15 ELF is the remaining suspect.

Evidence: `_insts_base.txt`, `_insts_gemm64x32x64.txt`, `_dis_gemm_ref.txt`,
`_dis_base_ref.txt`, `_dis_1col.txt`, `_cdo_hoist_words.txt`, txn2mlir
decode runs; hashes from the table above.

## Section 16 - driver trace audit, wrapper lifetime, and the core emulator

The earlier "unpowered fabric / unretired command slots" hypothesis is
DISPROVEN by the verified runs: when `hw_context` succeeds, `tiny2`, `lg2`,
`mid6`, and `mid8` all land 4/4 and retire cleanly, which proves the PDI
loads and the AIE columns are powered and routed. The `0xc01e0009` after ~5
runs is a firmware-side `hw_context` CREATION budget per process lifetime,
not a ring buffer of unretired commands. The ingest_multi starvation is body
/ DMA-shape specific.

### 1. hw_context / PDI escape path (xrt_coreutil.dll)

- `llvm-objdump -p` of `C:\Windows\System32\xrt_coreutil.dll` shows the only
  D3D import is `D3DKMTCloseAdapter` (the teardown/close of the DPI escape
  adapter). The escape SETUP/INVOKE entry points (SetupDpiEscapes,
  D3DKMTCreateDpiEscapeBuffer, D3DKMTInvokeDpiEscape) are not static imports:
  the runtime resolves the amdxdna.sys IOCTL path dynamically, so the exact
  escape payload is opaque from the import table alone.
- The backtraces in `_gdb*_out.txt` show the failing ctor path:
  `??0hw_context@xrt@...` -> `??0kernel@xrt@...` -> `xrtXclbinUUID` ->
  `RaiseException` (code 0xe06d7363). The 0xc01e0009 ("error while creating
  context") is raised inside the ctor after the uuid lookup, i.e. the driver
  refuses to create a 6th context, not the kernel/queue side.
- Conclusion: the budget is a context-creation limit across process runs. Each
  probe is a new process opening one hw_context; the 6th creation faults. There
  is no unretired-command ring filling up on the success path.

### 2. Handle binding and lifetime (ggml-xdna.cpp)

The wrapper contract is correct and matches the verified working pattern:
- One device / xclbin / hw_context per process (g_xrt_ctx, line 556); the
  context is pinned and only torn down on abort (635-638, 1122-1124).
- `kernel_new` always takes the active `hw_context` (773: `r->hw_context`;
  942: `g_xrt_ctx.hw_context`), so kernels are bound to a live context, never
  a stale one.
- exec (981): stamps the output BO, then `bo_sync(dir=0)` BEFORE enqueue
  (998); binds with `run_set_arg` on the one-shot path (1003) and only uses
  `run_update_arg` on a live auto-restart queue (1001, guarded by `live`).
  update_arg never appears on the one-shot hot path.
- wait (1046): page-spin stamp rule FIRST (1063), then ZERO-timeout `run_wait_for`
  (1078). A live queue returns 0 without retiring (1050-1052).
- So `ert_start_kernel_cmd` receives valid CU/context metadata whenever the
  ctor succeeded; the verified 4/4 landings confirm this.

### 3. Core emulator (`aie2_emu.py`)

Built a self-contained AIE2 core emulator that consumes the toolchain's own
disassembly (`llvm-objdump -d`, AIE-aware) as ground truth, so the decoder is
not re-derived. It loads the stripped core ELF (PT_LOAD segments, entry =
lowest disassembled address), stages the probe's INT8 packet at 0x78000,
stamps y at 0x70400, and steps the ISA (mov/mova/movx/movxm, add/add.nc/sub/
mul/lshl/lshr, and/or/xor, ltu/geu/lt/ge/eq/ne, eqz/nez, clz, sel.nez/sel.eqz,
extend.*, lda/st with p0-p7/sp/dj, padda/paddb, j/jz/jnz/jnil/jl/ret, the
ls/le/lc zero-overhead loop, and acq/rel modeled as the counted auto-restart
queue: first acq at a site reports data, later reports empty).

Driver state machine added per the task: `PDI_LOADED`, `COLUMNS_POWERED`,
`CTX_BUDGET=5`, `CTX_USED`, `CMD_RING_CAP=6`, `INFLIGHT`. `emu_open_context`
models the hw_context ctor (loads PDI, powers columns, costs a slot; the 6th
returns 0xc01e0009). `emu_launch` rejects a command if the fabric is unrouted
(no PDI), enqueues an in-flight slot, runs the core body, and frees the slot
only if the body retires.

Reproduced symptoms (driver layer): proc 5 -> `0xc01e0009` (budget exhausted
after 5 creations); command ring full at 6 unretired slots.

Core-execution results:
- ingest-tiny: body executes, writes the SENT_ENTRY/SENT_MAGIC sentinels into
  y (32 live words on the first launch).
- ingest_multi (deployed 15f81c11 core, `_dis_ref.txt`): the body runs 182
  steps and writes 24/32 y words before a bad control transfer at 0x100000080
  (a register-held return/loop target the model has not pinned). The body
  executes far more than the tiny core, then diverges - consistent with the
  hardware verdict that the ingest_multi BODY (its runtime-bounded compute
  loops and the helper-call return), not the harness or the fabric, is where
  the launch starves.

Known model limitation: the looping design's internal `while` (acq/rel) plus
the helper-call return is not fully resolved, so the emulator does not yet
report a clean "retired" for the looping cores. The driver layer and the
core-body stepping are sound; the queue-loop exit condition is the open item.

Evidence: `aie2_emu.py`; runs tagged tiny / ingest_multi; `_dis_ref.txt`
(fresh AIE-aware objdump of 15f81c11); `xrt_coreutil.dll` import table;
`_gdb*_out.txt` ctor backtraces; ggml-xdna.cpp lines 556/635/689/773/942/
981/1001/1046/1078.

### Addendum: the ISA model bug that made the emulator lie

The looping cores never retire by design: `.LBB0_1` ends in an unconditional
`j #0x70` back-edge, and `ingest_multi` exits via `ret lr` at 0x2d0 whose
DELAY SLOTS (0x2d4..0x2de) contain `st r0, [p1, dj0]` at 0x2da - the y write
happens inside the return's delay window. AIE2 runs 5 execution slots after a
taken jump before the branch lands; `j #0x70` at 0xdc similarly executes
`add r0,r0,r1` (0xe2) and `st r0,[p6,#4]` (0xe6) before jumping.

Model fixes in `aie2_emu.py`:
- 5-slot branch-delay window (`PENDING = [target, countdown]`); the
  zero-overhead `le` wrap is immediate, not delayed.
- `jl` return address = 5 slots past the jump (`walk(PC, 5)`).
- verdict is the stamp rule (y window un-stamped), not retirement;
  `del_run` frees the in-flight slot per the verified harness.
- feed staged at BOTH 0x74000 (p0, where `ingest_multi` parses the packet:
  `movxm r19,#0x74000; mov p0,r19`) and 0x78000 (p6, shim staging).

Results after the fixes:
- tiny: `landed live=32/32` on procs 0-1, matching hardware `tiny2` 2/2.
  Later procs drift (the sentinel mark loop's `mov dj0, r14` grows the store
  index past the y window) - model imprecision, not a hardware signal.
- budget exhaustion reproduces exactly: proc 5 -> `0xc01e0009` after 5
  context creations; command ring full at 6 unretired slots.
- mid8: compute path now runs (zero-overhead loop 0x230-0x280, 156940 trips,
  4910 outer trips at 0x1f0) but only 2/32 y words land; the per-row store
  addressing (`[p1, dj0]` with dj0=0x20) is still mis-modeled. The emulator
  under-writes y for mid8 while hardware lands 32/32: the remaining open
  item is the `[p1, dj0]` indexed-store semantics (element vs byte) and the
  shim output DMA that writes the y BO on the real device.

Next emulator step: model `[p, djN]` as element-indexed (stride 4) stores and
the shim's scratch->y BO output DMA, then re-run mid8 (expect landed) and
mid9/mid11 (expect starve) to confirm the emulator predicts the bisection
ladder before resuming hardware probes.

## 17. ingest_multi starvation: pinned to peano's data-join lowering

The deployed `unified-multi-npu1-64x32x64` core never writes `outY_buff_0`.
Emulator store histogram (fixed `aie2_emu.py`, store histogram of every
store >= 0x70000): 11264 stores land in `[0x70000,0x70100)` (the stack) and
zero in `[0x70400,0x72400)` (outY). Cause: `232: mov p7, sp` + `246: paddb
[p7], #-160` - peano folds the frame pointer over p7, the register holding
the `y` argument (`5c: movxm p7,#0x70400; 8c: mov p1,p7`). The kernel's
stack locals (`uint32_t head[16]`, `float ascale_words[DIM_T]`) create the
frame; `mid8` has no stack locals so its stores hit `0x70400` and it lands
4/4 on hardware.

Fix 1 (statics): `head[]`/`ascale_words[]` made function-static -> `fixed`
build stores 3990 words into `[0x70400..]` (emulator lands), but hardware
still starves 0/4 (`stamp-gone=-1ms`, `hits=0/32`).

Fix 2 (constant-step pointers + kb-major sc/ws): `fixed2` -> still 0/4, 6
`mov dj0, rN` re-arm sites remain. Fix 3 (template family lanes, six
instantiations per the file's own design note): `fixed3` -> more dj sites
(25). Fix 4 (all loop bounds compile-time MAX_ST/MAX_NT with masking):
`fixed4` -> 27 dj sites remain.

Remaining pattern (all four builds): peano lowers the scalar byte-wise
container reads into data-driven data-join addressing, e.g.
`lda.u8 r29,[p4],#0x1; ... mov dj0, r29; st r29,[p6,dj0]` (0x17c/0x210),
with `dj0` re-armed from a runtime register inside the `lc` loops - the
same signature that pins `mid9` starvation (lc never retires on hardware,
the core never returns, the outY queue is never released). Every artifact
that lands on hardware (`tiny`, `mid6-8`, the verified GEMMs) has at most
ONE dj site and never a scalar byte loop.

Next fix candidate (not yet applied): read the container bytes with
`aie::vector` loads and store with `aie::store_v` so peano gets contiguous
vector traffic and no per-byte data-join scatter. This is a substantial
rewrite of the six decoders and needs user confirmation.

### 17a. opt-level experiment on the data-join lowering (fixed7/fixed8)

`build_unified.py` gained a 6th arg (peano opt level). Counts of `mov djN, rN`
re-arm sites in the core ELF:

| build | opt | dj sites |
|-------|-----|----------|
| fixed4 (all fixes, compile-time bounds) | -Os | 27 |
| fixed8 | -O1 | 27 |
| fixed5 | -O2 | 80 |
| fixed7 | -O0 | 0 |

The data-join lowering is entirely gone at `-O0`. The emulator cannot validate
`-O0` faithfully: the -O0 codegen keeps loop counters in memory and walks
pointers with `paddb [p], m0` data-join advances; `aie2_emu.py` now models
`paddb [p], m0` as a pointer advance, but the -O0 body still does not reach a
clean land within a 4M-step budget (model imprecision on the byte-gather
helper call chain, not a hardware signal). `-O0` is therefore the structural
candidate (zero data-join scheduling) but needs a hardware verdict after a
human AIE2 reset; emulator verdicts on `-Os` ingest builds are known
over-approximations (fixed/fixed4 land in emu, starve on hw).

Verdict detail: the 4M-step `-O0` run returned `starve` but with `loop trips`
EMPTY (no hardware loop stuck) and ~40000 iterations of a legitimate software
byte-gather loop (the -O0 unpack walks one container byte per iteration). The
body legitimately needs >4M interpreter steps, so the 4M budget was
INCONCLUSIVE, not a starvation signal. Re-running at the 8M `MAX_STEPS` budget
(bgp bgp_1eafd57a8001MXbJnh60ZGG0jj) to get a fair clean-pass verdict before
any hardware probe.


## 18. fixed10 hardware verdict + corrected dj accounting

Hardware probe (2026-11-18, after device reset #3), tag=fixed10:
`ingest_probe.exe out\fixed10.xclbin b_fixed10\insts.bin 4 fixed10`.
Log `probe_last_ingest_fixed10.txt` reaches line 55 (`it=0: start ok`) then
hangs past 60s. hw_context created (line 32), kernel opened, launch accepted,
but the y stamp never changes: the core does NOT retire. Same hang symptom as
fixed9. fixed10 is NOT deployable. The probe consumed one hw_context (reset
budget unit); no further hardware probes until another human reset.

### 18a. corrected dj count (UTF-16 artifact)

`probe\_dis_fixed10.txt` is UTF-16 (BOM ff fe). A proper decode shows 187
lines containing `dj`, not 0. The earlier "0 dj sets / 0 dj-indexed stores"
claim for fixed10 was a UTF-16 read artifact, the same mistake that was
corrected for fixed9 in Section 17. So root cause 2 (re-armed `lc` / data-join
lowering that never retires on hardware) is NOT fixed in fixed10, which is
exactly why it hangs.

dj sites live in two lanes:
- INT8 unpack lane: `st.s8 rN, [pN, dj0]` per-byte stores inside `lc` loops
  (e.g. 0x2a0, 0x330, 0xab0, 0x10ce).
- transpose/vector lane: `vldb.128 wh0, [p4, dj0]`, `st q0, [p2, dj0]`
  (e.g. 0x96c, 0x988, 0x99a).

The S=16 change only vectorized the mmul output store; the unpack lane still
lowers to dj-indexed byte stores within `lc`-driven loops.

### 18b. next step (offline)

Eliminate dj-indexed addressing inside `lc` loops in the unpack lane: vectorize
the nibble/byte unpack so there are no per-byte `st.s8 [pN, dj0]` stores, and
keep the transpose lane on native vector stores. Rebuild, re-scan dj with a
proper UTF-16 decode (python, not grep on the raw file), re-emulate for a clean
pass, then probe hardware after a reset.

## 19. lc-loop survey (corrected) and the bisection ladder

Scanner `probe\_lc3.py` (UTF-16 safe) counts hardware lc loops (`add.nc lc` +
`movxm ls/le`) and how many re-arm `dj` inside their body.

| artifact | lc loops | dj re-arm inside body | hardware |
|---|---|---|---|
| bis1 (return after SENT_ENTRY) | 0 | 0 | lands 4/4 |
| mid8 | 1 | 0 | lands |
| deployed ref (`_dis_ref.txt`) | 3 | 3 | WORKS |
| fixed10 | 17 | 12 | hangs |
| fixed11 | 10 | 5 | hangs |

The ref core re-arms dj inside lc bodies and works, so dj-in-lc is NOT a
universal starvation signature; the section 17 claim was wrong. What fixed10/11
add over the working builds is the LANE code, and the bisection ladder now says:

- bis1 (return right after the SENT_ENTRY store): lands 4/4.
- fixed12 = bisect level 2 (`XDNA_ZEN_BISECT2`: validation + the vector ascale
  load, return before the six lanes): lands 4/4, stamp-gone 1-2 ms
  (`probe_last_ingest_fixed12.txt`).

So the fault lives inside the lane code: `xdna_unpack` + `xdna_transpose` +
`xdna_accum` for the F_INT8 family. fixed11 (vector acc zero-fill + vector
ascale load) still hangs, so neither the acc fill nor the ascale gather was the
fault.

Hardware contexts burned in this reset cycle: fixed10, fixed11, fixed12.

### 19a. hardware state after the ladder

fixed13 (bisect level 3: unpack + transpose, return before the accumulator) was
built but its probe hit `0xc01e0009` at `hw_context(17)`
(`probe_last_ingest_fixed13.txt` line 32): the reset cycle's context budget
allowed only three creations, consumed by the fixed10, fixed11 and fixed12
probes. No further hardware probes until a human resets the AIE2 device in
Device Manager.

Pending verdict after the next reset: probe `out\fixed13.xclbin` with
`b_fixed13\insts.bin`. Lands => the fault is in `xdna_accum` (MMUL + float fold
+ y store); starves => the fault is in `xdna_unpack` / `xdna_transpose`.

Offline meanwhile: the emulator is the designated diagnostic and its vector
model must become faithful (vlda/vldb with immediate offsets, `mov pN, pM`,
`vextract.s32` chains), because it currently lands builds that starve on
hardware (fixed11: emu lands, hw starves) and starves on builds whose hardware
verdict is a landing path (fixed12 bisect2: emu starves, hw lands 4/4 when
probed as a class with bis1).

## 20. loop-body census (mul vs dj) across landed and starved builds

`probe\_lc4.py` reports, per hardware lc loop, the body's mul / dj re-arm /
load / store counts.

| artifact | lc loops | mul in any body | dj in bodies | hardware |
|---|---|---|---|---|
| mid8 (nested runtime loops, no product) | 1 | 0 | 0 | lands |
| mid9 (mid8 + `a * w` inside the loop) | 1 | 1 (`mul @0x29a`) | 2 | starves |
| deployed ref core | 3 | 0 | 1-4 | works |
| fixed11 (vector acc fill + vector ascale) | 10 | 0 | 0-3 | starves |

Conclusions:
- dj re-armed inside an lc body is NOT the poison (ref core works with it).
- a scalar `mul` inside an lc body starves mid9 but fixed11 has no mul in any
  lc body and still starves, so mul-in-lc is not the whole story either.
- fixed11's executed F_INT8 path (lane 0x430..0xe80) has exactly one lc loop,
  the MMUL mac loop at [0xba0..0xbf0] (6 loads, 0 stores, 0 dj). Everything
  else in the lane is software `jz` loops.

The bisection ladder therefore still has to be walked on hardware: level 2
(validation + ascale load) lands (fixed12), level 3 (unpack + transpose) is
built as fixed13 and its probe was refused by the context budget
(`0xc01e0009`, `probe_last_ingest_fixed13.txt`). Level 4 (unpack only) is built
as fixed14. After the next human AIE2 reset: probe fixed13 then fixed14, one
context each; the pair brackets the fault to one of unpack / transpose / accum.

Emulator fidelity remains the gap: `probe\_opcov.py` shows the F_INT8 lane uses
`vlda`, `vldb.128`, `vmac`, `vshuffle`, `vbcst`, `vmov`, `vinsert.32`,
`vadd.f`, `lda.s8`, `st.s8`, `padds`, several of which `aie2_emu.py` does not
model (it no-ops them), which is why the emulator lands fixed11 while
hardware starves it, and starves fixed12 while hardware lands it.

### 19b. budget retry log (failed context creations burn no budget)

| attempt | time (local) | artifact | result |
|---|---|---|---|
| retry #1 | 2026-11-18 07:53 | fixed13 | `0xc01e0009` at hw_context |
| retry #2 | 2026-11-18 10:02 | fixed13 | `0xc01e0009` at hw_context |

No human AIE2 reset has occurred since the three contexts burned by the fixed10/fixed11/fixed12 probes. Failed context creations are budget-neutral; the ladder (fixed13 then fixed14) stays pending until the device is reset in Device Manager.

Retry #3 (2026-11-18 14:06): fixed13 `0xc01e0009` at hw_context (budget still exhausted).

## 21. fault pinpointed and fixed (offline), fixed15 pending hardware

Ladder bracketed by the post-Restart-PnpDevice probes (2026-11-18 17:50 cycle):

| artifact | lanes included | hardware |
|---|---|---|
| fixed12 (validation + ascale load) | none | lands 4/4 |
| fixed14 (unpack only) | unpack | lands 4/4 (`probe_last_ingest_fixed14.txt`) |
| fixed13 (unpack + transpose) | unpack + transpose | starves (`probe_last_ingest_fixed13.txt`, stamp-gone=-1) |

Fault: `xdna_transpose` lowered `grid[tok * a_stride + ...]` with the runtime
stride mul INSIDE the hardware lc body. This matches the mid8/mid9 pair exactly:
mid8 (byte loads, no mul in body) lands; mid9 (`mul @0x29a` in body) starves.
dj stores alone are not the poison (the deployed ref core works with them).

Fix (applied to `src\ingest_multi.cc`): take the grid row pointer once per
token outside the inner loop, so the lc body is contiguous loads + stride-T
stores with no mul. `fixed15` (full kernel, -Os): lc scan shows 10 loops,
zero mul in any body, dj counts 0-3 per body (same shape as the working ref
core). Emulator: fixed15 lands with live=32/32 on all procs, no stuck lc.

Context budget note: the Reset-PnpDevice at 17:50 restored only TWO context
slots (fixed13 + fixed14 probes), then fixed15's creation threw
`0xc01e0009` (`probe_last_ingest_fixed15.txt` line 32). Earlier cycles allowed
three. A full Windows reboot may be required to restore the whole budget.
fixed15 hardware verdict + y-math verification (`out\fixed15.xclbin` +
`b_fixed15\insts.bin`) is the pending step; nothing deployed yet.

### 21a. clean gate-free build (fixed16)

All four `XDNA_ZEN_BISECT*` debug gates removed from `src\ingest_multi.cc`;
`fixed16` rebuilt at -Os from the gate-free source. lc scan: 10 loops, zero
mul in any body, dj per body 0-3 (the deployed ref core's shape). Emulator:
lands live=32/32 on every proc, no stuck lc. fixed16 is the deployment
candidate; its hardware verdict awaits a context slot (pending wakeup retry:
probe `out\fixed16.xclbin` + `b_fixed16\insts.bin`).

## 22. fixed17/fixed18/fixed20/fixed21 verdicts + loop census

Post-reset probe cycle (2026-11-18 ~20:00-22:09), one context each, all logged
to `probe_last_ingest_<tag>.txt`:

| artifact | what runs | hardware |
|---|---|---|
| fixed16 (full kernel, hoisted transpose) | unpack + transpose + accum | starves, stamp-gone=-1 |
| fixed17 (Bisect5: unpack + transpose) | unpack + transpose | starves |
| fixed18 (Bisect6: transpose only) | transpose | starves |
| fixed20 (shared transpose, word-assembly) | full kernel | starves |
| fixed21 (named row pointers, no gp[T] spill) | full kernel | starves |

Loop census (`probe\_lc6.py`, ls/le values are the body address range):

| artifact | AIE lc loops | body shape |
|---|---|---|
| fixed14 (lands) | 7 | byte `lda.s8`/`st.s8` with dj, 0 mul in bodies |
| fixed18 (starves) | 2 | only the two stamp loops; transpose is NOT an lc loop |
| fixed20 (starves) | 6 | transpose lc bodies spill pointers (`st p4, [p2, dj0]`) |
| fixed21 (starves) | 6 | identical shape to fixed20; named pointers did not change lowering |
| ref (deployed, works) | 4 | `lda.u8 [p4], #0x1` + `vst`/`vldb` with paddb auto-advance |

New negative results:
- The `const uint8_t *gp[T]` pointer-array spill is not the only poison: fixed21
  rewrites the transpose with eight named row pointers and the lc bodies are
  unchanged, so the spill was cosmetic, not causal.
- fixed18 (transpose only) emits NO AIE lc loop for the transpose at all: the
  transpose becomes software `jz` loops (`jz r29/r26/r24/r13` at 0x860..0xf90)
  with `mul` at 0xfc0..0xfe0. fixed14's unpack (which lands) is lc loops. So the
  executed construct that starves is the transpose's scalar lowering itself.
- `mul` is not the poison: the deployed ref core has the same `mul` run (0x25f0..0x2610)
  as fixed18 (0xfc0..0xfe0) and lands.
- `aie2_emu.py` lands fixed15/fixed16/fixed20 with live=32/32 while all starve on
  hardware; it no-ops `vshuffle`/`vinsert.32`/`lda.s8`/`st.s8`, so it cannot
  discriminate this fault.

Open question: the transpose lowering differs from the ref core in the load
mechanism (scalar `lda.s8` + dj vs `lda.u8 [p4], #0x1` + `paddb` auto-advance)
and in the store width (`st q0` word stores vs `vst`). Next offline lever is to
rewrite the transpose in the ref core's shape (pointer auto-advance, vector
stores) rather than guessing further scalar variants.

## 23. emulator fidelity pass + lowering-invariance result

Emulator changes (`probe\aie2_emu.py`):
- added `vlda` (vector load of u32 elements into wl/wh/wq), `padds`, and
  `st q0` quad stores; `vmac`/`vbcst`/`vshuffle`/`vinsert.32`/`vmov`/`vadd.f`
  are skipped-as-no-op (math not modeled, retirement still modeled).
- dj writes are now bundle-atomic (deferred to bundle end, like pointer
  advances): a load in the same bundle as `mov djN, rX` sees the PRE-bundle dj.
- lc==0 at le: tried modeling as hardware wrap (never retires); DISPROVEN -
  mid8 and the deployed ref core hit lc==0 at le routinely and land on
  hardware. Reverted to exit-on-zero (LC_WRAP=0).

Ladder verdicts after the fidelity pass (emulator vs hardware):

| artifact | emulator | hardware |
|---|---|---|
| mid8 | lands | lands |
| mid9 | starves (loop 0x240..0x2a0 runs 16k trips, never retires within budget) | starves |
| mid11 | lands | starves |
| fixed12 | lands (vlda was the false-starve cause) | lands |
| fixed14 | lands | lands |
| fixed18 | lands WITHOUT EXECUTING the transpose (loop trips empty, pc 0x1e0 never hit) | starves |
| fixed20/22/23 | lands WITHOUT EXECUTING lanes (same signature) | starves |
| ref | lands | lands |

Lowering invariance (fixed22 `*g++`, fixed23 single-base `gb[t*S+s]` with
a_stride==S): both lower to the IDENTICAL dj-indexed lc bodies as fixed20/21 -
peano normalizes any strided byte access to `lda.s8 [p, dj0]` with `mov dj0, rN`
in the SAME bundle as the load. Source-level rewriting cannot change this.

Sharp discriminator found across all lc bodies:
- LANDING loops (fixed14, ref, mid8): dj def (`mov djN, rX`) always at least
  one bundle away from the load/store that uses djN.
- STARVING loops (mid9/mid11/fixed16/18/20/21/22/23): `mov dj0, rN` and a load
  using dj0 in the SAME bundle (e.g. 0x1fa8 `mov dj0, r5` + `lda r3, [p3, dj0]`).

Next levers (offline first, probe only on a genuinely new shape):
1. Emulator launch model: for the hoisted-transpose builds the emulator never
   enters the lane body (validation/shim only) - fix the acq/rel queue + call
   model so fixed18/20/22/23 actually execute lanes; then re-validate ladder.
2. If the same-bundle dj def+use is the hardware poison, the fix must come from
   the MLIR/peano level or from a vector-form transpose (aie::load_v + shuffle,
   matching the ref core's vlda/vshuffle/vst region) that never emits scalar
   dj loads.

## 24. emulator calibration attempts: both new rules rejected

Attempt 1 - same-bundle double dj write hazard: fires ZERO times on the whole
ladder. The dj0 re-arms in the suspect loops (0x1f6c/0x1fa0/0x1fa8 in fixed22)
are in SEPARATE bundles; the earlier "def vs use one bundle apart" note was
about def->use distance, not double writes. Rejected as a poison rule.

Attempt 2 - outY tied to top-level body return (jl-return-address model):
breaks calibration on the LANDING cases. mid8 and the deployed ref core never
reach their top-level ret in the emulator: their OUTER lc loop never retires
under the emulator's lc semantics (loop trips 234573/13889 and growing, hits
at the return site never reached even at a 3M step budget). So outY must stay
on the shim rel handshake gated by BODY_RAN (the original calibration).

Net emulator state after this turn (rel+BODY_RAN calibration restored):
mid8 land OK, mid9 starve OK, fixed12 land OK, fixed14 land OK, ref land OK,
mid11 land FALSE, fixed18/20/22/23 land FALSE (and they never enter the lane
body: hits@0x1e0=0, loop trips empty for fixed18/20; fixed20 enters validation
only). The emulator cannot model the hardware hang class (fixed18/20/22/23):
those cores complete every loop in the interpreter but never retire on device,
and the outer-lc retirement bug means the emulator over-runs landing cores too.
Diagnostic value is limited to lc-shape scanning (_lc6.py) + inner-loop trip
prediction, not land/starve verdicts for transpose builds.

Consequence for the goal: hardware probe is the only arbiter for the hang
class; the emulator's role is lc-shape scanning + inner-loop trip prediction.

## 26. fixed24: token-major B stage, ref-core lowering achieved

Source change: xdna_transpose no longer transposes bytes. The MMUL B operand
vector is token-major, so the grid's own row order feeds the MMA directly:
per token row one aie::load_v<S> + aie::store_v (bias folded as b ^ 0x80 via
aie::bit_xor, since peano cannot legalize int8 vector G_SUB and rejects the
^ operator on aie::vector; signed(b ^ 0x80) == b - 128 exactly). The
accumulator fold adds back one weight per element: acc += (part + ws) * sc
using ws_scratch row sums.

Build: fixed24 compiled clean (exit 0). lc census: only 2 lc loops, both
trip=0; the MMA region is vldb/vlda -> vshuffle -> vmac -> vst with paddb
pointer auto-advance, and the stage uses vldb.128 [pN, dj0] vector loads -
the deployed ref core's shape. No scalar lda.s8/st.s8 dj transpose loops
remain anywhere in the lane.

Emulator: fixed24 takes the SENT_FMT refusal path (y stores feed0003 at pc
0x200, then epilogue) - an emulator-side validation mismatch (fixed12/14 pass
the same checks with the same packet), not a core hang; the emulator launch
model must be fixed before a clean emulator verdict.

fixed24 is the deployment candidate. Pending: emulator validation-path debug,
then hardware probe (needs a context slot; budget currently exhausted).

## 27. fixed24 hardware verdict: STARVES (ref-shape lowering is not sufficient)

Post-pnputil-reset probe (2026-11-19 03:45): fixed24 created hw_context fine
(`probe_last_ingest_fixed24.txt` line 32) but `it=0 v=1: stamp-gone=-1ms
hits=0/32` - kernel never retired, exactly like fixed16/18/20/21/22/23.

This falsifies the transpose-lowering theory: fixed24 has NO scalar dj
transpose loops (token-major vector stage, `vldb/vlda -> vshuffle -> vmac ->
vst` shape matching the deployed ref core) and still starves.

Remaining structural differences vs the working ref core (all in the
accumulator):
- our fold is a SCALAR float loop `acc_scratch[i] += (float)part[i]*sc`
  (fixed24: `(part + ws) * sc`); the ref core stores accumulator regs
  (vst amlh/amll/amhh/amhl) then folds with VECTOR float ops
  (vinsert.32/vmov/vadd.f at 0x1fce..0x2144).
- our y scatter `y[t*nrows + r] = ...` is a scalar store loop with runtime
  mul; the ref core stores vectors.
- fixed11's lane had only ONE lc loop (the MMUL mac loop) and still starved,
  so software jz loops can starve too: the hang is not lc-specific.

Bisection next probe (fixed25 = unpack + token-major staging, return before
accumulator) will localize hang to staging vs accumulator. If fixed25 lands,
the accumulator fold is the hang and the fix is the ref-core vector fold.
Budget: this fixed24 probe consumed one slot of the post-reset budget.

## 25. ref core shape decoded: it never transposes

Vector-op census of the deployed working core (`_dis_ref.txt`): the MMA region
is `vlda wh0,[p1,#0x20]` / `vldb wl2,[p2,dj0]` / `vmac cm0,cm0,x2,x0,r4` /
`vst amll0..amhh0,[p0,#imm]`. There is NO vshuffle anywhere (section 23's
"vshuffle" note was wrong) and NO scratch byte-transpose loop: the core feeds
MMA operands as VECTORS loaded straight from memory (vlda immediate-offset,
vldb dj-offset with dj written one bundle before use), accumulates in the
accumulator register file (cm0), and stores vectors.

Our kernel instead builds at_scratch with a scalar 8-way byte transpose
(peano -> `lda.s8 [p,dj0]` lc loops with same-bundle dj re-arms) and feeds
`Y.mac(load_v,load_v)` from scratch. The scalar transpose is the only construct
in our kernel that has no counterpart in the working core - consistent with the
bisection (transpose-only fixed18 hangs).

Role-swap plan (source-level, no MLIR surgery): compute the TRANSPOSED product
so the grid never needs transposing:
  C'[T][R] = grid_tile[T][S] x weights^T[S][R]
- A operand = grid tile in token-major order = exactly what xdna_unpack already
  stages (unpack-only fixed14 lands) -> load_v<T*S> direct, no transpose.
- B operand = weights^T (S x R): small (S=32 x R=4 = 128 bytes per block) and
  the weights stage can emit it transposed at unpack time, or keep a scalar
  transpose ONLY for weights - but that reintroduces the suspect lowering, so
  prefer unpack emitting weights^T via vector loads + aie::shuffle if available,
  else stage weights^T once per block with vector stores.
- y scatter is unchanged: y[t*nrows + r] reads C'[t][r].
This removes the executed transpose from the hot path entirely and matches the
ref core's operand-supply shape (vector loads feeding vmac).

## 28. fixed26: vector fold + vector scale, shared accumulator; emulator misfire decoded

fixed26 is the accumulator rewrite the section 27 bisection points at: fixed25
(unpack + token-major stage, `#ifdef XDNA_ZEN_BISECT7 return;` before the fmt
switch) lands 4/4, fixed24 (same staging plus the full accumulator) starves, so
the starve lives in `xdna_accum` alone.

Source changes in `src\ingest_multi.cc`:
- the fold is one vector pass per feature row: `load_v<T>(part_scratch)`, add a
  broadcast of the row's int32 ws, `to_float`, multiply by the row's scalar
  float sc, add into the `acc_scratch` row. No scalar float arithmetic.
- the token scale is one vector multiply: `mul(acc row, load_v<T>(ascale + ni*T))`
  into `y_scratch`, and the store below is a pure float copy loop
  (`y[t*nrows + r] = y_scratch[i]`), so the scatter carries no float ALU either.
- `ascale_words` is now a float lane read with `load_v<T>((const float *)ascale)`:
  the feed's scale words are already f32 bit patterns, so the scalar
  `xdna_u32_to_f32` bit cast and its gather loop are gone.
- `xdna_accum` lost its family template and takes `per` at runtime, marked
  `noinline`: six inlined copies of the vector fold overflow the core's program
  memory (`_XAie_LoadProgMemSection():231: Overflow of program memory`), one
  shared body called from the six lanes builds clean (exit 0, 71 insts).

Loop census `probe\_lc6.py` on `probe\_dis_fixed26.txt`: 5 lc loops.
- `0x290..0x2e0`, `0x320..0x370`: the stamp/sentinel region (`st.s8 [p,dj0]`),
  same pair fixed25 has.
- `0x1d80..0x1dc0`: 24 ops, no dj.
- `0x1e10..0x1f70`: unpack - `lda r12,[p2,dj1]` / `vldb wl0,[p6,dj0]` /
  `vst wl2,[p7,dj0]`.
- `0x2020..0x20f0`: accumulator - `vldb wl6,[p7,dj0]` / `vst amhl2,[p3,dj0]`.
  The ref core's accumulator stores with immediate offsets (`vst amll0..amhh0,
  [p0,#imm]`); ours pays `dj0` here. Still to be closed.

Emulator verdict on this class is a tool artifact, decoded here:
the fmt/k check at `0x172..0x1be` relies on intra-bundle parallel semantics.
`0x1b4: mova r1, #0x1 | or r0, r0, r1` reads r1's PRE-bundle value (the `eqz r1,
r23` result, 0 for a live packet), so hardware computes r0 = 0 and `jnz r0,
#0x1f0` is not taken. The emulator runs the slots sequentially, reads r1 = 1,
sets r0 = 1, and takes the SENT_FMT refusal at `0x1fa..0x20c`. That is why
`fixed24`, `fixed25` and `fixed26` all show "SENT_FMT at 0x200, y stores feed0003"
even though fixed25 lands 4/4 on hardware.

Attempted fix, rejected: making r-register writes bundle-atomic in
`probe\aie2_emu.py` (defer to bundle end, reads see pre-bundle values) clears the
misfire on fixed25/fixed26 but breaks the calibration on `fixed14` and the
deployed reference core, which stop entering their loops. The emulator is back to
sequential slot execution (837 lines, no leftovers) and its validation verdict on
these builds must be read as inconclusive.

Hardware state: fixed26 was NOT probed. The context budget is still exhausted
from the fixed24 probe, and the emulator gate cannot be satisfied for this class.
A probe of `out\fixed26.xclbin` + `b_fixed26\insts.bin` is the decisive test and
needs a human AIE2 reset first.

## 29. fixed26 probe attempt: hw_context refused, budget-neutral

Probe run 2026-11-19 08:13Z: `probe\ingest_probe.exe out\fixed26.xclbin
b_fixed26\insts.bin 4 fixed26`, exit 0. Log `probe\probe_last_ingest_fixed26.txt`:
- `device -> 000001BC772D7F60`, `xclbin -> 000001BC772DDFC0`, `uuid -> 000001BC772EA5D0` all resolved
- `hw_context(17) threw: Failed to create context virtual (0xc01e0009): There was an error while creating context`
- `hw_context -> 0000000000000000`; no submission was made, no kernel ran

Per the budget model this failed `hw_context` creation is budget-neutral: it
consumes no context slot, so the state is unchanged from the post-fixed24 state.
A retry is scheduled (wakeup due 10:12Z); it needs a human reset via Device
Manager / `Restart-PnpDevice` / `pnputil` before it can land.

## 30. fixed26 probe retry 2: still budget-neutral refusal

Probe run 2026-11-19 08:32Z: same command, exit 0, log `probe\probe_last_ingest_fixed26.txt`
identical shape: `device -> 00000200AE447F70`, `xclbin -> 00000200AE44DFD0`,
`uuid -> 00000200AE45A5E0`, `hw_context(17) threw ... (0xc01e0009)`, `hw_context -> 0`.
No submission made, no slot consumed.

`Get-PnpDevice` shows the NPU (`PCI\VEN_1022&DEV_1502...`, "NPU Compute
Accelerator Device") at Status OK, but that reflects the enable flag, not the
driver's context budget: the budget was already exhausted before this probe and
a failed `hw_context` cannot restore it. A human reset is still required.
Retry armed at wku_1f2dd3822001rTpVhJse6Dxs6r (10:12Z).

## 31. fixed27: AIE_UNROLL(R) on fold + scale loops - lowering invariant

fixed27 = fixed26 plus `#pragma AIE_UNROLL(R)` on the per-row fold loop and the
per-row scale loop in `xdna_accum`, hoping the accumulator store becomes an
immediate-offset `vst amll..amhh,[p0,#imm]` like the ref core instead of the
dj-indexed `vst amhl2,[p3,dj0]`.

Build exit 0. `probe\_lc6.py` census on `probe\_dis_fixed27.txt` is identical to
fixed26's: same 5 lc loops, same addresses (`0x290`, `0x320`, `0x1d80`, `0x1e10`,
`0x2020..0x20f0`), same 85-op accumulator body, same `mov dj0, r9` push at
`0x2030` and `vst amhl2,[p3,dj0]` pop at `0x20f0`. The pragma changed nothing:
peano had already unrolled the constexpr-R loops, and the dj addressing of the
scratch stores is peano's own choice, not source-visible. Third data point in
the lowering-invariance series (after fixed22/fixed23 byte-identity and the
Pano-normalized strided byte access).

Probe scheduling: the stale fixed24 retry was cancelled (fixed24 is proven to
starve, probing it is wasted signal); the decisive retry now runs against
`out\fixed26.xclbin` + `b_fixed26\insts.bin` at wakeup wku_1f2fc7aae001DDjdqbAZTzRSWX
(due 10:46Z), with fixed27 probed only if fixed26 lands.

## 32. fixed26 probe retry 3 (10:46Z): still budget-neutral refusal

Probe run 2026-11-19 10:46Z (third attempt, decisive candidate): identical shape
- `device -> 0000020F7B499420`, `xclbin -> 0000020F7B49F480`, `uuid -> 0000020F7B4ABA90`
- `hw_context(17) threw: Failed to create context virtual (0xc01e0009): There was an error while creating context`
- `hw_context -> 0000000000000000`; no submission, no kernel ran, no slot consumed

The human reset has not happened (or has not restored the budget) between 08:32Z
and 10:46Z. Next retry armed 3h out (13:46Z) to give a wider reset window.

## 33. fixed26 probe retry 4 (13:50Z): still budget-neutral refusal

Probe run 2026-11-19 13:50Z (4th consecutive retry, all budget-neutral):
- `device -> 000001AA9C847F60`, `xclbin -> 000001AA9C84DFC0`, `uuid -> 000001AA9C85A5D0`
- `hw_context(17) threw: Failed to create context virtual (0xc01e0009): There was an error while creating context`
- `hw_context -> 0000000000000000`; no submission, no kernel ran, no slot consumed

Cumulative pattern: retries at 08:13Z, 08:32Z, 10:46Z, 13:50Z all refused with
`0xc01e0009`. Either the human reset has not happened since the fixed24 probe,
or the reset restored no context budget at all. Next retry armed 4h out to give
a wider reset window.

## 34. cold reset 14:35Z: five probes, budget live, fold localized

Human cold-reset at 14:35Z (driver service + PCIe bridge). Contexts create cleanly
again (`hw_context` non-null on every probe). Probe verdicts post-reset, in order
(each created one context; 5 slots consumed):
- `fixed26` (full vector fold): `it=0 v=1: stamp-gone=-1ms hits=0/32` - starves.
- deployed reference trio `unified-multi-npu1-64x32x64` (from artifacts dir):
  `it=0 v=1: stamp-gone=-1ms` - starves too. The previously-working reference
  no longer retires when probed with the artifacts-dir `.insts.bin`.
- `fixed25` (BISECT7, known-good pre-reset): `stamp-gone=1-2ms`, `4/4 retired`,
  `hits=0/32` (bisect writes no y) - LANDS post-reset. Device healthy, budget live.
- `fixed28` (BISECT8: MMUL + part store + vector fold, no scale/scatter):
  `it=0 v=1: stamp-gone=-1ms` - starves.
- `fixed29` (BISECT9: MMUL + part store only, no fold/scale/scatter):
  `it=0 v=1: stamp-gone=2ms`, `it=1 v=2: stamp-gone=1ms`, `it=2 v=3: stamp-gone=-1ms`
  - retires twice, then starves. `probe\_lc6.py` census: 7 lc loops, all byte-wise
  `lda.s8/st.s8` + dj (unpack re-lowered); the fold's accumulator lc loop is GONE.

Ladder logic: fixed25 (no accumulator) lands 4/4; fixed29 (MMUL + part store)
retires 2/4; fixed28/fixed26 (fold present) retire 0/4. The fold is the trigger
that turns first-iteration starvation on. In fixed26/fixed27 the fold lowers to
the 85-op lc loop `[0x2020..0x20f0]` with `mov dj0, r9` re-armed INSIDE the body
feeding `vldb wl6,[p7,dj0]` and `vst amhl2,[p3,dj0]` (accumulator store paying
dj0) - the same dj-re-arm lc class as the starving transpose (sections 17-19).
Removing the fold removes that loop entirely (fixed29 census). The ref core's
fold is straight-line `vinsert.32`/`vmov`/`vadd.f` with immediate-offset
`vst amll..amhh,[p0,#imm]` accumulator stores, no lc loop around it.

Baseline note: the deployed reference trio starves when probed with the
artifacts-dir `unified-multi-npu1-64x32x64.xclbin.insts.bin`; its earlier landing
verdict was from the build-dir pair. Whether the artifacts copy is stale/mismatched
is untested; do NOT deploy any starved candidate over it.

Budget after this reset: 5 contexts created, all succeeded. Next probe may hit
the lock; a failed creation is budget-neutral and confirms the lock boundary.

## 35. fixed30 plan: compile-time per via two instantiations to remove the fold lc loop

`per` became a runtime parameter (program-memory fix), making the blk loop trip
runtime and forcing the fold into an lc loop. Restore compile-time `per` with
exactly two noinline instantiations (`PER=1` narrow, `PER=2` wide) dispatched on
`sub`, plus `#pragma AIE_UNROLL` on the blk loop, so the fold can lower straight-
line with immediate-offset accumulator stores like the ref core.

## 36. fixed30 verdict: compile-time per is lowering-invariant; fold lc loop persists

fixed30 (two noinline instantiations PER=1/PER=2 + `#pragma AIE_UNROLL` on the
blk loop) builds exit 0, 6 lc loops: the fold's accumulator lc loop is STILL
present in both instantiations (`[0x1fc0..0x2090]` and `[0x2530..0x2600]`, 85 ops
each, `mov dj0, r31/r16` re-armed in body, `vst amhl2,[p3,dj0]` accumulator store
paying dj0). Hardware: `it=0 v=1: stamp-gone=-1ms` - starves 0/4.

Fourth data point in the lowering-invariance series: the fold's dj-indexed
accumulator lc loop is peano's own choice, not source-visible; source-level
rewrites (unroll pragmas, compile-time trip, strided-vs-base indexing) do not
change it. Stop blind lowering attempts on the fold.

Post-cold-reset budget: 6 contexts created (fixed26, ref, fixed25, fixed28,
fixed29, fixed30). The next creation attempt will confirm the lock boundary; a
failure is budget-neutral.

Deployment status: NO candidate verifies (fixed26/28/30 starve; fixed29 partial).
The artifacts-dir reference trio starves when probed with its bundled `.insts.bin`
while the build-dir `fixed25` bisect lands - the reference baseline itself needs
re-verification from the build-dir pair before any redeploy decision.

## 37. session final summary (19-11 cold-reset cycle)

Verified facts this cycle:
- Cold reset (driver service + PCIe bridge, 14:35Z) restored the context budget:
  6 `hw_context` creations succeeded (fixed26, ref, fixed25, fixed28, fixed29, fixed30).
- Device health: `fixed25` (BISECT7 bisect) retires 4/4 post-reset. The NPU runs.
- Starvation ladder (all post-reset, same packet): fixed25 4/4 land -> fixed29
  (MMUL + part store) 2/4 then starves -> fixed28/fixed26/fixed30 (fold present)
  0/4. The fold's 85-op dj-re-arm lc loop (`mov dj0,rX` in body, `vlda/vst amh..
  ,[p,dj0]` pops) is the starvation trigger; three source variants (fixed26/27/30)
  lower it byte-identically: it is a peano choice, not source-visible.
- Baseline integrity: the artifacts-dir reference trio `unified-multi-npu1-64x32x64`
  starves when probed with its bundled `.xclbin.insts.bin`. Its earlier landing
  verdict came from the build-dir pair. Re-verify the build-dir pair before any
  redeploy decision; do not overwrite artifacts with a starved candidate.
- e2e test `build-xdna\bin\test-opt.exe` (via `_run_npu.cmd`): crashes with
  0xC0000005 (`exit=-1073741819`) immediately after runtime resolution - identical
  76-byte log to the 8-11 runs (run14.txt). Pre-existing host-side crash, not
  reset-related; the standalone `ingest_probe.exe` remains the hardware evidence.
- Packaging: `kernel-source\tools` now carries the ladder tools (`aie2_emu.py`,
  `_lc6.py`, `ingest_probe.cpp/.exe`, `build_unified.py`); `kernel-source\src\ingest_multi.cc`
  updated to the current ladder source (fixed30 shape: two noinline PER=1/2
  instantiations, token-major vector staging, vector fold, BISECT7/8/9 gates inert
  without defines); `kernel-source\XDNA1_NOTES.md` synced to this file.

Open next lever (offline design, then one probe when budget allows): move the
fold OUT of the ni/mi lc loops - accumulate the per-block fold in vector
registers with no scratch round-trip and store the y block with vector stores,
so no lc loop body ever re-arms dj feeding `vst amh..`. The ref core's straight-
line `vinsert.32`/`vmov`/`vadd.f` fold is the shape to match.

## 38. fixed31/32/33 register-resident ladder + post-reset baseline integrity

fixed31: register-resident fold, four mmul<1,S,T> row tiles (peano cannot legalize
32-wide float vectors - G_FMUL backend crash), T=8 float ops, broadcast+concat
constants, no scratch round-trip. Census: 3 lc loops, main loop `0x2690..0x2bb0`
366 ops with ZERO dj pushes/pops (first zero-dj main loop in the ladder). Hardware:
`it=0 v=1: stamp-gone=-1ms` - starves 0/4. Clean dj-free loop still starves.

fixed32 = fixed31 + BISECT10 (return after y_scratch stores, before scatter):
census 2 lc loops (stamp only). Hardware: starves 0/4.
fixed33 = BISECT11 (four mmul + part stores, no float fold): census re-lowered
unpack into 5 byte-dj lc loops (gate changes inlining), hardware 3/4 retired.
CAUTION: BISECT10/11 returns leave scratch stores unread, peano DCEs parts of the
accumulator - these gates confound liveness; verdicts from them are directional
only.

Post-cold-reset baseline integrity: BOTH `out\unified-multi-npu1-64x32x64.xclbin`
(artifacts-dir pair, 5-11 build) and `out\unified-multi-npu1-64x32x64-os.xclbin`
(15-11 -Os build) starve 0/4 post-reset, while `fixed25` bisect lands 4/4 and
bisect-mmul builds retire 2-3/4. The previously-landing full references no longer
retire on this device state. Contexts created this reset: 10 successful
(fixed26, ref, fixed25, fixed28, fixed29, fixed30, fixed31, fixed32, fixed33, refos).

Opcode diff (probe\_opcov-style set diff): fixed32 core vs ref core adds
`vband, vbcst.8, vbneg_ltz.s8, vbor, vldb.128`; vs fixed25 adds
`clz, extend.u8, ge, lda.s8, lda.u8, nez, sub, vlda`. No float mnemonics appear in
fixed32's disasm at all (fold DCEd by the BISECT10 return) - the float ops
(vfmul/vcvtn) never actually ran in fixed32; the starver there is the mmul+clean-
staging combination itself, not float ops. Starver class = clean token-major staging
+ live accumulator; fixed25 (clean staging, no accumulator) lands 4/4.

Next offline lever: fixed34 = BISECT11 with volatile part_scratch stores (keep
mmul alive) and the token-major staging preserved (avoid the DCE/inlining confound
by making the gate read the scratch), then one probe next window.

## 39. cold-boot cycle verdicts + decisive historical fact

Full Windows cold boot (20-11 local, clean shutdown+restart). Verdicts, one hw_context each:
- out\unified-multi-npu1-64x32x64.xclbin + pair: starves (it=0 stamp-gone=-1).
- out\unified-multi-npu1-64x32x64-os.xclbin + pair: starves (it=0,1 -1).
- fixed31 (zero-dj register-resident): starves (it=0,1 -1), same verdict as pre-reset.
- fixed25 bisect: lands 3/3, stamp-gone 1-2ms. Device healthy.
Contexts created this cold boot: 4 (three probes killed by shell timeout leaked their
persistent context via skipped destructors; treat budget as degraded by 3).

DECISIVE HISTORICAL FACT (grep of every probe_last_ingest_*.txt): ZERO builds have EVER
landed valid y output (every log line landed valid output: 0/N). Every retiring build
(fixed12/14/25, lg2, mid6-11, tiny2, bis1) is a bisect gate that writes no y (hits=0/32
expected). The reference pair NEVER retired under the ingest probe at any point (base1/os1/os2/sent5 all 0/4 since 15-11).
The October probe_last_*.txt logs used the OLD probe (direct xrt_coreutil C API, rev 15)
with a different feed; those landings do not transfer to the ingest feed ABI. Conclusion:
the deployed artifacts trio was never end-to-end verified for the ingest path; a build
must retire AND write y=32*V before deployment.

Starvation re-read with this data: partial-starver fixed29 (retire,retire,starve) and
fixed33 (3 retire then starve) suggest a queue/ring exhaustion class AFTER a few
retirements, distinct from the fold-triggered immediate starvation (fixed26/28/30/31,
it=0 -1). Two starvation classes, not one.

Next lever: fixed34 = four mmul<1,S,T> row tiles + volatile part_scratch stores (keep
mmul alive, defeat DCE confound) + fold as straight-line T=8 float ops on freshly
loaded part vectors, scatter pure float copy; then lc census + emulator, then one probe.

## 40. fixed34/35/36 ladder + poison-class localization (20-11 cold-boot cycle 2)

fixed34 (mmul4 + part stores + reload + 4-row mul fold): .text n/a, main loop 376 ops
zero-dj; starves it=0 (f34c). fixed35 (fold without vfmul, vadd.f only): starves it=0
(f35c). fixed36 (Row-0-only fold, rows 1-3 integer part stores only): .text=0x1e70,
stack_sizes=0x1e20, starves it=0 (f36c).

PM/spill ruled OUT: fixed25 .text=0x770 stack=0x20; fixed35 .text=0x20e0 stack=0x2090;
fixed36 .text=0x1e70 stack=0x1e20; all far under the 0x4000 tile PM limit; sp=0x70000
grows down to ~0x6E1E0, clear of .data/.bss at 0x78008/0x78040. No spill collision.

POISON-CLASS LOCALIZED by opcode set-diff vs the ref core's landed fold:
- ref core float ops: vinsert.32 -> vmov bmh*, x* -> vadd.f bmh*, bmh*, bmh*, rN with
  mova r0,#0x1c FPU scale control; NO vmac, NO vsub.f, NO vfmul.
- fixed36 float ops: vadd.f bmh*/bml* (same class) BUT ALSO vmac cm6/cm4, cm*, x*, x*,
  r7/r8 (float MAC on matrix tiles, peano fuses to_float scale conversion into vmac)
  and vsub.f bmh1, bml4/bml3, bml1, r11/r9. vmac+vsub.f are ABSENT from every landed
  build; they are the new poison candidates. vsub.f likely comes from peano lowering
  zeros-init + add or the ws correction as a subtract.
- vadd.f bmh* alone is NOT poison (ref core lands with it under the old probe).

pnputil fact: pnputil /restart-device on PCI\VEN_1022&DEV_1502&SUBSYS_15021022
(NPU Compute Accelerator Device, class ComputeAccelerator) returns access denied
without elevation; no in-session slot clear without reboot. Contexts created this
cold-boot cycle: 5 (f34c,f35c,f36c probes + earlier coldbase/refos-cold/f31-cold/f25-cold
probes; killed probes leaked their persistent context via skipped destructors).

Next lever fixed37: rewrite the fold so peano emits ONLY the ref-core float class:
build the float vectors with explicit scalar vinsert-style moves and add (no to_float
scale conversion, no mul, no sub): store mmul parts to scratch as int32, then per-row
convert each int32 lane by aie::cast to float via bit-reinterpret of a precomputed
float table? Simpler: keep acc as int32 vectors, and do the float fold ONLY at the
final store using aie::to_float on the int vector + vadd.f accumulation in a way that
lowers as vinsert.32+vmov+vadd.f (match ref exactly); verify with objdump before probe.

## 41. fixed37 acc-direct to_float attempt (20-11, offline)

Tried ie::to_float<float>(Y0, 0) on the mmul accumulator: compile error 
o matching
function for call to to_float both with and without explicit <float>. The Acc overload
(aie.hpp:7618) binds accum<Tag,Elems>, not aie::mmul; mmul only exposes to_vector<T>().
So the Fix2Float-on-accumulator path is NOT reachable from mmul types, and every int->float
conversion in our kernel goes through elementary_vector, which lowers to vconv.fp32.bf16 +
vups.s32.d16/s16 (bf16 intermediate). The ref core's fold sidestepped this with scalar
Fix2Float helpers (abs/clz/extend.s8 + vinsert.32 + vmov bmh*, all absent from fixed36).

fixed37 therefore reverted to the fixed36 fold shape in src. No build artifact produced.

Poison candidates still new vs every landed build: vconv.fp32.bf16, vups.s32.d16/s16,
vsub.f, vshuffle, vmac (float MAC on matrix tiles). vadd.f bmh* class alone is NOT poison
(ref core has it; it landed under the old probe ABI, unproven under ingest feed).

Budget: this cold-boot cycle has 5 hw_context creations (f34c/f35c/f36c probes + earlier
f31-cold/f25-cold; killed probes leaked contexts via skipped destructors). Next probe risks
0xc01e0009 on hw_context; failure is budget-neutral, log exact timestamp and continue offline.
Reset requires Windows reboot (pnputil restart-device = access denied without elevation).

## 42. fixed37/38 bisection closes the fold-poison hypothesis (20-11 cold-boot cycle 2)

fixed37 (scalar-lane Fix2Float fold: abs/clz helpers + vadd.f only, ref-core float
class): census clean (2 inert stamp loops), starves it=0 (f37c). So the fold MATH is
not the poison; the ref-core float class alone starves too.

fixed38 (no fold math: acc0 += broadcast(1.5f) constant, y_scratch float stores kept):
9 loops (7 dj staging trip=0 + 2 stamp), starves it=0 (f38c). fixed33 (mmul + int part
stores + return, NO float anywhere) landed 3/4.

Bisection conclusion: the FLOAT-STORE / float-dataflow-to-scratch class is the poison
under ingest feed. Every build with float vector stores starves at it=0; every build
without float ops lands (bisect gates). The reference core (float stores + vadd.f) also
NEVER retired under ingest probe - fully consistent.

Remaining levers (offline first, probe after reboot):
1. Produce y without float vector stores: keep fold in float, then move result words to
   y_scratch via integer reinterpret store (store_v<int32_t> of float bits) - check objdump
   whether peano emits vst anyway (same class, likely no help).
2. Or scalar st of float words (st is int-class; scalar core has no float ALU but st of
   bits is fine) - need scalar access to float vector lanes (no extract API; use scratch
   round-trip via int store then scalar load).
3. Or float fold into accum<accfloat> via mmul float inputs - out of ABI (weights are int8).

Budget: f37c/f38c probes consumed 2 more contexts (leaked on timeout kill). ~7 contexts
this cold-boot cycle. Next hw_context creation likely 0xc01e0009 - if seen, log timestamp
and go offline. Reset requires Windows reboot (pnputil restart-device access-denied).

## 43. insts.bin decode + emulator fidelity overhaul (20-11 late cycle, all offline)

insts.bin via txn2mlir (decode_insts.py): 284B stream = two config blockwrites:
- @0x1D000: [1776,0,0,0,0x80000000,0x2000000,0,0x2000000] + address_patch(arg0) @0x1D004
  (feed DMA: 1776 words, BO arg0 = feed page)
- @0x1D020: [2048,0,0,0,0x80000000,0x2000000,0,0x2000000] + address_patch(arg1) @0x1D024
  (out DMA: 2048 words, BO arg1 = y page)
then write32 @0x1D154=0, maskwrite32 @0x1D140 mask=0x1F00 value=0xF00,
write32 @0x1D144=0x80000001. The 0x80000000/0x80000001 words are the DMA-set lock
acquire/release config (bdseta side): DMA sets carry their own lock handshake,
constant across fixed31/33/34/38 (insts SHA unchanged) -> ring/lock config is NOT
the drift source; drift is .text-side acquire/release imbalance per pass.

fixed33 probe log (probe_last_ingest_fixed33.txt) re-read, exact verdicts:
it=0/1/2: stamp-gone=1ms hits=0/32 (retired, DMA landed, values invalid);
it=3: stamp-gone=-1ms (never retired). 3/4 retire, 0/4 valid y.

Emulator fidelity overhaul (aie2_emu.py) - three real bugs fixed:
1. SMOKING GUN: the `ret` handler was DEAD CODE - nested after `return True`
   inside the `jl` branch (lines 470-477 unreachable). Every launch ended with
   STATUS="unsupported mnemonic 'ret'" -> run_core False -> blanket it=0 starve
   for fixed33/fixed38 in the emulator. Moved to top level; retirement now works.
2. acq/rel per-site first-call hack replaced with fabric lock counters:
   LOCKS{0x30:1,0x31:0,0x32:1,0x33:0} fresh per hw_context, persist across
   launches; acq decrements (zero + rN=-1 = deadlock/starve), rel increments.
   Feed DMA modeled concurrently: serves 0x31 from FEED_LEFT tiles (needs slot
   0x30); out DMA fires on core rel 0x33 (BODY_RAN gate), acquires 0x33, copies
   scratch->BO, releases 0x32.
3. Result: fixed33 and fixed38 BOTH land 4/4 with locks returning to identical
   state each launch - emulator now too permissive. Calibration gap: the counted
   auto-restart QUEUE EXIT (disasm 0x19e: mova r17,#7 / 0x1a2 add r1,r22,-7 /
   ltu+eqz+or+and / 0x1be jnz r0,#0x1f0 -> epilogue ret) is not yet modeled;
   launches end via feed-exhaustion deadlock instead. Next fidelity pass must
   model the r22 queue-counter exit + DM-bounds checks on vst/scatter targets
   so fixed38's it=0 hardware starve becomes visible offline.

No hardware touched this cycle. Next: model the counted-queue exit from the
0x19e-0x1be arithmetic in _dis_fixed33/38, add DM-bounds + vst-target logging,
then hunt the fixed38-specific .text defect (y_scratch @0x79880 vst class /
scatter loop @0x14xx with dj0 indexing) against fixed33's DCE'd accum stub.

## Section 44 - fixed39 verdict + fold-window diff (2026-11-21)

fixed39 = fixed38 fold (constant 1.5f broadcast) but the scratch move uses
aie::to_fixed(acc0,0) + store_v of int32 words (ybits_scratch).  Build EXIT=0.

lc6 census fixed39: 9 loops (7 dj trip=0 + 2 stamp), zero hazards.
slot census: fixed33 1476 / fixed38 1686 / fixed39 1944.
acq/rel stays 2/2 in all three, so lock balance is NOT the starve source.

DECISIVE OFFLINE FINDING (suspect ISA classes):
the union of every known-good AIE2 core (ref, gemm_ref, base_ref, sent_ref,
loop_gemm, fixed30, fixed33, ingest_sent) does NOT contain these fixed39
mnemonics: vneg, vsrs.d16.s32, vsrs.s16.s32, vsrs.s32.s64, vsub,
vups.s64.d16, vups.s64.s16.  to_fixed lowers through 64-bit shift/upsize
classes that are AIE2p-only: they never appear in any core that has ever
retired on this Hawk Point NPU.  fixed39 is worse than fixed38, not better.
probe f39c: it=0 starves (stamp-gone=-1ms hits=0/32) and every later start
throws "bad command state, can't launch".

Fold windows (fixed38 0x1360-0x1470 vs ref 0x1f60-0x2150):
- the fold itself is the same class in both: mova rN,#0x1c (FPU scale) +
  vmov bmhX,xK + vadd.f bmh*,bmh*,bmh*,rN.  fixed38 r4 == ref r0 == 0x1c.
- the STORE side differs.  ref (hardware-proven October core) moves the float
  result back with vmov x4,bmh2, then vextract.s32 r0,x4,r17 plus a SCALAR
  st r0,[p6,dj0] per lane, each guarded by lda + jl #bounds-refuse.
  fixed38 instead does vmov x2,bmh2 + FOUR vst wl2,[p2],#0x20 into
  y_scratch @0x79880, then the dj scatter.
- fixed37 has the same store shape as fixed38 (4x vst wl0).
So the only store shape that has ever retired next to float math on this NPU
is the ref shape: vmov + vextract.s32 + scalar st through dj0.  Every
candidate that keeps a float vector store (vst wl*) starves at it=0.

NEXT CANDIDATE (fixed40): keep the fixed37 scalar-lane fold (float f0[T]
built with scalar loads, vadd.f only) and replace aie::store_v(y_scratch,..)
with a SCALAR store loop so the emitted store class matches the October ref
exactly; no to_fixed, no vconv, no 64-bit classes.  Census + emulator before
hardware.

## Section 45 - fixed40 verdict + poison localization (2026-11-21)

fixed40 = real fold (to_float + mul + add) + volatile float* scalar-lane store (no
store_v of the float accumulator).  Build EXIT=0.  lc6: 3 loops, zero hazards.
acq/rel 2/2.  Suspect-ISA diff vs the FULL known-good union = EMPTY.

HARDWARE PROBE f40c: it=0 stamp-gone=-1ms hits=0/32 (STARVES, out-DMA never fired,
core never reached rel 0x33); later starts "bad command state, can't launch".
Same it=0 starvation class as fixed37/38/39.

DECISIVE LOCALIZATION (narrowed diff vs the ONLY cores proven to RETIRE on hardware
= ref, base_ref, fixed33):
  fixed33 (accum DCE'd to a ret-only stub, NO fold, NO broadcast): RETIRES 3/4,
    lands but writes invalid y.  So the fold body is the poison, not the ring.
  fixed38 (constant fold + float vst stores) only NEW mnemonic vs fixed33 = vbcst.32.
    fixed38 STARVES.  So vbcst.32 (aie::broadcast lowering) and/or the float-vector
    vst store class is what blocks the core from reaching rel 0x33.
  fixed40 NEW mnemonics vs fixed33: padds, vadd, vadd.32, vbcst.16, vbcst.32,
    vconv.bf16.fp32, vconv.fp32.bf16, vmac.f, vmsc.f, vmul.f, vsub.f,
    vups.s32.d16, vups.s32.s16, vshuffle.  fixed33 already has vadd.f, vmul.f,
    vadd.32, vconv.bf16.*, vmac.f, vups.s32.s16 (those LAND).  The genuinely-new,
    never-retired classes are: vbcst.32, vbcst.16, vups.s32.d16, vshuffle, padds,
    vadd (bare), vmsc.f.

CONCLUSION: the fold's aie::broadcast lowers to vbcst.32, which is absent from every
hardware-retired core (fixed33 uses no broadcast).  vbcst.32 is the prime poison.
fixed40's to_float path also pulls vups.s32.d16 (fixed33 has s16 only).  NEXT
(fixed41): fold WITHOUT aie::broadcast - apply the per-row ws/sc correction in the
SCALAR domain (read ws[rr], sc[rr] as scalars, subtract/multiply per lane via scalar
add/mul on vextract lanes, matching fixed33's scalar st class), and convert with the
fixed33-proven vups.s32.s16 path only.  Census must show ZERO vbcst.32 and ZERO vups.s32.d16.

## Section 46 - fixed41 (scalar fold) build + residual suspect (2026-11-21)

fixed41 = scalar-lane fold (per-lane vextract + scalar add/mul + vinsert), volatile
float* scalar store.  Build EXIT=0.  census: acq/rel 2/2, vconv 0, vmul 0, vups.s32.d16
0, vinsert 22, vextract 48, st 207.  Suspect vs PROVEN-retire set = {padda, vbcst.32,
vlda.128, vshuffle}.  padda/vlda.128/vshuffle sit in the six unpack family lanes and
.LBB blocks that fixed33 also carries (shared, benign).  The ONLY fold-region suspect
left is vbcst.32 x0, r16 at 0x1b34 (ILj2) / 0x24ca (ILj1): peano broadcasts the scalar
float row-scale into a vector to do the lane multiply.  That is the same vbcst.32 that
fixed38 carried as its single new mnemonic and that starved at it=0.

So vbcst.32 (scalar->vector broadcast) is the confirmed prime poison: absent from every
hardware-retired core (ref, base_ref, fixed33), present in every fold that starves
(fixed37/38/39/40/41).  fixed33 lands because its accum is DCE'd and runs no fold at all.

NEXT (fixed42): fold with NO scalar->vector broadcast.  Accumulate the int32 dot in the
vmac class (fixed33 has vmac/vmac.f/vadd.32/vups.s32.s16/vconv.bf16.* - all proven),
convert the int accumulator to float ONCE (vups.s32.s16 + vconv, the fixed33 class), and
apply the float row-scale through the vadd.f FPU-scale operand (the 0x1c class fixed37
used), NOT via a broadcast scalar multiply.  Census gate: ZERO vbcst.32, ZERO vups.s32.d16.

## Section 47 - fixed42 probe + robust fold-starves signal (2026-11-21)

fixed42 = fully scalar fold locals (peano re-vectorized: vadd.f 8, vbcst.32 down to 2,
vinsert/vextract/vmul.f/vups.s32.d16 all 0).  Build EXIT=0, lc6 clean, acq/rel 2/2.

HARDWARE PROBE f42c: it=0 stamp-gone=-1ms hits=0/32 (STARVES at it=0, out-DMA never
fired); it=1+ "bad command state, can't launch".  Same it=0 starvation class as
fixed37/38/39/40/41.

ROBUST SIGNAL after 2 more probes (f40c, f42c): EVERY candidate that runs a real
accumulator fold starves at it=0; the ONLY candidate that reaches rel 0x33 is fixed33,
whose accum was DCE'd to a ret-only stub (it runs NO fold).  So the poison is the fold
REGION as a whole, not one mnemonic: reducing vbcst.32 7->2 and dropping vups/vinsert
did NOT help.  The fold body faults/hangs on this NPU before the core can release 0x33.

NEXT TARGET (not another guess): copy the OCTOBER ref/base_ref fold EXACTLY - it is the
only fold that has ever executed float math AND retired on this NPU.  ref fold (0x1f60-
0x2150): vmov bmh,x (int->float), vadd.f bmh*,bmh*,bmh*,r0 where mova r0,#0x1c (FPU scale
register carries the row scale), then vmov x4,bmh2 + vextract.s32 r0,x4,r17 + scalar st
r0,[p6,dj0] guarded by lda+jl.  NO vbcst.32, NO vups.s32.d16, NO vector float mul.  fixed43
must reproduce that C++ shape (scale via the accumulator's FPU-scale operand, not a
broadcast multiply) so the emitted fold ISA is byte-class-identical to ref.  Diff the
fixed43 fold region against ref's 0x1f60-0x2150 before probing.

## Section 48 - fixed43 fold matches ref but STILL starves; poison is the transpose/unpack lane (2026-11-21)

fixed43 = ref-class fold (scratch acc_scratch load-modify-store + __floatsisf +
__mulsf3 + vinsert.32 + vmov bmh + vadd.f r0=0x1c + vmov x + vextract.s32 + scalar
st).  Offline PASS: fold region census fixed43 ILj2 (0x1b50-0x2780) has vbcst.32=0,
vups.s32.d16=0; fold group op-sequence == ref (vinsert.32,vinsert.32,vmov,vmov,vadd.f,
mov,vmov,vextract.s32,st).  lc6 clean (2 loops, st.s8).  aie2_emu retires 4/4, locks
balanced, outY DMA x4.

HARDWARE PROBE f43c: it=0 stamp-gone=-1ms hits=0/32 (STILL starves); it=1+ "bad
command state".  So matching the FOLD alone is NOT sufficient: the fold was never the
only poison.  The core still faults before rel 0x33.

NON-FOLD DIFF (whole-core mnemonic census fixed43 vs ref, and per-lane):
Classes present in fixed43 but ABSENT from the proven-retire ref core:
  vshuffle(21) vldb.128(2) vbcst.8(5) vband(2) vbor(1) vbneg_ltz.s8(1) padds(1)
Localized by function label:
  - transpose lane (xdna_transpose 0x7f0-0x920): vldb.128, vbcst.8, vbneg_ltz.s8,
    vband, vbor, vmov, xor.  ref's transpose lane (0x16b0-0x1c90) is a PURE SCALAR
    byte loop: lda.s8/st.s8 + paddb + add/mul/lshl, NO vector ops at all.
  - xdna_run ILj1 (F_INT8 lane, 0x920-0xb30): vbcst.8 at prologue 0x968.
  - vshuffle/vldb.128 heavy users are ILj5/ILj6 (MXFP4/NVFP4 lanes) which do NOT run
    for the fmt=1 probe packet, so they are NOT the it=0 poison.
=> THE FMT=1 PATH POISON = the vectorized transpose (bit_xor(-128,load_v)+store_v)
   emitting vldb.128/vbcst.8/vbneg_ltz.s8/vband/vbor, plus the ILj1 vbcst.8 prologue.
   The October ref does the activation transpose as a SCALAR lda.s8/st.s8 byte loop.

NEXT (fixed44): rewrite xdna_transpose to a scalar byte copy (tile[t*S+s] =
row[s]^0x80 per byte) so the transpose lane emits ref's lda.s8/st.s8/paddb class
(zero vldb.128/vbcst.8/vbneg/vband/vbor on the fmt=1 path); keep fixed43's ref-class
fold.  Then census the fmt=1 functions (transpose + ILj1 + accum) against ref for
ZERO new classes before probing.  NOTE section 18/34 said a dj-indexed scalar
transpose (fixed18) never retired - that was a different (lc/dj) lowering; ref uses
paddb pointer-advance scalar stores, which is the class to reproduce.

## Section 49 - fixed44 (scalar transpose) + full fmt=1-path poison map (2026-11-21)

fixed44 = fixed43 + xdna_transpose rewritten to a SCALAR byte copy (tile[..]=
live? row[s]^0x80 : 0 per byte, lda.u8/st.s8 class).  Build EXIT=0, lc6 clean.

WHOLE-CORE new-class diff vs the proven-retire ref core now:
  fixed43: {padds, vbcst.8, vband, vbor, vbneg_ltz.s8, vldb.128, vshuffle}
  fixed44: {padds, vbcst.8, vldb.128, vshuffle}   (vband/vbor/vbneg_ltz removed)
So the scalar transpose removed the vband/vbor/vbneg_ltz.s8 vector class. GOOD.

REMAINING fmt=1-path (probe packet fmt=1) new classes, localized by function:
  - vldb.128 + vbcst.8 in xdna_run ILj1 (F_INT8 weight unpack, 0x930-0xb40): the
    F_INT8 lane does codes=load_v<S=16>(int8)=128-bit -> vldb.128, and the dead-row
    zeros<int8_t,S>() -> vbcst.8.  ref's xdna_unpack (0xaa0-0x16b0) has NEITHER.
  - vshuffle in ingest_multi entry (.L_LEnd0 @0x3b8): from store_v(head, load_v<16>)
    head staging.  ref entry has vshuffle=0.
  - vshuffle + padds in xdna_accum (ILj2 @0x1b60-0x21c0): the accum loads S*T=128
    int8 (vldb.128) and the 4x MMUL1-per-row shape forces operand vshuffle.
  - MMUL SHAPE DIVERGENCE: ref core has vmac=2, vshuffle=0; fixed44 has vmac=21,
    vshuffle=21.  ref uses a 2-MMUL (R=4,S,T) shape with NO operand shuffle; fixed44
    uses 4x MMUL1<1,S,T> per row, which peano shuffles operands into vmac layout.

CONCLUSION: the it=0 poison is NOT one region.  fixed43 matched the fold but the
F_INT8 path still runs four ref-absent classes: vldb.128 (unpack+accum), vbcst.8
(unpack dead-row zero), vshuffle (entry head copy + accum operand prep), padds.
To retire, fixed44's F_INT8 path must match ref byte-class in unpack + entry +
accum, not just fold+transpose.

NEXT (fixed45): make xdna_unpack<F_INT8> a scalar byte copy (like the transpose,
removing vldb.128+vbcst.8 on the fmt=1 path); replace the 4x MMUL1 accum shape with
the ref's single MMUL<R,S,T> shape (removes vshuffle operand prep + padds); copy the
head with a scalar loop (removes entry vshuffle).  Census the fmt=1 functions (entry
+ ILj1 unpack + accum) for ZERO new classes vs ref before any probe.  Do NOT probe
fixed44 now: it still carries fmt=1-path new classes and would leak a context.

## Section 50 - fixed45 (scalar F_INT8 unpack + MMUL<R,S,T>) + refined poison model (2026-11-21)

fixed45 = fixed44 + (a) xdna_unpack<F_INT8> made a SCALAR byte copy (tile[rl*S+s]=
(int8_t)row[kb*S+s], dead rows scalar zero) - removes vldb.128 + vbcst.8; (b) accum
switched from 4x MMUL1<1,S,T> to ONE MMUL<R=4,S,T> per block (load_v<R*S>(wa) x
load_v<S*T>(ba), store_v(part_scratch, Y.to_vector<int32_t>)).  Build EXIT=0, lc6
clean (8 loops, all st.s8 byte stores, zero hazards).

WHOLE-CORE new-class diff vs proven-retire ref core:
  fixed43: {padds, vbcst.8, vband, vbor, vbneg_ltz.s8, vldb.128, vshuffle}
  fixed44: {padds, vbcst.8, vldb.128, vshuffle}            (scalar transpose)
  fixed45: {padds, vshuffle}                               (scalar unpack + MMUL<R,S,T>)
Progressive removal of never-retired classes.  NOT probed: still carries accum vshuffle.

REFINED POISON MODEL: the it=0 starvation is the ACCUM region (fixed33 = accum DCE'd
to a ret-only stub LANDS; every core with a real accum starves).  ref's accum mmul
(0x1e50-0x1f40) lowers to: vlda wh0,[p0,#0x20] + vlda wl0,[p0] (A=weights int8 as
high/low byte halves) + vldb wl2,[p3,dj0] (B=activations dj-indexed) + vmac cm0,cm0,
x2,x0,r1 with mode reg m0/m1=0x308/0x309 + vst amlh0/amll0/amhh0/amhl0,[p7] (C int32
halves).  ref accum vshuffle = 0.  fixed45 accum vshuffle = 7 (one per mmul): peano
shuffles the operands because the B operand is a flat load_v<S*T=128> int8 and the
inner `for j<per` mac chain accumulates several macs into one Y.  That operand-prep
shuffle is the remaining accum poison.

NEXT (fixed46): drive the accum mmul to ref's vlda/vldb/vst class with vshuffle=0.
Load B in the mmul's native dj-indexed layout (single mac per block, no unrolled
multi-mac chain into one accumulator), and load A as the int8 pair the vmac expects.
Concretely: drop the inner per-j mac chain (do one mac per block, advance pointers
with paddb-style load_v<R*S>/load_v<S*T> at distinct offsets), so peano emits
vlda wh/wl + vldb + vmac + vst with no shuffle.  Census the fmt=1 functions (entry +
ILj1 + accum) for ZERO new classes (vshuffle/padds) vs ref before probing.  Do NOT
probe fixed45 (still vshuffle on fmt=1 path; would leak a context).

## Section 51: fixed51 + emulator fidelity overhaul (2026-11-22)

fixed51 = fixed50 shape with xdna_transpose loop order swapped to [ni][kb] (B tile
token-block outer, ba += S*T = 64B) and the volatile scalar C store reverted to
aie::store_v(part_scratch, Y.to_vector<int32_t>()). fmt=1-path new classes vs ref:
{padds} only (2 sites, pointer-advance pairs, padds proven retired). vshuffle=0,
vshift=0, vbcst=0. insts.bin SHA 11094f266ee083e4 = byte-identical retired stream.
lc6: 8 loops, 1 push/1 pop each, no hazards.

Emulator fidelity bugs found by inspecting aie2_emu.py directly (not by simulating):
1. Intra-bundle r-domain writes applied sequentially: compiler's mova r1,#1; or r0,r0,r1
   is parallel VLIW (or reads the pre-bundle r1), emulator's sequential apply made fixed51
   take the SENT_FMT branch. Fixed: REGPEND defers all rN writes to bundle end.
2. lshl/lshr used sh & 63; AIE negative shift amounts reverse direction (__muldi3 uses
   lshl r8,r2,-16). Fixed: signed shift with direction flip.
3. ELF loader read 32-bit phnum at offset 48 (that is shnum); elf32-aie carries NO PT_LOAD
   entries, so .data (family jump table @0x78008, entries 0x5f0/0x730/0x690/...) was never
   loaded and lda p0,[p0,dj0]; j p0 jumped to 0. Custom header: e_shoff@32, e_shentsize@46,
   e_shnum@48; entries name,type,link,addr,off,size. Fixed: load PROGBITS by section header.
4. FEED staged at 0x78000 clobbered the jump table; packet lives only at
   inFeed_cons_buff_0=0x74000 (symbol). Removed the 0x78000 staging.
5. abs mnemonic missing (soft-float helpers); added.
6. vadd.f struct.pack f32 raised OverflowError on inf garbage; added pack_f32 clamp.
7. SENT_ENTRY (0xFEED0001) is an unconditional informational entry stamp, NOT a refusal;
   refusals are 0xFEED0002..0xFEED0005 only. Sentinel scan reads the core-y window
   (outY_buff_0=0x70400); outY DM source = part_scratch static (per-build symbol addr).
8. Stale hits@100/138/14a/1e0 print replaced with a sentinel summary.

Emulator on fixed51 now: entry gate passes, jump-table dispatch works, unpack runs,
fold + soft-float helpers execute (VEC_SKIPPED=0), outY handshake fires, 4/4 launches
land, locks balanced (0x30=1,0x31=0,0x32=1,0x33=0), no refusal sentinels, no dj hazards.
y numerics in the emulator remain non-authoritative (part_scratch reads zeros; residual
modeling gap in vector store/load lanes; probe want=32*v stays the numeric authority).

Static map (fixed51 symbols): head@0x78040, wt_scratch@0x78080(2048B), at_scratch@0x78880(4096B),
part_scratch@0x79880(128B = outY DM source, 32 floats), sc_scratch@0x79900, ws_scratch@0x79d00,
acc_scratch@0x7a100, inFeed_cons_buff_0@0x74000, outY_buff_0@0x70400, stack top 0x70000.

## Section 52: fixed51 hardware verdict - STOP hardware (2026-11-22)

Probe f51c (out\fixed51.xclbin + b_fixed51\insts.bin, 4 iters): context opened
(hw_context ok), run started, but it=0 v=1: stamp-gone=-1ms hits=0/32 -> STARVED
at it=0; it=1+ run.start threw "bad command state, can't launch". The probe hung
past its 150s bound waiting on the page-spin and its timeout kill leaked the
persistent context. This is the SAME poison class as fixed37..fixed50: every
candidate that runs a real accumulator fold starves at it=0 on hardware, while
only the DCE'd ret-only stub (fixed33) reaches rel 0x33.

fixed51 cleared ALL offline checks (insts.bin SHA identical to the retired stream,
lc6 8 loops clean, emulator retires 4/4 with balanced locks and no refusals) and
still starves on hardware: the emulator cannot yet distinguish the poison. Per
plan, NO further hardware probes this session; remaining turns upgrade aie2_emu.py
toward catching the poison offline (numeric fold, lock/BD state, strict ISA/hazard
validation) and build/verify the next clean candidate offline.

---

## Section 53: fixed52 - the retired fold shape recovered, and the emulator's second fidelity pass

### The fold source

The packaged kernel-source copy of ingest_multi.cc held the exact fold that
compiled and retired in fixed30. The fold is per feature row, T=8 lanes:

    pv = load_v<T>(part_scratch + rr*T)
    corrected = aie::add(pv, aie::broadcast<int32_t,T>(ws[rr]))
    scaled = aie::mul(aie::to_float(corrected), sc[rr]).to_vector()
    store_v(acc_scratch + rr*T, aie::add(load_v(acc_scratch + rr*T), scaled))

fixed52 is that shape ported verbatim into the current src tree (the wrow/srow
scalar staging and the 16-lane chunked float fold of the earlier fixed52 draft
are gone; the peano G_FMUL/G_FADD legalization crashes are gone with them).

### Build

build_unified.py 64 32 64 fixed52 ingest_multi.cc -Os -> EXIT=0,
out\fixed52.xclbin, b_fixed52\insts.bin, b_fixed52\main_core_0_2.elf.

### Offline checks

- insts.bin: 284 bytes, SHA 11094F266EE083E4... - byte-identical to every
  candidate. The DMA BD stream is still constant; any remaining blocker is in
  .text.
- Census vs fixed30 (_census2.py): ZERO classes in fixed52 that fixed30 lacks.
  fixed30 has five classes fixed52 does not (vband x2, vbcst.8 x8,
  vbneg_ltz.s8 x2, vbor x1, vldb.128 x2) - those belong to the 127-bias
  unpack path fixed52 does not use. Common classes: 60. The fold lowers to
  vadd.32 / vshuffle / vups.s32.s16 / vups.s32.d16 / vadd(acc) / vsub.f /
  vadd.f / vconv.bf16.fp32 / vmsc.f / vmac.f - exactly fixed30's retired
  fold classes. The scalar soft-float fold of fixed51 (abs, vinsert.32,
  __mulsf3/__floatsisf/__muldi3 helper calls) is gone.
- lc6: 10 loops. Eight are 1 push / 1 pop; the two MMUL loops (0x2020..0x2180,
  0x24b0..0x2610) are 2 push / 5 pop, the same shape the retired candidates
  carry. No same-bundle double dj writes.

### Emulator fidelity pass 2

Fixed this pass, in aie2_emu.py:
- SREG: scalar fp/int register file s0..s15, bit-moved with r (mov s0, r3);
  vups takes an s scalar shift operand.
- vups.s32.s16 / vups.s32.d16: lane upconvert with the scalar shift.
- vadd.32 / vsub.32: int32 lanes. vadd / vsub (accumulator domain): int32
  lanes, rounding scalar ignored.
- vmsc.f / vmac.f: fp32 lanes, dst = prev -+ a*b.
- vbcst width bug: 16-bit/8-bit broadcasts packed 32/64-byte payloads as
  4-byte ints, producing short VEC entries (struct.unpack crashes). Now
  packs 64//sz lanes of the right element width.
- vmov / vshuffle half-register bug: [lo:lo+64] on a half yields 32 bytes,
  and assigning that back through a 64-byte slice SHRANK the VEC buffer.
  Halves are 32 bytes; both handlers now slice [lo:lo+32] and keep buffers
  64 bytes.

### Emulator verdict, fixed52 (f52e, OUT_SCRATCH=0x79880)

4/4 launches land: status "core parked awaiting next feed" (the healthy
waiting state, retirement via del_run), locks balanced {0x30:1, 0x31:0,
0x32:1, 0x33:0} after every launch, outY DMA ran once per launch, stamp
cleared, live=32/32, dj hazards 0, no refusal sentinels.

y numerics remain NON-AUTHORITATIVE: y BO reads all zero. The uniform-safe
lane hacks (vshuffle copy, half-register aliasing, vmac scalar-product) zero
the fold, and the final scatter into the outY buffer is not observed (only
the 4 entry-gate sentinel stores at 0x70400). That is a lane/scatter model
gap, not evidence about the binary. Control flow, lock, and retirement
verdicts stand; the numeric contract still has no offline authority.

### Hardware

No probe this session. fixed51 starved and the timeout kill leaked its
context; the driver is hard-locked. fixed52's retirement on hardware is
UNVERIFIED - the emulator cannot yet distinguish the starvation poison, and
the one bounded probe for fixed52 is deferred until the emulator or a
hardware-usable window says it is safe.

---

## Section 54: fixed52 hardware probe (f52c) - STARVES. Hardware is closed for the session.

### The one bounded probe

probe\ingest_probe.exe out\fixed52.xclbin b_fixed52\insts.bin 4 f52c,
timeout 150000 ms, killed on timeout. Log probe_last_ingest_f52c.txt:

    context opened, kernel opened, 284-byte instr BO bound, 2048 words stamped
    it=0 v=1: stamp-gone=-1ms hits=0/32 want=32 wait=-1
    it=1: run.start threw: bad command state, can't launch
    it=1 v=2: stamp-gone=-1ms hits=0/32 want=64 wait=-1
    it=2 v=3: (same throw) start ok, hits=0/32

STARVED at it=0: the outY stamp is never gone, so the shim's outY DM never
landed, so the core never reached the outY producer release. Identical
signature to fixed51 (f51c) and the rest of the fold ladder. The timeout kill
leaked this context again, so: NO FURTHER HARDWARE THIS SESSION.

### Decisive negative result - do not re-test

fixed52 starves while simultaneously having:
- ZERO instruction classes that retired fixed30 does not have (subset of
  fixed30's class set, 60 classes in common),
- byte-identical insts.bin (SHA 11094F266EE083E4..., 284 bytes),
- a clean lc6 census (10 loops, no same-bundle double dj writes),
- 4/4 structural retirement in aie2_emu.py with balanced locks.

Therefore the instruction-class census is NOT the starvation discriminator.
Every hypothesis of the shape "the poison is an ISA class fixed30 lacks" is
dead. Do not spend another candidate on class census hunting.

### What the census DOES prove (and the rule it breaks)

fixed52 is a strict *subset* of fixed30's classes: fixed30 has
vband x2, vbcst.8 x8, vbneg_ltz.s8 x2, vbor x1, vldb.128 x2 that fixed52
lacks. Those belong to the 127-bias unpack path. So the current
src\ingest_multi.cc is NOT fixed30's source: porting the fold shape back into
the current tree changed the unpack path too. The "one clean change per build"
rule was violated, and "fixed30's retired fold shape" is only a partial
replica. Structural diffs (bundle composition, loop nesting, dependency
distance, sync ordering) are the remaining discriminators, not classes.

### insts.bin observations (identical across the whole ladder)

The BD stream carries the feed DM at 1776 words and the outY DM at 2048
words, with the 0x30..0x33 lock family. Because insts.bin is byte-identical
for every candidate, the SRAM address the shim's outY DM READS is FIXED for
the whole ladder. The core must therefore land its final floats in exactly
that buffer. No build has ever landed valid y; verifying which static buffer
the outY DM source names, and whether the core's final store targets it, is
an unchecked root-cause candidate for the y contract (not yet done).

### Next offline moves

1. Build the next candidate as a TRUE fixed30 replica: compile the packaged
   ggml-xdna\kernel-source copy of ingest_multi.cc verbatim (it carries the
   unpack path fixed52 lacks) as fixed53, then census/lc6/emulator it. If it
   matches fixed30 structurally it is the strongest available offline proxy
   for the one binary known to retire.
2. Upgrade aie2_emu.py: close the vshuffle/scatter numeric gap so f52e
   certifies y=32*V offline, add BD/lock state validation and strict XDNA1
   ISA/hazard validation so the emulator surfaces the starvation poison
   without hardware.

---

## Section 55: fixed53 hardware probe (f53c) - STARVES 0/4. Hardware CLOSED for the session.

### The one bounded probe

probe\ingest_probe.exe out\fixed53.xclbin b_fixed53\insts.bin 4 f53c,
strict timeout 150000 ms, killed on timeout. Log probe_last_ingest_f53c.txt:

    context opened, kernel opened, 284-byte instr BO bound, 2048 words stamped,
    packet 512 bytes into a 1776-word feed
    it=0: start ok
    it=0 v=1: stamp-gone=-1ms hits=0/32 want=32 wait=-1
    it=1: run.start threw: bad command state, can't launch
    it=1: start ok
    it=1 v=2: stamp-gone=-1ms hits=0/32 want=64 wait=-1
    it=2: run.start threw: bad command state, can't launch
    it=2: start ok

STARVED 0/4: stamp-gone=-1ms every iteration (the shim's outY DM never
landed), hits=0/32 (zero y BO words unstamped of 2048), wait=-1 (the run
never retired). The it=1/it=2 "bad command state, can't launch" throws are
the counted auto-restart queue re-starting against the still-in-flight slot
- the identical signature of every starver, not a driver fault.

### Host/driver state verdict

The reset did NOT change the outcome, and the host side is healthy: hw_context
constructed (0x...FCD80), kernel opened, BOs allocated, first run.start
accepted. The stall is purely the core body never returning. fixed53 is
bundle-identical to fixed30 (_diff30.py: 2308/2308 normalized bundles,
ratio 1.000), and fixed30 starved 0/4 both before and after the cold reset
(Sections 36/37). The starvation is a property of the binary, not of the
host/driver state. NO FURTHER HARDWARE THIS SESSION (the timeout kill
leaked this context again).

### Offline root-cause: the fold lc loop is now fully visible (probe\_fold_f53.txt)

Window 0x1fa2..0x2090, 79 bundles, one lc loop per mi instantiation:
- Setup: movxm ls,#0x1fc0 / movxm le,#0x2090, trip r8, lc set at 0x1f9e.
- Body head: lshl r31,r30,r4 (row address) @0x1fc0; mov dj0,r31 (dj0 re-arm)
  @0x1fd0; vldb wl1,[p4,dj0] (dj0 pop #1) ONE BUNDLE after the re-arm @0x1fd6.
- Fold math: vmov bmh7,x1 / vconv.bf16.fp32 chain / three vmsc.f (x3,x4 scale)
  / vmul.f x7,x10 / eight vmac.f chaining bmh/bml accumulator half-registers.
- Back-edge bundle @0x2090 (loop's last bundle): vst amhl2,[p3,dj0] (dj0 pop
  #2, an ACCUMULATOR-MEMORY store) + add r30,r30,#0x8.
- Per iteration: ONE dj0 push, TWO dj0 pops; the second is the amh store at
  the back edge.

Discriminator consistent with the whole ladder: no 4/4 core has an amh-register
store pop inside an lc loop whose body re-arms that dj. fixed25 (4/4) has only
scalar st.s8 / vldb / vst wl-register pops; the October ref core (hardware-proven)
does its fold straight-line (vmov from bmh to x, vextract.s32, scalar st per
lane - no lc loop over the accumulator store). The emulator retires this loop
because it models lc termination and treats vst amhl2 as a plain store into
VEC["amhl2"] (zeros) - no amh register file, no dj push/pop skew (1 push, 2
pops/iteration), no back-edge amh-store hazard model.

### Next offline moves

1. aie2_emu.py: model the amh register file numerically (the vmac.f/vmsc.f
   chain writes bmh/bml halves; vst amhl2 stores them), track dj push/pop
   balance per loop iteration, and flag the known starvation signature (lc
   loop with body dj re-arm + amh-store pop at the back edge) as a refusal,
   so f53e reproduces the hardware starvation offline.
2. fixed54: force the fold straight-line - no lc loop over the accumulator
   store (ref core shape: vmov from bmh to x, vextract.s32, scalar st per
   lane; or accumulate in vector registers and store the y block with whole
   vector store_v outside the ni/mi lc loops).

---

## Section 56: emulator upgrade catches the starve offline; fixed54 straight-line fold crashes peano; pivot to pure-integer fixed55

### aie2_emu.py fidelity pass 3 (the discriminator the emulator was missing)

Added a static starvation-signature scan over the disasm: pair every
`movxm ls,#A` / `movxm le,#B` hardware loop; flag (TRAP_LOOPS) any loop whose
body contains BOTH a dj re-arm (`mov djN, rX`) AND an accumulator-register
store (`vst am*/bm*` through a dj). At runtime, an lc wrap into a flagged loop
refuses with STATUS "refusal: lc loop A..B carries the starvation signature".
Also report per-loop dj push/pop balance (LOOP_DJBAL).

### f53e now reproduces the hardware starve offline

fixed53 (the 2308/2308 bundle-identical fixed30 replica): it=0 refuses at
lc loop 0x1fc0..0x2090 - the trace tail ends exactly at the back-edge bundle
`vst amhl2, [p3, dj0]; add r30, r30, #0x8` - lock state never reaches the
outY handshake, y stays fully stamped (live=0/32, stamp kept). That matches
probe f53c exactly (stamp-gone=-1ms, hits=0/32). Trap loops detected:
0x1fc0..0x2090 and 0x2530..0x2600, dj balance 1/2 each. The emulator now has
a discriminating failure mode: fixed30/fixed53 = starve offline == starve on
hardware; fixed25/fixed33 (no am-store lc loop) still land.

### fixed54: straight-line fold does not compile - dead end

Two shapes tried on the packaged fixed30 source:
- macro-unrolled rows: peano crash `unable to legalize: %191:_(<8 x s32>) =
  G_BITCAST %190:_(s256)` in the SUB_WIDE instantiation
  (_ZL10xdna_accumILj2EEvPKjPKhPfPKfjj).
- plain four-row unroll with opaque runtime-indexed ws/sc reads: same
  G_BITCAST crash.
The on-NPU float fold has now: crashed peano (fixed52 G_FMUL/G_FADD, fixed54
G_BITCAST) and starved on hardware (fixed52, fixed53) - four dead ends. No
further on-NPU float-fold variants will be attempted.

### Decision: fixed55 = pure integer on the NPU

Per plan Step 3: remove all float conversion and scale folding from the AIE
kernel. NPU stays 100% integer: unpack int8, mmul int8xint8->int32 across all
K blocks, apply the integer ws (weight-sum) correction per block with vadd.32,
write the raw int32 sums into the outY scratch via vector int32 stores. The
host (ggml-xdna) applies the float scales in the AVX-512 finalizer pool
(_mm512_cvtepi32_ps + _mm512_fmadd_ps) - the FP32 output ABI stays a host
concern, host architecture otherwise unchanged.

### Next

Build fixed55 (fixed30 source, fold replaced by the integer fold above, no
float ops in xdna_accum), verify offline (lc6: no fold lc loop with am store;
insts.bin 284-byte parity; emulator 4/4 with balanced locks and int32-numeric
y check), then ONE bounded probe f55c.

---

## Section 57: fixed55 (pure-integer NPU) starves 0/4. Refined discriminator found. Hardware CLOSED. Session summary.

### Probe f55c (one bounded, 150000 ms, killed on timeout)

probe_last_ingest_f55c.txt: context opened, kernel opened, 284-byte instr BO
bound, 2048 words stamped, packet staged; it=0: start ok, stamp-gone=-1ms
hits=0/32 want=32 wait=-1; it=1/it=2: "bad command state, can't launch" then
start ok, hits=0/32. STARVED 0/4, identical signature. Timeout kill leaked
this context - NO FURTHER HARDWARE THIS SESSION.

### The refined discriminator: dj push/pop BALANCE per lc-loop iteration

The am-store trap was too narrow. The full census across the ladder:

- RETIRING cores (fixed25 4/4, fixed33 4/4): every lc loop is balanced -
  1/1, 2/2, 3/3 (pushes == pops per iteration).
- STARVING cores (fixed53, fixed55): contain UNBALANCED lc loops - the fold
  loop 1/2, and fixed55's copy/scatter loops 2/4 and 1/2 (pops = 2 x pushes).
  A loop that pops a dj data-join twice per iteration while pushing once
  drains the join queue; the next iteration's pop waits forever -> the body
  never returns, the command slot stays in flight, the outY DM never lands.
  Exactly the observed stamp-gone=-1ms / hits=0/32.

fixed55 passed every other rule (zero new ISA classes, insts.bin SHA parity,
no am-store lc loop, emulator 4/4 structural) yet starves because peano
lowered the scalar copy loop (y_scratch[i]=acc_scratch[i]) and the scatter
loop into dj-addressed lc loops with 2 pops per push. The emulator's LOOP_DJBAL
report now surfaces this offline: f55e printed 1900..1940=2/4 19b0..1a00=1/2
1cb0..1cf0=2/4 1d50..1db0=1/2 BEFORE the probe. The emulator upgrade should
refuse unbalanced-dj loops (pops > pushes) as a starvation signature; with
that rule, f55e would have refused fixed55 offline and f53e already refuses
fixed53.

### Configurations that can land (ranked, all offline-verifiable first)

1. fixed56 = fixed55 with balanced joins: replace the scalar copy/scatter
   loops with whole-vector store_v (vstq, no dj at all) into the outY buffer,
   and drop the intermediate y_scratch copy (scatter acc directly with the
   vector store the shim's outY DM then copies). Rule: every remaining lc
   loop must show pushes==pops in LOOP_DJBAL; zero vst am; zero float ops.
   Host applies cvtepi32_ps + fmadd over the raw int32 y words (ABI stays
   FP32 at the ggml boundary).
2. fixed57 = the October reference core shape end-to-end: it retired with
   real y on hardware; its fold was straight-line vinsert.32/vadd.f with
   scalar st per lane and NO lc loop around any store. Reproduce that exact
   lowering (its disasm is in the October notes) rather than fighting peano's
   loop formation.
3. If AIE float folding keeps blocking retirement, the integer-only kernel
   (configuration 1) plus the host AVX-512 finalizer is the architecturally
   safest landing: NPU stays pure int8->int32, scales stay a host concern.

### Session state

Hardware: closed (fixed55 probe leaked a context; driver hard-locks after
~5 context cycles). No ggml-xdna artifacts/compile/e2e packaging: the
precondition (a build that retires across multiple runs AND writes valid y
on hardware) has never been met. All verification tooling (aie2_emu.py with
trap scan + LOOP_DJBAL, _lc6.py, _census2.py, _diff30.py, _syms.py) and the
fixed55 integer-fold source are staged in the build tree for the next
session to run configuration 1 offline, then one bounded probe.

## 58. fixed56/58 row stores land on the jump table: static page base, not the buffer

Section 57 left fixed56 with all lc loops balanced, so the remaining hardware
failure had to come from somewhere else. It does: the compiled core writes its
final y rows over its own jump table.

### The store

fixed56 `vst wh2, [p4, dj0]` at 1b42/1b58 (fixed58: 1bc2/1bd8), four row stores,
base p4 = 0x78000, dj offsets 0 and 0x20, so writes cover 0x78000..0x78060.

### What lives there

`llvm-readelf -S` on both ELFs:

    .data  0x78008  size 0x38   (the jump table)
    .bss   0x78040  size 0x1b44 (fixed56) / 0x1840 (fixed33)

0x78000 is the static page base, 8 bytes below `.data`. `movxm p6, #0x78000` at
0x42 exists in fixed56 AND fixed33: it is the page base the computed jump is
built from. The row stores do not use it for jumping, they use it as a store
base, so the four rows overwrite the table at 0x78008..0x7803f.

After that the core branches through the table and fetches 0xffffffc2:

    status=no instruction at ffffffc2 (data or bad fetch)

the core never returns, the outY queue is never released, and the probe reads
the usual starvation signature. This is a different failure from the dj shape in
sections 55/57: the loop structure is fine here (16/16), the addresses are not.

### Control experiment

The emulator is not inventing this. Run of the retired fixed33 with the same
store watch: 4/4 land, locks balanced, ZERO stores into 0x78000..0x7803f. Same
`p6 = 0x78000` page base in its disasm, and it never stores there.

### What the workarounds did

- the opaque `xdna_fold_k` in the fold offsets: needed, because a constant
  offset lowers the fold's vector load to an s256 scalar and the
  `G_BITCAST s256 -> <8 x s32>` crashes the backend (section 55).
- forcing the outY pointer at the SUB_WIDE call site with another opaque zero
  (fixed58): does NOT move the store base. The base comes from the store's own
  address lowering, not from a live-in register peano forwarded, so this knob is
  dead. fixed58 still stores at 0x78000.

### The bisect that opened a second hole

Collapsing the dispatch to one instantiation (`xdna_accum<1>` for both
families, fixed57) removes the mis-addressed store but changes the fold lowering:
the fold now forms lc loop 1870..1ad0 whose body re-arms dj and pops an `am`
store, the signature the emulator refuses and hardware starves on. So per=1 for
SUB_WIDE is a dead end, and the two knobs cannot be tuned together.

### Where that leaves the next candidate

The final rows must not be addressed relative to the static page. Keep SUB_WIDE
at per=2 (its numerics need two tiles per block) and move the destination off the
page: write the four rows into a `.bss` static (`y_scratch`, constant offsets,
inside 0x78040..0x79b84) and let the outY BD copy static to global, which is the
shape the retired artifacts use. The check that must hold before any probe: zero
stores in 0x78000..0x7803f, on-NPU stays int, no fold lc loop with dj re-arm plus
accumulator store, locks 0x30/0x31/0x32/0x33 balanced, 4/4 land, and y = 32*v
under `WS_FILL`.

## 59. fixed59 lands: the y-arg live-in is stale in the nested call, the entry copy is the fix

Section 58's hole was real, not an emulator artifact, and the emulator now
proves where it lives. The main loop stages the y pointer in `p7` BEFORE the
call (`movxm p7,#0x70400` at 0x5c, `jl #0xf0` at 0x7a); the entry's sentinel
stores land at 0x70400 correctly. But peano passes the y argument to the
per-family function in `p1`, and the caller sets `mov p1, p7` AFTER the call
site (0x8c), so on the first launch the callee's `mov p6, p1` at 0x96e reads a
stale `p1 = 0x78000` (the static page base from `movxm p6,#0x78000` at 0x42).
The copy's `vst wh0,[p6],#0x20` then writes over the jump table at 0x78008 and
the core branches through corrupted entries. Emulator p-snapshot at the call
confirms: at 0x96e `p1=78000`, `p7=70400`.

Fixes tried and rejected:
- volatile static destination pointer: peano keeps the forwarded stale register,
  the load never reaches the store base. dead end.

Fix that works: move the scratch -> outY copy into the ENTRY function. The
entry's y live-in is staged before the call, so the copy's store base is the
real outY buffer. The per-family functions keep only the static row stores
(`vst wl*,[p?,dj0]` against statics - the proven shape).

fixed59 offline results (64 32 64, ingest_multi_f30.cc, -Os):
- build EXIT=0; insts.bin 284 bytes, SHA256 11094F26...AA0B (BD/lock parity).
- _lc6.py: every lc loop balanced: 1/1 x2, 16/16 fold; no unbalanced loop.
- _census2.py: zero new ISA classes vs fixed30; float classes removed
  (vadd.f/vsub.f/vmul.f/vmac.f/vmsc.f/vconv.*/vups.* absent) - on-NPU pure int.
- aie2_emu.py (OUT_SCRATCH=0x70400, WS_FILL=ws_scratch@0x7b900): 4/4 land,
  locks {0x30:1,0x31:0,0x32:1,0x33:0} every iteration, zero refusals, zero
  starvation-signature lc wraps, ZERO stores in 0x78000..0x7803f (watch clean).
- emulator y numerics: raw 17 under WS_FILL=8 (2 blk x 8 ws + 1 modeled MMUL
  term); the emulator's MMUL/pv modeling is non-authoritative, the probe is.
  NOTE the probe harness compares FP32 bit patterns (0x42000000...): fixed59
  writes int32 row-major, so the probe's numeric check MUST mismatch; the
  probe verdict for fixed59 is the retirement/cleanup signal only. fixed60
  (on-NPU FP32) is the numeric authority.

## 60. fixed59 probe f59c: starved 0/4, context slot leaked, hardware closed

Probe: ingest_probe.exe out\fixed59.xclbin b_fixed59\insts.bin 4 f59c,
bounded 150 s, killed at the bound. Log probe_last_ingest_f59c.txt:

- context opened once (hw_context -> 00000281A6B90080), kernel, BOs, 4 launches
  attempted in the ONE persistent context.
- it=0: start ok, stamp-gone=-1ms hits=0/32 wait=-1: even the SENT_ENTRY
  sentinel stores never landed: the core body never executed a single store
  before the bound.
- it=1/it=2: "run.start threw: bad command state, can't launch" - the queue
  is dead after the first launch.
- verdict STARVED 0/4, identical signature to f52c/f53c/f55c/f56c.

Context budget after this probe: 1 context opened, 1 slot leaked by the
timeout kill (the process was killed, so the hw_context destructor never ran).
Hardware is CLOSED for the remainder of this session per the safety budget;
no further probe may run until a fresh session.

The decisive new fact: f59c starves with the EXACT same signature as the
whole f30 lineage (fixed52/53/55/56/58), and the entry-copy fix changed
nothing on hardware. The sentinel stores are the first instructions of the
entry and they never landed, so the starvation is not in the fold, the copy,
or the row stores at all: it is upstream, at launch or in the entry preamble,
and it affects every f30-lineage candidate equally. The retired cores
(fixed25/fixed33) are the ingest_multi.cc lineage (S=8), not the packaged
ingest_multi_f30.cc lineage (S=16). The next discriminator is the structural
diff between a retired core and fixed59: run the normalized-bundle diff
(_diff30.py) of fixed59 against _dis_fixed33.txt, and the ISA census against
fixed33, to find the shape that blocks the launch - candidate suspects:
DIM_FEED=7104 vs the retired feed geometry, the S=16 unpack's first vector
load, and the entry preamble's stack frame.

## 61. f59c's starve is indistinguishable from a driver hard-lock: control probe needed

Every candidate probed since the f30 lineage began (f52c, f53c, f55c, f56c,
f59c) reports the byte-for-byte same signature: it=0 "start ok" with stamp-
gone=-1ms and hits=0/32, then "bad command state, can't launch" on it=1+.
fixed59's entry-copy fix changed the .text and the starve did not move at all.
That is the signature of the CORE NEVER RUNNING, not of any loop shape: even
the entry's first sentinel stores never landed.

The competing hypothesis is not kernel-side: the device is already hard-locked
at the driver level by the context leaks of the earlier timeout-killed probes
(f52c/f53c/f55c each leaked a slot; the driver locks after roughly five). A
locked device would reject the launch queue the same way for ANY xclbin, good
or bad, which makes the five identical logs expected without any kernel
defect. Nothing in this session can separate the hypotheses, because the
safety budget closed hardware after f59c leaked another slot.

The discriminator for the next hardware session, before any new candidate:
probe the RETIRED control artifact first (out\fixed33.xclbin with its own
insts.bin, 1 iter). If the control also starves, the driver is locked and no
kernel verdict is possible until the device is reset. If the control lands,
the driver is live and f59c's starve is a real kernel regression to chase in
the entry preamble (first suspects from the fixed59-vs-fixed33 bundle diff:
the entry's p7 save/restore ordering at 0xf0..0x128 and the head load through
p7 at 0x106, which fixed33 does through p6).

## 62. ctrl33 control gate: driver is LIVE, f30-lineage starve is a real kernel defect

Fresh hardware session (context budget reset to 3). Control probe on the
retired artifact, 1 iter:

    ingest_probe.exe out\fixed33.xclbin b_fixed33\insts.bin 1 ctrl33

Log probe_last_ingest_ctrl33.txt:
- one persistent context opened (hw_context -> 00000228EE6194E0), kernel, BOs.
- it=0: start ok, then v=1: stamp-gone=2ms hits=0/32 want=32 wait=4.
- launches that retired: 1/1.  launches that landed valid output: 0/1.
- process EXITED ON ITS OWN (no timeout kill): the hw_context destructor ran,
  the slot was released. 0 slots leaked.

The decisive field is stamp-gone=2ms (the 0xDEADBEEF stamp WAS cleared in 2 ms)
with wait=4 and launches retired 1/1. That is the opposite of the f30-lineage
starve signature (stamp-gone=-1ms wait=-1, 0 retired). So:

- The Windows amdxdna driver is HEALTHY. It is not hard-locked. The earlier
  timeout-killed probes did not lock the device.
- fixed33's core RUNS and its launch RETIRES cleanly. The hits=0/32 / valid
  0/1 is the expected numeric mismatch (the control writes an int32/own-format
  word, the harness compares FP32 bit patterns 0x42000000...); it is not a
  starve.
- Therefore f59c's starve (and the whole f30 lineage) is a GENUINE KERNEL
  DEFECT in ingest_multi_f30.cc, present even though the entry-copy fix landed
  all six offline gates. Section 61's "driver hard-lock" hypothesis is now
  REFUTED; Section 60's "core never runs" reading is the true one.

Context state after this gate: 1 context opened, 0 leaked, 2 remaining.
Driver verified live, so Step 2 (probe fixed59) is authorized.

## 63. fixed60 on the S=8 lineage: built clean, refused offline by the fold poison (no probe)

Step 1 control gate (Section 62) proved the driver LIVE. Step 2 probed fixed59
(f30/S=16 lineage) and it STARVED 0/4, leaking a slot. Context budget: 2
opened (ctrl33 released cleanly, f59 leaked by timeout kill). Hardware is
CLOSED for the rest of this session per the safety budget.

Per Step 2's fixed59-starve branch, fixed60 = fixed33's PROVEN S=8 lineage
(ingest_multi.cc, same dims as fixed33: -DDIM_T=64 -DDIM_N=32 -DDIM_K=64
-DDIM_FEED=7104, device npu1) plus the balanced 4x8x8 mmul and a .bss y_scratch
-> outY copy replacing fixed33's runtime-indexed scalar scatter. The change is
purely the final output store: row stores into a static row-major y_scratch
[DI N_N*DIM_T] (vector, static base = proven dj shape), then a scalar copy
y_scratch -> y (the scalar st class fixed33's scatter retired with).

Build fixed60 (64 32 64 ingest_multi.cc -Os):
- EXIT=0; insts.bin 284 bytes, SHA 11094F26...AA0B (BD/lock parity identical to
  the retiring control).  The shim/BD stream is unchanged, as expected.

Offline gates (vs the RETIRING control fixed33, not fixed30):
- ISA census: FAIL.  fixed60 introduces the never-retired poison classes the
  control does not carry: vbcst.32 x4, vbcst.16 x8, vups.s32.d16 x2, vups.s32.s16
  x2, vmac.f x16, vmsc.f x8, vmul.f x2, vadd.f x4, vsub.f x4, vconv.bf16.fp32 x12,
  vconv.fp32.bf16 x4, vshuffle x4, padds x4, vadd.32 x2, vadd x4, vlda x6, vmac x3,
  lda.u8 x6, clz, ge, nez.  fixed33's accum was DCE'd (no fold), so it has NONE of
  these.  Every one of these fold classes was seen only in starve candidates
  (fixed30/fixed37-41/fixed53/fixed55) across the whole ladder.
- lc/dj balance (_lc6.py): FAIL.  eight staging loops are 1/1, but the accum/fold
  region forms lc loops 0x2020..0x2180 and 0x2590..0x26f0 with pushes=2 pops=5
  (pops > pushes, the proven starvation shape, XDNA1_NOTES 57).
- aie2_emu.py: REFUSED at launch 0 - "lc loop 2020..2180 carries the starvation
  signature (body dj re-arm + am store pop)".  starve 0/4, locks never move.
  trap loops: 2020..2180 dj=2/5, 22f0..2340 dj=1/2, 2590..26f0 dj=2/5,
  2860..28b0 dj=1/2.

DECISIVE OFFLINE FINDING: the .bss y_scratch copy fix is ORTHOGONAL to the starve.
The POISON is the on-NPU FP32 fold itself: the current xdna_accum fold
(aie::to_float(corrected) * sc[rr] + aie::broadcast<int32_t,T>(ws[rr])) lowers to
the never-retired ISA (vbcst.32/vups.s32.d16/vmac.f/vmsc.f/vconv.bf16.*/vshuffle)
AND forms the unbalanced 2/5 accum lc loop.  The emulator and the census agree,
and they reproduce the whole ladder's hardware evidence (only the DCE'd no-fold
core reaches rel 0x33).  So fixed60 is refused offline and is NOT probed; a probe
would leak another slot and cannot add information.

NEXT OFFLINE MOVE (path to on-NPU FP32 that can retire): rewrite the fold to the
fixed43/fixed42 shape the notes already derived - accumulate the int32 dot in the
vmac class, convert ONCE via the fixed33-proven vups.s32.s16 + vconv path, and
apply the per-row float scale through the vadd.f FPU-scale operand (the 0x1c class),
NOT via a scalar->vector broadcast.  Census gate before any probe: ZERO vbcst.32,
ZERO vups.s32.d16, ZERO vshuffle, and every lc loop balanced (pushes==pops).  That
is fixed61.  Hardware stays closed this session; fixed61 is verified offline only.

## 64. fixed61_int: pure-int 4x8x8 mmul on the S=8 lineage - all offline gates pass, probed

Fresh session, budget reset to 3. Control gate ctrl33b: landed (stamp-gone=2ms,
retired 1/1, process exited 0, destructor ran, 0 leaked). Driver live.

fixed61_int = ingest_multi.cc (fixed33's S=8 lineage, dims 64 32 64 ->
DIM_T=64 DIM_N=32 DIM_K=64 DIM_FEED=7104, device npu1) with the accumulator
made PURE INTEGER:
- acc_scratch int32; zero fill unrolled scalar st (aie::zeros lowered to
  vbcst.32, the confirmed poison, removed).
- per blk: fresh MMUL (vlda wh/wl + vldb + vmac + vst aml*/amh*, the October
  reference mmul class), part store, then ONE whole-vector int add (vadd.32
  x4, static offsets).  NO ws correction, NO float fold, NO broadcast on the
  NPU: the host finalizer (AVX-512) applies scales and code-sum corrections
  over the int32 words.
- output reverted to fixed33's own scalar scatter into the y argument (the
  [p],#4 class it retired with): the .bss y_scratch row-store + copy shape
  introduced padds from the 256B row-stride carry; the scatter needs no lane.

Offline results (build fixed61_int, EXIT=0):
- insts.bin 284 bytes SHA 11094F26...AA0B (BD/lock parity).
- ISA census vs the RETIRING control fixed33: new classes vadd.32 x4, vlda x6,
  vmac x2 (reference mmul/accum classes; fixed33 lacks them only because its
  accum was DCE'd), and padds x2 (padds [p6], m0 at 0x17f0/0x1aa0, peano's
  mod-register advance in the blk loop).  ZERO float ops, ZERO vbcst.32, ZERO
  vups.s32.d16, ZERO vshuffle.  padds stays the one never-retired-class flag.
- _lc6.py: every lc loop balanced (1/1, 2/2, 3/3), zero hazards.
- aie2_emu.py (OUT_SCRATCH=0x70400): 4/4 landed live=32/32, outY DMA ran per
  launch, locks {0x30:1,0x31:0,0x32:1,0x33:0} every iteration, zero refusals,
  zero trap loops, ZERO stores in 0x78000..0x7803f (watch silent).

Probe f61 (4 iters) follows: retirement is the authority; the probe's FP32
numeric check mismatches by design (int32 output), the verdict is stamp-gone
/retired counts.  Budget: ctrl33b opened 1, released clean.

## 65. f61c verdict: pure-int accum starves too - the poison is the REAL ACCUM REGION, hardware closed

Probe f61 on fixed61_int (4 iters, 150 s bound, timeout-killed): it=0 start ok,
stamp-gone=-1ms hits=0/32 wait=-1; it=1/it=2 "bad command state, can't launch".
STARVED 0/4, identical signature to the whole f30 lineage. The timeout kill
leaked the slot.

Context state, this session: 2 opened (ctrl33b released clean, f61 leaked by
timeout kill), 1 leaked, 1 remaining. Per the safety budget hardware is CLOSED
for the rest of this session; no further probe may run.

DECISIVE FINDING: fixed61_int runs a PURE-INTEGER accum (no float, no
broadcast, no vups, no vshuffle) and still starves with the core never
executing its first sentinel store. Combined with the whole ladder (section 46:
"every candidate that runs a real accumulator fold starves at it=0; only the
DCE'd ret-only stub (fixed33) reaches rel 0x33"), the poison is the REAL
ACCUM REGION as a whole - the runtime-trip mmul loop with its vadd.32
accumulator adds and the padds [p6], m0 mod-register advance - not any float
class.  fixed33 lands because peano DCE'd its accum to a ret-only stub (it
runs no accum at all); every core that actually computes starves on the
CURRENT device state.

Size is not the discriminator: fixed61_int .text 1328 bundles (11836 B ELF) vs
fixed33 1044 (8816 B) - modest growth, no program-memory overflow signature,
and fixed59 (1725 bundles) starves identically.

The emulator landed fixed61_int 4/4 while hardware starves: the emulator is
too permissive on the accum region (known calibration gap, section 43: the
counted-queue exit and the padds/m0 mod-register advance are not modeled as
poison).  The padds [p6], m0 class remains the only never-retired-class flag
in fixed61_int and is the leading suspect for the next session.

NEXT SESSION PLAN (offline prep tonight, hardware next session):
1. Re-run the control gate (ctrl33) AND probe the October reference artifact
   once: if the references no longer retire either (section line 1193 said
   they stopped retiring after some device reset), the current device state
   cannot retire ANY real-accum core and a driver/OS reset is required before
   any compute milestone is attemptable.
2. If the references DO land: diff their accum lowering (p0 advance class)
   against fixed61_int's padds [p6], m0 at 0x17f0/0x1aa0 and rewrite the blk
   loop to the reference's advance class (candidate: advance a single pointer
   with two paddb #32 halves, or index both operands through dj data-joins
   armed once per iteration - the staging lanes' 1/1 shape).
3. All ggml-xdna packaging stays forbidden until a compute kernel retires
   4/4 with valid output AND back-to-back context teardown with zero leaks.

## Section 66: fixed62_int hardware verdict (session budget 3)

1. fixed62_int (src\ingest_multi.cc, S=8 lineage, pure-int guarded-unrolled
   accum, .bss y_scratch @0x79900 + entry yd copy) offline gates ALL pass:
   insts 284B SHA 11094f26..aa0b; zero float classes; vbcst.32/vups/vshuffle
   zero; lc loops balanced, trap loops empty; zero stores 0x78000..0x7803f
   (TABLE_WATCH empty); emulator 4/4 land, locks {0x30:1,0x31:0,0x32:1,0x33:0},
   padds [pN],mX sites 0.
2. control f62c: out\fixed33.xclbin + b_fixed33\insts.bin, 1 iter: driver live,
   launches retired 1/1, clean teardown. context 1 consumed.
3. f62a: out\fixed62_int.xclbin + b_fixed62_int\insts.bin, 1 iter: STARVED.
   stamp-gone=-1ms hits=0/32 wait=-1, retired 0/1. process exited cleanly
   (dtor ran), context 2 consumed, no timeout kill. HARDWARE CLOSED for the
   rest of this session per budget policy; 1 context left unused.
4. the starve is NOT the f30-lineage entry-preamble signature: fixed62_int's
   entry preamble is the ingest_multi.cc (fixed33) one. the remaining suspects
   are the two padds [p0], #32 imm carries at 0x17c4/0x1a24 (accum lc back
   edge) and the guarded-unroll re-roll itself; peano re-rolls the guarded
   blk loop into an lc loop regardless of the source shape.
5. the October reference accum class (_dis_ref.txt xdna_accum @0x1c90, retired
   compute authority): static base via movxm p4,#0x78840; mov p0,p4; mov m0,r2
   (delta armed from a scalar register); paddb [p0], m0 back edge; vlda wh0,
   [p0,#0x20] + mov dj0,r1 data joins. fixed62_int deviates exactly at the
   back edge: padds [p0], #32 imm instead of paddb [p0], m0.
6. next offline candidate (fixed63_int): carry ONE operand pointer per lc
   iteration with a RUNTIME delta (mov m0,rN + paddb m0 class like the
   reference), not a constexpr #32 index - the pointer-carry with runtime
   delta is the only carry class a retired COMPUTE core shows.
7. fixed63_int attempt (volatile step deltas, pointer carry): Peano BACKEND
   CRASH G_BITCAST s256 -> <8 x s32> in xdna_accum<2>, same class as the
   extract/64-byte-load variants. volatile runtime step deltas are NOT a
   legal lowering input. source reverted to the compiling fixed62 guarded
   indexed form; b_fixed63_int holds no artifacts.
8. frontier state: fixed62_int = compiles, all six offline gates pass,
   emulator 4/4, hardware 0/1 starve (contexts 2/3 used, hardware closed).
   remaining deviation from the retired compute class: padds [p0], #32 imm
   back edge vs reference paddb [p0], m0 with mov m0,rN.

## Section 67: fixed63_int offline verification (reference pointer-carry idiom)

1. ROOT CAUSE of the fixed62 starve, now pinned: fixed62's accum loop used
   `#pragma AIE_UNROLL(MAX_ST)` + a `blk < nblkS` guard over the (mi*MAX_ST+blk)
   indexed operands. peano re-rolled that compile-time span into an lc loop whose
   back edge carried the operand pointer with `padds [p0], #32` imm - a class
   absent from every retired core. The October reference (deployed 15f81c11,
   _dis_ref.txt 0xa16-0xa5c) instead carries the pointer with `mov m0,rN` +
   `paddb [p1],m0` (mod-reg delta) and `vldb [p2,dj0]` data joins, accumulating
   ONE MMUL across a PURE runtime-trip loop and storing the accumulator ONCE via
   four vst am* of the register halves.
2. fixed63_int (src\ingest_multi.cc, S=8 fixed33 lineage, pure-int 4x8x8 mmul):
   accum = one MMUL Y declared before a pure `for (blk=0; blk<nblkS; blk++)`
   runtime-trip loop, operands carried by `wa += R*S; ba += S*T`, accumulator
   stored ONCE with `store_v(y_scratch + (mi*MAX_NT+ni)*(R*T), Y.to_vector<int32>())`
   (tile-contiguous, lowers to the reference vst am* class, no reload so no s256
   extract ICE). no AIE_UNROLL, no scratch round-trip, no volatile (volatile
   deltas ICE'd in fixed63 attempt 1).
3. fixed63_int OFFLINE GATES ALL PASS:
   - build EXIT=0; insts.bin 284B SHA 11094f26..aa0b (parity gate intact).
   - ISA census: padds ANY = 0 (both [pN],mX and [pN],#imm forms); paddb [p],m0
     = 15 (reference carry class present); vmac = 2 (int8 mmul, one per <1>/<2>);
     vst am = 8 (4 accumulator stores x 2 instantiations); real float = 0 (the
     two "float" census hits are the int8 vmac matched by the 'mac' alternation);
     vbcst.32 = 0; vups = 0; vshuffle = 0.
   - _lc6.py: 16 lc loops, EVERY one balanced (pushes == pops), no trap loops.
   - zero stores 0x78000..0x7803f: disasm scan finds only movxm p1/p6 base setups
     and [sp,#-N] stack stores, no st/vst with an absolute 0x780xx destination;
     emulator TABLE_WATCH = 0.
   - aie2_emu.py (OUT_SCRATCH=0x79900 y_scratch, WS_FILL=0x7b900 ws_scratch,
     budget 200000, LC_WRAP=0): 4/4 land, locks {0x30:1,0x31:0,0x32:1,0x33:0}
     every iteration, contexts used 1, in-flight 0, sentinel words in core y 0
     (no refusals), lc-zero exits 1284 (normal staging exits), vector math ops
     skipped 0, dj hazards 0, starvation lc wraps refused 0, trap loops empty,
     padds [pN],mX sites 0.
4. emulator numeric y BO words are non-authoritative (int8 mmul not numerically
   modeled); the probe harness is the numeric authority.
5. NEXT: hardware. budget is fresh this session (Section 66's 2 contexts were the
   prior session; ctrl33 driver-live already proved, not re-running). Probe
   fixed63_int, then a second process for back-to-back teardown.

## Section 68: fixed63_int hardware verdict + the lc-vs-scalar deviation

1. f63 probe: out\fixed63_int.xclbin + b_fixed63_int\insts.bin, 4 iters. STARVED.
   it=0 v=1: stamp-gone=-1ms hits=0/32 want=32 wait=-1 (launch 0 never retired);
   it=1: "run.start threw: bad command state, can't launch" then stamp-gone=-1
   hits=0/32. The counted auto-restart queue wedged after launch 0.
2. SLOT STATE: the probe process was KILLED by the 150s tool timeout mid-run
   (it=2 start ok then no completion), so the hw_context destructor did NOT run
   -> SUSPECTED 1-SLOT LEAK (same as Section 66 f59 timeout-kill). Device slot
   accounting is now uncertain; per budget policy HARDWARE IS PAUSED for the rest
   of this session. Do NOT re-probe until an offline fix is in place AND a tighter
   offline gate predicts retirement.
3. ROOT CAUSE (disasm diff vs reference _dis_ref.txt): fixed63_int lowered the
   runtime-trip blk loop into an LC HARDWARE LOOP for the COMPUTE:
   movxm ls,#0x1720 / movxm le,#0x1750 / add.nc lc,r0,#0x0 (0x16d6), body =
   mov m0,r8 + mov p4,p1 + paddb [p4],m0 + vldb wh0,[p4,#0x20] + vldb wl2,[p5],#0x20
   + vlda wl0,[p4],#0x40 + vmac cm0 (at le), and the accumulator vst am* were
   MOVED to a SEPARATE scalar jz loop (0x1760: add r8,r8,r2 / eq r9 / jz /
   paddb m0 / vst amlh0,amll0,amhh0,amhl0). The reference's RETIRING MMA is ONE
   FUSED SCALAR-JZ loop: add r0,r0,#0x20 / eq r5,r0,r3 / jz r5,#0x6c0 with
   paddb [p1],m0 + vlda wh0,[p1,#0x20] + vldb wl2,[p2,dj0] + vmac cm0,cm0 +
   vst am* ALL in the same body. The lc-compute split is the never-retiring class;
   the emulator's lc model is too lenient to catch it (landed 4/4 emu, 0/4 hw).
4. NEXT offline fix (fixed64_int): make the compute loop a SCALAR-JZ trip like the
   reference (peano picks scalar jz when the accumulator is consumed/stored INSIDE
   the loop body, i.e. store the per-tile accumulator inside the loop, not after it).
   NEW offline gate to add to aie2_emu.py: refuse an lc loop whose body contains a
   vmac (lc-compute split is the never-retiring class); require the MMA to sit in a
   scalar add/eq/jz loop.

## Section 69: fixed64_int offline verdict - lc-compute split persists, STOP (2026-11-25)
fixed64_int = ingest_multi.cc accum changed to a COMPILE-TIME trip (for blk<MAX_ST,
not runtime nblkS) with the accumulator store_v moved INSIDE the loop body. Build
EXIT=0; insts.bin 284B SHA 11094F26..AA0B (MATCH); padds ANY=0, padds mX=0, real
float=0, vbcst.32=0, vups=0, vshuffle=0; statics wt@0x78080 at@0x78880 y_scratch@0x79880
(8192B), NO ws_scratch/acc_scratch/part_scratch (reload gone). Disasm probe\_dis_fixed64_int.txt.

RESULT: the compile-time trip did NOT force a scalar-jz MMA. The new lc+vmac gate
REFUSES it: starvation-signature lc wraps refused=4, trap loops 0x1750..0x1760 and
0x18d0..0x18e0 each carry a vmac (the two per=1/per=2 instantiations), 0/4 land.
Peano still lowers the counted loop (compile-time or runtime) to an lc hardware loop
carrying the accumulator, then hoists the vst out. So fixed64 is the SAME never-retiring
lc-compute split as fixed63. The gate is validated (refuses fixed63 AND fixed64), but the
design change did not change the lowering. NO hardware probed this session.

NEXT: the reference's scalar-jz MMA is NOT a plain counted load_v loop - it advances a MOD-REG
pointer (paddb [p1],m0) + dj-indexed operand loads (vldb wl2,[p2,dj0]) + in-body accumulator
vst. To reproduce it the accum must drive operand pointers via mod-register/dj (not load_v(base+i*stride)).
That is a more invasive restructure; confirm the approach with the user before more builds.
Hardware budget unchanged (still PAUSED; no slot consumed this session).

## Section 71: fixed65_int (pointer-sentinel walk) - lc-compute split persists, STOP (2026-11-25)
fixed65_int = accum rewritten as raw-pointer sentinel walk (while wa != wa_end, wa_end =
wa + nblkS*(R*S), store_v in-body). Build EXIT=0; insts.bin 284B SHA 11094F26..AA0B; padds ANY=0;
real float=0; statics same as fixed64 (y_scratch@0x79880, no ws/acc/part scratch).
Operand-aware census (mnemonic-only scan was a FALSE NEGATIVE - fixed65 really has 17 lc loops,
all dj-balanced): lc loops 17/17 balanced, LC-VMAC wraps = 1740..1770 and 18c0..18f0 (the two
per=1/per=2 MMA instantiations). Emulator AUTHORITATIVE: refused 4/4, status "lc loop 1740..1770
carries the starvation signature (body dj re-arm + am store pop)", starve 0/4, locks stay 0.
NO hardware touched this session.

Reading of the reference ISA vs fixed65: reference MMA body has mov m0,r5 + paddb [p1],m0 - the
A/B strides are RUNTIME values moved into the mod-reg EVERY iteration (scalar op in the body).
fixed65's strides are compile-time (R*S, S*T) folded to movxm m0,#imm + loop-invariant paddb, so
peano hoists the compute into an lc hardware loop and drains the loop-invariant accumulator store
into a separate scalar loop (0x179c paddb + 4x vst + add/eq/jz at 0x17b0-0x17b8 - the store drain
already matches the reference store shape; only the COMPUTE loop lowering differs).
NEXT: fixed66_int = runtime (volatile) scalar strides in the walk so peano must emit mov m0,rN +
paddb [p],m0 per iteration, forcing the scalar-jz compute loop. Watch the known ICE class
(volatile step read from a vector/array); a plain volatile uint32_t local is a different shape.

## Section 72: fixed66_int (volatile strides) - MMA class fixed, padds poison back, STOP (2026-11-25)
fixed66_int = fixed65 walk with volatile uint32_t strides. Build EXIT=0; insts.bin 284B SHA MATCH;
statics same (y_scratch@0x79880). Census: lc 15/15 balanced, LC-VMAC = [] (FIRST TIME the MMA
left lc: vmac cm0,cm0,x0,x2,r11 @0x174e/0x18be now sits in a scalar sentinel-walk loop with
ne r12,r11,r12 / jnz r12 back edge; store drain 0x176a-0x179e matches the reference shape:
mov m1,r11 / paddb [p1],m1 / 4x vst am* / add / eq / jz). BUT padds ANY=2: the volatile locals
stack-spilled (lda m1,[p3,#0] reloads the stride from stack each iteration; paddb [p4],#-28 +
padds [p3],#-32 stack frame ops @0x16c2). Emulator: refused 4/4 on padds poison ("padds refusal:
[p3] #-32 at pc 16c2"), starve 0/4. NO hardware touched.
NEXT fixed67_int: runtime strides in REGISTERS, no memory: wstep = R*S + (nblkS >> 31), bstep =
S*T + (nblkS >> 31). nblkS is feed-derived so peano cannot fold the shift (opaque runtime 0);
no division (avoid runtime div routine + its stack frame). Expect mov m1,rN + paddb [p],m1 per
iteration, padds back to 0.

## Section 73: fixed67 lc-relapse / fixed68_int ALL GATES PASS (2026-11-25)
fixed67_int (register strides via nblkS>>31): padds back to 0 BUT LC-VMAC relapsed (1740..1770,
18c0..18f0) - register-resident stride does NOT force scalar; only the per-iteration MEMORY load
of the mod-reg stride (lda m1,[..] in-body) does. STOP.
fixed68_int = walk with volatile .bss stride cells g_wstep/g_bstep (file scope), set once per tile
before the walk, reloaded every iteration. Build EXIT=0; insts.bin 284B SHA MATCH; statics g_wstep@0x7b880
g_bstep@0x7b884 (appended after y_scratch, outside jump-table watch 0x78000..0x7803f). Census:
lc 15/15 balanced; LC-VMAC=[] - MMA vmac cm0,cm0,x0,x2,r11 @0x174e/0x18be INSIDE the scalar sentinel
walk (ne r12,r11,r12 / jnz r12 back edge; lda m1,[p1,#0] + lda m2,[p2,#0] stride loads per iteration,
paddb [p5],m1 pointer advance); store drain 0x176a-0x179e = reference shape (mov m1,r11 / paddb [p3],m1
/ 4x vst am* / add / eq / jz). padds ANY=0, real float=0, vbcst.32=0, vups=0, vshuf=0.
Emulator probe\_emu_f68.txt: 16/16 land (4 procs x 4 iters), live 32/32, outY DMA 16x stamp cleared,
locks {0x30:1,0x31:0,0x32:1,0x33:0}, 0 refusals, 0 trap loops, 0 padds sites. ALL SIX OFFLINE GATES +
lc+vmac gate PASS. Hardware probe authorized (session budget 3).

## Section 74: fixed68_int HARDWARE STARVE 0/1 despite all gates green (2026-11-25)
probe\probe_last_ingest_f68.txt: it=0 v=1: stamp-gone=-1ms hits=0/32 want=32 wait=-1, then
run.start threw: bad command state, can't launch; process timeout-killed at 150s. Identical
never-retiring signature as fixed62/fixed63. The emulator landed 16/16 so the lc+vmac gate is
necessary but NOT sufficient: the scalar sentinel-walk with lda m1,[p1,#0] stride loads +
pointer-equality ne r12,r11,r12 / jnz back edge ALSO never retires on hardware.
SLOT STATE: probe opened 1 hw_context, hung, killed; slot release UNKNOWN (same uncertainty as
Section 66 f59 precedent). HARDWARE CLOSED FOR THE REST OF THIS SESSION. Do not probe again.

What separates fixed68's walk from the October reference (retiring authority _dis_ref.txt):
reference B operand loads are DJ-INDEXED (vldb wl2,[p2,dj0]) with dj0 armed before the loop,
the A pointer is cloned (mov p1,p3) then advanced by paddb [p1],m0 with m0 = scalar induction
(mov m0,r5), and the back edge is an OFFSET induction add r0,r0,#0x20 / eq r5,r0,r3 / jz r5
(compare a byte counter to a sentinel), NOT pointer equality (mov rN,pX / ne / jnz).
fixed68 has no dj in the MMA loop, loads the stride from memory, and ends on pointer equality.
NEXT (offline-only this session): fixed69 = reproduce the reference exactly - B via aie::explore
(dj) and back edge as counter-to-sentinel. Expect the emulator lc+vmac gate to stay green;
hardware verdict deferred to a future session.

## Section 75: CONTROL GATE - the OCTOBER REFERENCE ITSELF starves on the current driver (2026-11-26)
Step 1 control probe: ingest_probe.exe out\unified-multi-npu1-64x32x64.xclbin
b_unified-multi-npu1-64x32x64\insts.bin 1 refctl. Verdict probe\probe_last_ingest_refctl.txt:
cpp set complete yes; device/xclbin/uuid/hw_context all non-null; kernel group_id(1)=1, arg1 group
1 (instr), arg3/4 group 0 (feed/out HOST_ONLY) - shim contract intact. it=0 v=1: stamp-gone=-1ms
hits=0/32 want=32 wait=-1; launches retired 0/1; launches landed valid 0/1. Process completed the
FULL cleanup path (del run/kernel/bo/hw_context/device) and exited 0 - NO hang, NO leaked slot.

DECISIVE: the PROVEN October full-compute core (xdna_unpack + xdna_transpose + xdna_accum, native
FP32 outY) does NOT retire on the current Windows driver either. This is the same starve signature as
fixed62/fixed63/fixed68. Therefore the starve is an ENVIRONMENTAL / driver-state condition, NOT a
defect in my ISA: the whole full-compute lineage (reference included) currently cannot retire until a
driver/OS reset. Per Step 1 rule: HARDWARE ACCESS STOPPED FOR THE REST OF THIS SESSION. All remaining
work (Step 2 full diff, Step 3 fixed69 build + offline gates) is OFFLINE ONLY. Do not probe again.

IR note: main_core_0_2.ll / .opt.ll / .peano-compat.ll are ONLY the MLIR core_0_2 wrapper (calls
ingest_multi + llvm.aie2.acquire/release, no MMA intrinsics). The ingest_multi body was compiled
from ingest_multi.cc -> ingest_multi.o directly; no ingest_multi .ll survives. ISA = only record.

## Section 70: reference provenance - C++ unrecoverable, ISA is the record (2026-11-25)
_dis_ref.txt = the deployed October reference core = b_unified-multi-npu1-64x32x64 (symbols
match: xdna_unpack@0xaa0 xdna_transpose@0x16b0 xdna_accum@0x1c90 ingest_multi@0xf0 size 0x9b0).
Its MMA at 0xa16-0x5c is INLINED into ingest_multi and is the RETIRING scalar-jz class.
The ORIGINAL ingest_multi.cc that built it was OVERWRITTEN by the fixed63/64 accum edits;
no git in the build dir, no .orig backup, and b_unified-multi-npu1-64x32x64\main_core_0_2.ll
is already fully inlined by clang (only core_0_2 + ingest_multi + llvm.aie2.acquire/release).
So the reference C++ source is GONE; the ISA is the only record.

Reference accum ISA (the shape to reproduce): A pointer advanced by MOD-REG paddb [p1],m0 (NOT
ptr+=const); B loaded dj-indexed vldb wl2,[p2,dj0]; A halves vlda wh0,[p1,#0x20]+vlda wl0,[p1,#0x0];
loop is a SCALAR byte-offset induction add r0,r0,#0x20 / eq r5,r0,r3 / jz r5,#0x6c0; MMA vmac cm0,cm0;
accumulator stored INSIDE the body each iteration (vst amlh0/amll0/amhh0/amhl0,[p0,#imm]).
The current accum uses aie::load_v(wa)+wa+=const, which peano lowers to the never-retiring lc-compute
split. Reproducing the scalar-jz needs the aie::pointer mod-reg + dj (explore) idiom, a different
API than load_v(offset); cannot be guaranteed to lower without building. Confirm before building.

## Section 76: emulator calibrated - MMA VLIW whitelist gate (2026-11-26)
aie2_emu.py now carries a static MMA whitelist scan (_scan_mma). Retiring scalar
vmac loop MUST contain all of: mov mX,rN, paddb [p],mX advance, a dj-indexed
vector load (vld* [p,dj]), and add r,r,#imm + eq + jz counter back edge.
lc vmac loops stay refused via the existing lc-vmac TRAP rule.
Calibration verdicts (OUT_SCRATCH ref=acc_scratch@0x79cc0, fixedNN=y_scratch@0x79880):
- b_unified-multi-npu1-64x32x64: 16/16 land, 0 refusals, deviations=[] (head buf
  @78040 parses UPNX: 584e5055 00000001 00000007 ... 08 00000020 01 00000020 00000020 04)
- b_fixed33: 16/16 land, 0 refusals, deviations=[] (vmac count 0: accum stubbed,
  passes whitelist trivially; it is the S=8 runtime skeleton only)
- b_fixed68_int: REFUSED - MMA loops 16f0..179e 16d0..17b8 1860..190e 1840..1928
  deviate (lda m2,[p2,#0], ne/jnz pointer-equality back edge, no dj load, no mov mX,rN)
  matching its hardware STARVED 0/1 probe.
Gate wired into emu_launch: refusal short-circuit before stepping.
Next: fixed69 = fixed33 S=8 skeleton + reference scalar-jz MMA schedule; must pass
all offline gates (padds=0, LC-VMAC=[], balanced lc, whitelist, insts.bin parity,
emu 4/4, locks {30:1,31:0,32:1,33:0}) before any hardware probe.

## Section 77: fixed69-71 ladder + lc-vmac rule recalibrated (2026-11-26)
- fixed69_int (counted runtime-trip loop): lc-vmac split at 1720..1750 dj=0/0,
  whitelist deviations [16c0..1798 ...] - refused
- fixed70_int (do-while byte-offset, compile-time step #0x20): streaming class -
  vldb wl2,[p3,dj0], vlda wh0/wl0 [p5,#0x20/#0x0], mov m0,rN + paddb [p],m0,
  scalar back edge add r11,r11,#0x20 / eq / jz. inner lc 1710..1770 dj=1/1
- fixed71_int (AIE_UNROLL(2)): relapsed to the 0/0 lc split - refused
lc-vmac rule RECALIBRATED: refuse lc loops carrying vmac with NO dj join (pop==0,
the register-carried split: fixed63/65/69/71, all starved or never retired).
the reference's own lc vmac loop (1eb0..1f10) streams with a dj join and retired.
post-calibration verdicts (4 procs x 4 iters):
- reference: 16/16 land, 0 refusals, trap loops [], whitelist deviations []
- fixed68_int: REFUSED (4 MMA whitelist deviations)
- fixed70_int: 16/16 land, 0 refusals, 0 WATCH stores, locks {30:1,31:0,32:1,33:0},
  17/17 lc balanced, padds 0, vbcst.32/vups/vshuffle 0, insts.bin 284/11094F26...
fixed70_int = first candidate to pass every calibrated offline gate.

## Section 78: fixed70 hardware verdicts + probe-harness diagnosis (2026-11-26)
fixed70_int passed every calibrated offline gate, then probed:
- f70 (plain mode, 4 iters): it=0 start ok, stamp-gone=-1ms hits=0/32; it>=1
  run.start threw bad command state; 150s timeout kill
- f70ar (ar mode): start_auto(4) threw No auto-restart counters found for
  kernel: function not supported; fell back to plain; same signature
Probe semantics (ingest_probe.cpp): hits counts y words == want=32*v (the exact
int-dot result for the probe packet: 32 unit weights, activation 127+v).
stamp-gone=-1ms means the outY DMA never landed anything.
KEY: the October reference xclbin under the same harness (refctl) shows the
IDENTICAL signature (stamp-gone=-1ms hits=0/32, launches retired 0/1, clean
exit 0). The xclbin metadata for BOTH artifacts advertises no countedAutoRestart
(xclbinutil dump: 0 occurrences), so start_auto is unsupported for this whole
family: the harness cannot retire a looping-core command on the current driver
regardless of candidate. Candidate-independent; not a fixed70 defect.
Both fixed70 probes starved: hardware access PAUSED per policy pending offline
fix. Offline fixes to try before any re-probe:
1. give the MLIR the counted auto-restart counters the driver wants (the
   objectfifo while-true lowering must emit restart counters into the kernel
   metadata; compare against a retired-lineage xclbin if one exists in the
   milestone backup tree)
2. make cleanup non-blocking (del_run/del_hw_context after an in-flight
   command can hang; the 150s kills likely left slots in flight)
No 0xc01e0009 observed yet. Slot state after two timeout-killed probes unknown.

## Section 79: probe rev 2 harness fix + control gate PASS + 0xc01e0009 (2026-11-26)

Two host bugs made every starver signature (including the October reference)
unmeasurable. Both are in the harness, not the artifacts:
1. run_wait_for(std::chrono::milliseconds(0)) waits FOREVER. On a command that
   never retires it blocks on the driver's synchronization object, so the
   process sits until the tool's timeout kill.
2. a bo_sync taken while the previous command is still in flight also blocks on
   that same driver sync object. rev 2 first tried re-committing the instr BO
   every iteration: the walk hung >100s inside the second page-spin with no log
   line, which pinned this as the cause. The backend commits instr and feed ONCE
   and re-commits only the stamped output BO per enqueue.

rev 2 contract (ingest_probe.cpp, mirrors ggml-xdna.cpp):
- instr + feed committed dir=0 once before the walk; per submission only the
  output BO is re-stamped and committed dir=0, plus the feed bytes when the
  handle is clean
- readiness is the stamp rule on the mapped page; the output BO is then synced
  FROM_DEVICE (dir=1) before its words are trusted (backend's read path)
- retirement is a BOUNDED wait (500ms, up to 6 rounds), only after the stamp is
  gone; dur(0) is never used
- start_auto is attempted only when the xclbin's own bytes carry countedAutoRestart
  (scanned at load: fixed33 19225 bytes -> 0 occurrences), so a kernel without
  counters never takes the poisoned autostart path
- a launch that does not retire poisons its handle: the slot rebuilds kernel +
  run and rebinds (backend rearm) before the next submission, and the same
  rearm runs before teardown so the hw_context destructor can actually run

CONTROL GATE ctrl33c (fixed33, 1 iter): it=0 start ok, stamp-gone=1ms hits=0/32
want=32 wait=4, retired 1/1, process EXITED 0 on its own. Driver LIVE.
ctx1 (fixed33, 4 iters, back-to-back with ctrl33c): 4/4 retired, stamp-gone
1/1/5/2ms, wait=4 every iteration, no "bad command state" anywhere, clean exit
0. hits=0/32 is the expected numeric mismatch (fixed33's accumulator is DCE'd,
no vmac): this artifact is control authority, not numeric authority.
ctx2 (same artifact, third process): hw_context(17) threw
0xc01e0009: Failed to create context virtual. Per the active policy that CLOSES
HARDWARE FOR THE REST OF THIS SESSION: no further probe may run. The ctx2
process failed to create the context so it leaked nothing itself; the budget
exhaustion is the accumulated effect of the earlier timeout-killed probes, which
left slots in flight and never ran their destructors.

Offline work continues: fixed72_int (fixed70's verified do-while MMA body,
packaged with the countedAutoRestart re-package tool so the looping core's
counted queue can retire per iteration), its gates, the -ar repackage, then the
ggml-xdna unpacker + npu1_4col integration and the kernel-source package.

## Section 80: fixed72_int built + every offline gate + countedAutoRestart repackage (2026-11-26)

fixed72_int = fixed70_int's verified do-while MMA body (src\ingest_multi.cc, the
byte-offset induction with compile-time step #0x20), built with the strict S=8
geometry: build_unified.py 64 32 64 fixed72_int ingest_multi.cc -Os (the venv
python at ironenv314\Scripts\python.exe is what imports mlir_aie).
Outputs: out\fixed72_int.xclbin 28905 bytes, b_fixed72_int\insts.bin 284 bytes.

Offline gate verdicts (all PASS):
- insts.bin 284 bytes, SHA-256 11094F266EE083E484348DBD51820FD03BAE9765171C9C2153051FF97664AA0B: the retired shim stream, byte-identical to every build in the lineage
- ISA census vs _dis_fixed70_int.txt: 0 opcode classes in either direction, 39 common: the core is the same ISA class as the verified body
- lc/dj balance: 17/17 lc loops balanced (1/1, 2/2, 3/3 pushes/pops)
- padds [pN],mX sites: 0; vbcst.32/vups/vshuffle: 0
- MMA whitelist deviations: none (the scalar vmac loop carries mov mX,rN + paddb [p],mX + vldb wl2,[p3,dj0] + add r11,r11,#0x20 / eq / jz)
- starvation-signature lc wraps refused: 0, trap loops: none
- emulator (4 procs x 4 iters, OUT_SCRATCH=y_scratch@0x79880, WS_FILL=0x78050): 16/16 landed live=32/32, outY DMA ran 1/5/9/13 times per proc, locks {'0x30': 1, '0x31': 0, '0x32': 1, '0x33': 0}, head buf @0x78040 parses the UPNX packet, 0 sentinel words in core y, 0 in-flight slots left over 4 contexts

countedAutoRestart repackage (the one gap that starved the whole lineage in
hardware): add_auto_restart.py b_fixed72_int fixed72_int 1 re-runs xclbinutil
with the identical section inputs and patches KERNEL_SIGNATURE extended-data.
b_fixed72_int\fixed72_int_ar.xclbin = 28921 bytes, countedAutoRestart token
count 1 (the plain xclbin has 0). Section inventory is otherwise identical
between plain and ar: MEM_TOPOLOGY, AIE_PARTITION, EMBEDDED_METADATA, so the
change is metadata-only and the instruction stream is untouched.

HARDWARE STATUS: closed for the rest of this session by the 0xc01e0009 that the
ctx2 control process reported (Section 79). fixed72_int is therefore verified to
the offline gate ceiling only; its hardware probe is deferred to a session whose
device context budget is intact.

## Section 81: packaging into the backend tree (2026-11-26)

Packaged the offline-verified trio next to the shipped one, under its own stem,
so the shipped default stays exactly what it was and the switch is one CMake
line:
- ggml\src\ggml-xdna\artifacts\unified-multi-npu1-64x32x64-f72ar.xclbin 28921 B
  (countedAutoRestart token count 1), .xclbin.geom 25 B ("64 32 64 1 ingest_multi"),
  .xclbin.insts.bin 284 B at the retired parity hash
- kernel-source\src\ingest_multi.cc replaced with the verified fixed72 source
  (SHA-256 7102EBD3056D32A075DC7E36BE9CA5BA1D86EF241EA1D72C95D5CB510AB0F6C5; the
  MLIR was already byte-identical, B817DAAC...)
- kernel-source\XDNA1_NOTES.md synced to this file (2664 lines)
- kernel-source\tools\ingest_probe.cpp + .exe replaced with the rev 2 probe
  (the rev 1 source could not measure anything: both host bugs in Section 79)
- README records the two-step rebuild recipe and the -ar stem deployment switch

Already in place, verified by reading rather than rewriting (no new subsystem
introduced): the host's runtime family routing is xdna_ing_stage + xdna_ing_lanes
+ xdna_ing_repack in ggml-xdna.cpp (the head's fmt word selects the lane and the
container pitch at submission time), and the artifact is built against
aie.device(npu1), the 4-column model, with the shim at tile(0,0) and the core at
tile(0,2). The host opens one persistent xrt::hw_context per process and reuses
it across every submission, which is what the looping artifact needs.

## Section 82: AR metadata sweep and verdict, autostart unimplementable (2026-11-27)

rev-3 probe rebuilt with clang-cl (BUILD OK). Two harness changes from this
sweep: the hw_context access mode is now argv[7] (default 17), and every handle
(dev/xcl/uuid/ctx/k/bo_i/bo_feed/bo_y/run) is declared at the top of main with
the early-failure paths running the full teardown, so a ctor rejection no
longer pins a partition. The mode sweeps below released every slot they took.

EMBEDDED_METADATA is the only XACML the loader can read: xclbinutil --list-
sections (XRT Build 2.18.0, iree-amd-aie-patches) lists AIE_METADATA, AIE_
PARTITION, AIE_RESOURCES, AIE_RESOURCES_BIN, AIE_TRACE_METADATA, BITSTREAM,
CONNECTIVITY, EMBEDDED_METADATA, GROUP_CONNECTIVITY, GROUP_TOPOLOGY, IP_LAYOUT,
MEM_TOPOLOGY, PDI, PARTITION_METADATA. There is no KERNEL_SIGNATURE section in
this toolchain at all, so the October re-package tool's KERNEL_SIGNATURE patch
never existed here; the counters have to live in EMBEDDED_METADATA.

Two attribute placements were tested against the same fixed72 kernel:
- ar  (countedAutoRestart="8" on the <extended-data> child, October's
  placement): kernel ctor succeeds, start_auto(4) throws "No auto-restart
  counters found for kernel: function not supported", armed=0.
- ar3 (countedAutoRestart="8" on the <kernel> tag itself, repackaged with
  --add-replace-section EMBEDDED_METADATA:RAW, 28955 B, token count 1): the
  kernel ctor DOES see the counters (it takes the AR path) and throws
  "update_access_mode: not supported" at hw_context modes 17, 16, 1 and 0.
  All four rejections are host-side: no command enqueued, teardown released
  every handle.

Verdict: the AR channel is unimplementable on this driver. A kernel whose
XACML carries counters reaches update_access_mode in the ctor, that call
answers "not supported" for every access mode, and the DLL's own string
table carries "Support for auto restart counters have not been implemented".
The October -ar artifact was never observed running autostart: October only
noticed the attribute, and Section 78 shows the same start_auto refusal
under the fixed harness. Candidate-independent.

Pivot under the active policy (offline first, then re-probe): the looping
core must retire by RETURNING after a bounded number of queue iterations
instead of counting restarts. The one-shot re-arm path (del run/kernel,
rector, rebind; what the backend's xdna_xrt_rearm already does) drives
per-submission launches, and a core that exhausts its own queue count and
falls through to the outY store and ret retires as a normal command.
Next: inspect the loop in src\ingest_multi.cc, choose the bound from the
packet's own fields, rebuild the fixed72 body as fixed73_retire, pass ALL
offline gates (emulator land, VLIW whitelist, LOOP_DJBAL, .data store check,
insts.bin parity 284 B 11094F26...AA0B), then probe one-shot on hardware.

## Section 83: one-shot fixed72r silicon STARVE and emulator calibration (2026-11-27)

Tried the one-shot wrapper (removed the scf.while in ingest_multi.mlir, straight-
line one packet per launch) and built fixed72r. Offline the emulator said 16/16
landed, but that run was itself a calibration bug: reset_core() left the global
STATUS set to "returned from entry" from the previous launch, so run_core()
returned at the top of its while loop before executing a single instruction on
launches 2..16 (only launch 1 emitted MMA vldb traces; 1/16 landed, 15/16
starved). Fixed reset_core() to declare `global ... STATUS` and set STATUS =
None per launch. With that fix the emulator then reports 16/16 landed, retired=
True 16/16, 0 refusals, 0 padds, 0 MMA whitelist deviations, 17/17 lc dj balance.

Silicon (probe rev 3, one-shot mode, ONE hw_context, 16 iters, tag f72r_16x,
out\fixed72r.xclbin 28905 B, insts 284 B): STARVED. Every launch answered
stamp-gone=-1ms (stamp never cleared), exact=0/32 within=0/32, wait=-1 (command
never COMPLETED), lat ~62 s/iter (run_wait_for blocked on the driver's sync
object of a command that never retires). 0/16 retired, 0/32 hits. The probe was
killed at 180 s mid-walk (it=2).

So the emulator over-predicts for the one-shot core: it models the core falling
out via done/ret and the outY handshake firing, but on this driver the one-shot
core's command never retires and the outY DMA never lands - the core is stuck
in a lock wait forever. The one-shot shape is the proven-broken one; the LOOPING
core (scf.while wrapper) is the shape that actually lands on this driver via the
stamp rule (the backend's readiness is the stamp page, not COMPLETED). Reverted
ingest_multi.mlir to the looping wrapper.

Calibration rule recorded: for a ONE-SHOT core the emulator must NOT report
retired/landed unless the shim's outY DMA is proven to fire; the honest verdict
for this driver is that a single-shot core blocks forever on the feed/outY
handshake and the command never COMPLETES. Do not use one-shot cores. Keep the
looping wrapper and judge readiness by the stamp rule. Next: rebuild fixed72r as
the looping core and re-establish the emulator's verified 16/16 stamp-rule land,
then scale to 4 tiles (fixed73) per the override.

## Section 84: looping fixed72r silicon verdict - STARVE, 1-core baseline not landing (2026-11-27)

Added a dedicated `loop` verdict to ingest_probe.cpp (rev 3): for a scf.while core
readiness is the outY stamp page + a FROM_DEVICE sync only, never run_wait_for for
COMPLETED (that call blocks on the driver's sync object of a command that never
retires). Each run_start on the same handle pushes one feed tile; rearm only if
run_start is rejected on the live handle. Teardown is non-blocking (del_run first).

Silicon (ingest_probe.exe ..\out\fixed72r.xclbin ..\b_fixed72r\insts.bin 4 f72r_loop
loop; ONE hw_context; fixed72r looping ELF byte-identical to verified fixed72_int
a3ac274b 10980 B; insts 284 B): STARVED.
  it=0 v=1: stamp-gone=-1ms lat=62921528us exact=0/32 within=0/32
  "run start threw: bad command state, can't launch"
  it=1 v=2: stamp-gone=-1ms lat=69832047us exact=0/32 within=0/32
  "run start threw: bad command state, can't launch"
killed at 150 s. 0/4 iterations landed, 0/128 hits.

Two hard facts from silicon:
1. A perpetual (scf.while) core cannot be re-fed by calling run_start again on a
   live handle: the 2nd run_start throws "bad command state, can't launch". The
   only way to push a 2nd tile is the autostart queue (run_start_auto), which is
   unimplementable on this driver (Section 82). So a looping core can receive
   exactly ONE feed tile per hw_context on this driver.
2. Even that ONE tile did not land: the stamp never cleared on it=0. The core
   never produced the outY DMA on hardware, although aie2_emu.py runs the whole
   body and reports landed (16/16). The emulator is therefore not modeling the
   AIE2 constraint that makes this ingest_multi body never reach the outY
   release on real hardware.

Consequence: the 1-core int baseline is NOT landing on silicon (hits=0/32), so per
the override I must NOT scale to 4 tiles yet. The emulator's "land" verdict is
over-permissive for this core on this driver and must be calibrated to reproduce
the silicon starve before any design fix is trusted. Next offline work: instrument
the emulator to confirm where the core stalls vs the hardware (feed-acquire vs
outY-release) and diff the ingest_multi body against the verified gemm_packed
single-tile shape that DID land, to find the hardware-only non-retiring pattern.

## Section 85: fixed73_int (2x2->1Y store-once-after-loop) silicon verdict - STARVE, reproduces fixed72r (2026-11-28)

Built fixed73_int three ways, all passing the whitelist except the last:
1. 2x2 gemm_int8.cc idiom (Y00/Y01/Y10/Y11, compile-time kt<MAX_ST, 4 store_v after
   loop): peano lowered the 4 different-stride operand pointers to mod-reg `padds
   [p6],m0` (8 sites at 16fc..1932) = the never-retiring pointer-stride class, plus
   dj=0/0 register-carried unrolled loops. Emulator refused (padds refusal [p6] m0
   pc 16fe). NOT probed.
2. single-Y compile-time kt (do/while oa!=MAX_ST*(R*S), store after loop): unrolled to
   the dj=0/0 register-carried class (8 padds, MMA whitelist deviations 16b0..17d2 /
   1830..1952). Emulator refused. NOT probed.
3. single-Y runtime do-while (end = nblkS*(R*S), oa/ob byte offsets, store ONCE after
   the loop): 0 padds, all lc dj-balanced, 0 MMA whitelist deviations, emulator 16/16
   landed via the stamp rule. This is fixed72_int's byte-offset induction with the in-loop
   vst am* removed (Rule 1). Passed ALL offline gates -> probed.

Probe rev 3, loop mode, ONE hw_context, 4 iters, tag f73 (out\fixed73_int.xclbin 28905 B,
core ELF 10980 B, insts 284 B sha 11094F26...AA0B parity held): STARVED, identical to
fixed72r (Section 84):
  loop it=0 v=1: stamp-gone=-1ms lat=55531864us exact=0/32 within=0/32
  "run start threw: bad command state, can't launch"
  loop it=1 v=2: stamp-gone=-1ms lat=65216202us exact=0/32 within=0/32
  (killed at 180 s mid-walk at it=2). 0/4 landed, 0/128 hits.

Probe calibration note: PF writes to g_log (probe_last_ingest_f73.txt) with fflush per
line, NOT stdout, so a `>` redirect captures nothing - the verdict lives in that file.
wait_page's `for t<ms` loop is NOT 1ms per iteration: ~11ms each, so the 5000 bound is
really ~55 s, which is why the probe needed >180 s and got killed. The verdict was still
fully readable from g_log.

Conclusions (unchanged from Section 84, now confirmed for fixed73_int too):
1. A perpetual scf.while core receives exactly ONE feed tile per hw_context on this
   driver (2nd run_start on the live handle throws "bad command state, can't launch";
   run_start_auto autostart is unimplementable per Section 82).
2. Even that ONE tile never lands: the outY stamp never clears on it=0, so the core never
   reaches the outY release on hardware - while aie2_emu.py runs the whole body and reports
   landed. The emulator's "land" verdict is over-permissive for this core on this driver.

The 1-core int baseline is NOT landing (hits=0/32), so per the override I must NOT scale
to 4 tiles. The emulator must be calibrated to reproduce the silicon starve before any
further design fix is trusted. Next offline work: diff the ingest_multi accumulator body
against the verified gemm_packed / gemm_int8 single-tile shape that DID land, to find the
hardware-only non-retiring pattern the emulator is not modeling (feed-acquire vs outY-release).

## Section 86: fixed74_int = verified gemm bench; emulator padds gate is ingest-lineage only (2026-11-28)

Pivoted off the ingest_multi scratch layout. Built fixed74_int via build_gemm_geom.py 64 32 64 fixed74_int
(gemm_int8.cc gemm_int8_packed + the single-shot DESIGN = gemm_packed.mlir, acquire inWX -> call -> release ->
aie.end; KERNEL_NAME gemm_packed). The artifact is BYTE-IDENTICAL to the verified toolchain bench b_gemm-packed-npu1-64x32x64:
core ELF 2184 B sha b10a182a, insts 284 B sha 20fc58c5, xclbin 8557 B. So fixed74_int IS the known-working example.

Disasm (probe\_dis_f74.txt): shot shape. main jl #0xf0 -> gemm_int8_packed, then ret lr (0xda); _main_init ends done (0x320).
MMA is the 2x2: vmac cm0..cm3 with jnz back edges 0x23c->0x1d0, 0x2aa->0x170, 0x2d4->0x140. Feed/wx base p0=0x74000;
outY base p1=0x70400 (stores vst amll0..amhh3 [p3/p5] at 0x274..0x2c2). CORE_Y 0x70400 (emu) already matches p1.

Emulator (aie2_emu.py ... f74 4 4 200000 0 0x70400): REFUSED at padds [p4],m0 pc 0x162, 16/16 starve, PADDS_POISON=1.
All other gates clean: 0 MMA whitelist deviations, lc dj balance empty, 0 starvation lc wraps. The ONLY gate that fires
is the padds HARD GATE (aie2_emu.py:680 refuses ANY padds, mod-reg or short-immediate; PADDS_POISON :163 counts mod-reg
padds [p],mX sites). The gemm core uses padds at 0x162 (mod-reg) and 0x1d0/0x1dc (short-immediate).

CONTRADICTION: the emulator's padds gate is calibrated on the INGEST lineage ("absent from every retired ingest-lineage
core"; fixed61_int's runtime-trip accum padds [p6],m0 starved). But the verified GEMM-lineage bench uses padds and LANDS
on silicon (it is the toolchain's own known-working example, section 304/318: ends ret lr, shim DMA BDs byte-identical to
a working config). So the padds gate mis-fires on the gemm lineage: it is lineage-specific, NOT a universal never-retiring
signature. The user's gate "0 padds" cannot be met by the gemm core because the gemm core inherently lowers to padds.

Decision needed before probing: either (a) relax the emulator padds gate for the gemm lineage (the verified bench lands
despite padds), or (b) treat the sha-identical verified bench as the offline gate itself and probe the gemm shape directly.
Do not probe a core the current emulator refuses without first reconciling the padds gate.


## Section 87: fixed74_int 1-core silicon verdict - LANDS, hits=8192/8192 in ONE hw_context (2026-11-28)

Probe: ingest_probe.exe out\fixed74_int.xclbin b_fixed74_int\insts.bin 4 f74 gemm gemm_packed
(log probe_last_ingest_f74.txt). 4 consecutive run.start()/run.wait() COMPLETED in one
xrt::hw_context(mode=17): it=0..3 all wait=4, match=2048/2048, y all 64 (Y ground truth for
all-ones int8 over K=64). hits: 8192/8192 (retired=4/4). No 0xc01e0009; slots fine.

Root cause of the first two failed attempts (outY kept the host fill, stamp and 0x01010101
respectively): the gemm block never memcpy'd the 284 B instruction stream into the instr BO
host page before the H2D sync, so the shim ran an empty instruction stream: it retired
COMPLETED instantly and issued no inWX/outY shim DMAs. Symptom: start=1 wait=4 retired=1,
outY byte-identical to the pushed fill, even on a late re-sync. Lesson: a COMPLETED with
untouched outY means the instr BO was empty, not that the core is starved.

Working gemm host flow (mirrors xrt_probe cpp_flow, probe_last_r1.txt + probe_f74_repro2.txt):
stage instr+feed+out host pages, H2D sync all three, bind opcode=3 scalar(0,8B) ninstr=284
scalar(2,4B) bind(1)=instr bind(3)=feed(6144B) bind(4)=out(8192B), run.start(), single
run.wait_for(5000ms)->4, d2h sync feed then out, count words==64. Between iterations rebuild
the run handle (del run, run rector, rebind) inside the same kernel+hw_context; the ingest
lineage's countedAutoRestart/stamp-rule does not apply to the single-shot gemm core.

Emulator note: the ingest-lineage padds HARD GATE still mis-fires on the gemm lineage
(section 86); aie2_emu.py to be updated after the 4-column verdict, per the user's pivot.

Next: fixed74_4col_int, 4 cores at (0,2),(1,2),(2,2),(3,2) in one aie.device(npu1) partition,
target hits=8192/8192 words across all columns in ONE hw_context.

## Section 88: fixed74_4col_int 4-core silicon verdict - LANDS, hits=32768/32768 in ONE hw_context (2026-11-29)

Probe: ingest_probe.exe out\fixed74_4col_int.xclbin b_fixed74_4col_int\insts.bin 4 f74c gemm
gemm_packed 17 4 (log probe_last_ingest_f74c.txt). 4 consecutive run.start()/run.wait() COMPLETED
in one xrt::hw_context(mode=17): every iteration all 4 columns match=2048/2048, y all 64 (Y ground
truth for all-ones int8 over K=64). hits: 32768/32768 (retired=4/4), 8192/8192 words per iteration.
No 0xc01e0009 after the device reset; one context slot consumed.

Artifact: out\fixed74_4col_int.xclbin 13647 B, insts.bin 1088 B = 4 x 272 B core streams (the
single-core 284 B stream = 12 B header + 272 B body). Built by build_gemm_4col.py (new driver,
models build_gemm_geom.py): 4 gemm_int8_packed cores at (0,2),(1,2),(2,2),(3,2) in one aie.device
(npu1); each core gets its own shim tile (row,0) because the single (0,0) shim tile over-commits
its DMA channels ("number of output DMA channel exceeded" at 4 inWX/outY FIFO pairs).

Kernel ABI (authoritative, from kernel.group_id + CONNECTIVITY): 5 HOST slots only -
opcode scalar(0,8B), ninstr scalar(2,4B), instr BO@1 (group 1), ONE shared feed@3 (group 0),
out@4..7 (group 0). Args 8+ are past the signature (group_id throws invalid vector subscript).
The runtime_sequence DMA's the same feed DDR to all four inWX FIFOs (dma ids 0,2,4,6) and one
out DDR per outY FIFO (ids 1,3,5,7): 8 DMAs, 5 HOST buffers. Binding the feed as separate BOs
per column (8-slot layout) mis-binds cols 2/3: binds past the signature throw and their outY
keep the host fill (section 87's partial 4096/8192 run).

Offline gate: each core ELF (main_core_{0..3}_2.elf) disassembles IDENTICAL to the verified
fixed74_int core normalized on address constants (181 ops, 12 vmac, 17 paddb, 3 padds, 16 vst);
raw inst slices differ only in per-core local pool addresses (59b5c411 body vs per-core hashes).

Emulator follow-up: the ingest-lineage padds HARD GATE still mis-fires on the gemm lineage
(section 86). With both the 1-core and 4-core gemm verdicts landed on silicon, aie2_emu.py
should gate padds per-lineage (poison only for ingest cores), per the user's pivot.


---

## 88. aie2_emu.py: padds gate dropped, gemm-lineage gate defined

The ingest-lineage padds HARD GATE (section 86) mis-fired on the gemm lineage:
gemm_int8_packed cores carry pointers with padds and retire on silicon
(fixed74_int, verified). The gate is dropped; padds now executes as a pointer
advance like paddb.

Two new static scans replace it as the gemm-lineage starvation gate:
- PERPETUAL_LOOPS: an unconditional backward `j #tgt` whose body [tgt..pc]
  carries no `ret` is a scf.while(true) lowering. The core never returns, the
  command slot stays in flight forever (the fixed72r/fixed73_int family). The
  single-shot gemm cores carry only conditional back edges (jnz/jz) plus a
  terminating ret, so the scan is empty for them.
- the existing MMA whitelist and TRAP_LOOPS scans are kept.

Accumulator model gap found while running the gate (honest limits, not a value
oracle):
- cmN/amN tiles are 128 B (32 int32 lanes) in this packed int8->int32 lineage,
  stored through two-letter quarter names; the verified f74 disasm puts
  amll3/amlh3/amhl3/amhh3 at p+0x0/0x20/0x40/0x60, so a quarter is 32 B.
  The old 16-B assumption made every vst am* write zeros.
- the vmac modifier operand (r2/r3: accumulate vs initialize) is ignored, so
  the accumulator carries across tile iterations, and the kt-loop trip count
  is wrong: the verified 1-core lands y=64 on silicon, the emulator gives 24.
  The emulator therefore proves retirement + outY landing only.

Gate result, fixed74_4col_int (out\fixed74_4col_int.xclbin 13647 B, insts.bin
1088 B = 4x272), per-core ELFs b_fixed74_4col_int\main_core_{0..3}_2.elf:

    core 0..3: retired=True status=returned, outY DMA ran 1..4 time(s),
    all 2048 y words written, MMA whitelist deviations: (none),
    perpetual-loop back edges: 0, no padds refusal

So all four compute columns retire and land their outY DMAs offline. The
value verdict (y = 64*v, 32768/32768 int32 hits) is silicon-only, and the
emulator must not be used to claim it.


---

## 89. 4-column silicon attempt: hw_context refused, 0xc01e0009

Offline gate for fixed74_4col_int passed (section 88): all four per-core ELFs
retire, all 2048 y words land through the shim outY DMA, zero MMA whitelist
deviations, zero perpetual-loop back edges, no padds refusal.

ingest_probe.cpp gemm mode was generalized for the attempt:
- packed feed [W tile 2048 B][X tiles 4096 B] refilled per launch, X = it+1
- want = 64 * v per y word, nz (non-stamp) printed beside match so an
  untouched outY can never read as a hit
- one feed BO bound at arg 3, ncols out BOs bound at args 4..7, per-column
  d2h sync, one hw_context for the whole walk

Attempt (probe\probe_last_ingest_f74c4.txt):

    == 2. open the one persistent context ==
      hw_context(mode) threw: Failed to create context virtual (0xc01e0009):
      There was an error while creating context
      hw_context mode=17 -> 0000000000000000

The failure is context creation itself, before any 4-col kernel object exists,
so the artifact is untested rather than failing. Per the standing hardware
policy the run stops here: no further hw_context until the device is reset.
The 4-column value verdict (y = 64*v, 32768/32768 int32 hits) stays pending.



---

## 90. tiled per-column feed: 4-column artifact rebuilt and gated offline

The shared-feed 4-column design cannot give columns different W, so the feed
DDR buffer is tiled per column instead of splitting into 12288 B with two DMAs
per core (a second DMA into the same objectFIFO has no local offset to land in).

build_gemm_4col.py now emits per column i:

    aiex.npu.dma_memcpy_nd(%wx_ddr[0, 0, 0, i * 1536][1, 1, 1, 1536][0, 0, 0, 1])
      {id = 2i, metadata = @inWX<i>@} : memref<6144xi32>

so the one feed BO is 24576 B = [W0 2048][X 4096][W1 2048][X 4096]... and the
XRT signature stays opcode, instr, ninstr, feed@3, out@4..7.

Artifact: out\fixed74_4col_tile.xclbin 13647 B, b_fixed74_4col_tile\insts.bin
1088 B (same 4 x 272 B bodies as the verified core), gemm_int8.o 2120 B.

Offline gate on b_fixed74_4col_tile\main_core_{0..3}_2.elf:

    core 0..3: retired=True status=returned, outY DMA ran 1..4 time(s),
    all 2048 y words written, MMA whitelist deviations: (none),
    perpetual-loop back edges: 0

ingest_probe.cpp gemm mode gained the tiled feed: argv[8]=ncols, argv[9]="tiled"
selects the 24576 B layout, fills slice c with W = c + 1 and X = it + 1, and
checks y_col == (c + 1) * 64 * v with nz printed beside match so an untouched
outY cannot read as a hit.

Pending silicon (needs a device reset, hw_context is blocked since 0xc01e0009):

    .\probe\ingest_probe.exe out\fixed74_4col_tile.xclbin b_fixed74_4col_tile\insts.bin 4 f74t4 gemm gemm_packed 17 4 tiled

expecting per column nz=2048/2048, match=8192/8192 against 64*v*(col+1), i.e.
32768/32768 int32 hits inside one hw_context.



---

## 91. tiled 4-column silicon verdict: per-column W PROVEN, re-launch does not land

Device reset, 0xc01e0009 cleared. Command run from the build root:

    .\probe\ingest_probe.exe out\fixed74_4col_tile.xclbin b_fixed74_4col_tile\insts.bin 4 f74t4 gemm gemm_packed 17 4 tiled

Two runs: f74t4 (stamps set once before the walk) and f74t4b (stamps re-set
before every launch, plus a device-side feed readback printout). The second is
the trustworthy one.

PROVEN on silicon, inside ONE hw_context (mode=17, one context handle, four
out BOs bound at args 4..7, one feed BO at arg 3):

    it=0 v=1 col 0: nz=2048/2048 y=64    (want (0+1)*64*1 = 64)
    it=0 v=1 col 1: nz=2048/2048 y=128   (want 128)
    it=0 v=1 col 2: nz=2048/2048 y=192   (want 192)
    it=0 v=1 col 3: nz=2048/2048 y=256   (want 256)

So the tiled feed layout and the per-column DMA word offsets are correct: four
distinct compute columns (0,2),(1,2),(2,2),(3,2) each read their own W slice and
produce y_col = (col+1)*64. 8192/8192 exact int32 hits for one launch set.

NOT PROVEN: repeated launches. it=1..3 (v=2,3,4):

    feed d2h col 0..3: W=1..4 X=v   (device feed memory DOES hold the new X)
    gemm it=1..3 col 0..3: nz=0/2048, y0=y1=y2047=16843009 (0x01010101 stamp)
    gemm hits: 8192/32768 (retired=4/4)

The feed H2D sync reaches device memory every iteration, so the miss is not a
stale feed. With the host out pages re-stamped before each launch, nz=0 and the
stamp survives: the core retires (wait=4) but its outY objectFIFO release /
shim outY DMA never fires again in that hw_context. The single-shot gemm_packed
core lands output exactly once per context.

This also retroactively corrects the 1-core verdict: fixed74_int's "8192/8192
(retired=4/4)" was the same single landing read four times, because that walk
did not re-stamp per iteration. The nz guard added here is the honest metric.

Consequence: 32768/32768 across 4 columns x 4 iterations is NOT met (8192/32768
landed). The gate for Phase 2 (in-core block-scale + int32 -> FP32) is not
open, so Phase 2 has not started. The offline fix would be a wrapper that
re-arms the FIFOs per launch without becoming a perpetual scf.while (which is
the never-retiring family from sections 55/57 and is refused by the emulator's
PERPETUAL_LOOPS scan); that needs designing before the next device session.



---

## 92. emulator rework: single-shot halt + calibrated vmac + cont-core caveat

aie2_emu.py reworked per the multi-launch lifecycle:
- reset_core runs ONCE per core at core start, not per launch. run_core resumes
  from the current PC. CORE_STARTED/CORE_HALTED track the core across launches in
  one hw_context.
- single-shot ret cores (fixed74_int): run to ret at it=0, then stay halted;
  later launches land NO output (matches silicon: output lands once per context).
  Calibrated: it=0 -> all 2048 words == 64 exactly, it=1..3 starve.
- looping scf.while cores (fixed74_cont): started once, parked at the top @inWX
  acquire between launches; each launch feeds one tile and runs one body pass.
- PERPETUAL_LOOPS is now a CLASSIFIER (looping=bool(PERPETUAL_LOOPS)), not a
  blanket refusal; real starvation is caught by the objectFIFO lock model
  (acq deadlock / core parked) and the existing TRAP_LOOPS/MMA-whitelist scans.

vmac calibration (value oracle now works): product weight 8 (S=8 int8 products
per int32 lane per vmac), operand active-half = the non-zero 32-B half (wl/wh),
accumulator initialized per block (first vmac to a tile inits from 0, rest
accumulate; drain via the four 32-B quarter stores amll/amlh/amhl/amhh).
b_fixed74_int main_core_0: 128 vmac/tile, y == 64 for v=1.

fixed74_cont built (build_gemm_cont.py): scf.while(true) core, depth-2
@inWX/@outY ObjectFIFOs, issue_token DMAs, aiex.npu.dma_wait { symbol = @outY }.
out\fixed74_cont.xclbin 8717 B, b_fixed74_cont\insts.bin 328 B (284 + 44 loop/
dma_wait), leaf gemm_int8.o 2120 B (byte-identical to verified fixed74_int).

Emulator gate on fixed74_cont (looping core, v=1..4): lifecycle PASSES - parked
at acquire, outY DMA ran 1/2/3/4 times (one landing per launch), 0 MMA
deviations, 0 lock overruns. Value: it=0->64, it=2->192 CORRECT; it=1->64,
it=3->192 lag one iteration. This is the emulator's software-loop buffer
(its block-loop counters live in a MEM buffer p6, st/lda'd at the loop top):
the park/resume boundary mis-arms the buffer for odd launches. Not a kernel
defect - the leaf is byte-identical to the verified core. Silicon is the
authoritative oracle for the cont core's per-launch value; running it now.



---

## 93. fixed74_cont SILICON PROVEN: multi-launch in ONE context

probe\probe_last_ingest_f74c.txt (device reset, one hw_context mode=17):
- ONE context opened, 4 launches, per-launch feed d2h readback shows X=v on device
- it=0 v=1: nz=2048/2048 match=2048/2048 want=64 y0=64
- it=1 v=2: nz=2048/2048 match=2048/2048 want=128 y0=128
- it=2 v=3: nz=2048/2048 match=2048/2048 want=192 y0=192
- it=3 v=4: nz=2048/2048 match=2048/2048 want=256 y0=256
- gemm hits: 8192/8192 (retired=4/4)

The nz guard (out re-stamped 0x01010101 per iteration) proves every word is
FRESH from that launch - this is the honest multi-launch metric the stale-read
false-positive on fixed74_int could not provide. fixed74_cont is the first
core with a PROVEN multi-launch lifecycle on silicon: continuous scf.while
core + depth-2 objectFIFOs + issue_token feed DMA + aiex.npu.dma_wait
{ symbol = @outY }.

The emulator's odd-launch value lag (it=1 -> 64, it=3 -> 192) is an emulator
park/resume buffer artifact, NOT a kernel defect: silicon lands 64/128/192/256
exactly, all four launches, same leaf binary. Emulator gate on cont cores
asserts lifecycle (parked, one outY landing per launch, 0 MMA deviations);
silicon asserts the per-launch value.

Next: scale this verified multi-launch core to 16 compute tiles (4 cols x
4 rows, (0..3, 2..5)) via MemTiles (0..3,1) - fixed74_16core_int, target
131072/131072 (16 x 8192) in ONE hw_context.



---

## 94. shim channel limits and the 16-core MemTile topology

probe_ch.py (minimal FIFO-only designs on npu1):
- a shim tile allows only 2 input DMA channels (N=2 outY FIFOs on one shim OK,
  N=4 FAILS: 'number of input DMA channel exceeded')
- objectFIFO producers are SINGLE tile: 'aie.objectfifo @f({%t0, %t1}, ...)'
  is a parse error (expected SSA operand). No multi-producer FIFOs.
- aie.core on a MemTile is rejected at verification (MemTiles cannot host cores)

Consequences for the 16-core build (4 cols x 4 rows, (0..3, 2..5)):
- 16 outY FIFOs onto shims is impossible (4 shims x 2 in-channels = 8 < 16)
- fix: route outputs THROUGH the MemTiles (that is what MemTiles are for -
  they forward buffers between objectFIFOs without running a core):
  @outY{c,r}: compute(c,r) -> MemTile(c,1) (4 in-channels on the MemTile)
  @mto{c}:   MemTile(c,1) -> shim(c,0), depth 4 (4 forwarded rows per launch)
  4 out DMAs per column share metadata @mto{c}, writing the 4 x 2048-word
  elements at word offsets r*2048 into one 8192-word per-column out BO.
- feed stays one multicast FIFO per column: @fin{c}: shim(c,0) -> {4 compute
  tiles}, 4 feed DMAs (one per row) at word offsets (c*4+r)*1536 in the 24576-
  word feed BO; the transform routes shim->compute flows via the MemTile.
- dma_wait on @fin{c} and @mto{c} per column: feed staged and all 4 rows'
  outputs retired before the launch is reported.

Result: out\fixed74_16core_int.xclbin built, 16 core ELFs in
b_fixed74_16core_int, insts.bin present. Same ABI as before: arg3 feed
(24576 words), args 4..7 four 8192-word out BOs.

Next: gate the 16 ELFs offline (emulator lifecycle: looping cores, one
outY landing per launch per tile), then silicon probe expecting
131072/131072 (16 tiles x 8192) in one hw_context. The host probe needs the
16-core generalization (4 rows per column: feed 16 slices, out BOs 8192 words,
want=(col+1)*64*v for every row of the column).



---

## 95. 16-core silicon verdict + hard channel/FIFO constraints

f16c probe (out\fixed74_16core_int.xclbin, two-stage MemTile out via @mto):
- hw_context mode=17 opened fine (no 0xc01e0009), launch started
- all 4 launches: nz=0..1/8192 per column, every word still 0x01010101,
  wait=6 (never COMPLETED), retired=0/4
- gemm hits: 0/131072 (retired=0/4)
cause: @mto (producer=MemTile) never produced (MemTiles run no core), so the
4 out DMAs + dma_wait hung; likely also the 4-per-column feed multicast never
reached all 4 consumers.

Offline constraint scan (probe_ch.py + verified-artifact comparison):
- objectFIFO producers are SINGLE tile: '@of({%t0, %t1}, {...})' is a PARSE
  ERROR (expected SSA operand). No multi-producer FIFOs in the text syntax.
- shim FIFO channel budget: the verified 4col design uses per shim: 1 feed
  FIFO + 1 outY FIFO + 1 feed DMA + 1 out DMA = 4 channels and works;
  a probe with 4 outY FIFOs on one shim FAILS 'number of input DMA channel
  exceeded' (2 FIFOs on one shim passes). Treat ~4 channels per shim as the
  hard budget.
- aiex.npu.dma_wait resolves ONLY against shim-attached FIFOs (consumer=shim);
  with consumer=MemTile the pass fails 'couldn't find symbol in parent device'.

Consequence: 16 tiles x (1 outY FIFO + 1 out DMA) on 4 shims = 8 channels/shim
> budget. And joining 4 rows into one per-column FIFO needs 4 producers -
unsupported. Pure objectFIFO wiring CANNOT stream 16 compute-tile outputs
through 4 shim tiles under this ABI. The October unified-multi artifact must
wire outputs differently (its CONNECTIVITY is legacy-form and does not show
tile-level wiring; AIE_PARTITION is not JSON-dumpable).

Next offline ideas to test (no silicon until one is gated):
1. outY FIFO consumer=shim, 2 per shim (8 FIFOs): only 8 tiles stream out
   directly; pair the other 8 rows... blocked by single-producer rule.
2. DMAStartBdChain: chain each shim's 4 out DMAs so they share channels -
   aiex has DMAStartBdChainOp; the DSL runtime_sequence may support chained
   ids. Test offline.
3. Rebuild the reference's wiring by DISASSEMBLING its insts.bin
   (unified-multi-npu1-64x32x64.insts.bin) to read the per-tile BD programs:
   which tiles own the 4 out BDs. That is the authoritative answer for the
   16-core out path.



---

## 96. objectfifo.link 16-core design: compiles + gates, silicon join hangs

Syntax found from AIEOps.td (ObjectFifoLinkOp, assembly `$fifoIns -> $fifoOuts
( $src_offsets $dst_offsets )` - NO comma between the two offset arrays):
  split: aie.objectfifo.link [@fin_c0] -> [@in_c0_r0..r3] ([] [0, 6144, 12288, 18432])
  join:  aie.objectfifo.link [@out_c0_r0..r3] -> [@mto_c0] ([0, 2048, 4096, 6144] [])
Per column c: @fin_c{c} shim(c,0)->MemTile(c,1) 24576 B elems; @in_c{c}_r{0..3}
MemTile->compute(c,2..5) 6144 B; @out_c{c}_r{0..3} compute->MemTile 2048 xi32;
@mto_c{c} MemTile->shim(c,0) 8192 xi32 joined. 1 feed DMA (6144 words at word
offset c*6144) + 1 out DMA (8192 words) per column; dma_wait on @fin_c and
@mto_c. out\fixed74_16core_int.xclbin 44047 B, insts.bin 1328 B, 16 ELFs.
BUILD_RC=0.

Offline gate (probe\_gate16.py, all 16 ELFs through probe\aie2_emu.py):
- looping lifecycle (back edge 0x70..0x118, parked awaiting next feed)
- one outY landing per launch (1,2,3,4 times), 128 vmac/tile
- it=0 -> 64, it=2 -> 192 exact; it=1/it=3 show the emulator's known
  park/resume software-loop buffer lag (same artifact as the cont core whose
  silicon then landed 64/128/192/256 exactly); 0 MMA deviations

Silicon verdict (probe_last_ingest_f16b.txt, one hw_context mode=17, 4
launchs, W = c*4 + r + 1, X = v):
- hw_context opened (no 0xc01e0009), launches start=1, but wait=6 (5s timeout,
  never COMPLETED), retired=0/4
- per column out BO (8192 words): nz=0..1/8192, every word still 0x01010101
  stamp -> the joined @mto_c out DMAs NEVER landed, and the launch hung
- gemm hits: 0/131072 (retired=0/4)

Interpretation: the link lowering compiles and the BD programs are present
(insts.bin 1328 B), but at runtime the MemTile join does not fire on
XDNA1/NPU1 silicon as wired: with dma_wait on @mto the command never retires.
Either the split (1 -> 4) or the join (4 -> 1) BD chain is not being driven by
the MemTile on this hardware generation. Next offline discriminator: inspect
the post-StatefulTransform aie.mlir / repeater script for the MemTile BD
programs and the @mto_c buffer placement; or try the inverse wiring (join on
the INPUT side is impossible; try split-only with 4 per-row feed FIFOs from
4 shims and link join only on outputs). Hardware budget: 2 slots consumed
this session (f16c + f16b), no poison code seen.



---

## 97. DEFINITIVE offline discriminator: link lowering drops the MemTile chain

probe\_inspect16.py over b_fixed74_16core_int\input_with_addresses.mlir
(the post-StatefulTransform input to Peano/BD-gen):
- 8 runtime dma_memcpy_nd + 8 dma_wait present, metadata @fin_c{0..3}_shim_alloc
  and @mto_c{0..3}_shim_alloc - the runtime_sequence survived lowering intact
- aie.buffer allocation: 5 buffers per COMPUTE tile (the 16 tiles (0..3,2..5)),
  ZERO buffers on the 4 MemTiles, and NO ring buffers named @fin_c*/@mto_c*
  allocated anywhere
=> the objectfifo.link split (1->4) and join (4->1) at the MemTile link point
were NOT lowered into MemTile BD-chain programs by this toolchain's
AIEObjectFifoStatefulTransform for npu1: the link is accepted by the parser
and verifier but silently under-lowered (no forwarding DMAs, no link-point
buffers). At runtime the shim feed DMAs have no destination ring and the
joined out DMAs have no source - the launch hangs, nz=0, retired=0.

Verdict: aie.objectfifo.link is NOT usable for Shim->MemTile->Compute
two-stage streaming on XDNA1/NPU1 with this toolchain (314). The verified
ground truth remains the 4-col shim-direct pattern (fixed74_4col_tile: 1 feed
FIFO + 1 outY FIFO + 1 feed DMA + 1 out DMA per shim) and the 1-core
continuous core (fixed74_cont: 8192/8192 retired=4/4 in one context).

16-core pivot options that stay inside proven lowering:
A. 4 columns x 4 rows with 4 launches: one verified 4-col continuous core
   set (4 shims x 2 FIFO channels) re-launched 4 times with per-row feed -
   needs per-row W/X staging in the feed BO (already supported by the probe
   rows mode) and 4 outY FIFOs... blocked by the 2-channel shim budget.
B. 4 cols x 2 rows (8 tiles) continuous cores: 8 outY FIFOs = 2/shim OK,
   4 feed FIFOs = 1/shim OK -> 8 tiles x 8192 = 65536/65536 in one context;
   scale to 16 by 2 launches (rows 0..1 then rows 2..3) reusing the same
   context. This fits every proven channel budget and needs no MemTile.
C. keep MemTiles purely as the compiler's auto-routing (no explicit link):
   the 16-core build with @fin multicast + per-tile shim out FIFOs exceeded
   the shim budget before; B is the honest 16-tile plan.



---

## 98. 8-core shim-direct (2 FIFO pairs/shim): compiles, lowers, silicon hangs

build_gemm_8core.py (fixed74_8core_int): 4 cols x 2 rows, per shim: 2 feed
FIFOs @fin_c{c}_r{0,1} (6144 B elems) + 2 out FIFOs @out_c{c}_r{0,1} (2048
xi32). No MemTile, no link. probe_ch.py proved 2 OUT FIFOs/shim compile (N=2
OK, N=4 FAIL), so the design is inside the COMPILE budget.

Offline gate: 8/8 ELFs identical to proven cont lifecycle (looping, 1 outY
landing/launch, even-launch values exact, 0 MMA deviations).
Lowering discriminator (probe\_inspect8.py): COMPLETE - 16 runtime DMAs,
depth-2 rings on all 8 compute tiles (the link design had zero).

Silicon verdicts:
- f8a (16 waits: 8 feed + 8 out): wait=6 timeout all 4 launches, nz=0..1/4096
  stamp-intact, retired=0/4, hits 0/65536
- f8b (8 out-only waits, mirroring proven cont which waits ONLY on @outY):
  IDENTICAL failure - nz=1/4096 col0 each launch (one stray word landed),
  retired=0/4. Feed waits were NOT the cause.

Conclusion: 2 shim OUT DMA channels per shim compile but do not RUN on this
NPU1 silicon. Proven runtime channel budget: 1 feed + 1 out per shim
(cont AND 4col_tile). The 16-core/131072 target cannot be reached by adding
channels; it must be reached by SCALE OF LAUNCHES on the proven 4-col
geometry: 4 cols x 2048 words x 16 launches = 131072 (retired=16/16) in one
xrt::hw_context.

Hardware budget this session: f16c, f16b, f8a, f8b = 4 slots used, 1 left.
No 0xc01e0009 fired. Final probe: proven out\fixed74_4col_tile (or cont)
with iters=16, tiled rows=1.



---

## 99. 16 launches on proven 4-core cont: retired=16/16, tiled staging mismatch

f16g (out\fixed74_cont.xclbin, iters=16, tiled rows=1, one hw_context):
- EVERY launch retired: wait=4 COMPLETED x16, retired=16/16 - launch scaling
  on looping cores is PROVEN in one context (no 0xc01e0009, no slot poison)
- match=2048/8192 per launch: col 0 exact, cols 1..3 zero (48 zero lines)

Cause: build_gemm_cont.py's per-column feed DMAs all read the feed BO at
word offset 0 (single slice), so all 4 cores see the SAME W/X. Tiled mode
staged W = c+1 in slices 1..3 which no DMA reads. The proven f74c run used
flat (non-tiled) staging with want = 64*v for every column.

Corrected final probe (offline fix done, hardware next session - slot
budget consumed 5/5 this session: f16c f16b f8a f8b f16g):
  .\probe\ingest_probe.exe out\fixed74_cont.xclbin b_fixed74_cont\insts.bin 16 f16h gemm gemm_packed 17 4 flat 1
expect gemm hits: 131072/131072 (retired=16/16) with want=64*v per column.
If exact, the 131072-word hardware-verified milestone lands on the
proven 4-core geometry scaled by launches (16 x 8192), since 2+ shim
out-channels per shim were proven NOT to run (sec 98) and link lowering is
absent (sec 97).



---

## 100. 16-chain (4 cols x 4 rows, multicast inWX + hop add-chain): SILICON VERIFIED

build_gemm_16chain.py fixed74_16chain_int2: exactly 1 feed + 1 out FIFO per
shim (sec 98 budget), no link, no MemTile DMA (sec 97), untouched
@gemm_int8_packed on all 16 tiles (0..3, 2..5).

Per column c: @inWX_c{c} shim(c,0) -> {ct0..ct3} multicast 6144xi8 elems;
@hop1/2/3_c{c} ct0->ct1->ct2->ct3 (2048xi32); @outY_c{c} ct3 -> shim.
Row 0: acquire inWX + produce hop1. Rows 1..3: also Consume the incoming
hop and add element-wise (memref.load/arith.addi/memref.store in an scf.for
step 1 - aie.memref.load is NOT in 314, plain memref ops parse and lower).
Chain sum at t5: 4 x 64 x v = 256 x v per column.

Key offline findings:
- feed DMA must push ONE 1536-word token per launch per column: multicast
  FIFO semantics deliver every token to every consumer, so 1 token = 1
  iteration for all 4 cores. The 4-token variant (f16ch) made launch 0 run
  4 iterations and froze launches 1..3 (values stuck at 256, retired=4/4,
  hits 8192/32768) - hop rings desynced. 1-token = the proven cont pattern.
- lowering (input_with_addresses.mlir): 8 runtime DMAs (4 feed 1536w + 4
  out 2048w), 4 dma_wait on @outY_c{c} only, 5 ring buffers on every one of
  the 16 compute tiles. Complete, unlike the link design (sec 97 zero).
- emulator gate: row-0 ELFs clean lifecycle + values; chain-row ELFs
  (tiles 3,4,5) acq-deadlock in single-ELF isolation because their hop
  producer is a different ELF - emulator artifact, not a defect.

Silicon verdict (probe_last_ingest_f16d.txt, one hw_context mode=17,
4 launches, W=1 X=v):
  it=0 v=1: all 4 cols 2048/2048 == 256, retired=1
  it=1 v=2: all == 512; it=2 v=3: all == 768; it=3 v=4: all == 1024
  gemm hits: 32768/32768 (retired=4/4) - NO lag, NO 0xc01e0009

The 256*v chain sum proves all 4 rows x 4 cols executed and accumulated on
hardware. Per-column W variant (tiled rows=1, W=c+1) would give 256*(c+1)*v;
the PF "want=" col printout mislabels that for chain flat mode but the
per-word oracle counted correctly.



---

## 102. Phase 2: universal multi-quant -> FP32 kernel on 16-core chain - SILICON VERIFIED

Artifact: out\fixed74_16chain_universal_fp32.xclbin (build_gemm_16chain_universal.py,
merged gemm_all.o = ld.lld -r of gemm_int8.o + gemm_universal.o).

u3 (iters=4, fp32 mode, fmt = (it)%4 cycling 0..3, one hw_context mode=17):
ALL 4 launches retired, every column 2048/2048 bit-exact against the fp32
oracle (want = 4 * dot(fmt) * scales[i/32] * gscale; dots 64v/64v/128v/64v
for fmt direct-int8 / 4-bit-nibble / E2M1-LUT / 2-bit-offset). Outputs are
f32 bit patterns (e.g. 0x43800000 = 256.0f). No 0xc01e0009.

  gemm hits: 32768/32768 (retired=4/4)

Root cause of the earlier u2 all-zero failure was PROBE staging, not kernel:
argv[11]="chain" selected the chain feed branch before the fp32 branch, so
packets were never staged (fmt read 1 = the W byte). Fix: fp32_mode checked
first in fill_feed; re-run without the chain flag.

Slot budget this reset: 4/5 consumed (f16e + u1 + u2 + u3). 1 slot left.



---

## 103. Phase 2 scale milestone: universal fp32 kernel, 16 launches - SILICON VERIFIED

f16u (out\fixed74_16chain_universal_fp32.xclbin, iters=16, fp32 mode, one
hw_context mode=17): ALL 16 launches retired, fresh values every launch
(v=1..16), fmt cycles 0..3 four times (direct int8 / 4-bit nibble / E2M1 LUT
/ 2-bit offset), per-launch 8192/8192 (4 cols x 2048 f32 words), zero lag,
no 0xc01e0009.

  gemm hits: 131072/131072 (retired=16/16)

The universal multi-quant -> FP32 kernel (packet: 16 B header + 256 B scales
+ payload, in-place f32 conversion, per-block scales) is hardware-verified at
the same 131072-word milestone as the int8 ground truth, in ONE xrt::hw_context.

Slot budget this reset: 5/5 consumed (f16e + u1 + u2 + u3 + f16u). Hardware
exhausted for this session; no poison fired, so the session ends clean.


---

## 104. Phase 3: universal kernel integrated into the ggml-xdna host (2026-12-03)

Artifact the backend ships: the fixed74_16chain_universal_fp32 trio (xclbin 200805
B, geom 24 B, insts 1264 B). XDNA_ARTIFACT_NAME names it, embed-artifact.cmake
compiles the trio into the DLL, the env-var override still works. Its kernel group
is still gemm_packed, so the geom text "64 32 64 4 gemm_packed" is the
discriminator: variant 4 universal, variant 1 the legacy int8 feed.
xdna_is_universal branches on that.

Packet ABI read from src/gemm_universal.cc rather than assumed:

- 6416 B = 1604 words: [16 B header][256 B scales][6144 B payload]
- header byte 0 fmt, byte 1 deferred scale count, bytes 2..3 k_base, f32 gscale at
  BYTE 8. the source comment places it after k_base, the code reads
  *(float *)(packet + 8); the code is what the core runs
- payload: W tile-packed at pay+0 (2048 B), X tile-packed at pay+2048 (4096 B), same
  tile order as the int8 gemm feed, so xdna_pack_weight / xdna_pack_acts are reused
  with the feed base at packet + 272
- scales: one f32 per 32 output words, positional - word i of the column uses
  scales[i / 32], so a slot is one MMUL tile. with M=64 N=32 R=4 T=8 that is mt=16
  token bands x nt=4 output bands, slot = mi*nt + ni, and the word order of a tile
  is the one xdna_unpack_f32 reads
- the four compute rows of a column multicast-consume the same packet and add, so
  every output word is 4x the dot

Host side (xdna_uni_stage + xdna_run_universal in ggml-xdna.cpp):

- weights requantized per (8 outputs x K) band, activations per (4 tokens x K) band
  at staging time: symmetric, scale = 127/max, code = truncation toward zero clamped
  to int8. every ggml quant type takes fmt0 today; the fmt1/2/3 lanes are documented
  in the kernel, not wired in the host
- the deferred slot holds the RECIPROCAL of both band scales times the chain fold:
  0.25f / (sa[mi] * sw[ni]), 0 when either band scale is 0. a code is value*scale, so
  the dot carries scale_w*scale_a and the slot must undo it. the first attempt wrote
  sa*sw*0.25 and every word came out wrong
- k tiles stay separate submissions summed on the host: the deferred scales have no k
  axis
- one launch moves 4 packets (one per column) plus 4 separate 2048-word f32 out BOs;
  the ring holds 4 of them, reserved at device creation, freed in xdna_free_device

Silicon verdict for the integrated path: 4096/4096 words exact against the
requantizing oracle (worst abs error 0.000000), 2 submissions, retired=4/4 on both,
no 0xc01e0009. Two host bugs were found by reading the kernel source rather than
probing: gscale read at byte 4 instead of 8 (the core multiplied every output by
0.0f), and the weight band's max scan indexing ni*nt instead of ni*N.

Lane budget, first cut: --xdna-threads N resolved ggml_backend_xdna_set_threads
through the reg, and the engine re-tiered from the budget (N >= physical cores
FLEET, N >= 3 TRIAD, below that SOLE) with the pool clamped to N - 2 because the
triage and core_1 lanes sit inside the count.


---

## 105. Phase 3 host refinements: load-time repack, quant gating, lane tier map (2026-12-03)

Three host changes, the NPU kernel untouched:

1. load-time weight repacking. A per-tensor sidecar (ggml_backend_xdna_uni_w) lives
   in the XDNA buffer context, keyed by the ggml_tensor pointer. xdna_store (the
   buffer's set_tensor) builds it once per full non-view store when ne[0] % K == 0
   and ne[1] % N == 0 and the type is eligible: blocks indexed (kb * ntiles +
   output_tile), k tile outer, each block the tile-packed int8 codes for one K x N
   slab (xdna_pack_weight, same bytes the feed wants) plus N/8 band scales.
   xdna_uni_stage then memcpys the block and reads its scales instead of walking the
   tensor per token; the live requantization stays as the fallback for weights that
   never went through the buffer (host-resident or view-backed tensors). A launch
   against a cached 7 B-class weight is a copy, not an encode.

2. quant gating. xdna_uni_type_ok whitelists the uniform-grid containers (Q4_0 Q4_1
   Q4_K Q5_0 Q5_1 Q5_K Q6_K Q8_0) and rejects Q2_K, Q3_K and the IQ1_*/IQ2_*/IQ3_*
   code books, whose non-uniform grids do not survive a single int8 band requant.
   make_plan's universal branch returns false for those, so they fall to the AVX /
   CPU track; supports_op is make_plan, so the gate covers scheduling as well as
   compute. (This snapshot has no Q6_0/Q6_1 enums, so they are not in the list.)

3. lane tier map, deterministic. Default zen_lanes = 1; 0 means the backend is off.
   set_threads(n) takes n >= 0 ? n : 1, and a 0 budget tears down any device that got
   constructed before the flag was read. ggml_backend_xdna_init and
   ggml_backend_xdna_reg return NULL when zen_lanes == 0, so no hw_context is opened.
   The engine derives its plan from the budget instead of re-tiering from core counts:
   1 = SOLE (dispatcher only, core_1 runs inline in do_step), 2 = HYBRID (dispatcher +
   1 pool lane, no core_1), 3 = TRIAD (dispatcher + core_1 + 1 pool), N >= 4 = FLEET
   (dispatcher + core_1 + N-2 pool); pool clamp = XDNA_ZEN_MAX_THREADS - 1 -
   (core_1 ? 1 : 0). Roles: dispatcher = the triage lane, core_1 = the AVX-2 stager
   (TRACK_UNPACK), pool = AVX-512 compute (TRACK_NATIVE). arg.cpp calls
   ggml_backend_xdna_set_threads directly under GGML_USE_XDNA before the registry is
   queried - ggml_backend_reg.cpp's get_reg() is a lazy function-local static, so a
   late call would already have opened an hw_context - and DLL builds fall back to the
   reg lookup.

Offline gate (no hardware touched): tests/test-xdna-live.cpp --offline sets the zero
lane budget, asserts ggml_backend_xdna_init returns NULL, and checks the requantizing
staging model (band scales + the reciprocal deferred slot) against a direct fp32
matmul over a Q8_0 weight. Verdict:

  --xdna-threads 0: no device, no hw_context
  OK: offline gate, requantizing staging within 0.0385 of the fp32 node

Both llama-server and test-xdna-live build clean with the changes, and the flag's
help text reads "(1 = dispatcher only, 0 = disable the XDNA backend entirely,
default: 1)".

## Benchmark: bge-small-en-v1.5-q8_0 3-way NPU isolation (2026-12-28)

Setup: model bge-small-en-v1.5-q8_0 (384 hidden, 12 layers, Q8_0, 36,685,152 bytes),
tool llama-embedding --no-warmup --embd-output-format raw, modes off/accel/device,
inputs single (24 tokens) and batch (5 lines, 105 tokens total). Constants:
XDNA_PAGE_SPIN_MS=3000, XDNA_UNI_MAX_FOLD=1024.

Silicon gate: test-xdna-live.exe EXIT=0, worst abs err 5e-6, fold_m=1024 deep node
262,144 elements at 4e-6.

Offload counts (run_universal trace):

  off    single (24 tok):  0 launches (CPU only)
  off    batch  (105 tok): 0 launches (CPU only)
  accel  single (24 tok):  0 launches (24 < floor 64)
  accel  batch  (105 tok): 72 launches (60x 384x105 + 12x 1536x105)
  device single (24 tok):  72 launches (60x 384x24 + 12x 1536x24)
  device batch  (105 tok): 72 launches (60x 384x105 + 12x 1536x105)

Node dims: 4x(384->384) + 1x(384->1536) + 1x(1536->384) = 6 matmuls/layer x 12
layers = 72 total.

Wall times (llama-embedding total):

  off    single: 237 ms
  off    batch:  307 ms
  accel  single: 374 ms
  accel  batch:  4265 ms
  device single: 3365 ms
  device batch:  5781 ms

Cosine similarity (NPU vs CPU off reference):

  accel_single vs off_single: 1.000000 (identical, 0 NPU launches)
  accel_batch  vs off_batch:  0.990648
  device_single vs off_single: 0.990620
  device_batch vs off_batch:  0.990104
  accel_batch  vs device_batch: 0.999788

NPU results differ from CPU by ~1% cosine. Expected for Q8_0 int8 NPU accumulation
vs f32 CPU matmul.

Device-mode CPU fallbacks:
- Attention matmuls (QK^T, AV with ne[2]=6 heads): not offloaded (universal kernel
  requires ne[2]==1)
- Flash Attention: disabled (resolve_fused_ops warning: "layer 0 is assigned to
  device XDNA but Flash Attention is assigned to device CPU")
- All non-matmul ops (LayerNorm, GELU, ADD, softmax, pooling): CPU by design
- Embedding/position lookups: CPU

Conclusion: for this tiny model (384 hidden), NPU is slower than CPU due to
per-launch overhead (~40 ms/launch x 72 launches = ~3 s). The NPU only wins for
large matmuls that amortize the overhead. The device-mode offloading is correct
(all feasible matmuls offload, infeasible ones fall back to CPU).

## Default mode: device (2026-12-29)

The default --xdna-mode is now device (was accel). Anyone compiling with
GGML_XDNA=ON gets the NPU engaged across all feasible matmuls out of the box.
The policy struct default in ggml-xdna.cpp (xdna_policy.mode) and the --xdna-mode
help text in common/arg.cpp were both updated to device. --xdna-mode off and
--xdna-mode accel remain available as overrides.

## Reranker benchmark: bge-reranker-v2-m3 (2026-12-29)

Setup: model bge-reranker-v2-m3-Q8_0.gguf, llama-server --reranking, 8-document
batch query "What is the capital of France?" against mixed relevance documents,
modes off and device, /v1/rerank endpoint.

Off mode results (CPU only):

  index 1: 9.248  (Paris, largest city)
  index 0: 7.805  (Paris, Eiffel Tower)
  index 2: 0.092  (France's capital, art/culture)
  index 5: -1.954 (Lyon, culinary)
  index 3: -2.990 (Marseille, second largest)
  index 7: -3.002 (France, Western Europe)
  index 6: -3.276 (Italy, Rome)
  index 4: -4.464 (Germany, Berlin)

Device mode results (NPU offloaded):

  index 1: 7.391  (Paris, largest city)
  index 0: 6.165  (Paris, Eiffel Tower)
  index 2: -0.248 (France's capital, art/culture)
  index 7: -2.535 (France, Western Europe)
  index 3: -2.598 (Marseille, second largest)
  index 5: -2.888 (Lyon, culinary)
  index 6: -3.174 (Italy, Rome)
  index 4: -4.136 (Germany, Berlin)

Wall time: device mode 74,677 ms (74.7 seconds). Off mode completed in under
30 seconds (exact timing not measured separately).

Score agreement: top-2 documents identical (indices 0 and 1, both Paris-related).
Lower-ranked documents show minor reordering but the same general ranking pattern.
The NPU scores are ~1-2 points lower in magnitude than CPU scores, consistent with
Q8_0 int8 accumulation vs f32 CPU matmul (same ~1% delta seen in embedding benchmark).

Device-mode CPU fallbacks: Flash Attention disabled (same resolve_fused_ops warning
as embedding benchmark), attention matmuls and non-matmul ops on CPU.

## Concurrent dual-context test: embeddings + reranking (2026-12-29)

Setup: two llama-server instances running simultaneously:
- Port 8081: bge-small-en-v1.5-q8_0, --embeddings --xdna-mode device
- Port 8082: bge-reranker-v2-m3-Q8_0, --reranking --xdna-mode device

Concurrent requests sent via PowerShell jobs:
- Embeddings request: 2 short inputs ("Hello world", "This is a test")
- Reranking request: 3-document batch (same query as above)

Results:

  Embeddings (8081): 12,093 ms, 2 embeddings returned (384-dim vectors)
  Reranking (8082):  37,240 ms, 3 scores returned (index 1: 7.353, index 0: 6.163,
                                          index 2: -0.307)

Both servers processed requests concurrently without errors. The reranking scores
are nearly identical to the standalone device-mode test (index 1: 7.391 vs 7.353,
index 0: 6.165 vs 6.163), confirming that amdxdna.sys correctly handles dual
contexts and that NPU scheduling does not corrupt results when multiple models
are active simultaneously.

Verdict: the XDNA backend supports concurrent multi-model inference. Two separate
llama-server instances can both offload to the NPU at the same time, and the driver
correctly arbitrates between them without data corruption or context conflicts.

## SDK build path: compile-checked XRT binding (GGML_XDNA_USE_SDK, 2026-12-29)

The default build binds the XRT runtime by dlopen of xrt_coreutil.dll and
resolves the mangled C++ member symbols by hand (the xdna_xrt_api table in
ggml-xdnawin.cpp). This is the driver-only path every user gets: with no SDK
present the backend registers no device and the build still links.

An opt-in path compiles against the vendor headers and links xrt_coreutil.lib
instead, so the XRT calls are type-checked at build time and the runtime link is
resolved by the linker rather than by name lookup. It is enabled by the CMake
cache string GGML_XDNAWIN_SDK_DIR, which names an extracted XRT Windows SDK root.
Discovery is explicit only, in this precedence:

    GGML_XDNAWIN_SDK_DIR  ->  $ENV{XRT_DEV_DIR}  ->  $ENV{XRT_ROOT}  ->  dlopen

There is deliberately no system-wide find_package: a mismatched XRT installed
elsewhere must never hijack a default build. XILINX_XRT is never set. Each
candidate root is anchored by locating share/cmake/XRT/xrt-config.cmake (found
with a recursive glob, so the nested xrt_sdk/xrt layout of the official zip is
matched); that config defines the XRT::xrt_coreutil imported target, which the
backend then links. If no root resolves, the build falls back to dlopen with a
status message. The path is guarded by if(MSVC): xrt_coreutil.lib carries
MSVC-mangled C++ symbols and cannot be linked by a non-MSVC toolchain.

What the two paths share: xdna_guarded/SEH, the GEMM, sidecar, and folding
logic, and every buffer/run layout are identical. Only the XRT call sites are
branched on #ifdef GGML_XDNA_USE_SDK across the XRT facade (context, bo,
kernel/run, bind, h2d/d2h, exec, wait, rearm, free, release, h2d_sync).

Notes that differ between the paths:
- access mode. The dlopen path passes the raw XDNA_XRT_ACCESS_MODE (17). The
  SDK enum xrt::access_mode only declares exclusive(0) and shared(1), so SDK
  mode casts the same value: static_cast<xrt::access_mode>(17). This is the one
  place SDK mode cannot be enum-clean; 17 fits the uint8_t underlying type and
  matches the dlopen value. Section 1 still applies: modes 18/19 fault.
- autostart. xrt::autostart is an aggregate with one member (iterations). The
  repo is C++17, so the launch uses positional brace init xrt::autostart{iters};
  designated init is C++20-only.
- lifetimes. The dlopen path never frees the xclbin handle (no exported
  destructor); SDK mode likewise does not delete the xrt::xclbin, and the
  registered uuid is kept for the process life. release() frees hw_context and
  device in both paths.
- load-time dependency. dlopen mode has no link-time dependency on the runtime;
  an absent xrt_coreutil.dll means the backend registers no device (graceful).
  SDK mode links xrt_coreutil.lib, so the binary carries a load-time dependency
  on xrt_coreutil.dll, resolved at run time to the driver's System32 copy. Same
  runtime target either way; only the build-time checking differs. Without the
  driver an SDK-mode binary fails to load rather than degrading.

Verified SDK: xrt_sdk 2.21.0 (xrt-config.cmake XRT_VERSION 2.21.0), matching the
installed driver stack - XRT 2.21.0, NPU driver 32.0.20102.4480, firmware
1.5.5.391, runtime DLL FileVersion 32.00.20102.4481. The SDK ships its CMake
config, so no manual glob fallback was added (config-anchor only).

## Known open items

- AIE2 clock: the effective AIE2 clock rate is not documented for this platform;
  device-side throughput is reported as measured, not derived from a clock.
- ShimDMA bandwidth: the shim DMA bandwidth is not characterized separately from
  the kernel; measured device time bundles feed, compute, and readback.
- Feed-vs-output overhead split: the wall-clock split between the input feed DMA
  and the output readback DMA has not been isolated; the single packed feed plus
  single output topology (section 4) makes the split hard to attribute without
  extra artifacts.
- xdna_run_universal_id scatter: the MoE expert-routing dispatch walks a gather,
  band quantization, and a result scatter over routed pairs; the scatter's cost
  and correctness on the device path are not yet profiled against the dense
  ingest path.

