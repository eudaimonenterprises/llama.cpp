"""AIE2 (Hawk Point core) emulator for the looping ingest artifacts.

The emulator runs one compiled AIE2 core (the main_core_0_2.elf inside the
artifact) without the device: the feed packet is staged into core-local
memory the way the shim's DMAs do, the core body is stepped with an
interpreter over the ISA, and the y staging region is inspected afterwards.

The instruction text is the toolchain's own disassembly (llvm-objdump -d,
AIE-aware) so the decoder is ground truth, not a re-derived encoding.

usage: aie2_emu.py <core.elf> <disasm.txt> [tag]
"""

import sys
import struct
import re
import collections

CORE_ELF = sys.argv[1] if len(sys.argv) > 1 else ""
DISASM = sys.argv[2] if len(sys.argv) > 2 else ""
TAG = sys.argv[3] if len(sys.argv) > 3 else "run"

# ---------------------------------------------------------------- memory ---
MEM = bytearray(0x100000)          # 1 MiB of core-local memory
FEED_ADDR = 0x78000
Y_ADDR = 0x70400
STACK_TOP = 0x70000

OUT_STAMP = 0x7FFFFFFF


def build_pkt(v):
    """mirror of ingest_probe.cpp build_pkt (INT8 packet, k=32)."""
    head = [0x584E5055, 1, 7, 0, 4, 0, 8, 32, 1, 32, 32, 4, 0,
            0xFFFFFFFF, 0x3F800000, 0]
    b = b"".join(struct.pack("<I", w) for w in head)
    b += bytes([1] * (4 * 32))
    b += bytes([(127 + v) & 0xFF] * (8 * 32))
    b += struct.pack("<8f", *([1.0] * 8))
    b += struct.pack("<8i", *([0] * 8))
    return b


# ------------------------------------------------------------------- elf ---
def load_elf(path):
    """minimal ELF loader: PT_LOAD segments + named symbols."""
    data = open(path, "rb").read()
    assert data[:4] == b"\x7fELF", "not ELF"
    is64 = data[4] == 2
    if is64:
        e_entry = struct.unpack_from("<Q", data, 24)[0]
        e_phoff = struct.unpack_from("<Q", data, 32)[0]
        e_shoff = struct.unpack_from("<Q", data, 40)[0]
        shents, shnum = 64, struct.unpack_from("<H", data, 60)[0]
        phents, phnum = 56, struct.unpack_from("<H", data, 56)[0]
    else:
        e_entry = struct.unpack_from("<I", data, 28)[0]
        e_phoff = struct.unpack_from("<I", data, 32)[0]
        e_shoff = struct.unpack_from("<I", data, 36)[0]
        shents, shnum = 40, struct.unpack_from("<H", data, 52)[0]
        phents, phnum = 32, struct.unpack_from("<H", data, 48)[0]
    for i in range(phnum):
        off = e_phoff + i * phents
        if struct.unpack_from("<I", data, off)[0] != 1:  # PT_LOAD
            continue
        if is64:
            p_off, p_vaddr, p_filesz = struct.unpack_from(
                "<QQQ", data, off + 8)[:3]
        else:
            p_off, p_vaddr, p_filesz = struct.unpack_from(
                "<III", data, off + 4)[:3]
        if p_vaddr < len(MEM):
            MEM[p_vaddr:p_vaddr + p_filesz] = data[p_off:p_off + p_filesz]

    def sh_get(i):
        o = e_shoff + i * shents
        if is64:
            sh_type = struct.unpack_from("<I", data, o + 4)[0]
            sh_off = struct.unpack_from("<Q", data, o + 24)[0]
            sh_size = struct.unpack_from("<Q", data, o + 32)[0]
            sh_link = struct.unpack_from("<I", data, o + 40)[0]
        else:
            sh_type = struct.unpack_from("<I", data, o + 4)[0]
            sh_off = struct.unpack_from("<I", data, o + 16)[0]
            sh_size = struct.unpack_from("<I", data, o + 20)[0]
            sh_link = struct.unpack_from("<I", data, o + 28)[0]
        return sh_type, sh_off, sh_size, sh_link

    symtab = None
    strtab = None
    for i in range(shnum):
        sh_type, sh_off, sh_size, sh_link = sh_get(i)
        want = 1 if is64 else 2  # SHT_SYMTAB
        if sh_type == want:
            _, str_off, _, _ = sh_get(sh_link)
            symtab, strtab = (sh_off, sh_size), str_off
    sym = {}
    if symtab:
        sh_off, sh_size = symtab
        ents = 24 if is64 else 16
        for j in range(sh_size // ents):
            o = sh_off + j * ents
            if is64:
                st_name = struct.unpack_from("<I", data, o)[0]
                st_shndx = struct.unpack_from("<H", data, o + 6)[0]
                st_value = struct.unpack_from("<Q", data, o + 8)[0]
            else:
                st_name = struct.unpack_from("<I", data, o)[0]
                st_value = struct.unpack_from("<I", data, o + 4)[0]
                st_shndx = struct.unpack_from("<H", data, o + 14)[0]
            if st_value == 0 or st_shndx == 0:
                continue
            p = strtab + st_name
            name = b""
            while p < len(data) and data[p] != 0:
                name += data[p:p + 1]
                p += 1
            if name:
                sym[name.decode("ascii", "ignore")] = st_value
    return e_entry, sym


# ------------------------------------------------------------------- text ---
def parse_disasm(path):
    """llvm-objdump AIE-aware text -> addr -> list of (mnemonic, operand str)."""
    raw = open(path, "rb").read()
    try:
        txt = raw.decode("utf-16")
    except Exception:
        txt = raw.decode("utf-8", errors="ignore")
    prog = {}
    hexbyte = re.compile(r"^[0-9a-f]{2}$")
    for line in txt.splitlines():
        m = re.match(r"\s*([0-9a-f]+):\s+(.*)", line)
        if not m:
            continue
        addr = int(m.group(1), 16)
        rest = m.group(2)
        toks = rest.split()
        i = 0
        while i < len(toks) and hexbyte.match(toks[i]):
            i += 1
        bundle = " ".join(toks[i:]).strip()
        if not bundle:
            continue
        slots = [s.strip() for s in bundle.split(";") if s.strip()]
        prog[addr] = slots
    return prog


PROG = parse_disasm(DISASM)
ADDRS = sorted(PROG.keys())


# ------------------------------------------------------------------ state ---
R = [0] * 64                       # main register file
XM = {}                            # xm domain: p0..p7 sp lr ls le lc m0..
DJ = [0] * 8                       # data-join deltas
for nm in ("p0 p1 p2 p3 p4 p5 p6 p7 sp lr ls le lc m0 m1 m2".split()):
    XM[nm] = None
XM["sp"] = STACK_TOP
XM["ls"] = None
XM["le"] = None
XM["lc"] = None                    # None = nil
PC = 0
STEPS = 0
PENDING = None                       # [target, remaining_slots] branch delay
TOP_RET = [None]                     # return address of the first jl executed = the top-level body call
MAX_STEPS = 8_000_000
STOP = 0xDEAD                      # return jumps here
STEP_BUDGET = int(sys.argv[6]) if len(sys.argv) > 6 else 200_000

STATUS = None
PC_HITS = collections.Counter()
LOOP_TRIPS = collections.Counter()
TRACE = collections.deque(maxlen=600)   # (pc, slots text) ring for the tail dump
Y_STORES = []                          # (pc, addr, value) stores into the y window
OUT_WORDS = 2048                       # y BO words (probe harness)
Y_BO = bytearray(OUT_WORDS * 4)        # host-side y BO, pre-stamped
OUT_DMA_RUNS = [0]                     # shim outY DMAs that retired
STORE_HIST = collections.Counter()     # distinct store targets >= 0x70000, 256B bins
ACQ = {}                               # acq site -> times seen (queue model)
REL = {}                               # rel site -> times seen
VEC = {}                               # x register file -> bytearray(64)
DEFER = []                             # pointer advances, applied at bundle end
DEFER_DJ = []                          # dj writes, applied at bundle end (xm-domain, bundle-atomic like pointers)
DJ_WRITES = [{}]                       # per-bundle dj-register write counts: two writes to the same dj in one bundle is a hardware hazard (starvation)
DJ_HAZARD = [0]                        # count of same-bundle double dj writes seen
VLD_DEBUG = [0]
BODY_RAN = [0]                         # core body returned at least once this launch
LC_ZERO = [0]                          # times a hardware loop hit le with lc==0
VEC_SKIPPED = [0]                      # vector math ops no-oped (math not modeled)
LC_WRAP = int(sys.argv[7]) if len(sys.argv) > 7 else 0


def rget(name):
    if name[0] == "r" and name[1:].isdigit():
        return R[int(name[1:])]
    if name in XM:
        v = XM[name]
        return 0 if v is None else v
    if name.startswith("dj"):
        return DJ[int(name[2:])]
    raise KeyError(name)


def rset(name, val):
    val &= (1 << 64) - 1
    if name[0] == "r" and name[1:].isdigit():
        R[int(name[1:])] = val
    elif name in XM:
        XM[name] = val
    elif name.startswith("dj"):
        DEFER_DJ.append((int(name[2:]), val))
        DJ_WRITES[0][int(name[2:])] = DJ_WRITES[0].get(int(name[2:]), 0) + 1
    else:
        raise KeyError(name)


def s64(v):
    v &= (1 << 64) - 1
    return v - (1 << 64) if v >> 63 else v


def val(t):
    return imm(t) if t.startswith("#") else rget(t)


# ------------------------------------------------------------- addressing ---
def parse_ops(s):
    """split 'a, [b, c], #d' into tokens keeping brackets intact."""
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch == "[":
            depth += 1
        if ch == "]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def imm(t):
    t = t.strip()
    if t.startswith("#"):
        return int(t[1:], 0)
    raise ValueError(t)


def load_sz(fmt):
    return {"u8": 1, "s8": 1, "u16": 2, "s16": 2, "": 4}[fmt]


def do_lda(dst, addr, size, signed):
    v = int.from_bytes(MEM[addr:addr + size], "little")
    if signed and size in (1, 2, 4):
        if v >> (8 * size - 1):
            v -= 1 << (8 * size)
    rset(dst, v)


def do_st(src, addr, size):
    v = rget(src)
    MEM[addr:addr + size] = (v & ((1 << (8 * size)) - 1)).to_bytes(size, "little")


def do_advance(pname, delta):
    if pname in XM and XM[pname] is not None:
        XM[pname] = (XM[pname] + delta) & ((1 << 64) - 1)


def mem_form(t):
    """'[p4, dj1]' -> ('p4','dj1') ; '[sp, #-40]' -> ('sp','-40')"""
    inner = t.strip()[1:-1].strip()
    parts = [p.strip() for p in inner.split(",")]
    return parts


# --------------------------------------------------------------- execute ---
def next_addr(pc):
    i = 0
    while i < len(ADDRS) and ADDRS[i] <= pc:
        i += 1
    return ADDRS[i] if i < len(ADDRS) else None


def walk(pc, n):
    """n execution slots after pc (the branch delay window)."""
    for _ in range(n):
        pc = next_addr(pc)
        if pc is None:
            return None
    return pc


def step():
    global PC, STEPS, STATUS, PENDING
    if PENDING is not None and PENDING[1] > 0:
        PENDING[1] -= 1
        if PENDING[1] == 0:
            PC = PENDING[0]
    slots = PROG.get(PC)
    if slots is None:
        STATUS = "no instruction at %x (data or bad fetch)" % PC
        return False
    PC_HITS[PC] += 1
    if PC_HITS[PC] > 1_000_000:
        STATUS = "STUCK at pc %x after %d hits (loop never retires)" % (PC, PC_HITS[PC])
        return False
    TRACE.append((PC, " | ".join(slots)))
    pc_before = PC
    jumped = False
    loop_wrap = False
    DJ_WRITES[0] = {}                  # per bundle, not per slot
    for slot in slots:
        parts = slot.split(None, 1)
        mn = parts[0]
        ops = parse_ops(parts[1]) if len(parts) > 1 else []
        if not exec_one(mn, ops):
            return False
        for dj, n in DJ_WRITES[0].items():
            if n >= 2:
                DJ_HAZARD[0] += 1
                STATUS = "hazard: dj%d written twice in one bundle at pc %x" % (dj, PC)
                return False
        if PC != pc_before:
            jumped = True
    for idx, v in DEFER_DJ:   # bundle-atomic: loads/stores saw pre-bundle dj
        DJ[idx] = v
    DEFER_DJ.clear()
    for pn, dl in DEFER:      # bundle-atomic: reads saw pre-bundle pointers
        do_advance(pn, dl)
    DEFER.clear()
    if XM["le"] is not None and PC == XM["le"]:
        if XM["lc"] is None:
            pass
        elif XM["lc"] == 0:
            LC_ZERO[0] += 1
            if LC_WRAP:
                # real AIE2: lc underflows at the back edge and the loop
                # restarts with lc=0xFFFFFFFF; a 0 trip count never retires
                STATUS = "lc==0 at le: hardware wraps lc, loop never retires"
                return False
            XM["lc"] = None
        else:
            XM["lc"] -= 1
            if XM["lc"] is not None:
                LOOP_TRIPS[PC] += 1
                PC = XM["ls"]
                jumped = True
                loop_wrap = True   # hardware loop wrap is not a delayed branch
    if jumped and not loop_wrap:
        PENDING = [PC, 6]         # 5 delay slots, resume after the 5th
    nxt = next_addr(pc_before)
    if nxt is None:
        STATUS = "fell off end of program"
        return False
    if not loop_wrap:
        PC = nxt
    return True


def exec_one(mn, ops):
    global PC, STATUS
    if mn in ("nop", "nopa", "nopb", "nopx", "nopm", "nopxm", "nopv", "nops"):
        return True
    if mn == "mov":
        rset(ops[0], val(ops[1]))
        return True
    if mn == "mova":
        rset(ops[0], imm(ops[1]))
        return True
    if mn == "movx":
        rset(ops[0], val(ops[1]))
        return True
    if mn == "movxm":
        t, src = ops[0], ops[1]
        v = imm(src) if src.startswith("#") else rget(src)
        rset(t, v)
        return True
    if mn == "movm":
        rset(ops[0], val(ops[1]))
        return True
    if mn == "add":
        b = imm(ops[2]) if ops[2].startswith("#") else rget(ops[2])
        rset(ops[0], rget(ops[1]) + b)
        return True
    if mn == "add.nc":
        b = imm(ops[2]) if ops[2].startswith("#") else rget(ops[2])
        rset(ops[0], rget(ops[1]) + b)
        return True
    if mn == "sub":
        b = imm(ops[2]) if ops[2].startswith("#") else rget(ops[2])
        rset(ops[0], rget(ops[1]) - b)
        return True
    if mn == "mul":
        rset(ops[0], val(ops[1]) * val(ops[2]))
        return True
    if mn == "lshl":
        sh = imm(ops[2]) if ops[2].startswith("#") else rget(ops[2])
        rset(ops[0], rget(ops[1]) << (sh & 63))
        return True
    if mn == "lshr":
        sh = imm(ops[2]) if ops[2].startswith("#") else rget(ops[2])
        rset(ops[0], rget(ops[1]) & ((1 << 64) - 1) >> (sh & 63))
        return True
    if mn in ("and", "or", "xor"):
        b = imm(ops[2]) if ops[2].startswith("#") else rget(ops[2])
        a = rget(ops[1])
        rset(ops[0], {"and": a & b, "or": a | b, "xor": a ^ b}[mn])
        return True
    if mn in ("ltu", "geu", "lt", "ge", "eq", "ne"):
        a, b = rget(ops[1]), rget(ops[2])
        if mn in ("ltu", "geu"):
            ua, ub = a & ((1 << 64) - 1), b & ((1 << 64) - 1)
            res = {"ltu": ua < ub, "geu": ua >= ub}[mn]
        else:
            sa, sb = s64(a), s64(b)
            res = {"lt": sa < sb, "ge": sa >= sb,
                   "eq": a == b, "ne": a != b}[mn]
        rset(ops[0], 1 if res else 0)
        return True
    if mn in ("eqz", "nez"):
        a = rget(ops[1])
        rset(ops[0], 1 if (a == 0) == (mn == "eqz") else 0)
        return True
    if mn == "clz":
        a = rget(ops[1]) & ((1 << 64) - 1)
        rset(ops[0], 64 if a == 0 else 63 - a.bit_length())
        return True
    if mn in ("extend.u8", "extend.u16", "extend.s8", "extend.s16",
              "extend.u32", "extend.s32"):
        kind = mn.split(".")[1]
        sz = {"u8": 1, "s8": 1, "u16": 2, "s16": 2, "u32": 4, "s32": 4}[kind]
        v = rget(ops[1]) & ((1 << (8 * sz)) - 1)
        if kind.startswith("s") and v >> (8 * sz - 1):
            v -= 1 << (8 * sz)
        rset(ops[0], v)
        return True
    if mn in ("sel.nez", "sel.eqz"):
        c = rget(ops[3])
        pick = ops[1] if ((c != 0) == (mn == "sel.nez")) else ops[2]
        rset(ops[0], rget(pick))
        return True
    if mn == "j":
        PC = imm(ops[0])
        return True
    if mn == "jz":
        PC = imm(ops[1]) if rget(ops[0]) == 0 else PC
        return True
    if mn == "jnz":
        PC = imm(ops[1]) if rget(ops[0]) != 0 else PC
        return True
    if mn == "jnil":
        reg = ops[0]
        if reg == "lc" and XM["lc"] is None:
            PC = imm(ops[1])
        return True
    if mn == "jl":
        XM["lr"] = walk(PC, 6) if PC != START else "RET"
        if TOP_RET[0] is None:
            TOP_RET[0] = XM["lr"]
        PC = imm(ops[0])
        return True
        if mn == "ret":
            v = rget(ops[0])
            if v == "RET":
                STATUS = "returned from entry"
                return True
        BODY_RAN[0] = 1   # the called core body returned; a later rel may land outY
        PC = v
        return True
    if mn.startswith("lda"):
        fmt = mn[4:] if "." in mn else ""
        dst = ops[0]
        parts = mem_form(ops[1])
        base = parts[0]
        size = load_sz(fmt)
        off = 0
        if len(parts) > 1:
            p = parts[1]
            if p.startswith("#"):
                off = imm(p)
            elif p.startswith("dj"):
                off = rget(p) * size    # dj is element-indexed
            else:
                off = rget(p)
        addr = (rget(base) + off) & ((1 << 64) - 1)
        do_lda(dst, addr, size, fmt.startswith("s"))
        if len(ops) > 2:  # advance form: lda r, [p], #imm
            d = imm(ops[2]) if ops[2].startswith("#") else rget(ops[2])
            DEFER.append((base, d))
        return True
    if mn.startswith("st"):
        fmt = mn[3:] if "." in mn else ""
        src = ops[0]
        parts = mem_form(ops[1])
        base = parts[0]
        if src[0] == "q":
            # quad store: 16 bytes from q-register, dj is element-indexed
            size = 16
            off = 0
            if len(parts) > 1:
                p = parts[1]
                if p.startswith("#"):
                    off = imm(p)
                elif p.startswith("dj"):
                    off = rget(p) * size
                else:
                    off = rget(p)
            addr = (rget(base) + off) & ((1 << 64) - 1)
            data = VEC.setdefault(src, bytearray(16))[:size]
            MEM[addr:addr + size] = bytes(data)
            if addr >= 0x70000:
                STORE_HIST[addr >> 8] += 1
            if Y_ADDR <= addr < Y_ADDR + OUT_WORDS * 4:
                for w in range(0, min(size, Y_ADDR + OUT_WORDS * 4 - addr), 4):
                    Y_STORES.append((PC, addr + w,
                                     int.from_bytes(data[w:w + 4], "little")))
            if len(ops) > 2:
                d = imm(ops[2]) if ops[2].startswith("#") else rget(ops[2])
                DEFER.append((base, d))
            return True
        size = load_sz(fmt)
        off = 0
        if len(parts) > 1:
            p = parts[1]
            if p.startswith("#"):
                off = imm(p)
            elif p.startswith("dj"):
                off = rget(p) * size   # dj is element-indexed
            else:
                off = rget(p)
        addr = (rget(base) + off) & ((1 << 64) - 1)
        v = rget(src) if not src.startswith("#") else imm(src)
        if addr >= 0x70000:
            STORE_HIST[addr >> 8] += 1
        if Y_ADDR <= addr < Y_ADDR + OUT_WORDS * 4:
            Y_STORES.append((PC, addr, v))
        do_st(src, addr, size)
        if len(ops) > 2:  # advance form: st r, [p], #imm
            d = imm(ops[2]) if ops[2].startswith("#") else rget(ops[2])
            DEFER.append((base, d))
        return True
    if mn == "padda":
        parts = mem_form(ops[0])
        d = imm(ops[1]) if ops[1].startswith("#") else rget(ops[1])
        do_advance(parts[0], d)
        return True
    if mn == "paddb":
        # both forms (paddb [p], #imm and paddb [p], m0) advance the pointer;
        # the feed staging is done explicitly in emu_launch, not here
        parts = mem_form(ops[0])
        if len(ops) > 1:
            d = imm(ops[1]) if ops[1].startswith("#") else rget(ops[1])
            DEFER.append((parts[0], d))
        return True
    if mn == "padds":
        parts = mem_form(ops[0])
        if len(ops) > 1:
            d = imm(ops[1]) if ops[1].startswith("#") else rget(ops[1])
            DEFER.append((parts[0], d))
        return True
    if mn.startswith("vlda"):
        # vector load of 32-bit elements: wl/wh are the low/high halves of x
        reg = ops[0]
        parts = mem_form(ops[1])
        off = 0
        if len(parts) > 1:
            p = parts[1]
            if p.startswith("#"):
                off = imm(p)
            elif p.startswith("dj"):
                off = rget(p) * 4
            else:
                off = rget(p)
        addr = (rget(parts[0]) + off) & ((1 << 64) - 1)
        n = 64 if reg[0] == "w" and reg[1] == "q" else 32
        data = bytearray(MEM[addr:addr + n])
        if reg[0] == "w":
            xn = "x" + reg[2:]
            lo = 32 if reg[1] == "h" else 0
            VEC.setdefault(xn, bytearray(64))[lo:lo + n] = data
        else:
            VEC[reg] = bytearray(data)
        if len(ops) > 2:
            d = imm(ops[2]) if ops[2].startswith("#") else rget(ops[2])
            DEFER.append((parts[0], d))
        return True
    if mn in ("vmac", "vbcst", "vbcst.32", "vbcst.8", "vshuffle", "vshuffle.8",
              "vshuffle.16", "vinsert.32", "vinsert.8", "vmov", "vadd.f",
              "vsub.f", "vmul.f", "vzero", "vmulc", "vmulc.32"):
        # MMA/vector math: does not steer control flow; skip the math, do
        # not fail, so the emulator models retirement, not y values
        VEC_SKIPPED[0] += 1
        return True
    if mn in ("acq", "rel"):
        # model the counted auto-restart queue: the first acq at a site
        # reports data available (1), later calls report the queue empty (0),
        # so one launch runs the body once then the queue loop retires.
        chan = ops[0]
        reg = ops[1] if len(ops) > 1 else None
        if mn == "acq":
            n = ACQ.get(PC, 0)
            ACQ[PC] = n + 1
            if reg:
                rset(reg, 1 if n == 0 else 0)
        else:
            REL[PC] = REL.get(PC, 0) + 1
            if reg:
                rset(reg, 1)
            # outY lands once the called core body has returned at least once;
            # the shim's own handshake before the call must not fire it
            if BODY_RAN[0]:
                out_dma()
        return True
    if mn in ("vldb", "vldh", "vldq"):
        n = 64 if mn == "vldq" else 32
        reg = ops[0]
        parts = mem_form(ops[1])
        off = 0
        if len(parts) > 1:
            off = imm(parts[1]) if parts[1].startswith("#") else rget(parts[1])
        addr = (rget(parts[0]) + off) & ((1 << 64) - 1)
        data = bytearray(MEM[addr:addr + n])
        if VLD_DEBUG[0] < 4:
            VLD_DEBUG[0] += 1
            print("  dbg vldb %s from %x: %s" % (reg, addr,
                  " ".join("%02x" % b for b in data[:8])))
        if reg[0] == "w":
            xn = "x" + reg[2:]
            lo = 32 if reg[1] == "h" else 0
            VEC.setdefault(xn, bytearray(64))[lo:lo + n] = data
        else:
            VEC[reg] = bytearray(data)
        if len(ops) > 2:
            d = imm(ops[2]) if ops[2].startswith("#") else rget(ops[2])
            DEFER.append((parts[0], d))
        return True
    if mn in ("vst", "vstq"):
        n = 64 if mn == "vstq" else 32
        src = ops[0]
        parts = mem_form(ops[1])
        off = 0
        if len(parts) > 1:
            off = imm(parts[1]) if parts[1].startswith("#") else rget(parts[1])
        addr = (rget(parts[0]) + off) & ((1 << 64) - 1)
        if src[0] == "w":
            xn = "x" + src[2:]
            lo = 32 if src[1] == "h" else 0
            data = VEC.setdefault(xn, bytearray(64))[lo:lo + n]
        else:
            data = VEC.get(src, bytearray(64))[:n]
        MEM[addr:addr + n] = bytes(data)
        if addr >= 0x70000:
            STORE_HIST[addr >> 8] += 1
        if Y_ADDR <= addr < Y_ADDR + OUT_WORDS * 4:
            for w in range(0, min(n, Y_ADDR + OUT_WORDS * 4 - addr), 4):
                Y_STORES.append((PC, addr + w,
                                 int.from_bytes(data[w:w + 4], "little")))
        if len(ops) > 2:
            d = imm(ops[2]) if ops[2].startswith("#") else rget(ops[2])
            DEFER.append((parts[0], d))
        return True
    if mn.startswith("vextract"):
        kind = mn.split(".")[1] if "." in mn else "u32"
        sz = {"u8": 1, "s8": 1, "u16": 2, "s16": 2, "u32": 4, "s32": 4}[kind]
        i = rget(ops[2]) if not str(ops[2]).startswith("#") else imm(ops[2])
        v = int.from_bytes(VEC.get(ops[1], bytearray(64))[sz * i:sz * i + sz],
                           "little")
        if kind.startswith("s") and v >> (8 * sz - 1):
            v -= 1 << (8 * sz)
        rset(ops[0], v)
        return True
    STATUS = "unsupported mnemonic '%s' at pc %x" % (mn, PC)
    return False


# ------------------------------------------------------------------ driver ---
# A thin model of the XDNA1 driver contract the verified runs proved:
#   - hw_context ctor loads the PDI and powers/reserves the AIE columns
#   - the driver allows a small budget of hw_context creations per process
#     lifetime; the 6th throws 0xc01e0009 (the observed "5-6 run" limit)
#   - a run submission is an in-flight command slot that retires only when the
#     core body returns; a body that never returns leaves the slot in flight
PDI_LOADED = False
COLUMNS_POWERED = False
CTX_BUDGET = 5
CTX_USED = 0
CMD_RING_CAP = 6
INFLIGHT = []


def out_dma():
    """model the shim outY DMA: the scratch window is copied wholesale to the
    stamped host y BO; that copy is the readiness signal the page-spin waits
    on, independent of what the core stored into scratch."""
    Y_BO[:] = MEM[Y_ADDR:Y_ADDR + OUT_WORDS * 4]
    OUT_DMA_RUNS[0] += 1


def emu_open_context():
    """model xrt::hw_context ctor: loads PDI, powers columns, costs a slot."""
    global PDI_LOADED, COLUMNS_POWERED, CTX_USED
    if CTX_USED >= CTX_BUDGET:
        return ("0xc01e0009", "hw_context budget exhausted after %d creations"
                % CTX_USED)
    CTX_USED += 1
    PDI_LOADED = True
    COLUMNS_POWERED = True
    return (None, None)


def reset_core():
    """fresh core state per launch: registers, pointers, loop counters."""
    global PC, PENDING, STEPS
    for i in range(len(R)):
        R[i] = 0
    for nm in ("p0 p1 p2 p3 p4 p5 p6 p7 lr ls le lc m0 m1 m2".split()):
        XM[nm] = None
    for i in range(len(DJ)):
        DJ[i] = 0
    XM["sp"] = STACK_TOP
    XM["lr"] = "RET"
    ACQ.clear()
    REL.clear()
    PC_HITS.clear()
    LOOP_TRIPS.clear()
    del Y_STORES[:]
    PENDING = None
    STEPS = 0
    PC = START
    TOP_RET[0] = None
    BODY_RAN[0] = 0
    STORE_HIST.clear()


def run_core(step_budget):
    """step the core body for a bounded budget; the looping design never
    returns, so the verdict is the stamp rule: y un-stamped means the
    shim's output DMA landed (the page-spin the backend waits on)."""
    global PC, STEPS, STATUS
    reset_core()
    while step_budget > 0 and STEPS < MAX_STEPS:
        step_budget -= 1
        STEPS += 1
        if PC == STOP or STATUS == "returned from entry":
            return True
        if not step():
            return False
    return False


def emu_launch(v, step_budget=None):
    if step_budget is None:
        step_budget = STEP_BUDGET
    """model one run_start on a powered fabric, then the harness rearm
    (del_run) that frees the in-flight slot the probe verified."""
    global FEED, FEED_CURSOR, INFLIGHT
    if not PDI_LOADED or not COLUMNS_POWERED:
        return ("stall", "command rejected: no PDI loaded, AIE columns unrouted")
    if len(INFLIGHT) >= CMD_RING_CAP:
        return ("stall", "command ring full: %d unretired slots" % len(INFLIGHT))
    INFLIGHT.append(len(INFLIGHT))
    FEED = build_pkt(v)
    FEED_CURSOR = [0]
    # the core parses the packet through p0 = 0x74000 (movxm r19,#0x74000);
    # p6 = 0x78000 is the shim-side staging the self-test loop pokes
    MEM[0x74000:0x74000 + len(FEED)] = FEED
    MEM[FEED_ADDR:FEED_ADDR + len(FEED)] = FEED
    for i in range(OUT_WORDS):
        struct.pack_into("<I", Y_BO, i * 4, OUT_STAMP)
    retired = run_core(step_budget)
    INFLIGHT.pop()   # del_run retires the command even while the core spins
    live = 0
    for i in range(32):
        if struct.unpack_from("<I", Y_BO, i * 4)[0] != OUT_STAMP:
            live += 1
    if live >= 32:
        return ("landed", "outY DMA ran %d time(s): stamp cleared"
                % OUT_DMA_RUNS[0])
    return ("starve", "stamp kept: outY DMA ran %d time(s), y still stamped"
            % OUT_DMA_RUNS[0])


# ------------------------------------------------------------------- main ---
ENTRY, SYMS = load_elf(CORE_ELF)
START = min(PROG.keys()) if PROG else SYMS.get("ingest_multi", ENTRY)

ITERS = int(sys.argv[4]) if len(sys.argv) > 4 else 4  # launches per hw_context
PROCS = int(sys.argv[5]) if len(sys.argv) > 5 else 6  # simulated process-runs

print("tag:", TAG, " entry:", "%x" % START)
for proc in range(PROCS):
    err, why = emu_open_context()
    if err:
        print("proc %d: hw_context -> %s (%s)" % (proc, err, why))
        break
    print("proc %d: hw_context ok (PDI loaded, columns powered)" % proc)
    for it in range(ITERS):
        verdict, st = emu_launch(it + 1)
        live = 0
        for i in range(32):
            if struct.unpack_from("<I", Y_BO, i * 4)[0] != OUT_STAMP:
                live += 1
        print("  it=%d v=%d: %s live=%d/32 in-flight=%d"
              % (it, it + 1, verdict, live, len(INFLIGHT)))
        if it == 0:
            print("    y stores (%d):" % len(Y_STORES))
            for pc, a, v in Y_STORES[:40]:
                print("      %x -> [%x]=%x" % (pc, a, v & 0xFFFFFFFF))
            print("    store hist (256B bins >= 0x70000):")
            for a, n in sorted(STORE_HIST.items()):
                print("      [%05x..]: %d" % (a << 8, n))
            if verdict == "starve":
                print("    trace tail (%d):" % len(TRACE))
                for pc, txt in list(TRACE)[-30:]:
                    print("      %x: %s" % (pc, txt[:110]))

print()
print("y BO words:", " ".join("%08x" % struct.unpack_from("<I", Y_BO, i * 4)[0]
                              for i in range(32)))
print("top pcs:", " ".join("%x:%d" % (pc, n) for pc, n in PC_HITS.most_common(12)))
print("head buf @78040:", " ".join("%08x" % struct.unpack_from("<I", MEM, 0x78040 + i * 4)[0]
                                   for i in range(16)))
print("hits @100/138/14a/1e0:", *[PC_HITS.get(a, 0) for a in (0x100, 0x138, 0x14a, 0x1e0)])
print("x0 words:", " ".join("%08x" % int.from_bytes(VEC.get("x0", bytes(64))[i*4:i*4+4], "little")
                            for i in range(16)))
print("loop trips:", " ".join("%x=%d" % (pc, n) for pc, n in LOOP_TRIPS.most_common(8)))
print("contexts used:", CTX_USED, " in-flight slots:", len(INFLIGHT))
print("lc-zero exits:", LC_ZERO[0], " vector math ops skipped:", VEC_SKIPPED[0],
      " lc-wrap model:", LC_WRAP, " dj same-bundle double-write hazards:", DJ_HAZARD[0])
