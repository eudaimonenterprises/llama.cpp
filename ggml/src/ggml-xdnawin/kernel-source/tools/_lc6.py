import re, sys

p = sys.argv[1]
b = open(p, 'rb').read()
txt = b.decode('utf-16') if b[:2] in (b'\xff\xfe', b'\xfe\xff') else b.decode('utf-8', 'replace')

line_re = re.compile(r'^\s*([0-9a-fA-F]+):\s*((?:[0-9a-fA-F]{2}\s+)+)\s*(.*)$')
bundles = []
for ln in txt.splitlines():
    m = line_re.match(ln)
    if m:
        bundles.append((int(m.group(1), 16), [s.strip() for s in m.group(3).split(';') if s.strip()]))

# find movxm ls,#A ; movxm le,#B ; add.nc lc,rN,#imm in address order (any bundle order)
events = []
for a, ops in bundles:
    for op in ops:
        m = re.match(r'movxm\s+ls\s*,\s*#(0x[0-9a-fA-F]+)', op)
        if m: events.append(('ls', a, int(m.group(1), 16))); continue
        m = re.match(r'movxm\s+le\s*,\s*#(0x[0-9a-fA-F]+)', op)
        if m: events.append(('le', a, int(m.group(1), 16))); continue
        m = re.match(r'add\.nc\s+lc\s*,\s*(r\d+)\s*,\s*#(0x[0-9a-fA-F-]+)', op)
        if m: events.append(('lc', a, (m.group(1), m.group(2)))); continue

loops = []
pairs = []
pending_ls = None
for kind, a, v in events:
    if kind == 'ls':
        pending_ls = (a, v)
    elif kind == 'le' and pending_ls:
        pairs.append((pending_ls[0], pending_ls[1], a, v)); pending_ls = None
lcs = [(a, v) for kind, a, v in events if kind == 'lc']
used = set()
for (la, lsv, laddr, lev) in pairs:
    best = min(((abs(a - la), a, v) for a, v in lcs if a not in used and abs(a - la) <= 0x80), default=None)
    if best:
        used.add(best[1])
        loops.append((lsv, lev, best[2][0], best[2][1], la, laddr, best[1]))

print("loops (sorted by ls): %d" % len(loops))
for ls, le, lcreg, imm, la_ls, la_le, la_lc in sorted(loops):
    body_ops = []
    for a, ops in bundles:
        if ls <= a <= le:
            body_ops += [(a, o) for o in ops]
    pushes = [(a, o) for a, o in body_ops if re.match(r'mov\s+dj\d+\s*,\s*r', o)]
    pops = [(a, o) for a, o in body_ops if re.search(r'\[p\d+,\s*dj\d+\]', o)]
    print("L [%s..%s] trip=%s(%s) setups@%s,%s,%s ops=%d pushes=%d pops=%d"
          % (hex(ls), hex(le), lcreg, imm, hex(la_ls), hex(la_le), hex(la_lc), len(body_ops), len(pushes), len(pops)))
    for a, o in pushes:
        print("   push @%s: %s" % (hex(a), o))
    for a, o in pops:
        print("   pop  @%s: %s" % (hex(a), o))
