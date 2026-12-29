import re, sys
import os

# emulator handler names, read from the aie2_emu.py next to this script
emu = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'aie2_emu.py'),
           encoding='utf-8', errors='replace').read()
handled = set()
for m in re.finditer(r"(?:^|[^a-zA-Z])(?:op|mn|ins)\s*==\s*['\"]([a-zA-Z0-9._]+)['\"]", emu):
    handled.add(m.group(1))
for m in re.finditer(r"startswith\(['\"]([a-zA-Z0-9._]+)['\"]", emu):
    handled.add(m.group(1))
for m in re.finditer(r"(?:in|not in)\s+\((['\"][a-zA-Z0-9._]+['\"](?:\s*,\s*['\"][a-zA-Z0-9._]+['\"])*)\)", emu):
    for t in re.findall(r"['\"]([a-zA-Z0-9._]+)['\"]", m.group(1)):
        handled.add(t)

# lane mnemonics
p, lo, hi = sys.argv[1], int(sys.argv[2], 16), int(sys.argv[3], 16)
b = open(p, 'rb').read()
txt = b.decode('utf-16') if b[:2] in (b'\xff\xfe', b'\xfe\xff') else b.decode('utf-8', 'replace')
line_re = re.compile(r'^\s*([0-9a-fA-F]+):\s*((?:[0-9a-fA-F]{2}\s+)+)\s*(.*)$')
used = {}
for ln in txt.splitlines():
    m = line_re.match(ln)
    if not m:
        continue
    a = int(m.group(1), 16)
    if not (lo <= a <= hi):
        continue
    for op in [s.strip() for s in m.group(3).split(';')]:
        mm = re.match(r'^([a-zA-Z][a-zA-Z0-9._]*)', op)
        if mm:
            used[mm.group(1)] = used.get(mm.group(1), 0) + 1

print("lane ops:")
for k in sorted(used):
    print("  %-14s %d" % (k, used[k]))
print("\nhandled-by-emulator guess:", len(handled))
miss = [k for k in used if k not in handled]
print("\nlane ops NOT matched by name in emulator source:")
for k in sorted(miss):
    print("  %-14s %d" % (k, used[k]))
