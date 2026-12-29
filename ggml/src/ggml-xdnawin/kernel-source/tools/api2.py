import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

base = r"C:\Users\user\Desktop\xdna-aie-build\ironenv314\Lib\site-packages\mlir_aie\python\aie\iron"
want = sys.argv[2:]
depth = int(sys.argv[1])
for name in want:
    p = os.path.join(base, name) if name.endswith(".py") else os.path.join(base, name, "__init__.py")
    if not os.path.isfile(p):
        print("MISSING", name)
        continue
    lines = open(p, "r", encoding="utf-8", errors="replace").read().splitlines()
    print("=== FILE", name, len(lines))
    for i, line in enumerate(lines):
        st = line.lstrip()
        if st.startswith("def ") or st.startswith("class "):
            indent = len(line) - len(st)
            if indent > depth:
                continue
            j = i
            while j < len(lines) and j <= i + 14:
                print(lines[j][:160])
                if lines[j].rstrip().endswith(":"):
                    break
                j += 1
            print("...")
