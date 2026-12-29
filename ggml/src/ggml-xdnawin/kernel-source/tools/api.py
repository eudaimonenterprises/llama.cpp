import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

base = r"C:\Users\user\Desktop\xdna-aie-build\ironenv314\Lib\site-packages\mlir_aie\python\aie\iron"
for name in sys.argv[1:]:
    p = os.path.join(base, name) if name.endswith(".py") else os.path.join(base, name, "__init__.py")
    if not os.path.isfile(p):
        print("MISSING", name)
        continue
    t = open(p, "r", encoding="utf-8", errors="replace").read().splitlines()
    print("===", name, len(t), "lines")
    for i, line in enumerate(t):
        if re.match(r"(def |class |    def )", line):
            print(i + 1, line[:150])
            for j in range(i + 1, min(i + 14, len(t))):
                s = t[j]
                if s.strip().startswith('"""') and len(s.strip()) > 3:
                    print("     DOC:", s.strip()[:150])
                    break
                if re.match(r"\s*\w.*\)$", s.rstrip()):
                    print("     SIG-END:", s[:100])
                    break
