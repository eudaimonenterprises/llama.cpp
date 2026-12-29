import os
import sys
from importlib import import_module

m = import_module("mlir_aie")
pkg_paths = list(getattr(m, "__path__", [])) or [getattr(m, "__file__", "")]
print("mlir_aie paths:", pkg_paths)
print("attrs:", sorted(a for a in dir(m) if not a.startswith("_"))[:60])

loc = pkg_paths[0]
print("pkg dir:", loc)
print("top:", sorted(os.listdir(loc)))

for sub in ["bin", "lib", "include", "share", "libexec"]:
    p = os.path.join(loc, sub)
    if os.path.isdir(p):
        entries = sorted(os.listdir(p))
        print("[%s] count=%d" % (sub, len(entries)))
        for x in entries:
            print("   %s/%s" % (sub, x))
