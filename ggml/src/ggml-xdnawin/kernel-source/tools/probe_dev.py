"""Print the tile grid each AIEDevice name gives the offline builder.

Run with the venv python (see build_unified.py for the same interpreter path).
"""

import mlir_aie  # installs the toolchain paths

from aie.dialects.aie import device, AIEContext

for name in ("NPU1", "NPU1_1COL", "NPU1_2COL", "NPU1_3COL", "NPU2_1COL", "NPU2_4COL"):
    try:
        with AIEContext():
            d = device(name)
            attrs = {str(k): str(v) for k, v in d.attributes.items()}
            print(name, "->", attrs)
    except Exception as exc:
        print(name, "-> rejected:", exc)
