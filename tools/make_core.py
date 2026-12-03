"""Generate s2b_core.py (importable stage-1 functions) from scan_to_bim.py.

Keeps imports, the constants (P, CLASSES, CLS2ID, EVAL, PALETTE, KIND_COL) and every function
definition, and drops the cells that load a room and run the pipeline. Run after editing scan_to_bim.py:

    python tools/make_core.py
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "scan_to_bim.py"
OUT = ROOT / "s2b_core.py"
KEEP_NAMES = {"P", "CLASSES", "CLS2ID", "EVAL", "PALETTE", "KIND_COL"}

src = SRC.read_text()
tree = ast.parse(src)
lines = src.splitlines()
parts = []
for node in tree.body:
    keep = isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))
    if isinstance(node, ast.Assign):
        names = {t.id for t in node.targets if isinstance(t, ast.Name)}
        keep = bool(names & KEEP_NAMES)
    if keep:
        seg = "\n".join(lines[node.lineno - 1: node.end_lineno])
        if isinstance(node, (ast.Import, ast.ImportFrom)) and "google.colab" in seg:
            continue
        parts.append(seg)

header = '''"""Stage-1 geometry, evaluation and IFC export, as an importable module.

GENERATED from scan_to_bim.py by tools/make_core.py. Do not edit by hand: edit scan_to_bim.py and regenerate.
"""
import os, json, time, glob, warnings
import numpy as np
import pandas as pd
import open3d as o3d
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy import ndimage
from scipy.spatial import ConvexHull

o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
'''
body = "\n\n\n".join(p for p in parts if not p.startswith(("import ", "from ")) or "ifcopenshell" in p or "mpl_toolkits" in p)
OUT.write_text(header + "\n\n" + body + "\n")
print(f"wrote {OUT} ({len(parts)} blocks)")
