#!/usr/bin/env python3
"""Barometer-tube decks for the vacuum test (dx = hsml = 0.01, the HEAD build).

A thin 3-D slab tank (inner x 0..0.80, y 0..0.10) holds water to z = 0.30.
An inverted tube (inner x 0.36..0.44, walls 4 layers, cap at z = 0.61..0.64)
stands in it with its open bottom at z = 0.10, i.e. 0.20 m under water.

  A_hold : tube full to the cap.  Real water stays up (p_top = -rho g 0.30
           = -2.9 kPa gauge, far above p_vap).
  B_lift : tube filled only to the pool level, empty space above it.  In
           reality that space is vapour at p_vap = -99 kPa gauge and the
           atmosphere pushes the water up to the cap.

Usage: make_barometer.py <repo> <outdir>
"""
import json, os, subprocess, sys

repo, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)

def box(name, role, lo, hi, **kw):
    d = {"name": name, "role": role, "geom": {"type": "box", "min": lo, "max": hi}}
    d.update(kw)
    return d

walls = [
    box("floor",    "rigid", [-0.04, -0.04, -0.04], [0.84, 0.14, -0.01]),
    box("wall_xlo", "rigid", [-0.04, -0.04, -0.04], [-0.01, 0.14, 0.68]),
    box("wall_xhi", "rigid", [0.81, -0.04, -0.04],  [0.84, 0.14, 0.68]),
    box("wall_ylo", "rigid", [-0.04, -0.04, -0.04], [0.84, -0.01, 0.68]),
    box("wall_yhi", "rigid", [-0.04, 0.11, -0.04],  [0.84, 0.14, 0.68]),
    box("tube_l",   "rigid", [0.32, -0.04, 0.10],   [0.35, 0.14, 0.64]),
    box("tube_r",   "rigid", [0.45, -0.04, 0.10],   [0.48, 0.14, 0.64]),
    box("tube_cap", "rigid", [0.32, -0.04, 0.61],   [0.48, 0.14, 0.64]),
]
pool = box("pool", "fluid", [0.0, 0.0, 0.0], [0.80, 0.10, 0.30])
column = box("column", "fluid", [0.36, 0.0, 0.31], [0.44, 0.10, 0.60])

cases = {"A_hold": walls + [pool, column], "B_lift": walls + [pool]}
for name, parts in cases.items():
    case = {"spacing": 0.01,
            "domain": {"min": [-0.04, -0.04, -0.04], "max": [0.84, 0.14, 0.68]},
            "parts": parts}
    js = os.path.join(out, name + ".json")
    with open(js, "w") as f:
        json.dump(case, f, indent=1)
    subprocess.check_call([sys.executable, os.path.join(repo, "tools", "geom2deck.py"),
                           js, "--sphbin", os.path.join(out, name + ".sphbin"),
                           "--hsml", "0.01", "--dt", "1e-5"])
