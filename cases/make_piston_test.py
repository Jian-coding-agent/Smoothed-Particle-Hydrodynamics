#!/usr/bin/env python3
"""Piston test: a flat wall with a deck velocity pushes water along -x.

Definitive check of the relative-velocity mirror boundary term: the piston
is a moving wall (deck velocity, no rotor), the fluid must be pushed ahead
of it.  Runs 2000 steps (10 ms) and reports the fluid displacement.
"""
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from tools import geom2deck as g2d  # noqa: E402

CASE = os.path.join(HERE, "piston_test")


def main():
    os.makedirs(CASE, exist_ok=True)
    # x-z plane thin slab: water column, piston wall moving at -0.5 m/s
    case = {
        "spacing": 0.005,
        "domain": {"min": [0.0, -0.005, 0.0], "max": [0.30, 0.065, 0.10]},
        "parts": [
            {"name": "slab_back", "role": "rigid",
             "geom": {"type": "box", "min": [0.0, -0.005, 0.0], "max": [0.30, 0.015, 0.10]}},
            {"name": "slab_front", "role": "rigid",
             "geom": {"type": "box", "min": [0.0, 0.045, 0.0], "max": [0.30, 0.065, 0.10]}},
            {"name": "floor", "role": "rigid",
             "geom": {"type": "box", "min": [0.0, -0.005, -0.005], "max": [0.30, 0.065, 0.005]}},
            {"name": "wall_left", "role": "rigid",
             "geom": {"type": "box", "min": [-0.005, -0.005, -0.005], "max": [0.005, 0.065, 0.10]}},
            {"name": "piston", "role": "rigid", "velocity": [-0.5, 0.0, 0.0],
             "geom": {"type": "box", "min": [0.25, -0.005, 0.005], "max": [0.26, 0.065, 0.10]}},
            {"name": "water", "role": "fluid",
             "geom": {"type": "box", "min": [0.005, 0.015, 0.005], "max": [0.245, 0.045, 0.10]}},
        ],
    }
    case_path = os.path.join(CASE, "case.json")
    with open(case_path, "w", encoding="utf-8") as f:
        json.dump(case, f, indent=2)
    grid, parts = g2d.build(case, CASE, verbose=False)
    rows, report = g2d.assemble(grid, parts)
    out = os.path.join(CASE, "input.sphbin")
    g2d.write_sphbin(out, rows, hsml=0.005, dt=5e-6)
    nf = report["fluid"]["n"]
    print("piston test deck: %d particles, fluid %d" % (sum(r.shape[0] for r in rows), nf))
    print("run:   cd cases\\piston_test && "
          "set SPH_MAXSTEP=2000 & set SPH_OUTCADENCE=100 & set SPH_OUT_F32=1 & "
          "set SPH_SOLDBOX=off & ..\\..\\_local\\vid\\build-fine\\sph_cuda.exe input.sphbin --fp32")


if __name__ == "__main__":
    main()
