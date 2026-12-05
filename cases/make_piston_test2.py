#!/usr/bin/env python3
"""Vertical piston test: floor moves UP at +0.5 m/s under a water column
with a free surface.  If the relative-velocity mirror has the right sign,
the water is pushed up (free surface rises ~ piston displacement); with the
wrong sign the water is pushed down / compressed instead.

Domain: x-y thin slab, water column in z, piston = floor with deck velocity.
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

CASE = os.path.join(HERE, "piston_test2")


def main():
    os.makedirs(CASE, exist_ok=True)
    case = {
        "spacing": 0.005,
        "domain": {"min": [-0.06, -0.005, 0.0], "max": [0.06, 0.065, 0.16]},
        "parts": [
            {"name": "slab_back", "role": "rigid",
             "geom": {"type": "box", "min": [-0.06, -0.005, 0.0], "max": [0.06, 0.015, 0.16]}},
            {"name": "slab_front", "role": "rigid",
             "geom": {"type": "box", "min": [-0.06, 0.045, 0.0], "max": [0.06, 0.065, 0.16]}},
            {"name": "piston", "role": "rigid", "velocity": [0.0, 0.0, 0.5],
             "geom": {"type": "box", "min": [-0.06, -0.005, 0.0], "max": [0.06, 0.065, 0.02]}},
            {"name": "water", "role": "fluid",
             "geom": {"type": "box", "min": [-0.06, 0.015, 0.02], "max": [0.06, 0.045, 0.09]}},
        ],
    }
    case_path = os.path.join(CASE, "case.json")
    with open(case_path, "w", encoding="utf-8") as f:
        json.dump(case, f, indent=2)
    grid, parts = g2d.build(case, CASE, verbose=False)
    rows, report = g2d.assemble(grid, parts)
    g2d.write_sphbin(os.path.join(CASE, "input.sphbin"), rows, hsml=0.005, dt=5e-6)
    print("piston_test2 deck: %d particles, fluid %d"
          % (sum(r.shape[0] for r in rows), report["fluid"]["n"]))
    print("run: cd cases\\piston_test2 && set SPH_MAXSTEP=2000 & set SPH_OUTCADENCE=100 "
          "& set SPH_OUT_F32=1 & set SPH_SOLDBOX=off & "
          "..\\..\\_local\\vid\\build-fine\\sph_cuda.exe input.sphbin --fp32")


if __name__ == "__main__":
    main()
