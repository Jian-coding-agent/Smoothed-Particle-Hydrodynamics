#!/usr/bin/env python3
"""Scaled chi channel at the paper's dimensions, driven by a piston.

The manuscript's CFD family is L 24.50 x W 0.61 x D 0.60 mm at 100 kPa.  This
script rescales ``chi.stl`` to those dimensions, voxelises it and builds a
piston-driven case:

    inlet plenum 2 x 2 mm -> channel -> open outlet tray

A gravity tank cannot produce 100 kPa (a 10 m water column), so the flow is
imposed: a rigid plate with a prescribed velocity at the upstream face of the
plenum.  The measured pressure drop is then the channel's response.  Because
the loss is inertia dominated at this Reynolds number, dp ~ speed^2, so one run
at any speed gives the speed that would give 100 kPa.

    python cases/drip_microchannel/chi/make_scaled.py --speed 0.35
    python cases/drip_microchannel/chi/make_scaled.py --width 0.507e-3 --out narrow.sphbin

Run with ``cuda\\build_hi\\sph_cuda.exe`` (hsml 1e-4, dt 3e-7, c0 120), plus
SPH_ETA=0,0  SPH_NU=1e-6  SPH_WALL_BC=adami  SPH_GRID_MARGIN=0.002.
"""

import argparse
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import geom2deck as g  # noqa: E402

RHO = 1000.0
L_PART = 0.02832
W_PART = 0.00080
D_PART = 0.0005501


def scale_stl(src, dst, sx, sy, sz, nudge):
    b = open(src, "rb").read()
    n = struct.unpack("<I", b[80:84])[0]
    dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec = np.frombuffer(b, dtype=dt, count=n, offset=84).copy()
    v = rec["v"]
    v[:, :, 0] *= sx * 1e-3
    v[:, :, 1] *= sy * 1e-3
    v[:, :, 2] *= sz * 1e-3
    flat = v.reshape(-1, 3)
    v -= np.array([flat[:, 0].min(),
                   0.5 * (flat[:, 1].min() + flat[:, 1].max()),
                   flat[:, 2].min()])
    v += np.asarray(nudge)          # keep faces off the lattice planes
    out = bytearray(b[:84])
    out[80:84] = struct.pack("<I", n)
    out += rec.tobytes()
    open(dst, "wb").write(bytes(out))
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=float, default=0.61e-3)
    ap.add_argument("--depth", type=float, default=0.60e-3)
    ap.add_argument("--length", type=float, default=24.5e-3)
    ap.add_argument("--dp", type=float, default=1e-4)
    ap.add_argument("--speed", type=float, default=0.35)
    ap.add_argument("--wall", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "hi_deck.sphbin"))
    a = ap.parse_args()

    DP = a.dp
    ORIG = np.array([-0.010, -0.003, -0.001])

    # lattice: geom2deck indexes [z][y][x]
    def ijk(lo, hi):
        i0 = np.round((np.array(lo) - ORIG) / DP).astype(int)   # x,y,z
        i1 = np.round((np.array(hi) - ORIG) / DP).astype(int)
        return i0, i1

    def box(mask, lo, hi, value=True):
        i0, i1 = ijk(lo, hi)
        mask[i0[2]:i1[2] + 1, i0[1]:i1[1] + 1, i0[0]:i1[0] + 1] = value
        return mask

    # ---- rescale chi.stp to L x W x D -------------------------------------
    stl = os.path.join(HERE, "chi_scaled.stl")
    n = scale_stl(os.path.join(HERE, "chi.stl"), stl,
                  a.length / L_PART, a.width / W_PART, a.depth / D_PART,
                  (0.37 * DP, 0.41 * DP, 0.29 * DP))
    print("scaled STL         : %d triangles -> %.2f x %.3f x %.3f mm"
          % (n, a.length * 1e3, a.width * 1e3, a.depth * 1e3))

    case = {"spacing": DP,
            "domain": {"min": list(ORIG),
                       "max": list(ORIG + np.array([0.042, 0.007, 0.006]))},
            "parts": [{"name": "chi", "role": "rigid",
                       "geom": {"type": "stl", "file": "chi_scaled.stl", "scale": 1.0}}]}
    grid, parts = g.build(case, HERE, verbose=False)
    fluid = parts[0]["mask"].copy()
    shape = fluid.shape
    print("channel cells      : %d   lattice %s" % (fluid.sum(), shape))

    # ---- plenum and tray ---------------------------------------------------
    yc = 0.0
    box(fluid, [-8.0e-3, yc - 1.0e-3, 0.0], [-DP, yc + 1.0e-3, 2.0e-3])

    # ---- walls, tray walls, piston seat ------------------------------------
    walls = fluid.copy()
    for _ in range(a.wall):
        d = walls.copy()
        d[1:, :, :] |= walls[:-1, :, :]
        d[:-1, :, :] |= walls[1:, :, :]
        d[:, 1:, :] |= walls[:, :-1, :]
        d[:, :-1, :] |= walls[:, 1:, :]
        d[:, :, 1:] |= walls[:, :, :-1]
        d[:, :, :-1] |= walls[:, :, 1:]
        walls = d
    walls &= ~fluid

    # outlet: an open void, so the exit plane is a free surface at p = 0
    tv = np.zeros(shape, bool)
    box(tv, [a.length + 0.1e-3, yc - 2.5e-3, 0.0],
        [a.length + 6.0e-3, yc + 2.5e-3, 6.0e-3])
    walls &= ~tv
    box(walls, [a.length + 0.1e-3, yc - 2.5e-3, -3 * DP],
        [a.length + 6.0e-3, yc + 2.5e-3, -DP])
    box(walls, [a.length + 6.0e-3, yc - 2.5e-3, 0.0],
        [a.length + 6.3e-3, yc + 2.5e-3, 6.0e-3])
    box(walls, [a.length + 0.1e-3, yc - 2.6e-3, 0.0],
        [a.length + 6.0e-3, yc - 2.5e-3, 6.0e-3])
    box(walls, [a.length + 0.1e-3, yc + 2.5e-3, 0.0],
        [a.length + 6.0e-3, yc + 2.6e-3, 6.0e-3])

    pist = np.zeros(shape, bool)
    box(pist, [-8.3e-3, yc - 1.0e-3, 0.0], [-8.1e-3, yc + 1.0e-3, 2.0e-3])
    walls &= ~pist

    print("piston speed       : %.3f m/s  -> Q = %.3f mL/s"
          % (a.speed, a.speed * 4e-6 * 1e6))
    print("fluid/wall/piston  : %d / %d / %d"
          % (fluid.sum(), walls.sum(), pist.sum()))

    def rows(mask, itype, vel=(0.0, 0.0, 0.0)):
        idx = np.argwhere(mask)                     # (iz,iy,ix)
        r = np.zeros((len(idx), 14))
        pos = ORIG + idx[:, ::-1] * DP              # back to x,y,z
        r[:, 0:3] = pos
        r[:, 4] = vel[0]
        r[:, 5] = vel[1]
        r[:, 6] = vel[2]
        r[:, 7] = RHO
        r[:, 8] = RHO * DP ** 3
        r[:, 9] = itype
        r[:, 10:13] = pos
        r[:, 13] = RHO
        return r

    g.write_sphbin(a.out, [rows(fluid, 2.0), np.zeros((0, 14)),
                           np.vstack([rows(walls, -2.0),
                                      rows(pist, -2.0, (a.speed, 0.0, 0.0))])],
                   DP, 3.0e-7)
    print("wrote %s" % a.out)


if __name__ == "__main__":
    sys.exit(main())
