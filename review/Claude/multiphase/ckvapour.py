#!/usr/bin/env python3
"""pump_v6 with the multi-phase model: the vapour volume by region, from a checkpoint.

usage: ckvapour.py <deck .sphbin> <checkpoint>

The result files do not carry the vapour fraction alpha (L10); a checkpoint
does (flag 128).  SPH_CKPT=<file> writes one at the end of a run.  This reads
an fp32 (--fp32) multi-phase checkpoint: a 128-byte header, then per particle,
in deck order, x 3n, vx 3n, rho n, SurF n, A 9n, vecn 3n, u 3n, xc 3n, rhoc n,
alpha n, vt 3n (Solver::ckpt_arrays in sph_host.cu).

A liquid particle holds alpha times its lattice volume, dx^3 = 0.125 mL, of
vapour.  The liquid falls into three groups:
  in-wall   the particles the deck puts inside the walls (pump note C36;
            review/Claude/pump/inwall.py finds them)
  walls     the rest of the liquid with fewer than 10 fluid particles (liquid
            or gas) within 3 dx: water that has gone into or through a wall
            (pump note C37).  In the water, 99 % of the particles have 42 or
            more.  With SPH_MP_OPEN=0 the empty part of the support reads as
            vapour, so such a particle goes to p_vap and on to alpha_max.  In
            open tanks, spray falls in this group too.
  water     everything else, by the regions of review/Claude/pump/pumpstat.py
            (the pump region contains casing and eye).
"""
import os
import struct
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pump"))
sys.path.insert(0, HERE)
from inwall import classify  # noqa: E402
from pumpmp import deck_phase  # noqa: E402
from pumpstat import BOX, DXP, regions  # noqa: E402

FIELDS = (("x", 3), ("vx", 3), ("rho", 1), ("surf", 1), ("A", 9), ("vecn", 3), ("u", 3),
          ("xc", 3), ("rhoc", 1), ("alpha", 1), ("vt", 3))
REGIONS = ("pump", "casing", "eye", "suction", "riser", "upper", "lower")


def read_ckpt(path):
    with open(path, "rb") as f:
        b = f.read()
    num, ntotal = struct.unpack("<II", b[16:24])
    a = np.frombuffer(b[128:], np.float32)
    width = sum(k for _, k in FIELDS)
    if a.size != width * num:
        raise SystemExit("%s: %d floats, expected %d x %d: not an fp32 multi-phase checkpoint"
                         % (path, a.size, width, num))
    out, o = {}, 0
    for name, k in FIELDS:
        out[name] = a[o:o + k * num]
        o += k * num
    return num, ntotal, out


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    deck, ck = sys.argv[1], sys.argv[2]
    it = deck_phase(deck)
    inw = classify(deck)[2]
    num, nt, c = read_ckpt(ck)
    if nt != it.size:
        raise SystemExit("%s has %d fluid rows, %s %d" % (ck, nt, deck, it.size))
    X = c["x"].reshape(3, num).T[:nt].astype(np.float64)
    al = c["alpha"][:nt].astype(np.float64)
    vol = DXP ** 3 * 1e6  # mL
    liq = (it > 0) & (it <= 2.5)
    cnt = cKDTree(X).query_ball_point(X, 3 * DXP, return_length=True) - 1
    lone = cnt == 0
    few = cnt < 10
    outb = np.zeros(nt, bool)
    for k in range(3):
        outb |= (X[:, k] < BOX[k][0]) | (X[:, k] > BOX[k][1])

    def line(name, s, extra=""):
        print("  %-22s %7.3f mL  %4d above alpha 0.01%s" % (name, al[s].sum() * vol, int((s & (al > 0.01)).sum()), extra))

    print("vapour %.3f mL in %d liquid particles with alpha > 0 (%d above 0.01)"
          % (al[liq].sum() * vol, int((liq & (al > 0)).sum()), int((liq & (al > 0.01)).sum())))
    s = liq & inw
    line("in-wall (C36)", s, "  (%d of them isolated, %d out of the box)" % ((s & lone).sum(), (s & outb).sum()))
    s = liq & ~inw & few
    line("walls (C37)", s, "  (%d particles, %d with no fluid within 3 dx, %d out of the box)"
         % (s.sum(), (s & lone).sum(), (s & outb).sum()))
    water = liq & ~inw & ~few
    r = regions(*X.T)
    named = np.zeros(nt, bool)
    for k in REGIONS:
        line("water, " + k, water & r[k])
        named |= r[k]
    line("water, elsewhere", water & ~named)


if __name__ == "__main__":
    main()
