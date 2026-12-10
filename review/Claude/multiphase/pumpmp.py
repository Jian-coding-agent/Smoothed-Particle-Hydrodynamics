#!/usr/bin/env python3
"""pump_v6 with the multi-phase model: where the vapour and the air are, per frame.

usage: pumpmp.py <deck .sphbin> <rundir> <p_vap Pa gauge> [--every K] [--csv out.csv]

The deck gives each fluid particle's phase (itype 2 liquid, 3 gas); the result
frames (x, y, z, p, fluid first, in deck order) give positions and pressures.
Regions are those of review/Claude/pump/pumpstat.py.  Vapour is not in the
result files (L10), so a liquid particle counts as "on the vapour pressure"
when p <= p_vap + 100 Pa; the [phase] lines of run.log give the vapour volume.

The deck puts fluid sites inside the walls (pump note C36; inwall.py finds
them).  Those particles are left out of every column except n_out and n_vapw,
the in-wall liquid on the vapour pressure: a trapped particle goes to p_vap or
builds pressure, whatever the flow does.

Columns: t, liquid litres in lower / upper tank and in the pump (casing,
volute, discharge bend), liquid particles on p_vap in total and in eye /
casing / pump / suction / riser / upper / lower / elsewhere, in-wall liquid
particles on p_vap, gas particles
(and litres at the deck volume) in the pump, the eye and the tanks, gas
pressure p1 / p50 / p99 [kPa], fluid particles outside the domain box.
"""
import glob
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pump"))
from pumpstat import BOX, VOL_L, frames, load, regions  # noqa: E402
from inwall import classify  # noqa: E402


def deck_phase(path):
    with open(path, "rb") as f:
        b = f.read()
    num, nt, sol, nf, step, flags = struct.unpack("<6I", b[16:40])
    a = np.frombuffer(b[128:], dtype=np.float32 if flags & 4 else np.float64).reshape(num, nf)
    it = a[:, 9]
    fl = it > 0
    return it[fl]


def main():
    args = sys.argv[1:]
    deck, d, pvap = args[0], args[1], float(args[2])
    every = int(args[args.index("--every") + 1]) if "--every" in args else 1
    csv = args[args.index("--csv") + 1] if "--csv" in args else None
    it = deck_phase(deck)
    inw = classify(deck)[2]
    if inw.size != it.size:
        raise SystemExit("%s: in-wall mask has %d rows, %d fluid" % (deck, inw.size, it.size))
    liqw = (it > 0) & (it <= 2.5) & inw
    liq = (it > 0) & (it <= 2.5) & ~inw
    gas = (it > 2.5) & ~inw
    fs = frames(d)
    cols = ["t", "L_lower", "L_upper", "L_pump", "n_vap", "v_eye", "v_cas", "v_pump", "v_suc",
            "v_ris", "v_upper", "v_lower", "v_else", "n_vapw", "g_pump", "g_eye", "g_tanks", "gp1", "gp50", "gp99",
            "n_out"]
    rows = []
    for k in range(0, len(fs), every):
        step, dt, a = load(fs[k])
        if a.shape[0] != it.size:
            raise SystemExit("%s: %d fluid rows, deck has %d" % (fs[k], a.shape[0], it.size))
        x, y, z, p = a.T
        r = regions(x, y, z)
        onv = liq & (p <= pvap + 100.0)
        named = r["eye"] | r["casing"] | r["pump"] | r["suction"] | r["riser"] | r["upper"] | r["lower"]
        out = ~((x >= BOX[0][0]) & (x <= BOX[0][1]) & (y >= BOX[1][0]) & (y <= BOX[1][1])
                & (z >= BOX[2][0]) & (z <= BOX[2][1]))
        pg = p[gas]
        q = np.percentile(pg, [1, 50, 99]) / 1e3 if pg.size else [np.nan] * 3
        rows.append([step * dt,
                     (liq & r["lower"]).sum() * VOL_L, (liq & r["upper"]).sum() * VOL_L,
                     (liq & r["pump"]).sum() * VOL_L,
                     onv.sum(), (onv & r["eye"]).sum(), (onv & r["casing"]).sum(),
                     (onv & r["pump"]).sum(), (onv & r["suction"]).sum(), (onv & r["riser"]).sum(),
                     (onv & r["upper"]).sum(), (onv & r["lower"]).sum(), (onv & ~named).sum(),
                     (liqw & (p <= pvap + 100.0)).sum(),
                     (gas & r["pump"]).sum(), (gas & r["eye"]).sum(),
                     (gas & (r["upper"] | r["lower"])).sum(), q[0], q[1], q[2], out.sum()])
    print(" ".join("%7s" % c[:7] for c in cols))
    for row in rows:
        print(" ".join(("%7.3f" % v) if isinstance(v, float) or c in ("t", "L_lower", "L_upper", "L_pump")
                       else "%7d" % v for c, v in zip(cols, row)))
    if csv:
        with open(csv, "w") as f:
            f.write(",".join(cols) + "\n")
            for row in rows:
                f.write(",".join("%.6g" % v for v in row) + "\n")


if __name__ == "__main__":
    main()
