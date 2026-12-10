#!/usr/bin/env python3
"""Rest-case analysis: a liquid layer under a gas layer in a closed box must stay at
rest.  Per frame: mean drop of the liquid, the fastest particle of each phase (from
the displacement between frames), particles across the interface (gas below it,
liquid above it, by more than dx), and the liquid pressure against the hydrostatic
profile p_gas + rho g (z_if - z) by initial row.

Usage: rest.py <deck.sphbin> <run dir> <z of the interface> [cadence in steps, 200]
"""
import glob, os, re, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "tools"))
from sph2vtp import read_deck, read_sphbin

deck, run, zif = sys.argv[1], sys.argv[2], float(sys.argv[3])
cad = int(sys.argv[4]) if len(sys.argv) > 4 else 200
DT, DX, RHO, G = 5e-6, 0.005, 1000.0, 9.81
d = read_deck(deck)
a = d["a"]
nt = d["ntotal"]
gas = a[:nt, 9] > 2.5
liq = ~gas
z0 = a[:nt, 2]
rows0 = np.round(z0[liq] / DX).astype(int)

frames = sorted(glob.glob(os.path.join(run, "result*.sphbin")),
                key=lambda f: int(re.findall(r"result(\d+)", f)[0]))
prev = None
print("   t_s   dz_liq_mm  vmax_liq  vmax_gas  gas_below  liq_above  p_gas_mean  "
      "hydro_rms  hydro_max  (Pa)")
for f in frames:
    n = int(re.findall(r"result(\d+)", f)[0])
    r = read_sphbin(f)["a"][:nt]
    x, p = r[:, :3].astype(np.float64), r[:, 3].astype(np.float64)
    dz = (x[liq, 2] - z0[liq]).mean() * 1e3
    vl = vg = 0.0
    if prev is not None:
        v = np.linalg.norm(x - prev[0], axis=1) / ((n - prev[1]) * cad * DT)
        vl, vg = v[liq].max(), v[gas].max()
    prev = (x, n)
    below = int((x[gas, 2] < zif - DX).sum())
    above = int((x[liq, 2] > zif + DX).sum())
    pg = p[gas].mean()
    # by initial row, rows clear of the floor and the interface
    err = []
    for k in np.unique(rows0):
        m = rows0 == k
        zr = k * DX
        if zr < 0.010 + 2 * DX or zr > zif - 2 * DX:
            continue
        err.append(p[liq][m].mean() - (pg + RHO * G * (zif - zr)))
    err = np.array(err)
    print("%7.4f %9.4f %9.4f %9.4f %9d %10d %11.1f %10.1f %10.1f" % (
        n * cad * DT, dz, vl, vg, below, above, pg, np.sqrt((err ** 2).mean()),
        np.abs(err).max()))
