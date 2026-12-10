#!/usr/bin/env python3
"""Barometer analysis (make_cases.py baro): the water column in the inverted tube,
the pool and the air of the closed tank.  Per frame: the column top (the mean of
the highest liquid particle in each x-y column of the tube), the mean drop of the
column water, the pool level, the mean air pressure and the pressure at the
column top.  Prints the closed-tank equilibrium for the given vapour pressure:
the column falls by D until p_air - rho g h = p_vap, where the air is compressed
by the water the column puts into the pool.

Usage: baro.py <deck.sphbin> <run dir> <p_vap gauge> [cadence in steps, 400]
"""
import glob, os, re, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "tools"))
from sph2vtp import read_deck, read_sphbin

deck, run, pv = sys.argv[1], sys.argv[2], float(sys.argv[3])
cad = int(sys.argv[4]) if len(sys.argv) > 4 else 400
DT, DX, P_ATM, RG = 5e-6, 0.005, 101325.0, 1000.0 * 9.81
d = read_deck(deck)
a = d["a"]
nt = d["ntotal"]
gas = a[:nt, 9] > 2.5
liq = ~gas
x0, y0, z0 = a[:nt, 0], a[:nt, 1], a[:nt, 2]
TX0, TX1, ZPOOL = 0.177, 0.233, 0.1525            # tube inner x, pool surface
tube0 = liq & (x0 > TX0) & (x0 < TX1) & (z0 > ZPOOL)
pool0 = liq & ~tube0 & ((x0 < 0.155) | (x0 > 0.255))
ny = len(np.unique(np.round(y0[liq] / DX)))
wt = len(np.unique(np.round(x0[tube0] / DX))) * DX
wp = len(np.unique(np.round(x0[pool0 & (z0 > ZPOOL - DX)] / DX))) * DX
A_air = gas.sum() * DX ** 3 / (ny * DX)
h0 = (z0[tube0].max() + DX / 2) - ZPOOL
k = P_ATM * wt / A_air
D = (RG * h0 + pv) / (k + RG * (1 + wt / wp))
if D < 0:
    D = 0.0
print("closed-tank model, p_vap %.0f Pa: column top drop %.1f mm, pool rise %.2f mm, "
      "p_air %.0f Pa, column height %.4f m (initial %.4f m)" % (
          pv, D * 1e3, wt * D / wp * 1e3, k * D, h0 - D - wt * D / wp, h0))
colkey = np.round(x0 / DX).astype(int) * 1000 + np.round(y0 / DX).astype(int)

frames = sorted(glob.glob(os.path.join(run, "result*.sphbin")),
                key=lambda f: int(re.findall(r"result(\d+)", f)[0]))
print("   t_s  top_drop_mm  col_dz_mm  pool_rise_mm  p_air_Pa  p_top_Pa  liq_above_cap")
for f in frames[::5]:
    n = int(re.findall(r"result(\d+)", f)[0])
    r = read_sphbin(f)["a"][:nt]
    x, z, p = r[:, 0], r[:, 2], r[:, 3]
    intube = liq & (x > TX0) & (x < TX1) & (z > ZPOOL + 0.05)
    tops, ptop = [], []
    for c in np.unique(colkey[tube0]):
        m = intube & (colkey == c)
        if m.any():
            i = np.nonzero(m)[0][np.argmax(z[m])]
            tops.append(z[i]); ptop.append(p[i])
    top = np.mean(tops) + DX / 2
    top0 = z0[tube0].max() + DX / 2
    inpool = liq & ((x < 0.155) | (x > 0.255))
    zs = np.percentile(z[inpool], 99.5) + DX / 2
    zs0 = np.percentile(z0[pool0], 99.5) + DX / 2
    print("%7.4f %10.2f %10.2f %11.2f %10.1f %9.0f %9d" % (
        n * cad * DT, (top0 - top) * 1e3, (z[tube0] - z0[tube0]).mean() * 1e3,
        (zs - zs0) * 1e3, p[gas].mean(), np.mean(ptop), int((liq & (z > 0.455)).sum())))
