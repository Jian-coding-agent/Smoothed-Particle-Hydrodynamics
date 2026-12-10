#!/usr/bin/env python3
"""Piston analysis: water centroid, mean pressure of the two air layers, the
equilibrium and the oscillation period against the isothermal Boyle model.

Usage: piston.py <deck.sphbin> <run dir> [frame cadence in steps, default 200]
Writes piston.csv into the run dir.
"""
import glob, os, re, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "tools"))
from sph2vtp import read_deck, read_sphbin

deck, run = sys.argv[1], sys.argv[2]
cad = int(sys.argv[3]) if len(sys.argv) > 3 else 200
DT = 5e-6
d = read_deck(deck)
a = d["a"]
nt = d["ntotal"]
it = a[:nt, 9]
z0 = a[:nt, 2]
gas = it > 2.5
low = gas & (z0 < 0.0825)
up = gas & (z0 > 0.0825)
wat = ~gas

P_ATM, RHO, G = 101325.0, 1000.0, 9.8
H = 0.100
L1 = L2 = 0.075
k = P_ATM * (1.0 / L1 + 1.0 / L2)
delta = RHO * G * H / k
T = 2 * np.pi * np.sqrt(RHO * H / k)

frames = sorted(glob.glob(os.path.join(run, "result*.sphbin")),
                key=lambda f: int(re.findall(r"result(\d+)", f)[0]))
rows = []
zw0 = None
for f in frames:
    n = int(re.findall(r"result(\d+)", f)[0])
    r = read_sphbin(f)["a"]
    z, p = r[:nt, 2], r[:nt, 3]
    zw = z[wat].mean()
    if zw0 is None:
        zw0 = zw
    pl, pu = p[low].mean(), p[up].mean()
    # mixing: gas particles inside the water slab, water inside an air layer
    zlo, zhi = np.percentile(z[wat], [1, 99])
    gin = int(((z[gas] > zlo + 0.005) & (z[gas] < zhi - 0.005)).sum())
    rows.append((n * cad * DT, (zw - zw0) * 1e3, pl, pu, p[low].min(), p[up].min(),
                 p[gas].max(), gin))
R = np.array(rows)
np.savetxt(os.path.join(run, "piston.csv"), R, delimiter=",",
           header="t_s,dz_water_mm,p_low_Pa,p_up_Pa,p_low_min,p_up_min,p_gas_max,gas_in_water",
           comments="")
print("model: delta = %.3f mm, p_low - p_up = %.0f Pa, T = %.2f ms" % (delta * 1e3, RHO * G * H, T * 1e3))
for t0, t1 in [(0.0, 0.05), (0.05, 0.1), (0.1, 0.15), (0.15, 0.2)]:
    m = (R[:, 0] >= t0) & (R[:, 0] < t1)
    if m.sum() == 0:
        continue
    print("t %.2f-%.2f s: mean dz %.3f mm, p_low %.0f, p_up %.0f, dp %.0f Pa; "
          "min p_low %.0f p_up %.0f, max p_gas %.0f, gas in water %d"
          % (t0, t1, R[m, 1].mean(), R[m, 2].mean(), R[m, 3].mean(),
             (R[m, 2] - R[m, 3]).mean(), R[m, 4].min(), R[m, 5].min(), R[m, 6].max(), R[m, 7].max()))
# period from the zero crossings of dz - mean (first 0.1 s)
m = R[:, 0] < 0.1
y = R[m, 1] - R[m, 1].mean()
tt = R[m, 0]
zc = [tt[i] - y[i] * (tt[i + 1] - tt[i]) / (y[i + 1] - y[i])
      for i in range(len(y) - 1) if y[i] < 0 <= y[i + 1]]
if len(zc) > 1:
    print("upward zero crossings:", " ".join("%.4f" % v for v in zc),
          " -> period %.2f ms" % (1e3 * np.mean(np.diff(zc))))
