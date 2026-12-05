#!/usr/bin/env python3
"""Kernel-sum density of the fluid (Wendland C2, q = r/(1.5 h0), support 15 mm),
normalised so that the t = 0 lattice in bulk water gives 1000, against the
solver's density from p (linear EOS, rho = 1000 + p/c0^2; for class-A water
p >= 0, so this is a lower bound there).  Only particles at least 15 mm from
every wall particle, so the kernel support is complete.  Particle pairing
raises the kernel sum (one neighbour at 0.6 dx adds about 3 %), so it is an
upper bound on the number density where the particles pair up (casing).
usage: sumrho.py <rundir> <frame index> [...]"""
import os, sys, struct, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pumpstat as ps
from scipy.spatial import cKDTree
H = 0.005; RS = 3 * H
def load_all(f):
    b = open(f, 'rb').read()
    num, nt, sol, nf, step, flags = struct.unpack('<6I', b[16:40]); dt = struct.unpack('<d', b[48:56])[0]
    a = np.frombuffer(b[128:], dtype=np.float32 if flags & 4 else np.float64).reshape(num, nf).astype(np.float64)
    return step * dt, a, nt
def W(r):
    q = r / (1.5 * H)
    return np.where(q < 2, (2 - q) ** 4 * (1 + 2 * q), 0.0)
# lattice reference: the sum at a bulk site of a 5 mm cubic lattice
g = np.arange(-4, 5) * 0.005
L = np.array(np.meshgrid(g, g, g)).reshape(3, -1).T
W0 = W(np.linalg.norm(L, axis=1)).sum()
d = sys.argv[1]; fs = ps.frames(d)
for k in [int(v) for v in sys.argv[2:]]:
    t, a, nt = load_all(fs[k])
    x = a[:nt, :3]; p = a[:nt, 3]
    dw, _ = cKDTree(a[nt:, :3]).query(x)
    tr = cKDTree(x)
    X, Y, Z = x.T
    R = np.hypot(X - 0.02, Z + 0.36)
    rp = np.hypot(Y - 0.075, Z + 0.36)
    regs = {'lower pool, deep (z < -0.40)': (X < -0.32) & (Z < -0.40) & (Z > -0.44),
            'suction bore (x -0.25..-0.06)': (X > -0.25) & (X < -0.06) & (rp < 0.03),
            'casing (impeller region)': (R < 0.105) & (Y >= 0.165) & (Y <= 0.235),
            'riser': (X > 0.045) & (X < 0.145) & (Z >= -0.16) & (Z < 0.06),
            'upper pool, deep (z 0.09..0.15)': (X > -0.12) & (X < 0.22) & (Z > 0.09) & (Z < 0.15)}
    print('t=%.2f   region: n (>= 15 mm from walls) | kernel-sum density p10/p50/p90 | solver density from p, p50' % t)
    for name, m in regs.items():
        m = m & (dw >= RS)
        if m.sum() < 10:
            print('   %-36s too few' % name); continue
        idx = np.where(m)[0]
        nb = tr.query_ball_point(x[idx], RS)
        rs = np.array([W(np.linalg.norm(x[j] - x[i], axis=1)).sum() for i, j in zip(idx, nb)]) / W0 * 1000
        print('   %-36s %6d | %6.0f %6.0f %6.0f | %7.1f' % (name, m.sum(), *np.percentile(rs, [10, 50, 90]), 1000 + np.median(p[m]) / 48 ** 2))
