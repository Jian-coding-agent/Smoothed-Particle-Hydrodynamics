#!/usr/bin/env python3
"""Particles that leave the pump_v6 box (pumpstat.BOX) between frame k and k+1:
where they are at frame k, their pressure and speed, and where they started (C34).
usage: leavers.py <rundir> k [k ...]   (frame indices in step order; k >= 1)"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pumpstat as ps
d = sys.argv[1]; fs = ps.frames(d); B = ps.BOX
def inb(a):
    x, y, z = a[:, 0], a[:, 1], a[:, 2]
    return (x >= B[0][0]) & (x <= B[0][1]) & (y >= B[1][0]) & (y <= B[1][1]) & (z >= B[2][0]) & (z <= B[2][1])
_, _, a0 = ps.load(fs[0])
for k in [int(v) for v in sys.argv[2:]]:
    s, dt, a = ps.load(fs[k]); s2, _, b = ps.load(fs[k + 1]); _, _, c = ps.load(fs[k - 1])
    i = np.where(inb(a) & ~inb(b))[0]
    print('t=%.3f -> %.3f: %d leave' % (s * dt, s2 * dt, i.size))
    if not i.size: continue
    x, y, z, p = a[i].T; v = (a[i, :3] - c[i, :3]) / ((s - ps.load(fs[k-1])[0]) * dt)
    for nm, arr in [('x', x), ('y', y), ('z', z), ('p kPa', p / 1e3), ('|v|', np.linalg.norm(v, axis=1)), ('x0', a0[i, 0]), ('z0', a0[i, 2])]:
        print('   %-6s pct 5/50/95: %8.3f %8.3f %8.3f' % (nm, *np.percentile(arr, [5, 50, 95])))
    H, ex, ez = np.histogram2d(x, z, bins=[np.arange(-0.6, 0.36, 0.08), np.arange(-0.6, 0.4, 0.08)])
    print('   x-z histogram (rows x from -0.6 step .08; cols z from -0.6 step .08)')
    for r_, e in zip(H.astype(int), ex): print('   %6.2f' % e, ' '.join('%5d' % q for q in r_))
