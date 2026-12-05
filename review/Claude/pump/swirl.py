#!/usr/bin/env python3
"""Mean angular velocity of the water about the pump axis (y through x=0.02, z=-0.36).
phi = atan2(z - PZ, x - PX); rotation about +y with omega > 0 makes phi DEcrease,
so the rotor itself has dphi/dt = -omega.  Printed: -dphi/dt (rad/s), i.e. + means
the water turns with the impeller.  usage: swirl.py <rundir> [--every K]"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pumpstat as ps
PX, PZ = 0.02, -0.36
d = sys.argv[1]
every = int(sys.argv[sys.argv.index('--every') + 1]) if '--every' in sys.argv else 1
fs = ps.frames(d)
print('%7s %22s %22s %22s' % ('t', 'eye R<0.045 (n, w)', 'impeller R<0.1 (n, w)', 'volute .105-.2 (n, w)'))
for k in range(0, len(fs) - 1, every):
    s1, dt, a = ps.load(fs[k]); s2, _, b = ps.load(fs[k + 1])
    tt = (s2 - s1) * dt
    x, y, z = a[:, 0], a[:, 1], a[:, 2]
    R = np.hypot(x - PX, z - PZ)
    ph1 = np.arctan2(z - PZ, x - PX); ph2 = np.arctan2(b[:, 2] - PZ, b[:, 0] - PX)
    dph = (ph2 - ph1 + np.pi) % (2 * np.pi) - np.pi
    cy = (y >= 0.165) & (y <= 0.235)
    out = []
    for m in [(R < 0.045) & (y >= 0.145) & (y < 0.2), (R > 0.045) & (R < 0.1) & cy, (R >= 0.105) & (R < 0.2) & cy & (z < -0.16)]:
        out.append('%8d %+12.2f' % (m.sum(), -np.mean(dph[m]) / tt if m.any() else np.nan))
    print('%7.3f %s' % (s1 * dt, ' '.join(out)))
